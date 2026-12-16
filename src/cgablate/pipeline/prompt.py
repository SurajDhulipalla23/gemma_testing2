"""Prompt rendering, including the Sec. 5 prompt-channel variants.

The template mirrors spec.md Sec. 2::

    <preamble>
    <perturbation description>
    Source: <top 1000 expressed genes of the baseline cell, ranked>
    Mean Global prediction: <dataset-wide mean-shift gene ranking>

It is held as *configuration*, not as a string literal buried in code, because
Phase 0 must confirm it against the reference inference code and any correction
has to propagate to every arm at once.  ``verified_against_reference`` stays
False until that check is done and recorded; :func:`render` will warn loudly if
a reference-condition prompt is rendered from an unverified template.

Every variant changes exactly one named field and nothing else.  P5 is the
control that makes P1-P4 interpretable at all: it reformats without removing
information, so a drop on P5 means prompt brittleness rather than information
loss.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping

import numpy as np

from ..provenance import hash_obj, stable_hash
from ..types import Dataset, GeneRanking, PerturbationCase, Prompt

__all__ = ["PromptTemplate", "PromptVariant", "VARIANTS", "render", "render_all"]

DEFAULT_PREAMBLE = (
    "You are predicting the transcriptional response to a perturbation. "
    "List the residual differentially expressed genes relative to the mean "
    "global prediction, most significant first, as +GENE for up-regulated and "
    "-GENE for down-regulated."
)


@dataclass(frozen=True)
class PromptTemplate:
    """The reference prompt layout.  Treat every field as Phase 0 output."""

    preamble: str = DEFAULT_PREAMBLE
    source_label: str = "Source:"
    mean_global_label: str = "Mean Global prediction:"
    source_length: int = 1000
    mean_global_length: int = 1000
    separator: str = "\n"
    list_separator: str = " "
    template_id: str = "modelcard-sec2-draft"
    verified_against_reference: bool = False

    @property
    def fingerprint(self) -> str:
        return hash_obj(self)


@dataclass(frozen=True)
class PromptVariant:
    """One Sec. 5 arm: a named, single-field change to the reference prompt."""

    name: str
    description: str
    isolates: str
    drop_mean_global: bool = False
    shuffle_mean_global: bool = False
    drop_source: bool = False
    mismatch_source: bool = False
    reformat: bool = False
    requires_generation: bool = True
    needs_rng: bool = False

    @property
    def is_reference(self) -> bool:
        return self.name == "reference"


VARIANTS: dict[str, PromptVariant] = {
    "reference": PromptVariant(
        name="reference",
        description="the prompt as the model card specifies it",
        isolates="reference condition",
    ),
    "P1": PromptVariant(
        name="P1",
        description="remove the `Mean Global prediction:` field",
        isolates="how much the LM depends on being handed the baseline",
        drop_mean_global=True,
    ),
    "P2": PromptVariant(
        name="P2",
        description="permute the supplied mean-shift ranking",
        isolates="is the LM copying the supplied baseline",
        shuffle_mean_global=True,
        needs_rng=True,
    ),
    "P3": PromptVariant(
        name="P3",
        description="remove the `Source:` field",
        isolates="cell-state conditioning",
        drop_source=True,
    ),
    "P4": PromptVariant(
        name="P4",
        description="`Source:` taken from a different cell of the wrong type",
        isolates="does the model genuinely condition on the cell",
        mismatch_source=True,
        needs_rng=True,
    ),
    "P5": PromptVariant(
        name="P5",
        description="semantically neutral reformatting (whitespace, field order)",
        isolates="CONTROL: format brittleness vs information loss",
        reformat=True,
    ),
}


def _format_list(items, sep: str, limit: int | None = None) -> str:
    seq = list(items)
    if limit is not None:
        seq = seq[:limit]
    return sep.join(seq)


def _mismatched_source(
    case: PerturbationCase, dataset: Dataset, rng: np.random.Generator
) -> tuple[str, ...]:
    """A `Source:` list from a genuinely different cell context, if one exists."""
    others = [c for c in dataset.cases if c.cell_context != case.cell_context]
    if not others:
        # No second context: fall back to a different perturbation's source and
        # record that this is a weaker manipulation than Sec. 5 intends.
        others = [c for c in dataset.cases if c.case_id != case.case_id]
    if not others:
        return case.source_ranking
    pick = others[int(rng.integers(len(others)))]
    return pick.source_ranking


def render(
    case: PerturbationCase,
    dataset: Dataset,
    template: PromptTemplate | None = None,
    variant: str | PromptVariant = "reference",
    rng: np.random.Generator | None = None,
    warn_unverified: bool = True,
) -> Prompt:
    """Render one prompt.  Only the variant's named field differs."""
    template = template or PromptTemplate()
    var = VARIANTS[variant] if isinstance(variant, str) else variant
    if var.needs_rng and rng is None:
        raise ValueError(f"variant {var.name} needs an rng for reproducibility")
    if warn_unverified and not template.verified_against_reference:
        warnings.warn(
            f"prompt template {template.template_id!r} is not verified against the "
            "reference inference code (spec.md Phase 0 gate)",
            stacklevel=2,
        )

    source = case.source_ranking
    if var.mismatch_source:
        source = _mismatched_source(case, dataset, rng)  # type: ignore[arg-type]

    mean_global: GeneRanking | None = case.mean_shift
    if var.shuffle_mean_global:
        tokens = list(case.mean_shift.tokens)
        rng.shuffle(tokens)  # type: ignore[union-attr]
        mean_global = GeneRanking.from_tokens(tokens)
    if var.drop_mean_global:
        mean_global = None

    lines: list[str] = [template.preamble, case.perturbation_description or case.perturbation]
    if not var.drop_source:
        lines.append(
            f"{template.source_label} "
            f"{_format_list(source, template.list_separator, template.source_length)}"
        )
    if mean_global is not None:
        lines.append(
            f"{template.mean_global_label} "
            f"{_format_list(mean_global.tokens, template.list_separator, template.mean_global_length)}"
        )

    if var.reformat:
        # Neutral reformatting: field order swapped among the two data fields and
        # whitespace changed.  No field is added or removed, so any performance
        # change is brittleness, not information.
        head, body = lines[:2], lines[2:]
        lines = head + list(reversed(body))
        text = "\n\n".join(line.replace(" ", "  ") for line in lines)
    else:
        text = template.separator.join(lines)

    return Prompt(
        case_id=case.case_id,
        text=text,
        prompt_hash=stable_hash(f"{template.fingerprint}|{var.name}|{text}"),
        variant=var.name,
    )


def render_all(
    dataset: Dataset,
    template: PromptTemplate | None = None,
    variant: str | PromptVariant = "reference",
    seed: int = 0,
    cases: tuple[PerturbationCase, ...] | None = None,
    warn_unverified: bool = True,
) -> list[Prompt]:
    """Render prompts for a dataset under one variant, with a fixed seed."""
    rng = np.random.default_rng(seed)
    chosen = cases if cases is not None else dataset.cases
    return [
        render(c, dataset, template, variant, rng, warn_unverified=warn_unverified)
        for c in chosen
    ]
