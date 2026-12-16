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
from ..types import Dataset, GenePanel, GeneRanking, PerturbationCase, Prompt

__all__ = ["PromptTemplate", "PromptVariant", "VARIANTS", "render", "render_all",
           "REFERENCE_PREAMBLE", "TURN_FORMAT", "REFERENCE_SAMPLING",
           "mean_global_list"]

#: The reference preamble, **word for word** from the model card's Getting
#: Started example (google/cellgemma-e4b, retrieved 2026-12-16).
#:
#: The card states that CellGemma was trained on a fixed prompt template, that
#: changing it degrades predictions, and that this preamble must be used
#: verbatim. An earlier draft of this file carried a plausible-sounding
#: paraphrase instead; it was wrong in every clause, and any generation made
#: with it would have been scored as though it came from the reference prompt.
#: P5 (reformat) exists to measure exactly that sensitivity -- so the reference
#: must be the real thing or P5 measures nothing.
REFERENCE_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

#: Kept as an alias so existing references resolve to the verified text.
DEFAULT_PREAMBLE = REFERENCE_PREAMBLE

#: Gemma 4 turn wrapper. Tokenize with ``add_special_tokens=False`` so ``<bos>``
#: is not added twice -- the card is explicit about this.
TURN_FORMAT = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

#: Sampling configuration that the card says matches the evaluation setup.
#: Note ``do_sample=True``: the reference numbers are from *sampled* generations,
#: so a single greedy decode per perturbation would not reproduce them, and
#: generation variance is part of the system being measured.
REFERENCE_SAMPLING = {
    "do_sample": True,
    "temperature": 0.7,
    "max_new_tokens": 8192,
}


@dataclass(frozen=True)
class PromptTemplate:
    """The reference prompt layout.  Treat every field as Phase 0 output."""

    preamble: str = REFERENCE_PREAMBLE
    source_label: str = "Source:"
    mean_global_label: str = "Mean Global prediction:"
    target_label: str = "Target: "
    source_length: int = 1000
    mean_global_length: int = 1000
    #: Sections are separated by a blank line; only ``Target:`` follows a single
    #: newline, matching the card's build_prompt exactly.
    separator: str = "\n\n"
    target_separator: str = "\n"
    list_separator: str = " "
    turn_format: str = TURN_FORMAT
    template_id: str = "modelcard-2026-12-01"
    #: True: preamble, labels, section order, list length and turn format were
    #: all checked against google/cellgemma-e4b's card on 2026-12-16.
    verified_against_reference: bool = True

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


def mean_global_list(
    case: PerturbationCase, panel: GenePanel, k: int = 1000
) -> tuple[str, ...]:
    """The card's ``Mean Global prediction:`` field: an **unsigned** gene list.

    From the card's own ``build_prompt``, this field is
    ``top_genes(max(0, control + mean_delta))`` -- the genes of the mean-shifted
    baseline *profile*, ranked by expression, highest first, keeping only genes
    above zero. It is NOT a signed ``+GENE``/``-GENE`` differential list; only
    the model's output carries signs.

    An earlier version of this file emitted ``case.mean_shift.tokens`` here,
    which is a signed residual ranking: the wrong kind of object, not merely
    different content. Every generation made with it would have been scored as
    though it came from the reference prompt.
    """
    profile = np.maximum(
        0.0,
        np.asarray(panel.baseline_expression, dtype=float)
        + np.asarray(case.mean_shift_lfc, dtype=float),
    )
    order = np.argsort(-profile, kind="stable")
    return tuple(panel.genes[i] for i in order if profile[i] > 0)[:k]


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

    mean_global: tuple[str, ...] | None = mean_global_list(
        case, dataset.panel, template.mean_global_length
    )
    if var.shuffle_mean_global:
        shuffled = list(mean_global)
        rng.shuffle(shuffled)  # type: ignore[union-attr]
        mean_global = tuple(shuffled)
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
            f"{_format_list(mean_global, template.list_separator, template.mean_global_length)}"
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

    # The generation cue. The card ends the prompt with "Target: " after a
    # single newline, not a blank line, and the model continues from it.
    if template.target_label:
        text = f"{text}{template.target_separator}{template.target_label}"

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
