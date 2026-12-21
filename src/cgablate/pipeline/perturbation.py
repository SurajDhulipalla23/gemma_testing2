"""Rendering the perturbation field in the exact form the reference prompt uses.

The model card is specific about this field, and the specificity matters: it
says to describe a genetic perturbation with the gene's **knowledge-graph
sentence** from ``kg_sentences.json`` "rather than the bare gene symbol", and to
write a combinatorial perturbation as each single perturbation in full, one
after another. A bare symbol is a different input from the sentence the model
was fine-tuned on.

**One documented gap.** The card gives exactly one field label for genetic
perturbations, ``Gene knockdown:``, and its worked example is a K562 CRISPRi
knockdown. Norman is CRISPR **activation**. The card lists Norman among the
fine-tuning datasets and ships a ``norman`` decoder, so the model has certainly
seen CRISPRa data, but it never states the label used for it. Three readings are
possible: activation shares the ``Gene knockdown:`` label, it uses an
undocumented label of its own, or the distinction is carried only by the choice
of decoder.

This module therefore makes the label an explicit parameter rather than guessing
once in silence. :data:`CANDIDATE_FIELDS` holds the readings worth testing, and
the choice is resolved empirically -- generate under each and compare against
held-out truth -- not by assumption. Until that is run, ``GENETIC_FIELD`` is the
only label the card actually documents.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ..types import Dataset, PerturbationCase

__all__ = [
    "GENETIC_FIELD",
    "CANDIDATE_FIELDS",
    "LABEL_IMPLIES_UP",
    "load_kg_sentences",
    "describe_genetic",
    "with_kg_descriptions",
    "MissingKgSentences",
    "LEGACY_SYMBOL_ALIASES",
    "canonical_symbol",
    "coverage",
]

#: The only genetic-perturbation label the model card documents.
GENETIC_FIELD = "Gene knockdown:"

#: Labels to resolve the CRISPRa gap empirically. The first is the documented
#: one and is the default everywhere; the second is the obvious alternative if
#: activation had its own label.
CANDIDATE_FIELDS = (GENETIC_FIELD, "Gene activation:")

#: Which direction each candidate label asserts for the perturbed gene itself.
#: The field label is the only part of the prompt that states a direction (the
#: knowledge-graph entries are undirected edge lists), so this is the whole of
#: the prompt's directional content, and reading a probe's up fraction without
#: it inverts the finding: 95% up means the model DEFIES a knockdown label and
#: AGREES with an activation one. Same number, opposite conclusions.
LABEL_IMPLIES_UP = {GENETIC_FIELD: False, "Gene activation:": True}


#: Legacy gene symbols used by the 2019 Norman release that HGNC has since
#: renamed. The released ``kg_sentences.json`` is keyed by the current symbol,
#: so without this map these perturbations look absent and would be dropped.
#:
#: Each entry was checked against the release: the new symbol is present in
#: ``kg_sentences.json`` and the old one is not. These are documented renames of
#: the same locus, not similar-sounding genes, which is why mapping them is
#: recovering data rather than substituting it. ``C19orf26`` is deliberately
#: absent: it maps to ``ZNF849P``, a pseudogene the release does not carry, so
#: those cases are dropped instead of being pointed at something else.
#: Keys are upper-cased on definition: lookups normalise the symbol first, so a
#: mixed-case key here would never match (it did not, for ``C3orf72``, until
#: this was fixed).
LEGACY_SYMBOL_ALIASES = {
    k.upper(): v
    for k, v in {
        "ELMSAN1": "MIDEAS",
        "KIAA1804": "MAP3K21",
        "C3orf72": "FOXL2NB",
    }.items()
}


def canonical_symbol(gene: str, kg: Mapping[str, str] | None = None) -> str:
    """Map a legacy symbol to the one the release uses, when that helps.

    The alias is applied only if the original is genuinely absent and the new
    symbol is genuinely present, so this can never silently redirect a gene the
    release already knows.
    """
    g = gene.upper()
    alias = LEGACY_SYMBOL_ALIASES.get(g)
    if alias is None:
        return g
    if kg is None:
        return alias
    if g not in kg and alias.upper() in kg:
        return alias.upper()
    return g


class MissingKgSentences(LookupError):
    """Raised when a perturbation's genes have no knowledge-graph sentence.

    Not downgraded to a warning and not filled with the bare symbol: silently
    substituting a different input is precisely the failure mode spec.md Sec. 13
    is about, and it would be invisible in the scored output.
    """


def load_kg_sentences(path: str | Path) -> dict[str, str]:
    """Load ``kg_sentences.json`` as released, keyed by upper-case symbol."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {str(k).upper(): str(v).strip() for k, v in raw.items()}


def describe_genetic(
    genes: Sequence[str],
    kg: Mapping[str, str],
    field: str = GENETIC_FIELD,
    separator: str = "\n",
) -> str:
    """Describe one genetic perturbation, single or combinatorial.

    Each gene contributes its own ``<field> <sentence>`` entry, written in full
    and one after another, which is how the card says to express a combinatorial
    perturbation. Order follows ``genes`` as given, so the caller controls it.
    """
    resolved = [canonical_symbol(g, kg) for g in genes]
    missing = [g for g, r in zip(genes, resolved) if r not in kg]
    if missing:
        raise MissingKgSentences(
            f"no knowledge-graph sentence for {missing}; the reference prompt "
            "uses the sentence rather than the bare symbol, so substituting the "
            "symbol would change the input the model is given"
        )
    return separator.join(f"{field} {kg[r]}" for r in resolved)


def _genes_of(case: PerturbationCase) -> tuple[str, ...]:
    """The genes a case perturbs, from its label (``"A+B"`` for a double)."""
    return tuple(part for part in case.perturbation.split("+") if part)


def with_kg_descriptions(
    dataset: Dataset,
    kg: Mapping[str, str],
    field: str = GENETIC_FIELD,
    skip_missing: bool = False,
) -> tuple[Dataset, list[str]]:
    """Return ``dataset`` with every case's perturbation field in reference form.

    Returns the rewritten dataset and the labels that could not be described.
    With ``skip_missing`` those cases are dropped and reported; otherwise the
    first one raises. Dropping is offered because a handful of symbols may be
    absent from the released sentences for annotation reasons, and losing a few
    perturbations is honest in a way that describing them differently is not.
    """
    kept: list[PerturbationCase] = []
    missing: list[str] = []
    for case in dataset.cases:
        try:
            description = describe_genetic(_genes_of(case), kg, field=field)
        except MissingKgSentences:
            if not skip_missing:
                raise
            missing.append(case.perturbation)
            continue
        kept.append(dataclasses.replace(case, perturbation_description=description))

    note = f"{dataset.notes}; perturbation_field={field!r}"
    if missing:
        note += f"; {len(missing)} cases dropped for absent kg sentences"
    return dataclasses.replace(dataset, cases=tuple(kept), notes=note), missing


def coverage(genes: Iterable[str], kg: Mapping[str, str]) -> float:
    """Fraction of ``genes`` that have a knowledge-graph sentence."""
    genes = list(genes)
    if not genes:
        return 0.0
    return sum(1 for g in genes if g.upper() in kg) / len(genes)
