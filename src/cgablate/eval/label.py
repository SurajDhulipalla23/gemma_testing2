"""Probes for whether the perturbation field label is load-bearing.

Norman is CRISPR **activation**. The model card documents exactly one genetic
field label, ``Gene knockdown:``, and states it for genetic perturbations as a
class; it never gives a label for activation. So every generation in this
project has told the model "knockdown" about an activation experiment, and the
reference condition for this dataset is ambiguous in a way the card cannot
resolve.

Two structural facts make the label the *only* place direction could enter, and
both are checked rather than assumed:

* The released knowledge-graph entries carry no directional information. They
  are edge lists of ``GENE functional PARTNER`` lines, and
  :func:`directional_entries` finds none of the 19,881 mentioning knockdown,
  activation, repression or any cognate.
* The shipped decoder cannot carry it either: its features are
  ``[is_up, rank, n_up, n_down] + task_one_hot(8) + baseline``, where the task
  one-hot indexes a *decoding* task rather than a perturbation type.

So the label is a single bit of direction in the whole input, and
:func:`probe` tests the one gene where that bit and the truth disagree
maximally: the perturbed gene itself, which CRISPRa raises almost by
construction. If the label governs direction the model should call it down; if
the label is inert the model should call it up and agree with truth.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..types import GenePanel, GeneRanking, PerturbationCase

__all__ = [
    "DIRECTION_WORDS",
    "directional_entries",
    "perturbed_genes",
    "probe",
    "summarise",
    "ranking_overlap",
]

#: Words that would mark a knowledge-graph entry as carrying direction. Checked
#: as case-folded substrings, and deliberately *stems*: "activat" catches
#: activation/activated/activating, and the bare "knock" catches knockdown,
#: knock-down, knockout and the two-word "knocked down" alike. An earlier
#: version listed "knockdown" and "knock-down" in full and so missed "knocked
#: down" -- which would have reported a released entry that states a direction
#: as carrying none, turning a measurement into a broken matcher.
#:
#: Over-matching is the safe direction here. A false positive only prompts a
#: look at the entry; a false negative silently supports the claim that the
#: field label is the prompt's only source of direction.
DIRECTION_WORDS = (
    "knock", "overexpress", "over-express", "activat", "crispra", "crispri",
    "repress", "silenc", "upregulat", "downregulat", "gain-of-function",
    "loss-of-function",
)


def directional_entries(kg: Mapping[str, str]) -> list[str]:
    """Knowledge-graph keys whose entry mentions perturbation direction.

    An empty result is the informative one: it means the entries describe
    functional neighbourhoods only, so the field label carries the direction
    alone.
    """
    return [gene for gene, text in kg.items()
            if any(word in str(text).lower() for word in DIRECTION_WORDS)]


def perturbed_genes(case: PerturbationCase) -> tuple[str, ...]:
    """The genes a case perturbs, from its label (``"A+B"`` for a double)."""
    return tuple(part for part in case.perturbation.split("+") if part)


def probe(
    cases: Sequence[PerturbationCase],
    rankings: Sequence[GeneRanking],
    panel: GenePanel,
) -> dict:
    """Sign and position the model gave each case's own perturbed genes.

    One record per (case, perturbed gene) slot. A slot is ``not_in_panel`` when
    the perturbed gene was filtered out of the panel, ``absent`` when the model
    never named it, and ``named`` otherwise. The three are kept apart because
    "the model called it down" and "the model never mentioned it" are different
    answers and averaging them together would hide the second.
    """
    slots: list[dict] = []
    for case, ranking in zip(cases, rankings):
        signs = dict(zip(ranking.genes, ranking.signs))
        order = {gene: i for i, gene in enumerate(ranking.genes)}
        truth = np.asarray(case.true_lfc, dtype=float)
        for gene in perturbed_genes(case):
            position = panel.maybe_index(gene)
            if position is None:
                slots.append({"perturbation": case.perturbation, "gene": gene,
                              "state": "not_in_panel"})
                continue
            slots.append({
                "perturbation": case.perturbation,
                "gene": gene,
                "state": "named" if gene in signs else "absent",
                "model_sign": int(signs[gene]) if gene in signs else None,
                "position": int(order[gene]) if gene in order else None,
                "true_lfc": float(truth[position]),
            })
    return {"slots": slots}


def summarise(slots: Sequence[Mapping]) -> dict:
    """Reduce :func:`probe` slots to the figures worth reporting."""
    in_panel = [s for s in slots if s["state"] != "not_in_panel"]
    named = [s for s in in_panel if s["state"] == "named"]
    truth = np.asarray([s["true_lfc"] for s in in_panel], dtype=float)
    out: dict = {
        "slots": len(slots),
        "in_panel": len(in_panel),
        "named": len(named),
        "named_fraction": (len(named) / len(in_panel) if in_panel
                           else float("nan")),
        "truth_up_fraction": (float((truth > 0).mean()) if truth.size
                              else float("nan")),
        "truth_median_lfc": (float(np.median(truth)) if truth.size
                             else float("nan")),
    }
    if named:
        model = np.asarray([s["model_sign"] for s in named], dtype=float)
        true = np.asarray([s["true_lfc"] for s in named], dtype=float)
        pos = np.asarray([s["position"] for s in named], dtype=float)
        out.update({
            "model_up_fraction": float((model > 0).mean()),
            "model_up": int((model > 0).sum()),
            "model_down": int((model < 0).sum()),
            "sign_agreement": float((np.sign(model) == np.sign(true)).mean()),
            "median_position": float(np.median(pos)),
        })
    return out


def ranking_overlap(a: GeneRanking, b: GeneRanking) -> dict:
    """How much two rankings for the same case agree.

    ``sign_agreement`` is computed on the shared genes only: a gene one label
    named and the other did not has no sign to compare, and scoring it as a
    disagreement would conflate membership with direction.
    """
    genes_a, genes_b = set(a.genes), set(b.genes)
    shared = genes_a & genes_b
    union = genes_a | genes_b
    signs_a = dict(zip(a.genes, a.signs))
    signs_b = dict(zip(b.genes, b.signs))
    agree = [g for g in shared if signs_a[g] == signs_b[g]]
    return {
        "jaccard": len(shared) / len(union) if union else float("nan"),
        "shared": len(shared),
        "sign_agreement": len(agree) / len(shared) if shared else float("nan"),
    }
