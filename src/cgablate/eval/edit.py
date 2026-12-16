"""Scoring the edit, not the prediction (spec.md Sec. 3).

The mean-shift baseline is handed to the model inside the prompt, so the LM's
contribution is exactly its departure from it.  This module measures that
departure three ways:

* **Copy rate** -- how much of the output is the supplied baseline, by rank
  correlation and top-k Jaccard.
* **Edit magnitude** -- how far the output moved from the baseline.
* **Edit accuracy** -- whether the movement was in the *right* direction, i.e.
  correlation of the edit with the true residual after the baseline is removed.

Sec. 3's warning is the reason all three are reported together: a model can
have high Pearson delta, a high copy rate, and near-zero edit accuracy at the
same time.  This is one forward pass per case and is meant to run before the
full ladder, because it may reshape the study.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ..types import Dataset, GenePanel, GeneRanking, Generation, PerturbationCase
from .metrics import pearson, rank_correlation, topk_jaccard

__all__ = ["EditProfile", "edit_profile", "edit_profiles", "decoded_edit_accuracy"]


@dataclass
class EditProfile:
    """Per-case copy / edit measurements."""

    case_id: str
    copy_spearman: float
    copy_jaccard: float
    novel_fraction: float
    edit_magnitude: float
    edit_accuracy: float
    n_lm: int
    n_baseline: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _edit_vector(
    lm: GeneRanking, baseline: GeneRanking, panel: GenePanel
) -> np.ndarray:
    """How the ranking moved: LM's signed rank proxy minus the baseline's.

    This is a *ranking-level* edit.  It is deliberately crude -- the rank proxy
    is not a prediction -- but it needs no decoder, so it can be computed the
    moment generations land, which is the point of Sec. 3.
    """
    return lm.signed_lfc_proxy(panel) - baseline.signed_lfc_proxy(panel)


def edit_profile(
    generation: Generation,
    case: PerturbationCase,
    panel: GenePanel,
    k: int = 50,
) -> EditProfile:
    """Measure one generation against the baseline it was handed."""
    lm = generation.ranking
    baseline = case.mean_shift

    copy_spearman = rank_correlation(lm, baseline)
    copy_jaccard = topk_jaccard(lm, baseline, k=k)

    baseline_genes = set(baseline.genes)
    novel = (
        sum(1 for g in lm.genes if g not in baseline_genes) / len(lm) if len(lm) else float("nan")
    )

    edit_vec = _edit_vector(lm, baseline, panel)
    magnitude = float(np.linalg.norm(edit_vec))
    accuracy = pearson(edit_vec, case.true_residual())

    return EditProfile(
        case_id=case.case_id,
        copy_spearman=copy_spearman,
        copy_jaccard=copy_jaccard,
        novel_fraction=novel,
        edit_magnitude=magnitude,
        edit_accuracy=accuracy,
        n_lm=len(lm),
        n_baseline=len(baseline),
    )


def edit_profiles(
    generations: Mapping[str, Generation],
    dataset: Dataset,
    cases: Sequence[PerturbationCase] | None = None,
    k: int = 50,
) -> list[EditProfile]:
    chosen = list(cases) if cases is not None else list(dataset.cases)
    out: list[EditProfile] = []
    for case in chosen:
        gen = generations.get(case.case_id)
        if gen is None:
            continue
        out.append(edit_profile(gen, case, dataset.panel, k=k))
    return out


def decoded_edit_accuracy(
    full_predictions: np.ndarray,
    mean_shift_predictions: np.ndarray,
    cases: Sequence[PerturbationCase],
) -> np.ndarray:
    """Edit accuracy measured *through the decoder*: D3 minus D2 vs true residual.

    This is the honest version of the Sec. 3 question once arms D2 and D3 have
    both been run, because it compares like with like: both terms have passed
    through the same decoder, so what is left is the LM's contribution on the
    scale the metric is actually computed on.
    """
    full = np.atleast_2d(np.asarray(full_predictions, dtype=float))
    base = np.atleast_2d(np.asarray(mean_shift_predictions, dtype=float))
    if full.shape != base.shape:
        raise ValueError(f"shape mismatch: {full.shape} vs {base.shape}")
    if full.shape[0] != len(cases):
        raise ValueError(f"{full.shape[0]} predictions vs {len(cases)} cases")
    decoded_edit = full - base
    return np.array(
        [pearson(decoded_edit[i], cases[i].true_residual()) for i in range(len(cases))]
    )
