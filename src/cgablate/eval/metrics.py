"""Metrics, with the Pearson delta definition held as explicit configuration.

Standing rule 4 (Sec. 0): *match the published metric exactly* -- same delta
definition, same gene set, same normalisation -- so arm D3 is directly
comparable to published numbers.  Sec. 13 calls a metric mismatch the project's
most dangerous silent failure.

So the definition is not a formula buried in a function.  It is
:class:`PearsonDeltaSpec`: a named, hashable object carrying every choice that
could differ, with ``verified_against_model_card`` defaulting to ``False``.
:func:`pearson_delta` warns while that flag is unset, and the flag is only
supposed to be set by the Phase 0 reproduction script once it has matched at
least two model-card values to a stated tolerance.

All metrics return **per-perturbation** arrays.  Means are taken by the
bootstrap layer, never here -- Sec. 7.2 requires reporting distributions, and a
function that returns only a mean makes that impossible.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..provenance import hash_obj
from ..types import GenePanel, GeneRanking, PerturbationCase

__all__ = [
    "PearsonDeltaSpec",
    "pearson_delta",
    "pearson_delta_from_cases",
    "topk_jaccard",
    "signed_recall",
    "direction_accuracy",
    "mae",
    "rank_correlation",
    "null_effect_fraction",
    "pearson",
]

GENE_SETS = ("all", "true_top_k", "predicted_top_k", "union_top_k", "nonzero_truth")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation, returning NaN for a degenerate input.

    A zero-variance vector has no defined correlation.  Returning NaN (rather
    than 0.0) keeps those cases visible and countable instead of silently
    dragging a mean toward zero -- which matters on the low-signal datasets
    Sec. 7.2 warns about.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size < 2:
        return float("nan")
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(a_c, b_c) / denom)


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks, so Spearman is well defined on tied lists."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.shape[0], dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(_rankdata(a), _rankdata(b))


@dataclass(frozen=True)
class PearsonDeltaSpec:
    """Every choice that could make our Pearson delta differ from the published one.

    ``gene_set``
        ``all``             every gene in the panel
        ``true_top_k``      the k genes with largest ``|true delta|``
        ``predicted_top_k`` the k genes with largest ``|predicted delta|``
        ``union_top_k``     union of the two above
        ``nonzero_truth``   genes whose true delta is non-zero
    ``normalization``
        ``none`` or ``zscore`` (standardise both vectors over the gene set first)
    ``delta_definition``
        What "delta" means.  ``lfc`` treats the prediction as already a
        log-fold-change relative to control; ``vs_control`` subtracts a supplied
        control vector first.  Phase 0 must determine which the model card uses.
    """

    gene_set: str = "all"
    k: int = 100
    normalization: str = "none"
    delta_definition: str = "lfc"
    drop_nan_cases: bool = False
    definition_id: str = "unverified-draft"
    verified_against_model_card: bool = False
    tolerance: float = 0.01
    notes: str = ""

    def __post_init__(self) -> None:
        if self.gene_set not in GENE_SETS:
            raise ValueError(f"gene_set must be one of {GENE_SETS}, got {self.gene_set!r}")
        if self.normalization not in ("none", "zscore"):
            raise ValueError("normalization must be 'none' or 'zscore'")
        if self.delta_definition not in ("lfc", "vs_control"):
            raise ValueError("delta_definition must be 'lfc' or 'vs_control'")

    @property
    def fingerprint(self) -> str:
        return hash_obj(self)


def _gene_mask(pred: np.ndarray, truth: np.ndarray, spec: PearsonDeltaSpec) -> np.ndarray:
    n = truth.shape[0]
    if spec.gene_set == "all":
        return np.ones(n, dtype=bool)
    if spec.gene_set == "nonzero_truth":
        return truth != 0.0
    k = min(spec.k, n)
    mask = np.zeros(n, dtype=bool)
    if spec.gene_set in ("true_top_k", "union_top_k"):
        mask[np.argsort(-np.abs(truth), kind="stable")[:k]] = True
    if spec.gene_set in ("predicted_top_k", "union_top_k"):
        mask[np.argsort(-np.abs(pred), kind="stable")[:k]] = True
    return mask


def _normalize(vec: np.ndarray, spec: PearsonDeltaSpec) -> np.ndarray:
    if spec.normalization == "zscore":
        sd = vec.std()
        return (vec - vec.mean()) / sd if sd > 0 else vec - vec.mean()
    return vec


def pearson_delta(
    predictions: np.ndarray,
    truth: np.ndarray,
    spec: PearsonDeltaSpec | None = None,
    control: np.ndarray | None = None,
    warn_unverified: bool = True,
) -> np.ndarray:
    """Per-perturbation Pearson delta.

    ``predictions`` and ``truth`` are ``(n_cases, n_genes)``.  Returns one value
    per case, NaN where the correlation is undefined.
    """
    spec = spec or PearsonDeltaSpec()
    if warn_unverified and not spec.verified_against_model_card:
        warnings.warn(
            f"Pearson delta spec {spec.definition_id!r} is not verified against the "
            "model card (spec.md standing rule 4 / Phase 0 gate). Numbers are not "
            "comparable to published values until scripts/reproduce_modelcard.py passes.",
            stacklevel=2,
        )
    predictions = np.atleast_2d(np.asarray(predictions, dtype=float))
    truth = np.atleast_2d(np.asarray(truth, dtype=float))
    if predictions.shape != truth.shape:
        raise ValueError(f"shape mismatch: {predictions.shape} vs {truth.shape}")

    if spec.delta_definition == "vs_control":
        if control is None:
            raise ValueError("delta_definition='vs_control' requires a control vector")
        predictions = predictions - control
        truth = truth - control

    out = np.empty(predictions.shape[0], dtype=float)
    for i in range(predictions.shape[0]):
        mask = _gene_mask(predictions[i], truth[i], spec)
        if mask.sum() < 2:
            out[i] = float("nan")
            continue
        p = _normalize(predictions[i][mask], spec)
        t = _normalize(truth[i][mask], spec)
        out[i] = pearson(p, t)
    return out


def pearson_delta_from_cases(
    predictions: np.ndarray,
    cases: Sequence[PerturbationCase],
    spec: PearsonDeltaSpec | None = None,
    warn_unverified: bool = True,
) -> np.ndarray:
    truth = np.stack([c.true_lfc for c in cases])
    return pearson_delta(predictions, truth, spec, warn_unverified=warn_unverified)


# --------------------------------------------------------------------------
# Top-k DE metrics (Sec. 7.1)
# --------------------------------------------------------------------------


def topk_jaccard(pred: GeneRanking, truth: GeneRanking, k: int = 50) -> float:
    a, b = set(pred.genes[:k]), set(truth.genes[:k])
    union = a | b
    return len(a & b) / len(union) if union else float("nan")


def signed_recall(pred: GeneRanking, truth: GeneRanking, k: int = 50) -> float:
    """Fraction of true top-k DE genes recovered *with the right sign*."""
    truth_signs = dict(zip(truth.genes[:k], truth.signs[:k]))
    if not truth_signs:
        return float("nan")
    pred_signs = dict(zip(pred.genes[:k], pred.signs[:k]))
    hits = sum(
        1 for g, s in truth_signs.items() if pred_signs.get(g) == s
    )
    return hits / len(truth_signs)


def direction_accuracy(
    prediction: np.ndarray, case: PerturbationCase, panel: GenePanel, k: int = 50
) -> float:
    """Sign agreement on the true top-k DE genes (Sec. 7.1)."""
    truth = case.true_lfc
    idx = np.argsort(-np.abs(truth), kind="stable")[:k]
    idx = idx[truth[idx] != 0.0]
    if idx.size == 0:
        return float("nan")
    return float(np.mean(np.sign(prediction[idx]) == np.sign(truth[idx])))


def mae(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(prediction) - np.asarray(truth))))


def rank_correlation(a: GeneRanking, b: GeneRanking) -> float:
    """Spearman between two rankings over the union of their genes.

    Genes absent from a list are tied at one past its end, which is the
    documented convention here: it treats "not mentioned" as uniformly least
    salient rather than dropping the gene, so that a short list is penalised for
    its omissions instead of being scored only where it happened to speak.
    """
    union = list(dict.fromkeys(list(a.genes) + list(b.genes)))
    if len(union) < 2:
        return float("nan")
    rank_a, rank_b = a.rank_of(), b.rank_of()
    va = np.array([rank_a.get(g, len(a)) for g in union], dtype=float)
    vb = np.array([rank_b.get(g, len(b)) for g in union], dtype=float)
    return spearman(va, vb)


def null_effect_fraction(cases: Sequence[PerturbationCase], threshold: float = 1e-8) -> float:
    """Fraction of perturbations with effectively null true effects (Sec. 7.2).

    Required alongside every mean: "a mean driven by a tail is a different claim
    from a mean driven by the body."
    """
    if not cases:
        return float("nan")
    return float(np.mean([c.effect_size() <= threshold for c in cases]))
