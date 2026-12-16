"""Null validation -- "verify the nulls are actually null" (Sec. 4.1).

Two things must hold at once, and checking only one of them is the common
failure:

1. **Specificity destroyed** -- but *which* specificity depends on the arm, and
   this is the easiest thing in the file to get wrong.  D4 keeps gene identities
   and signs by design and destroys only the ordering, so it is checked for
   residual rank agreement with the original list.  D5 replaces identities, so
   it is checked for residual per-perturbation identity information, comparing
   its overlap with its own truth against a mismatched truth.  That comparison
   excludes the original list's genes from both sides: a matched draw that
   avoids re-picking the original genes is otherwise *anti*-informative about
   its own perturbation and would fail a test it ought to pass.
2. **Aggregate statistics preserved.**  Length, up/down counts, and the
   baseline-expression and detection-rate profiles of the list must match the
   original.  A null that also changes these is testing two things at once.

:func:`validate_nulls` returns a report with both, and :meth:`NullReport.require_valid`
raises -- the point being that a failed null should stop the arm, not appear in
a table with a caveat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..eval.metrics import rank_correlation
from ..types import Dataset, GenePanel, GeneRanking, PerturbationCase
from .matched import MatchReport

__all__ = ["NullCheck", "NullReport", "validate_nulls"]


@dataclass
class NullCheck:
    """One named check with its measured value and tolerance."""

    name: str
    value: float
    tolerance: float
    passed: bool
    detail: str = ""

    def __str__(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return f"[{verdict}] {self.name}: {self.value:.4g} (tol {self.tolerance:.4g}) {self.detail}"


@dataclass
class NullReport:
    """Verdict for one arm's null construction."""

    arm: str
    kind: str
    n_realizations: int
    checks: list[NullCheck] = field(default_factory=list)
    match_report: MatchReport | None = None

    @property
    def valid(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[NullCheck]:
        return [c for c in self.checks if not c.passed]

    def require_valid(self) -> None:
        if not self.valid:
            lines = "\n  ".join(str(c) for c in self.failures)
            raise RuntimeError(
                f"null construction for arm {self.arm!r} ({self.kind}) is not valid:\n"
                f"  {lines}\n"
                "Sec. 4.1 requires nulls be validated before use: a shuffle must "
                "destroy per-perturbation specificity while preserving aggregate "
                "list statistics."
            )

    def summary(self) -> str:
        head = f"{self.arm} ({self.kind}, n={self.n_realizations}): " + (
            "valid" if self.valid else "INVALID"
        )
        return "\n".join([head, *(f"  {c}" for c in self.checks)])


def _profile(ranking: GeneRanking, panel: GenePanel, bins: np.ndarray, n_bins: int) -> np.ndarray:
    """Normalised histogram of a list's genes over the given bin assignment."""
    hist = np.zeros(n_bins, dtype=float)
    n = 0
    for gene in ranking.genes:
        idx = panel.maybe_index(gene)
        if idx is None:
            continue
        hist[int(bins[idx])] += 1
        n += 1
    return hist / n if n else hist


def _topk_jaccard(a: GeneRanking, b: GeneRanking, k: int) -> float:
    sa, sb = set(a.genes[:k]), set(b.genes[:k])
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def validate_nulls(
    arm: str,
    kind: str,
    originals: Sequence[GeneRanking],
    nulls: Sequence[Sequence[GeneRanking]],
    cases: Sequence[PerturbationCase],
    dataset: Dataset,
    k: int = 50,
    n_bins: int = 10,
    specificity_tolerance: float = 0.02,
    order_tolerance: float = 0.20,
    profile_tolerance: float = 0.10,
    fallback_tolerance: float = 0.10,
    match_report: MatchReport | None = None,
    expect_identity_preserved: bool = False,
) -> NullReport:
    """Validate a set of null realizations against both Sec. 4.1 requirements.

    ``nulls[i]`` are the realizations for ``originals[i]`` / ``cases[i]``.
    """
    if not (len(originals) == len(nulls) == len(cases)):
        raise ValueError("originals, nulls and cases must be the same length")
    panel = dataset.panel
    expr_bins = panel.expression_deciles(n_bins)
    det_bins = panel.detection_deciles(n_bins)
    n_real = min((len(r) for r in nulls), default=0)

    report = NullReport(arm=arm, kind=kind, n_realizations=n_real, match_report=match_report)

    # --- 1. specificity destroyed -------------------------------------
    # D4 and D5 destroy different things, so they need different tests. Applying
    # one test to both is wrong in both directions: D4 preserves gene identity
    # by design, and D5 preserves nothing about the ordering.
    if expect_identity_preserved:
        # D4: identities and signs are kept, so the thing that must be gone is
        # RANK agreement with the original ordering. Gene sets are identical,
        # which makes rank correlation against the original a clean measurement
        # of exactly the information the shuffle is meant to remove.
        residual_order = [
            abs(rank_correlation(null, orig))
            for orig, realizations in zip(originals, nulls)
            for null in realizations
        ]
        value = float(np.mean(residual_order)) if residual_order else 0.0
        report.checks.append(
            NullCheck(
                name="order_specificity_destroyed",
                value=value,
                tolerance=order_tolerance,
                passed=value <= order_tolerance,
                detail="mean |rank correlation| with the original ordering",
            )
        )
    else:
        # D5: identities are replaced, so per-perturbation identity information
        # must be gone. The comparison is made exclusion-fair -- genes from the
        # original list are removed from BOTH truths -- because a matched draw
        # that avoids the original list would otherwise look anti-informative
        # about its own perturbation and fail a test it should pass.
        own: list[float] = []
        other: list[float] = []
        for i, realizations in enumerate(nulls):
            excluded = set(originals[i].genes)
            truth_own = cases[i].true_ranking(panel).restrict_to(
                [g for g in panel.genes if g not in excluded]
            ).truncate(k)
            truth_other = cases[(i + 1) % len(cases)].true_ranking(panel).restrict_to(
                [g for g in panel.genes if g not in excluded]
            ).truncate(k)
            for null in realizations:
                own.append(_topk_jaccard(null, truth_own, k))
                other.append(_topk_jaccard(null, truth_other, k))
        specificity = float(np.mean(own) - np.mean(other)) if own else 0.0
        report.checks.append(
            NullCheck(
                name="identity_specificity_destroyed",
                value=abs(specificity),
                tolerance=specificity_tolerance,
                passed=abs(specificity) <= specificity_tolerance,
                detail=(
                    f"(own {np.mean(own):.4g} vs mismatched {np.mean(other):.4g}, "
                    "original genes excluded from both)"
                )
                if own
                else "",
            )
        )

    # --- 2. aggregate statistics preserved ----------------------------
    len_dev, sign_dev, expr_dev, det_dev = [], [], [], []
    for orig, realizations in zip(originals, nulls):
        orig_expr = _profile(orig, panel, expr_bins, n_bins)
        orig_det = _profile(orig, panel, det_bins, n_bins)
        n_up_o, n_down_o = orig.sign_counts
        for null in realizations:
            len_dev.append(abs(len(null) - len(orig)))
            n_up_n, n_down_n = null.sign_counts
            sign_dev.append(abs(n_up_n - n_up_o) + abs(n_down_n - n_down_o))
            expr_dev.append(
                float(np.abs(_profile(null, panel, expr_bins, n_bins) - orig_expr).sum() / 2)
            )
            det_dev.append(
                float(np.abs(_profile(null, panel, det_bins, n_bins) - orig_det).sum() / 2)
            )

    report.checks.append(
        NullCheck("length_preserved", float(np.mean(len_dev)) if len_dev else 0.0, 0.0,
                  (float(np.mean(len_dev)) if len_dev else 0.0) <= 0.0)
    )
    report.checks.append(
        NullCheck("sign_counts_preserved", float(np.mean(sign_dev)) if sign_dev else 0.0, 0.0,
                  (float(np.mean(sign_dev)) if sign_dev else 0.0) <= 0.0)
    )
    report.checks.append(
        NullCheck(
            "expression_profile_preserved",
            float(np.mean(expr_dev)) if expr_dev else 0.0,
            profile_tolerance,
            (float(np.mean(expr_dev)) if expr_dev else 0.0) <= profile_tolerance,
            detail="total-variation distance over expression deciles",
        )
    )
    report.checks.append(
        NullCheck(
            "detection_profile_preserved",
            float(np.mean(det_dev)) if det_dev else 0.0,
            profile_tolerance,
            (float(np.mean(det_dev)) if det_dev else 0.0) <= profile_tolerance,
            detail="total-variation distance over detection deciles",
        )
    )

    # --- 3. the null actually changed something -----------------------
    # A "null" identical to the original is not a null. D4 preserves identities
    # by construction, so there we require the ORDER to have changed instead.
    identity_overlap = float(
        np.mean(
            [
                len(set(null.genes) & set(orig.genes)) / max(len(orig), 1)
                for orig, realizations in zip(originals, nulls)
                for null in realizations
            ]
        )
        if n_real
        else 0.0
    )
    if expect_identity_preserved:
        order_changed = float(
            np.mean(
                [
                    float(null.genes != orig.genes)
                    for orig, realizations in zip(originals, nulls)
                    for null in realizations
                ]
            )
            if n_real
            else 0.0
        )
        report.checks.append(
            NullCheck(
                "order_actually_shuffled",
                1.0 - order_changed,
                0.2,
                (1.0 - order_changed) <= 0.2,
                detail="fraction of realizations identical in order to the original",
            )
        )
    else:
        report.checks.append(
            NullCheck(
                "identities_actually_replaced",
                identity_overlap,
                0.2,
                identity_overlap <= 0.2,
                detail="fraction of original genes still present",
            )
        )

    # --- 4. matching quality ------------------------------------------
    if match_report is not None:
        report.checks.append(
            NullCheck(
                "match_fallback_rate",
                match_report.fallback_fraction,
                fallback_tolerance,
                match_report.fallback_fraction <= fallback_tolerance,
                detail="fraction of draws that fell back to a coarser bin",
            )
        )

    return report
