"""Credit decomposition: floor, ceiling, and the LM credit fraction.

This is the deliverable (spec.md Sec. 1.1).  Three anchored quantities per
dataset::

    decoder floor    metric with no perturbation-specific signal in the input (D6)
    decoder ceiling  metric with ground-truth DE ranking as input       (D7)
    credit fraction  (full_system - floor) / (ceiling - floor)          (D3)

Two things this module refuses to do quietly:

* **Divide by a degenerate band.**  If ceiling and floor are statistically
  indistinguishable, the credit fraction is not a small number or a large one --
  it is undefined, and per the Phase 1 gate it means the decoder cannot express
  perturbation-specific signal at all, which becomes the paper immediately.
  :attr:`CreditDecomposition.band_degenerate` says so and the fraction is NaN.
* **Report a fraction without an interval.**  The confidence interval comes from
  resampling perturbations *jointly* across arms and recomputing the whole ratio
  on each draw, so correlated arm scores do not inflate precision.

The preregistered interpretation thresholds of Sec. 7.4 are encoded in
:class:`InterpretationThresholds` and evaluated by
:meth:`CreditDecomposition.interpretation`, so the conclusion cannot drift after
the fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ..eval.bootstrap import (
    DEFAULT_N_BOOT,
    Estimate,
    NestedEstimate,
    bootstrap_over_perturbations,
    paired_difference,
)
from ..eval.metrics import pearson

__all__ = [
    "InterpretationThresholds",
    "CreditDecomposition",
    "decompose",
    "cross_dataset_contrast",
]


def _nanmean(x: np.ndarray) -> float:
    with np.errstate(invalid="ignore"):
        return float("nan") if np.all(np.isnan(x)) else float(np.nanmean(x))


@dataclass(frozen=True)
class InterpretationThresholds:
    """Sec. 7.4, preregistered so the conclusion cannot drift."""

    d2_recovery_is_substantial: float = 0.80
    close_band_fraction: float = 0.10
    degenerate_band_absolute: float = 0.02
    alpha: float = 0.05


@dataclass
class CreditDecomposition:
    """Floor, ceiling, full system, and where the LM sits between them."""

    dataset: str
    metric_definition_id: str
    d1: Estimate
    d2: Estimate
    d3: Estimate
    floor: Estimate | NestedEstimate
    ceiling: Estimate | NestedEstimate
    credit_fraction: Estimate
    d2_recovery: Estimate
    thresholds: InterpretationThresholds = field(default_factory=InterpretationThresholds)
    apparent_gap: float | None = None
    n_perturbations: int = 0
    null_effect_fraction: float = float("nan")
    seed_warning: str = ""
    notes: str = ""
    # Shuffle arms, supplied when available so the fourth Sec. 7.4 threshold can
    # be evaluated. Paired differences against D3, not point estimates.
    d4_vs_d3: Estimate | None = None
    d5_vs_d3: Estimate | None = None
    #: Paired bootstrap of (ceiling - floor); the band's own interval.
    band: Estimate | None = None

    # -- derived quantities --------------------------------------------
    @property
    def band_width(self) -> float:
        return float(self.ceiling.point - self.floor.point)

    @property
    def band_degenerate(self) -> bool:
        """Ceiling indistinguishable from floor -> the fraction is undefined.

        Resolved by a **paired** test on the band, not by asking whether the
        floor's and ceiling's marginal intervals overlap.  Both arms are scored
        on the same perturbations, so their marginal intervals share most of
        their variance; requiring them to be disjoint is a far stricter
        criterion than testing the difference, and would declare a clearly real
        band degenerate.  Seed variance is not folded in here -- it is reported
        separately on the floor and ceiling estimates, per Sec. 7.3.
        """
        if abs(self.band_width) <= self.thresholds.degenerate_band_absolute:
            return True
        if self.band is not None:
            return not self.band.excludes_zero
        # No paired band available: fall back to the conservative marginal test.
        return not (self.ceiling.lo > self.floor.hi)

    @property
    def measured_gap(self) -> float:
        """D3 minus D1 on our own split -- the gap we actually measured."""
        return float(self.d3.point - self.d1.point)

    @property
    def ceiling_saturated(self) -> bool:
        """D7 close to D3: the decoder, not the LM, is the binding constraint."""
        if not np.isfinite(self.band_width) or self.band_width == 0:
            return False
        return (self.ceiling.point - self.d3.point) <= (
            self.thresholds.close_band_fraction * abs(self.band_width)
        )

    @property
    def floor_saturated(self) -> bool:
        """D6 close to D3: the metric is dominated by dataset marginals."""
        if not np.isfinite(self.band_width) or self.band_width == 0:
            return False
        return (self.d3.point - self.floor.point) <= (
            self.thresholds.close_band_fraction * abs(self.band_width)
        )

    @property
    def shuffle_verdict(self) -> str | None:
        """Sec. 7.4's fourth reading, from the D4 and D5 shuffle arms.

        Returns ``set_not_ranking`` when ordering can be destroyed without cost
        but identity cannot, ``ranking_matters`` when ordering does cost, and
        ``identity_irrelevant`` when even identity does not. ``None`` when the
        shuffle arms were not supplied.
        """
        if self.d4_vs_d3 is None or self.d5_vs_d3 is None:
            return None
        d4_same = not self.d4_vs_d3.excludes_zero
        d5_lower = self.d5_vs_d3.excludes_zero and self.d5_vs_d3.point < 0
        if d4_same and d5_lower:
            return "set_not_ranking"
        if self.d4_vs_d3.excludes_zero and self.d4_vs_d3.point < 0:
            return "ranking_matters"
        if not d5_lower:
            return "identity_irrelevant"
        return None

    @property
    def decoding_is_lossy(self) -> bool:
        """True when the decoded full system fails to beat the raw baseline.

        If D3 does not exceed D1, passing the LM's list through the decoder has
        destroyed information relative to simply reporting the mean shift. The
        "recovery fraction" is then a ratio over a non-positive denominator and
        means nothing, so it is suppressed rather than printed.
        """
        return self.measured_gap <= self.thresholds.degenerate_band_absolute

    def interpretation(self) -> list[str]:
        """The preregistered readings of Sec. 7.4 that this result triggers."""
        out: list[str] = []
        t = self.thresholds
        if self.band_degenerate:
            out.append(
                "PHASE 1 GATE: decoder ceiling is not resolvably above the floor. The "
                "decoder cannot express perturbation-specific signal, so the entire "
                "metric is suspect independent of any model. This becomes the paper."
            )
            return out
        if self.decoding_is_lossy:
            out.append(
                f"The decoded full system (D3 = {self.d3.point:+.4f}) does not beat the "
                f"raw undecoded baseline (D1 = {self.d1.point:+.4f}) on this split, so "
                "there is no positive gap for D2 to recover and the recovery fraction is "
                "undefined. Reported as-is: on this split, decoding the LM's list costs "
                "more than it adds relative to reporting the mean shift directly."
            )
        elif (
            np.isfinite(self.d2_recovery.point)
            and self.d2_recovery.point >= t.d2_recovery_is_substantial
        ):
            out.append(
                f"D2 recovers {self.d2_recovery.point:.0%} of D3's delta over D1 "
                f"(threshold {t.d2_recovery_is_substantial:.0%}): the headline number is "
                "substantially a decoder result. State it plainly."
            )
        if self.floor_saturated:
            out.append(
                "Decoder floor (D6) is close to the full system (D3): the metric is "
                "dominated by dataset marginals and the benchmark is weak, independent "
                "of any model."
            )
        if self.ceiling_saturated:
            out.append(
                "Decoder ceiling (D7) is close to the full system (D3): the LM is "
                "already saturating what the decoder can express, and the decoder -- not "
                "the LM -- is the binding constraint. This flips the engineering "
                "recommendation entirely."
            )
        if self.shuffle_verdict == "set_not_ranking":
            out.append(
                "D4 is indistinguishable from D3 while D5 falls well below it: gene "
                "identity matters, fine-grained ranking does not. The LM's useful output "
                "is a SET, not a ranking -- which means a much smaller model could "
                "produce it."
            )
        elif self.shuffle_verdict == "ranking_matters":
            out.append(
                "D4 falls below D3: the rank order of the emitted list carries signal "
                "beyond its sign partition, so the output is a genuine ranking."
            )
        elif self.shuffle_verdict == "identity_irrelevant":
            out.append(
                "D5 is indistinguishable from D3: expression-matched random genes score "
                "as well as the LM's own, so gene identity is not what the decoder is "
                "using. Treat any identity-level claim about this system with suspicion."
            )
        if not out:
            out.append(
                "No preregistered threshold fired: the LM occupies a middle portion of "
                "the floor-ceiling band. Report the fraction with its interval."
            )
        if self.seed_warning:
            out.append(self.seed_warning)
        return out

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "metric_definition_id": self.metric_definition_id,
            "n_perturbations": self.n_perturbations,
            "null_effect_fraction": self.null_effect_fraction,
            "apparent_gap": self.apparent_gap,
            "measured_gap": self.measured_gap,
            "band_width": self.band_width,
            "band": self.band.to_dict() if self.band else None,
            "band_degenerate": self.band_degenerate,
            "floor_saturated": self.floor_saturated,
            "ceiling_saturated": self.ceiling_saturated,
            "arms": {
                "D1": self.d1.to_dict(),
                "D2": self.d2.to_dict(),
                "D3": self.d3.to_dict(),
                "D6_floor": self.floor.to_dict(),
                "D7_ceiling": self.ceiling.to_dict(),
            },
            "credit_fraction": self.credit_fraction.to_dict(),
            "d2_recovery": self.d2_recovery.to_dict(),
            "decoding_is_lossy": self.decoding_is_lossy,
            "shuffle_verdict": self.shuffle_verdict,
            "d4_vs_d3": self.d4_vs_d3.to_dict() if self.d4_vs_d3 else None,
            "d5_vs_d3": self.d5_vs_d3.to_dict() if self.d5_vs_d3 else None,
            "interpretation": self.interpretation(),
            "notes": self.notes,
        }

    def band_plot_row(self) -> dict:
        """One row of the Sec. 10 band plot."""
        return {
            "dataset": self.dataset,
            "floor": self.floor.point,
            "ceiling": self.ceiling.point,
            "d1": self.d1.point,
            "d2": self.d2.point,
            "d3": self.d3.point,
            "credit_fraction": self.credit_fraction.point,
            "credit_fraction_lo": self.credit_fraction.lo,
            "credit_fraction_hi": self.credit_fraction.hi,
        }


def _joint_bootstrap_ratio(
    numer_arm: np.ndarray,
    floor_values: np.ndarray,
    ceiling_values: np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float,
    degenerate_abs: float,
    label: str,
) -> Estimate:
    """Bootstrap ``(mean(full) - mean(floor)) / (mean(ceiling) - mean(floor))``.

    Perturbations are resampled jointly across the three arms, which is the
    whole point: the arms are scored on the same perturbations, so their errors
    are correlated and an independent-resampling interval would be too narrow.
    """
    n = numer_arm.shape[0]
    if not (floor_values.shape[0] == ceiling_values.shape[0] == n):
        raise ValueError("credit-fraction arms must be scored on the same perturbations")
    if n == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), float("nan"), 0, n_boot, 0, alpha, label)

    def ratio(full: np.ndarray, flo: np.ndarray, ceil: np.ndarray) -> float:
        band = _nanmean(ceil) - _nanmean(flo)
        if not np.isfinite(band) or abs(band) <= degenerate_abs:
            return float("nan")
        return (_nanmean(full) - _nanmean(flo)) / band

    point = ratio(numer_arm, floor_values, ceiling_values)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draws[b] = ratio(numer_arm[idx], floor_values[idx], ceiling_values[idx])
    finite = draws[np.isfinite(draws)]
    if finite.size < max(10, n_boot // 100):
        return Estimate(point, float("nan"), float("nan"), float("nan"), n, n_boot, 0, alpha, label)
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(
        point=point,
        lo=float(lo),
        hi=float(hi),
        se=float(np.std(finite, ddof=1)),
        n=n,
        n_boot=n_boot,
        n_nan=int(n_boot - finite.size),
        alpha=alpha,
        label=label,
    )


def decompose(
    dataset: str,
    per_perturbation: Mapping[str, np.ndarray],
    metric_definition_id: str = "unverified-draft",
    floor_by_seed: Mapping[int, np.ndarray] | None = None,
    ceiling_by_seed: Mapping[int, np.ndarray] | None = None,
    thresholds: InterpretationThresholds | None = None,
    apparent_gap: float | None = None,
    null_effect_fraction: float = float("nan"),
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    notes: str = "",
    shuffle_arms: Mapping[str, np.ndarray] | None = None,
) -> CreditDecomposition:
    """Build the decomposition from per-perturbation score vectors.

    ``per_perturbation`` must contain ``D1``, ``D2``, ``D3``, ``D6`` and ``D7``,
    each an array of per-perturbation scores on the *same* perturbations in the
    same order.  When a retrained arm was run across seeds, also pass
    ``floor_by_seed`` / ``ceiling_by_seed`` so the seed variance component is
    reported (Sec. 7.3).
    """
    thresholds = thresholds or InterpretationThresholds()
    required = ("D1", "D2", "D3", "D6", "D7")
    missing = [a for a in required if a not in per_perturbation]
    if missing:
        raise KeyError(
            f"credit decomposition needs arms {required}; missing {missing}. "
            "These are the four anchors plus the baseline (spec.md Sec. 4)."
        )
    arrays = {a: np.asarray(per_perturbation[a], dtype=float) for a in required}
    lengths = {a: v.shape[0] for a, v in arrays.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"arms disagree on perturbation count: {lengths}")
    n = next(iter(lengths.values()))

    alpha = thresholds.alpha
    d1 = bootstrap_over_perturbations(arrays["D1"], n_boot, seed, alpha, label="D1")
    d2 = bootstrap_over_perturbations(arrays["D2"], n_boot, seed + 1, alpha, label="D2")
    d3 = bootstrap_over_perturbations(arrays["D3"], n_boot, seed + 2, alpha, label="D3")

    seed_warning = ""
    if floor_by_seed:
        from ..eval.bootstrap import nested_bootstrap

        floor: Estimate | NestedEstimate = nested_bootstrap(
            floor_by_seed, n_boot, seed + 3, alpha, label="D6_floor"
        )
    else:
        floor = bootstrap_over_perturbations(arrays["D6"], n_boot, seed + 3, alpha, label="D6_floor")
    if ceiling_by_seed:
        from ..eval.bootstrap import nested_bootstrap

        ceiling: Estimate | NestedEstimate = nested_bootstrap(
            ceiling_by_seed, n_boot, seed + 4, alpha, label="D7_ceiling"
        )
    else:
        ceiling = bootstrap_over_perturbations(
            arrays["D7"], n_boot, seed + 4, alpha, label="D7_ceiling"
        )

    for est, name in ((floor, "floor (D6)"), (ceiling, "ceiling (D7)")):
        if isinstance(est, NestedEstimate) and est.seed_dominates:
            seed_warning = (
                f"SEED VARIANCE DOMINATES for {name}: training-seed SD "
                f"({est.seed_sd:.4f}) exceeds perturbation-sampling SD "
                f"({est.perturbation_sd:.4f}), {est.seed_variance_share:.0%} of total "
                "variance. Report this prominently: it means published single-run "
                "decoder numbers are not reliable (spec.md Sec. 13)."
            )

    credit = _joint_bootstrap_ratio(
        arrays["D3"],
        arrays["D6"],
        arrays["D7"],
        n_boot=n_boot,
        seed=seed + 5,
        alpha=alpha,
        degenerate_abs=thresholds.degenerate_band_absolute,
        label="LM credit fraction",
    )

    # D2's recovery of D3's delta over D1 -- the Sec. 7.4 "substantially a
    # decoder result" test, bootstrapped with the same joint resampling.
    recovery = _joint_bootstrap_ratio(
        arrays["D2"],
        arrays["D1"],
        arrays["D3"],
        n_boot=n_boot,
        seed=seed + 6,
        alpha=alpha,
        degenerate_abs=thresholds.degenerate_band_absolute,
        label="D2 recovery of D3 delta over D1",
    )

    band = paired_difference(
        arrays["D7"], arrays["D6"], n_boot=n_boot, seed=seed + 9, alpha=alpha,
        label="ceiling - floor",
    )

    d4_vs_d3 = d5_vs_d3 = None
    if shuffle_arms:
        if "D4" in shuffle_arms:
            d4_vs_d3 = paired_difference(
                np.asarray(shuffle_arms["D4"], dtype=float), arrays["D3"],
                n_boot=n_boot, seed=seed + 7, alpha=alpha, label="D4 - D3",
            )
        if "D5" in shuffle_arms:
            d5_vs_d3 = paired_difference(
                np.asarray(shuffle_arms["D5"], dtype=float), arrays["D3"],
                n_boot=n_boot, seed=seed + 8, alpha=alpha, label="D5 - D3",
            )

    return CreditDecomposition(
        dataset=dataset,
        metric_definition_id=metric_definition_id,
        d4_vs_d3=d4_vs_d3,
        d5_vs_d3=d5_vs_d3,
        band=band,
        d1=d1,
        d2=d2,
        d3=d3,
        floor=floor,
        ceiling=ceiling,
        credit_fraction=credit,
        d2_recovery=recovery,
        thresholds=thresholds,
        apparent_gap=apparent_gap,
        n_perturbations=n,
        null_effect_fraction=null_effect_fraction,
        seed_warning=seed_warning,
        notes=notes,
    )


def cross_dataset_contrast(
    decompositions: Sequence[CreditDecomposition],
) -> dict:
    """The central hypothesis of Sec. 1.2, as a number.

    > The apparent gap over baseline does not track the LM credit fraction.

    Under the null that the field's ranking is right, apparent gap and credit
    fraction should be strongly positively correlated.  A weak or negative
    correlation is the paper's result.  Reported with n, because with three
    datasets a correlation is a sketch, not evidence -- which is why Sec. 6's
    minimum viable scope is three and the full scope is five.
    """
    usable = [
        d
        for d in decompositions
        if d.apparent_gap is not None
        and np.isfinite(d.credit_fraction.point)
        and not d.band_degenerate
    ]
    gaps = np.array([d.apparent_gap for d in usable], dtype=float)
    fractions = np.array([d.credit_fraction.point for d in usable], dtype=float)
    correlation = pearson(gaps, fractions) if len(usable) >= 2 else float("nan")
    return {
        "n_datasets": len(usable),
        "n_excluded": len(decompositions) - len(usable),
        "excluded": [
            d.dataset
            for d in decompositions
            if d not in usable
        ],
        "apparent_gap": {d.dataset: d.apparent_gap for d in usable},
        "credit_fraction": {d.dataset: d.credit_fraction.point for d in usable},
        "correlation": correlation,
        "hypothesis": (
            "Sec. 1.2: the apparent gap over baseline does not track the LM credit "
            "fraction. A correlation near zero or negative supports it; a strong "
            "positive correlation refutes it."
        ),
        "underpowered": len(usable) < 3,
    }
