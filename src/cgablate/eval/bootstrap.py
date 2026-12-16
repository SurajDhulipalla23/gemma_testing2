"""Resampling and multiple-comparison control (spec.md Sec. 7.3).

Three rules from the spec drive this module:

1. **Bootstrap over perturbations, never over cells.**  Cells within a
   perturbation are not independent, so a cell-level bootstrap would report
   intervals far too narrow.  The unit of resampling here is always the
   perturbation, and there is no function that takes cells.
2. **Retrained arms have two variance sources.**  Perturbation sampling and
   training seed.  :func:`nested_bootstrap` reports them *separately*, and
   :attr:`NestedEstimate.seed_dominates` is the flag Sec. 7.3 asks to surface
   prominently -- if seed variance dominates, published single-run decoder
   numbers are not reliable, and that is itself the finding.
3. **Effect sizes with intervals; p-values secondary.**  Every function returns
   an interval; p-values are available but come second, Holm-corrected within
   the arm family.

Comparisons are **paired** on the perturbation: arms are evaluated on the same
split, so a paired bootstrap removes between-perturbation variance that is
common to both arms and is strictly more powerful than comparing two independent
intervals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

__all__ = [
    "Estimate",
    "NestedEstimate",
    "bootstrap_over_perturbations",
    "paired_difference",
    "nested_bootstrap",
    "holm_correct",
    "power_check",
    "DEFAULT_N_BOOT",
]

DEFAULT_N_BOOT = 2000


def _nanmean(values: np.ndarray) -> float:
    with np.errstate(invalid="ignore"):
        if np.all(np.isnan(values)):
            return float("nan")
        return float(np.nanmean(values))


@dataclass
class Estimate:
    """A point estimate with a bootstrap interval."""

    point: float
    lo: float
    hi: float
    se: float
    n: int
    n_boot: int = 0
    n_nan: int = 0
    alpha: float = 0.05
    label: str = ""

    @property
    def excludes_zero(self) -> bool:
        return (self.lo > 0.0 and self.hi > 0.0) or (self.lo < 0.0 and self.hi < 0.0)

    def __str__(self) -> str:
        return f"{self.point:.4f} [{self.lo:.4f}, {self.hi:.4f}] (n={self.n})"

    def to_dict(self) -> dict:
        return {
            "point": self.point,
            "lo": self.lo,
            "hi": self.hi,
            "se": self.se,
            "n": self.n,
            "n_boot": self.n_boot,
            "n_nan": self.n_nan,
            "alpha": self.alpha,
            "label": self.label,
        }


@dataclass
class NestedEstimate:
    """An estimate whose variance is split into its two sources."""

    point: float
    lo: float
    hi: float
    perturbation_sd: float
    seed_sd: float
    n_perturbations: int
    n_seeds: int
    per_seed_points: list[float] = field(default_factory=list)
    alpha: float = 0.05
    label: str = ""

    @property
    def total_sd(self) -> float:
        return float(np.sqrt(self.perturbation_sd**2 + self.seed_sd**2))

    @property
    def seed_dominates(self) -> bool:
        """True when training seed contributes more spread than perturbation sampling."""
        return self.seed_sd > self.perturbation_sd

    @property
    def seed_variance_share(self) -> float:
        total = self.perturbation_sd**2 + self.seed_sd**2
        return float(self.seed_sd**2 / total) if total > 0 else float("nan")

    def __str__(self) -> str:
        flag = " SEED-DOMINATED" if self.seed_dominates else ""
        return (
            f"{self.point:.4f} [{self.lo:.4f}, {self.hi:.4f}] "
            f"(n={self.n_perturbations}, {self.n_seeds} seeds; "
            f"sd_pert={self.perturbation_sd:.4f}, sd_seed={self.seed_sd:.4f}){flag}"
        )

    def to_dict(self) -> dict:
        return {
            "point": self.point,
            "lo": self.lo,
            "hi": self.hi,
            "perturbation_sd": self.perturbation_sd,
            "seed_sd": self.seed_sd,
            "total_sd": self.total_sd,
            "seed_variance_share": self.seed_variance_share,
            "seed_dominates": self.seed_dominates,
            "n_perturbations": self.n_perturbations,
            "n_seeds": self.n_seeds,
            "per_seed_points": self.per_seed_points,
            "label": self.label,
        }


def bootstrap_over_perturbations(
    values: Sequence[float] | np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
    statistic: Callable[[np.ndarray], float] = _nanmean,
    label: str = "",
) -> Estimate:
    """Percentile bootstrap of a per-perturbation score vector."""
    arr = np.asarray(values, dtype=float)
    n = arr.shape[0]
    n_nan = int(np.sum(np.isnan(arr)))
    if n == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), float("nan"), 0, n_boot, 0, alpha, label)
    if n_nan == n:
        # Every score is undefined -- e.g. arm D0 under a correlation metric,
        # where a constant prediction has no defined correlation. Resampling
        # cannot rescue that, and bootstrapping it only emits all-NaN warnings,
        # so the undefined result is returned as-is for the caller to interpret.
        return Estimate(float("nan"), float("nan"), float("nan"), float("nan"), n, n_boot, n_nan, alpha, label)
    point = statistic(arr)
    if n == 1:
        return Estimate(point, point, point, 0.0, 1, n_boot, n_nan, alpha, label)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = np.array([statistic(arr[row]) for row in idx], dtype=float)
    lo, hi = np.nanpercentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Estimate(
        point=point,
        lo=float(lo),
        hi=float(hi),
        se=float(np.nanstd(draws, ddof=1)),
        n=n,
        n_boot=n_boot,
        n_nan=n_nan,
        alpha=alpha,
        label=label,
    )


def paired_difference(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
    label: str = "",
) -> Estimate:
    """Bootstrap of ``mean(a - b)``, paired on the perturbation.

    Both arms must be scored on the same perturbations, in the same order.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"paired comparison needs matched vectors, got {arr_a.shape} and {arr_b.shape}; "
            "arms must be evaluated on the same perturbations in the same order"
        )
    return bootstrap_over_perturbations(
        arr_a - arr_b, n_boot=n_boot, seed=seed, alpha=alpha, label=label
    )


def bootstrap_pvalue(estimate_values: Sequence[float] | np.ndarray, n_boot: int = DEFAULT_N_BOOT, seed: int = 0) -> float:
    """Two-sided bootstrap p-value for "the mean difference is zero"."""
    arr = np.asarray(estimate_values, dtype=float)
    if arr.size == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    centred = arr - _nanmean(arr)
    idx = rng.integers(0, arr.shape[0], size=(n_boot, arr.shape[0]))
    null = np.array([_nanmean(centred[row]) for row in idx])
    observed = abs(_nanmean(arr))
    return float((np.sum(np.abs(null) >= observed) + 1) / (n_boot + 1))


def nested_bootstrap(
    values_by_seed: Mapping[int, Sequence[float] | np.ndarray],
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = 0.05,
    label: str = "",
) -> NestedEstimate:
    """Two-level bootstrap for retrained arms: resample perturbations *and* seeds.

    ``values_by_seed`` maps a training seed to that run's per-perturbation
    scores.  Each bootstrap draw picks a seed and then resamples perturbations,
    so the interval carries both sources.  The two standard deviations are
    reported separately so the reader can see which one dominates.
    """
    if not values_by_seed:
        raise ValueError("no seeds supplied")
    seeds = sorted(values_by_seed)
    matrix = [np.asarray(values_by_seed[s], dtype=float) for s in seeds]
    lengths = {m.shape[0] for m in matrix}
    if len(lengths) > 1:
        raise ValueError(
            f"seeds disagree on perturbation count: {sorted(lengths)}; every seed must "
            "be evaluated on the same split"
        )
    n_pert = lengths.pop()
    per_seed_points = [_nanmean(m) for m in matrix]
    point = float(np.nanmean(per_seed_points))

    # Seed component: spread of per-seed means.
    seed_sd = float(np.nanstd(per_seed_points, ddof=1)) if len(seeds) > 1 else 0.0

    # Perturbation component: average within-seed bootstrap SE.
    rng = np.random.default_rng(seed)
    within = []
    for m in matrix:
        if n_pert > 1:
            idx = rng.integers(0, n_pert, size=(max(200, n_boot // len(seeds)), n_pert))
            within.append(float(np.nanstd([_nanmean(m[row]) for row in idx], ddof=1)))
    perturbation_sd = float(np.mean(within)) if within else 0.0

    # Combined interval: draw a seed, then resample its perturbations.
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        m = matrix[int(rng.integers(len(matrix)))]
        row = rng.integers(0, n_pert, size=n_pert)
        draws[b] = _nanmean(m[row])
    lo, hi = np.nanpercentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return NestedEstimate(
        point=point,
        lo=float(lo),
        hi=float(hi),
        perturbation_sd=perturbation_sd,
        seed_sd=seed_sd,
        n_perturbations=n_pert,
        n_seeds=len(seeds),
        per_seed_points=per_seed_points,
        alpha=alpha,
        label=label,
    )


def holm_correct(pvalues: Mapping[str, float], family_alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni within an arm family (Sec. 7.3).

    Returns, per comparison, the adjusted p-value and whether it is rejected at
    ``family_alpha``.
    """
    items = [(k, v) for k, v in pvalues.items() if not np.isnan(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        adjusted = min(1.0, max(running, (m - i) * p))
        running = adjusted
        out[key] = {
            "p_raw": p,
            "p_adjusted": adjusted,
            "rejected": adjusted <= family_alpha,
        }
    for key, p in pvalues.items():
        if np.isnan(p):
            out[key] = {"p_raw": float("nan"), "p_adjusted": float("nan"), "rejected": False}
    return out


def power_check(
    pilot_values: Sequence[float] | np.ndarray,
    effect_size: float,
    n_perturbations: int,
    alpha: float = 0.05,
) -> dict:
    """Rough power for a paired mean difference, from pilot spread (Sec. 7.3).

    Normal approximation -- enough to decide whether the Phase 3 sweep is worth
    committing to, not a substitute for the nested bootstrap on real arms.
    """
    arr = np.asarray(pilot_values, dtype=float)
    sd = float(np.nanstd(arr, ddof=1)) if arr.size > 1 else float("nan")
    if not np.isfinite(sd) or sd == 0 or n_perturbations < 2:
        return {"sd": sd, "n": n_perturbations, "power": float("nan"), "mde": float("nan")}
    se = sd / np.sqrt(n_perturbations)
    # Two-sided z test.
    z_alpha = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else float(
        np.sqrt(2) * _erfinv(1 - alpha)
    )
    z = effect_size / se
    power = float(0.5 * (_erfc((z_alpha - z) / np.sqrt(2))) + 0.5 * _erfc((z_alpha + z) / np.sqrt(2)))
    return {
        "sd": sd,
        "n": n_perturbations,
        "se": se,
        "power": min(1.0, power),
        "mde": float(z_alpha * se),  # minimum detectable effect at 50% power
    }


def _erfc(x: float) -> float:
    """Complementary error function (Abramowitz & Stegun 7.1.26), no scipy needed."""
    sign = 1.0 if x >= 0 else -1.0
    x = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t * np.exp(-x * x)
    erf = sign * y
    return float(1.0 - erf)


def _erfinv(y: float) -> float:
    """Inverse error function by bisection; only used for non-default alphas."""
    lo, hi = -6.0, 6.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (1.0 - _erfc(mid)) < y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
