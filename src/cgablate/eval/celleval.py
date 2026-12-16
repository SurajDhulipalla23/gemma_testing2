"""Bridge to Arc's ``cell-eval`` (spec.md Sec. 7.1, VCC only).

``cell-eval`` is an external package and is not vendored here.  The bridge is
thin on purpose: it converts our prediction matrices into the shape cell-eval
expects and delegates.  MAE is computed natively because it is unambiguous; PDS
and DES are *not* reimplemented, because a local approximation of someone
else's leaderboard metric is a mismatch waiting to happen -- the same class of
error Sec. 13 flags for Pearson delta.

If cell-eval is not installed, :func:`cell_eval_metrics` says so and the VCC
row is reported as unavailable rather than silently filled with a lookalike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..types import Dataset, PerturbationCase
from .metrics import mae

__all__ = ["CellEvalResult", "cell_eval_available", "cell_eval_metrics"]


def cell_eval_available() -> bool:
    try:
        import cell_eval  # type: ignore # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class CellEvalResult:
    """PDS / DES / MAE, with provenance about which came from cell-eval."""

    mae: float
    pds: float | None = None
    des: float | None = None
    source: str = "native-mae-only"
    available: bool = False
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "mae": self.mae,
            "pds": self.pds,
            "des": self.des,
            "source": self.source,
            "available": self.available,
            "message": self.message,
        }


def cell_eval_metrics(
    predictions: np.ndarray,
    cases: Sequence[PerturbationCase],
    dataset: Dataset,
    strict: bool = False,
) -> CellEvalResult:
    """Compute cell-eval metrics for a VCC run, delegating where possible."""
    truth = np.stack([c.true_lfc for c in cases]) if cases else np.zeros_like(predictions)
    native_mae = mae(predictions, truth)

    if not cell_eval_available():
        message = (
            "`cell_eval` is not installed, so PDS and DES are unavailable. Install "
            "Arc's cell-eval to make the VCC row leaderboard-comparable; MAE below is "
            "computed natively. PDS/DES are deliberately not reimplemented here."
        )
        if strict:
            raise ImportError(message)
        return CellEvalResult(mae=native_mae, source="native-mae-only", message=message)

    import cell_eval  # type: ignore

    # The adapter is intentionally left to Phase 4, when the VCC split and
    # cell-eval's expected input layout can be checked against each other on
    # real data rather than guessed at here.
    raise NotImplementedError(
        "cell-eval is installed but the adapter is not written yet. Implement it in "
        "Phase 4 against the real VCC split: map predictions to cell-eval's expected "
        "AnnData layout and call its scorer directly, then record the cell-eval "
        "version in the run manifest."
    )
