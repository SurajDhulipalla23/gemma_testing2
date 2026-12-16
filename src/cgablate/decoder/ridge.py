"""Closed-form linear decoder.

Two jobs:

1. A fast, dependency-light decoder that makes the whole Sec. 4 ladder runnable
   on CPU, so the harness can be validated before any GPU work.
2. The Sec. 8 reference model #1 -- the closed-form linear operator fitted in
   seconds.  If a ridge fit matches the full stack, that bounds the value of the
   entire pipeline, which is worth knowing early and cheaply.

Fitting is exact (no SGD, no seed), so this decoder has *no training-seed
variance component*.  That is a feature for arms D6/D7: it separates "the
decoder cannot express this" from "this training run happened to land badly".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..types import GenePanel, GeneRanking
from .base import DecoderInfo
from .encoding import RankEncoding, encode_many

__all__ = ["RidgeDecoder"]


@dataclass
class RidgeDecoder:
    """Ridge regression from encoded rank list to log-fold-change."""

    weights: np.ndarray  # (n_features, n_genes)
    intercept: np.ndarray  # (n_genes,)
    encoding: RankEncoding
    alpha: float
    name: str = "ridge"
    notes: str = ""

    def __post_init__(self) -> None:
        self.info = DecoderInfo(
            name=self.name,
            architecture=f"linear-ridge(alpha={self.alpha:g})",
            n_parameters=int(self.weights.size + self.intercept.size),
            encoding=self.encoding,
            n_genes=int(self.intercept.shape[0]),
            notes=self.notes,
        )

    # -- fitting --------------------------------------------------------
    @classmethod
    def fit(
        cls,
        rankings: Sequence[GeneRanking],
        targets: np.ndarray,
        panel: GenePanel,
        encoding: RankEncoding | None = None,
        alpha: float = 1.0,
        name: str = "ridge",
        notes: str = "",
        extra_features: np.ndarray | None = None,
    ) -> "RidgeDecoder":
        """Fit on ``(rankings, targets)``; ``targets`` is ``(n_cases, n_genes)``."""
        encoding = encoding or RankEncoding()
        X = encode_many(list(rankings), panel, encoding)
        if extra_features is not None:
            X = np.hstack([X, np.asarray(extra_features, dtype=float)])
        Y = np.asarray(targets, dtype=float)
        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"{X.shape[0]} rankings vs {Y.shape[0]} target rows")
        if X.shape[0] == 0:
            raise ValueError("cannot fit a decoder on zero cases")

        x_mean = X.mean(axis=0)
        y_mean = Y.mean(axis=0)
        Xc = X - x_mean
        Yc = Y - y_mean

        n, f = Xc.shape
        if n < f:
            # Dual form: cheaper and numerically identical for n < n_features,
            # which is the normal regime here (perturbations << genes).
            K = Xc @ Xc.T + alpha * np.eye(n)
            W = Xc.T @ np.linalg.solve(K, Yc)
        else:
            A = Xc.T @ Xc + alpha * np.eye(f)
            W = np.linalg.solve(A, Xc.T @ Yc)

        intercept = y_mean - x_mean @ W
        return cls(
            weights=W,
            intercept=intercept,
            encoding=encoding,
            alpha=alpha,
            name=name,
            notes=notes,
        )

    # -- inference ------------------------------------------------------
    def predict(
        self,
        rankings: Sequence[GeneRanking],
        panel: GenePanel,
        extra_features: np.ndarray | None = None,
    ) -> np.ndarray:
        rankings = list(rankings)
        if not rankings:
            return np.zeros((0, self.intercept.shape[0]), dtype=float)
        X = encode_many(rankings, panel, self.encoding)
        if extra_features is not None:
            X = np.hstack([X, np.asarray(extra_features, dtype=float)])
        if X.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"decoder expects {self.weights.shape[0]} features, got {X.shape[1]}; "
                "encoding or extra-feature width changed since fitting"
            )
        return X @ self.weights + self.intercept

    # -- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            weights=self.weights,
            intercept=self.intercept,
            alpha=self.alpha,
            name=self.name,
            notes=self.notes,
            encoding_scheme=self.encoding.scheme,
            encoding_top_k=-1 if self.encoding.top_k is None else self.encoding.top_k,
            encoding_sign_counts_only=self.encoding.sign_counts_only,
            encoding_append_sign_counts=self.encoding.append_sign_counts,
            encoding_normalize=self.encoding.normalize,
            encoding_decay=self.encoding.decay,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> "RidgeDecoder":
        with np.load(Path(path), allow_pickle=True) as z:
            top_k = int(z["encoding_top_k"])
            encoding = RankEncoding(
                scheme=str(z["encoding_scheme"]),
                top_k=None if top_k < 0 else top_k,
                sign_counts_only=bool(z["encoding_sign_counts_only"]),
                append_sign_counts=bool(z["encoding_append_sign_counts"]),
                normalize=bool(z["encoding_normalize"]),
                decay=float(z["encoding_decay"]),
            )
            return cls(
                weights=np.asarray(z["weights"], dtype=float),
                intercept=np.asarray(z["intercept"], dtype=float),
                encoding=encoding,
                alpha=float(z["alpha"]),
                name=str(z["name"]),
                notes=str(z["notes"]),
            )
