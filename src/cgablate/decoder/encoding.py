"""Encoding a ranked gene list into decoder input.

Phase 1 must determine the shipped decoder's *actual* input encoding from code
(one-hot? rank-weighted? truncated at k?).  Until then this module offers the
plausible schemes behind one switch, so that the finding can be recorded as a
config change rather than a rewrite.

The encoding is also where several arms get their teeth:

* ``top_k`` drives the D8 truncation ladder.
* ``sign_counts_only`` implements D9 -- the list's identities are discarded and
  only ``(n_up, n_down)`` survives, giving a lower bound on list information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..types import GenePanel, GeneRanking

__all__ = ["RankEncoding", "encode", "encode_many"]

SCHEMES = ("signed_onehot", "rank_weighted", "rank_reciprocal")


@dataclass(frozen=True)
class RankEncoding:
    """How a :class:`GeneRanking` becomes a feature vector over the panel."""

    scheme: str = "rank_reciprocal"
    top_k: int | None = None
    sign_counts_only: bool = False
    append_sign_counts: bool = False
    normalize: bool = True
    decay: float = 1.0

    def __post_init__(self) -> None:
        if self.scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {self.scheme!r}")
        if self.top_k is not None and self.top_k < 0:
            raise ValueError("top_k must be >= 0")

    def n_features(self, panel: GenePanel) -> int:
        if self.sign_counts_only:
            return 2
        return panel.n_genes + (2 if self.append_sign_counts else 0)


def encode(ranking: GeneRanking, panel: GenePanel, enc: RankEncoding | None = None) -> np.ndarray:
    """Encode one ranking as a float vector."""
    enc = enc or RankEncoding()
    if enc.top_k is not None:
        ranking = ranking.truncate(enc.top_k)

    n_up, n_down = ranking.sign_counts
    if enc.sign_counts_only:
        counts = np.array([n_up, n_down], dtype=float)
        if enc.normalize:
            total = counts.sum()
            if total > 0:
                counts = counts / total
        return counts

    vec = np.zeros(panel.n_genes, dtype=float)
    n = len(ranking)
    for rank, (gene, sign) in enumerate(zip(ranking.genes, ranking.signs)):
        idx = panel.maybe_index(gene)
        if idx is None:
            continue  # off-panel genes are counted by the parser, not here
        if enc.scheme == "signed_onehot":
            weight = 1.0
        elif enc.scheme == "rank_weighted":
            weight = (n - rank) / n if n else 0.0
        else:  # rank_reciprocal
            weight = 1.0 / (1.0 + enc.decay * rank)
        vec[idx] = sign * weight

    if enc.normalize:
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

    if enc.append_sign_counts:
        total = n_up + n_down
        extra = np.array([n_up, n_down], dtype=float)
        if enc.normalize and total > 0:
            extra = extra / total
        vec = np.concatenate([vec, extra])
    return vec


def encode_many(
    rankings: Sequence[GeneRanking], panel: GenePanel, enc: RankEncoding | None = None
) -> np.ndarray:
    """Encode a batch of rankings into an ``(n_cases, n_features)`` matrix."""
    enc = enc or RankEncoding()
    if not rankings:
        return np.zeros((0, enc.n_features(panel)), dtype=float)
    return np.stack([encode(r, panel, enc) for r in rankings])
