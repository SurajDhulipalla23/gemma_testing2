"""Reference models (spec.md Sec. 8).

Not the point of the study, but they bound the result and cost almost nothing:

1. **Closed-form linear operator** -- see :class:`cgablate.decoder.ridge.RidgeDecoder`,
   fitted in seconds on CPU.  If it matches the full stack, that bounds the
   value of the entire pipeline.
2. **Per-perturbation mean lookup** -- the memorised average response for
   perturbations seen in training.  The pure memorisation anchor, and the
   sharpest possible test of whether a "seen" split measures anything.
3. **Nearest-neighbour retrieval** over training perturbations in a simple
   expression space.

All three report into the same table as the credit decomposition, not a
separate analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..types import Dataset, GenePanel, PerturbationCase

__all__ = ["MeanLookupModel", "NearestNeighbourModel", "fit_reference_models"]


@dataclass
class MeanLookupModel:
    """Memorised mean response per perturbation; dataset mean as fallback.

    For a perturbation seen in training this is pure memorisation -- which is
    exactly why it belongs in the table. On an "unseen perturbation" split it
    degrades to the dataset mean, so the gap between its seen and unseen
    performance measures how much of a benchmark is lookup.
    """

    table: dict[str, np.ndarray]
    fallback: np.ndarray
    name: str = "per_perturbation_mean"

    @classmethod
    def fit(cls, cases: Sequence[PerturbationCase], panel: GenePanel) -> "MeanLookupModel":
        groups: dict[str, list[np.ndarray]] = {}
        for case in cases:
            groups.setdefault(case.perturbation, []).append(case.true_lfc)
        table = {p: np.mean(np.stack(v), axis=0) for p, v in groups.items()}
        fallback = (
            np.mean(np.stack([c.true_lfc for c in cases]), axis=0)
            if cases
            else np.zeros(panel.n_genes)
        )
        return cls(table=table, fallback=fallback)

    def predict(self, cases: Sequence[PerturbationCase], panel: GenePanel) -> np.ndarray:
        if not cases:
            return np.zeros((0, panel.n_genes))
        return np.stack([self.table.get(c.perturbation, self.fallback) for c in cases])

    def coverage(self, cases: Sequence[PerturbationCase]) -> float:
        """Fraction of evaluation cases this model has actually memorised."""
        if not cases:
            return float("nan")
        return float(np.mean([c.perturbation in self.table for c in cases]))


@dataclass
class NearestNeighbourModel:
    """Retrieve the training perturbation with the most similar baseline state.

    The "simple expression space" of Sec. 8 is the baseline cell's top-expressed
    gene list, compared by Jaccard overlap -- deliberately crude, because the
    point is to establish what a trivial retrieval baseline achieves, not to
    build a good retrieval model.
    """

    keys: list[frozenset[str]]
    responses: np.ndarray
    fallback: np.ndarray
    k: int = 1
    name: str = "nearest_neighbour"

    @classmethod
    def fit(
        cls, cases: Sequence[PerturbationCase], panel: GenePanel, k: int = 1
    ) -> "NearestNeighbourModel":
        keys = [frozenset(c.source_ranking) for c in cases]
        responses = (
            np.stack([c.true_lfc for c in cases]) if cases else np.zeros((0, panel.n_genes))
        )
        fallback = responses.mean(axis=0) if len(responses) else np.zeros(panel.n_genes)
        return cls(keys=keys, responses=responses, fallback=fallback, k=k)

    def predict(self, cases: Sequence[PerturbationCase], panel: GenePanel) -> np.ndarray:
        if not cases:
            return np.zeros((0, panel.n_genes))
        if not self.keys:
            return np.tile(self.fallback, (len(cases), 1))
        out = np.empty((len(cases), panel.n_genes), dtype=float)
        for i, case in enumerate(cases):
            query = frozenset(case.source_ranking)
            sims = np.array(
                [
                    len(query & key) / len(query | key) if (query | key) else 0.0
                    for key in self.keys
                ]
            )
            top = np.argsort(-sims, kind="stable")[: max(1, self.k)]
            out[i] = self.responses[top].mean(axis=0)
        return out


def fit_reference_models(
    dataset: Dataset, train_split: str = "train", k: int = 1
) -> dict[str, object]:
    """Fit all Sec. 8 reference models on a dataset's training split."""
    train = list(dataset.split(train_split)) or list(dataset.cases)
    return {
        "per_perturbation_mean": MeanLookupModel.fit(train, dataset.panel),
        "nearest_neighbour": NearestNeighbourModel.fit(train, dataset.panel, k=k),
    }
