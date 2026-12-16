"""Shuffle nulls, built to survive Sec. 4.1.

The warning there is concrete: a naive reordering moves highly expressed genes
out of top ranks on average, and a decoder sensitive to that will show a drop
which looks like "ranking matters" but is really "abundance distribution
changed".  So:

* :func:`sign_preserving_shuffle` (D4) permutes *within* sign class, preserving
  class sizes and gene identities -- only the ordering is destroyed.
* :func:`expression_matched_shuffle` (D5) replaces gene identities with genes
  matched on baseline-expression decile *and* detection-rate decile, drawn from
  the same dataset, preserving the up/down counts.

Every matched draw records how often it had to fall back to a coarser bin;
:mod:`cgablate.nulls.validate` treats a high fallback rate as a failed null,
since an unmatched replacement reintroduces exactly the confound D5 exists to
remove.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..types import GenePanel, GeneRanking

__all__ = [
    "MatchReport",
    "sign_preserving_shuffle",
    "expression_matched_shuffle",
    "random_ranking",
    "shuffle_realizations",
]

#: Sec. 4.1: report the null distribution, not a point estimate.
DEFAULT_N_REALIZATIONS = 20


@dataclass
class MatchReport:
    """How well an identity-matched draw actually matched."""

    n_requested: int = 0
    n_exact_bin: int = 0
    n_expression_only: int = 0
    n_unmatched: int = 0
    exhausted_bins: list[tuple[int, int]] = field(default_factory=list)

    @property
    def fallback_fraction(self) -> float:
        if not self.n_requested:
            return 0.0
        return (self.n_expression_only + self.n_unmatched) / self.n_requested


def sign_preserving_shuffle(ranking: GeneRanking, rng: np.random.Generator) -> GeneRanking:
    """D4: destroy ordering, keep the sign partition and gene identities.

    Up-regulated genes are permuted among the positions that were up-regulated
    and likewise for down, so class sizes, the identity set, and each gene's
    sign are all preserved.  The only thing lost is rank order.
    """
    ups = list(ranking.up())
    downs = list(ranking.down())
    rng.shuffle(ups)
    rng.shuffle(downs)
    up_iter, down_iter = iter(ups), iter(downs)
    genes = tuple(
        next(up_iter) if sign > 0 else next(down_iter) for sign in ranking.signs
    )
    return GeneRanking(genes=genes, signs=ranking.signs)


def _bin_pools(panel: GenePanel, n_bins: int) -> tuple[np.ndarray, np.ndarray, dict]:
    expr_bins = panel.expression_deciles(n_bins)
    det_bins = panel.detection_deciles(n_bins)
    pools: dict[tuple[int, int], list[int]] = {}
    for idx in range(panel.n_genes):
        pools.setdefault((int(expr_bins[idx]), int(det_bins[idx])), []).append(idx)
    return expr_bins, det_bins, pools


def expression_matched_shuffle(
    ranking: GeneRanking,
    panel: GenePanel,
    rng: np.random.Generator,
    n_bins: int = 10,
    report: MatchReport | None = None,
) -> GeneRanking:
    """D5: keep up/down counts, replace identities with matched random genes."""
    expr_bins, det_bins, pools = _bin_pools(panel, n_bins)
    expr_pools: dict[int, list[int]] = {}
    for idx in range(panel.n_genes):
        expr_pools.setdefault(int(expr_bins[idx]), []).append(idx)

    original = {panel.maybe_index(g) for g in ranking.genes}
    original.discard(None)
    used: set[int] = set()
    rep = report if report is not None else MatchReport()
    new_genes: list[str] = []

    for gene in ranking.genes:
        idx = panel.maybe_index(gene)
        rep.n_requested += 1
        if idx is None:
            # Off-panel gene: nothing to match on; keep it so list length is stable.
            new_genes.append(gene)
            rep.n_unmatched += 1
            continue
        key = (int(expr_bins[idx]), int(det_bins[idx]))
        candidates = [i for i in pools.get(key, []) if i not in used and i not in original]
        if candidates:
            rep.n_exact_bin += 1
        else:
            rep.exhausted_bins.append(key)
            candidates = [
                i
                for i in expr_pools.get(key[0], [])
                if i not in used and i not in original
            ]
            if candidates:
                rep.n_expression_only += 1
            else:
                candidates = [
                    i for i in range(panel.n_genes) if i not in used and i not in original
                ]
                rep.n_unmatched += 1
        if not candidates:
            new_genes.append(gene)
            continue
        pick = int(rng.choice(candidates))
        used.add(pick)
        new_genes.append(panel.genes[pick])

    return GeneRanking(genes=tuple(new_genes), signs=ranking.signs)


def random_ranking(
    panel: GenePanel,
    n_up: int,
    n_down: int,
    rng: np.random.Generator,
    weights: np.ndarray | None = None,
) -> GeneRanking:
    """A uniformly random signed list -- the training input for arm D6.

    Note the deliberate asymmetry with D5: D6's decoder is *trained* on random
    lists, so its input carries no perturbation-specific signal at all.  Whatever
    it still scores is what the decoder recovers from dataset marginals, which is
    the definition of the floor.
    """
    total = n_up + n_down
    if total > panel.n_genes:
        raise ValueError(
            f"requested {total} genes from a panel of {panel.n_genes}"
        )
    p = None if weights is None else np.asarray(weights, dtype=float) / np.sum(weights)
    picks = rng.choice(panel.n_genes, size=total, replace=False, p=p)
    genes = tuple(panel.genes[i] for i in picks)
    signs = tuple([1] * n_up + [-1] * n_down)
    return GeneRanking(genes=genes, signs=signs)


def shuffle_realizations(
    ranking: GeneRanking,
    panel: GenePanel,
    kind: str,
    n: int = DEFAULT_N_REALIZATIONS,
    seed: int = 0,
    n_bins: int = 10,
) -> tuple[list[GeneRanking], MatchReport]:
    """Generate ``n`` null realizations of one ranking (Sec. 4.1)."""
    rng = np.random.default_rng(seed)
    rep = MatchReport()
    out: list[GeneRanking] = []
    for _ in range(n):
        if kind == "sign_preserving":
            out.append(sign_preserving_shuffle(ranking, rng))
        elif kind == "expression_matched":
            out.append(expression_matched_shuffle(ranking, panel, rng, n_bins, rep))
        else:
            raise ValueError(
                f"unknown shuffle kind {kind!r}; expected 'sign_preserving' or "
                "'expression_matched'"
            )
    return out, rep
