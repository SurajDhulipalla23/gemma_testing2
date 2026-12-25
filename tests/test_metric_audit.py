"""Tests for the metric-definition audit.

The audit asks whether the model card's Norman pair -- baseline 0.53, system
0.74 -- can be produced from the predictions this harness already has, under
*some* definition of "Pearson". Its answer is a negative, and a negative is only
worth anything if the search was real: the grid has to cover the axes it claims
to cover, each cell has to compute what it says, and a cell that is mostly
undefined must not be counted as a candidate.

These tests pin the three things the verdict rests on: that the correlation
kernel is correct and reports how much of each cell was undefined, that the gene
sets select what they claim to, and that the card's own error bars -- not a
tolerance chosen here -- decide what counts as a reproduction.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load(name="audit_metric"):
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_metric.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def _reference_pearson(a, b):
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class TestCorrelationKernel:
    def test_it_matches_a_reference_implementation(self):
        rng = np.random.default_rng(0)
        P, T = rng.normal(size=(5, 40)), rng.normal(size=(5, 40))
        got = MOD._rows_pearson(P, T)
        want = [_reference_pearson(P[i], T[i]) for i in range(5)]
        assert np.allclose(got, want, atol=1e-12)

    def test_it_agrees_with_numpy_corrcoef(self):
        rng = np.random.default_rng(1)
        P, T = rng.normal(size=(3, 50)), rng.normal(size=(3, 50))
        for i in range(3):
            assert np.isclose(MOD._rows_pearson(P[i:i + 1], T[i:i + 1])[0],
                              np.corrcoef(P[i], T[i])[0, 1], atol=1e-12)

    def test_a_constant_row_is_undefined_not_zero(self):
        """Scoring a degenerate row as 0.0 would drag every mean toward zero;
        the audit needs it counted, not absorbed."""
        P = np.array([[1.0, 1.0, 1.0, 1.0]])
        T = np.array([[1.0, 2.0, 3.0, 4.0]])
        assert np.isnan(MOD._rows_pearson(P, T)[0])

    def test_it_does_not_mutate_its_inputs(self):
        """The kernel rescales in place, so an aliased input would be corrupted
        for every later definition in the sweep."""
        P = np.array([[1.0, 2.0, 3.0]])
        T = np.array([[2.0, 4.0, 7.0]])
        before = (P.copy(), T.copy())
        MOD._rows_pearson(P, T)
        assert np.array_equal(P, before[0]) and np.array_equal(T, before[1])

    @pytest.mark.parametrize("scale,offset", [(1e6, 0.0), (1e-6, 0.0),
                                              (1.0, 1e6), (3.0, -17.0)])
    def test_it_is_affine_invariant(self, scale, offset):
        """Pearson is invariant to an affine change of either vector, which is
        why the sweep's `normalization` axis must be inert. The audit prints
        the largest observed deviation as a self-check; this is that property
        asserted directly."""
        rng = np.random.default_rng(2)
        P, T = rng.normal(size=(4, 30)), rng.normal(size=(4, 30))
        base = MOD._rows_pearson(P, T)
        moved = MOD._rows_pearson(P * scale + offset, T)
        assert np.allclose(base, moved, atol=1e-12)

    def test_tiny_rows_still_correlate(self):
        """A row scaled to 1e-180 has the same correlation as at unit scale.
        Without rescaling before the ratio, the product of the two norms flushes
        to zero and the cell silently reports NaN."""
        rng = np.random.default_rng(3)
        x = rng.normal(size=(1, 60))
        y = 0.5 * x + 0.1 * rng.normal(size=(1, 60))
        big = MOD._rows_pearson(x, y)[0]
        small = MOD._rows_pearson(x * 1e-180, y * 1e-180)[0]
        assert np.isfinite(small)
        assert np.isclose(big, small, atol=1e-6)


class TestGeneSets:
    def test_all_means_no_mask(self):
        """`all` returns None so the vectorised path can skip masking
        entirely; a boolean array of every True would work but would force the
        slow per-case loop over 17,169 genes."""
        assert MOD.gene_mask(np.zeros(5), np.zeros(5), "all", 0) is None

    def test_nonzero_truth_follows_truth_only(self):
        truth = np.array([0.0, 1.0, 0.0, -2.0])
        pred = np.array([9.0, 9.0, 9.0, 9.0])
        assert MOD.gene_mask(pred, truth, "nonzero_truth", 0).tolist() == \
            [False, True, False, True]

    def test_true_top_k_ranks_by_magnitude_not_sign(self):
        """A strong down-regulation is as much a top DE gene as a strong
        up-regulation; ranking by signed value would drop every repressed gene
        and quietly make the metric directional."""
        truth = np.array([0.1, -5.0, 0.2, 4.0])
        mask = MOD.gene_mask(np.zeros(4), truth, "true_top_k", 2)
        assert mask.tolist() == [False, True, False, True]

    def test_predicted_top_k_uses_the_prediction(self):
        pred = np.array([3.0, 0.0, 0.0, -4.0])
        truth = np.array([0.0, 9.0, 9.0, 0.0])
        mask = MOD.gene_mask(pred, truth, "predicted_top_k", 2)
        assert mask.tolist() == [True, False, False, True]

    def test_union_is_the_union_of_both(self):
        pred = np.array([5.0, 0.0, 0.0, 0.0])
        truth = np.array([0.0, 0.0, 0.0, 7.0])
        mask = MOD.gene_mask(pred, truth, "union_top_k", 1)
        assert mask.tolist() == [True, False, False, True]

    def test_k_is_capped_at_the_panel_size(self):
        truth = np.array([1.0, 2.0])
        assert MOD.gene_mask(np.zeros(2), truth, "true_top_k", 999).all()


class TestScoreReportsWhatWasUndefined:
    def test_it_returns_a_value_and_a_nan_fraction(self):
        rng = np.random.default_rng(4)
        P, T = rng.normal(size=(6, 20)), rng.normal(size=(6, 20))
        value, nan_fraction = MOD.score(
            P, T, gene_set="all", k=0, normalization="none",
            statistic="pearson", orientation="per_case", aggregation="mean")
        assert np.isfinite(value) and nan_fraction == 0.0

    def test_a_constant_arm_is_wholly_undefined_per_gene(self):
        """The definitional disqualification the audit sets aside.

        D1 predicts one identical vector for every perturbation, so in the
        per_gene orientation every gene's prediction is constant across
        perturbations and correlates with nothing. The card's baseline column
        therefore cannot be a per-gene correlation, and this is a fact about
        the arm rather than about floating point.
        """
        rng = np.random.default_rng(5)
        T = rng.normal(size=(8, 12))
        P = np.broadcast_to(rng.normal(size=12), T.shape).copy()
        value, nan_fraction = MOD.score(
            P, T, gene_set="all", k=0, normalization="none",
            statistic="pearson", orientation="per_gene", aggregation="mean")
        assert nan_fraction == 1.0
        assert np.isnan(value)

    def test_per_gene_is_the_transpose_not_a_rescoring(self):
        rng = np.random.default_rng(6)
        P, T = rng.normal(size=(5, 9)), rng.normal(size=(5, 9))
        kw = dict(gene_set="all", k=0, normalization="none",
                  statistic="pearson", aggregation="mean")
        per_gene, _ = MOD.score(P, T, orientation="per_gene", **kw)
        by_hand = np.mean([_reference_pearson(P[:, j], T[:, j])
                           for j in range(9)])
        assert np.isclose(per_gene, by_hand, atol=1e-12)

    def test_pooled_is_one_correlation_over_every_pair(self):
        rng = np.random.default_rng(7)
        P, T = rng.normal(size=(4, 11)), rng.normal(size=(4, 11))
        pooled, _ = MOD.score(P, T, gene_set="all", k=0, normalization="none",
                              statistic="pearson", orientation="pooled",
                              aggregation="mean")
        assert np.isclose(pooled, _reference_pearson(P.ravel(), T.ravel()),
                          atol=1e-12)

    def test_the_mask_is_rebuilt_per_case(self):
        """Each perturbation has its own top-k genes. A mask computed once from
        the first case would score every other case on the wrong genes -- and
        would still return a plausible number."""
        T = np.array([[9.0, 0.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0, 9.0]])
        P = np.array([[9.0, 1.0, 1.0, 1.0],
                      [1.0, 1.0, 1.0, 9.0]])
        value, _ = MOD.score(P, T, gene_set="true_top_k", k=1,
                             normalization="none", statistic="pearson",
                             orientation="per_case", aggregation="mean")
        # k=1 leaves a single gene per case, which has no correlation at all;
        # a shared mask would have left two genes and returned a number.
        assert np.isnan(value)


class TestGridAndTolerances:
    def test_the_card_tolerances_are_the_published_error_bars(self):
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "audit_metric.py").read_text()
        assert "tol_sys, tol_base = 0.02, 0.05" in src
        assert "the card's own error bars" in src

    def test_the_grid_covers_every_axis_it_claims(self):
        assert MOD.SPACES == ("delta", "expression")
        assert MOD.STATISTICS == ("pearson", "spearman")
        assert MOD.ORIENTATIONS == ("per_case", "per_gene", "pooled")
        assert MOD.AGGREGATIONS == ("mean", "median")
        assert ("all", 0) in MOD.GENE_SETS
        assert any(gs == "true_top_k" for gs, _ in MOD.GENE_SETS)
        assert any(gs == "predicted_top_k" for gs, _ in MOD.GENE_SETS)
        assert any(gs == "union_top_k" for gs, _ in MOD.GENE_SETS)

    def test_ragged_combinations_are_skipped(self):
        """per_gene and pooled are only swept with gene_set='all': a per-case
        gene mask makes the matrix ragged, so "per gene across perturbations"
        is not defined on it without inventing a convention."""
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "audit_metric.py").read_text()
        assert 'if orient != "per_case" and gene_set != "all":' in src
        assert 'if orient == "pooled" and agg == "median":' in src

    def test_the_default_target_is_the_pooled_knockdown_pass(self):
        args = MOD.parse_args([])
        assert args.cache.endswith("norman_full.jsonl")
        assert args.field == "Gene knockdown:"

    def test_an_unresolvable_cache_exits_nonzero(self, tmp_path):
        import json

        from cgablate.data import make_dataset, save_npz
        from cgablate.data.synthetic import SyntheticSpec
        ds = make_dataset(SyntheticSpec(n_genes=40, n_perturbations=6, seed=2))
        save_npz(tmp_path / "ds.npz", ds)
        (tmp_path / "empty.jsonl").write_text("")
        (tmp_path / "kg_sentences.json").write_text(json.dumps(
            {c.perturbation: f"{c.perturbation} does something."
             for c in ds.cases}))
        rc = _load("audit_metric_empty").main([
            "--dataset", str(tmp_path / "ds.npz"),
            "--cache", str(tmp_path / "empty.jsonl"),
            "--model-dir", str(tmp_path),
            "--out", str(tmp_path / "o.json")])
        assert rc == 1
