"""Metrics, edit scoring, and the statistical plan."""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.eval import (
    Estimate,
    PearsonDeltaSpec,
    bootstrap_over_perturbations,
    cell_eval_available,
    cell_eval_metrics,
    direction_accuracy,
    edit_profile,
    holm_correct,
    nested_bootstrap,
    null_effect_fraction,
    paired_difference,
    pearson,
    pearson_delta,
    power_check,
    rank_correlation,
    signed_recall,
    topk_jaccard,
)
from cgablate.types import GeneRanking


class TestPearson:
    def test_perfect_correlation(self):
        assert pearson(np.array([1.0, 2, 3]), np.array([2.0, 4, 6])) == pytest.approx(1.0)

    def test_anticorrelation(self):
        assert pearson(np.array([1.0, 2, 3]), np.array([-1.0, -2, -3])) == pytest.approx(-1.0)

    def test_zero_variance_returns_nan_not_zero(self):
        # Returning 0.0 here would quietly drag means toward zero on the
        # low-signal datasets Sec. 7.2 warns about.
        assert np.isnan(pearson(np.array([1.0, 1, 1]), np.array([1.0, 2, 3])))

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            pearson(np.zeros(3), np.zeros(4))


class TestPearsonDelta:
    def test_warns_while_unverified(self):
        # Standing rule 4: numbers are not comparable to published values until
        # the Phase 0 reproduction gate passes.
        pred = np.ones((1, 5))
        truth = np.arange(5, dtype=float).reshape(1, 5)
        with pytest.warns(UserWarning, match="not verified against the model card"):
            pearson_delta(pred, truth)

    def test_verified_spec_does_not_warn(self, recwarn):
        spec = PearsonDeltaSpec(verified_against_model_card=True)
        pearson_delta(np.arange(5.0).reshape(1, 5), np.arange(5.0).reshape(1, 5), spec)
        assert not [w for w in recwarn if "not verified" in str(w.message)]

    def test_one_value_per_perturbation(self):
        rng = np.random.default_rng(0)
        pred, truth = rng.normal(size=(7, 30)), rng.normal(size=(7, 30))
        out = pearson_delta(pred, truth, PearsonDeltaSpec(), warn_unverified=False)
        assert out.shape == (7,)

    def test_gene_set_changes_the_answer(self):
        # The gene set is exactly the kind of choice that silently decouples our
        # metric from the published one, so it must be visible in the spec.
        rng = np.random.default_rng(1)
        truth = rng.normal(size=(1, 200))
        pred = truth + rng.normal(scale=0.5, size=(1, 200))
        all_genes = pearson_delta(
            pred, truth, PearsonDeltaSpec(gene_set="all"), warn_unverified=False
        )[0]
        top_k = pearson_delta(
            pred, truth, PearsonDeltaSpec(gene_set="true_top_k", k=20), warn_unverified=False
        )[0]
        assert all_genes != pytest.approx(top_k)

    def test_nonzero_truth_gene_set(self):
        truth = np.zeros((1, 10))
        truth[0, :4] = [1.0, -2.0, 3.0, -4.0]
        pred = truth.copy()
        out = pearson_delta(
            pred, truth, PearsonDeltaSpec(gene_set="nonzero_truth"), warn_unverified=False
        )
        assert out[0] == pytest.approx(1.0)

    def test_too_few_genes_is_nan(self):
        truth = np.zeros((1, 10))
        truth[0, 0] = 1.0
        out = pearson_delta(
            truth, truth, PearsonDeltaSpec(gene_set="nonzero_truth"), warn_unverified=False
        )
        assert np.isnan(out[0])

    def test_spec_fingerprint_tracks_every_choice(self):
        a = PearsonDeltaSpec(gene_set="all")
        b = PearsonDeltaSpec(gene_set="true_top_k")
        c = PearsonDeltaSpec(gene_set="all", normalization="zscore")
        assert len({a.fingerprint, b.fingerprint, c.fingerprint}) == 3

    def test_rejects_unknown_gene_set(self):
        with pytest.raises(ValueError, match="gene_set must be"):
            PearsonDeltaSpec(gene_set="whatever")

    def test_vs_control_requires_a_control(self):
        with pytest.raises(ValueError, match="requires a control"):
            pearson_delta(
                np.zeros((1, 4)),
                np.zeros((1, 4)),
                PearsonDeltaSpec(delta_definition="vs_control"),
                warn_unverified=False,
            )


class TestRankMetrics:
    def test_topk_jaccard_identical_lists(self):
        r = GeneRanking.from_tokens(["+A", "-B", "+C"])
        assert topk_jaccard(r, r, k=3) == pytest.approx(1.0)

    def test_topk_jaccard_disjoint_lists(self):
        a = GeneRanking.from_tokens(["+A", "+B"])
        b = GeneRanking.from_tokens(["+C", "+D"])
        assert topk_jaccard(a, b, k=2) == pytest.approx(0.0)

    def test_signed_recall_requires_matching_sign(self):
        truth = GeneRanking.from_tokens(["+A", "-B"])
        right = GeneRanking.from_tokens(["+A", "-B"])
        flipped = GeneRanking.from_tokens(["-A", "+B"])
        assert signed_recall(right, truth, k=2) == pytest.approx(1.0)
        assert signed_recall(flipped, truth, k=2) == pytest.approx(0.0)

    def test_rank_correlation_is_one_for_identical_order(self):
        r = GeneRanking.from_tokens(["+A", "+B", "+C", "+D"])
        assert rank_correlation(r, r) == pytest.approx(1.0)

    def test_rank_correlation_is_negative_for_reversed_order(self):
        a = GeneRanking.from_tokens(["+A", "+B", "+C", "+D"])
        b = GeneRanking.from_tokens(["+D", "+C", "+B", "+A"])
        assert rank_correlation(a, b) == pytest.approx(-1.0)

    def test_direction_accuracy_on_true_top_k(self, small_dataset):
        case = small_dataset.cases[0]
        panel = small_dataset.panel
        assert direction_accuracy(case.true_lfc, case, panel, k=10) == pytest.approx(1.0)
        assert direction_accuracy(-case.true_lfc, case, panel, k=10) == pytest.approx(0.0)

    def test_null_effect_fraction(self, small_dataset):
        frac = null_effect_fraction(small_dataset.cases)
        assert 0.0 <= frac <= 1.0


class TestEditProfile:
    def test_pure_copy_scores_high_copy_rate(self, residual_dominant):
        from cgablate.data import SimulatedLM

        ds = residual_dominant
        lm = SimulatedLM(ds, copy_fraction=1.0, edit_fidelity=0.0, seed=0)
        case = ds.cases[0]
        prof = edit_profile(lm.generate(case), case, ds.panel)
        assert prof.copy_jaccard > 0.9
        assert prof.novel_fraction == pytest.approx(0.0)

    def test_copy_rate_falls_as_the_model_edits_more(self, residual_dominant):
        from cgablate.data import SimulatedLM

        ds = residual_dominant
        case = ds.cases[0]
        high = edit_profile(
            SimulatedLM(ds, copy_fraction=0.9, edit_fidelity=0.5, seed=0).generate(case),
            case,
            ds.panel,
        )
        low = edit_profile(
            SimulatedLM(ds, copy_fraction=0.1, edit_fidelity=0.5, seed=0).generate(case),
            case,
            ds.panel,
        )
        assert high.copy_jaccard > low.copy_jaccard
        assert low.novel_fraction > high.novel_fraction

    def test_edit_accuracy_tracks_edit_fidelity(self, residual_dominant):
        # The Sec. 3 question: given that the baseline was free, was the edit in
        # the right direction?
        from cgablate.data import SimulatedLM

        ds = residual_dominant
        cases = list(ds.cases)

        def mean_accuracy(fidelity):
            lm = SimulatedLM(ds, copy_fraction=0.3, edit_fidelity=fidelity, seed=1)
            vals = [edit_profile(lm.generate(c), c, ds.panel).edit_accuracy for c in cases]
            return float(np.nanmean(vals))

        assert mean_accuracy(0.95) > mean_accuracy(0.05)

    def test_high_copy_rate_can_coexist_with_low_edit_accuracy(self, residual_dominant):
        # Sec. 3's warning, made executable: this combination is possible and is
        # the single most important sentence in the paper if it describes the
        # real system.
        from cgablate.data import SimulatedLM

        ds = residual_dominant
        lm = SimulatedLM(ds, copy_fraction=0.95, edit_fidelity=0.0, seed=2)
        profs = [edit_profile(lm.generate(c), c, ds.panel) for c in ds.cases]
        assert float(np.nanmean([p.copy_jaccard for p in profs])) > 0.8
        assert abs(float(np.nanmean([p.edit_accuracy for p in profs]))) < 0.25


class TestBootstrap:
    def test_interval_brackets_the_point_estimate(self):
        rng = np.random.default_rng(0)
        vals = rng.normal(0.5, 0.1, 80)
        est = bootstrap_over_perturbations(vals, n_boot=500, seed=0)
        assert est.lo < est.point < est.hi
        assert est.n == 80

    def test_is_reproducible_under_a_fixed_seed(self):
        vals = np.random.default_rng(1).normal(size=50)
        a = bootstrap_over_perturbations(vals, n_boot=200, seed=7)
        b = bootstrap_over_perturbations(vals, n_boot=200, seed=7)
        assert (a.lo, a.hi) == (b.lo, b.hi)

    def test_counts_nan_cases(self):
        vals = np.array([1.0, np.nan, 2.0, np.nan])
        est = bootstrap_over_perturbations(vals, n_boot=100, seed=0)
        assert est.n_nan == 2

    def test_paired_difference_requires_matched_vectors(self):
        with pytest.raises(ValueError, match="same perturbations in the same order"):
            paired_difference(np.zeros(5), np.zeros(6))

    def test_paired_difference_detects_a_real_shift(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=100)
        est = paired_difference(base + 0.3, base, n_boot=500, seed=0)
        assert est.point == pytest.approx(0.3, abs=1e-9)
        assert est.excludes_zero

    def test_paired_difference_finds_nothing_when_arms_agree(self):
        base = np.random.default_rng(0).normal(size=100)
        est = paired_difference(base, base.copy(), n_boot=500, seed=0)
        assert not est.excludes_zero


class TestNestedBootstrap:
    def test_separates_seed_and_perturbation_variance(self):
        rng = np.random.default_rng(0)
        # Small seed effect, large perturbation spread.
        by_seed = {s: rng.normal(0.5 + 0.001 * s, 0.3, 60) for s in range(5)}
        est = nested_bootstrap(by_seed, n_boot=400, seed=0)
        assert est.n_seeds == 5 and est.n_perturbations == 60
        assert not est.seed_dominates

    def test_flags_when_seed_variance_dominates(self):
        # Sec. 7.3: if seed variance dominates, say so prominently -- it means
        # published single-run decoder numbers are not reliable.
        rng = np.random.default_rng(0)
        by_seed = {s: rng.normal(0.5 + 0.4 * s, 0.02, 60) for s in range(5)}
        est = nested_bootstrap(by_seed, n_boot=400, seed=0)
        assert est.seed_dominates
        assert est.seed_variance_share > 0.5

    def test_refuses_seeds_evaluated_on_different_splits(self):
        with pytest.raises(ValueError, match="disagree on perturbation count"):
            nested_bootstrap({0: np.zeros(10), 1: np.zeros(12)})

    def test_refuses_empty_input(self):
        with pytest.raises(ValueError, match="no seeds"):
            nested_bootstrap({})


class TestHolm:
    def test_controls_the_family(self):
        out = holm_correct({"a": 0.001, "b": 0.04, "c": 0.9}, family_alpha=0.05)
        assert out["a"]["rejected"]
        assert not out["c"]["rejected"]
        assert out["a"]["p_adjusted"] >= out["a"]["p_raw"]

    def test_adjusted_values_are_monotone(self):
        out = holm_correct({"a": 0.01, "b": 0.02, "c": 0.03})
        adj = [out[k]["p_adjusted"] for k in ("a", "b", "c")]
        assert adj == sorted(adj)

    def test_nan_comparisons_are_not_rejected(self):
        out = holm_correct({"a": float("nan"), "b": 0.001})
        assert not out["a"]["rejected"]
        assert out["b"]["rejected"]


class TestPowerCheck:
    def test_power_rises_with_sample_size(self):
        vals = np.random.default_rng(0).normal(0, 0.2, 40)
        small = power_check(vals, effect_size=0.05, n_perturbations=20)
        large = power_check(vals, effect_size=0.05, n_perturbations=500)
        assert large["power"] > small["power"]

    def test_degenerate_input_is_nan_not_a_number(self):
        out = power_check(np.ones(10), effect_size=0.1, n_perturbations=10)
        assert np.isnan(out["power"])


class TestCellEvalBridge:
    def test_reports_unavailability_instead_of_faking_pds(self, residual_dominant):
        # A local approximation of someone else's leaderboard metric is exactly
        # the mismatch Sec. 13 flags, so the bridge must decline, not improvise.
        cases = list(residual_dominant.split("test"))
        preds = np.stack([c.true_lfc for c in cases])
        result = cell_eval_metrics(preds, cases, residual_dominant)
        assert np.isfinite(result.mae)
        if not cell_eval_available():
            assert result.pds is None and result.des is None
            assert "not installed" in result.message

    def test_strict_mode_raises_when_unavailable(self, residual_dominant):
        if cell_eval_available():
            pytest.skip("cell_eval is installed")
        cases = list(residual_dominant.split("test"))
        preds = np.stack([c.true_lfc for c in cases])
        with pytest.raises(ImportError, match="not installed"):
            cell_eval_metrics(preds, cases, residual_dominant, strict=True)
