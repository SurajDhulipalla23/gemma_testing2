"""The ablation ladder end to end, and the credit decomposition."""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.arms import ARMS, CREDIT_ANCHORS, TRUNCATION_LADDER, get_arm, truncation_arms
from cgablate.credit import (
    CreditDecomposition,
    InterpretationThresholds,
    cross_dataset_contrast,
    decompose,
)
from cgablate.eval import Estimate
from cgablate.runner import run_arm, run_ladder


def _run(name, dataset, generations, decoder, config, spec, **kw):
    return run_arm(
        get_arm(name),
        dataset,
        generations=generations,
        reference_decoder=decoder,
        training_config=config,
        metric_spec=spec,
        n_boot=200,
        seeds=(0, 1, 2, 3, 4),
        **kw,
    )


class TestArmRegistry:
    def test_every_arm_in_the_spec_is_present(self):
        expected = {"D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D9", "D10"}
        assert expected <= set(ARMS)

    def test_truncation_family_covers_the_spec_ladder(self):
        assert len(truncation_arms()) == len(TRUNCATION_LADDER)
        assert "D8_kall" in ARMS and "D8_k5" in ARMS

    def test_credit_anchors_are_the_four_plus_baseline(self):
        assert CREDIT_ANCHORS == ("D1", "D2", "D3", "D6", "D7")

    def test_arms_needing_no_generation_are_cheap(self):
        # Sec. 11: D2 and D4-D10 need no new LM generation, which is what keeps
        # the compute budget in single-digit GPU-hours.
        free = {n for n, a in ARMS.items() if not a.needs_generation}
        assert {"D0", "D1", "D2", "D6", "D7", "D10"} <= free

    def test_unknown_arm_is_rejected(self):
        with pytest.raises(KeyError, match="unknown arm"):
            get_arm("D99")

    def test_retrain_arms_are_marked(self):
        assert {a.name for a in ARMS.values() if a.retrain} == {"D6", "D7", "D9", "D10"}


class TestArmExecution:
    def test_every_arm_runs(self, residual_dominant, generations, reference_decoder,
                            training_config, metric_spec):
        for name in ARMS:
            result = _run(name, residual_dominant, generations, reference_decoder,
                          training_config, metric_spec)
            assert result.per_perturbation.shape[0] == len(residual_dominant.split("test"))
            # D0 is exempt: see test_zero_arm_is_unscoreable_under_a_correlation_metric.
            if name != "D0":
                assert np.isfinite(result.estimate.point), name

    def test_zero_arm_predicts_no_change(self, residual_dominant, generations,
                                         reference_decoder, training_config, metric_spec):
        result = _run("D0", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        assert not result.predictions.any()

    def test_zero_arm_is_unscoreable_under_a_correlation_metric(
        self, residual_dominant, generations, reference_decoder, training_config, metric_spec
    ):
        # A constant prediction has no defined Pearson correlation, so the
        # spec's "absolute floor" cannot be expressed in the primary metric at
        # all. This is a property of the metric the field reports, not a bug
        # here, and it is why D0 must be read under MAE instead.
        result = _run("D0", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        assert np.isnan(result.estimate.point)
        assert result.estimate.n_nan == result.estimate.n

        from cgablate.eval import mae

        truth = np.stack([c.true_lfc for c in residual_dominant.split("test")])
        assert np.isfinite(mae(result.predictions, truth))

    def test_undecoded_arm_reports_the_baseline_itself(self, residual_dominant, generations,
                                                       reference_decoder, training_config,
                                                       metric_spec):
        result = _run("D1", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        cases = residual_dominant.split("test")
        np.testing.assert_allclose(
            result.predictions, np.stack([c.mean_shift_lfc for c in cases])
        )

    def test_stochastic_arms_keep_the_whole_null_distribution(self, residual_dominant,
                                                              generations, reference_decoder,
                                                              training_config, metric_spec):
        # Sec. 4.1: report the null distribution, not a point estimate.
        result = _run("D4", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        assert len(result.realizations) == 20
        assert result.null_report is not None
        assert result.null_report.valid, result.null_report.summary()

    def test_retrain_arms_record_every_seed(self, residual_dominant, generations,
                                            reference_decoder, training_config, metric_spec):
        result = _run("D7", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        assert len(result.training_records) == 5
        assert sorted(result.per_seed) == [0, 1, 2, 3, 4]
        assert len({r.config_fingerprint for r in result.training_records}) == 1

    def test_retrain_arm_without_a_config_is_refused(self, residual_dominant, generations,
                                                     reference_decoder, metric_spec):
        with pytest.raises(ValueError, match="shared training config"):
            run_arm(get_arm("D6"), residual_dominant, generations=generations,
                    reference_decoder=reference_decoder, metric_spec=metric_spec)

    def test_arm_needing_generations_without_them_is_refused(self, residual_dominant,
                                                             reference_decoder, metric_spec):
        with pytest.raises(KeyError, match="needs a cached generation"):
            run_arm(get_arm("D3"), residual_dominant, generations={},
                    reference_decoder=reference_decoder, metric_spec=metric_spec)

    def test_reference_arm_without_a_decoder_is_refused(self, residual_dominant, generations,
                                                        metric_spec):
        with pytest.raises(ValueError, match="needs a reference decoder"):
            run_arm(get_arm("D2"), residual_dominant, generations=generations,
                    metric_spec=metric_spec)

    def test_d9_discards_identity(self, residual_dominant, generations, reference_decoder,
                                  training_config, metric_spec):
        result = _run("D9", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        # Two features in, so the decoder cannot be using gene identity at all.
        assert result.training_records[0].decoder.weights.shape[0] == 2

    def test_d10_embedding_is_zero_for_unseen_perturbations(self, residual_dominant,
                                                            generations, reference_decoder,
                                                            training_config, metric_spec):
        from cgablate.runner import perturbation_vocabulary

        vocab = perturbation_vocabulary(residual_dominant.split("train"))
        test_perts = {c.perturbation for c in residual_dominant.split("test")}
        # The fixture's split is by perturbation, so held-out perturbations must
        # not appear in the vocabulary -- otherwise D10 would be a lookup.
        assert not (test_perts & set(vocab))
        result = _run("D10", residual_dominant, generations, reference_decoder,
                      training_config, metric_spec)
        assert np.isfinite(result.estimate.point)

    def test_truncation_ladder_is_informative(self, residual_dominant, generations,
                                              reference_decoder, training_config, metric_spec):
        # Sec. 10 fig. 3: the information-value curve. The full list should not
        # be beaten by its own first five entries.
        results = {
            arm.name: _run(arm.name, residual_dominant, generations, reference_decoder,
                           training_config, metric_spec)
            for arm in truncation_arms()
        }
        assert results["D8_kall"].point >= results["D8_k5"].point

    def test_run_ladder_keys_by_arm(self, residual_dominant, generations, reference_decoder,
                                    training_config, metric_spec):
        out = run_ladder(
            [get_arm(n) for n in ("D0", "D1", "D2", "D3")],
            residual_dominant,
            generations=generations,
            reference_decoder=reference_decoder,
            training_config=training_config,
            metric_spec=metric_spec,
            n_boot=100,
        )
        assert sorted(out) == ["D0", "D1", "D2", "D3"]


def _anchor_values(dataset, generations, decoder, config, spec):
    return {
        name: _run(name, dataset, generations, decoder, config, spec).per_perturbation
        for name in CREDIT_ANCHORS
    }


class TestCreditDecomposition:
    def test_requires_all_anchors(self):
        with pytest.raises(KeyError, match="missing"):
            decompose("x", {"D1": np.zeros(5), "D3": np.zeros(5)})

    def test_refuses_mismatched_perturbation_counts(self):
        vals = {a: np.zeros(5) for a in CREDIT_ANCHORS}
        vals["D3"] = np.zeros(6)
        with pytest.raises(ValueError, match="disagree on perturbation count"):
            decompose("x", vals)

    def test_resolvable_band_yields_a_credit_fraction(self, residual_dominant, generations,
                                                      reference_decoder, training_config,
                                                      metric_spec):
        vals = _anchor_values(residual_dominant, generations, reference_decoder,
                              training_config, metric_spec)
        d = decompose("synthetic", vals, n_boot=400)
        assert not d.band_degenerate
        assert d.band_width > 0
        assert np.isfinite(d.credit_fraction.point)
        assert d.credit_fraction.lo <= d.credit_fraction.point <= d.credit_fraction.hi

    def test_collapsed_band_is_flagged_not_divided_by(self, mean_shift_dominant,
                                                      make_generations,
                                                      make_reference_decoder,
                                                      training_config, metric_spec):
        # The Phase 1 gate: if ceiling is not resolvably above floor, the credit
        # fraction is undefined and that finding becomes the paper.
        gens = make_generations(mean_shift_dominant)
        decoder = make_reference_decoder(mean_shift_dominant, gens)
        vals = _anchor_values(mean_shift_dominant, gens, decoder, training_config, metric_spec)
        d = decompose("synthetic", vals, n_boot=400)
        assert d.band_degenerate
        assert np.isnan(d.credit_fraction.point)
        assert any("PHASE 1 GATE" in line for line in d.interpretation())

    def test_band_uses_a_paired_test_not_overlapping_margins(self):
        # Floor and ceiling are scored on the same perturbations, so their
        # marginal intervals share most of their variance. Requiring those
        # margins to be disjoint would call a clearly real band degenerate.
        rng = np.random.default_rng(0)
        base = rng.normal(0.3, 0.25, 120)  # wide spread across perturbations
        vals = {
            "D1": base,
            "D2": base + 0.02,
            "D3": base + 0.03,
            "D6": base,
            "D7": base + 0.05,  # small but perfectly consistent band
        }
        d = decompose("x", vals, n_boot=600)
        # The margins do overlap...
        assert d.ceiling.lo < d.floor.hi
        # ...but the paired band is unambiguous, so the band is not degenerate.
        assert d.band is not None and d.band.excludes_zero
        assert not d.band_degenerate
        assert np.isfinite(d.credit_fraction.point)

    def test_band_with_no_real_difference_is_degenerate(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0.3, 0.25, 120)
        vals = {a: base + 0.001 * i for i, a in enumerate(CREDIT_ANCHORS)}
        d = decompose("x", vals, n_boot=600)
        assert d.band_degenerate
        assert np.isnan(d.credit_fraction.point)

    def test_credit_fraction_rises_with_edit_fidelity(self, residual_dominant,
                                                      make_generations,
                                                      make_reference_decoder,
                                                      training_config, metric_spec):
        # The headline quantity must actually respond to how much real work the
        # upstream model does, or it is measuring nothing.
        def fraction(fidelity):
            gens = make_generations(residual_dominant, edit_fidelity=fidelity)
            decoder = make_reference_decoder(residual_dominant, gens)
            vals = _anchor_values(residual_dominant, gens, decoder, training_config, metric_spec)
            return decompose("synthetic", vals, n_boot=300).credit_fraction.point

        assert fraction(0.95) > fraction(0.02)

    def test_interpretation_fires_when_the_decoder_recovers_the_gap(self):
        # Sec. 7.4: if D2 recovers >= 80% of D3's delta over D1, the headline
        # number is substantially a decoder result.
        rng = np.random.default_rng(0)
        base = rng.normal(0.1, 0.05, 80)
        vals = {
            "D1": base,
            "D2": base + 0.19,   # recovers 95% of D3's delta over D1
            "D3": base + 0.20,
            "D6": base - 0.05,
            "D7": base + 0.60,
        }
        d = decompose("x", vals, n_boot=300)
        assert d.d2_recovery.point >= 0.8
        assert any("substantially a decoder result" in s for s in d.interpretation())

    def test_interpretation_fires_when_the_ceiling_is_saturated(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0.1, 0.02, 80)
        vals = {
            "D1": base,
            "D2": base + 0.10,
            "D3": base + 0.49,
            "D6": base,
            "D7": base + 0.50,
        }
        d = decompose("x", vals, n_boot=300)
        assert d.ceiling_saturated
        assert any("binding constraint" in s for s in d.interpretation())

    def test_interpretation_fires_when_the_floor_is_saturated(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0.1, 0.02, 80)
        vals = {
            "D1": base - 0.30,
            "D2": base,
            "D3": base + 0.01,
            "D6": base,
            "D7": base + 0.50,
        }
        d = decompose("x", vals, n_boot=300)
        assert d.floor_saturated
        assert any("dominated by dataset marginals" in s for s in d.interpretation())

    def test_seed_variance_dominance_is_surfaced(self):
        rng = np.random.default_rng(0)
        base = rng.normal(0.3, 0.02, 60)
        vals = {a: base.copy() for a in CREDIT_ANCHORS}
        vals["D7"] = base + 0.5
        # Seed means spread 0.1-0.5 around a floor of 0.3, far wider than the
        # perturbation-sampling SE, but still well below the 0.8 ceiling.
        floor_by_seed = {s: base - 0.2 + 0.1 * s for s in range(5)}
        d = decompose("x", vals, floor_by_seed=floor_by_seed, n_boot=300)
        assert "SEED VARIANCE DOMINATES" in d.seed_warning
        assert any("single-run decoder numbers are not reliable" in s for s in d.interpretation())

    def test_band_plot_row_has_every_marker(self, residual_dominant, generations,
                                            reference_decoder, training_config, metric_spec):
        vals = _anchor_values(residual_dominant, generations, reference_decoder,
                              training_config, metric_spec)
        row = decompose("synthetic", vals, n_boot=200).band_plot_row()
        assert set(row) >= {"floor", "ceiling", "d1", "d2", "d3", "credit_fraction"}

    def test_to_dict_is_serialisable(self, residual_dominant, generations, reference_decoder,
                                     training_config, metric_spec):
        import json

        vals = _anchor_values(residual_dominant, generations, reference_decoder,
                              training_config, metric_spec)
        payload = decompose("synthetic", vals, n_boot=200).to_dict()
        assert json.loads(json.dumps(payload))["dataset"] == "synthetic"


class TestCrossDatasetContrast:
    def _decomp(self, name, gap, fraction):
        est = lambda v: Estimate(v, v - 0.01, v + 0.01, 0.01, 50)
        return CreditDecomposition(
            dataset=name,
            metric_definition_id="test",
            d1=est(0.1),
            d2=est(0.2),
            d3=est(0.3),
            floor=est(0.0),
            ceiling=est(1.0),
            credit_fraction=est(fraction),
            d2_recovery=est(0.5),
            apparent_gap=gap,
        )

    def test_detects_that_gap_does_not_track_credit(self):
        # Sec. 1.2's hypothesis: a near-zero or negative correlation supports it.
        decomps = [
            self._decomp("tahoe", 0.30, 0.10),
            self._decomp("norman", 0.21, 0.30),
            self._decomp("l1000", 0.02, 0.80),
        ]
        out = cross_dataset_contrast(decomps)
        assert out["n_datasets"] == 3
        assert out["correlation"] < 0

    def test_detects_that_gap_does_track_credit(self):
        decomps = [
            self._decomp("tahoe", 0.30, 0.80),
            self._decomp("norman", 0.21, 0.50),
            self._decomp("l1000", 0.02, 0.10),
        ]
        assert cross_dataset_contrast(decomps)["correlation"] > 0.9

    def test_marks_itself_underpowered_with_too_few_datasets(self):
        out = cross_dataset_contrast(
            [self._decomp("a", 0.3, 0.2), self._decomp("b", 0.1, 0.5)]
        )
        assert out["underpowered"]

    def test_excludes_degenerate_datasets(self):
        good = self._decomp("good", 0.3, 0.4)
        bad = self._decomp("bad", 0.1, 0.4)
        bad.ceiling = Estimate(0.0, -0.01, 0.01, 0.01, 50)  # collapsed band
        out = cross_dataset_contrast([good, bad])
        assert "bad" in out["excluded"]
        assert out["n_datasets"] == 1
