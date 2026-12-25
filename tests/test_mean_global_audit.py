"""Tests for the ``Mean Global prediction:`` fidelity audit.

The audit makes two kinds of claim and these tests separate them. The fidelity
claims -- the field is built from the released deltas exactly, and the prompt
and the scored arms use the same mean shift -- are checks that must *fail loudly*
when violated, because a divergence there would be told to the model and scored
against, and would read as a model result. The structural claim -- that the
prompt's two gene-list fields should be distinct -- is a judgement about the
card's intent, so it is reported with a stated threshold and does not fail the
run.

What is pinned hardest here is the shape of the field: ``mean_global_list`` must
emit an **unsigned** profile list. An earlier version of the prompt emitted a
signed residual ranking there, which is the wrong kind of object rather than
merely different content, and every generation made with it would have been
scored as though it came from the reference prompt.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cgablate.data import make_dataset
from cgablate.data.synthetic import SyntheticSpec
from cgablate.pipeline.prompt import mean_global_list
from cgablate.types import GenePanel


def _load(name="audit_mean_global"):
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_mean_global.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()
RELEASE = Path(__file__).resolve().parents[1] / "data" / "cellgemma" / "decoders" / "norman"


class TestJaccard:
    def test_identical_sets_are_one(self):
        assert MOD.jaccard(["a", "b"], ["b", "a"]) == 1.0

    def test_disjoint_sets_are_zero(self):
        assert MOD.jaccard(["a"], ["b"]) == 0.0

    def test_two_empty_lists_are_undefined_not_one(self):
        """An empty-vs-empty comparison has no overlap to report; calling it a
        perfect match would make a broken rendering look ideal."""
        assert np.isnan(MOD.jaccard([], []))

    def test_it_ignores_order_and_duplicates(self):
        assert MOD.jaccard(["a", "a", "b"], ["b", "a"]) == 1.0


class TestTheFieldIsAnUnsignedProfileList:
    def _case_and_panel(self):
        ds = make_dataset(SyntheticSpec(n_genes=50, n_perturbations=6, seed=11))
        return next(iter(ds.cases)), ds.panel

    def test_no_entry_carries_a_sign(self):
        """The regression that matters: a signed ``+GENE``/``-GENE`` list here
        is the model's *output* format, not the baseline-profile field."""
        case, panel = self._case_and_panel()
        for gene in mean_global_list(case, panel, 1000):
            assert not gene.startswith(("+", "-")), gene

    def test_every_entry_is_a_panel_gene(self):
        case, panel = self._case_and_panel()
        assert set(mean_global_list(case, panel, 1000)) <= set(panel.genes)

    def test_non_positive_genes_are_dropped_not_padded(self):
        """``max(0, control + mean_delta)`` floors at zero, and a gene sitting
        at the floor is not expressed. Padding the list to k with those genes
        would tell the model they rank above every gene it omits."""
        genes = tuple(f"G{i}" for i in range(4))
        panel = GenePanel(genes=genes,
                          baseline_expression=np.array([5.0, 0.0, 3.0, 0.0]),
                          detection_rate=np.full(4, 0.5))
        case = type("C", (), {"mean_shift_lfc": np.array([0.0, -9.0, 0.0, 0.0])})()
        out = mean_global_list(case, panel, 1000)
        assert out == ("G0", "G2")

    def test_it_ranks_the_shifted_profile_not_the_control(self):
        """If the shift were ignored the field would be a copy of the control
        ranking, and the prompt would carry no mean-response information."""
        genes = ("A", "B")
        panel = GenePanel(genes=genes,
                          baseline_expression=np.array([1.0, 2.0]),
                          detection_rate=np.full(2, 0.5))
        case = type("C", (), {"mean_shift_lfc": np.array([5.0, 0.0])})()
        assert mean_global_list(case, panel, 1000) == ("A", "B")

    def test_k_truncates_from_the_top(self):
        case, panel = self._case_and_panel()
        full = mean_global_list(case, panel, 1000)
        assert mean_global_list(case, panel, 3) == full[:3]


class TestThresholds:
    def test_the_cell_to_cell_figure_is_the_measured_one(self):
        """0.529 is the median Jaccard between two released control cells, from
        controls_sample.json. It is the yardstick the redundancy check reads
        against, so it must not drift into a round number."""
        assert MOD.CELL_TO_CELL_JACCARD == 0.529

    def test_the_redundancy_threshold_sits_above_the_cell_spread(self):
        """A threshold at or below the natural cell-to-cell overlap would flag
        the card's own prompt structure as defective."""
        assert MOD.REDUNDANCY_THRESHOLD > MOD.CELL_TO_CELL_JACCARD

    def test_a_pooled_rendering_trips_the_threshold(self):
        assert 0.9175 > MOD.REDUNDANCY_THRESHOLD

    def test_a_per_cell_rendering_does_not(self):
        assert 0.5175 <= MOD.REDUNDANCY_THRESHOLD


class TestFailureWiring:
    def test_fidelity_failures_set_a_nonzero_exit(self):
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "audit_mean_global.py").read_text()
        assert "return 1 if failures else 0" in src

    def test_the_structural_check_does_not_append_a_failure(self):
        """Check 3 is a judgement, not a fact the release states, so it reports
        and does not fail the run. If it ever starts appending to `failures`,
        the audit stops being usable as a gate on fidelity alone."""
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "audit_mean_global.py").read_text()
        section = src.split("3. Are the two gene-list fields")[1].split(
            "4. The preamble")[0]
        assert "failures.append" not in section

    def test_zero_fill_is_reported_rather_than_silently_accepted(self):
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "audit_mean_global.py").read_text()
        assert "zero-filled, not imputed" in src


@pytest.mark.skipif(not (RELEASE / "mean_delta_global.json").exists(),
                    reason="released decoder not present")
class TestAgainstTheRelease:
    def test_it_passes_on_the_real_release(self, tmp_path):
        rc = _load("audit_mean_global_live").main(
            ["--limit", "5", "--out", str(tmp_path / "o.json")])
        assert rc == 0

    def test_a_tampered_prompt_mean_shift_is_caught(self, tmp_path):
        """The silent failure check 2 exists for: the prompt telling the model
        one baseline while the arms score against another."""
        import dataclasses

        from cgablate.data import load_npz, save_npz
        src = Path("artifacts/datasets/norman.npz")
        if not src.exists():
            pytest.skip("norman dataset not materialised")
        ds = load_npz(src)
        bad = dataclasses.replace(ds, cases=tuple(
            dataclasses.replace(c, mean_shift_lfc=c.mean_shift_lfc + 1.0)
            for c in ds.cases))
        p = tmp_path / "tampered.npz"
        save_npz(p, bad)
        rc = _load("audit_mean_global_bad").main(
            ["--datasets", str(p), "--limit", "2",
             "--out", str(tmp_path / "o.json")])
        assert rc == 1
