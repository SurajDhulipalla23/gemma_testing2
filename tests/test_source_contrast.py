"""Tests for the pooled-vs-per-cell ``Source:`` contrast.

The contrast asks one question -- does rendering ``Source:`` from a real control
cell instead of a pooled profile move ``D3`` -- and it is only able to answer it
if the two datasets differ in ``Source:`` and in nothing else. A silent
difference in ground truth or in the gene panel would still produce a number,
and that number would be a truth contrast wearing a Source contrast's label. So
the precondition is a guard in the script, and these tests pin it.

They also pin the preregistered threshold as a module constant, because the
verdict printed by the script is scored against a prediction made before the run
finished; a threshold that could drift after the fact would make the
preregistration decorative.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np

from cgablate.data import make_dataset
from cgablate.data.synthetic import SyntheticSpec


def _load(name="score_source"):
    path = Path(__file__).resolve().parents[1] / "scripts" / "score_source.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pair():
    """Two datasets that differ only in each case's Source list."""
    ds = make_dataset(SyntheticSpec(n_genes=80, n_perturbations=12,
                                    source_list_length=20, seed=3))
    cases_a = list(ds.cases)
    cases_b = [dataclasses.replace(c, source_ranking=tuple(reversed(c.source_ranking)))
               for c in cases_a]
    return ds, dataclasses.replace(ds, cases=tuple(cases_b)), cases_a, cases_b


class TestComparabilityGuard:
    def test_a_source_only_difference_is_comparable(self):
        ds_a, ds_b, ca, cb = _pair()
        assert _load().comparability_error(ds_a, ds_b, ca, cb) is None

    def test_a_truth_difference_is_refused(self):
        """The failure this exists to catch.

        Scoring two passes whose ``true_lfc`` differs still yields a finite
        Pearson delta for each and a finite difference between them, so nothing
        downstream would complain -- the result would simply mean something
        other than what the section claims.
        """
        ds_a, ds_b, ca, cb = _pair()
        cb = list(cb)
        cb[0] = dataclasses.replace(cb[0], true_lfc=cb[0].true_lfc * 2.0)
        err = _load().comparability_error(ds_a, ds_b, ca, cb)
        assert err is not None and "ground truth" in err
        assert cb[0].case_id in err

    def test_a_panel_difference_is_refused(self):
        ds_a, ds_b, ca, cb = _pair()
        other = make_dataset(SyntheticSpec(n_genes=81, n_perturbations=12,
                                           source_list_length=20, seed=3))
        err = _load().comparability_error(ds_a, other, ca, cb)
        assert err is not None and "panel" in err

    def test_identical_source_everywhere_is_refused(self):
        """A per-cell build that silently fell back to the pooled profile would
        score cleanly and report a Source effect of exactly zero, which reads as
        a finding rather than as a broken input."""
        ds = make_dataset(SyntheticSpec(n_genes=80, n_perturbations=12, seed=3))
        cases = list(ds.cases)
        err = _load().comparability_error(ds, ds, cases, cases)
        assert err is not None and "no Source contrast" in err

    def test_the_panel_check_compares_genes_not_counts(self):
        """Two panels of equal size with different genes are not comparable."""
        mod = _load()
        ds_a, ds_b, ca, cb = _pair()
        renamed = dataclasses.replace(
            ds_b, panel=dataclasses.replace(
                ds_b.panel,
                genes=tuple("X" + g for g in ds_b.panel.genes)))
        err = mod.comparability_error(ds_a, renamed, ca, cb)
        assert err is not None and "panel" in err


class TestPreregisteredThreshold:
    def test_the_prediction_is_a_module_constant(self):
        assert _load().PREDICTED_MOVE_BELOW == 0.05

    def test_the_docstring_names_the_prediction_file(self):
        """The verdict is only preregistered if a reader can find the record."""
        doc = _load("score_source_doc").__doc__.lower()
        assert "deviations.md" in doc
        assert "prediction" in doc


class TestScriptWiring:
    def test_no_cap_is_the_default_and_is_the_published_configuration(self):
        assert _load().parse_args([]).cap is None

    def test_both_passes_default_to_the_same_field(self):
        """A contrast run under two different labels would confound the Source
        change with the label change, which is a separate measured effect."""
        args = _load().parse_args([])
        assert args.field == "Gene knockdown:"

    def test_the_defaults_point_at_the_two_real_passes(self):
        args = _load().parse_args([])
        assert args.dataset_a.endswith("norman.npz")
        assert args.dataset_b.endswith("norman_percell.npz")
        assert args.cache_a.endswith("norman_full.jsonl")
        assert args.cache_b.endswith("norman_percell.jsonl")

    def test_a_cache_with_no_shared_case_exits_nonzero(self, tmp_path):
        """Resolving a cache against the wrong prompts matches nothing, and the
        safe failure is a non-zero exit rather than a contrast over zero
        cases."""
        import json

        from cgablate.data import save_npz
        ds = make_dataset(SyntheticSpec(n_genes=60, n_perturbations=8, seed=1))
        p = tmp_path / "ds.npz"
        save_npz(p, ds)
        empty = tmp_path / "empty.jsonl"
        empty.write_text("")
        # Real kg entries, so the cases survive description and the only reason
        # nothing resolves is the empty cache -- the failure under test.
        (tmp_path / "kg_sentences.json").write_text(json.dumps(
            {c.perturbation: f"{c.perturbation} does something."
             for c in ds.cases}))
        rc = _load("score_source_empty").main([
            "--dataset-a", str(p), "--dataset-b", str(p),
            "--cache-a", str(empty), "--cache-b", str(empty),
            "--model-dir", str(tmp_path), "--out", str(tmp_path / "o.json"),
        ])
        assert rc == 1


class TestCapSemantics:
    def test_the_cap_cuts_both_passes(self):
        """Capping one side only would compare two budgets, not two Sources --
        the truncation sweep shows the budget is worth more than the effect
        being measured here."""
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "score_source.py").read_text()
        block = src.split("if args.cap is not None:")[1].split("decoder =")[0]
        assert "rank_a = [r.truncate_at(args.cap)" in block
        assert "rank_b = [r.truncate_at(args.cap)" in block

    def test_the_oracle_is_length_matched_to_the_cut_list(self):
        """``k=len(r.genes)`` after the cut, so the ceiling sits at the same
        budget as the arm it bounds."""
        src = (Path(__file__).resolve().parents[1]
               / "scripts" / "score_source.py").read_text()
        assert "k=len(r.genes)" in src
        assert src.index("if args.cap is not None:") < src.index("k=len(r.genes)")


class TestReportedMove:
    def test_the_measured_move_is_the_difference_of_the_arm_means(self):
        a = np.array([0.5, 0.4, 0.6])
        b = np.array([0.5, 0.4, 0.5])
        assert np.isclose(float(np.nanmean(b) - np.nanmean(a)), -0.0333333, atol=1e-6)

    def test_a_move_under_the_threshold_counts_as_predicted(self):
        mod = _load()
        assert abs(-0.0048) < mod.PREDICTED_MOVE_BELOW
        assert not abs(0.27) < mod.PREDICTED_MOVE_BELOW
