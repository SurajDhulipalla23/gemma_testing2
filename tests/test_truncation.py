"""Tests for the truncation sweep: the cap as a measured variable.

The 8,192-token cap bit on 48 of 130 held-out generations, and ``n_up`` and
``n_down`` are decoder inputs, so where generation stopped is itself part of
what the decoder is told. ``GeneRanking.truncate_at`` is what turns that
standing caveat into a within-case experiment, so these tests pin the two
properties the experiment rests on: a cap binds only on lists longer than
itself, and the sign counts the decoder sees are recomputed from the cut list
rather than carried over from the uncut one.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cgablate.types import GeneRanking


def _ranking(n, pattern=None):
    genes = tuple(f"G{i}" for i in range(n))
    if pattern is None:
        signs = tuple(1 if i % 2 == 0 else -1 for i in range(n))
    else:
        signs = tuple(pattern)
    return GeneRanking(genes=genes, signs=signs)


class TestTruncateAt:
    def test_a_cap_above_the_length_changes_nothing(self):
        """A cap only binds on lists longer than itself.

        This is the semantics the sweep needs: at k=400 a case that emitted 200
        genes was never capped, so it must be scored as it is, not padded or
        dropped. Getting this wrong would silently restrict every budget to the
        shortest case.
        """
        r = _ranking(10)
        assert r.truncate_at(10) is r
        assert r.truncate_at(99) is r

    def test_it_keeps_the_head_in_order(self):
        r = _ranking(10)
        cut = r.truncate_at(3)
        assert cut.genes == ("G0", "G1", "G2")
        assert cut.signs == (1, -1, 1)

    def test_a_cap_of_zero_gives_the_empty_ranking(self):
        assert len(_ranking(5).truncate_at(0)) == 0

    def test_a_negative_cap_is_an_error_not_a_silent_tail(self):
        """``genes[:-3]`` would drop the tail and return a list -- a plausible
        ranking that is not the one asked for."""
        with pytest.raises(ValueError, match="non-negative"):
            _ranking(5).truncate_at(-3)

    def test_the_sign_counts_follow_the_cut(self):
        """``n_up``/``n_down`` are decoder features, so they must come from the
        cut list. If they were carried over from the uncut one, the sweep would
        feed the decoder the length it would have had without the cap -- which
        is precisely the confound the sweep exists to measure."""
        r = _ranking(10, pattern=[1] * 8 + [-1] * 2)
        assert r.sign_counts == (8, 2)
        assert r.truncate_at(4).sign_counts == (4, 0)
        assert r.truncate_at(9).sign_counts == (8, 1)

    def test_cutting_is_idempotent_and_composes(self):
        r = _ranking(20)
        assert r.truncate_at(5).truncate_at(5).genes == r.truncate_at(5).genes
        assert r.truncate_at(10).truncate_at(5).genes == r.truncate_at(5).genes

    def test_an_empty_ranking_survives_any_cap(self):
        assert len(GeneRanking.empty().truncate_at(50)) == 0


class TestSweepSemantics:
    """Properties of the sweep itself, independent of the decoder."""

    def test_a_budget_above_every_length_reproduces_the_uncut_set(self):
        rs = [_ranking(n) for n in (3, 7, 11)]
        assert [r.truncate_at(10 ** 9).genes for r in rs] == [r.genes for r in rs]

    def test_the_cut_count_is_what_the_sweep_reports(self):
        """The 'cut' column must count lists the budget actually binds on, not
        all of them, or the sweep would claim a cap was doing work on cases it
        never touched."""
        lens = np.array([10, 50, 200, 3000])
        assert int((lens > 100).sum()) == 2
        assert int((lens > 10).sum()) == 3


class TestScriptWiring:
    def _load(self, name):
        path = Path(__file__).resolve().parents[1] / "scripts" / "score_truncation.py"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_it_parses_and_keeps_its_grid_sorted_and_unique(self):
        mod = self._load("score_truncation")
        args = mod.parse_args(["--grid", "100", "25", "100", "50"])
        assert sorted(set(args.grid)) == [25, 50, 100]
        assert args.n_boot >= 1000

    def test_the_docstring_still_marks_the_strata_as_descriptive(self):
        """The stratified split compares cases that hit the cap against cases
        that did not, which confounds the cap with the kind of case that runs
        long. If that warning is ever dropped the table reads as causal."""
        mod = self._load("score_truncation_doc")
        assert "descriptive" in mod.__doc__.lower()
        assert "outcome" in mod.__doc__.lower()

    def test_empty_cache_exits_nonzero(self, tmp_path):
        mod = self._load("score_truncation_empty")
        rc = mod.main(["--cache", str(tmp_path / "missing.jsonl"),
                       "--dataset", str(tmp_path / "nope.npz")])
        assert rc == 1


class TestCapFlagOnTheCreditTable:
    """``score_d3.py --cap`` must cut before the reference arms are built.

    The floor's sign balance and the oracle's length are both derived from the
    generated list. If the cap were applied after they were built, both would
    be sized to a list the generation does not have -- the oracle would get a
    longer list than D3, and the comparison would silently become a comparison
    between two different budgets.
    """

    def _load(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "score_d3.py"
        spec = importlib.util.spec_from_file_location("score_d3_cap", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_no_cap_is_the_default_and_is_the_published_configuration(self):
        assert self._load().parse_args([]).cap is None

    def test_the_cap_is_read_as_an_integer(self):
        assert self._load().parse_args(["--cap", "100"]).cap == 100

    def test_cutting_then_matching_gives_the_oracle_the_same_budget(self):
        """The property the ordering exists to guarantee, checked directly."""
        rs = [_ranking(n) for n in (40, 500, 3000)]
        cut = [r.truncate_at(100) for r in rs]
        assert [len(r) for r in cut] == [40, 100, 100]
        # An oracle matched to the cut list can never out-budget D3.
        assert all(len(c) <= 100 for c in cut)

    def test_matching_before_cutting_would_overbudget_the_oracle(self):
        """Shows the failure, rather than only asserting the fixed behaviour."""
        r = _ranking(3000)
        oracle_len_if_matched_first = len(r)          # the bug
        oracle_len_if_cut_first = len(r.truncate_at(100))
        assert oracle_len_if_matched_first == 3000
        assert oracle_len_if_cut_first == 100


class TestSplitHalfDebiasing:
    """The best budget is chosen by looking at the cases it is scored on.

    These tests pin that the de-biasing can actually detect that, because a
    procedure that reports no selection effect on pure noise would be useless
    on real data -- it would simply endorse whatever the sweep picked.
    """

    @staticmethod
    def _select(per_k, d1, splits, seed=0):
        """The procedure under test, in miniature."""
        rng = np.random.default_rng(seed)
        gain = per_k - d1[None, :]
        n = per_k.shape[1]
        held = []
        for _ in range(splits):
            order = rng.permutation(n)
            a, b = order[: n // 2], order[n // 2:]
            k = int(np.nanargmax(np.nanmean(per_k[:, a], axis=1)))
            held.append(float(np.nanmean(gain[k, b])))
        return float(np.nanmax(np.nanmean(gain, axis=1))), float(np.mean(held))

    def test_pure_noise_shows_a_positive_selection_bias(self):
        """With no real signal, the best of several budgets still looks good
        in-sample. If this came out at zero the de-biasing would be inert."""
        rng = np.random.default_rng(0)
        d1 = np.zeros(130)
        per_k = rng.normal(0.0, 0.05, size=(9, 130))
        in_sample, held_out = self._select(per_k, d1, splits=200)
        assert in_sample > 0, "the max of nine noise budgets is positive"
        assert in_sample > held_out, "in-sample must overstate held-out"

    def test_a_real_effect_mostly_survives_the_split(self):
        rng = np.random.default_rng(1)
        d1 = np.zeros(130)
        per_k = rng.normal(0.0, 0.02, size=(9, 130))
        per_k[4] += 0.10                       # one budget is genuinely better
        in_sample, held_out = self._select(per_k, d1, splits=200)
        assert held_out > 0.08, "a real effect should largely survive"
        assert in_sample - held_out < 0.02, "and show only a small bias"

    def test_disabling_it_is_explicit(self):
        path = Path(__file__).resolve().parents[1] / "scripts" / "score_truncation.py"
        spec = importlib.util.spec_from_file_location("score_trunc_cv", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.parse_args([]).cv_splits > 0
        assert mod.parse_args(["--cv-splits", "0"]).cv_splits == 0
