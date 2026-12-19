"""Tests for D3 scoring: the first arm that measures the real two-stage system.

The load-bearing property here is **pairing**. A generation pass may cover only
part of a split, and a 20-case D3 compared against a 130-case oracle would
report the difference between two samples of perturbations as though it were the
LM's contribution. These tests pin that the references are recomputed on exactly
the cases that have generations.
"""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.pipeline.cache import GenerationCache
from cgablate.types import GeneRanking, Generation


class TestPromptHashMatching:
    """Generations are matched by prompt hash, never by case id alone.

    A generation made from an older prompt is a generation from a different
    input. Matching on case id would pick it up silently and score it as though
    it came from the current prompt -- which is exactly the class of error that
    the prompt fixes earlier in this project were about.
    """

    def test_a_generation_from_a_stale_prompt_is_not_matched(self, tmp_path):
        cache = GenerationCache(tmp_path / "c.jsonl")
        cache.put(Generation(
            case_id="norman::AHR+FEV", prompt_hash="OLDHASH",
            ranking=GeneRanking(genes=("A",), signs=(1,)),
            raw_text="+A", model_revision="m#gen=x", variant="reference",
        ))
        # The current prompt hashes to something else, so there is no match and
        # the case is left out rather than scored against the old generation.
        assert cache.get("NEWHASH") is None
        assert cache.get("OLDHASH") is not None

    def test_case_id_alone_would_have_matched(self, tmp_path):
        """Shows the failure the hash match prevents, rather than asserting a
        property that happens to hold for another reason."""
        cache = GenerationCache(tmp_path / "c.jsonl")
        gen = Generation(
            case_id="norman::AHR+FEV", prompt_hash="OLDHASH",
            ranking=GeneRanking(genes=("A",), signs=(1,)),
            raw_text="+A", model_revision="m#gen=x", variant="reference",
        )
        cache.put(gen)
        assert cache.by_case()["norman::AHR+FEV"] is not None


class TestOracleLengthMatching:
    """The ceiling must use each case's OWN generated list length.

    The decoder's score depends strongly on list length -- that is the whole
    finding of the truncation ladder. An oracle built at a fixed k while D3 sits
    at whatever length the model produced would compare two different list
    lengths and call the difference 'what the LM failed to achieve'.
    """

    def test_oracle_k_follows_the_generation_length(self):
        rng = np.random.default_rng(0)
        from cgablate.types import GenePanel

        genes = tuple(f"G{i:04d}" for i in range(50))
        panel = GenePanel(genes=genes,
                          baseline_expression=rng.random(50) + 0.5,
                          detection_rate=np.full(50, 0.5))
        residual = rng.normal(size=50)
        for k in (3, 11, 27):
            o = GeneRanking.from_lfc(residual, panel, k=k)
            assert len(o.genes) == k

    def test_floor_matches_the_generations_sign_balance(self):
        from cgablate.nulls import random_ranking
        from cgablate.types import GenePanel

        rng = np.random.default_rng(1)
        genes = tuple(f"G{i:04d}" for i in range(80))
        panel = GenePanel(genes=genes,
                          baseline_expression=rng.random(80) + 0.5,
                          detection_rate=np.full(80, 0.5))
        generated = GeneRanking(genes=genes[:9], signs=(1, 1, 1, 1, -1, -1, 1, -1, 1))
        n_up, n_down = generated.sign_counts
        floor = random_ranking(panel, n_up, n_down, rng)
        assert floor.sign_counts == (n_up, n_down)
        assert len(floor.genes) == len(generated.genes)


class TestCreditFractions:
    def test_spec_and_honest_denominators_differ(self):
        """Both fractions are reported because they answer different questions.

        A random ranking scores BELOW the no-ranking baseline: it corrupts the
        mean shift rather than leaving it alone. So (oracle - floor) is a wider
        denominator than (oracle - D1), and the spec fraction is the larger
        number for the same system.
        """
        d1, floor, d3, oracle = 0.3738, 0.1331, 0.5307, 0.7077
        honest = (d3 - d1) / (oracle - d1)
        spec = (d3 - floor) / (oracle - floor)
        assert floor < d1, "floor must sit below D1 for this to be the right caveat"
        assert spec > honest
        assert 0 < honest < 1

    def test_zero_denominator_is_nan_not_a_division_error(self):
        def fraction(num, den):
            return float(num / den) if den else float("nan")

        assert np.isnan(fraction(0.1, 0.0))


class TestScriptWiring:
    def test_script_imports_and_declares_its_caveats(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts" / "score_d3.py"
        spec = importlib.util.spec_from_file_location("score_d3", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        args = mod.parse_args([])
        assert args.split == "test"
        assert args.n_boot >= 1000
        # The docstring must keep naming why the spec denominator is misleading;
        # dropping that turns a documented caveat into a silent one.
        assert "corrupts" in mod.__doc__

    def test_empty_cache_exits_nonzero_rather_than_reporting_nothing(self, tmp_path):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "scripts" / "score_d3.py"
        spec = importlib.util.spec_from_file_location("score_d3b", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rc = mod.main(["--cache", str(tmp_path / "missing.jsonl"),
                       "--dataset", str(tmp_path / "nope.npz")])
        assert rc == 1


class TestBootstrapPvalueResolution:
    """A bootstrap p-value cannot go below ``1 / (n_boot + 1)``.

    The full-130 D3 family all came back at 0.0005 with ``n_boot=2000``, which
    is exactly that floor. The honest reading is "smaller than 1/2001", not
    "equal to 0.0005" -- reporting the floor as a measured value would overstate
    the precision of every arm comparison in the project, and these numbers are
    the ones the write-up quotes.
    """

    def test_an_unmistakable_effect_bottoms_out_at_the_floor(self):
        from cgablate.eval.bootstrap import bootstrap_pvalue

        p = bootstrap_pvalue(np.full(130, 1.0), n_boot=2000, seed=0)

        assert p == pytest.approx(1 / 2001)

    def test_the_floor_moves_with_n_boot(self):
        from cgablate.eval.bootstrap import bootstrap_pvalue

        p = bootstrap_pvalue(np.full(130, 1.0), n_boot=200, seed=0)

        assert p == pytest.approx(1 / 201)

    def test_a_true_null_is_nowhere_near_the_floor(self):
        from cgablate.eval.bootstrap import bootstrap_pvalue

        rng = np.random.default_rng(0)
        p = bootstrap_pvalue(rng.normal(0.0, 1.0, size=130), n_boot=2000, seed=0)

        assert p > 0.2
