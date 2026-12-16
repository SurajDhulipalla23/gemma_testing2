"""Shuffle nulls and their validation (spec.md Sec. 4.1).

The point of this file is the last class: a validator that only ever passes is
worthless.  :class:`TestValidatorCatchesBadNulls` builds the naive shuffle the
spec warns about and asserts that validation *fails* on it.
"""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.nulls import (
    expression_matched_shuffle,
    random_ranking,
    shuffle_realizations,
    sign_preserving_shuffle,
    validate_nulls,
)
from cgablate.nulls.matched import MatchReport
from cgablate.types import GeneRanking


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestSignPreservingShuffle:
    def test_preserves_identities_counts_and_signs(self, residual_dominant, generations, rng):
        original = generations[residual_dominant.cases[0].case_id].ranking
        shuffled = sign_preserving_shuffle(original, rng)
        assert set(shuffled.genes) == set(original.genes)
        assert shuffled.sign_counts == original.sign_counts
        assert shuffled.signs == original.signs
        # Each gene keeps its own sign: an up gene cannot become a down gene.
        assert dict(zip(original.genes, original.signs)) == dict(
            zip(shuffled.genes, shuffled.signs)
        )

    def test_changes_the_order(self, residual_dominant, generations, rng):
        original = generations[residual_dominant.cases[0].case_id].ranking
        orders = {sign_preserving_shuffle(original, rng).genes for _ in range(10)}
        assert len(orders) > 1

    def test_handles_single_sign_lists(self, rng):
        r = GeneRanking.from_tokens(["+A", "+B", "+C"])
        s = sign_preserving_shuffle(r, rng)
        assert set(s.genes) == {"A", "B", "C"}
        assert s.signs == (1, 1, 1)


class TestExpressionMatchedShuffle:
    def test_replaces_identities_but_keeps_counts(self, residual_dominant, generations, rng):
        panel = residual_dominant.panel
        original = generations[residual_dominant.cases[0].case_id].ranking
        shuffled = expression_matched_shuffle(original, panel, rng)
        assert shuffled.sign_counts == original.sign_counts
        assert len(shuffled) == len(original)
        overlap = len(set(shuffled.genes) & set(original.genes)) / len(original)
        assert overlap < 0.2

    def test_matches_on_expression_decile(self, residual_dominant, rng):
        panel = residual_dominant.panel
        expr_bins = panel.expression_deciles(10)
        det_bins = panel.detection_deciles(10)
        # Build a list entirely from the most abundant decile.
        top = [i for i in range(panel.n_genes) if expr_bins[i] == 9][:10]
        original = GeneRanking(
            genes=tuple(panel.genes[i] for i in top), signs=tuple([1] * len(top))
        )
        shuffled = expression_matched_shuffle(original, panel, rng)
        new_bins = [expr_bins[panel.index(g)] for g in shuffled.genes]
        assert all(b == 9 for b in new_bins)

    def test_reports_fallbacks(self, residual_dominant, rng):
        panel = residual_dominant.panel
        report = MatchReport()
        original = GeneRanking(
            genes=tuple(panel.genes[:20]), signs=tuple([1] * 10 + [-1] * 10)
        )
        expression_matched_shuffle(original, panel, rng, report=report)
        assert report.n_requested == 20
        assert report.n_exact_bin + report.n_expression_only + report.n_unmatched == 20


class TestRandomRanking:
    def test_respects_requested_counts(self, residual_dominant, rng):
        r = random_ranking(residual_dominant.panel, 12, 8, rng)
        assert r.sign_counts == (12, 8)
        assert len(set(r.genes)) == 20

    def test_refuses_to_oversample_the_panel(self, small_dataset, rng):
        with pytest.raises(ValueError, match="from a panel of"):
            random_ranking(small_dataset.panel, small_dataset.panel.n_genes, 1, rng)


class TestRealizations:
    def test_generates_the_requested_count(self, residual_dominant, generations):
        original = generations[residual_dominant.cases[0].case_id].ranking
        reals, _ = shuffle_realizations(
            original, residual_dominant.panel, "sign_preserving", n=20
        )
        assert len(reals) == 20

    def test_rejects_unknown_kind(self, residual_dominant, generations):
        original = generations[residual_dominant.cases[0].case_id].ranking
        with pytest.raises(ValueError, match="unknown shuffle kind"):
            shuffle_realizations(original, residual_dominant.panel, "scramble")


def _build_nulls(dataset, generations, kind, n=12, seed=0, expect_identity=False):
    cases = list(dataset.split("test"))
    originals = [generations[c.case_id].ranking for c in cases]
    rep = MatchReport()
    rng = np.random.default_rng(seed)
    nulls = []
    for original in originals:
        reals = []
        for _ in range(n):
            if kind == "sign_preserving":
                reals.append(sign_preserving_shuffle(original, rng))
            else:
                reals.append(
                    expression_matched_shuffle(original, dataset.panel, rng, report=rep)
                )
        nulls.append(reals)
    return cases, originals, nulls, rep


class TestValidatorAcceptsGoodNulls:
    def test_sign_preserving_null_validates(self, residual_dominant, generations):
        cases, originals, nulls, _ = _build_nulls(
            residual_dominant, generations, "sign_preserving"
        )
        report = validate_nulls(
            arm="D4",
            kind="sign_preserving",
            originals=originals,
            nulls=nulls,
            cases=cases,
            dataset=residual_dominant,
            expect_identity_preserved=True,
        )
        assert report.valid, report.summary()
        report.require_valid()

    def test_expression_matched_null_validates(self, residual_dominant, generations):
        cases, originals, nulls, rep = _build_nulls(
            residual_dominant, generations, "expression_matched"
        )
        report = validate_nulls(
            arm="D5",
            kind="expression_matched",
            originals=originals,
            nulls=nulls,
            cases=cases,
            dataset=residual_dominant,
            match_report=rep,
        )
        assert report.valid, report.summary()


class TestValidatorCatchesBadNulls:
    """A validator that cannot fail is not a validator."""

    def test_naive_uniform_shuffle_is_rejected(self, residual_dominant, generations):
        # The exact failure Sec. 4.1 warns about: replacing genes uniformly at
        # random moves abundant genes out of the list, so aggregate expression
        # statistics change and the "null" is testing two things at once.
        panel = residual_dominant.panel
        cases = list(residual_dominant.split("test"))
        originals = [generations[c.case_id].ranking for c in cases]
        rng = np.random.default_rng(0)
        nulls = []
        for original in originals:
            reals = []
            for _ in range(12):
                picks = rng.choice(panel.n_genes, size=len(original), replace=False)
                reals.append(
                    GeneRanking(
                        genes=tuple(panel.genes[i] for i in picks), signs=original.signs
                    )
                )
            nulls.append(reals)

        report = validate_nulls(
            arm="D5-naive",
            kind="expression_matched",
            originals=originals,
            nulls=nulls,
            cases=cases,
            dataset=residual_dominant,
        )
        assert not report.valid
        failed = {c.name for c in report.failures}
        assert "expression_profile_preserved" in failed
        with pytest.raises(RuntimeError, match="not valid"):
            report.require_valid()

    def test_a_null_that_changes_nothing_is_rejected(self, residual_dominant, generations):
        cases = list(residual_dominant.split("test"))
        originals = [generations[c.case_id].ranking for c in cases]
        nulls = [[o] * 5 for o in originals]
        report = validate_nulls(
            arm="D5-identity",
            kind="expression_matched",
            originals=originals,
            nulls=nulls,
            cases=cases,
            dataset=residual_dominant,
        )
        assert not report.valid
        assert "identities_actually_replaced" in {c.name for c in report.failures}

    def test_sign_count_changing_null_is_rejected(self, residual_dominant, generations):
        cases = list(residual_dominant.split("test"))
        originals = [generations[c.case_id].ranking for c in cases]
        rng = np.random.default_rng(1)
        nulls = []
        for original in originals:
            flipped = GeneRanking(
                genes=original.genes,
                signs=tuple(int(rng.choice([-1, 1])) for _ in original.signs),
            )
            nulls.append([flipped])
        report = validate_nulls(
            arm="D4-signflip",
            kind="sign_preserving",
            originals=originals,
            nulls=nulls,
            cases=cases,
            dataset=residual_dominant,
            expect_identity_preserved=True,
        )
        assert not report.valid
        assert "sign_counts_preserved" in {c.name for c in report.failures}

    def test_high_fallback_rate_is_rejected(self, residual_dominant, generations):
        cases, originals, nulls, _ = _build_nulls(
            residual_dominant, generations, "expression_matched"
        )
        bad = MatchReport(n_requested=100, n_exact_bin=50, n_expression_only=40, n_unmatched=10)
        report = validate_nulls(
            arm="D5",
            kind="expression_matched",
            originals=originals,
            nulls=nulls,
            cases=cases,
            dataset=residual_dominant,
            match_report=bad,
        )
        assert not report.valid
        assert "match_fallback_rate" in {c.name for c in report.failures}
