"""Tests for the released CellGemma ExpressionDecoder wrapper.

The feature construction is transcribed from the model card, so these tests pin
the layout rather than re-deriving it: if the transcription drifts, a REFERENCE
arm silently scores something that is not the shipped artifact.
"""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.decoder.encoding import SHIPPED_SCHEME, RankEncoding
from cgablate.decoder.shipped import (
    MEAN_GLOBAL_TASK_INDEX,
    N_BASE_FEATURES,
    N_TASKS,
    ranking_features,
    torch_available,
)
from cgablate.types import GenePanel, GeneRanking

GENES = tuple(f"G{i:03d}" for i in range(20))


def RF(ranking):
    """ranking_features against the shared test panel."""
    return ranking_features(ranking, _panel())


def _panel() -> GenePanel:
    rng = np.random.default_rng(0)
    return GenePanel(
        genes=GENES,
        baseline_expression=rng.uniform(0.1, 2.0, len(GENES)),
        detection_rate=rng.uniform(0.2, 0.9, len(GENES)),
    )





def _ranking(pairs) -> GeneRanking:
    return GeneRanking(
        genes=tuple(g for g, _ in pairs),
        signs=tuple(s for _, s in pairs),
    )


class TestFeatureLayout:
    def test_width_and_task_one_hot(self):
        feats, pos = RF(_ranking([("G000", 1), ("G001", -1)]))
        assert feats.shape == (2, N_BASE_FEATURES + N_TASKS) == (2, 12)
        # The residual task is the last of eight, matching the card's
        # `task_oh = [0.0] * 7 + [1.0]`.
        for row in feats:
            task = row[N_BASE_FEATURES:]
            assert task[MEAN_GLOBAL_TASK_INDEX] == 1.0
            assert task.sum() == 1.0

    def test_up_genes_come_first_and_rank_restarts_per_group(self):
        r = _ranking([("G000", 1), ("G001", -1), ("G002", 1), ("G003", -1)])
        feats, pos = RF(r)
        is_up, rank = feats[:, 0], feats[:, 1]
        # Up block first, then down block; each re-ranked from zero.
        assert list(is_up) == [1.0, 1.0, 0.0, 0.0]
        assert list(rank) == [0.0, 1.0, 0.0, 1.0]
        assert pos == [0, 2, 1, 3]

    def test_list_lengths_are_shared_by_both_groups(self):
        r = _ranking([("G000", 1), ("G001", 1), ("G002", -1)])
        feats, _ = RF(r)
        assert list(feats[:, 2]) == [2.0, 2.0, 2.0]  # n_up
        assert list(feats[:, 3]) == [1.0, 1.0, 1.0]  # n_down

    def test_genes_outside_the_panel_are_dropped(self):
        r = GeneRanking(genes=("G000", "NOTINPANEL", "G001"), signs=(1, 1, -1))
        feats, pos = RF(r)
        assert len(pos) == 2
        assert pos == [0, 1]
        # n_up still counts the dropped gene, as the card computes lengths
        # before filtering by the dataset's gene list.
        assert feats[0, 2] == 2.0

    def test_empty_ranking_is_well_formed(self):
        feats, pos = RF(_ranking([]))
        assert feats.shape == (0, 12)
        assert pos == []

    def test_no_feature_encodes_gene_identity(self):
        """The central structural claim: two different genes at the same
        position in the same-shaped list get identical features."""
        a, _ = RF(_ranking([("G000", 1)]))
        b, _ = RF(_ranking([("G017", 1)]))
        np.testing.assert_array_equal(a, b)


class TestEncodingRegistration:
    def test_shipped_scheme_has_no_vector_form(self):
        enc = RankEncoding(scheme=SHIPPED_SCHEME)
        assert enc.is_shipped
        with pytest.raises(ValueError, match="no vector over the panel"):
            enc.n_features(_panel())

    def test_vector_schemes_are_not_shipped(self):
        assert not RankEncoding(scheme="rank_reciprocal").is_shipped


@pytest.mark.skipif(not torch_available(), reason="torch not installed")
class TestModuleBehaviour:
    """Properties the card's forward pass guarantees, checked on real tensors."""

    def _module(self, seed: int = 0):
        import torch

        from cgablate.decoder.shipped import build_module

        # Seeded: the weights are random here, so without this the test's
        # outcome depends on the init draw. It was unseeded once and passed by
        # luck, which is worse than failing.
        torch.manual_seed(seed)
        return build_module(12, [32, 32, 32]).eval()

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_predicted_expression_stays_non_negative(self, seed):
        import torch

        m = self._module(seed)
        torch.manual_seed(seed + 100)
        feats = torch.randn(64, 12)
        ctrl = torch.rand(64) * 2.0
        with torch.no_grad():
            delta = m(feats, ctrl).ravel()
        # The ELU-like branch exists to keep baseline + delta non-negative, so
        # the predicted expression is never negative. The guarantee is exact in
        # real arithmetic but only holds to float32 precision here: for a very
        # negative pre-activation the negative branch approaches exactly
        # -control, so the sum lands on zero from above and can tip a hair below.
        total = ctrl + delta
        assert torch.all(total >= -1e-6), float(total.min())

    def test_output_shape_is_one_scalar_per_row(self):
        import torch

        m = self._module()
        with torch.no_grad():
            out = m(torch.randn(7, 12), torch.rand(7))
        assert out.shape == (7, 1)

    def test_parameter_count_matches_the_released_config(self):
        m = self._module()
        n = sum(p.numel() for p in m.parameters())
        # bn0 (13 weight + 13 bias) + 32x13+32 + 32x32+32 + 32x32+32 + 1x32+1
        assert n == 26 + (32 * 13 + 32) + (32 * 32 + 32) * 2 + (32 + 1) == 2619
