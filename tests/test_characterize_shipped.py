"""Tests for the shipped-decoder characterisation script.

The ladder's three rankings are what every number in that script rests on, so
they are tested directly rather than through the printed output. The end-to-end
test builds a decoder checkpoint with random weights, so it exercises the real
loading and scoring path without needing the 12 KB download.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from cgablate.decoder.shipped import torch_available  # noqa: E402
from cgablate.types import GenePanel  # noqa: E402

characterize_shipped = pytest.importorskip("characterize_shipped")


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    n = 60
    return GenePanel(
        genes=tuple(f"G{i:03d}" for i in range(n)),
        baseline_expression=rng.uniform(0.05, 2.0, n),
        detection_rate=rng.uniform(0.1, 0.9, n),
    )


class _Case:
    def __init__(self, lfc, shift):
        self.true_lfc = lfc
        self.mean_shift_lfc = shift


@pytest.fixture
def cases(panel):
    rng = np.random.default_rng(1)
    shift = rng.normal(0, 0.1, panel.n_genes)
    return [_Case(shift + rng.normal(0, 0.5, panel.n_genes), shift) for _ in range(6)]


class TestBuildRankings:
    def test_returns_three_rankings_per_case_at_length_k(self, panel, cases):
        rng = np.random.default_rng(2)
        shift = cases[0].mean_shift_lfc
        out = characterize_shipped.build_rankings(cases, panel, shift, 10, rng)
        assert set(out) == {"floor", "shuffled", "oracle"}
        for name, rankings in out.items():
            assert len(rankings) == len(cases), name
            for r in rankings:
                assert len(r.genes) == 10, name

    def test_oracle_is_the_top_k_of_the_true_residual(self, panel, cases):
        rng = np.random.default_rng(2)
        shift = cases[0].mean_shift_lfc
        k = 8
        out = characterize_shipped.build_rankings(cases, panel, shift, k, rng)
        for case, ranking in zip(cases, out["oracle"]):
            residual = np.asarray(case.true_lfc) - shift
            expected = {panel.genes[i] for i in np.argsort(-np.abs(residual))[:k]}
            assert set(ranking.genes) == expected
            # Signs follow the residual's own direction.
            for g, s in zip(ranking.genes, ranking.signs):
                assert np.sign(residual[panel.index(g)]) == s

    def test_shuffled_keeps_the_gene_set_and_signs_but_changes_order(self, panel, cases):
        rng = np.random.default_rng(3)
        shift = cases[0].mean_shift_lfc
        out = characterize_shipped.build_rankings(cases, panel, shift, 20, rng)
        reordered = 0
        for oracle, shuf in zip(out["oracle"], out["shuffled"]):
            assert set(shuf.genes) == set(oracle.genes)
            assert shuf.sign_counts == oracle.sign_counts
            # Each gene keeps its own sign; only position changes.
            for g, s in zip(shuf.genes, shuf.signs):
                assert s == oracle.signs[oracle.genes.index(g)]
            if shuf.genes != oracle.genes:
                reordered += 1
        assert reordered > 0, "shuffling never changed any order"

    def test_floor_matches_the_sign_balance_but_not_the_gene_set(self, panel, cases):
        rng = np.random.default_rng(4)
        shift = cases[0].mean_shift_lfc
        out = characterize_shipped.build_rankings(cases, panel, shift, 15, rng)
        differs = 0
        for oracle, floor in zip(out["oracle"], out["floor"]):
            assert floor.sign_counts == oracle.sign_counts
            if set(floor.genes) != set(oracle.genes):
                differs += 1
        assert differs > 0, "the random floor reproduced the oracle's gene set"

    def test_ladder_default_probes_realistic_list_lengths(self):
        """Small-k-only probing measures the decoder outside its regime.

        The card generates with max_new_tokens=8192; a ladder that stopped at a
        few dozen genes produced sign-inverted nonsense once already.
        """
        assert min(characterize_shipped.DEFAULT_LADDER) >= 200
        assert max(characterize_shipped.DEFAULT_LADDER) >= 2000


@pytest.mark.skipif(not torch_available(), reason="torch not installed")
class TestEndToEnd:
    def _write_checkpoint(self, directory: Path, hidden=(32, 32, 32)):
        """A structurally real checkpoint with random weights."""
        import safetensors.torch

        from cgablate.decoder.shipped import build_module

        directory.mkdir(parents=True, exist_ok=True)
        module = build_module(12, list(hidden))
        (directory / "config.json").write_text(
            json.dumps({"input_dim": 12, "hidden_dims": list(hidden)})
        )
        # bn0 and mlp[0] are the SAME module, so the state dict aliases five
        # tensors. The released checkpoint stores both copies -- which is why
        # its header holds 2,699 elements for a 2,619-parameter model -- so the
        # aliases are cloned here rather than deduplicated by save_model. The
        # loader stays strict, and a checkpoint missing them is a real error.
        state = {k: v.clone().contiguous() for k, v in module.state_dict().items()}
        safetensors.torch.save_file(state, str(directory / "model.safetensors"))
        return directory

    def test_loads_a_checkpoint_and_scores_a_ladder(self, tmp_path, panel, cases):
        from cgablate.decoder.shipped import ShippedExpressionDecoder

        d = self._write_checkpoint(tmp_path / "dec")
        dec = ShippedExpressionDecoder.load(d)
        assert dec.info.n_parameters == 2619
        assert dec.info.reimplemented is False

        shift = cases[0].mean_shift_lfc
        dec.bind_mean_shift(shift)
        rng = np.random.default_rng(5)
        rankings = characterize_shipped.build_rankings(cases, panel, shift, 20, rng)
        preds = dec.predict(rankings["oracle"], panel)
        assert preds.shape == (len(cases), panel.n_genes)
        assert np.all(np.isfinite(preds))

    def test_unnamed_genes_fall_back_to_the_mean_shift(self, tmp_path, panel, cases):
        """The released pipeline's behaviour: a gene Stage 1 omits gets a zero
        residual, so its prediction is the baseline alone."""
        from cgablate.decoder.shipped import ShippedExpressionDecoder

        dec = ShippedExpressionDecoder.load(self._write_checkpoint(tmp_path / "dec"))
        shift = np.asarray(cases[0].mean_shift_lfc)
        dec.bind_mean_shift(shift)
        rng = np.random.default_rng(6)
        rankings = characterize_shipped.build_rankings(cases, panel, shift, 10, rng)
        preds = dec.predict(rankings["oracle"], panel)
        for ranking, pred in zip(rankings["oracle"], preds):
            named = {panel.index(g) for g in ranking.genes}
            untouched = [i for i in range(panel.n_genes) if i not in named]
            np.testing.assert_allclose(pred[untouched], shift[untouched], atol=1e-12)

    def test_missing_decoder_directory_is_an_error_not_a_stand_in(self, tmp_path):
        from cgablate.decoder.shipped import ShippedExpressionDecoder

        with pytest.raises((FileNotFoundError, OSError)):
            ShippedExpressionDecoder.load(tmp_path / "does_not_exist")
