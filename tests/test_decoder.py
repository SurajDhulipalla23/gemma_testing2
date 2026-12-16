"""Encoding, the ridge decoder, and the shared training protocol."""

from __future__ import annotations

import numpy as np
import pytest

from cgablate.decoder import (
    MIN_SEEDS,
    DecoderTrainingConfig,
    RankEncoding,
    RidgeDecoder,
    SideChannelAudit,
    ZeroDecoder,
    assert_enough_seeds,
    assert_shared_protocol,
    encode,
    encode_many,
    train_decoder,
    train_seeds,
)
from cgablate.types import GeneRanking


class TestEncoding:
    def test_signed_onehot_marks_sign_only(self, small_dataset):
        panel = small_dataset.panel
        r = GeneRanking.from_tokens([f"+{panel.genes[0]}", f"-{panel.genes[1]}"])
        v = encode(r, panel, RankEncoding(scheme="signed_onehot", normalize=False))
        assert v[0] == 1.0 and v[1] == -1.0
        assert np.count_nonzero(v) == 2

    def test_rank_reciprocal_decays_with_rank(self, small_dataset):
        panel = small_dataset.panel
        r = GeneRanking.from_tokens([f"+{g}" for g in panel.genes[:3]])
        v = encode(r, panel, RankEncoding(scheme="rank_reciprocal", normalize=False))
        assert v[0] > v[1] > v[2] > 0

    def test_top_k_truncates_input(self, small_dataset):
        panel = small_dataset.panel
        r = GeneRanking.from_tokens([f"+{g}" for g in panel.genes[:10]])
        v = encode(r, panel, RankEncoding(top_k=3, normalize=False))
        assert np.count_nonzero(v) == 3

    def test_sign_counts_only_discards_identity(self, small_dataset):
        # This is arm D9: two lists with different genes but identical counts
        # must encode identically.
        panel = small_dataset.panel
        a = GeneRanking.from_tokens([f"+{panel.genes[0]}", f"-{panel.genes[1]}"])
        b = GeneRanking.from_tokens([f"+{panel.genes[5]}", f"-{panel.genes[9]}"])
        enc = RankEncoding(sign_counts_only=True)
        np.testing.assert_allclose(encode(a, panel, enc), encode(b, panel, enc))
        assert enc.n_features(panel) == 2

    def test_off_panel_genes_are_ignored_by_the_encoder(self, small_dataset):
        panel = small_dataset.panel
        r = GeneRanking.from_tokens(["+NOTAGENE", f"+{panel.genes[0]}"])
        v = encode(r, panel, RankEncoding(normalize=False))
        assert np.count_nonzero(v) == 1

    def test_encode_many_shape(self, small_dataset):
        panel = small_dataset.panel
        rs = [GeneRanking.from_tokens([f"+{panel.genes[i]}"]) for i in range(4)]
        assert encode_many(rs, panel).shape == (4, panel.n_genes)

    def test_empty_batch_keeps_feature_width(self, small_dataset):
        assert encode_many([], small_dataset.panel).shape == (0, small_dataset.panel.n_genes)

    def test_rejects_unknown_scheme(self):
        with pytest.raises(ValueError, match="scheme must be"):
            RankEncoding(scheme="nonsense")


class TestRidgeDecoder:
    def test_fit_predict_shapes(self, residual_dominant, generations):
        ds = residual_dominant
        train = ds.split("train")
        dec = RidgeDecoder.fit(
            [generations[c.case_id].ranking for c in train],
            np.stack([c.true_lfc for c in train]),
            ds.panel,
        )
        test = ds.split("test")
        pred = dec.predict([generations[c.case_id].ranking for c in test], ds.panel)
        assert pred.shape == (len(test), ds.panel.n_genes)

    def test_dual_and_primal_solutions_agree(self, small_dataset):
        # n < n_features uses the dual form; the primal path must give the same
        # answer, or arms would differ by dataset size alone.
        panel = small_dataset.panel
        rng = np.random.default_rng(0)
        rankings = [
            GeneRanking.from_lfc(rng.normal(size=panel.n_genes), panel, k=10)
            for _ in range(5)
        ]
        Y = rng.normal(size=(5, panel.n_genes))
        X = encode_many(rankings, panel)
        alpha = 0.7
        dec = RidgeDecoder.fit(rankings, Y, panel, alpha=alpha)
        xm, ym = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - xm, Y - ym
        W_primal = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ Yc)
        np.testing.assert_allclose(dec.weights, W_primal, atol=1e-8)

    def test_save_load_round_trip(self, tmp_path, residual_dominant, generations):
        ds = residual_dominant
        train = ds.split("train")
        rankings = [generations[c.case_id].ranking for c in train]
        dec = RidgeDecoder.fit(
            rankings, np.stack([c.true_lfc for c in train]), ds.panel,
            encoding=RankEncoding(scheme="rank_weighted", top_k=25),
        )
        path = dec.save(tmp_path / "dec.npz")
        back = RidgeDecoder.load(path)
        assert back.encoding == dec.encoding
        np.testing.assert_allclose(
            back.predict(rankings, ds.panel), dec.predict(rankings, ds.panel)
        )

    def test_reports_parameter_count(self, residual_dominant, reference_decoder):
        info = reference_decoder.info
        expected = reference_decoder.weights.size + reference_decoder.intercept.size
        assert info.n_parameters == expected
        assert info.n_genes == residual_dominant.panel.n_genes

    def test_refuses_mismatched_feature_width(self, residual_dominant, reference_decoder):
        ds = residual_dominant
        rankings = [ds.cases[0].mean_shift]
        with pytest.raises(ValueError, match="expects"):
            reference_decoder.predict(
                rankings, ds.panel, extra_features=np.ones((1, 3))
            )

    def test_refuses_empty_training_set(self, small_dataset):
        with pytest.raises(ValueError, match="zero cases"):
            RidgeDecoder.fit([], np.zeros((0, small_dataset.panel.n_genes)), small_dataset.panel)

    def test_zero_decoder_predicts_no_change(self, small_dataset):
        dec = ZeroDecoder(small_dataset.panel.n_genes)
        out = dec.predict([None, None], small_dataset.panel)
        assert out.shape == (2, small_dataset.panel.n_genes)
        assert not out.any()


class TestSideChannelAudit:
    def test_clean_audit_passes(self):
        audit = SideChannelAudit("tahoe", inputs_observed=["ranked_gene_list"])
        assert audit.clean
        audit.require_clean()

    def test_side_channel_blocks_the_design(self):
        # Phase 0 gate: if the decoder sees a perturbation ID, Sec. 4's design
        # is invalid as written and must be revised before any arm is built.
        audit = SideChannelAudit(
            "tahoe", inputs_observed=["ranked_gene_list", "perturbation_id"]
        )
        assert not audit.clean
        assert audit.side_channels == ["perturbation_id"]
        with pytest.raises(RuntimeError, match="side channels beyond the rank list"):
            audit.require_clean()


class TestTrainingProtocol:
    def _ranking_fn(self, case, rng):
        return case.mean_shift

    def test_trains_and_records_provenance(self, residual_dominant, training_config):
        rec = train_decoder(
            training_config, residual_dominant, self._ranking_fn, seed=0, arm="D2"
        )
        assert rec.config_fingerprint == training_config.fingerprint
        assert rec.protocol_id == "reference-v1"
        assert rec.n_train > 0 and rec.n_val > 0
        assert np.isfinite(rec.val_metric)

    def test_same_seed_is_reproducible(self, residual_dominant, training_config):
        a = train_decoder(training_config, residual_dominant, self._ranking_fn, 0, arm="D2")
        b = train_decoder(training_config, residual_dominant, self._ranking_fn, 0, arm="D2")
        np.testing.assert_allclose(a.decoder.weights, b.decoder.weights)

    def test_fewer_than_five_seeds_is_refused(self):
        # Standing rule 3: a single training run is not a result.
        with pytest.raises(ValueError, match="at least 5"):
            assert_enough_seeds([0, 1, 2], arm="D6")

    def test_train_seeds_defaults_to_the_minimum(self, residual_dominant, training_config):
        records = train_seeds(
            training_config, residual_dominant, self._ranking_fn, arm="D6"
        )
        assert len(records) == MIN_SEEDS

    def test_forked_protocol_fails_the_sweep(self, residual_dominant, training_config):
        # Standing rule 2, enforced at analysis time rather than in review.
        from dataclasses import replace

        forked = replace(training_config, alpha=99.0)
        a = train_decoder(training_config, residual_dominant, self._ranking_fn, 0, arm="D6")
        b = train_decoder(forked, residual_dominant, self._ranking_fn, 0, arm="D7")
        with pytest.raises(ValueError, match="do not share one training protocol"):
            assert_shared_protocol([a, b])

    def test_shared_protocol_returns_the_fingerprint(self, residual_dominant, training_config):
        records = [
            train_decoder(training_config, residual_dominant, self._ranking_fn, s, arm="D6")
            for s in range(3)
        ]
        assert assert_shared_protocol(records) == training_config.fingerprint

    def test_config_loads_from_the_shared_yaml(self):
        cfg = DecoderTrainingConfig.from_yaml("configs/decoder_training.yaml")
        assert cfg.protocol_id == "reference-v1"
        assert cfg.split_name == "train"
        assert cfg.encoding.scheme == "rank_reciprocal"
        assert cfg.encoding.top_k is None

    def test_yaml_and_defaults_agree(self):
        # The YAML is the source of truth; if the dataclass defaults drift from
        # it, every retrain arm silently uses a different protocol than the file
        # the preregistration points at.
        assert (
            DecoderTrainingConfig.from_yaml("configs/decoder_training.yaml").fingerprint
            == DecoderTrainingConfig().fingerprint
        )

    def test_extra_features_widen_input_without_changing_protocol(
        self, residual_dominant, training_config
    ):
        # Arm D10: the perturbation embedding is part of the arm's input, so the
        # protocol fingerprint must be unchanged.
        from cgablate.runner import perturbation_vocabulary

        vocab = perturbation_vocabulary(residual_dominant.split("train"))

        def extra(cases):
            out = np.zeros((len(cases), len(vocab)))
            for i, c in enumerate(cases):
                if c.perturbation in vocab:
                    out[i, vocab[c.perturbation]] = 1.0
            return out

        rec = train_decoder(
            training_config,
            residual_dominant,
            self._ranking_fn,
            seed=0,
            arm="D10",
            extra_features_fn=extra,
        )
        assert rec.config_fingerprint == training_config.fingerprint
        assert rec.decoder.weights.shape[0] == residual_dominant.panel.n_genes + len(vocab)

    def test_rejects_unknown_backend(self):
        with pytest.raises(ValueError, match="backend must be"):
            DecoderTrainingConfig(backend="jax")
