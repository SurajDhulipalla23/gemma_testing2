"""The Norman 2019 adapter.

Guide strings here are verbatim from GSE133344's
``filtered_cell_identities.csv.gz`` — including the six with a replicate-guide
suffix, which is the case that a hand-written fixture would not have contained
and which broke the first version of the parser.

:class:`TestGeoReader` writes a miniature but structurally faithful GEO release
(genes x cells MatrixMarket, more barcodes than guide calls, QC columns) and
reads it back through the real loader.
"""

from __future__ import annotations

import csv
import gzip

import numpy as np
import pytest

from cgablate.data.adapters import (
    NormanPreprocessing,
    build_norman,
    classify_perturbation,
    parse_guide_identity,
    read_geo_counts,
)
from cgablate.data.adapters.norman import _assign_splits

# Real strings from the release.
REAL_GUIDES = [
    "NegCtrl10_NegCtrl0__NegCtrl10_NegCtrl0",
    "NegCtrl0_NegCtrl0__NegCtrl0_NegCtrl0",
    "KLF1_NegCtrl0__KLF1_NegCtrl0",
    "ARID1A_NegCtrl0__ARID1A_NegCtrl0",
    "CEBPE_NegCtrl0__CEBPE_NegCtrl0",
    "RUNX1T1_NegCtrl0__RUNX1T1_NegCtrl0",
    "TGFBR2_NegCtrl0__TGFBR2_NegCtrl0",
    "IGDCC3_NegCtrl0__IGDCC3_NegCtrl0",
    "CEBPE_RUNX1T1__CEBPE_RUNX1T1",
    "TGFBR2_IGDCC3__TGFBR2_IGDCC3_1",      # replicate suffix
    "HOXC13_NegCtrl0__HOXC13_NegCtrl0_2",  # replicate suffix
]


class TestGuideParsing:
    @pytest.mark.parametrize(
        "guide,expected",
        [
            ("KLF1_NegCtrl0__KLF1_NegCtrl0", ("KLF1",)),
            ("CEBPE_RUNX1T1__CEBPE_RUNX1T1", ("CEBPE", "RUNX1T1")),
            ("NegCtrl10_NegCtrl0__NegCtrl10_NegCtrl0", ()),
            ("NegCtrl0_NegCtrl0__NegCtrl0_NegCtrl0", ()),
        ],
    )
    def test_canonical_forms(self, guide, expected):
        assert parse_guide_identity(guide) == expected

    @pytest.mark.parametrize(
        "guide,expected",
        [
            ("HOXC13_NegCtrl0__HOXC13_NegCtrl0_1", ("HOXC13",)),
            ("HOXC13_NegCtrl0__HOXC13_NegCtrl0_2", ("HOXC13",)),
            ("TGFBR2_IGDCC3__TGFBR2_IGDCC3_1", ("TGFBR2", "IGDCC3")),
            ("ZBTB10_NegCtrl0__ZBTB10_NegCtrl0_2", ("ZBTB10",)),
        ],
    )
    def test_replicate_guide_suffix(self, guide, expected):
        # Six of the 290 real guide strings look like this. A numeric part is a
        # replicate index, not a gene -- treating "1" as a gene symbol would put
        # a nonexistent gene into the perturbation label.
        assert parse_guide_identity(guide) == expected

    def test_genuine_format_change_still_raises(self):
        with pytest.raises(ValueError, match="name different genes"):
            parse_guide_identity("KLF1_NegCtrl0__CEBPE_NegCtrl0")

    def test_every_real_guide_parses(self):
        for guide in REAL_GUIDES:
            parse_guide_identity(guide)

    def test_classification(self):
        assert classify_perturbation(()) == "control"
        assert classify_perturbation(("KLF1",)) == "single"
        assert classify_perturbation(("CEBPE", "RUNX1T1")) == "double"


class TestSplitAssignment:
    def test_seen_2_2_holds_out_doubles_with_both_genes_seen(self):
        perts = {
            "KLF1": ("KLF1",),
            "CEBPE": ("CEBPE",),
            "RUNX1T1": ("RUNX1T1",),
            "CEBPE+RUNX1T1": ("CEBPE", "RUNX1T1"),
        }
        splits = _assign_splits(perts, "seen_2_2")
        assert splits["KLF1"] == "train"
        assert splits["CEBPE+RUNX1T1"] == "test"

    def test_double_with_an_unseen_gene_is_excluded_not_lumped_in(self):
        # A double whose constituent was never seen alone answers a different
        # question, so it belongs in neither split.
        perts = {"CEBPE": ("CEBPE",), "CEBPE+MYSTERY": ("CEBPE", "MYSTERY")}
        splits = _assign_splits(perts, "seen_2_2")
        assert splits["CEBPE+MYSTERY"] == "excluded"

    def test_rejects_unknown_strategy(self):
        with pytest.raises(ValueError, match="split strategy"):
            _assign_splits({}, "random")


def _synthetic_counts(seed: int = 0, n_cells_per_pert: int = 40, n_genes: int = 60):
    """Counts with a real mean-shift-plus-residual structure, real guide labels."""
    rng = np.random.default_rng(seed)
    guides, rows = [], []
    base = rng.lognormal(1.0, 0.8, n_genes)
    shift = np.zeros(n_genes)
    shift[:10] = rng.normal(0.6, 0.2, 10)  # shared across all perturbations
    for guide in REAL_GUIDES:
        genes = parse_guide_identity(guide)
        effect = np.zeros(n_genes)
        if genes:
            effect = shift.copy()
            idx = rng.choice(n_genes, 8, replace=False)
            effect[idx] += rng.normal(0, 0.8, 8)  # perturbation-specific residual
        rate = base * np.exp(effect)
        for _ in range(n_cells_per_pert):
            rows.append(rng.poisson(rate))
            guides.append(guide)
    return np.asarray(rows, dtype=float), [f"GENE{i:03d}" for i in range(n_genes)], guides


class TestBuildNorman:
    def test_builds_a_valid_dataset(self):
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=5)
        ds = build_norman(counts, symbols, guides, prep)
        assert ds.name == "norman"
        assert ds.decoder_name == "norman"
        assert ds.assay == "genetic-crispra"
        assert len(ds.cases) > 0
        assert ds.split("test"), "seen_2_2 should hold out the doubles"
        for case in ds.cases:
            assert case.true_lfc.shape == (ds.panel.n_genes,)
            assert case.mean_shift_lfc.shape == (ds.panel.n_genes,)

    def test_controls_do_not_become_cases(self):
        counts, symbols, guides = _synthetic_counts()
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(gene_selection="all",
                                              min_cells_per_perturbation=5))
        assert "control" not in {c.perturbation for c in ds.cases}

    def test_mean_shift_uses_training_perturbations_only(self):
        # The load-bearing leakage guard. If the mean shift averaged over all
        # perturbations, each held-out perturbation's own effect would be inside
        # the baseline it is scored against, inflating D1 and D2 -- the very
        # anchors the credit decomposition rests on.
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=5)
        ds = build_norman(counts, symbols, guides, prep)

        train = [c for c in ds.cases if c.split == "train"]
        test = [c for c in ds.cases if c.split == "test"]
        assert train and test

        observed = ds.cases[0].mean_shift_lfc
        from_train = np.mean(np.stack([c.true_lfc for c in train]), axis=0)
        from_all = np.mean(np.stack([c.true_lfc for c in ds.cases]), axis=0)

        np.testing.assert_allclose(observed, from_train, atol=1e-9)
        assert not np.allclose(observed, from_all, atol=1e-6)

    def test_every_case_shares_one_mean_shift(self):
        counts, symbols, guides = _synthetic_counts()
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(gene_selection="all",
                                              min_cells_per_perturbation=5))
        first = ds.cases[0].mean_shift.tokens
        assert all(c.mean_shift.tokens == first for c in ds.cases)

    def test_panel_statistics_come_from_control_cells(self):
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=5)
        ds = build_norman(counts, symbols, guides, prep)
        assert (ds.panel.baseline_expression >= 0).all()
        assert ((ds.panel.detection_rate > 0) & (ds.panel.detection_rate <= 1)).all()

    def test_gene_selection_limits_the_panel(self):
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="highly_variable", n_genes=25,
                                   min_cells_per_perturbation=5, min_cells_expressing=1)
        ds = build_norman(counts, symbols, guides, prep)
        assert ds.panel.n_genes <= 25

    def test_min_cells_per_perturbation_drops_thin_perturbations(self):
        counts, symbols, guides = _synthetic_counts(n_cells_per_pert=6)
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=100)
        with pytest.raises(ValueError, match="at least 100 cells"):
            build_norman(counts, symbols, guides, prep)

    def test_missing_controls_is_an_error(self):
        counts, symbols, guides = _synthetic_counts()
        guides = [g for g in guides if "NegCtrl0__NegCtrl" not in g]
        counts = counts[: len(guides)]
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=5,
                                   control_prefix="ZZZNOTHING")
        with pytest.raises(ValueError, match="no control cells"):
            build_norman(counts, symbols, guides[: counts.shape[0]], prep)

    def test_preprocessing_is_hashable_and_unverified_by_default(self):
        a = NormanPreprocessing()
        b = NormanPreprocessing(n_genes=500)
        assert a.fingerprint != b.fingerprint
        assert a.verified_against_model_card is False

    def test_notes_record_provenance(self):
        counts, symbols, guides = _synthetic_counts()
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(gene_selection="all",
                                              min_cells_per_perturbation=5))
        assert "GSE133344" in ds.notes
        assert "verified_against_model_card=False" in ds.notes

    def test_round_trips_through_the_interchange_format(self, tmp_path):
        from cgablate.data import load_npz, save_npz

        counts, symbols, guides = _synthetic_counts()
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(gene_selection="all",
                                              min_cells_per_perturbation=5))
        save_npz(tmp_path / "norman.npz", ds)
        back = load_npz(tmp_path / "norman.npz")
        assert back.panel.genes == ds.panel.genes
        assert len(back.cases) == len(ds.cases)
        np.testing.assert_allclose(back.cases[0].true_lfc, ds.cases[0].true_lfc)


class TestSparsePath:
    """Real Norman is 4.3 GB sparse and 30.1 GB dense, so nothing may densify it.

    The sparse path is therefore the one that runs in production, and it has to
    agree with the dense path exactly -- otherwise the fixtures validate code
    that real data never executes.
    """

    def test_sparse_and_dense_agree_exactly(self):
        sparse = pytest.importorskip("scipy.sparse")
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=5)

        dense_ds = build_norman(counts, symbols, guides, prep)
        sparse_ds = build_norman(sparse.csr_matrix(counts), symbols, guides, prep)

        assert dense_ds.panel.genes == sparse_ds.panel.genes
        np.testing.assert_allclose(
            dense_ds.panel.baseline_expression,
            sparse_ds.panel.baseline_expression, atol=1e-10,
        )
        np.testing.assert_allclose(
            dense_ds.panel.detection_rate, sparse_ds.panel.detection_rate, atol=1e-10
        )
        assert [c.perturbation for c in dense_ds.cases] == [
            c.perturbation for c in sparse_ds.cases
        ]
        for a, b in zip(dense_ds.cases, sparse_ds.cases):
            np.testing.assert_allclose(a.true_lfc, b.true_lfc, atol=1e-10)
            np.testing.assert_allclose(a.mean_shift_lfc, b.mean_shift_lfc, atol=1e-10)

    def test_gene_selection_agrees_across_paths(self):
        sparse = pytest.importorskip("scipy.sparse")
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="highly_variable", n_genes=20,
                                   min_cells_per_perturbation=5, min_cells_expressing=1)
        dense_ds = build_norman(counts, symbols, guides, prep)
        sparse_ds = build_norman(sparse.csr_matrix(counts), symbols, guides, prep)
        assert dense_ds.panel.genes == sparse_ds.panel.genes

    def test_log1p_preserves_sparsity(self):
        # log1p(0) == 0, so the transform must not create stored zeros; if it
        # did, a 9.6%-dense matrix would silently become fully dense.
        sparse = pytest.importorskip("scipy.sparse")
        from cgablate.data.adapters.norman import _row_normalise

        counts, _, _ = _synthetic_counts()
        matrix = sparse.csr_matrix(counts)
        out = _row_normalise(matrix, 1e4, True)
        assert sparse.issparse(out)
        assert out.nnz == matrix.nnz

    def test_sparse_stats_match_numpy(self):
        sparse = pytest.importorskip("scipy.sparse")
        from cgablate.data.adapters.norman import (
            _col_detection, _col_mean, _col_nnz, _col_var,
        )

        rng = np.random.default_rng(0)
        dense = rng.poisson(0.5, size=(50, 12)).astype(float)
        matrix = sparse.csr_matrix(dense)
        n = dense.shape[0]
        np.testing.assert_allclose(_col_mean(matrix, n), dense.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(_col_var(matrix, n), dense.var(axis=0), atol=1e-12)
        np.testing.assert_allclose(
            _col_detection(matrix, n), (dense > 0).mean(axis=0), atol=1e-12
        )
        np.testing.assert_array_equal(_col_nnz(matrix), (dense > 0).sum(axis=0))

    def test_group_means_match_numpy(self):
        sparse = pytest.importorskip("scipy.sparse")
        from cgablate.data.adapters.norman import _group_means

        rng = np.random.default_rng(1)
        dense = rng.normal(size=(30, 8))
        labels = np.asarray(["a", "b", "c"] * 10, dtype=object)
        groups = ["a", "b", "c"]
        got = _group_means(sparse.csr_matrix(dense), labels, groups)
        for i, g in enumerate(groups):
            np.testing.assert_allclose(got[i], dense[labels == g].mean(axis=0), atol=1e-12)


class TestGeoReader:
    """Reads a miniature but structurally faithful GSE133344 release."""

    def _write_release(self, directory, n_genes=12, extra_barcodes=3):
        from scipy.io import mmwrite
        from scipy.sparse import csr_matrix

        directory.mkdir(parents=True, exist_ok=True)
        guides = REAL_GUIDES
        n_cells = len(guides) * 2
        rng = np.random.default_rng(0)
        counts = rng.poisson(3, size=(n_cells, n_genes))

        with gzip.open(directory / "GSE1_filtered_genes.tsv.gz", "wt") as fh:
            for i in range(n_genes):
                fh.write(f"ENSG{i:011d}\tGENE{i:03d}\n")

        barcodes = [f"BC{i:05d}-1" for i in range(n_cells + extra_barcodes)]
        with gzip.open(directory / "GSE1_filtered_barcodes.tsv.gz", "wt") as fh:
            fh.write("\n".join(barcodes) + "\n")

        # Matrix is genes x cells, and covers ALL barcodes including the extras.
        full = np.zeros((len(barcodes), n_genes))
        full[:n_cells] = counts
        mmwrite(str(directory / "GSE1_filtered_matrix.mtx"),
                csr_matrix(full.T.astype(int)), field="integer")
        with open(directory / "GSE1_filtered_matrix.mtx", "rb") as src, \
                gzip.open(directory / "GSE1_filtered_matrix.mtx.gz", "wb") as dst:
            dst.write(src.read())
        (directory / "GSE1_filtered_matrix.mtx").unlink()

        # Guide calls exist only for the first n_cells barcodes.
        with gzip.open(directory / "GSE1_filtered_cell_identities.csv.gz", "wt",
                       newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=[
                "cell_barcode", "guide_identity", "read_count", "UMI_count",
                "coverage", "gemgroup", "good_coverage", "number_of_cells"])
            w.writeheader()
            for i in range(n_cells):
                w.writerow({
                    "cell_barcode": barcodes[i],
                    "guide_identity": guides[i % len(guides)],
                    "read_count": 1000, "UMI_count": 500, "coverage": 10.0,
                    "gemgroup": 1,
                    # Make two cells fail QC so the filters are exercised.
                    "good_coverage": "False" if i == 0 else "True",
                    "number_of_cells": 2 if i == 1 else 1,
                })
        return n_cells, n_genes

    def test_reads_transposed_matrix_and_drops_uncalled_cells(self, tmp_path):
        pytest.importorskip("scipy")
        release = tmp_path / "release"
        n_cells, n_genes = self._write_release(release, extra_barcodes=3)

        counts, symbols, guides = read_geo_counts(
            release, NormanPreprocessing(require_good_coverage=False,
                                         max_cells_per_droplet=0)
        )
        # Transposed back to cells x genes, and the 3 uncalled barcodes are gone.
        assert counts.shape == (n_cells, n_genes)
        assert len(guides) == n_cells
        assert len(symbols) == n_genes
        assert symbols[0] == "GENE000"

    def test_qc_filters_drop_bad_cells(self, tmp_path):
        pytest.importorskip("scipy")
        release = tmp_path / "release"
        n_cells, _ = self._write_release(release, extra_barcodes=0)
        counts, _, guides = read_geo_counts(release, NormanPreprocessing())
        # One cell fails coverage, one is a doublet.
        assert counts.shape[0] == n_cells - 2
        assert len(guides) == n_cells - 2

    def test_shape_mismatch_is_reported(self, tmp_path):
        pytest.importorskip("scipy")
        release = tmp_path / "release"
        self._write_release(release)
        # Corrupt the gene list so genes x cells no longer matches.
        with gzip.open(release / "GSE1_filtered_genes.tsv.gz", "wt") as fh:
            fh.write("ENSG1\tONLYGENE\n")
        with pytest.raises(ValueError, match="genes x cells"):
            read_geo_counts(release)

    def test_missing_files_name_what_is_expected(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="GSE133344"):
            read_geo_counts(empty)


class TestGeneSelection:
    """The panel decides which genes the headline metric is computed on.

    A panel of barely-detected genes makes the metric measure sampling noise,
    so the selection rule is part of the measurement, not a detail.
    """

    def _stats(self, n=500):
        rng = np.random.default_rng(0)
        # Half the genes are well detected, half are rare-but-spiky: exactly the
        # pattern that fools a raw variance-to-mean ratio.
        mean = np.concatenate([rng.uniform(0.5, 3.0, n), rng.uniform(1e-4, 1e-3, n)])
        var = np.concatenate([rng.uniform(0.5, 2.0, n), rng.uniform(0.05, 0.2, n)])
        detection = np.concatenate([rng.uniform(0.3, 0.9, n), rng.uniform(1e-4, 2e-3, n)])
        detected_cells = (detection * 10_000).astype(int)
        return mean, var, detection, detected_cells

    def test_detection_floor_excludes_barely_detected_genes(self):
        from cgablate.data.adapters.norman import _select_genes

        mean, var, detection, cells = self._stats()
        prep = NormanPreprocessing(gene_selection="highly_variable", n_genes=200,
                                   min_detection_rate=0.05)
        idx = _select_genes(prep, mean, var, detection, cells)
        assert detection[idx].min() >= 0.05

    def test_raw_ratio_without_a_floor_picks_rare_genes(self):
        """Documents the bug this floor fixes, so it cannot silently return."""
        from cgablate.data.adapters.norman import _select_genes

        mean, var, detection, cells = self._stats()
        unfiltered = NormanPreprocessing(gene_selection="dispersion_ratio",
                                         n_genes=200, min_detection_rate=0.0,
                                         min_cells_expressing=0)
        idx = _select_genes(unfiltered, mean, var, detection, cells)
        # The rare half wins on raw ratio -- that is the pathology.
        assert np.median(detection[idx]) < 0.05

        guarded = NormanPreprocessing(gene_selection="dispersion_ratio",
                                      n_genes=200, min_detection_rate=0.05,
                                      min_cells_expressing=0)
        assert detection[_select_genes(guarded, mean, var, detection, cells)].min() >= 0.05

    def test_binned_dispersion_is_not_mean_biased(self):
        """Within-bin z-scoring must not rank genes by abundance."""
        from cgablate.data.adapters.norman import _binned_dispersion_z

        rng = np.random.default_rng(1)
        mean = np.exp(rng.uniform(-6, 2, 4000))
        # Dispersion independent of mean by construction.
        var = mean * np.exp(rng.normal(0, 0.5, 4000))
        elig = np.ones(4000, dtype=bool)
        z = _binned_dispersion_z(mean, var, elig)
        top = np.argsort(-z)[:400]
        # The selected genes should span the abundance range, not cluster at the
        # bottom of it: compare their median abundance to the global median.
        assert np.median(mean[top]) > 0.25 * np.median(mean)

    def test_impossible_filters_raise(self):
        from cgablate.data.adapters.norman import _select_genes

        mean, var, detection, cells = self._stats()
        prep = NormanPreprocessing(min_detection_rate=0.999)
        with pytest.raises(ValueError, match="too strict"):
            _select_genes(prep, mean, var, detection, cells)

    def test_invalid_detection_rate_rejected(self):
        with pytest.raises(ValueError, match="min_detection_rate"):
            NormanPreprocessing(min_detection_rate=1.0)


class TestProvenanceRoundTrip:
    def test_notes_survive_the_interchange_format(self, tmp_path):
        """Notes carry whether the preprocessing was verified; losing them would
        let an unverified dataset present itself as clean downstream."""
        from cgablate.data import load_npz, save_npz

        counts, symbols, guides = _synthetic_counts()
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(gene_selection="all",
                                              min_cells_per_perturbation=5))
        assert "verified_against_model_card=False" in ds.notes
        path = tmp_path / "norman.npz"
        save_npz(path, ds)
        assert load_npz(path).notes == ds.notes


class TestPseudobulk:
    """Pseudobulk is the card's recipe and is NOT averaging normalised cells.

    Summing raw counts first weights each cell by its sequencing depth; averaging
    normalised cells weights every cell equally. Measured against the released
    k562 controls, getting this backwards made our baseline expression 3.1x too
    small at the median, which corrupts the shipped decoder's output branch.
    """

    def test_group_sums_matches_raw_summation(self):
        sparse = pytest.importorskip("scipy.sparse")
        from cgablate.data.adapters.norman import group_sums

        rng = np.random.default_rng(0)
        raw = rng.poisson(2.0, size=(30, 9)).astype(float)
        labels = np.asarray(["a", "b", "c"] * 10, dtype=object)
        groups = ["a", "b", "c"]
        dense_out = group_sums(raw, labels, groups)
        sparse_out = group_sums(sparse.csr_matrix(raw), labels, groups)
        for i, g in enumerate(groups):
            np.testing.assert_allclose(dense_out[i], raw[labels == g].sum(axis=0))
        np.testing.assert_allclose(dense_out, sparse_out)

    def test_pseudobulk_is_depth_weighted_unlike_per_cell_mean(self):
        """The defining difference, on a case built to separate them."""
        from cgablate.data.adapters.norman import group_sums, normalise_profiles

        # One deep cell expressing gene 0, one shallow cell expressing gene 1.
        raw = np.array([[1000.0, 0.0], [0.0, 10.0]])
        labels = np.asarray(["a", "a"], dtype=object)

        pseudo = normalise_profiles(group_sums(raw, labels, ["a"]), 1e4, True)[0]
        # Per-cell: normalise each to the same total, then average -- which
        # makes the shallow cell count as much as the deep one.
        per_cell = np.log1p(raw / raw.sum(axis=1, keepdims=True) * 1e4).mean(axis=0)

        # Pseudobulk is dominated by the deep cell; per-cell treats them alike.
        assert pseudo[0] > pseudo[1]
        assert np.isclose(per_cell[0], per_cell[1])
        assert not np.allclose(pseudo, per_cell)

    def test_both_aggregations_build_and_differ(self):
        counts, symbols, guides = _synthetic_counts()
        kw = dict(gene_selection="all", min_cells_per_perturbation=5,
                  min_detection_rate=0.0, min_cells_expressing=0)
        pseudo = build_norman(counts, symbols, guides,
                              NormanPreprocessing(aggregation="pseudobulk", **kw))
        per_cell = build_norman(counts, symbols, guides,
                                NormanPreprocessing(aggregation="per_cell_mean", **kw))
        assert pseudo.panel.genes == per_cell.panel.genes
        assert not np.allclose(pseudo.panel.baseline_expression,
                               per_cell.panel.baseline_expression)
        assert "aggregation=pseudobulk" in pseudo.notes

    def test_pseudobulk_baseline_is_larger_than_per_cell_mean(self):
        """Direction of the bug that was found on real data.

        Averaging log1p over many sparse cells shrinks values toward zero, so
        the per-cell baseline is systematically smaller. This pins the sign of
        that effect, which is what made the decoder misbehave.
        """
        counts, symbols, guides = _synthetic_counts()
        kw = dict(gene_selection="all", min_cells_per_perturbation=5,
                  min_detection_rate=0.0, min_cells_expressing=0)
        pseudo = build_norman(counts, symbols, guides,
                              NormanPreprocessing(aggregation="pseudobulk", **kw))
        per_cell = build_norman(counts, symbols, guides,
                                NormanPreprocessing(aggregation="per_cell_mean", **kw))
        assert (np.median(pseudo.panel.baseline_expression)
                > np.median(per_cell.panel.baseline_expression))

    def test_invalid_aggregation_rejected(self):
        with pytest.raises(ValueError, match="aggregation must be"):
            NormanPreprocessing(aggregation="mean_of_means")


class TestReferencePanel:
    def test_reference_genes_select_the_panel(self):
        counts, symbols, guides = _synthetic_counts()
        wanted = [symbols[i] for i in (5, 1, 9)]
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(min_cells_per_perturbation=5),
                          reference_genes=wanted)
        assert set(ds.panel.genes) == set(wanted)
        assert ds.panel.n_genes == 3
        assert "panel=reference" in ds.notes

    def test_absent_reference_genes_are_reported_not_imputed(self):
        counts, symbols, guides = _synthetic_counts()
        wanted = [symbols[0], "NOT_IN_THIS_RELEASE"]
        ds = build_norman(counts, symbols, guides,
                          NormanPreprocessing(min_cells_per_perturbation=5),
                          reference_genes=wanted)
        assert ds.panel.n_genes == 1
        assert "1 reference genes absent" in ds.notes

    def test_all_reference_genes_missing_raises(self):
        counts, symbols, guides = _synthetic_counts()
        with pytest.raises(ValueError, match="different annotation"):
            build_norman(counts, symbols, guides,
                         NormanPreprocessing(min_cells_per_perturbation=5),
                         reference_genes=["NOPE1", "NOPE2"])

    def test_released_mean_shift_is_used_verbatim(self):
        counts, symbols, guides = _synthetic_counts()
        prep = NormanPreprocessing(gene_selection="all", min_cells_per_perturbation=5,
                                   min_detection_rate=0.0, min_cells_expressing=0)
        base = build_norman(counts, symbols, guides, prep)
        override = np.linspace(-0.5, 0.5, base.panel.n_genes)
        ds = build_norman(counts, symbols, guides, prep, mean_shift_override=override)
        np.testing.assert_allclose(ds.cases[0].mean_shift_lfc, override)
        assert "mean_shift=released" in ds.notes
        # And it is genuinely different from the train-only mean it replaces.
        assert not np.allclose(base.cases[0].mean_shift_lfc, override)

    def test_wrong_length_mean_shift_raises(self):
        counts, symbols, guides = _synthetic_counts()
        with pytest.raises(ValueError, match="one value per panel gene"):
            build_norman(counts, symbols, guides,
                         NormanPreprocessing(min_cells_per_perturbation=5),
                         mean_shift_override=np.zeros(3))
