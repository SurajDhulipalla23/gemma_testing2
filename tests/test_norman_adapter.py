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
