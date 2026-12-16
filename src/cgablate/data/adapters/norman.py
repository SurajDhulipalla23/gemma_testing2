"""Adapter for Norman et al. 2019 (GEO GSE133344), a K562 CRISPRa Perturb-seq screen.

This is Phase 0 work (spec.md Sec. 9): turning a released dataset into the
harness's interchange format.  Every preprocessing choice that could decouple
our Pearson delta from the published one is an explicit, hashable field on
:class:`NormanPreprocessing` rather than a line of code, and
``verified_against_model_card`` defaults to ``False`` — because the model card's
own filtering and normalisation are not knowable from the GEO release alone.
Sec. 13 calls that mismatch the project's most dangerous silent failure, so the
adapter is built to make the choices auditable, not to hide them.

The released files (GSE133344, "filtered"):

===================================  =======================================
``*_filtered_genes.tsv.gz``          33,694 rows of ``ensembl_id<TAB>symbol``
``*_filtered_barcodes.tsv.gz``       111,668 cell barcodes
``*_filtered_matrix.mtx.gz``         MatrixMarket, **genes x cells**
``*_filtered_cell_identities.csv.gz`` 111,445 rows; guide calls and QC
===================================  =======================================

Two structural facts that are easy to get wrong and are asserted here:

* The matrix is **genes x cells**, the transpose of the AnnData convention.
* ``barcodes.tsv`` has 223 more rows than ``cell_identities.csv``; cells with no
  guide call must be dropped, not silently aligned by position.

``guide_identity`` is formatted ``A_B__A_B`` (the pair, repeated).  Control
guides are named ``NegCtrl*``, so ``KLF1_NegCtrl0`` is a single perturbation,
``CEBPE_RUNX1T1`` is a double, and ``NegCtrl10_NegCtrl0`` is a pure control.
"""

from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ...provenance import hash_obj
from ...types import Dataset, GenePanel, GeneRanking, PerturbationCase

__all__ = [
    "NormanPreprocessing",
    "parse_guide_identity",
    "classify_perturbation",
    "read_geo_counts",
    "build_norman",
    "SPLIT_STRATEGIES",
    "GENE_SELECTIONS",
    "AGGREGATIONS",
]

#: Gene-panel selection methods. "highly_variable" is dispersion z-scored
#: within expression bins; "dispersion_ratio" is the raw, mean-biased ratio.
GENE_SELECTIONS = ("highly_variable", "top_expressed", "dispersion_ratio", "all")

#: How cells become one profile per perturbation. See
#: :attr:`NormanPreprocessing.aggregation`; only "pseudobulk" matches the card.
AGGREGATIONS = ("pseudobulk", "per_cell_mean")

#: How the evaluation split is drawn. "seen_2_2" is the model card's
#: "both genes seen" condition: held-out doubles whose two constituent genes
#: each appear as singles in training.
SPLIT_STRATEGIES = ("seen_2_2", "unseen_single", "all_train")


@dataclass(frozen=True)
class NormanPreprocessing:
    """Every preprocessing choice, as auditable configuration.

    Defaults follow the conventional Perturb-seq pipeline (CP10K + log1p, HVG
    selection, singlets with good guide coverage).  They are *conventional*, not
    *verified*: until Phase 0 confirms them against the reference code, results
    computed from this are not comparable to published numbers.
    """

    # --- cell QC ---
    require_good_coverage: bool = True
    max_cells_per_droplet: int = 1  # drop multiplets
    min_umi_count: int = 0
    min_cells_per_perturbation: int = 20

    # --- normalisation ---
    normalize_target_sum: float = 1e4
    log1p: bool = True

    #: How per-perturbation profiles are formed from cells.
    #:
    #: ``pseudobulk`` (the card's own recipe): sum **raw counts** across the
    #: group, then library-size normalise, then log1p. ``per_cell_mean``:
    #: normalise and log1p each cell, then average. The two do not commute, and
    #: the difference is not cosmetic -- measured against the released ``k562``
    #: control cells, ``per_cell_mean`` produced baseline expression 3.1x too
    #: small at the median, which corrupts the shipped decoder's
    #: ``ctrl_safe * (exp(x / ctrl_safe) - 1)`` branch. ``per_cell_mean`` is
    #: kept only so the two can be compared; it does not match the model card.
    aggregation: str = "pseudobulk"

    # --- gene selection ---
    gene_selection: str = "highly_variable"
    n_genes: int = 2000
    min_cells_expressing: int = 10
    #: Minimum fraction of CONTROL cells in which a gene must be detected.
    #: Without this floor, variance-based selection on log1p data collapses onto
    #: genes seen in ~0.1% of cells: for a rare gene the variance-to-mean ratio
    #: is inflated by a handful of large values, so it outranks every genuinely
    #: expressed gene. Measured on the real release, the unfiltered ratio gave a
    #: panel with median detection 0.001 -- a metric computed on that panel is
    #: measuring sampling noise. See prereg/deviations.md.
    min_detection_rate: float = 0.05

    # --- perturbation naming ---
    control_prefix: str = "NegCtrl"

    # --- derived quantities ---
    source_list_length: int = 1000
    mean_shift_list_length: int = 1000

    # --- provenance ---
    preprocessing_id: str = "norman-geo-conventional-v1"
    verified_against_model_card: bool = False

    def __post_init__(self) -> None:
        if self.gene_selection not in GENE_SELECTIONS:
            raise ValueError(
                f"gene_selection must be one of {GENE_SELECTIONS}, "
                f"got {self.gene_selection!r}"
            )
        if self.normalize_target_sum <= 0:
            raise ValueError("normalize_target_sum must be positive")
        if not 0.0 <= self.min_detection_rate < 1.0:
            raise ValueError("min_detection_rate must be in [0, 1)")
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {AGGREGATIONS}, got {self.aggregation!r}"
            )

    @property
    def fingerprint(self) -> str:
        return hash_obj(self)


def _genes_in_half(half: str, control_prefix: str) -> tuple[str, ...]:
    """Genes named by one half of a ``guide_identity``.

    Parts that are purely numeric are replicate-guide indices, not genes: six of
    the 290 guide strings in the release carry one (e.g.
    ``HOXC13_NegCtrl0__HOXC13_NegCtrl0_1``, where ``_1`` distinguishes two
    constructs targeting the same gene). Treating ``1`` as a gene symbol would
    put a nonexistent gene into the perturbation label.
    """
    parts = [p for p in half.strip().split("_") if p]
    return tuple(
        p for p in parts if not p.isdigit() and not p.startswith(control_prefix)
    )


def parse_guide_identity(guide: str, control_prefix: str = "NegCtrl") -> tuple[str, ...]:
    """Return the non-control genes named by a ``guide_identity`` string.

    ``'KLF1_NegCtrl0__KLF1_NegCtrl0'``           -> ``('KLF1',)``
    ``'CEBPE_RUNX1T1__CEBPE_RUNX1T1'``           -> ``('CEBPE', 'RUNX1T1')``
    ``'NegCtrl10_NegCtrl0__NegCtrl10_NegCtrl0'`` -> ``()``
    ``'HOXC13_NegCtrl0__HOXC13_NegCtrl0_1'``     -> ``('HOXC13',)``

    The field repeats the pair either side of ``__``, sometimes with a replicate
    index appended to the right half. The two halves are compared on the genes
    they name, so a replicate suffix is tolerated while a genuine format change
    still raises -- silently taking the left half would hide the latter.
    """
    text = guide.strip()
    if "__" not in text:
        return _genes_in_half(text, control_prefix)
    left, right = text.split("__", 1)
    left_genes = _genes_in_half(left, control_prefix)
    right_genes = _genes_in_half(right, control_prefix)
    if left_genes != right_genes:
        raise ValueError(
            f"guide_identity halves name different genes: {left_genes} vs "
            f"{right_genes} (from {guide!r}). The release repeats the pair, so this "
            "means the format changed."
        )
    return left_genes


def classify_perturbation(genes: Sequence[str]) -> str:
    """``control`` (no genes), ``single`` (one) or ``double`` (two or more)."""
    if not genes:
        return "control"
    return "single" if len(genes) == 1 else "double"


def _open_maybe_gzip(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path, "r")


def _find(directory: Path, suffix: str) -> Path:
    matches = sorted(directory.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(
            f"no file matching *{suffix} in {directory}. Expected the GSE133344 "
            "'filtered' release: genes.tsv.gz, barcodes.tsv.gz, matrix.mtx.gz and "
            "cell_identities.csv.gz."
        )
    return matches[0]


def read_geo_counts(
    directory: str | Path,
    prep: NormanPreprocessing | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Read the GEO release into ``(counts, gene_symbols, guide_identities)``.

    ``counts`` comes back **cells x genes** (the matrix on disk is transposed).
    Cells without a guide call are dropped here, by barcode, never by position.

    Needs ``scipy``; the returned counts are a dense array only if small enough,
    otherwise a scipy sparse matrix is returned and downstream code handles both.
    """
    from scipy.io import mmread

    prep = prep or NormanPreprocessing()
    directory = Path(directory)

    with _open_maybe_gzip(_find(directory, "genes.tsv.gz")) as fh:
        gene_rows = [line.rstrip("\n").split("\t") for line in fh if line.strip()]
    # Column 1 is the symbol; fall back to the Ensembl id when absent.
    gene_symbols = [row[1] if len(row) > 1 and row[1] else row[0] for row in gene_rows]

    with _open_maybe_gzip(_find(directory, "barcodes.tsv.gz")) as fh:
        barcodes = [line.strip() for line in fh if line.strip()]

    with _open_maybe_gzip(_find(directory, "cell_identities.csv.gz")) as fh:
        identities = {row["cell_barcode"]: row for row in csv.DictReader(fh)}

    # scipy is migrating mmread's return type from spmatrix to sparray, and the
    # two differ in transpose and indexing semantics. The new behaviour is opted
    # into explicitly rather than inherited later by surprise, then pinned to
    # csr_matrix so this function's return type is fixed either way. Older scipy
    # has no such keyword, hence the fallback.
    from scipy.sparse import csr_matrix

    path = str(_find(directory, "matrix.mtx.gz"))
    try:
        raw = mmread(path, spmatrix=False)
    except TypeError:
        raw = mmread(path)
    matrix = csr_matrix(raw)
    if matrix.shape != (len(gene_symbols), len(barcodes)):
        raise ValueError(
            f"matrix is {matrix.shape} but there are {len(gene_symbols)} genes and "
            f"{len(barcodes)} barcodes. The GEO matrix is genes x cells; if this "
            "assertion fails the release layout has changed."
        )
    counts = matrix.T.tocsr()

    keep = [i for i, bc in enumerate(barcodes) if bc in identities]
    dropped = len(barcodes) - len(keep)
    if dropped:
        print(f"  dropped {dropped} cells with no guide call (of {len(barcodes)})")
    counts = counts[keep]
    guides = [identities[barcodes[i]]["guide_identity"] for i in keep]

    if prep.require_good_coverage or prep.max_cells_per_droplet:
        mask = []
        for i in keep:
            row = identities[barcodes[i]]
            ok = True
            if prep.require_good_coverage:
                ok &= str(row.get("good_coverage", "True")).lower() == "true"
            if prep.max_cells_per_droplet:
                try:
                    ok &= int(row.get("number_of_cells", 1)) <= prep.max_cells_per_droplet
                except ValueError:
                    ok = False
            mask.append(ok)
        mask_arr = np.asarray(mask, dtype=bool)
        if not mask_arr.all():
            print(f"  dropped {int((~mask_arr).sum())} cells failing QC "
                  f"(coverage/multiplet)")
        counts = counts[mask_arr]
        guides = [g for g, m in zip(guides, mask_arr) if m]

    return counts, gene_symbols, guides


def _is_sparse(matrix) -> bool:
    try:
        from scipy.sparse import issparse
    except ImportError:
        return False
    return bool(issparse(matrix))


def _to_dense(matrix) -> np.ndarray:
    return np.asarray(matrix.todense()) if hasattr(matrix, "todense") else np.asarray(matrix)


# ---------------------------------------------------------------------------
# Sparse-native column statistics.
#
# Real Norman is 111,668 cells x 33,694 genes at ~9.6% density: 4.3 GB as CSR
# and **30.1 GB dense**. Nothing below may densify the cell-by-gene matrix. Each
# helper therefore has a sparse path, and the dense path exists only for small
# in-memory fixtures.
# ---------------------------------------------------------------------------


def _row_normalise(counts, target_sum: float, log1p: bool):
    """CP-target_sum normalisation then optional ``log1p``, preserving sparsity.

    ``log1p(0) == 0``, so the transform maps structural zeros to zeros and the
    sparse representation survives it untouched.
    """
    if not _is_sparse(counts):
        dense = _to_dense(counts).astype(np.float64)
        totals = dense.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        out = dense * (target_sum / totals)
        return np.log1p(out) if log1p else out

    matrix = counts.tocsr(copy=True).astype(np.float64)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    scale = target_sum / totals
    # Scale each stored value by its own row's factor, without forming a diagonal.
    matrix.data *= np.repeat(scale, np.diff(matrix.indptr))
    if log1p:
        np.log1p(matrix.data, out=matrix.data)
    return matrix


def _subset_rows(matrix, mask: np.ndarray):
    return matrix[mask] if _is_sparse(matrix) else matrix[mask]


def _col_mean(matrix, n_rows: int) -> np.ndarray:
    if _is_sparse(matrix):
        return np.asarray(matrix.sum(axis=0)).ravel() / max(n_rows, 1)
    return np.asarray(matrix).mean(axis=0)


def _col_var(matrix, n_rows: int) -> np.ndarray:
    """Variance over rows, from sums of squares -- never densifies."""
    if _is_sparse(matrix):
        mean = _col_mean(matrix, n_rows)
        mean_sq = np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel() / max(n_rows, 1)
        return np.maximum(mean_sq - mean**2, 0.0)
    return np.asarray(matrix).var(axis=0)


def _col_detection(matrix, n_rows: int) -> np.ndarray:
    """Fraction of rows with a non-zero entry, per column."""
    if _is_sparse(matrix):
        csr = matrix.tocsr()
        cols = csr.indices[csr.data > 0]
        counts = np.bincount(cols, minlength=csr.shape[1])
        return counts / max(n_rows, 1)
    dense = np.asarray(matrix)
    return (dense > 0).mean(axis=0)


def _col_nnz(matrix) -> np.ndarray:
    """Number of rows with a non-zero entry, per column."""
    if _is_sparse(matrix):
        csr = matrix.tocsr()
        return np.bincount(csr.indices[csr.data > 0], minlength=csr.shape[1])
    return (np.asarray(matrix) > 0).sum(axis=0)


def _row_totals(matrix) -> np.ndarray:
    if _is_sparse(matrix):
        return np.asarray(matrix.sum(axis=1)).ravel()
    return np.asarray(matrix).sum(axis=1)


def _group_indicator(labels: np.ndarray, groups: Sequence[str]):
    """Sparse ``(n_groups, n_cells)`` one-hot over group membership."""
    from scipy.sparse import csr_matrix

    index = {name: i for i, name in enumerate(groups)}
    rows, cols = [], []
    for cell, name in enumerate(labels):
        slot = index.get(name)
        if slot is not None:
            rows.append(slot)
            cols.append(cell)
    counts = np.bincount(np.asarray(rows, dtype=int), minlength=len(groups))
    indicator = csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(groups), len(labels))
    )
    return indicator, counts


def group_sums(matrix, labels: np.ndarray, groups: Sequence[str]) -> np.ndarray:
    """Sum **raw counts** per group: the pseudobulk primitive.

    Summing counts and only then normalising is what the model card specifies,
    and it is not the same as averaging normalised cells. Pseudobulk weights
    each cell by its depth, so a group's profile is the profile of its pooled
    library rather than the mean of per-cell compositions.
    """
    if not _is_sparse(matrix):
        dense = np.asarray(matrix)
        out = np.zeros((len(groups), dense.shape[1]), dtype=np.float64)
        for i, name in enumerate(groups):
            rows = dense[labels == name]
            if rows.shape[0]:
                out[i] = rows.sum(axis=0)
        return out
    indicator, _ = _group_indicator(labels, groups)
    return np.asarray((indicator @ matrix).todense(), dtype=np.float64)


def normalise_profiles(profiles: np.ndarray, target_sum: float, log1p: bool) -> np.ndarray:
    """Library-size normalise each profile row, then optionally log1p."""
    totals = profiles.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    out = profiles * (target_sum / totals)
    return np.log1p(out) if log1p else out


def _group_means(matrix, labels: np.ndarray, groups: Sequence[str]) -> np.ndarray:
    """Mean row vector per label, as a ``(n_groups, n_genes)`` dense array.

    Computed by multiplying a sparse group-indicator matrix into the data, so
    the only dense result is the small per-group summary (290 x 33,694 here,
    about 78 MB) rather than the cell-level matrix.
    """
    index = {name: i for i, name in enumerate(groups)}
    if not _is_sparse(matrix):
        dense = np.asarray(matrix)
        out = np.zeros((len(groups), dense.shape[1]), dtype=np.float64)
        for name, i in index.items():
            rows = dense[labels == name]
            if rows.shape[0]:
                out[i] = rows.mean(axis=0)
        return out

    from scipy.sparse import csr_matrix

    rows, cols = [], []
    for cell, name in enumerate(labels):
        slot = index.get(name)
        if slot is not None:
            rows.append(slot)
            cols.append(cell)
    counts = np.bincount(np.asarray(rows, dtype=int), minlength=len(groups))
    indicator = csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(groups), matrix.shape[0])
    )
    sums = np.asarray((indicator @ matrix).todense())
    return sums / np.maximum(counts, 1)[:, None]


def _binned_dispersion_z(
    mean: np.ndarray, var: np.ndarray, eligible: np.ndarray, n_bins: int = 20
) -> np.ndarray:
    """Dispersion, z-scored within expression bins (the standard HVG recipe).

    Comparing a gene's dispersion only against genes of similar abundance is
    what removes the mean-dependence that makes a raw variance-to-mean ratio
    rank rare genes first.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.divide(var, mean, out=np.zeros_like(var), where=mean > 0)
    log_mean = np.log1p(mean)
    if not eligible.any():
        return np.zeros_like(dispersion)
    edges = np.quantile(log_mean[eligible], np.linspace(0.0, 1.0, n_bins + 1))
    bins = np.digitize(log_mean, np.unique(edges))
    out = np.zeros_like(dispersion)
    for b in np.unique(bins):
        mask = (bins == b) & eligible
        if mask.sum() > 1:
            mu = dispersion[mask].mean()
            sd = dispersion[mask].std()
            out[mask] = (dispersion[mask] - mu) / (sd if sd > 0 else 1.0)
    return out


def _select_genes(
    prep: NormanPreprocessing,
    control_mean: np.ndarray,
    control_var: np.ndarray,
    control_detection: np.ndarray,
    detected_cells: np.ndarray,
) -> np.ndarray:
    """Pick the gene panel from precomputed CONTROL-cell statistics.

    Selection deliberately uses control cells only. Choosing highly variable
    genes from perturbed cells would let the perturbation effects decide which
    genes get scored -- a subtle leak, since the metric's gene set would then
    depend on the very signal being measured.

    Statistics are passed in rather than recomputed from the matrix: on real
    Norman that matrix is 4.3 GB sparse, and recomputing per call is both slow
    and an invitation to densify it by accident.
    """
    eligible = (detected_cells >= prep.min_cells_expressing) & (
        control_detection >= prep.min_detection_rate
    )
    if not eligible.any():
        raise ValueError(
            f"no gene passes min_cells_expressing={prep.min_cells_expressing} and "
            f"min_detection_rate={prep.min_detection_rate}; the filters are too "
            "strict for this input"
        )

    if prep.gene_selection == "all":
        return np.flatnonzero(eligible)
    if prep.gene_selection == "top_expressed":
        score = control_mean
    elif prep.gene_selection == "dispersion_ratio":
        # Raw variance-to-mean. Kept available and named honestly, but it is
        # mean-biased: see NormanPreprocessing.min_detection_rate.
        score = np.divide(
            control_var, control_mean, out=np.zeros_like(control_var),
            where=control_mean > 0,
        )
    else:  # highly_variable
        score = _binned_dispersion_z(control_mean, control_var, eligible)

    score = np.where(eligible, score, -np.inf)
    n = min(prep.n_genes, int(eligible.sum()))
    return np.sort(np.argsort(-score, kind="stable")[:n])


def _assign_splits(
    perturbations: dict[str, tuple[str, ...]], strategy: str
) -> dict[str, str]:
    """Label each perturbation ``train`` or ``test``.

    ``seen_2_2`` is the model card's "both genes seen": singles train, and the
    held-out set is those doubles whose two genes each appear as a single.
    Doubles with an unseen constituent are excluded entirely rather than lumped
    into either split, because they answer a different question.
    """
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"split strategy must be one of {SPLIT_STRATEGIES}")

    singles = {g[0] for g in perturbations.values() if len(g) == 1}
    splits: dict[str, str] = {}
    for name, genes in perturbations.items():
        kind = classify_perturbation(genes)
        if strategy == "all_train":
            splits[name] = "train"
        elif strategy == "seen_2_2":
            if kind in ("single", "control"):
                splits[name] = "train"
            elif kind == "double" and all(g in singles for g in genes):
                splits[name] = "test"
            else:
                splits[name] = "excluded"
        else:  # unseen_single
            splits[name] = "test" if kind == "single" else "train"
    return splits


def build_norman(
    counts,
    gene_symbols: Sequence[str],
    guide_identities: Sequence[str],
    prep: NormanPreprocessing | None = None,
    split_strategy: str = "seen_2_2",
    dataset_name: str = "norman",
    cell_context: str = "K562",
    reference_genes: Sequence[str] | None = None,
    mean_shift_override: np.ndarray | None = None,
) -> Dataset:
    """Convert Norman counts and guide calls into a :class:`Dataset`.

    The per-perturbation target is the mean log-fold-change against control
    cells; the dataset-wide mean shift supplied in the prompt is the mean of
    those vectors **over training perturbations only**.

    That last point is load-bearing. Averaging over all perturbations would put
    each held-out perturbation's own effect into the baseline it is scored
    against, which would inflate every arm at once -- including D1 and D2, the
    very anchors the credit decomposition leans on.
    """
    prep = prep or NormanPreprocessing()
    gene_symbols = list(gene_symbols)

    parsed = [parse_guide_identity(g, prep.control_prefix) for g in guide_identities]
    labels = [
        "control" if classify_perturbation(p) == "control" else "+".join(sorted(p))
        for p in parsed
    ]
    by_label: dict[str, tuple[str, ...]] = {}
    for label, genes in zip(labels, parsed):
        by_label[label] = tuple(sorted(genes))

    label_arr = np.asarray(labels, dtype=object)
    control_mask = label_arr == "control"
    if not control_mask.any():
        raise ValueError(
            f"no control cells found with prefix {prep.control_prefix!r}; cannot "
            "define a log-fold-change without a reference population"
        )
    if prep.min_umi_count > 0:
        keep = _row_totals(counts) >= prep.min_umi_count
        counts = _subset_rows(counts, keep)
        label_arr = label_arr[keep]
        control_mask = label_arr == "control"

    counts_per_label = {
        label: int((label_arr == label).sum())
        for label in sorted(set(label_arr) - {"control"})
    }
    groups = [
        label for label, n in counts_per_label.items()
        if n >= prep.min_cells_per_perturbation
    ]
    if not groups:
        raise ValueError(
            f"no perturbation had at least {prep.min_cells_per_perturbation} cells"
        )

    # --- control-cell statistics over the FULL gene set --------------------
    # Detection is a per-cell quantity and has no pseudobulk analogue, so it is
    # always computed from cells: the panel's detection_rate feeds D5's
    # expression/detection-matched null, which would be meaningless without it.
    n_control = int(control_mask.sum())
    per_cell = _row_normalise(counts, prep.normalize_target_sum, prep.log1p)
    control_cells = _subset_rows(per_cell, control_mask)
    per_cell_mean_full = _col_mean(control_cells, n_control)
    detection_full = _col_detection(control_cells, n_control)
    control_var_full = _col_var(control_cells, n_control)
    detected_cells = _col_nnz(per_cell)

    # --- one profile per perturbation, plus one for control ----------------
    if prep.aggregation == "pseudobulk":
        # The card's recipe: sum raw counts, then normalise, then log1p.
        sums = group_sums(counts, label_arr, list(groups) + ["control"])
        profiles = normalise_profiles(sums, prep.normalize_target_sum, prep.log1p)
        control_profile_full = profiles[-1]
        group_profiles_full = profiles[:-1]
    else:
        group_profiles_full = _group_means(per_cell, label_arr, groups)
        control_profile_full = per_cell_mean_full

    # --- gene panel --------------------------------------------------------
    if reference_genes is not None:
        # The decoder's own gene space. Using it makes the panel the reference
        # panel rather than one of our choosing, which is what standing rule 4
        # requires; genes the release does not contain cannot be scored and are
        # reported rather than imputed.
        wanted = [g.upper() for g in reference_genes]
        position = {g.upper(): i for i, g in enumerate(gene_symbols)}
        keep_genes = np.array([position[g] for g in wanted if g in position], dtype=int)
        missing = [g for g in wanted if g not in position]
        if keep_genes.size == 0:
            raise ValueError(
                "none of the reference genes appear in this release; the gene "
                "symbols are probably from a different annotation"
            )
    else:
        keep_genes = _select_genes(
            prep, per_cell_mean_full, control_var_full, detection_full, detected_cells
        )
        missing = []

    panel_genes = tuple(gene_symbols[i] for i in keep_genes)
    baseline = control_profile_full[keep_genes]
    panel = GenePanel(
        genes=panel_genes,
        baseline_expression=baseline,
        detection_rate=np.clip(detection_full[keep_genes], 1e-6, 1.0),
    )

    lfc: dict[str, np.ndarray] = {
        label: group_profiles_full[i, keep_genes] - baseline
        for i, label in enumerate(groups)
    }
    n_cells = {label: counts_per_label[label] for label in groups}

    splits = _assign_splits({k: by_label[k] for k in lfc}, split_strategy)
    train_labels = [k for k, v in splits.items() if v == "train"]
    if not train_labels:
        raise ValueError(f"split strategy {split_strategy!r} produced no training set")

    if mean_shift_override is not None:
        # The released mean_delta_global for this decoder. Preferred when
        # available: it is the baseline the published numbers were produced
        # against, so using it removes one more of our own choices from the
        # comparison. No leakage question arises -- it does not come from this
        # split, or from this data at all.
        mean_shift_lfc = np.asarray(mean_shift_override, dtype=np.float64)
        if mean_shift_lfc.shape != (panel.n_genes,):
            raise ValueError(
                f"mean_shift_override must have one value per panel gene "
                f"({panel.n_genes}), got {mean_shift_lfc.shape}"
            )
    else:
        # Mean shift from TRAINING perturbations only -- see the docstring.
        mean_shift_lfc = np.mean(np.stack([lfc[k] for k in train_labels]), axis=0)
    mean_shift = GeneRanking.from_lfc(mean_shift_lfc, panel, k=prep.mean_shift_list_length)

    source = tuple(
        panel.genes[i]
        for i in np.argsort(-baseline, kind="stable")[: prep.source_list_length]
    )

    cases: list[PerturbationCase] = []
    for label, vector in sorted(lfc.items()):
        split = splits[label]
        if split == "excluded":
            continue
        genes = by_label[label]
        kind = classify_perturbation(genes)
        cases.append(
            PerturbationCase(
                dataset=dataset_name,
                perturbation=label,
                cell_context=cell_context,
                split=split,
                source_ranking=source,
                mean_shift=mean_shift,
                mean_shift_lfc=mean_shift_lfc.copy(),
                true_lfc=vector,
                perturbation_description=(
                    f"CRISPRa activation of {' and '.join(genes)} ({kind})"
                ),
                seen_in_training=split == "train",
            )
        )

    n_excluded = sum(1 for v in splits.values() if v == "excluded")
    return Dataset(
        name=dataset_name,
        panel=panel,
        cases=tuple(cases),
        decoder_name="norman",
        assay="genetic-crispra",
        notes=(
            f"Norman 2019 GSE133344; preprocessing={prep.preprocessing_id}; "
            f"aggregation={prep.aggregation}; "
            f"panel={'reference' if reference_genes is not None else prep.gene_selection}"
            f"({panel.n_genes} genes"
            f"{f', {len(missing)} reference genes absent' if missing else ''}); "
            f"mean_shift={'released' if mean_shift_override is not None else 'train-only'}; "
            f"split={split_strategy}; {len(cases)} perturbations "
            f"({sum(1 for c in cases if c.split == 'test')} held out, "
            f"{n_excluded} excluded); verified_against_model_card="
            f"{prep.verified_against_model_card}"
        ),
    )
