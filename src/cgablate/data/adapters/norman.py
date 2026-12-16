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
]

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

    # --- gene selection ---
    gene_selection: str = "highly_variable"  # highly_variable | top_expressed | all
    n_genes: int = 2000
    min_cells_expressing: int = 10

    # --- perturbation naming ---
    control_prefix: str = "NegCtrl"

    # --- derived quantities ---
    source_list_length: int = 1000
    mean_shift_list_length: int = 1000

    # --- provenance ---
    preprocessing_id: str = "norman-geo-conventional-v1"
    verified_against_model_card: bool = False

    def __post_init__(self) -> None:
        if self.gene_selection not in ("highly_variable", "top_expressed", "all"):
            raise ValueError(
                f"gene_selection must be highly_variable|top_expressed|all, "
                f"got {self.gene_selection!r}"
            )
        if self.normalize_target_sum <= 0:
            raise ValueError("normalize_target_sum must be positive")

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


def _to_dense(matrix) -> np.ndarray:
    return np.asarray(matrix.todense()) if hasattr(matrix, "todense") else np.asarray(matrix)


def _row_normalise(counts, target_sum: float, log1p: bool) -> np.ndarray:
    """CP-target_sum normalisation, then optional log1p."""
    dense = _to_dense(counts).astype(np.float64)
    totals = dense.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    out = dense * (target_sum / totals)
    if log1p:
        out = np.log1p(out)
    return out


def _select_genes(
    expression: np.ndarray, prep: NormanPreprocessing, control_mask: np.ndarray
) -> np.ndarray:
    """Pick the gene panel.  Selection uses CONTROL cells only.

    Choosing highly variable genes using perturbed cells would let the
    perturbation effects decide which genes are scored, which is a subtle form
    of leakage: the metric's gene set would then depend on the very signal being
    measured.
    """
    detected = (expression > 0).sum(axis=0)
    eligible = detected >= prep.min_cells_expressing
    control = expression[control_mask] if control_mask.any() else expression

    if prep.gene_selection == "all":
        return np.flatnonzero(eligible)
    if prep.gene_selection == "top_expressed":
        score = control.mean(axis=0)
    else:  # highly_variable: variance-to-mean on control cells
        mean = control.mean(axis=0)
        var = control.var(axis=0)
        score = np.divide(var, mean, out=np.zeros_like(var), where=mean > 0)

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

    expression = _row_normalise(counts, prep.normalize_target_sum, prep.log1p)
    label_arr = np.asarray(labels, dtype=object)
    control_mask = label_arr == "control"
    if not control_mask.any():
        raise ValueError(
            f"no control cells found with prefix {prep.control_prefix!r}; cannot "
            "define a log-fold-change without a reference population"
        )
    if prep.min_umi_count > 0:
        totals = _to_dense(counts).sum(axis=1)
        keep = totals >= prep.min_umi_count
        expression, label_arr = expression[keep], label_arr[keep]
        control_mask = label_arr == "control"

    keep_genes = _select_genes(expression, prep, control_mask)
    expression = expression[:, keep_genes]
    panel_genes = tuple(gene_symbols[i] for i in keep_genes)

    control_expr = expression[control_mask]
    baseline = control_expr.mean(axis=0)
    detection = (control_expr > 0).mean(axis=0)
    panel = GenePanel(
        genes=panel_genes,
        baseline_expression=baseline,
        detection_rate=np.clip(detection, 1e-6, 1.0),
    )

    # Per-perturbation mean LFC against control.
    lfc: dict[str, np.ndarray] = {}
    n_cells: dict[str, int] = {}
    for label in sorted(set(label_arr) - {"control"}):
        mask = label_arr == label
        count = int(mask.sum())
        if count < prep.min_cells_per_perturbation:
            continue
        lfc[label] = expression[mask].mean(axis=0) - baseline
        n_cells[label] = count
    if not lfc:
        raise ValueError(
            f"no perturbation had at least {prep.min_cells_per_perturbation} cells"
        )

    splits = _assign_splits({k: by_label[k] for k in lfc}, split_strategy)
    train_labels = [k for k, v in splits.items() if v == "train"]
    if not train_labels:
        raise ValueError(f"split strategy {split_strategy!r} produced no training set")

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
            f"split={split_strategy}; {len(cases)} perturbations "
            f"({sum(1 for c in cases if c.split == 'test')} held out, "
            f"{n_excluded} excluded); verified_against_model_card="
            f"{prep.verified_against_model_card}"
        ),
    )
