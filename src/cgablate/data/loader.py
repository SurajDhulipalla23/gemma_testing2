"""Dataset registry and the on-disk interchange format.

Sec. 6 fixes the dataset list and ties each to a shipped decoder.  This module
holds that registry as data, plus a single `.npz` interchange format that real
datasets must be materialised into before the harness will touch them.

Deliberately, there is no code here that reads Tahoe/Norman/L1000 raw releases.
Writing those adapters *is* Phase 0 work, and it must be done against the
released loaders so that the gene filtering and normalisation match the model
card exactly -- the Sec. 13 "most dangerous silent failure".  An adapter
guessed at here would be the fastest possible way to produce confidently wrong
numbers, so :func:`load_dataset` refuses rather than improvises.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..types import Dataset, GenePanel, GeneRanking, PerturbationCase

__all__ = ["DatasetSpec", "REGISTRY", "load_npz", "save_npz", "load_dataset", "DataNotMaterialised"]


class DataNotMaterialised(RuntimeError):
    """Raised when a registered dataset has no materialised `.npz` yet."""


@dataclass(frozen=True)
class DatasetSpec:
    """Registry entry for one dataset in Sec. 6."""

    name: str
    decoder_name: str
    assay: str
    split_description: str
    apparent_gap: float | None = None
    reported_full: float | None = None
    reported_baseline: float | None = None
    held_out_split_documented: bool = False
    tier: str = "extended"  # "minimum" per Sec. 6 minimum-viable scope
    notes: str = ""

    @property
    def in_distribution(self) -> bool:
        """True when results must be labelled in-distribution (Sec. 6)."""
        return not self.held_out_split_documented


# Figures are the model-card values quoted in spec.md Sec. 1; they are targets
# for the Phase 0 reproduction gate, not measurements made by this harness.
REGISTRY: dict[str, DatasetSpec] = {
    "tahoe": DatasetSpec(
        name="tahoe",
        decoder_name="tahoe",
        assay="chemical-scrnaseq",
        split_description="unseen perturbation",
        apparent_gap=0.30,
        reported_full=0.56,
        reported_baseline=0.26,
        tier="minimum",
        notes="largest reported gap; chemical",
    ),
    "norman": DatasetSpec(
        name="norman",
        decoder_name="norman",
        assay="genetic-crispr",
        split_description="both genes seen",
        apparent_gap=0.21,
        reported_full=0.74,
        reported_baseline=0.53,
        tier="minimum",
        notes="large gap, in-distribution, genetic; doubles available",
    ),
    "l1000": DatasetSpec(
        name="l1000",
        decoder_name="l1000",
        assay="l1000-bulk",
        split_description="unseen cell line",
        apparent_gap=0.02,
        reported_full=0.15,
        reported_baseline=0.13,
        tier="minimum",
        notes="smallest reported gap; the negative control among datasets",
    ),
    "tisch": DatasetSpec(
        name="tisch",
        decoder_name="tisch",
        assay="cytokine-clinical",
        split_description="cross-study",
        apparent_gap=0.23,
        reported_full=0.28,
        reported_baseline=0.05,
        notes="large relative gap at low absolute values; metric least stable here",
    ),
    "vcc": DatasetSpec(
        name="vcc",
        decoder_name="vcc",
        assay="genetic-crispr",
        split_description="unseen perturbation",
        apparent_gap=0.05,
        reported_full=0.16,
        reported_baseline=0.11,
        notes="small gap; enables Arc cell-eval metrics",
    ),
}


def minimum_viable() -> list[str]:
    """Sec. 6: start with the two extremes plus one middle, not all five."""
    return [n for n, s in REGISTRY.items() if s.tier == "minimum"]


def _as_str_array(values) -> np.ndarray:
    return np.asarray([str(v) for v in values], dtype=object)


def save_npz(path: str | Path, dataset: Dataset) -> Path:
    """Write a dataset to the interchange format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel = dataset.panel
    cases = dataset.cases
    source_len = max((len(c.source_ranking) for c in cases), default=0)
    source = np.full((len(cases), source_len), "", dtype=object)
    for i, c in enumerate(cases):
        source[i, : len(c.source_ranking)] = c.source_ranking
    np.savez_compressed(
        out,
        genes=_as_str_array(panel.genes),
        baseline_expression=panel.baseline_expression,
        detection_rate=panel.detection_rate,
        perturbation=_as_str_array([c.perturbation for c in cases]),
        cell_context=_as_str_array([c.cell_context for c in cases]),
        split=_as_str_array([c.split for c in cases]),
        description=_as_str_array([c.perturbation_description for c in cases]),
        seen_in_training=np.array([c.seen_in_training for c in cases], dtype=bool),
        true_lfc=np.stack([c.true_lfc for c in cases]) if cases else np.zeros((0, panel.n_genes)),
        mean_shift_lfc=np.stack([c.mean_shift_lfc for c in cases]) if cases else np.zeros((0, panel.n_genes)),
        mean_shift_tokens=_as_str_array(cases[0].mean_shift.tokens) if cases else _as_str_array([]),
        source_ranking=source,
        dataset_name=np.array(dataset.name, dtype=object),
        decoder_name=np.array(dataset.decoder_name, dtype=object),
        assay=np.array(dataset.assay, dtype=object),
        notes=np.array(dataset.notes, dtype=object),
    )
    return out


def load_npz(path: str | Path) -> Dataset:
    """Read a dataset from the interchange format."""
    with np.load(Path(path), allow_pickle=True) as z:
        genes = tuple(str(g) for g in z["genes"])
        panel = GenePanel(
            genes=genes,
            baseline_expression=np.asarray(z["baseline_expression"], dtype=float),
            detection_rate=np.asarray(z["detection_rate"], dtype=float),
        )
        name = str(z["dataset_name"])
        true_lfc = np.asarray(z["true_lfc"], dtype=float)
        mean_shift_lfc = np.asarray(z["mean_shift_lfc"], dtype=float)
        tokens = [str(t) for t in z["mean_shift_tokens"]]
        shared_ranking = GeneRanking.from_tokens(tokens) if tokens else None
        source = z["source_ranking"]
        cases = []
        for i in range(true_lfc.shape[0]):
            ms_lfc = mean_shift_lfc[i]
            ranking = shared_ranking or GeneRanking.from_lfc(ms_lfc, panel, k=100)
            cases.append(
                PerturbationCase(
                    dataset=name,
                    perturbation=str(z["perturbation"][i]),
                    cell_context=str(z["cell_context"][i]),
                    split=str(z["split"][i]),
                    source_ranking=tuple(str(s) for s in source[i] if str(s)),
                    mean_shift=ranking,
                    mean_shift_lfc=ms_lfc,
                    true_lfc=true_lfc[i],
                    perturbation_description=str(z["description"][i]),
                    seen_in_training=bool(z["seen_in_training"][i]),
                )
            )
        return Dataset(
            name=name,
            panel=panel,
            cases=tuple(cases),
            decoder_name=str(z["decoder_name"]),
            assay=str(z["assay"]),
            apparent_gap=REGISTRY[name].apparent_gap if name in REGISTRY else None,
            # Notes carry the preprocessing provenance, including whether it was
            # verified against the model card, so they must survive the round
            # trip -- a dataset that forgets it is unverified is dangerous.
            notes=str(z["notes"]) if "notes" in z else "",
        )


def dataset_path(name: str, root: str | Path = "artifacts/datasets") -> Path:
    return Path(root) / f"{name}.npz"


def load_dataset(name: str, root: str | Path = "artifacts/datasets") -> Dataset:
    """Load a registered dataset, or explain exactly what is missing."""
    if name not in REGISTRY:
        raise KeyError(
            f"unknown dataset {name!r}; registered: {sorted(REGISTRY)}. "
            "Add a DatasetSpec before using a new dataset."
        )
    path = dataset_path(name, root)
    if not path.exists():
        raise DataNotMaterialised(
            f"dataset {name!r} has no materialised file at {path}.\n"
            "This is Phase 0 work: write an adapter that reads the released "
            f"{name} data with the model card's own gene filtering and "
            "normalisation, then save it with cgablate.data.save_npz. Do not "
            "approximate the preprocessing -- a metric definition mismatch is "
            "the project's most dangerous silent failure (spec.md Sec. 13)."
        )
    return load_npz(path)
