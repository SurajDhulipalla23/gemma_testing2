"""Dataset registry, interchange format, and synthetic fixtures."""

from .loader import (
    REGISTRY,
    DataNotMaterialised,
    DatasetSpec,
    dataset_path,
    load_dataset,
    load_npz,
    minimum_viable,
    save_npz,
)
from .synthetic import SimulatedLM, SyntheticSpec, make_dataset, make_panel

__all__ = [
    "REGISTRY",
    "DatasetSpec",
    "DataNotMaterialised",
    "load_dataset",
    "load_npz",
    "save_npz",
    "dataset_path",
    "minimum_viable",
    "SyntheticSpec",
    "SimulatedLM",
    "make_dataset",
    "make_panel",
]
