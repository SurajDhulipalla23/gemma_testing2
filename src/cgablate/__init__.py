"""cgablate -- a credit-decomposition harness for two-stage cell models.

See ``spec.md`` at the repository root for the full specification. The short
version: when a fitted, dataset-specific decoder sits downstream of a frozen
generative model, the reported metric is computed on the *decoder's* output, so
a good number can come from the decoder, from the baseline handed to the model
in its prompt, or from the model itself. This package partitions that credit.

Quick start (synthetic fixture, no weights or GPU needed)::

    from cgablate.data.synthetic import SyntheticSpec, make_dataset, SimulatedLM
    from cgablate.credit import decompose
    from cgablate.runner import run_arm
    from cgablate.arms import ARMS, CREDIT_ANCHORS

See ``scripts/run_pilot.py`` for the whole flow end to end.
"""

from .types import (
    Dataset,
    GenePanel,
    GeneRanking,
    Generation,
    PerturbationCase,
    Prediction,
    Prompt,
)

__all__ = [
    "Dataset",
    "GenePanel",
    "GeneRanking",
    "Generation",
    "PerturbationCase",
    "Prediction",
    "Prompt",
    "__version__",
]

__version__ = "0.1.0"
