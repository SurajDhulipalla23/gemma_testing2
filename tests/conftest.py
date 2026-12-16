"""Shared fixtures.

Two synthetic regimes, because the harness has to behave correctly in both:

``mean_shift_dominant``
    The pathology the spec is about -- the dataset-wide mean shift explains most
    of the variance, so the decoder floor sits right under the full system and
    the floor-ceiling band collapses. Used to check the Phase 1 gate fires.

``residual_dominant``
    A dataset where perturbation-specific signal genuinely exists, so the band
    is resolvable and a credit fraction is well defined.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from cgablate.data import SimulatedLM, SyntheticSpec, make_dataset
from cgablate.decoder import DecoderTrainingConfig, RidgeDecoder
from cgablate.eval import PearsonDeltaSpec


@pytest.fixture(scope="session")
def residual_dominant():
    return make_dataset(
        SyntheticSpec(
            name="synthetic",
            n_genes=200,
            n_perturbations=50,
            de_genes_per_perturbation=30,
            mean_shift_scale=0.2,
            residual_scale=1.5,
            seed=7,
        )
    )


@pytest.fixture(scope="session")
def mean_shift_dominant():
    return make_dataset(
        SyntheticSpec(
            name="synthetic",
            n_genes=200,
            n_perturbations=50,
            de_genes_per_perturbation=30,
            mean_shift_scale=1.0,
            residual_scale=0.4,
            seed=7,
        )
    )


@pytest.fixture(scope="session")
def small_dataset():
    return make_dataset(
        SyntheticSpec(n_genes=80, n_perturbations=24, de_genes_per_perturbation=12, seed=3)
    )


def _generations(dataset, copy_fraction=0.4, edit_fidelity=0.8, seed=3):
    lm = SimulatedLM(
        dataset, copy_fraction=copy_fraction, edit_fidelity=edit_fidelity, seed=seed
    )
    return {c.case_id: lm.generate(c) for c in dataset.cases}


@pytest.fixture(scope="session")
def generations(residual_dominant):
    return _generations(residual_dominant)


@pytest.fixture
def make_generations():
    return _generations


def _reference_decoder(dataset, generations):
    train = dataset.split("train")
    return RidgeDecoder.fit(
        [generations[c.case_id].ranking for c in train],
        np.stack([c.true_lfc for c in train]),
        dataset.panel,
        alpha=1.0,
        name=f"{dataset.decoder_name}:reference",
    )


@pytest.fixture(scope="session")
def reference_decoder(residual_dominant, generations):
    return _reference_decoder(residual_dominant, generations)


@pytest.fixture
def make_reference_decoder():
    return _reference_decoder


@pytest.fixture(scope="session")
def training_config():
    return DecoderTrainingConfig()


@pytest.fixture(scope="session")
def metric_spec():
    # Verified flag stays False everywhere in the suite: nothing here has been
    # checked against the model card, and the tests assert that the warning fires.
    return PearsonDeltaSpec(gene_set="all")
