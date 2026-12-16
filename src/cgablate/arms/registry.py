"""Arms D0-D10 as declarative transforms (spec.md Sec. 4).

The design constraint from Sec. 12 is that arms are *declarative transforms over
cached generations, not bespoke scripts* -- that is what makes the harness
reusable for other two-stage models.  So an arm is data: a name, where its
decoder input comes from, which decoder consumes it, and whether it needs
retraining.  The runner (:mod:`cgablate.runner`) interprets that data; no arm
has its own code path.

``DecoderSource`` records the four ways an arm reaches a prediction:

``ZERO``       predict no change (D0)
``UNDECODED``  report a continuous vector directly, bypassing the decoder (D1)
``REFERENCE``  feed a transformed list to the shipped/reference decoder (D2-D5, D8, D9)
``RETRAINED``  train a decoder under the shared protocol on this arm's input (D6, D7, D10)

A documented deviation lives here: Sec. 4 does not mark **D9** ``[retrain]``, but
a frozen decoder has a fixed input width, so "identities discarded, counts kept"
cannot be fed to it.  D9 is therefore implemented as a retrained arm over the
2-feature sign-count encoding.  Recorded in ``prereg/deviations.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Sequence

import numpy as np

from ..decoder.encoding import RankEncoding
from ..nulls.matched import (
    expression_matched_shuffle,
    random_ranking,
    sign_preserving_shuffle,
)
from ..types import Dataset, GeneRanking, Generation, PerturbationCase

__all__ = [
    "DecoderSource",
    "Arm",
    "ARMS",
    "CREDIT_ANCHORS",
    "TRUNCATION_LADDER",
    "get_arm",
    "truncation_arms",
    "retrain_arms",
    "arms_needing_generation",
]


class DecoderSource(str, Enum):
    ZERO = "zero"
    UNDECODED = "undecoded"
    REFERENCE = "reference"
    RETRAINED = "retrained"


#: ``(case, generation, rng) -> ranking`` fed to the decoder.
ArmTransform = Callable[[PerturbationCase, Generation | None, np.random.Generator], GeneRanking]


@dataclass(frozen=True)
class Arm:
    """One rung of the ladder, as data."""

    name: str
    label: str
    isolates: str
    decoder_source: DecoderSource
    needs_generation: bool = False
    transform: ArmTransform | None = None
    train_transform: ArmTransform | None = None
    n_realizations: int = 1
    encoding_override: RankEncoding | None = None
    extra_features: str | None = None  # e.g. "perturbation_onehot" for D10
    is_anchor: bool = False
    notes: str = ""

    @property
    def retrain(self) -> bool:
        return self.decoder_source is DecoderSource.RETRAINED

    @property
    def stochastic(self) -> bool:
        return self.n_realizations > 1

    def decoder_input(
        self,
        case: PerturbationCase,
        generation: Generation | None,
        rng: np.random.Generator,
    ) -> GeneRanking | None:
        if self.transform is None:
            return None
        if self.needs_generation and generation is None:
            raise ValueError(
                f"arm {self.name} needs a cached generation for case {case.case_id}"
            )
        return self.transform(case, generation, rng)

    def training_input(
        self,
        case: PerturbationCase,
        generation: Generation | None,
        rng: np.random.Generator,
    ) -> GeneRanking:
        fn = self.train_transform or self.transform
        if fn is None:
            raise ValueError(f"arm {self.name} has no training input defined")
        return fn(case, generation, rng)


# --------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------


def _mean_shift(case: PerturbationCase, gen: Generation | None, rng) -> GeneRanking:
    return case.mean_shift


def _lm_output(case: PerturbationCase, gen: Generation | None, rng) -> GeneRanking:
    assert gen is not None
    return gen.ranking


def _lm_shuffled_within_sign(case: PerturbationCase, gen: Generation | None, rng) -> GeneRanking:
    assert gen is not None
    return sign_preserving_shuffle(gen.ranking, rng)


def _make_identity_shuffle(panel_from_case: bool = True) -> ArmTransform:
    # The panel is needed for expression matching; it is bound by the runner via
    # `bind_panel`, keeping the transform signature uniform.
    def _transform(case: PerturbationCase, gen: Generation | None, rng) -> GeneRanking:
        raise RuntimeError(
            "D5 requires a panel; call cgablate.arms.bind_panel(arm, panel) first"
        )

    return _transform


def _truncated(k: int | None) -> ArmTransform:
    def _transform(case: PerturbationCase, gen: Generation | None, rng) -> GeneRanking:
        assert gen is not None
        return gen.ranking if k is None else gen.ranking.truncate(k)

    return _transform


def _oracle(k: int = 50) -> ArmTransform:
    def _transform(case: PerturbationCase, gen: Generation | None, rng) -> GeneRanking:
        raise RuntimeError(
            "D7 requires a panel; call cgablate.arms.bind_panel(arm, panel) first"
        )

    return _transform


def bind_panel(arm: Arm, dataset: Dataset, oracle_k: int = 50, n_bins: int = 10) -> Arm:
    """Resolve the arms whose transform needs the dataset panel (D5, D6, D7).

    Kept as an explicit binding step so that :data:`ARMS` stays pure data and
    every panel-dependent arm is visibly parameterised by the dataset it ran on.
    """
    panel = dataset.panel

    if arm.name == "D5":
        def transform(case, gen, rng):
            assert gen is not None
            return expression_matched_shuffle(gen.ranking, panel, rng, n_bins)

        return replace(arm, transform=transform)

    if arm.name == "D6":
        # Random lists at both train and eval time: the decoder never sees any
        # perturbation-specific signal, so what it scores is the floor.
        weights = np.sqrt(panel.baseline_expression)

        def transform(case, gen, rng):
            n_up, n_down = case.mean_shift.sign_counts
            n_up = n_up or 20
            n_down = n_down or 20
            return random_ranking(panel, n_up, n_down, rng, weights=weights)

        return replace(arm, transform=transform, train_transform=transform)

    if arm.name == "D7":
        def transform(case, gen, rng):
            return case.true_ranking(panel, k=oracle_k)

        return replace(arm, transform=transform, train_transform=transform)

    return arm


# --------------------------------------------------------------------------
# The ladder
# --------------------------------------------------------------------------

#: Truncation points for the D8 information-value curve (Sec. 4, Sec. 10 fig. 3).
TRUNCATION_LADDER: tuple[int | None, ...] = (5, 10, 25, 50, 100, None)

ARMS: dict[str, Arm] = {
    "D0": Arm(
        name="D0",
        label="Zero-change floor",
        isolates="absolute floor",
        decoder_source=DecoderSource.ZERO,
        notes=(
            "predict no change. NOTE: a constant prediction has no defined Pearson "
            "correlation, so D0 is NaN under the primary metric and is only "
            "interpretable under MAE or direction accuracy. That is a fact about the "
            "metric, not a bug: the 'absolute floor' cannot be expressed in the "
            "quantity the field reports. See prereg/deviations.md."
        ),
    ),
    "D1": Arm(
        name="D1",
        label="Raw mean-shift",
        isolates="the published baseline column",
        decoder_source=DecoderSource.UNDECODED,
        is_anchor=True,
        notes="baseline reported directly, undecoded; reported alongside every arm",
    ),
    "D2": Arm(
        name="D2",
        label="Decoder(mean-shift)",
        isolates="LM bypassed entirely -- the key arm",
        decoder_source=DecoderSource.REFERENCE,
        transform=_mean_shift,
        is_anchor=True,
    ),
    "D3": Arm(
        name="D3",
        label="Full system",
        isolates="reference condition; must match model card",
        decoder_source=DecoderSource.REFERENCE,
        needs_generation=True,
        transform=_lm_output,
        is_anchor=True,
    ),
    "D4": Arm(
        name="D4",
        label="Sign-preserving shuffle",
        isolates="does ordering matter, or only the sign partition",
        decoder_source=DecoderSource.REFERENCE,
        needs_generation=True,
        transform=_lm_shuffled_within_sign,
        n_realizations=20,
    ),
    "D5": Arm(
        name="D5",
        label="Identity-shuffled, expression-matched",
        isolates="does gene identity matter at all",
        decoder_source=DecoderSource.REFERENCE,
        needs_generation=True,
        transform=_make_identity_shuffle(),
        n_realizations=20,
        notes="requires bind_panel()",
    ),
    "D6": Arm(
        name="D6",
        label="Random-ranking decoder",
        isolates="DECODER FLOOR: what is recoverable from dataset marginals alone",
        decoder_source=DecoderSource.RETRAINED,
        transform=_make_identity_shuffle(),
        n_realizations=20,
        is_anchor=True,
        notes="requires bind_panel(); [retrain]",
    ),
    "D7": Arm(
        name="D7",
        label="Oracle-ranking decoder",
        isolates="DECODER CEILING: best achievable through this decoder",
        decoder_source=DecoderSource.RETRAINED,
        transform=_oracle(),
        is_anchor=True,
        notes="requires bind_panel(); [retrain]",
    ),
    "D9": Arm(
        name="D9",
        label="Sign-counts-only",
        isolates="lower bound on list information",
        decoder_source=DecoderSource.RETRAINED,
        needs_generation=True,
        transform=_lm_output,
        encoding_override=RankEncoding(sign_counts_only=True),
        notes=(
            "DEVIATION: not marked [retrain] in Sec. 4, but a frozen decoder has a "
            "fixed input width, so a 2-feature encoding requires retraining. "
            "See prereg/deviations.md."
        ),
    ),
    "D10": Arm(
        name="D10",
        label="Perturbation-ID decoder",
        isolates="can a tiny conditional model with the same information match the 4.5B LM",
        decoder_source=DecoderSource.RETRAINED,
        transform=_mean_shift,
        extra_features="perturbation_onehot",
        notes=(
            "[retrain]; one-hot perturbation identity is the learned embedding. "
            "Unseen perturbations get an all-zero embedding and fall back to the "
            "mean-shift input, which is the correct behaviour for a held-out split."
        ),
    ),
}

# D8 is a family, one arm per truncation point.
for _k in TRUNCATION_LADDER:
    _name = f"D8_k{'all' if _k is None else _k}"
    ARMS[_name] = Arm(
        name=_name,
        label=f"Truncation k={'all' if _k is None else _k}",
        isolates="information-value curve of the LM's output",
        decoder_source=DecoderSource.REFERENCE,
        needs_generation=True,
        transform=_truncated(_k),
        notes="D8 family",
    )

#: Sec. 4: the four anchors for the credit fraction, plus D1 for context.
CREDIT_ANCHORS: tuple[str, ...] = ("D1", "D2", "D3", "D6", "D7")


def get_arm(name: str) -> Arm:
    if name not in ARMS:
        raise KeyError(f"unknown arm {name!r}; known arms: {sorted(ARMS)}")
    return ARMS[name]


def truncation_arms() -> list[Arm]:
    return [a for n, a in ARMS.items() if n.startswith("D8_")]


def retrain_arms() -> list[Arm]:
    return [a for a in ARMS.values() if a.retrain]


def arms_needing_generation() -> list[Arm]:
    return [a for a in ARMS.values() if a.needs_generation]
