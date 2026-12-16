"""The arm runner: one interpreter for every rung of the ladder.

Sec. 12 requires arms to be declarative transforms rather than bespoke scripts.
This module is the consequence: a single :func:`run_arm` that reads an
:class:`~cgablate.arms.registry.Arm` and does the right thing, so adding an arm
means adding data to the registry, never a new code path.

Four behaviours, keyed on ``Arm.decoder_source``:

``ZERO``       predict no change
``UNDECODED``  report the baseline's continuous vector directly
``REFERENCE``  transform the list, feed the fixed reference decoder
``RETRAINED``  train under the shared protocol, once per seed, then evaluate

Stochastic arms (D4, D5, D6) run ``n_realizations`` times and keep the whole
null distribution, because Sec. 4.1 asks for a distribution, not a point
estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .arms.registry import Arm, DecoderSource, bind_panel
from .decoder.base import ExpressionDecoder, ZeroDecoder
from .decoder.training import (
    DecoderTrainingConfig,
    TrainingRecord,
    train_decoder,
)
from .eval.bootstrap import (
    DEFAULT_N_BOOT,
    Estimate,
    NestedEstimate,
    bootstrap_over_perturbations,
    nested_bootstrap,
)
from .eval.metrics import PearsonDeltaSpec, pearson_delta
from .nulls.validate import NullReport, validate_nulls
from .types import Dataset, GeneRanking, Generation, PerturbationCase

__all__ = ["ArmResult", "run_arm", "run_ladder", "perturbation_vocabulary"]


@dataclass
class ArmResult:
    """Everything one arm produced on one dataset."""

    arm: str
    dataset: str
    case_ids: list[str]
    per_perturbation: np.ndarray
    estimate: Estimate | NestedEstimate
    predictions: np.ndarray | None = None
    realizations: list[np.ndarray] = field(default_factory=list)
    per_seed: dict[int, np.ndarray] = field(default_factory=dict)
    training_records: list[TrainingRecord] = field(default_factory=list)
    null_report: NullReport | None = None
    notes: str = ""

    @property
    def point(self) -> float:
        return self.estimate.point

    def to_dict(self) -> dict:
        return {
            "arm": self.arm,
            "dataset": self.dataset,
            "n_perturbations": len(self.case_ids),
            "estimate": self.estimate.to_dict(),
            "per_perturbation": self.per_perturbation.tolist(),
            "n_realizations": len(self.realizations),
            "seeds": sorted(self.per_seed),
            "training": [r.to_dict() for r in self.training_records],
            "null_validation": (
                {
                    "valid": self.null_report.valid,
                    "checks": [str(c) for c in self.null_report.checks],
                }
                if self.null_report
                else None
            ),
            "notes": self.notes,
        }


def perturbation_vocabulary(cases: Sequence[PerturbationCase]) -> dict[str, int]:
    """Fixed perturbation index, built from the training split only.

    Held-out perturbations therefore receive an all-zero embedding and D10 falls
    back to its mean-shift input -- the correct behaviour for an unseen-perturbation
    split, and the thing that makes D10 an honest comparison rather than a lookup.
    """
    return {p: i for i, p in enumerate(sorted({c.perturbation for c in cases}))}


def _onehot(cases: Sequence[PerturbationCase], vocab: Mapping[str, int]) -> np.ndarray:
    out = np.zeros((len(cases), max(len(vocab), 1)), dtype=float)
    for i, case in enumerate(cases):
        idx = vocab.get(case.perturbation)
        if idx is not None:
            out[i, idx] = 1.0
    return out


def _extra_features(
    arm: Arm, cases: Sequence[PerturbationCase], vocab: Mapping[str, int] | None
) -> np.ndarray | None:
    if arm.extra_features is None:
        return None
    if arm.extra_features == "perturbation_onehot":
        if vocab is None:
            raise ValueError(f"arm {arm.name} needs a perturbation vocabulary")
        return _onehot(cases, vocab)
    raise ValueError(f"unknown extra_features {arm.extra_features!r} on arm {arm.name}")


def _score(
    predictions: np.ndarray,
    cases: Sequence[PerturbationCase],
    spec: PearsonDeltaSpec,
) -> np.ndarray:
    truth = np.stack([c.true_lfc for c in cases])
    return pearson_delta(predictions, truth, spec, warn_unverified=False)


def _rankings_for(
    arm: Arm,
    cases: Sequence[PerturbationCase],
    generations: Mapping[str, Generation],
    rng: np.random.Generator,
    training: bool = False,
) -> list[GeneRanking]:
    out: list[GeneRanking] = []
    for case in cases:
        gen = generations.get(case.case_id)
        if arm.needs_generation and gen is None:
            raise KeyError(
                f"arm {arm.name} needs a cached generation for case {case.case_id!r}; "
                "run the generation step for this variant first"
            )
        ranking = arm.training_input(case, gen, rng) if training else arm.decoder_input(case, gen, rng)
        if ranking is None:
            raise ValueError(f"arm {arm.name} produced no ranking for {case.case_id}")
        out.append(ranking)
    return out


def run_arm(
    arm: Arm,
    dataset: Dataset,
    generations: Mapping[str, Generation] | None = None,
    reference_decoder: ExpressionDecoder | None = None,
    training_config: DecoderTrainingConfig | None = None,
    metric_spec: PearsonDeltaSpec | None = None,
    eval_split: str = "test",
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_boot: int = DEFAULT_N_BOOT,
    rng_seed: int = 0,
    validate_null: bool = True,
    oracle_k: int = 50,
) -> ArmResult:
    """Run one arm on one dataset and return its scored result."""
    arm = bind_panel(arm, dataset, oracle_k=oracle_k)
    generations = generations or {}
    metric_spec = metric_spec or PearsonDeltaSpec()
    cases = list(dataset.split(eval_split)) or list(dataset.cases)
    case_ids = [c.case_id for c in cases]
    rng = np.random.default_rng(rng_seed)

    # ---- arms that never touch a decoder -----------------------------
    if arm.decoder_source is DecoderSource.ZERO:
        preds = ZeroDecoder(dataset.panel.n_genes).predict([None] * len(cases), dataset.panel)  # type: ignore[list-item]
        values = _score(preds, cases, metric_spec)
        return ArmResult(
            arm=arm.name,
            dataset=dataset.name,
            case_ids=case_ids,
            per_perturbation=values,
            estimate=bootstrap_over_perturbations(values, n_boot, rng_seed, label=arm.name),
            predictions=preds,
        )

    if arm.decoder_source is DecoderSource.UNDECODED:
        preds = np.stack([c.mean_shift_lfc for c in cases])
        values = _score(preds, cases, metric_spec)
        return ArmResult(
            arm=arm.name,
            dataset=dataset.name,
            case_ids=case_ids,
            per_perturbation=values,
            estimate=bootstrap_over_perturbations(values, n_boot, rng_seed, label=arm.name),
            predictions=preds,
            notes="baseline reported directly, undecoded",
        )

    # ---- arms through the fixed reference decoder ---------------------
    if arm.decoder_source is DecoderSource.REFERENCE:
        if reference_decoder is None:
            raise ValueError(f"arm {arm.name} needs a reference decoder")
        realizations: list[np.ndarray] = []
        null_lists: list[list[GeneRanking]] = [[] for _ in cases]
        originals: list[GeneRanking] = []
        last_preds = None
        for r in range(max(1, arm.n_realizations)):
            rankings = _rankings_for(arm, cases, generations, rng)
            if r == 0 and arm.stochastic:
                originals = [
                    generations[c.case_id].ranking if c.case_id in generations else c.mean_shift
                    for c in cases
                ]
            if arm.stochastic:
                for i, rk in enumerate(rankings):
                    null_lists[i].append(rk)
            preds = reference_decoder.predict(rankings, dataset.panel)
            last_preds = preds
            realizations.append(_score(preds, cases, metric_spec))

        stacked = np.vstack(realizations)
        # Per-perturbation value = mean across realizations; the spread across
        # realizations is kept separately as the null distribution.
        values = np.nanmean(stacked, axis=0)

        null_report = None
        if arm.stochastic and validate_null and originals:
            null_report = validate_nulls(
                arm=arm.name,
                kind="sign_preserving" if arm.name == "D4" else "expression_matched",
                originals=originals,
                nulls=null_lists,
                cases=cases,
                dataset=dataset,
                expect_identity_preserved=(arm.name == "D4"),
            )

        return ArmResult(
            arm=arm.name,
            dataset=dataset.name,
            case_ids=case_ids,
            per_perturbation=values,
            estimate=bootstrap_over_perturbations(values, n_boot, rng_seed, label=arm.name),
            predictions=last_preds,
            realizations=realizations,
            null_report=null_report,
        )

    # ---- arms that retrain a decoder ---------------------------------
    if training_config is None:
        raise ValueError(
            f"arm {arm.name} retrains a decoder and needs the shared training config "
            "(configs/decoder_training.yaml). Standing rule 2: every retraining arm "
            "inherits one protocol."
        )
    config = training_config
    if arm.encoding_override is not None:
        # The encoding is part of the arm's *input specification*, not the
        # protocol: D9 discards identities, which changes the input width. The
        # rest of the protocol -- architecture family, optimiser, schedule,
        # epochs, early stopping, split -- is untouched.
        from dataclasses import replace as _replace

        config = _replace(training_config, encoding=arm.encoding_override)

    train_pool = list(dataset.split(config.split_name)) or list(dataset.cases)
    vocab = perturbation_vocabulary(train_pool) if arm.extra_features else None

    per_seed: dict[int, np.ndarray] = {}
    records: list[TrainingRecord] = []
    last_preds = None
    for seed in seeds:
        record = train_decoder(
            config,
            dataset,
            ranking_fn=lambda case, r, _arm=arm, _gens=generations: _arm.training_input(
                case, _gens.get(case.case_id), r
            ),
            seed=seed,
            arm=arm.name,
            extra_features_fn=(
                (lambda cs, _v=vocab, _a=arm: _extra_features(_a, cs, _v))
                if arm.extra_features
                else None
            ),
        )
        records.append(record)
        eval_rng = np.random.default_rng(rng_seed + seed)
        rankings = _rankings_for(arm, cases, generations, eval_rng)
        extra = _extra_features(arm, cases, vocab)
        decoder = record.decoder
        preds = (
            decoder.predict(rankings, dataset.panel, extra_features=extra)  # type: ignore[call-arg]
            if extra is not None
            else decoder.predict(rankings, dataset.panel)  # type: ignore[attr-defined]
        )
        last_preds = preds
        per_seed[seed] = _score(preds, cases, metric_spec)

    values = np.nanmean(np.vstack([per_seed[s] for s in sorted(per_seed)]), axis=0)
    estimate = (
        nested_bootstrap(per_seed, n_boot, rng_seed, label=arm.name)
        if len(per_seed) > 1
        else bootstrap_over_perturbations(values, n_boot, rng_seed, label=arm.name)
    )
    return ArmResult(
        arm=arm.name,
        dataset=dataset.name,
        case_ids=case_ids,
        per_perturbation=values,
        estimate=estimate,
        predictions=last_preds,
        per_seed=per_seed,
        training_records=records,
    )


def run_ladder(
    arms: Sequence[Arm],
    dataset: Dataset,
    generations: Mapping[str, Generation] | None = None,
    reference_decoder: ExpressionDecoder | None = None,
    training_config: DecoderTrainingConfig | None = None,
    metric_spec: PearsonDeltaSpec | None = None,
    eval_split: str = "test",
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_boot: int = DEFAULT_N_BOOT,
    rng_seed: int = 0,
) -> dict[str, ArmResult]:
    """Run several arms on one dataset, keyed by arm name."""
    return {
        arm.name: run_arm(
            arm,
            dataset,
            generations=generations,
            reference_decoder=reference_decoder,
            training_config=training_config,
            metric_spec=metric_spec,
            eval_split=eval_split,
            seeds=seeds,
            n_boot=n_boot,
            rng_seed=rng_seed,
        )
        for arm in arms
    }
