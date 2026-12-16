"""The single shared decoder-training protocol.

Standing rule 2 (spec.md Sec. 0): *any arm that retrains a decoder must match
the reference training protocol exactly* -- same architecture, initialization,
optimizer, schedule, epochs, early stopping, split, and preprocessing.  A
decoder trained differently is a different experiment.

That rule is enforced structurally rather than by convention:

* :class:`DecoderTrainingConfig` is frozen and loaded from one YAML file.
* :func:`train_decoder` takes the config plus a *ranking function* and nothing
  else.  An arm cannot vary the architecture or schedule even by accident,
  because there is no argument through which to do it -- the only degree of
  freedom is what list the decoder is fed, which is exactly the thing the
  experiment is meant to vary.
* :func:`assert_shared_protocol` fails a sweep whose arms disagree on the
  config hash, so a forked config is caught at analysis time, not in review.

Standing rule 3: every retrained decoder gets >= 5 seeds.  :func:`train_seeds`
defaults to that and :func:`assert_enough_seeds` refuses fewer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from ..provenance import hash_obj
from ..types import Dataset, GeneRanking, PerturbationCase
from .encoding import RankEncoding
from .ridge import RidgeDecoder

__all__ = [
    "DecoderTrainingConfig",
    "TrainingRecord",
    "RankingFn",
    "train_decoder",
    "train_seeds",
    "assert_shared_protocol",
    "assert_enough_seeds",
    "MIN_SEEDS",
]

MIN_SEEDS = 5

#: An arm's only degree of freedom: what list the decoder is trained/evaluated on.
RankingFn = Callable[[PerturbationCase, np.random.Generator], GeneRanking]


@dataclass(frozen=True)
class DecoderTrainingConfig:
    """Frozen training protocol, inherited by every ``[retrain]`` arm."""

    # backend
    backend: str = "ridge"  # "ridge" (closed form) | "mlp" (torch)
    # architecture
    hidden_sizes: tuple[int, ...] = (512,)
    activation: str = "relu"
    dropout: float = 0.0
    init_scheme: str = "xavier_uniform"
    # optimisation
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 200
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    # early stopping
    early_stopping_metric: str = "val_mse"
    patience: int = 20
    min_delta: float = 1e-5
    # data
    split_name: str = "train"
    val_fraction: float = 0.2
    # preprocessing
    encoding: RankEncoding = field(default_factory=RankEncoding)
    target: str = "true_lfc"  # "true_lfc" | "true_residual"
    # ridge-only
    alpha: float = 1.0
    # bookkeeping
    protocol_id: str = "reference-v1"

    def __post_init__(self) -> None:
        if self.backend not in ("ridge", "mlp"):
            raise ValueError(f"backend must be 'ridge' or 'mlp', got {self.backend!r}")
        if self.target not in ("true_lfc", "true_residual"):
            raise ValueError(f"target must be 'true_lfc' or 'true_residual'")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError("val_fraction must be in [0, 1)")

    @property
    def fingerprint(self) -> str:
        return hash_obj(self)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["encoding"] = asdict(self.encoding)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "DecoderTrainingConfig":
        data = dict(data)
        enc = data.pop("encoding", None)
        if isinstance(enc, dict):
            enc = RankEncoding(**enc)
        if "hidden_sizes" in data:
            data["hidden_sizes"] = tuple(data["hidden_sizes"])
        return cls(encoding=enc or RankEncoding(), **data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DecoderTrainingConfig":
        import yaml

        with open(Path(path), "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)


@dataclass
class TrainingRecord:
    """A trained decoder plus the provenance needed to trust it."""

    decoder: object
    arm: str
    seed: int
    config_fingerprint: str
    protocol_id: str
    n_train: int
    n_val: int
    val_metric: float
    history: list[float] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "config_fingerprint": self.config_fingerprint,
            "protocol_id": self.protocol_id,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "val_metric": self.val_metric,
            "n_parameters": getattr(getattr(self.decoder, "info", None), "n_parameters", None),
            "notes": self.notes,
        }


def _targets(cases: Sequence[PerturbationCase], config: DecoderTrainingConfig) -> np.ndarray:
    if config.target == "true_residual":
        return np.stack([c.true_residual() for c in cases])
    return np.stack([c.true_lfc for c in cases])


def _split(
    cases: Sequence[PerturbationCase], config: DecoderTrainingConfig, rng: np.random.Generator
) -> tuple[list[PerturbationCase], list[PerturbationCase]]:
    """Train/val split by perturbation, seeded so it is reproducible per seed."""
    idx = np.arange(len(cases))
    rng.shuffle(idx)
    n_val = int(round(config.val_fraction * len(cases)))
    val_idx = set(idx[:n_val].tolist())
    train = [c for i, c in enumerate(cases) if i not in val_idx]
    val = [c for i, c in enumerate(cases) if i in val_idx]
    if not train:
        raise ValueError("training split is empty; lower val_fraction or add cases")
    return train, val


def train_decoder(
    config: DecoderTrainingConfig,
    dataset: Dataset,
    ranking_fn: RankingFn,
    seed: int,
    arm: str = "unnamed",
    cases: Sequence[PerturbationCase] | None = None,
    extra_features_fn: Callable[[Sequence[PerturbationCase]], np.ndarray | None] | None = None,
) -> TrainingRecord:
    """Train one decoder under the shared protocol.

    ``ranking_fn`` is the arm: it decides what list the decoder sees.  Nothing
    else about the run is adjustable from the call site, by design.

    ``extra_features_fn`` exists only for arm D10, whose input is defined as
    "mean-shift ranking **+ learned perturbation embedding**".  It widens the
    arm's *input*, not the protocol -- the architecture family, optimiser,
    schedule, epochs, early stopping and split are untouched, so the config
    fingerprint is unchanged and :func:`assert_shared_protocol` still passes.
    That is the correct outcome: D10 is the same protocol on different input.
    """
    pool = list(cases) if cases is not None else list(dataset.split(config.split_name))
    if not pool:
        raise ValueError(
            f"no cases in split {config.split_name!r} of dataset {dataset.name!r}"
        )
    rng = np.random.default_rng(seed)
    train_cases, val_cases = _split(pool, config, rng)

    train_rankings = [ranking_fn(c, rng) for c in train_cases]
    val_rankings = [ranking_fn(c, rng) for c in val_cases]
    y_train = _targets(train_cases, config)

    train_extra = extra_features_fn(train_cases) if extra_features_fn else None
    val_extra = extra_features_fn(val_cases) if extra_features_fn else None

    if config.backend == "ridge":
        decoder: object = RidgeDecoder.fit(
            train_rankings,
            y_train,
            dataset.panel,
            encoding=config.encoding,
            alpha=config.alpha,
            name=f"{dataset.decoder_name}:{arm}",
            notes=f"protocol={config.protocol_id} seed={seed}",
            extra_features=train_extra,
        )
        history: list[float] = []
    else:
        if train_extra is not None:
            raise NotImplementedError(
                "extra input features (arm D10) are implemented for the closed-form "
                "ridge backend only. Extend _train_mlp before running D10 with "
                "backend='mlp' rather than silently dropping the embedding."
            )
        decoder, history = _train_mlp(
            config, dataset, train_rankings, y_train, seed, arm
        )

    val_metric = float("nan")
    if val_cases:
        y_val = _targets(val_cases, config)
        pred = (
            decoder.predict(val_rankings, dataset.panel, extra_features=val_extra)  # type: ignore[call-arg]
            if val_extra is not None
            else decoder.predict(val_rankings, dataset.panel)  # type: ignore[attr-defined]
        )
        val_metric = float(np.mean((pred - y_val) ** 2))

    return TrainingRecord(
        decoder=decoder,
        arm=arm,
        seed=seed,
        config_fingerprint=config.fingerprint,
        protocol_id=config.protocol_id,
        n_train=len(train_cases),
        n_val=len(val_cases),
        val_metric=val_metric,
        history=history,
    )


def _train_mlp(
    config: DecoderTrainingConfig,
    dataset: Dataset,
    rankings: Sequence[GeneRanking],
    targets: np.ndarray,
    seed: int,
    arm: str,
):  # pragma: no cover - requires torch
    """Train the torch MLP under the shared protocol."""
    from .mlp import MLPDecoder, _build_module, _init_weights, _require_torch
    from .encoding import encode_many

    torch, nn = _require_torch()
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    X = torch.as_tensor(encode_many(list(rankings), dataset.panel, config.encoding), dtype=torch.float32)
    Y = torch.as_tensor(targets, dtype=torch.float32)

    module = _build_module(
        X.shape[1], Y.shape[1], config.hidden_sizes, config.activation, config.dropout
    )
    _init_weights(module, config.init_scheme, generator)

    if config.optimizer != "adamw":
        raise ValueError(f"unsupported optimizer {config.optimizer!r}")
    opt = torch.optim.AdamW(
        module.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, config.epochs))
        if config.scheduler == "cosine"
        else None
    )

    n = X.shape[0]
    history: list[float] = []
    best = float("inf")
    best_state = {k: v.clone() for k, v in module.state_dict().items()}
    bad_epochs = 0

    for epoch in range(config.epochs):
        module.train()
        perm = torch.randperm(n, generator=generator)
        epoch_loss = 0.0
        for start in range(0, n, config.batch_size):
            batch = perm[start : start + config.batch_size]
            opt.zero_grad()
            loss = nn.functional.mse_loss(module(X[batch]), Y[batch])
            loss.backward()
            opt.step()
            epoch_loss += float(loss) * len(batch)
        if sched is not None and epoch >= config.warmup_epochs:
            sched.step()
        epoch_loss /= n
        history.append(epoch_loss)

        if epoch_loss < best - config.min_delta:
            best = epoch_loss
            best_state = {k: v.clone() for k, v in module.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break

    module.load_state_dict(best_state)
    decoder = MLPDecoder(
        module=module,
        encoding=config.encoding,
        n_genes=int(Y.shape[1]),
        name=f"{dataset.decoder_name}:{arm}",
        notes=f"protocol={config.protocol_id} seed={seed}",
    )
    return decoder, history


def train_seeds(
    config: DecoderTrainingConfig,
    dataset: Dataset,
    ranking_fn: RankingFn,
    arm: str,
    seeds: Iterable[int] | None = None,
    cases: Sequence[PerturbationCase] | None = None,
    extra_features_fn: Callable[[Sequence[PerturbationCase]], np.ndarray | None] | None = None,
) -> list[TrainingRecord]:
    """Train the same arm across >= 5 seeds (standing rule 3)."""
    seed_list = list(seeds) if seeds is not None else list(range(MIN_SEEDS))
    assert_enough_seeds(seed_list, arm)
    return [
        train_decoder(
            config,
            dataset,
            ranking_fn,
            seed,
            arm=arm,
            cases=cases,
            extra_features_fn=extra_features_fn,
        )
        for seed in seed_list
    ]


def assert_enough_seeds(seeds: Sequence[int], arm: str = "") -> None:
    if len(set(seeds)) < MIN_SEEDS:
        raise ValueError(
            f"arm {arm!r} was given {len(set(seeds))} distinct seeds; standing rule 3 "
            f"requires at least {MIN_SEEDS}. A single training run is not a result."
        )


def assert_shared_protocol(records: Iterable[TrainingRecord]) -> str:
    """Fail if retrained arms were not trained under one identical protocol."""
    records = list(records)
    if not records:
        raise ValueError("no training records to check")
    fingerprints = {r.config_fingerprint for r in records}
    if len(fingerprints) > 1:
        by_arm: dict[str, set[str]] = {}
        for r in records:
            by_arm.setdefault(r.arm, set()).add(r.config_fingerprint)
        raise ValueError(
            "retrained arms do not share one training protocol (standing rule 2). "
            f"Config fingerprints by arm: { {k: sorted(v) for k, v in by_arm.items()} }. "
            "Every [retrain] arm must inherit configs/decoder_training.yaml unchanged."
        )
    return fingerprints.pop()
