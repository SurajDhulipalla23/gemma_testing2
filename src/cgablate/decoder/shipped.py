"""The released CellGemma ``ExpressionDecoder``, loaded from its own weights.

This is the real Stage-2 decoder from ``google/cellgemma-e4b``
(``decoders/<dataset>/``), not a reimplementation of its behaviour. The module
definition and the feature construction below are transcribed from the model
card's own ``Getting Started`` code so that a REFERENCE arm scores the shipped
artifact rather than a stand-in -- spec.md standing rule 2.

Two properties of this decoder reframe the whole credit question, and both are
facts about the released weights rather than claims of ours:

**It is tiny.** ``decoders/norman`` is 12,100 bytes: ``input_dim=12``,
``hidden_dims=[32, 32, 32]``, 2,635 learnable parameters against the LM's 4.5B
effective parameters -- a ratio near 1.7 million to one. The spec calls Stage 2
"the small dataset-specific MLP"; this is how small.

**It cannot see gene identity.** Its 12 input features are::

    [is_up, rank, n_up, n_down] + task_one_hot(8)

plus the gene's baseline expression, concatenated to 13. There is no gene
embedding, no gene index, nothing that names the gene. The decoder is a scalar
function of *sign, rank, list lengths, task and baseline abundance*. Every bit
of gene-identity information in a prediction therefore arrives through which
genes the LM named and in what order -- which is precisely the quantity the
credit decomposition is trying to price.

A consequence worth stating: genes the LM does not name keep a residual of
exactly zero, so the prediction for them is the mean-shift baseline alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..provenance import hash_file
from ..types import GenePanel, GeneRanking
from .base import DecoderInfo, SideChannelAudit
from .encoding import RankEncoding

#: Feature layout, from the model card. The residual task is the last of eight.
N_TASKS = 8
MEAN_GLOBAL_TASK_INDEX = 7
N_BASE_FEATURES = 4


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _require_torch():
    if not torch_available():
        raise ImportError(
            "the shipped ExpressionDecoder is a torch module; install the "
            "'torch' extra (pip install -e '.[torch]') to score REFERENCE arms "
            "against the released weights"
        )
    import torch

    return torch


def build_module(input_dim: int, hidden_dims: Sequence[int], max_exp_arg: float = 88.0):
    """Transcribed verbatim from the model card's ``ExpressionDecoder``.

    Kept structurally identical -- including ``bn0`` being the first element of
    ``self.mlp`` -- so the released ``state_dict`` loads without remapping. That
    aliasing is why the checkpoint stores ``bn0.*`` and ``mlp.0.*`` as the same
    13-feature BatchNorm twice.
    """
    torch = _require_torch()
    from torch import nn

    class ExpressionDecoderModule(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    return ExpressionDecoderModule(input_dim, list(hidden_dims), max_exp_arg)


def ranking_features(
    ranking: GeneRanking, panel: GenePanel
) -> tuple[np.ndarray, list[int]]:
    """Build the per-gene feature rows for one ranked list.

    Mirrors the model card's ``reconstruct``: up-regulated genes are enumerated
    first and down-regulated genes second, each re-ranked from zero within its
    own group, and both groups see the same ``n_up``/``n_down`` totals.

    Returns the ``(n_named, 12)`` feature block and the gene positions it
    corresponds to. Genes absent from the panel are dropped, exactly as the card
    discards tokens outside the dataset's gene list.
    """
    up = [g for g, s in zip(ranking.genes, ranking.signs) if s > 0]
    down = [g for g, s in zip(ranking.genes, ranking.signs) if s < 0]
    n_up, n_down = float(len(up)), float(len(down))

    task = [0.0] * N_TASKS
    task[MEAN_GLOBAL_TASK_INDEX] = 1.0

    rows: list[list[float]] = []
    positions: list[int] = []
    for is_up, group in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(group):
            idx = panel.maybe_index(gene)
            if idx is None:
                continue
            rows.append([is_up, float(rank), n_up, n_down] + task)
            positions.append(idx)
    if not rows:
        return np.zeros((0, N_BASE_FEATURES + N_TASKS), dtype=np.float32), []
    return np.asarray(rows, dtype=np.float32), positions


@dataclass
class ShippedDecoderConfig:
    input_dim: int
    hidden_dims: tuple[int, ...]

    @classmethod
    def from_json(cls, path: str | Path) -> "ShippedDecoderConfig":
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cls(int(cfg["input_dim"]), tuple(int(h) for h in cfg["hidden_dims"]))


class ShippedExpressionDecoder:
    """The released decoder, wrapped to satisfy the harness decoder protocol.

    ``predict`` returns a **log-fold-change** vector so it is directly
    comparable with the other arms: the decoder's own output is a residual
    relative to the mean-shift baseline, and the baseline is added back here.
    Genes the ranking does not name receive a zero residual and so fall back to
    the mean shift, which is the released pipeline's behaviour and not a
    convenience of ours.
    """

    def __init__(self, module, config: ShippedDecoderConfig, name: str,
                 checkpoint_hash: str, mean_delta: dict[str, float] | None = None):
        self._module = module
        self.config = config
        self.name = name
        self._checkpoint_hash = checkpoint_hash
        self.mean_delta = mean_delta or {}
        self._bound_mean_shift: np.ndarray | None = None

    def bind_mean_shift(self, mean_shift_lfc: np.ndarray) -> "ShippedExpressionDecoder":
        """Fix the baseline this decoder adds its residual back to.

        The mean shift is dataset-wide -- one vector shared by every case -- so
        binding it here lets ``predict`` match the harness decoder protocol
        (``predict(rankings, panel)``) without the caller having to thread the
        baseline through. Returns self for chaining.
        """
        self._bound_mean_shift = np.asarray(mean_shift_lfc, dtype=np.float64)
        return self

    def released_mean_shift(self, panel: GenePanel) -> np.ndarray:
        """The released ``mean_delta_global`` restricted to ``panel``.

        This is the shipped dataset-wide mean shift, not one recomputed from
        the data, so an arm using it is using the same baseline the published
        numbers were produced against. Genes the release does not cover get 0.0
        and are reported by the caller rather than silently imputed.
        """
        return np.array(
            [self.mean_delta.get(g.upper(), 0.0) for g in panel.genes],
            dtype=np.float64,
        )

    def mean_shift_coverage(self, panel: GenePanel) -> float:
        """Fraction of panel genes the released mean shift actually covers."""
        if panel.n_genes == 0:
            return 0.0
        hit = sum(1 for g in panel.genes if g.upper() in self.mean_delta)
        return hit / panel.n_genes

    # -- loading ---------------------------------------------------------
    @classmethod
    def load(cls, directory: str | Path, name: str | None = None) -> "ShippedExpressionDecoder":
        """Load ``decoders/<dataset>/`` as downloaded from the Hub."""
        torch = _require_torch()
        import safetensors.torch

        directory = Path(directory)
        cfg = ShippedDecoderConfig.from_json(directory / "config.json")
        module = build_module(cfg.input_dim, cfg.hidden_dims)
        weights = directory / "model.safetensors"
        module.load_state_dict(safetensors.torch.load_file(str(weights)))
        module.eval()

        mean_delta = {}
        md_path = directory / "mean_delta_global.json"
        if md_path.exists():
            with open(md_path, encoding="utf-8") as fh:
                mean_delta = {k.upper(): float(v) for k, v in json.load(fh).items()}

        return cls(module, cfg, name or f"cellgemma:{directory.name}",
                   hash_file(weights), mean_delta)

    # -- harness decoder protocol -----------------------------------------
    @property
    def info(self) -> DecoderInfo:
        n_params = sum(p.numel() for p in self._module.parameters())
        n_learnable = sum(p.numel() for p in self._module.parameters() if p.requires_grad)
        return DecoderInfo(
            name=self.name,
            architecture=(
                f"shipped-mlp(input_dim={self.config.input_dim}, "
                f"hidden={list(self.config.hidden_dims)})"
            ),
            n_parameters=n_params,
            encoding=RankEncoding(scheme="shipped_per_gene", top_k=None),
            output_parameterization="residual_vs_mean_shift",
            # The released weights, not a rebuild of them: a REFERENCE arm
            # scored with this decoder is scoring the real artifact.
            reimplemented=False,
            training_code_released=False,
            checkpoint_hash=self._checkpoint_hash,
            notes=(
                f"released CellGemma ExpressionDecoder; {n_learnable} learnable "
                "parameters; features carry NO gene identity "
                "([is_up, rank, n_up, n_down] + task one-hot + baseline)"
            ),
        )

    def audit(self) -> SideChannelAudit:
        """The decoder is structurally incapable of a gene-identity side channel.

        With 12 inputs and no gene embedding there is nowhere for per-gene
        information to enter except the baseline expression value, which is the
        same for every arm, so it cannot smuggle perturbation-specific signal.
        """
        return SideChannelAudit(
            decoder_name=self.name,
            inputs_observed=(
                "sign", "rank_within_sign", "n_up", "n_down",
                "task_one_hot", "baseline_expression",
            ),
            allowed_inputs=(
                "sign", "rank_within_sign", "n_up", "n_down",
                "task_one_hot", "baseline_expression",
            ),
            evidence=(
                f"config.json input_dim={self.config.input_dim} "
                f"hidden_dims={list(self.config.hidden_dims)}; checkpoint "
                f"{self._checkpoint_hash[:12]} contains no gene embedding or "
                "gene-indexed table, so gene identity cannot enter the decoder"
            ),
        )

    def predict(self, rankings: Sequence[GeneRanking], panel: GenePanel,
                mean_shift_lfc: Sequence[np.ndarray] | None = None) -> np.ndarray:
        """Decode ranked lists into LFC vectors.

        ``mean_shift_lfc`` supplies the per-case baseline the residual is added
        back to. It is required: without it the returned vector would be a bare
        residual and would silently not be comparable with the other arms.
        """
        torch = _require_torch()
        if mean_shift_lfc is None:
            if self._bound_mean_shift is None:
                raise ValueError(
                    "the shipped decoder predicts a RESIDUAL relative to the "
                    "mean-shift baseline; call bind_mean_shift(...) or pass "
                    "mean_shift_lfc, so the prediction is a log-fold change "
                    "comparable with the other arms"
                )
            mean_shift_lfc = [self._bound_mean_shift] * len(rankings)
        if len(mean_shift_lfc) != len(rankings):
            raise ValueError("mean_shift_lfc must have one vector per ranking")

        out = np.zeros((len(rankings), panel.n_genes), dtype=np.float64)
        baseline_expr = np.asarray(panel.baseline_expression, dtype=np.float32)

        for i, (ranking, shift) in enumerate(zip(rankings, mean_shift_lfc)):
            residual = np.zeros(panel.n_genes, dtype=np.float64)
            features, positions = ranking_features(ranking, panel)
            if len(positions):
                ctrl_vals = baseline_expr[positions]
                with torch.no_grad():
                    deltas = self._module(
                        torch.from_numpy(features),
                        torch.from_numpy(ctrl_vals),
                    )
                residual[positions] = deltas.cpu().numpy().ravel()
            out[i] = np.asarray(shift, dtype=np.float64) + residual
        return out


__all__ = [
    "ShippedExpressionDecoder",
    "ShippedDecoderConfig",
    "build_module",
    "ranking_features",
    "torch_available",
    "N_TASKS",
    "MEAN_GLOBAL_TASK_INDEX",
]
