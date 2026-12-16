"""Torch MLP decoder -- the reimplementation path.

If the shipped decoder's training code is not released (Phase 0 question), a
faithful reimplementation is required, and Sec. 13 is explicit that it must
reproduce shipped-decoder performance before any ``[retrain]`` arm is trusted.
This module is that reimplementation's home.

``torch`` is imported lazily so the rest of the harness -- and the whole test
suite -- runs without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..types import GenePanel, GeneRanking
from .base import DecoderInfo
from .encoding import RankEncoding, encode_many

__all__ = ["MLPDecoder", "torch_available"]


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "MLPDecoder needs `torch`. Install the torch extra: pip install -e '.[torch]'. "
            "The closed-form RidgeDecoder needs no extra dependencies and is "
            "sufficient for validating the harness."
        ) from exc
    return torch, nn


def _build_module(n_features: int, n_genes: int, hidden_sizes, activation: str, dropout: float):
    torch, nn = _require_torch()
    acts = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}
    if activation not in acts:
        raise ValueError(f"activation must be one of {sorted(acts)}, got {activation!r}")
    layers: list = []
    prev = n_features
    for width in hidden_sizes:
        layers.append(nn.Linear(prev, width))
        layers.append(acts[activation]())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = width
    layers.append(nn.Linear(prev, n_genes))
    return nn.Sequential(*layers)


def _init_weights(module, scheme: str, generator) -> None:
    torch, nn = _require_torch()
    for layer in module.modules():
        if not isinstance(layer, nn.Linear):
            continue
        if scheme == "xavier_uniform":
            bound = float(np.sqrt(6.0 / (layer.in_features + layer.out_features)))
            with torch.no_grad():
                layer.weight.uniform_(-bound, bound, generator=generator)
        elif scheme == "kaiming_normal":
            std = float(np.sqrt(2.0 / layer.in_features))
            with torch.no_grad():
                layer.weight.normal_(0.0, std, generator=generator)
        else:
            raise ValueError(f"unknown init scheme {scheme!r}")
        with torch.no_grad():
            layer.bias.zero_()


@dataclass
class MLPDecoder:
    """Small MLP: encoded rank list -> log-fold-change vector."""

    module: object
    encoding: RankEncoding
    n_genes: int
    name: str = "mlp"
    notes: str = ""

    def __post_init__(self) -> None:
        n_params = int(sum(p.numel() for p in self.module.parameters()))  # type: ignore[attr-defined]
        arch = " -> ".join(
            str(getattr(m, "out_features"))
            for m in self.module.modules()  # type: ignore[attr-defined]
            if hasattr(m, "out_features")
        )
        self.info = DecoderInfo(
            name=self.name,
            architecture=f"mlp({arch})",
            n_parameters=n_params,
            encoding=self.encoding,
            n_genes=self.n_genes,
            reimplemented=True,
            notes=self.notes,
        )

    def predict(self, rankings: Sequence[GeneRanking], panel: GenePanel) -> np.ndarray:
        torch, _ = _require_torch()
        rankings = list(rankings)
        if not rankings:
            return np.zeros((0, self.n_genes), dtype=float)
        X = encode_many(rankings, panel, self.encoding)
        self.module.eval()  # type: ignore[attr-defined]
        with torch.inference_mode():
            out = self.module(torch.as_tensor(X, dtype=torch.float32))  # type: ignore[operator]
        return out.detach().cpu().numpy().astype(float)

    def save(self, path: str | Path) -> Path:
        torch, _ = _require_torch()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.module.state_dict(),  # type: ignore[attr-defined]
                "encoding": self.encoding.__dict__,
                "n_genes": self.n_genes,
                "name": self.name,
                "notes": self.notes,
            },
            out,
        )
        return out
