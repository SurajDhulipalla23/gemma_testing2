"""The decoder interface and its characterisation record.

Phase 1 exists to fill in :class:`DecoderInfo`.  A decoder whose parameter
count, input encoding and output parameterisation are unknown cannot support a
floor/ceiling claim, because you cannot say what it was capable of expressing.

:class:`SideChannelAudit` encodes the Phase 0 gate from Sec. 1.3: if the
decoder sees anything beyond the ranked gene list -- perturbation ID, cell
metadata, raw counts -- then the Sec. 4 design is invalid as written and must
be revised before any arm is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from ..types import GenePanel, GeneRanking
from .encoding import RankEncoding

__all__ = ["DecoderInfo", "SideChannelAudit", "ExpressionDecoder", "ZeroDecoder"]


@dataclass
class DecoderInfo:
    """Everything Phase 1 is required to record about a decoder."""

    name: str
    architecture: str
    n_parameters: int
    encoding: RankEncoding
    output_parameterization: str = "log_fold_change"
    n_genes: int = 0
    training_code_released: bool | None = None
    reimplemented: bool = False
    checkpoint_hash: str = "none"
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "architecture": self.architecture,
            "n_parameters": self.n_parameters,
            "encoding": self.encoding.__dict__,
            "output_parameterization": self.output_parameterization,
            "n_genes": self.n_genes,
            "training_code_released": self.training_code_released,
            "reimplemented": self.reimplemented,
            "checkpoint_hash": self.checkpoint_hash,
            "notes": self.notes,
        }


@dataclass
class SideChannelAudit:
    """Result of the Phase 0 check that the decoder sees only the rank list."""

    decoder_name: str
    inputs_observed: list[str] = field(default_factory=list)
    allowed_inputs: tuple[str, ...] = ("ranked_gene_list",)
    evidence: str = ""

    @property
    def side_channels(self) -> list[str]:
        return [i for i in self.inputs_observed if i not in self.allowed_inputs]

    @property
    def clean(self) -> bool:
        return not self.side_channels

    def require_clean(self) -> None:
        if not self.clean:
            raise RuntimeError(
                f"decoder {self.decoder_name!r} has side channels beyond the rank list: "
                f"{self.side_channels}. Section 4's ablation design assumes the ranked "
                "gene list is the entire interface; revise the design before building "
                "arms (spec.md Sec. 1.3, Phase 0 gate)."
            )


@runtime_checkable
class ExpressionDecoder(Protocol):
    """Maps ranked gene lists to continuous expression / log-fold-change."""

    info: DecoderInfo

    def predict(self, rankings: Sequence[GeneRanking], panel: GenePanel) -> np.ndarray:
        """Return an ``(n_cases, n_genes)`` log-fold-change matrix."""
        ...


class ZeroDecoder:
    """Predicts no change.  Backs arm D0, the absolute floor."""

    def __init__(self, n_genes: int = 0) -> None:
        self.info = DecoderInfo(
            name="zero",
            architecture="constant-zero",
            n_parameters=0,
            encoding=RankEncoding(),
            n_genes=n_genes,
            notes="arm D0: predict no change",
        )

    def predict(self, rankings: Sequence[GeneRanking], panel: GenePanel) -> np.ndarray:
        return np.zeros((len(rankings), panel.n_genes), dtype=float)
