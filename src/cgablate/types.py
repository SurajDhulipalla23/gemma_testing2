"""Core data model for the credit-decomposition harness.

The central object is :class:`GeneRanking` -- the discrete LM-to-decoder
interface described in spec.md Sec. 1.3.  Every decoder-side arm in Sec. 4 is a
pure function from a :class:`PerturbationCase` (plus, optionally, a cached
:class:`Generation`) to a ``GeneRanking`` or to ``None`` (meaning "this arm
bypasses the decoder and reports a continuous vector directly").

Arrays live in dataclasses declared ``eq=False`` so that equality never
silently triggers numpy's ambiguous-truth error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "GeneRanking",
    "GenePanel",
    "PerturbationCase",
    "Dataset",
    "Prompt",
    "Generation",
    "Prediction",
    "parse_signed_tokens",
]


def parse_signed_tokens(tokens: Iterable[str]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Split ``['+GENE', '-GENE']`` tokens into gene names and signs.

    Unsigned tokens are rejected rather than silently coerced: a ranking whose
    sign partition is guessed would quietly corrupt arms D4/D5/D9, which are
    defined entirely in terms of that partition.
    """
    genes: list[str] = []
    signs: list[int] = []
    for raw in tokens:
        token = raw.strip()
        if not token:
            continue
        if token[0] == "+":
            signs.append(1)
        elif token[0] == "-":
            signs.append(-1)
        else:
            raise ValueError(
                f"unsigned token {token!r}: rank-list tokens must start with '+' or '-'"
            )
        gene = token[1:].strip()
        if not gene:
            raise ValueError(f"token {token!r} carries a sign but no gene name")
        genes.append(gene)
    return tuple(genes), tuple(signs)


@dataclass(frozen=True)
class GeneRanking:
    """An ordered, signed gene list: the whole LM-to-decoder interface.

    ``genes[0]`` is the most salient gene.  ``signs[i]`` is ``+1`` for a gene the
    model calls up-regulated and ``-1`` for down-regulated.
    """

    genes: tuple[str, ...]
    signs: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.genes) != len(self.signs):
            raise ValueError(
                f"genes/signs length mismatch: {len(self.genes)} vs {len(self.signs)}"
            )
        bad = {s for s in self.signs} - {1, -1}
        if bad:
            raise ValueError(f"signs must be +1/-1, got {sorted(bad)}")
        if len(set(self.genes)) != len(self.genes):
            dupes = sorted({g for g in self.genes if self.genes.count(g) > 1})
            raise ValueError(f"duplicate genes in ranking: {dupes}")

    # -- construction ---------------------------------------------------
    @classmethod
    def from_tokens(cls, tokens: Iterable[str]) -> "GeneRanking":
        genes, signs = parse_signed_tokens(tokens)
        return cls(genes=genes, signs=signs)

    @classmethod
    def from_text(cls, text: str) -> "GeneRanking":
        """Parse whitespace/comma separated ``+GENE`` / ``-GENE`` tokens."""
        cleaned = text.replace(",", " ").replace("\n", " ")
        return cls.from_tokens(cleaned.split())

    @classmethod
    def empty(cls) -> "GeneRanking":
        return cls(genes=(), signs=())

    @classmethod
    def from_lfc(
        cls,
        lfc: np.ndarray,
        panel: "GenePanel",
        k: int | None = None,
        min_abs: float = 0.0,
    ) -> "GeneRanking":
        """Rank genes by ``|lfc|`` descending, keeping the sign of the effect.

        This is how the ground-truth ranking for the oracle arm (D7) and the
        top-k DE metrics are derived from a continuous truth vector.
        """
        if lfc.shape[0] != panel.n_genes:
            raise ValueError(f"lfc has {lfc.shape[0]} entries, panel has {panel.n_genes}")
        order = np.argsort(-np.abs(lfc), kind="stable")
        if min_abs > 0.0:
            order = order[np.abs(lfc[order]) >= min_abs]
        if k is not None:
            order = order[:k]
        genes = tuple(panel.genes[i] for i in order)
        signs = tuple(1 if lfc[i] >= 0 else -1 for i in order)
        return cls(genes=genes, signs=signs)

    # -- views ----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.genes)

    def truncate_at(self, k: int) -> "GeneRanking":
        """The list as it would be had generation stopped after ``k`` genes.

        A cap only binds on lists longer than itself, so a shorter list is
        returned unchanged rather than padded. This is the counterfactual the
        8,192-token cap actually imposes: 48 of 130 held-out generations ran
        into it, and ``n_up``/``n_down`` reach the decoder, so where generation
        stopped is itself a decoder input. Sweeping ``k`` turns that confound
        into a measured dose-response instead of a standing caveat.
        """
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        if k >= len(self.genes):
            return self
        return GeneRanking(genes=self.genes[:k], signs=self.signs[:k])

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(
            f"{'+' if s > 0 else '-'}{g}" for g, s in zip(self.genes, self.signs)
        )

    def to_text(self) -> str:
        return " ".join(self.tokens)

    def up(self) -> tuple[str, ...]:
        return tuple(g for g, s in zip(self.genes, self.signs) if s > 0)

    def down(self) -> tuple[str, ...]:
        return tuple(g for g, s in zip(self.genes, self.signs) if s < 0)

    @property
    def sign_counts(self) -> tuple[int, int]:
        """``(n_up, n_down)`` -- the only information arm D9 is allowed to keep."""
        n_up = sum(1 for s in self.signs if s > 0)
        return n_up, len(self.signs) - n_up

    def truncate(self, k: int) -> "GeneRanking":
        return GeneRanking(genes=self.genes[:k], signs=self.signs[:k])

    def sign_of(self) -> Mapping[str, int]:
        return dict(zip(self.genes, self.signs))

    def rank_of(self) -> Mapping[str, int]:
        return {g: i for i, g in enumerate(self.genes)}

    def restrict_to(self, allowed: Iterable[str]) -> "GeneRanking":
        """Drop genes outside the dataset panel, preserving order."""
        keep = set(allowed)
        pairs = [(g, s) for g, s in zip(self.genes, self.signs) if g in keep]
        return GeneRanking(
            genes=tuple(g for g, _ in pairs), signs=tuple(s for _, s in pairs)
        )

    def signed_lfc_proxy(self, panel: "GenePanel", decay: float = 1.0) -> np.ndarray:
        """A crude signed, rank-decayed vector -- used only for diagnostics.

        Never use this as a prediction; predictions come from a decoder.
        """
        out = np.zeros(panel.n_genes, dtype=float)
        for rank, (gene, sign) in enumerate(zip(self.genes, self.signs)):
            idx = panel.maybe_index(gene)
            if idx is not None:
                out[idx] = sign / (1.0 + decay * rank)
        return out


@dataclass(frozen=True, eq=False)
class GenePanel:
    """A dataset's gene vocabulary plus the baseline statistics nulls need.

    ``baseline_expression`` and ``detection_rate`` are what Sec. 4.1 requires for
    expression-matched shuffles: D5 must replace a gene with one of comparable
    abundance *and* comparable detection, or the null is not null.
    """

    genes: tuple[str, ...]
    baseline_expression: np.ndarray
    detection_rate: np.ndarray
    _index: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        n = len(self.genes)
        for name, arr in (
            ("baseline_expression", self.baseline_expression),
            ("detection_rate", self.detection_rate),
        ):
            if arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
        if len(set(self.genes)) != n:
            raise ValueError("panel gene names must be unique")
        object.__setattr__(self, "_index", {g: i for i, g in enumerate(self.genes)})

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    def index(self, gene: str) -> int:
        return self._index[gene]

    def maybe_index(self, gene: str) -> int | None:
        return self._index.get(gene)

    def indices(self, genes: Sequence[str]) -> np.ndarray:
        return np.array([self._index[g] for g in genes], dtype=int)

    def expression_deciles(self, n_bins: int = 10) -> np.ndarray:
        """Bin genes by baseline expression rank (equal-count bins)."""
        return _rank_bins(self.baseline_expression, n_bins)

    def detection_deciles(self, n_bins: int = 10) -> np.ndarray:
        return _rank_bins(self.detection_rate, n_bins)


def _rank_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-count binning by rank; ties broken stably so bins are reproducible."""
    n = values.shape[0]
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    order = np.argsort(values, kind="stable")
    bins = np.empty(n, dtype=int)
    # np.array_split handles the non-divisible case without dropping genes.
    for b, chunk in enumerate(np.array_split(order, min(n_bins, n))):
        bins[chunk] = b
    return bins


@dataclass(frozen=True, eq=False)
class PerturbationCase:
    """One scored unit: a perturbation in a cell context, with its truth.

    Bootstrapping resamples *these*, never cells (spec.md Sec. 7.3).
    """

    dataset: str
    perturbation: str
    cell_context: str
    split: str
    source_ranking: tuple[str, ...]
    mean_shift: GeneRanking
    mean_shift_lfc: np.ndarray
    true_lfc: np.ndarray
    perturbation_description: str = ""
    seen_in_training: bool = True

    @property
    def case_id(self) -> str:
        return f"{self.dataset}/{self.cell_context}/{self.perturbation}"

    def true_ranking(self, panel: GenePanel, k: int | None = None) -> GeneRanking:
        return GeneRanking.from_lfc(self.true_lfc, panel, k=k)

    def true_residual(self) -> np.ndarray:
        """Truth with the supplied baseline removed.

        This is the target the LM's *edit* should match (Sec. 3, edit accuracy):
        the baseline was handed to the model for free, so only the departure
        from it is the model's own contribution.
        """
        return self.true_lfc - self.mean_shift_lfc

    def effect_size(self) -> float:
        """L2 norm of the true effect; used to flag near-null perturbations."""
        return float(np.linalg.norm(self.true_lfc))


@dataclass(frozen=True, eq=False)
class Dataset:
    """A dataset plus the decoder it ships with.

    ``assay`` exists to enforce spec.md Sec. 2: decoders do not transfer across
    assays with different normalization or sequencing technology.
    """

    name: str
    panel: GenePanel
    cases: tuple[PerturbationCase, ...]
    decoder_name: str
    assay: str
    apparent_gap: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        wrong = [c.case_id for c in self.cases if c.dataset != self.name]
        if wrong:
            raise ValueError(f"cases from another dataset: {wrong[:3]}")

    def split(self, name: str) -> tuple[PerturbationCase, ...]:
        return tuple(c for c in self.cases if c.split == name)

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(c.case_id for c in self.cases)

    def case(self, case_id: str) -> PerturbationCase:
        for c in self.cases:
            if c.case_id == case_id:
                return c
        raise KeyError(case_id)


@dataclass(frozen=True)
class Prompt:
    """A rendered prompt plus the hash that keys the generation cache."""

    case_id: str
    text: str
    prompt_hash: str
    variant: str = "reference"


@dataclass(frozen=True)
class Generation:
    """A cached LM output.  Provenance travels with it (Sec. 12 conventions)."""

    case_id: str
    prompt_hash: str
    ranking: GeneRanking
    raw_text: str = ""
    model_revision: str = "unknown"
    variant: str = "reference"
    truncated: bool = False


@dataclass(frozen=True, eq=False)
class Prediction:
    """A decoder's continuous output for one case."""

    case_id: str
    lfc: np.ndarray
    arm: str = ""
