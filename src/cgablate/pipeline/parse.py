"""Parsing raw LM text into a :class:`GeneRanking`.

Parsing is a measurement, not plumbing.  If 20% of a dataset's generations fail
to parse, or if restricting to the panel silently drops half the list, that is
a result about the system -- so :func:`parse_generation` returns a report
alongside the ranking rather than swallowing the losses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..types import GeneRanking, GenePanel

__all__ = ["ParseReport", "parse_ranking", "parse_generation"]

# Gene symbols may contain '.', '-', '_' and ':' internally (HLA-DRB1, MARCH1.1)
# but never as the final character, so trailing sentence punctuation is not
# absorbed into the symbol.
TOKEN_RE = re.compile(r"(?<![\w])([+-])\s*([A-Za-z0-9](?:[A-Za-z0-9._:-]*[A-Za-z0-9])?)")


@dataclass
class ParseReport:
    """What the parser had to discard, per generation."""

    n_tokens_found: int = 0
    n_kept: int = 0
    n_duplicates: int = 0
    n_off_panel: int = 0
    off_panel_examples: list[str] = field(default_factory=list)
    unparsed_tail: str = ""

    @property
    def ok(self) -> bool:
        return self.n_kept > 0

    @property
    def off_panel_fraction(self) -> float:
        return self.n_off_panel / self.n_tokens_found if self.n_tokens_found else 0.0

    def merge(self, other: "ParseReport") -> "ParseReport":
        return ParseReport(
            n_tokens_found=self.n_tokens_found + other.n_tokens_found,
            n_kept=self.n_kept + other.n_kept,
            n_duplicates=self.n_duplicates + other.n_duplicates,
            n_off_panel=self.n_off_panel + other.n_off_panel,
            off_panel_examples=(self.off_panel_examples + other.off_panel_examples)[:20],
        )


def parse_ranking(
    text: str,
    panel: GenePanel | None = None,
    max_length: int | None = None,
    uppercase: bool = True,
) -> tuple[GeneRanking, ParseReport]:
    """Extract ``+GENE`` / ``-GENE`` tokens in order of appearance.

    The first occurrence of a gene wins; later repeats are dropped and counted,
    because a ranking is an ordering and a repeated gene has no defined rank.
    Conflicting repeats (``+A`` then ``-A``) are likewise resolved to the first.
    """
    report = ParseReport()
    genes: list[str] = []
    signs: list[int] = []
    seen: set[str] = set()

    for match in TOKEN_RE.finditer(text):
        report.n_tokens_found += 1
        sign = 1 if match.group(1) == "+" else -1
        gene = match.group(2)
        if uppercase:
            gene = gene.upper()
        if gene in seen:
            report.n_duplicates += 1
            continue
        if panel is not None and panel.maybe_index(gene) is None:
            report.n_off_panel += 1
            if len(report.off_panel_examples) < 20:
                report.off_panel_examples.append(gene)
            continue
        seen.add(gene)
        genes.append(gene)
        signs.append(sign)
        if max_length is not None and len(genes) >= max_length:
            break

    report.n_kept = len(genes)
    return GeneRanking(genes=tuple(genes), signs=tuple(signs)), report


def parse_generation(
    raw_text: str,
    panel: GenePanel | None = None,
    max_length: int | None = None,
) -> tuple[GeneRanking, ParseReport]:
    """Alias with the argument order used by the serving layer."""
    return parse_ranking(raw_text, panel=panel, max_length=max_length)
