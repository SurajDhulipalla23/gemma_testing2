"""Content-addressed generation cache.

Sec. 11: generation is the only expensive step, and arms D2 and D4-D10 need no
new generation at all -- they are post-hoc transforms of cached D3 output.  The
cache is therefore the load-bearing component for the project's compute budget,
and it is keyed by prompt hash so that a changed prompt template can never
silently reuse generations rendered from the old one.

Storage is append-only JSONL: cheap to write during a long sweep, safe to
interrupt, and readable without this package.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..types import GeneRanking, Generation

__all__ = ["GenerationCache"]


@dataclass
class GenerationCache:
    """An append-only store of :class:`Generation` keyed by prompt hash."""

    path: Path
    _index: dict[str, Generation] | None = None

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._index = None

    # -- loading --------------------------------------------------------
    def _ensure_loaded(self) -> dict[str, Generation]:
        if self._index is None:
            index: dict[str, Generation] = {}
            if self.path.exists():
                with open(self.path, "r", encoding="utf-8") as fh:
                    for lineno, line in enumerate(fh, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            index[rec["prompt_hash"]] = Generation(
                                case_id=rec["case_id"],
                                prompt_hash=rec["prompt_hash"],
                                ranking=GeneRanking.from_tokens(rec["tokens"]),
                                raw_text=rec.get("raw_text", ""),
                                model_revision=rec.get("model_revision", "unknown"),
                                variant=rec.get("variant", "reference"),
                                truncated=rec.get("truncated", False),
                            )
                        except (json.JSONDecodeError, KeyError, ValueError) as exc:
                            raise ValueError(
                                f"{self.path}:{lineno} is not a valid cache record: {exc}"
                            ) from exc
            self._index = index
        return self._index

    # -- access ---------------------------------------------------------
    def __len__(self) -> int:
        return len(self._ensure_loaded())

    def __contains__(self, prompt_hash: str) -> bool:
        return prompt_hash in self._ensure_loaded()

    def get(self, prompt_hash: str) -> Generation | None:
        return self._ensure_loaded().get(prompt_hash)

    def __iter__(self) -> Iterator[Generation]:
        return iter(self._ensure_loaded().values())

    def by_case(self, variant: str | None = None) -> dict[str, Generation]:
        """Generations keyed by case id, optionally filtered to one variant."""
        out: dict[str, Generation] = {}
        for gen in self:
            if variant is not None and gen.variant != variant:
                continue
            out[gen.case_id] = gen
        return out

    def model_revisions(self) -> set[str]:
        return {g.model_revision for g in self}

    # -- writing --------------------------------------------------------
    def put(self, generation: Generation) -> None:
        index = self._ensure_loaded()
        existing = index.get(generation.prompt_hash)
        if existing is not None:
            if existing.model_revision != generation.model_revision:
                raise ValueError(
                    f"prompt hash {generation.prompt_hash} already cached from model "
                    f"revision {existing.model_revision!r}; refusing to overwrite with "
                    f"{generation.model_revision!r}. Use a separate cache file per revision."
                )
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "case_id": generation.case_id,
            "prompt_hash": generation.prompt_hash,
            "tokens": list(generation.ranking.tokens),
            "raw_text": generation.raw_text,
            "model_revision": generation.model_revision,
            "variant": generation.variant,
            "truncated": generation.truncated,
        }
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        index[generation.prompt_hash] = generation
