"""Provenance stamping.

Sec. 12 convention: *every* output carries the config hash, model revision,
decoder checkpoint hash, and git SHA, and records its seeds.  An unstamped
result cannot be reproduced and is therefore not a result.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

__all__ = [
    "stable_hash",
    "hash_obj",
    "hash_file",
    "git_sha",
    "git_dirty",
    "RunManifest",
    "write_json",
]


def _canonical(obj: Any) -> Any:
    """Convert to a JSON-canonical form so hashes are order- and type-stable."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _canonical(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _canonical(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, np.ndarray):
        # Round-trip through bytes so float formatting cannot drift.
        return {"__ndarray__": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest(),
                "shape": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(_canonical(v) for v in obj)
    return str(obj)


def stable_hash(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def hash_obj(obj: Any, n: int = 16) -> str:
    """Hash any config-like object deterministically."""
    payload = json.dumps(_canonical(obj), sort_keys=True, separators=(",", ":"))
    return stable_hash(payload, n)


def hash_file(path: str | Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _git(args: list[str], repo: Path | None = None) -> str | None:
    root = Path(repo) if repo else Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def git_sha(repo: Path | None = None) -> str:
    return _git(["rev-parse", "HEAD"], repo) or "unknown"


def git_dirty(repo: Path | None = None) -> bool:
    status = _git(["status", "--porcelain"], repo)
    return bool(status) if status is not None else False


@dataclass
class RunManifest:
    """The provenance block stamped onto every artifact this harness writes."""

    run_kind: str
    config_hash: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    model_revision: str = "unknown"
    decoder_checkpoint_hash: str = "none"
    metric_definition_id: str = "unverified"
    seeds: dict[str, int] = field(default_factory=dict)
    git_sha: str = field(default_factory=git_sha)
    git_dirty: bool = field(default_factory=git_dirty)
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)
    numpy: str = field(default_factory=lambda: np.__version__)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config_hash and self.config:
            self.config_hash = hash_obj(self.config)

    def to_dict(self) -> dict[str, Any]:
        return _canonical(asdict(self))

    def stamp(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Attach this manifest to a result payload."""
        return {"provenance": self.to_dict(), **dict(payload)}


def write_json(path: str | Path, payload: Any, manifest: RunManifest | None = None) -> Path:
    """Write a result, creating parents, with provenance attached."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = _canonical(payload)
    if manifest is not None:
        body = manifest.stamp(body if isinstance(body, dict) else {"result": body})
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(body, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, out)
    return out
