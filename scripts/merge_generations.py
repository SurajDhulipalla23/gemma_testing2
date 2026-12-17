#!/usr/bin/env python
"""Merge generation caches into one, keyed by prompt hash.

A cache entry is reusable only if it was produced by the same model revision
AND the same decoding fingerprint AND for a prompt the current dataset build
still renders -- so this merges on ``prompt_hash``, never on ``case_id``. A
case id survives a change of prompt template, preprocessing or perturbation
field; a prompt hash does not, which is the whole point of keying on it.

Records whose prompt is not among the current split's prompts are dropped with
a message rather than silently carried forward, and a mix of model revisions is
refused outright: a cache that spans two decoding fingerprints is not one pass.

    python scripts/merge_generations.py out.jsonl in_a.jsonl in_b.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cgablate.data.loader import load_npz           # noqa: E402
from cgablate.pipeline.perturbation import (        # noqa: E402
    CANDIDATE_FIELDS, GENETIC_FIELD, load_kg_sentences, with_kg_descriptions,
)
from cgablate.pipeline.prompt import render         # noqa: E402


class MixedRevisions(ValueError):
    """Raised when the inputs span more than one model revision."""


def current_prompt_hashes(dataset_path: str, model_dir: str, split: str,
                          field: str) -> dict[str, str]:
    """Map prompt hash -> perturbation for every case in ``split``."""
    dataset = load_npz(dataset_path)
    kg = load_kg_sentences(Path(model_dir) / "kg_sentences.json")
    dataset, _ = with_kg_descriptions(dataset, kg, field=field, skip_missing=True)
    cases = dataset.cases if split == "all" else dataset.split(split)
    return {render(c, dataset, warn_unverified=False).prompt_hash: c.perturbation
            for c in cases}


def merge(inputs: list[Path], want: dict[str, str]) -> tuple[list[dict], dict]:
    """Return the deduplicated reusable records and a per-input report."""
    merged: list[dict] = []
    seen: set[str] = set()
    revisions: set[str] = set()
    report: dict = {"inputs": [], "stale": [], "duplicate": []}
    for path in inputs:
        kept = 0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            revisions.add(rec["model_revision"])
            h = rec["prompt_hash"]
            if h in seen:
                report["duplicate"].append(rec["case_id"])
                continue
            if h not in want:
                report["stale"].append(rec["case_id"])
                continue
            seen.add(h)
            merged.append(rec)
            kept += 1
        report["inputs"].append({"path": str(path), "kept": kept})
    if len(revisions) > 1:
        raise MixedRevisions(
            "inputs span more than one model revision, so they are not one "
            f"pass: {sorted(revisions)}")
    report["model_revision"] = next(iter(revisions), None)
    return merged, report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="cache to write")
    ap.add_argument("inputs", nargs="+", help="caches to merge, in priority order")
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--split", default="test", choices=["train", "test", "all"])
    ap.add_argument("--field", default=GENETIC_FIELD, choices=list(CANDIDATE_FIELDS))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    want = current_prompt_hashes(args.dataset, args.model_dir, args.split, args.field)
    print(f"current prompts in split {args.split!r}: {len(want)}")

    merged, report = merge([Path(p) for p in args.inputs], want)
    for entry in report["inputs"]:
        print(f"  {entry['path']}: +{entry['kept']}")
    if report["duplicate"]:
        print(f"  {len(report['duplicate'])} duplicate prompt(s) dropped: "
              f"{sorted(set(report['duplicate']))}")
    if report["stale"]:
        print(f"  {len(report['stale'])} record(s) dropped as no longer a current "
              f"prompt: {sorted(set(report['stale']))}")
    print(f"revision  : {report['model_revision']}")
    print(f"merged    : {len(merged)} reusable of {len(want)} cases "
          f"({len(want) - len(merged)} still to generate)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for rec in merged:
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
