#!/usr/bin/env python3
"""Phase 0 -- the reproduction gate (spec.md Sec. 9).

Reproduce at least two model-card Pearson delta values, on different datasets,
to a stated tolerance.  Until this passes, no arm is trustworthy, because every
arm is reported in this metric: Sec. 13 calls a metric definition mismatch the
project's most dangerous silent failure.

The gate is deliberately hard to pass by accident:

* It requires >= 2 datasets, so matching one number by luck is not enough.
* It refuses to run on the synthetic fixture -- there is nothing to reproduce.
* It writes ``metric_verified: false`` unless every target is within tolerance,
  and that flag is what the rest of the harness reads before reporting numbers
  as comparable to published values.

Usage::

    python scripts/reproduce_modelcard.py --datasets norman l1000 --tolerance 0.01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from cgablate.data import REGISTRY, DataNotMaterialised, load_dataset
from cgablate.decoder import RidgeDecoder
from cgablate.eval import PearsonDeltaSpec, bootstrap_over_perturbations, pearson_delta
from cgablate.pipeline import GenerationCache, PromptTemplate, ReplayBackend, render_all
from cgablate.provenance import RunManifest, write_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["norman", "l1000"],
                   help="at least two, on different assays where possible")
    p.add_argument("--tolerance", type=float, default=0.01,
                   help="absolute tolerance against the model-card value")
    p.add_argument("--data-root", default="artifacts/datasets")
    p.add_argument("--cache-root", default="artifacts/generations")
    p.add_argument("--decoder-root", default="artifacts/decoders/shipped")
    p.add_argument("--out", default="artifacts/credit_table/phase0_reproduction.json")
    p.add_argument("--gene-set", default="all", help="see PearsonDeltaSpec")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--normalization", default="none")
    p.add_argument("--delta-definition", default="lfc")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if len(args.datasets) < 2:
        print("ERROR: the gate requires at least two datasets (spec.md Phase 0).",
              file=sys.stderr)
        return 2

    spec = PearsonDeltaSpec(
        gene_set=args.gene_set,
        k=args.k,
        normalization=args.normalization,
        delta_definition=args.delta_definition,
        definition_id=f"phase0-{args.gene_set}-k{args.k}-{args.normalization}",
        tolerance=args.tolerance,
    )

    results: dict[str, dict] = {}
    blockers: list[str] = []

    for name in args.datasets:
        entry = REGISTRY.get(name)
        if entry is None:
            blockers.append(f"{name}: not in the dataset registry")
            continue
        if entry.reported_full is None:
            blockers.append(f"{name}: no model-card value recorded to compare against")
            continue
        try:
            dataset = load_dataset(name, args.data_root)
        except DataNotMaterialised as exc:
            blockers.append(f"{name}: {exc}")
            continue

        cache_path = Path(args.cache_root) / f"{name}.jsonl"
        if not cache_path.exists():
            blockers.append(
                f"{name}: no cached generations at {cache_path}. Run the reference "
                "prompts through the frozen LM first."
            )
            continue
        cache = GenerationCache(cache_path)
        backend = ReplayBackend(cache)

        decoder_path = Path(args.decoder_root) / f"{name}.npz"
        if not decoder_path.exists():
            blockers.append(
                f"{name}: no shipped decoder at {decoder_path}. Phase 0 must load the "
                "released decoder, not a reimplementation -- a reimplementation has to "
                "be validated against this number, so it cannot produce it."
            )
            continue
        decoder = RidgeDecoder.load(decoder_path)

        cases = list(dataset.split("test")) or list(dataset.cases)
        prompts = render_all(
            dataset, PromptTemplate(), "reference", cases=tuple(cases), warn_unverified=True
        )
        rankings = [backend.generate(p).ranking for p in prompts]
        preds = decoder.predict(rankings, dataset.panel)
        values = pearson_delta(
            preds, np.stack([c.true_lfc for c in cases]), spec, warn_unverified=False
        )
        est = bootstrap_over_perturbations(values, seed=0, label=name)
        delta = abs(est.point - entry.reported_full)
        results[name] = {
            "reported": entry.reported_full,
            "measured": est.point,
            "abs_difference": delta,
            "within_tolerance": bool(delta <= args.tolerance),
            "interval": [est.lo, est.hi],
            "n_perturbations": est.n,
            "n_undefined": est.n_nan,
            "model_revisions": sorted(cache.model_revisions()),
        }

    passed = (
        not blockers
        and len(results) >= 2
        and all(r["within_tolerance"] for r in results.values())
    )

    manifest = RunManifest(
        run_kind="phase0_reproduction",
        config={"args": vars(args), "metric_spec": spec.__dict__},
        metric_definition_id=spec.definition_id,
        extra={"metric_verified": passed},
    )
    out = write_json(args.out, {"results": results, "blockers": blockers,
                                "gate_passed": passed}, manifest)

    print(f"\nPhase 0 reproduction gate -> {out}")
    for name, r in results.items():
        flag = "OK " if r["within_tolerance"] else "OFF"
        print(f"  [{flag}] {name}: measured {r['measured']:+.4f} vs reported "
              f"{r['reported']:+.4f} (|d| = {r['abs_difference']:.4f})")
    for b in blockers:
        print(f"  [BLOCKED] {b}")

    if passed:
        print(
            "\nGATE PASSED. Set verified_against_model_card=True on the PearsonDeltaSpec "
            f"with definition_id {spec.definition_id!r} and record it in the "
            "preregistration before running any arm."
        )
        return 0

    print(
        "\nGATE NOT PASSED. Do not build ablation arms on an unverified pipeline "
        "(spec.md Phase 0). Every arm is reported in this metric, so a mismatch here "
        "invalidates all of them at once.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
