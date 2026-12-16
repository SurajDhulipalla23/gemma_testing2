#!/usr/bin/env python3
"""Phase 3 -- the cross-dataset sweep (spec.md Sec. 9).

The four anchors plus the baseline (D1, D2, D3, D6, D7) across every selected
dataset.  **This is the thesis.**  Sec. 1.2's hypothesis -- that the apparent
gap over baseline does not track the LM credit fraction -- is a cross-dataset
claim, so a single dataset cannot make or break it.

Produces the publishable artifact: the credit table, the band-plot rows
(Sec. 10 fig. 1) and the credit-fraction-vs-apparent-gap contrast (fig. 2).

Usage::

    python scripts/run_sweep.py --synthetic            # exercise the pipeline
    python scripts/run_sweep.py --datasets tahoe norman l1000
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cgablate.arms import CREDIT_ANCHORS, get_arm
from cgablate.credit import cross_dataset_contrast, decompose
from cgablate.data import (
    REGISTRY,
    DataNotMaterialised,
    SimulatedLM,
    SyntheticSpec,
    load_dataset,
    make_dataset,
    minimum_viable,
)
from cgablate.decoder import DecoderTrainingConfig, RidgeDecoder, assert_shared_protocol
from cgablate.eval import PearsonDeltaSpec, null_effect_fraction
from cgablate.pipeline import (
    CachingBackend,
    GenerationCache,
    PromptTemplate,
    ReplayBackend,
    SimulatedBackend,
    generate_all,
    render_all,
)
from cgablate.provenance import RunManifest, write_json
from cgablate.reference import fit_reference_models
from cgablate.runner import run_arm


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="default: the Sec. 6 minimum viable scope")
    p.add_argument("--synthetic", action="store_true",
                   help="three synthetic datasets spanning a range of apparent gaps")
    p.add_argument("--data-root", default="artifacts/datasets")
    p.add_argument("--cache-root", default="artifacts/generations")
    p.add_argument("--config", default="configs/decoder_training.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--full-ladder", nargs="*", default=["norman", "tahoe"],
                   help="datasets to run the whole ladder on; anchors only elsewhere")
    p.add_argument("--out", default="artifacts/credit_table/credit_table.json")
    return p.parse_args(argv)


def _synthetic_suite():
    """Three fixtures spanning a range of mean-shift dominance.

    Deliberately shaped so the apparent gap and the credit fraction do *not*
    move together -- the pipeline must be able to produce the paper's own
    hypothesis as an output, or it cannot test it.
    """
    # Residual signal is kept dominant in all three so the floor-ceiling band
    # stays resolvable; what varies is how much of that band the LM uses
    # (``fidelity``) against how large its apparent gap over baseline looks
    # (``mean_shift``). Fidelity rises as the apparent gap shrinks, so the suite
    # produces a negative gap-vs-credit correlation -- the shape Sec. 1.2
    # predicts. The pipeline must be able to emit the paper's own hypothesis as
    # an output, or it cannot be said to test it.
    specs = [
        ("syn_wide_gap", 0.15, 1.6, 0.20),
        ("syn_mid_gap", 0.30, 1.5, 0.55),
        ("syn_narrow_gap", 0.45, 1.4, 0.90),
    ]
    out = []
    for i, (name, ms, res, fidelity) in enumerate(specs):
        ds = make_dataset(
            SyntheticSpec(name=name, n_genes=250, n_perturbations=70,
                          mean_shift_scale=ms, residual_scale=res, seed=20 + i)
        )
        out.append((ds, fidelity))
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    config = DecoderTrainingConfig.from_yaml(args.config)
    spec = PearsonDeltaSpec(definition_id="phase3-sweep-draft")
    template = PromptTemplate()

    if args.synthetic:
        bundles = _synthetic_suite()
    else:
        names = args.datasets or minimum_viable()
        bundles = []
        for name in names:
            try:
                bundles.append((load_dataset(name, args.data_root), None))
            except DataNotMaterialised as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2

    decompositions = []
    per_dataset: dict[str, dict] = {}
    all_records = []

    for dataset, fidelity in bundles:
        cache = GenerationCache(f"{args.cache_root}/{dataset.name}.jsonl")
        if fidelity is not None:
            lm = SimulatedLM(dataset, copy_fraction=0.4, edit_fidelity=fidelity, seed=5)
            backend = CachingBackend(SimulatedBackend(lm, dataset), cache)
        else:
            backend = ReplayBackend(cache)

        prompts = render_all(dataset, template, "reference",
                             warn_unverified=fidelity is None)
        generations = generate_all(backend, prompts)

        train = dataset.split("train")
        reference = RidgeDecoder.fit(
            [generations[c.case_id].ranking for c in train],
            np.stack([c.true_lfc for c in train]),
            dataset.panel,
            encoding=config.encoding,
            alpha=config.alpha,
            name=f"{dataset.decoder_name}:reference",
        )

        arm_names = list(CREDIT_ANCHORS)
        if dataset.name in (args.full_ladder or []):
            arm_names += ["D0", "D4", "D5", "D9", "D10"]
        results = {
            name: run_arm(get_arm(name), dataset, generations=generations,
                          reference_decoder=reference, training_config=config,
                          metric_spec=spec, seeds=args.seeds, n_boot=args.n_boot)
            for name in arm_names
        }
        all_records += [r for res in results.values() for r in res.training_records]

        eval_cases = list(dataset.split("test")) or list(dataset.cases)
        entry = REGISTRY.get(dataset.name)
        shuffles = {k: results[k].per_perturbation for k in ("D4", "D5") if k in results}
        d = decompose(
            dataset.name,
            {a: results[a].per_perturbation for a in CREDIT_ANCHORS},
            metric_definition_id=spec.definition_id,
            floor_by_seed=results["D6"].per_seed or None,
            ceiling_by_seed=results["D7"].per_seed or None,
            apparent_gap=entry.apparent_gap if entry else _measured_gap(results),
            null_effect_fraction=null_effect_fraction(eval_cases),
            n_boot=args.n_boot,
            shuffle_arms=shuffles or None,
        )
        decompositions.append(d)

        refs = fit_reference_models(dataset)
        ref_scores = {}
        for ref_name, model in refs.items():
            preds = model.predict(eval_cases, dataset.panel)
            from cgablate.eval import bootstrap_over_perturbations, pearson_delta

            vals = pearson_delta(
                preds, np.stack([c.true_lfc for c in eval_cases]), spec,
                warn_unverified=False,
            )
            ref_scores[ref_name] = bootstrap_over_perturbations(
                vals, args.n_boot, 0, label=ref_name
            ).to_dict()

        per_dataset[dataset.name] = {
            "arms": {n: r.to_dict() for n, r in results.items()},
            "credit": d.to_dict(),
            "reference_models": ref_scores,
            "in_distribution": entry.in_distribution if entry else True,
        }

    if all_records:
        assert_shared_protocol(all_records)

    contrast = cross_dataset_contrast(decompositions)
    payload = {
        "datasets": per_dataset,
        "band_plot": [d.band_plot_row() for d in decompositions],
        "cross_dataset_contrast": contrast,
    }
    manifest = RunManifest(
        run_kind="phase3_cross_dataset_sweep",
        config={"args": vars(args), "training": config.to_dict(),
                "metric_spec": spec.__dict__},
        metric_definition_id=spec.definition_id,
        seeds={f"seed_{s}": s for s in args.seeds},
    )
    out = write_json(args.out, payload, manifest)

    print(f"\nPhase 3 cross-dataset sweep -> {out}")
    header = f"{'dataset':16s} {'floor':>8s} {'D1':>8s} {'D2':>8s} {'D3':>8s} {'ceiling':>8s} {'credit':>16s}"
    print("\n" + header)
    print("-" * len(header))
    for d in decompositions:
        cf = "undefined" if not np.isfinite(d.credit_fraction.point) else (
            f"{d.credit_fraction.point:+.3f}"
        )
        print(f"{d.dataset:16s} {d.floor.point:+8.4f} {d.d1.point:+8.4f} "
              f"{d.d2.point:+8.4f} {d.d3.point:+8.4f} {d.ceiling.point:+8.4f} {cf:>16s}")

    print("\nCentral hypothesis (Sec. 1.2): the apparent gap does not track the "
          "LM credit fraction.")
    print(f"  correlation across {contrast['n_datasets']} datasets: "
          f"{contrast['correlation']:+.3f}")
    if contrast["excluded"]:
        print(f"  excluded (degenerate band): {contrast['excluded']}")
    if contrast["underpowered"]:
        print("  UNDERPOWERED: with fewer than three usable datasets this correlation "
              "is a sketch, not evidence. Sec. 6's minimum viable scope is three.")

    for d in decompositions:
        lines = d.interpretation()
        if lines:
            print(f"\n{d.dataset}:")
            for line in lines:
                print(f"  >> {line}")
    return 0


def _measured_gap(results) -> float:
    return float(np.nanmean(results["D3"].per_perturbation)
                 - np.nanmean(results["D1"].per_perturbation))


if __name__ == "__main__":
    raise SystemExit(main())
