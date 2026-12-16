#!/usr/bin/env python3
"""Phase 2 -- the pilot (spec.md Sec. 9).

One dataset, the full ladder, a limited perturbation sample.  Four jobs:

1. Compute copy rate / edit magnitude / edit accuracy (Sec. 3).  This runs
   *first* because it is one forward pass per case and may reshape the study.
2. Run the whole decoder-side ladder and the credit decomposition.
3. Run the P5 format control and pivot per Sec. 5 if it fires.
4. Produce variance estimates and a power check before committing to Phase 3.

Runs end to end on the synthetic fixture by default, so the pipeline is
exercisable with no weights, no GPU and no data::

    python scripts/run_pilot.py --synthetic
    python scripts/run_pilot.py --dataset norman --max-perturbations 100
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cgablate.arms import ARMS, CREDIT_ANCHORS, get_arm, truncation_arms
from cgablate.credit import decompose
from cgablate.data import (
    REGISTRY,
    DataNotMaterialised,
    SimulatedLM,
    SyntheticSpec,
    load_dataset,
    make_dataset,
)
from cgablate.decoder import DecoderTrainingConfig, RidgeDecoder
from cgablate.eval import (
    PearsonDeltaSpec,
    decoded_edit_accuracy,
    edit_profiles,
    null_effect_fraction,
    paired_difference,
    power_check,
)
from cgablate.eval.bootstrap import bootstrap_pvalue, holm_correct
from cgablate.pipeline import (
    CachingBackend,
    GenerationCache,
    PromptTemplate,
    SimulatedBackend,
    generate_all,
    render_all,
)
from cgablate.provenance import RunManifest, write_json
from cgablate.runner import run_arm


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="norman")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-root", default="artifacts/datasets")
    p.add_argument("--cache-root", default="artifacts/generations")
    p.add_argument("--config", default="configs/decoder_training.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--max-perturbations", type=int, default=None)
    p.add_argument("--target-effect", type=float, default=0.05,
                   help="effect size for the Phase 3 power check")
    p.add_argument("--out", default="artifacts/credit_table/phase2_pilot.json")
    # The simulated LM's dials; ignored unless --synthetic.
    p.add_argument("--copy-fraction", type=float, default=0.4)
    p.add_argument("--edit-fidelity", type=float, default=0.7)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.synthetic:
        dataset = make_dataset(
            SyntheticSpec(name="synthetic", n_genes=300, n_perturbations=80,
                          mean_shift_scale=0.2, residual_scale=1.5, seed=11)
        )
    else:
        try:
            dataset = load_dataset(args.dataset, args.data_root)
        except DataNotMaterialised as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    config = DecoderTrainingConfig.from_yaml(args.config)
    spec = PearsonDeltaSpec(definition_id="phase2-pilot-draft")
    template = PromptTemplate()

    # ---- generation (cached; Sec. 11) --------------------------------
    cache = GenerationCache(f"{args.cache_root}/{dataset.name}.jsonl")
    if args.synthetic:
        lm = SimulatedLM(dataset, copy_fraction=args.copy_fraction,
                         edit_fidelity=args.edit_fidelity, seed=5)
        backend = CachingBackend(SimulatedBackend(lm, dataset), cache)
    else:
        from cgablate.pipeline import ReplayBackend

        backend = ReplayBackend(cache)

    prompts = render_all(dataset, template, "reference", warn_unverified=not args.synthetic)
    generations = generate_all(backend, prompts)

    # ---- 1. score the edit, not the prediction (Sec. 3) ---------------
    profiles = edit_profiles(generations, dataset)
    edit_summary = {
        "copy_spearman": float(np.nanmean([p.copy_spearman for p in profiles])),
        "copy_jaccard": float(np.nanmean([p.copy_jaccard for p in profiles])),
        "novel_fraction": float(np.nanmean([p.novel_fraction for p in profiles])),
        "edit_magnitude": float(np.nanmean([p.edit_magnitude for p in profiles])),
        "edit_accuracy": float(np.nanmean([p.edit_accuracy for p in profiles])),
        "n_cases": len(profiles),
    }

    # ---- 2. the ladder ------------------------------------------------
    train = dataset.split("train")
    reference = RidgeDecoder.fit(
        [generations[c.case_id].ranking for c in train],
        np.stack([c.true_lfc for c in train]),
        dataset.panel,
        encoding=config.encoding,
        alpha=config.alpha,
        name=f"{dataset.decoder_name}:reference",
    )

    ladder = [get_arm(n) for n in ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D9", "D10")]
    ladder += truncation_arms()
    results = {}
    for arm in ladder:
        results[arm.name] = run_arm(
            arm, dataset, generations=generations, reference_decoder=reference,
            training_config=config, metric_spec=spec, seeds=args.seeds,
            n_boot=args.n_boot,
        )

    eval_cases = list(dataset.split("test")) or list(dataset.cases)
    decomposition = decompose(
        dataset.name,
        {a: results[a].per_perturbation for a in CREDIT_ANCHORS},
        metric_definition_id=spec.definition_id,
        floor_by_seed=results["D6"].per_seed or None,
        ceiling_by_seed=results["D7"].per_seed or None,
        apparent_gap=REGISTRY[dataset.name].apparent_gap if dataset.name in REGISTRY else None,
        null_effect_fraction=null_effect_fraction(eval_cases),
        n_boot=args.n_boot,
        shuffle_arms={
            "D4": results["D4"].per_perturbation,
            "D5": results["D5"].per_perturbation,
        },
    )

    # Decoded edit accuracy: D3 minus D2, both through the same decoder.
    decoded_edit = decoded_edit_accuracy(
        results["D3"].predictions, results["D2"].predictions, eval_cases
    )
    edit_summary["decoded_edit_accuracy"] = float(np.nanmean(decoded_edit))

    # ---- 3. preregistered comparisons, Holm-corrected -----------------
    comparisons = {
        "D2_vs_D3": ("D2", "D3"),
        "D3_vs_D6": ("D3", "D6"),
        "D3_vs_D7": ("D3", "D7"),
        "D4_vs_D3": ("D4", "D3"),
        "D5_vs_D3": ("D5", "D3"),
    }
    diffs, pvalues = {}, {}
    for label, (a, b) in comparisons.items():
        est = paired_difference(
            results[a].per_perturbation, results[b].per_perturbation,
            n_boot=args.n_boot, seed=0, label=label,
        )
        diffs[label] = est.to_dict()
        pvalues[label] = bootstrap_pvalue(
            results[a].per_perturbation - results[b].per_perturbation,
            n_boot=args.n_boot, seed=0,
        )
    holm = holm_correct(pvalues)

    # ---- 4. P5 format control (Sec. 5) --------------------------------
    p5 = {"ran": False}
    if args.synthetic:
        p5_prompts = render_all(dataset, template, "P5", warn_unverified=False)
        p5_gens = generate_all(backend, p5_prompts)
        p5_result = run_arm(
            get_arm("D3"), dataset, generations=p5_gens, reference_decoder=reference,
            training_config=config, metric_spec=spec, n_boot=args.n_boot,
        )
        shift = paired_difference(
            p5_result.per_perturbation, results["D3"].per_perturbation,
            n_boot=args.n_boot, seed=0, label="P5_vs_reference",
        )
        p5 = {
            "ran": True,
            "reference": results["D3"].estimate.to_dict(),
            "reformatted": p5_result.estimate.to_dict(),
            "difference": shift.to_dict(),
            "fires": bool(shift.excludes_zero),
        }

    # ---- 5. power check for Phase 3 -----------------------------------
    power = power_check(
        results["D3"].per_perturbation - results["D2"].per_perturbation,
        effect_size=args.target_effect,
        n_perturbations=len(eval_cases),
    )

    payload = {
        "dataset": dataset.name,
        "n_evaluated": len(eval_cases),
        "edit_profile": edit_summary,
        "arms": {name: r.to_dict() for name, r in results.items()},
        "credit": decomposition.to_dict(),
        "comparisons": diffs,
        "holm": holm,
        "p5_format_control": p5,
        "power": power,
        "null_validation": {
            name: r.null_report.summary()
            for name, r in results.items()
            if r.null_report is not None
        },
    }
    manifest = RunManifest(
        run_kind="phase2_pilot",
        config={"args": vars(args), "training": config.to_dict(),
                "metric_spec": spec.__dict__, "prompt_template": template.__dict__},
        model_revision=getattr(backend, "model_revision", "unknown"),
        metric_definition_id=spec.definition_id,
        seeds={f"seed_{s}": s for s in args.seeds},
    )
    out = write_json(args.out, payload, manifest)

    # ---- report -------------------------------------------------------
    print(f"\nPhase 2 pilot on {dataset.name} -> {out}")
    print("\nScoring the edit, not the prediction (Sec. 3):")
    print(f"  copy rate (Spearman / top-k Jaccard) : "
          f"{edit_summary['copy_spearman']:+.3f} / {edit_summary['copy_jaccard']:.3f}")
    print(f"  novel fraction of the emitted list   : {edit_summary['novel_fraction']:.3f}")
    print(f"  edit accuracy (ranking / decoded)    : "
          f"{edit_summary['edit_accuracy']:+.3f} / {edit_summary['decoded_edit_accuracy']:+.3f}")
    if edit_summary["copy_jaccard"] > 0.8 and abs(edit_summary["edit_accuracy"]) < 0.1:
        print("  >> HIGH COPY RATE WITH NEAR-ZERO EDIT ACCURACY. Per Sec. 3 this is the "
              "single most important sentence in the paper; it may reshape the study.")

    print("\nLadder:")
    for name in ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D9", "D10"):
        est = results[name].estimate
        flag = " [null INVALID]" if (results[name].null_report and
                                     not results[name].null_report.valid) else ""
        print(f"  {name:4s} {ARMS[name].label:38s} {est}{flag}")

    print("\nInformation-value curve (D8):")
    for arm in truncation_arms():
        print(f"  {arm.name:10s} {results[arm.name].estimate}")

    print("\nCredit decomposition:")
    print(f"  floor {decomposition.floor.point:+.4f} | D1 {decomposition.d1.point:+.4f} | "
          f"D2 {decomposition.d2.point:+.4f} | D3 {decomposition.d3.point:+.4f} | "
          f"ceiling {decomposition.ceiling.point:+.4f}")
    print(f"  band width       : {decomposition.band_width:+.4f}")
    print(f"  LM credit fraction: {decomposition.credit_fraction}")
    for line in decomposition.interpretation():
        print(f"  >> {line}")

    if p5["ran"] and p5["fires"]:
        print("\n  >> P5 FORMAT CONTROL FIRES: neutral reformatting alone shifts the "
              "metric, so the LM is brittle to prompt structure and P1-P4 are "
              "confounded. Per Sec. 5 the LM-side arms become a robustness study and "
              "the decoder-side ladder carries the paper on its own.")

    print(f"\nPower for a {args.target_effect:+.3f} effect at n={len(eval_cases)}: "
          f"{power['power']:.2f} (MDE {power['mde']:.4f})")
    print("\nFinalise and commit prereg/preregistration.md before Phase 3.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
