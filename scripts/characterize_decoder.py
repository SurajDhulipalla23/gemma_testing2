#!/usr/bin/env python3
"""Phase 1 -- decoder characterisation and the floor/ceiling gate (spec.md Sec. 9).

Records what Phase 1 is required to record -- parameter count, architecture,
input encoding, output parameterisation -- and then establishes the decoder
**floor** (D6) and **ceiling** (D7) on one dataset across >= 5 seeds.

The gate: if ceiling is not resolvably above floor, the decoder cannot express
perturbation-specific signal at all, the entire metric is suspect independent of
any model, and *that becomes the paper, immediately*.

Runs on the synthetic fixture with ``--synthetic`` so the gate logic itself can
be exercised before any real decoder exists.

Usage::

    python scripts/characterize_decoder.py --synthetic
    python scripts/characterize_decoder.py --dataset norman
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cgablate.arms import get_arm
from cgablate.credit import InterpretationThresholds
from cgablate.data import DataNotMaterialised, SimulatedLM, SyntheticSpec, load_dataset, make_dataset
from cgablate.decoder import DecoderTrainingConfig, RidgeDecoder, assert_shared_protocol
from cgablate.eval import PearsonDeltaSpec, paired_difference
from cgablate.provenance import RunManifest, write_json
from cgablate.runner import run_arm


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="norman")
    p.add_argument("--synthetic", action="store_true",
                   help="run on the synthetic fixture instead of real data")
    p.add_argument("--data-root", default="artifacts/datasets")
    p.add_argument("--config", default="configs/decoder_training.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--oracle-k", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", default="artifacts/credit_table/phase1_decoder.json")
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
    spec = PearsonDeltaSpec(definition_id="phase1-draft")

    # A reference decoder to characterise. With real data this must be the
    # shipped checkpoint; on the fixture it is fitted from the simulated LM.
    lm = SimulatedLM(dataset, copy_fraction=0.4, edit_fidelity=0.7, seed=5)
    generations = {c.case_id: lm.generate(c) for c in dataset.cases}
    train = dataset.split("train")
    reference = RidgeDecoder.fit(
        [generations[c.case_id].ranking for c in train],
        np.stack([c.true_lfc for c in train]),
        dataset.panel,
        encoding=config.encoding,
        alpha=config.alpha,
        name=f"{dataset.decoder_name}:reference",
    )

    floor = run_arm(get_arm("D6"), dataset, generations=generations,
                    reference_decoder=reference, training_config=config,
                    metric_spec=spec, seeds=args.seeds, n_boot=args.n_boot,
                    oracle_k=args.oracle_k)
    ceiling = run_arm(get_arm("D7"), dataset, generations=generations,
                      reference_decoder=reference, training_config=config,
                      metric_spec=spec, seeds=args.seeds, n_boot=args.n_boot,
                      oracle_k=args.oracle_k)

    protocol = assert_shared_protocol(floor.training_records + ceiling.training_records)

    # Resolved by a paired test on (ceiling - floor), matching
    # CreditDecomposition.band_degenerate. Asking whether the two marginal
    # intervals overlap would be a much stricter and statistically wrong
    # criterion, since both arms are scored on the same perturbations.
    band_estimate = paired_difference(
        ceiling.per_perturbation, floor.per_perturbation,
        n_boot=args.n_boot, seed=0, label="ceiling - floor",
    )
    band = ceiling.estimate.point - floor.estimate.point
    thresholds = InterpretationThresholds()
    resolvable = (
        abs(band) > thresholds.degenerate_band_absolute and band_estimate.excludes_zero
    )

    payload = {
        "dataset": dataset.name,
        "decoder": reference.info.to_dict(),
        "protocol_fingerprint": protocol,
        "floor": floor.estimate.to_dict(),
        "ceiling": ceiling.estimate.to_dict(),
        "band_width": band,
        "band": band_estimate.to_dict(),
        "band_resolvable": bool(resolvable),
        "seeds": list(args.seeds),
        "training": [r.to_dict() for r in floor.training_records + ceiling.training_records],
    }
    manifest = RunManifest(
        run_kind="phase1_decoder_characterization",
        config={"args": vars(args), "training": config.to_dict()},
        metric_definition_id=spec.definition_id,
        decoder_checkpoint_hash=reference.info.checkpoint_hash,
        seeds={f"seed_{s}": s for s in args.seeds},
    )
    out = write_json(args.out, payload, manifest)

    info = reference.info
    print(f"\nPhase 1 decoder characterisation -> {out}")
    print(f"  decoder        : {info.name}")
    print(f"  architecture   : {info.architecture}")
    print(f"  parameters     : {info.n_parameters:,}")
    print(f"  input encoding : {info.encoding.scheme} (top_k={info.encoding.top_k})")
    print(f"  output         : {info.output_parameterization}")
    print(f"  floor   (D6)   : {floor.estimate}")
    print(f"  ceiling (D7)   : {ceiling.estimate}")
    print(f"  band width     : {band:+.4f}  (paired {band_estimate})")

    for est, label in ((floor.estimate, "floor"), (ceiling.estimate, "ceiling")):
        if hasattr(est, "seed_dominates") and est.seed_dominates:
            print(f"  WARNING: training-seed variance dominates the {label} "
                  f"({est.seed_variance_share:.0%} of total variance). Published "
                  "single-run decoder numbers are not reliable.")

    if not resolvable:
        print(
            "\nGATE NOT PASSED: the ceiling is not resolvably above the floor. The "
            "decoder cannot express perturbation-specific signal, so the entire metric "
            "is suspect independent of any model. Per spec.md Phase 1, that becomes the "
            "paper immediately -- stop here and write it up.",
            file=sys.stderr,
        )
        return 1

    print("\nGATE PASSED: floor and ceiling are resolvable; the credit fraction is "
          "well defined on this dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
