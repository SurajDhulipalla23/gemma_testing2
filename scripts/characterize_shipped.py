#!/usr/bin/env python3
"""Characterise the **released** ExpressionDecoder and measure what it can express.

This is the Phase 1 gate run against the real Stage-2 artifact rather than a
protocol-matched refit (``characterize_decoder.py`` does the latter). It needs
no LM: every quantity here is a function of the decoder and a ranked gene list,
so it can run today.

What it reports:

* The decoder's architecture, parameter count and side-channel audit, read from
  the released weights.
* **D1** -- the in-prompt mean shift alone, no decoder -- against the model
  card's own published baseline for this split. This is the Phase 0 check that
  our preprocessing and the published pipeline measure the same thing.
* A **truncation ladder** (spec.md Sec. 4, D8) at each list length ``k``, with
  three rankings:

  ``floor``     a random gene set -- no perturbation-specific signal at all.
  ``shuffled``  the oracle's own gene set with its order destroyed (D4).
  ``oracle``    the ground-truth residual ranking -- the ceiling (D7).

Both metrics are reported at every rung, because they answer different
questions and are easy to confuse:

``lfc``       Pearson on the log-fold change. This is the card's Pearson Delta
              and the only one comparable to published numbers.
``residual``  Pearson after subtracting the mean shift from both sides, i.e. on
              the quantity Stage 1 actually predicts. Strictly harder.

One caution the ladder makes concrete: the ``floor`` here is *not* an
ignorance baseline. Every gene a list names receives a residual, so a random
list actively corrupts the mean-shift baseline rather than leaving it alone, and
the floor lands far *below* D1. See prereg/deviations.md.

Usage::

    python scripts/characterize_shipped.py \\
        --dataset norman --decoder-dir data/cellgemma/decoders/norman
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from cgablate.data import DataNotMaterialised, load_dataset
from cgablate.data.loader import REGISTRY
from cgablate.eval import PearsonDeltaSpec, paired_difference, pearson_delta
from cgablate.nulls import random_ranking, sign_preserving_shuffle
from cgablate.provenance import RunManifest, write_json
from cgablate.types import GeneRanking

#: List lengths to probe. The card generates with ``max_new_tokens=8192``, so
#: real lists run to thousands of genes; probing only small k measures the
#: decoder outside the regime it is used in and produces nonsense (a mistake
#: this project made once -- see prereg/deviations.md).
DEFAULT_LADDER = (200, 500, 1000, 2000, 4000)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset", default="norman")
    p.add_argument("--decoder-dir", required=True,
                   help="a downloaded decoders/<dataset>/ directory")
    p.add_argument("--data-root", default="artifacts/datasets")
    p.add_argument("--ladder", type=int, nargs="+", default=list(DEFAULT_LADDER))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="artifacts/credit_table/phase1_shipped.json")
    return p.parse_args(argv)


def build_rankings(cases, panel, mean_shift, k, rng):
    """The three rankings at list length ``k``, one per case.

    The oracle is the top-``k`` genes of the true residual; ``shuffled`` is that
    same set with its order permuted (identities and signs preserved); ``floor``
    is a random set of the same size and sign balance.
    """
    oracle, shuffled, floor = [], [], []
    for case in cases:
        residual = np.asarray(case.true_lfc) - mean_shift
        o = GeneRanking.from_lfc(residual, panel, k=k)
        oracle.append(o)
        shuffled.append(sign_preserving_shuffle(o, rng))
        n_up, n_down = o.sign_counts
        floor.append(random_ranking(panel, n_up, n_down, rng))
    return {"floor": floor, "shuffled": shuffled, "oracle": oracle}


def main(argv=None) -> int:
    args = parse_args(argv)

    from cgablate.decoder.shipped import ShippedExpressionDecoder, torch_available

    if not torch_available():
        print("ERROR: the released decoder is a torch module. Install the extra:\n"
              "  pip install -e '.[torch]'", file=sys.stderr)
        return 2
    try:
        dataset = load_dataset(args.dataset, args.data_root)
    except DataNotMaterialised as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = dataset.panel
    cases = dataset.split(args.split)
    if not cases:
        print(f"ERROR: split {args.split!r} is empty", file=sys.stderr)
        return 2

    mean_shift = np.asarray(cases[0].mean_shift_lfc, dtype=np.float64)
    decoder.bind_mean_shift(mean_shift)
    truth = np.stack([c.true_lfc for c in cases])

    # Two metric definitions, reported side by side. Only `lfc` is comparable to
    # the model card; `residual` is the quantity Stage 1 predicts.
    spec_lfc = PearsonDeltaSpec(definition_id="phase1-shipped-lfc")
    spec_res = PearsonDeltaSpec(definition_id="phase1-shipped-residual",
                                delta_definition="vs_control")

    def score(preds):
        return {
            "lfc": pearson_delta(preds, truth, spec_lfc, warn_unverified=False),
            "residual": pearson_delta(preds, truth, spec_res, control=mean_shift,
                                      warn_unverified=False),
        }

    info = decoder.info
    audit = decoder.audit()
    print(f"Shipped decoder: {info.name}")
    print(f"  architecture   : {info.architecture}")
    print(f"  parameters     : {info.n_parameters:,}   (reimplemented={info.reimplemented})")
    print(f"  checkpoint     : {info.checkpoint_hash[:16]}")
    print(f"  inputs         : {', '.join(audit.inputs_observed)}")
    print(f"  gene identity  : NOT an input -- all of it comes from the ranking")
    print(f"  dataset        : {dataset.name}, {len(cases)} {args.split} cases, "
          f"{panel.n_genes:,} genes")
    print(f"  mean shift     : covers {decoder.mean_shift_coverage(panel):.1%} of the panel")

    # --- D1: the in-prompt mean shift alone, no decoder -------------------
    d1 = score(np.broadcast_to(mean_shift, truth.shape))
    # D1 predicts the mean shift exactly, so its *residual* is identically zero:
    # a constant vector has no variance and its correlation is undefined. That
    # is arithmetic, not a failure -- the same structural fact as D0 -- so it is
    # stated rather than emitted as an all-NaN warning.
    d1_residual_defined = bool(np.any(np.isfinite(d1["residual"])))
    spec = REGISTRY.get(dataset.name)
    print(f"\nD1  in-prompt mean shift alone (no decoder), Pearson delta on LFC")
    print(f"  measured       : {np.nanmean(d1['lfc']):+.4f}")
    if not d1_residual_defined:
        print("  residual metric: undefined -- D1's residual is identically zero, "
              "so it has\n                   no variance to correlate (cf. D0)")
    agrees = None
    if spec is not None and spec.reported_baseline is not None:
        published = spec.reported_baseline
        delta = abs(float(np.nanmean(d1["lfc"])) - published)
        agrees = delta <= 0.10
        print(f"  model card     : {published:+.4f}")
        print(f"  difference     : {delta:.4f}  "
              f"({'AGREES' if agrees else 'DISAGREES'} within 0.10)")

    # --- the ladder --------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    rows = []
    print(f"\nTruncation ladder -- what the decoder can express at each list length")
    print(f"  {'k':>6s} | {'LFC floor':>10s} {'shuffled':>9s} {'oracle':>9s} "
          f"| {'res floor':>10s} {'shuffled':>9s} {'oracle':>9s}")
    for k in args.ladder:
        rankings = build_rankings(cases, panel, mean_shift, k, rng)
        scored = {
            name: score(decoder.predict(rs, panel)) for name, rs in rankings.items()
        }
        rows.append({"k": k, **{
            f"{name}_{m}": float(np.nanmean(v[m]))
            for name, v in scored.items() for m in ("lfc", "residual")
        }})
        r = rows[-1]
        print(f"  {k:6d} | {r['floor_lfc']:+10.4f} {r['shuffled_lfc']:+9.4f} "
              f"{r['oracle_lfc']:+9.4f} | {r['floor_residual']:+10.4f} "
              f"{r['shuffled_residual']:+9.4f} {r['oracle_residual']:+9.4f}")
        if k == args.ladder[-1]:
            final = scored

    # --- the quantity that matters: expressible range over the prompt baseline
    best = max(rows, key=lambda r: r["oracle_lfc"])
    k_best = best["k"]
    rankings = build_rankings(cases, panel, mean_shift, k_best, rng)
    oracle_scores = score(decoder.predict(rankings["oracle"], panel))
    band = paired_difference(oracle_scores["lfc"], d1["lfc"], n_boot=args.n_boot)
    floor_scores = score(decoder.predict(rankings["floor"], panel))
    floor_vs_d1 = paired_difference(floor_scores["lfc"], d1["lfc"], n_boot=args.n_boot)

    print(f"\nAt the best rung (k={k_best}), paired over {len(cases)} cases, on LFC:")
    print(f"  oracle - D1 (the decoder's expressible range) : {band}")
    print(f"  floor  - D1 (a random list vs no list at all) : {floor_vs_d1}")
    if floor_vs_d1.point < 0:
        print("  NOTE: the floor is BELOW D1. A random list does not leave the "
              "mean-shift\n        baseline alone -- it corrupts it, because every "
              "named gene gets a\n        residual. D6-as-specified measures "
              "corruption, not ignorance.")
    if spec is not None and spec.apparent_gap is not None:
        print(f"\n  published gap for this split : {spec.apparent_gap:+.4f}")
        print(f"  expressible range            : {band.point:+.4f} "
              f"[{band.lo:+.4f}, {band.hi:+.4f}]")
        if band.lo <= spec.apparent_gap <= band.hi:
            print("  The published gap lies INSIDE the range the decoder can express, "
                  "so no\n  Stage-1 improvement could have produced a larger gap than "
                  "the one reported.")

    payload = {
        "dataset": dataset.name,
        "split": args.split,
        "n_cases": len(cases),
        "n_genes": panel.n_genes,
        "decoder": info.to_dict(),
        "decoder_is_shipped_checkpoint": True,
        "audit": audit.to_dict() if hasattr(audit, "to_dict") else str(audit),
        "mean_shift_coverage": decoder.mean_shift_coverage(panel),
        "d1_mean_shift_only": {
            "lfc": float(np.nanmean(d1["lfc"])),
            "residual": (
                float(np.nanmean(d1["residual"])) if d1_residual_defined else None
            ),
            "residual_undefined_reason": (
                None if d1_residual_defined
                else "D1's residual is identically zero; a constant has no variance"
            ),
            "published_baseline": spec.reported_baseline if spec else None,
            "agrees_with_published": agrees,
        },
        "ladder": rows,
        "best_k": k_best,
        "expressible_range_over_d1": band.to_dict(),
        "floor_minus_d1": floor_vs_d1.to_dict(),
        "published_gap": spec.apparent_gap if spec else None,
        "metric_definitions": {
            "lfc": spec_lfc.definition_id,
            "residual": spec_res.definition_id,
        },
        "dataset_notes": dataset.notes,
    }
    manifest = RunManifest(
        run_kind="phase1_shipped_decoder",
        config={"args": vars(args)},
        metric_definition_id=spec_lfc.definition_id,
        decoder_checkpoint_hash=info.checkpoint_hash,
        seeds={"ranking_rng": args.seed},
    )
    out = write_json(args.out, payload, manifest)
    print(f"\nWrote {out}")
    print("\nThese are the SHIPPED decoder's numbers under an unverified metric "
          "definition\nand unverified preprocessing. They are not CellGemma's: D3 "
          "needs the LM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
