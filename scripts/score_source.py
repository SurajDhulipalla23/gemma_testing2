#!/usr/bin/env python
"""Paired contrast between two renderings of the prompt's ``Source:`` block.

The model card's prompt carries a ``Source:`` list -- the top expressed genes
of the control cell the prediction is conditioned on. Every number in this
project before this run used **one pooled control profile** for all cases,
because the released sample ships no Norman control cells. That made the
``Source:`` block a constant: 236 held-out cases, one Source list, identical
across every prompt.

This script scores a second pass in which ``Source:`` is rendered from a real
negative-control cell per case, drawn from the GEO release, and asks whether
that difference moves ``D3``. It is the last untested prompt difference that
could explain the Phase 0 shortfall (+0.4688 measured against a published
0.74 +/- 0.02), so the result either closes the gate or rules the cell state
out as its cause.

Both caches resolve against their **own** dataset file, because ``Source:`` is
part of the prompt and therefore part of the prompt hash; scoring one against
the other's prompts matches nothing, which is the safe failure. The two
datasets must agree on the panel and on every case's ground truth, or the
contrast is not paired at all -- that is checked, not assumed.

The headline quantity is::

    D3(per-cell Source) - D3(pooled Source)

and a prediction for it was recorded in ``prereg/deviations.md`` before this
pass was scored: well under 0.05, and not enough to clear the gate. The
verdict below is printed against that prediction either way.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import REGISTRY, load_npz  # noqa: E402
from cgablate.decoder import ShippedExpressionDecoder  # noqa: E402
from cgablate.eval import (PearsonDeltaSpec, paired_difference,  # noqa: E402
                           pearson_delta)
from cgablate.eval.bootstrap import bootstrap_pvalue, holm_correct  # noqa: E402
from cgablate.eval.label import ranking_overlap  # noqa: E402
from cgablate.nulls import random_ranking  # noqa: E402
from cgablate.pipeline.cache import GenerationCache  # noqa: E402
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS,  # noqa: E402
                                            GENETIC_FIELD, load_kg_sentences,
                                            with_kg_descriptions)
from cgablate.pipeline.prompt import render  # noqa: E402
from cgablate.provenance import git_sha, write_json  # noqa: E402
from cgablate.types import GeneRanking  # noqa: E402

#: The preregistered prediction, in Pearson-delta units. Stated in
#: prereg/deviations.md before this pass finished, so the verdict cannot be
#: tuned to the result after the fact.
PREDICTED_MOVE_BELOW = 0.05


def generations_by_case(cache_path, dataset_npz, kg, field, split):
    """Resolve one cache against prompts rendered from its own dataset."""
    dataset, _ = with_kg_descriptions(dataset_npz, kg, field=field,
                                      skip_missing=True)
    cache = GenerationCache(cache_path)
    found = {}
    for case in dataset.split(split):
        gen = cache.get(render(case, dataset, warn_unverified=False).prompt_hash)
        if gen is not None:
            found[case.case_id] = (case, gen.ranking, gen)
    return dataset, found


def comparability_error(ds_a, ds_b, cases_a, cases_b) -> str | None:
    """Why these two datasets cannot be paired, or ``None`` if they can.

    The contrast is only a *Source* contrast if the two datasets agree on
    everything else. Ground truth living in both files is the real hazard: the
    per-cell build rewrote every case, and a silent change to ``true_lfc`` would
    turn this into a truth contrast while still printing a plausible number. So
    this is checked rather than assumed, and checked on values rather than on
    the dataset name.
    """
    if list(ds_a.panel.genes) != list(ds_b.panel.genes):
        return ("Datasets disagree on the gene panel; the contrast would not be "
                "paired.")
    mismatch = [b.case_id for a, b in zip(cases_a, cases_b)
                if not np.array_equal(a.true_lfc, b.true_lfc)]
    if mismatch:
        return (f"Datasets disagree on ground truth for {len(mismatch)} "
                f"case(s), e.g. {mismatch[:3]}. Rebuild B from A.")
    same_source = [b.case_id for a, b in zip(cases_a, cases_b)
                   if tuple(a.source_ranking) == tuple(b.source_ranking)]
    if len(same_source) == len(cases_a) and cases_a:
        return ("Both datasets render an identical Source block for every case, "
                "so there is no Source contrast to measure.")
    return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-a", default="artifacts/datasets/norman.npz",
                    help="the pooled-Source dataset (the reference condition)")
    ap.add_argument("--cache-a", default="artifacts/generations/norman_full.jsonl")
    ap.add_argument("--dataset-b",
                    default="artifacts/datasets/norman_percell.npz",
                    help="the per-cell-Source dataset")
    ap.add_argument("--cache-b",
                    default="artifacts/generations/norman_percell.jsonl")
    ap.add_argument("--field", default=GENETIC_FIELD,
                    choices=list(CANDIDATE_FIELDS),
                    help="the same label is used for both passes")
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cap", type=int, default=None,
                    help="truncate every ranking to this many genes before "
                         "decoding (applied to both passes and to the oracle)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out",
                    default="artifacts/credit_table/source_contrast.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    kg = load_kg_sentences(Path(args.model_dir) / "kg_sentences.json")
    ds_a, found_a = generations_by_case(args.cache_a, load_npz(args.dataset_a),
                                        kg, args.field, args.split)
    ds_b, found_b = generations_by_case(args.cache_b, load_npz(args.dataset_b),
                                        kg, args.field, args.split)

    shared_ids = sorted(set(found_a) & set(found_b))
    if not shared_ids:
        print(f"No case has a generation under both datasets "
              f"(A: {len(found_a)} cached, B: {len(found_b)} cached). The most "
              f"likely cause is a field mismatch: --field must be the label "
              f"both passes were generated under.", file=sys.stderr)
        return 1

    cases_a = [found_a[i][0] for i in shared_ids]
    cases_b = [found_b[i][0] for i in shared_ids]
    rank_a = [found_a[i][1] for i in shared_ids]
    rank_b = [found_b[i][1] for i in shared_ids]

    problem = comparability_error(ds_a, ds_b, cases_a, cases_b)
    if problem is not None:
        print(problem, file=sys.stderr)
        return 1

    if args.cap is not None:
        rank_a = [r.truncate_at(args.cap) for r in rank_a]
        rank_b = [r.truncate_at(args.cap) for r in rank_b]

    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = ds_a.panel
    mean_shift = decoder.released_mean_shift(panel)
    decoder.bind_mean_shift(mean_shift)
    truth = np.stack([c.true_lfc for c in cases_a])

    spec_lfc = PearsonDeltaSpec(definition_id="source-contrast-lfc")

    def score(preds):
        return pearson_delta(preds, truth, spec_lfc, warn_unverified=False)

    spec = REGISTRY.get(ds_a.name)
    print(f"Dataset   : {ds_a.name}, {panel.n_genes:,} genes")
    print(f"Field     : {args.field!r} (both passes)")
    print(f"A  pooled : {args.dataset_a}  ({len(found_a)} cached)")
    print(f"B per-cell: {args.dataset_b}  ({len(found_b)} cached)")
    print(f"Paired on : {len(shared_ids)} cases present in both")
    rev = {found_a[i][2].model_revision for i in shared_ids} | \
          {found_b[i][2].model_revision for i in shared_ids}
    print(f"Revision  : {', '.join(sorted(rev))}")
    if args.cap is None:
        print("Cap       : none -- the published configuration")
    else:
        print(f"Cap       : {args.cap} genes -- NOT the published configuration")
    print()

    # How different were the two prompts, before the model saw them?
    src_j = []
    for a, b in zip(cases_a, cases_b):
        sa, sb = set(a.source_ranking), set(b.source_ranking)
        src_j.append(len(sa & sb) / len(sa | sb) if sa | sb else float("nan"))
    src_j = np.asarray(src_j, dtype=float)
    n_distinct_a = len({tuple(c.source_ranking) for c in cases_a})
    n_distinct_b = len({tuple(c.source_ranking) for c in cases_b})
    print("The Source block, before the model saw it:")
    print(f"  distinct Source lists   A {n_distinct_a:>4d}   B {n_distinct_b:>4d}"
          f"   (over {len(shared_ids)} cases)")
    print(f"  A vs B per-case overlap (Jaccard): median {np.median(src_j):.3f}")
    print()

    # How different were the generations that came back?
    ov = [ranking_overlap(a, b) for a, b in zip(rank_a, rank_b)]
    jac = np.asarray([o["jaccard"] for o in ov], dtype=float)
    sgn = np.asarray([o["sign_agreement"] for o in ov], dtype=float)
    len_a = np.asarray([len(r.genes) for r in rank_a], dtype=float)
    len_b = np.asarray([len(r.genes) for r in rank_b], dtype=float)
    up_a = np.asarray([r.sign_counts[0] for r in rank_a], dtype=float)
    up_b = np.asarray([r.sign_counts[0] for r in rank_b], dtype=float)
    trunc_a = np.asarray([found_a[i][2].truncated for i in shared_ids], dtype=bool)
    trunc_b = np.asarray([found_b[i][2].truncated for i in shared_ids], dtype=bool)
    print("The generated lists, before decoding:")
    print(f"  length       A median {np.median(len_a):,.0f}   "
          f"B median {np.median(len_b):,.0f}")
    print(f"  up fraction  A {up_a.sum()/max(1, len_a.sum()):.1%}   "
          f"B {up_b.sum()/max(1, len_b.sum()):.1%}")
    print(f"  truncated    A {int(trunc_a.sum()):>4d}   B {int(trunc_b.sum()):>4d}"
          f"   agreeing on WHICH cases: {int((trunc_a == trunc_b).sum())}"
          f"/{len(shared_ids)}")
    print(f"  per-case gene overlap (Jaccard): median {np.median(jac):.3f}")
    print(f"  sign agreement on shared genes : median {np.nanmedian(sgn):.3f}")
    print()

    d1 = score(np.broadcast_to(mean_shift, truth.shape))
    d3_a = score(decoder.predict(rank_a, panel))
    d3_b = score(decoder.predict(rank_b, panel))
    oracle_rs, floor_rs = [], []
    for case, r in zip(cases_a, rank_a):
        residual = np.asarray(case.true_lfc) - mean_shift
        oracle_rs.append(GeneRanking.from_lfc(residual, panel, k=len(r.genes)))
        n_up, n_down = r.sign_counts
        floor_rs.append(random_ranking(panel, n_up, n_down, rng))
    oracle = score(decoder.predict(oracle_rs, panel))
    floor = score(decoder.predict(floor_rs, panel))

    print(f"{'arm':<30s} {'Pearson d (LFC)':>16s}")
    for name, s in [("D1  mean shift only", d1),
                    ("floor  random ranking", floor),
                    ("D3  A pooled Source", d3_a),
                    ("D3  B per-cell Source", d3_b),
                    ("oracle  true DE ranking", oracle)]:
        print(f"  {name:<28s} {np.nanmean(s):>+15.4f}")

    print(f"\nPaired differences over {len(shared_ids)} cases:")
    b_vs_a = paired_difference(d3_b, d3_a, n_boot=args.n_boot, seed=args.seed)
    a_vs_d1 = paired_difference(d3_a, d1, n_boot=args.n_boot, seed=args.seed)
    b_vs_d1 = paired_difference(d3_b, d1, n_boot=args.n_boot, seed=args.seed)
    print(f"  D3(B) - D3(A)   : {b_vs_a}   <-- the Source effect")
    print(f"  D3(A) - D1      : {a_vs_d1}")
    print(f"  D3(B) - D1      : {b_vs_d1}")

    diffs = {
        "b_vs_a": np.asarray(d3_b, float) - np.asarray(d3_a, float),
        "a_vs_d1": np.asarray(d3_a, float) - np.asarray(d1, float),
        "b_vs_d1": np.asarray(d3_b, float) - np.asarray(d1, float),
    }
    pvalues = {k: bootstrap_pvalue(v, n_boot=args.n_boot, seed=args.seed)
               for k, v in diffs.items()}
    holm = holm_correct(pvalues, family_alpha=0.05)
    floor_p = 1.0 / (args.n_boot + 1)
    print("\nHolm-Bonferroni within this family (3 comparisons, alpha=0.05):")
    for key in diffs:
        h = holm[key]
        at_floor = h["p_raw"] <= floor_p
        print(f"  {key:<10s} p={'<' if at_floor else '='}{h['p_raw']:.4f}  "
              f"adjusted={h['p_adjusted']:.4f}  "
              f"{'REJECTED' if h['rejected'] else 'not rejected'}")
    if any(holm[k]["p_raw"] <= floor_p for k in diffs):
        print(f"  A bootstrap p cannot fall below 1/(n_boot+1) = {floor_p:.4g}.")

    # The Phase 0 gate, adjudicated against the recorded prediction.
    print()
    move = float(np.nanmean(d3_b) - np.nanmean(d3_a))
    print("Phase 0 gate (spec Sec. 0, rule 4):")
    if spec is not None:
        target, base = spec.reported_full, spec.reported_baseline
        print(f"  card CellGemma {target:+.2f}   vs  per-cell D3 "
              f"{np.nanmean(d3_b):+.4f}   "
              f"shortfall {target - float(np.nanmean(d3_b)):+.4f}")
        print(f"  card baseline  {base:+.2f}   vs  D1          "
              f"{np.nanmean(d1):+.4f}")
        cleared = abs(float(np.nanmean(d3_b)) - target) <= 0.05
    else:
        target = cleared = None
        print(f"  no registry entry for {ds_a.name!r}; no card target to "
              f"compare against")
    print(f"  prediction on record: |move| well under "
          f"{PREDICTED_MOVE_BELOW:.2f}, gate NOT cleared")
    print(f"  measured move       : {move:+.4f}  "
          f"({'as predicted' if abs(move) < PREDICTED_MOVE_BELOW else 'LARGER than predicted'})")
    if cleared is False:
        print("  VERDICT: the gate stays closed. Per-cell Source does not")
        print("  explain the shortfall, so the control cell state is ruled out")
        print("  as its cause and the remaining candidates are the Mean Global")
        print("  field, the sampling protocol, and the metric definition.")
    elif cleared:
        print("  VERDICT: the gate CLEARS. Every earlier number was measured on")
        print("  a mis-specified prompt and has to be regenerated.")
    if b_vs_a.lo <= 0 <= b_vs_a.hi:
        print("  The Source effect straddles zero: a real control cell and the")
        print("  pooled profile are not distinguishable at this n.")
    elif b_vs_a.hi < 0:
        print("  Per-cell Source scores LOWER: the pooled profile, which is not")
        print("  a real cell, was the easier input of the two.")
    else:
        print("  Per-cell Source scores HIGHER, but see the gate line above for")
        print("  whether the move is large enough to matter.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": ds_a.name,
        "split": args.split,
        "field": args.field,
        "cap": args.cap,
        "is_published_configuration": args.cap is None,
        "n_paired": len(shared_ids),
        "n_cached": {"a": len(found_a), "b": len(found_b)},
        "model_revisions": sorted(rev),
        "decoder_checkpoint": decoder.info.checkpoint_hash,
        "metric_definition": spec_lfc.definition_id,
        "datasets": {"a": args.dataset_a, "b": args.dataset_b},
        "caches": {"a": args.cache_a, "b": args.cache_b},
        "source_block": {
            "distinct_lists": {"a": n_distinct_a, "b": n_distinct_b},
            "median_jaccard": float(np.median(src_j)),
        },
        "generated_lists": {
            "median_length": {"a": float(np.median(len_a)),
                              "b": float(np.median(len_b))},
            "up_fraction": {"a": float(up_a.sum() / max(1, len_a.sum())),
                            "b": float(up_b.sum() / max(1, len_b.sum()))},
            "truncated": {"a": int(trunc_a.sum()), "b": int(trunc_b.sum())},
            "truncation_set_agreement": int((trunc_a == trunc_b).sum()),
            "median_jaccard": float(np.median(jac)),
            "median_sign_agreement": float(np.nanmedian(sgn)),
        },
        "arms": {
            "d1": float(np.nanmean(d1)),
            "floor": float(np.nanmean(floor)),
            "d3_pooled": float(np.nanmean(d3_a)),
            "d3_percell": float(np.nanmean(d3_b)),
            "oracle": float(np.nanmean(oracle)),
        },
        "differences": {"b_vs_a": b_vs_a.to_dict(),
                        "a_vs_d1": a_vs_d1.to_dict(),
                        "b_vs_d1": b_vs_d1.to_dict()},
        "holm": holm,
        "gate": {
            "card_reported_full": None if spec is None else spec.reported_full,
            "card_reported_baseline": (None if spec is None
                                       else spec.reported_baseline),
            "predicted_move_below": PREDICTED_MOVE_BELOW,
            "measured_move": move,
            "move_as_predicted": bool(abs(move) < PREDICTED_MOVE_BELOW),
            "gate_passed": cleared,
        },
        "per_case_d3_pooled": [float(x) for x in np.asarray(d3_a, float)],
        "per_case_d3_percell": [float(x) for x in np.asarray(d3_b, float)],
        "case_ids": shared_ids,
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
