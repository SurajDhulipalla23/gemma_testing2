#!/usr/bin/env python
"""Paired contrast between two perturbation field labels.

The model card documents one genetic field label, ``Gene knockdown:``, and
applies it to genetic perturbations as a class. Norman is CRISPR *activation*.
The card never says which label CRISPRa uses, so the reference condition for
this dataset is ambiguous, and every number in this project was produced under
the documented label. This script measures what that choice cost.

Two generation passes over the **same** held-out cases, differing in the field
label and nothing else, are scored through the same released decoder. Because
the label is part of the prompt hash, each cache has to be resolved against
prompts rendered with its own label -- scoring one with the other's label
matches nothing, which is the safe failure.

Everything is paired on the cases present in both caches. The headline quantity
is::

    D3(label B) - D3(label A)

and the question it settles is whether the undocumented-label risk is large
enough to move the project's conclusion, which rests on ``D3 - D1``. The same
``D1``, ``oracle`` and ``floor`` references are computed on the shared case set
so the contrast sits in the frame the rest of the project uses.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import load_npz
from cgablate.decoder import ShippedExpressionDecoder
from cgablate.eval import PearsonDeltaSpec, paired_difference, pearson_delta
from cgablate.eval.bootstrap import bootstrap_pvalue, holm_correct
from cgablate.eval.label import probe, ranking_overlap, summarise
from cgablate.nulls import random_ranking
from cgablate.pipeline.cache import GenerationCache
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS, GENETIC_FIELD,
                                            load_kg_sentences,
                                            with_kg_descriptions)
from cgablate.pipeline.prompt import render
from cgablate.provenance import git_sha, write_json
from cgablate.types import GeneRanking


def generations_by_case(cache_path, dataset_npz, kg, field, split):
    """Resolve one cache against prompts rendered with ``field``.

    Returns ``{case_id: (case, ranking, generation)}``. The dataset is
    re-described per label because the label changes every prompt hash.
    """
    dataset, _ = with_kg_descriptions(dataset_npz, kg, field=field,
                                      skip_missing=True)
    cache = GenerationCache(cache_path)
    found = {}
    for case in dataset.split(split):
        gen = cache.get(render(case, dataset, warn_unverified=False).prompt_hash)
        if gen is not None:
            found[case.case_id] = (case, gen.ranking, gen)
    return dataset, found


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cache-a", default="artifacts/generations/norman_full.jsonl")
    ap.add_argument("--field-a", default=GENETIC_FIELD, choices=list(CANDIDATE_FIELDS))
    ap.add_argument("--cache-b",
                    default="artifacts/generations/norman_activation.jsonl")
    ap.add_argument("--field-b", default="Gene activation:",
                    choices=list(CANDIDATE_FIELDS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/credit_table/label_contrast.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    base = load_npz(args.dataset)
    kg = load_kg_sentences(Path(args.model_dir) / "kg_sentences.json")
    ds_a, found_a = generations_by_case(args.cache_a, base, kg, args.field_a,
                                        args.split)
    ds_b, found_b = generations_by_case(args.cache_b, base, kg, args.field_b,
                                        args.split)

    shared_ids = sorted(set(found_a) & set(found_b))
    if not shared_ids:
        print(f"No case has a generation under both {args.field_a!r} "
              f"({len(found_a)} cached) and {args.field_b!r} "
              f"({len(found_b)} cached).", file=sys.stderr)
        return 1

    cases = [found_a[i][0] for i in shared_ids]
    rank_a = [found_a[i][1] for i in shared_ids]
    rank_b = [found_b[i][1] for i in shared_ids]

    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = ds_a.panel
    mean_shift = decoder.released_mean_shift(panel)
    decoder.bind_mean_shift(mean_shift)
    truth = np.stack([c.true_lfc for c in cases])

    spec_lfc = PearsonDeltaSpec(definition_id="label-contrast-lfc")

    def score(preds):
        return pearson_delta(preds, truth, spec_lfc, warn_unverified=False)

    print(f"Dataset   : {ds_a.name}, {panel.n_genes:,} genes")
    print(f"A         : {args.field_a!r}  ({len(found_a)} cached)")
    print(f"B         : {args.field_b!r}  ({len(found_b)} cached)")
    print(f"Paired on : {len(shared_ids)} cases present under both labels")
    rev = {found_a[i][2].model_revision for i in shared_ids} | \
          {found_b[i][2].model_revision for i in shared_ids}
    print(f"Revision  : {', '.join(sorted(rev))}")
    print()

    # How different are the two generations, before any decoding?
    ov = [ranking_overlap(a, b) for a, b in zip(rank_a, rank_b)]
    jac = np.asarray([o["jaccard"] for o in ov], dtype=float)
    sgn = np.asarray([o["sign_agreement"] for o in ov], dtype=float)
    len_a = np.asarray([len(r.genes) for r in rank_a], dtype=float)
    len_b = np.asarray([len(r.genes) for r in rank_b], dtype=float)
    up_a = np.asarray([r.sign_counts[0] for r in rank_a], dtype=float)
    up_b = np.asarray([r.sign_counts[0] for r in rank_b], dtype=float)
    print("Generated lists, before decoding:")
    print(f"  length       A median {np.median(len_a):,.0f}   "
          f"B median {np.median(len_b):,.0f}")
    print(f"  up fraction  A {up_a.sum()/max(1, len_a.sum()):.1%}   "
          f"B {up_b.sum()/max(1, len_b.sum()):.1%}")
    print(f"  per-case gene overlap (Jaccard): median {np.median(jac):.3f}")
    print(f"  sign agreement on shared genes : median "
          f"{np.nanmedian(sgn):.3f}")
    print()

    # The perturbed-gene direction probe under each label.
    print("Perturbed-gene direction probe (the gene the label is about):")
    probes = {}
    for name, field, ranks in [("A", args.field_a, rank_a),
                               ("B", args.field_b, rank_b)]:
        s = summarise(probe(cases, ranks, panel)["slots"])
        probes[field] = s
        if "model_up_fraction" in s:
            print(f"  {field:<20s} named {s['named']:>3d}  "
                  f"up {s['model_up_fraction']:.0%}  "
                  f"agrees with truth {s['sign_agreement']:.0%}")
        else:
            print(f"  {field:<20s} named none")
    print(f"  truth: up {list(probes.values())[0]['truth_up_fraction']:.0%}")
    print()

    # The frame the rest of the project uses, on the shared cases.
    d1 = score(np.broadcast_to(mean_shift, truth.shape))
    d3_a = score(decoder.predict(rank_a, panel))
    d3_b = score(decoder.predict(rank_b, panel))
    oracle_rs, floor_rs = [], []
    for case, r in zip(cases, rank_a):
        residual = np.asarray(case.true_lfc) - mean_shift
        oracle_rs.append(GeneRanking.from_lfc(residual, panel, k=len(r.genes)))
        n_up, n_down = r.sign_counts
        floor_rs.append(random_ranking(panel, n_up, n_down, rng))
    oracle = score(decoder.predict(oracle_rs, panel))
    floor = score(decoder.predict(floor_rs, panel))

    print(f"{'arm':<30s} {'Pearson d (LFC)':>16s}")
    for name, s in [("D1  mean shift only", d1),
                    ("floor  random ranking", floor),
                    (f"D3  A {args.field_a}", d3_a),
                    (f"D3  B {args.field_b}", d3_b),
                    ("oracle  true DE ranking", oracle)]:
        print(f"  {name:<28s} {np.nanmean(s):>+15.4f}")

    print(f"\nPaired differences over {len(shared_ids)} cases:")
    b_vs_a = paired_difference(d3_b, d3_a, n_boot=args.n_boot, seed=args.seed)
    a_vs_d1 = paired_difference(d3_a, d1, n_boot=args.n_boot, seed=args.seed)
    b_vs_d1 = paired_difference(d3_b, d1, n_boot=args.n_boot, seed=args.seed)
    print(f"  D3(B) - D3(A)   : {b_vs_a}   <-- the label effect")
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

    print()
    if b_vs_a.lo <= 0 <= b_vs_a.hi:
        print("  The label effect straddles zero: swapping the documented label")
        print(f"  for {args.field_b!r} does not measurably change the score.")
        print("  The undocumented-label risk does not reach the conclusion.")
        if a_vs_d1.hi < 0 and b_vs_d1.hi < 0:
            print("  D3 stays below D1 under BOTH labels, so the headline result")
            print("  does not depend on which label the reference prompt used.")
    elif b_vs_a.lo > 0:
        print(f"  {args.field_b!r} scores HIGHER. The documented label was")
        print("  costing the model accuracy on this dataset, and every earlier")
        print("  number understates the reference system by that much.")
    else:
        print(f"  {args.field_b!r} scores LOWER, so the documented label is the")
        print("  better of the two and the earlier runs used it correctly.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": ds_a.name,
        "split": args.split,
        "n_paired": len(shared_ids),
        "n_cached": {args.field_a: len(found_a), args.field_b: len(found_b)},
        "model_revisions": sorted(rev),
        "decoder_checkpoint": decoder.info.checkpoint_hash,
        "metric_definition": spec_lfc.definition_id,
        "fields": {"a": args.field_a, "b": args.field_b},
        "generated_lists": {
            "median_length": {"a": float(np.median(len_a)),
                              "b": float(np.median(len_b))},
            "up_fraction": {"a": float(up_a.sum() / max(1, len_a.sum())),
                            "b": float(up_b.sum() / max(1, len_b.sum()))},
            "median_jaccard": float(np.median(jac)),
            "median_sign_agreement": float(np.nanmedian(sgn)),
        },
        "perturbed_gene_probe": probes,
        "arms": {"d1": float(np.nanmean(d1)), "floor": float(np.nanmean(floor)),
                 "d3_a": float(np.nanmean(d3_a)),
                 "d3_b": float(np.nanmean(d3_b)),
                 "oracle": float(np.nanmean(oracle))},
        "paired": {"b_minus_a": b_vs_a.to_dict(),
                   "a_minus_d1": a_vs_d1.to_dict(),
                   "b_minus_d1": b_vs_d1.to_dict()},
        "holm_bonferroni": holm,
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
