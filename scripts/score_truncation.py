#!/usr/bin/env python
"""The truncation tail: does a longer generated list help or hurt?

The last standing caveat on the headline number. The model never emits
end-of-turn on long cases, so 48 of the 130 held-out knockdown generations ran
into the 8,192-token cap (30 of 130 under the activation label). That matters
beyond the missing genes, because ``n_up`` and ``n_down`` are decoder *inputs*:
where generation stopped is part of what the decoder is told.

Two things are measured here, and they answer different questions.

**The stratified view** splits the cases on whether they hit the cap. It is
descriptive only. Truncation is an *outcome* of generation, not an assignment,
and the two groups differ from the first token -- at positions 200-400 the
capped cases are 49% up-calls against 63% for the rest -- so a difference
between the strata confounds "the cap bit" with "this was the kind of case that
runs long". It is reported because it is informative about the population, not
because it isolates the cap.

**The prefix sweep** is the experiment. Cutting a list is something we can do to
every case, so for each budget ``k`` every list longer than ``k`` is cut to it
and the whole set rescored. That is exactly the counterfactual a lower cap would
impose, applied within case, and it needs no new generation. If the score rises
with ``k``, the cap is costing real accuracy and the measured D3 understates the
system. If it falls, the cap is doing the system a favour and the long tail is
noise the decoder is better off without.

The length-matched oracle is recomputed at every ``k``, so the ceiling at each
budget is the best the decoder could do with a list of *that* size.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import load_npz  # noqa: E402
from cgablate.decoder import ShippedExpressionDecoder  # noqa: E402
from cgablate.eval import (PearsonDeltaSpec, paired_difference,  # noqa: E402
                           pearson_delta)
from cgablate.eval.bootstrap import bootstrap_pvalue, holm_correct  # noqa: E402
from cgablate.pipeline.cache import GenerationCache  # noqa: E402
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS,  # noqa: E402
                                            GENETIC_FIELD, load_kg_sentences,
                                            with_kg_descriptions)
from cgablate.pipeline.prompt import render  # noqa: E402
from cgablate.provenance import git_sha, write_json  # noqa: E402
from cgablate.types import GeneRanking  # noqa: E402

#: Budgets to sweep, in genes. Spaced roughly geometrically because the length
#: distribution is: the untruncated median is 536 genes and the capped cases
#: reach 3,000+, so a linear grid would spend most of its points past the bulk.
DEFAULT_GRID = (25, 50, 100, 200, 400, 800, 1600, 3200)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cache", default="artifacts/generations/norman_full.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--field", default=GENETIC_FIELD,
                    choices=list(CANDIDATE_FIELDS),
                    help="perturbation field label the cache was generated "
                         "under; the prompt hash includes it")
    ap.add_argument("--grid", type=int, nargs="+", default=list(DEFAULT_GRID),
                    help="prefix budgets in genes")
    ap.add_argument("--cv-splits", type=int, default=200,
                    help="repeated split-half selections used to de-bias the "
                         "best budget. The budget that wins on these cases is "
                         "chosen by looking at them, so its score is "
                         "optimistic; choosing on one half and scoring on the "
                         "other estimates what a cap picked on other data "
                         "would be worth. 0 disables it")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out",
                    default="artifacts/credit_table/truncation_sweep.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    cache = GenerationCache(args.cache)
    if len(cache) == 0:
        print(f"No generations in {args.cache}. Run scripts/generate.py first.",
              file=sys.stderr)
        return 1

    dataset = load_npz(args.dataset)
    kg = load_kg_sentences(Path(args.model_dir) / "kg_sentences.json")
    dataset, _ = with_kg_descriptions(dataset, kg, field=args.field,
                                      skip_missing=True)
    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = dataset.panel
    mean_shift = decoder.released_mean_shift(panel)
    decoder.bind_mean_shift(mean_shift)

    cases, rankings, truncated = [], [], []
    for case in dataset.split(args.split):
        gen = cache.get(render(case, dataset, warn_unverified=False).prompt_hash)
        if gen is not None:
            cases.append(case)
            rankings.append(gen.ranking)
            truncated.append(bool(gen.truncated))
    if not cases:
        print("No cached generation matches any current prompt hash. The "
              "prompt changed since the generations were made; regenerate.",
              file=sys.stderr)
        return 1

    truth = np.stack([c.true_lfc for c in cases])
    trunc = np.array(truncated)
    lens = np.array([len(r.genes) for r in rankings])
    spec = PearsonDeltaSpec(definition_id="truncation-lfc")

    def score(preds):
        return pearson_delta(preds, truth, spec, warn_unverified=False)

    def score_at(k):
        """D3 and the length-matched oracle under a cap of ``k`` genes."""
        cut = [r.truncate_at(k) for r in rankings]
        oracle = [GeneRanking.from_lfc(np.asarray(c.true_lfc) - mean_shift,
                                       panel, k=len(r.genes))
                  for c, r in zip(cases, cut)]
        return (score(decoder.predict(cut, panel)),
                score(decoder.predict(oracle, panel)),
                np.array([len(r.genes) for r in cut]))

    print(f"Dataset   : {dataset.name}, {panel.n_genes:,} genes")
    print(f"Field     : {args.field!r}")
    print(f"Cases     : {len(cases)} of "
          f"{len(dataset.split(args.split))} {args.split}")
    print(f"Hit the cap: {int(trunc.sum())} of {len(cases)}  "
          f"(capped median {int(np.median(lens[trunc])):,} genes, "
          f"rest {int(np.median(lens[~trunc])):,})")
    print()

    d1 = score(np.broadcast_to(mean_shift, truth.shape))
    d3_full, oracle_full, _ = score_at(10 ** 9)

    # -- descriptive: the two strata ------------------------------------
    print("Stratified by whether the case hit the cap (DESCRIPTIVE ONLY --")
    print("truncation is an outcome of generation, not an assignment, and the")
    print("two groups differ from the first token, so this does not isolate")
    print("the cap's effect):")
    print(f"  {'stratum':<22s} {'n':>4s} {'D3':>9s} {'D1':>9s} {'D3-D1':>9s}")
    for label, mask in (("hit the cap", trunc), ("stopped on its own", ~trunc)):
        if not mask.any():
            continue
        print(f"  {label:<22s} {int(mask.sum()):>4d} "
              f"{np.nanmean(d3_full[mask]):>+9.4f} "
              f"{np.nanmean(d1[mask]):>+9.4f} "
              f"{np.nanmean(d3_full[mask] - d1[mask]):>+9.4f}")
    print()

    # -- the experiment: sweep the cap ----------------------------------
    print("Prefix sweep -- every list longer than k cut to k, "
          "all cases rescored:")
    print(f"  {'cap k':>7s} {'median len':>11s} {'cut':>5s} "
          f"{'D3':>9s} {'oracle':>9s} {'D3 - D1':>22s}")
    rows = []
    grid = sorted(set(int(k) for k in args.grid))
    for k in grid:
        d3_k, or_k, cut_len = score_at(k)
        diff = paired_difference(d3_k, d1, n_boot=args.n_boot, seed=args.seed)
        n_cut = int((lens > k).sum())
        print(f"  {k:>7,d} {int(np.median(cut_len)):>11,d} {n_cut:>5d} "
              f"{np.nanmean(d3_k):>+9.4f} {np.nanmean(or_k):>+9.4f} "
              f"{str(diff):>22s}")
        rows.append({"k": k, "n_cut": n_cut,
                     "median_length": int(np.median(cut_len)),
                     "d3": float(np.nanmean(d3_k)),
                     "oracle": float(np.nanmean(or_k)),
                     "d3_minus_d1": diff.to_dict(),
                     "per_case_d3": d3_k.tolist()})
    print(f"  {'full':>7s} {int(np.median(lens)):>11,d} {0:>5d} "
          f"{np.nanmean(d3_full):>+9.4f} {np.nanmean(oracle_full):>+9.4f} "
          f"{str(paired_difference(d3_full, d1, n_boot=args.n_boot, seed=args.seed)):>22s}")
    print(f"  D1 (no ranking at all): {np.nanmean(d1):+.4f}")
    print()

    # -- is any budget better than the full list? ------------------------
    print("Each budget against the uncut list, paired over the same cases:")
    comparisons = {}
    for row in rows:
        k = row["k"]
        d3_k = np.array(row["per_case_d3"])
        comparisons[f"k{k}_vs_full"] = (
            paired_difference(d3_k, d3_full, n_boot=args.n_boot,
                              seed=args.seed),
            bootstrap_pvalue(d3_k - d3_full, n_boot=args.n_boot,
                             seed=args.seed))
    holm = holm_correct({k: p for k, (_, p) in comparisons.items()},
                        family_alpha=0.05)
    p_floor = 1.0 / (args.n_boot + 1)
    for name, (diff, _) in comparisons.items():
        h = holm[name]
        at_floor = h["p_raw"] <= p_floor
        print(f"  {name:<14s} {str(diff):>22s}  "
              f"p={'<' if at_floor else '='}{h['p_raw']:.4f}  "
              f"adjusted={h['p_adjusted']:.4f}  "
              f"{'REJECTED' if h['rejected'] else 'retained'}")
    if any(holm[n]["p_raw"] <= p_floor for n in comparisons):
        print(f"  A bootstrap p cannot fall below 1/(n_boot+1) = "
              f"{p_floor:.4g}, so a value at that floor means 'smaller "
              f"than\n  that', not a measured figure.")
    print()

    # The vs-D1 comparisons are their own family, and they need correcting
    # for a reason beyond bookkeeping: the budget that scores best is CHOSEN
    # by looking at the sweep, so quoting its interval uncorrected reports a
    # selection effect as a finding. With nine budgets the best of them beats
    # D1 by chance a good deal more often than one in twenty.
    print("Each budget against D1, Holm-corrected across the grid (the best "
          "budget is\n  selected by looking at these, so the uncorrected "
          "interval overstates it):")
    vs_d1_p = {}
    for row in rows:
        vs_d1_p[f"k{row['k']}_vs_d1"] = bootstrap_pvalue(
            np.array(row["per_case_d3"]) - d1, n_boot=args.n_boot,
            seed=args.seed)
    vs_d1_p["full_vs_d1"] = bootstrap_pvalue(d3_full - d1,
                                             n_boot=args.n_boot,
                                             seed=args.seed)
    holm_d1 = holm_correct(vs_d1_p, family_alpha=0.05)
    for name in vs_d1_p:
        h = holm_d1[name]
        at_floor = h["p_raw"] <= p_floor
        print(f"  {name:<16s} p={'<' if at_floor else '='}{h['p_raw']:.4f}  "
              f"adjusted={h['p_adjusted']:.4f}  "
              f"{'REJECTED' if h['rejected'] else 'retained'}")
    print()

    # -- what the best budget is worth when it is not chosen on the same
    #    cases it is scored on -----------------------------------------
    if args.cv_splits > 0 and len(rows) > 1:
        cv_rng = np.random.default_rng(args.seed)
        per_k = np.stack([np.asarray(r["per_case_d3"], dtype=float)
                          for r in rows])          # (n_budgets, n_cases)
        gain = per_k - d1[None, :]
        held, picked = [], []
        n = len(cases)
        for _ in range(args.cv_splits):
            order = cv_rng.permutation(n)
            a, b = order[: n // 2], order[n // 2:]
            # Chosen on A by the same criterion used above: best mean D3.
            k_star = int(np.nanargmax(np.nanmean(per_k[:, a], axis=1)))
            held.append(float(np.nanmean(gain[k_star, b])))
            picked.append(grid[k_star])
        held = np.array(held)
        in_sample = float(np.nanmax(np.nanmean(gain, axis=1)))
        print(f"De-biasing the best budget ({args.cv_splits} split-half "
              f"selections):")
        print(f"  in-sample best   D3 - D1 = {in_sample:+.4f}  "
              f"(budget chosen and scored on all {n} cases)")
        print(f"  held-out         D3 - D1 = {np.mean(held):+.4f}  "
              f"[{np.percentile(held, 2.5):+.4f}, "
              f"{np.percentile(held, 97.5):+.4f}] over splits")
        print(f"  selection bias            = "
              f"{in_sample - float(np.mean(held)):+.4f}")
        counts = {k: picked.count(k) for k in sorted(set(picked))}
        print("  budget chosen on the training half: "
              + ", ".join(f"{k:,}x{c}" for k, c in counts.items()))
        print("  The interval is spread across splits, not a confidence "
              "interval on\n  the population: each split scores only half "
              "the cases.")
        print()
        cv_result = {"splits": args.cv_splits,
                     "in_sample_best_gain": in_sample,
                     "held_out_mean_gain": float(np.mean(held)),
                     "held_out_lo": float(np.percentile(held, 2.5)),
                     "held_out_hi": float(np.percentile(held, 97.5)),
                     "selection_bias": in_sample - float(np.mean(held)),
                     "budgets_chosen": {str(k): c for k, c in counts.items()}}
    else:
        cv_result = None

    best = max(rows, key=lambda r: r["d3"])
    best_key = f"k{best['k']}_vs_full"
    if best["d3"] > float(np.nanmean(d3_full)) and \
            holm.get(best_key, {}).get("rejected", False):
        print(f"  A cap of {best['k']:,} genes scores HIGHER than the full "
              f"list. The\n  tail is costing the system accuracy, so the "
              f"8,192-token cap is\n  helping rather than hurting -- and the "
              f"caveat runs the opposite\n  way from how it was filed.")
    elif holm and not any(h["rejected"] for h in holm.values()):
        print("  No budget differs from the full list once Holm-corrected.")
        print("  Within this grid the tail neither helps nor hurts: the cap is")
        print("  not load-bearing for the headline number.")
    else:
        print("  Cutting the list changes the score. Read the sweep: the sign")
        print("  of the best budget's difference says which way the cap runs.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": dataset.name,
        "split": args.split,
        "perturbation_field": args.field,
        "cache": args.cache,
        "n_cases": len(cases),
        "n_truncated": int(trunc.sum()),
        "metric_definition_id": spec.definition_id,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "d1": float(np.nanmean(d1)),
        "d3_full": float(np.nanmean(d3_full)),
        "oracle_full": float(np.nanmean(oracle_full)),
        "strata": {
            "hit_the_cap": {
                "n": int(trunc.sum()),
                "d3_minus_d1": float(np.nanmean(d3_full[trunc] - d1[trunc]))
                if trunc.any() else None},
            "stopped_on_its_own": {
                "n": int((~trunc).sum()),
                "d3_minus_d1": float(np.nanmean(d3_full[~trunc] - d1[~trunc]))
                if (~trunc).any() else None},
        },
        "sweep": [{kk: vv for kk, vv in r.items() if kk != "per_case_d3"}
                  for r in rows],
        "vs_full": {name: {"difference": diff.to_dict(), **holm[name]}
                    for name, (diff, _) in comparisons.items()},
        "vs_d1_holm": holm_d1,
        "cross_validated_best_budget": cv_result,
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
