#!/usr/bin/env python
"""D3: score the real LM's generations through the released decoder.

This is the first arm that measures the actual two-stage system rather than a
bound on it. It takes cached generations from ``scripts/generate.py``, runs each
ranking through the shipped ``ExpressionDecoder``, and places the result between
the references that bracket it:

    D1      the in-prompt mean shift alone, no ranking at all
    floor   a random ranking of the same size and sign balance (D6-as-specified)
    D3      the real generation
    oracle  the true DE ranking (D7)

**Every comparison is paired over the same cases.** A generation pass may cover
only part of the split, and comparing a 20-case D3 against a 130-case oracle
would attribute the difference between two case samples to the LM. So the
oracle, floor and D1 are all recomputed on exactly the cases that have
generations, and the count is printed.

Two credit fractions are reported, because the spec's denominator turns out not
to mean what it was meant to mean:

    spec    (D3 - floor)  / (oracle - floor)
    honest  (D3 - D1)     / (oracle - D1)

A random ranking scores *below* D1 (see prereg/deviations.md): it does not leave
the mean-shift baseline alone, it corrupts it, because every named gene receives
a residual. So ``floor`` measures corruption rather than ignorance, and using it
as the zero point inflates the numerator and the denominator together. D1 -- the
system given no ranking at all -- is the honest no-information reference. Both
are printed so the spec's own figure stays visible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from cgablate.data import load_npz
from cgablate.decoder import ShippedExpressionDecoder
from cgablate.eval import PearsonDeltaSpec, paired_difference, pearson_delta
from cgablate.eval.bootstrap import bootstrap_pvalue, holm_correct
from cgablate.nulls import random_ranking
from cgablate.pipeline.cache import GenerationCache
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS, GENETIC_FIELD,
                                           load_kg_sentences,
                                           with_kg_descriptions)
from cgablate.pipeline.prompt import render
from cgablate.provenance import git_sha, write_json
from cgablate.types import GeneRanking


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cache", default="artifacts/generations/norman_ref.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--field", default=GENETIC_FIELD, choices=list(CANDIDATE_FIELDS),
                    help="perturbation field label the cache was generated "
                         "under. The prompt hash includes it, so scoring an "
                         "activation-label cache with the default label "
                         "matches nothing rather than matching wrongly")
    ap.add_argument("--cap", type=int, default=None,
                    help="cut every generated list to this many genes before "
                         "scoring. The default, no cap, is the published "
                         "configuration: the model generates to end-of-turn or "
                         "the 8,192-token limit. A cap is NOT what the card "
                         "reports -- see scripts/score_truncation.py, where "
                         "the tail turns out to cost the system accuracy -- so "
                         "it answers 'how good could this be' rather than "
                         "'what does the card report'")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/credit_table/d3_shipped.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)

    # Checked first, and cheaply: without generations there is nothing to score,
    # and loading a 17k-gene dataset and a decoder to discover that wastes time
    # and reports the wrong problem.
    cache = GenerationCache(args.cache)
    if len(cache) == 0:
        print(f"No generations in {args.cache}. Run scripts/generate.py first.",
              file=sys.stderr)
        return 1

    dataset = load_npz(args.dataset)
    kg = load_kg_sentences(Path(args.model_dir) / "kg_sentences.json")
    dataset, _ = with_kg_descriptions(dataset, kg, field=args.field, skip_missing=True)
    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = dataset.panel
    mean_shift = decoder.released_mean_shift(panel)

    # Match generations to cases by prompt hash, so a generation made from a
    # DIFFERENT prompt for the same case can never be silently picked up.
    cases, rankings = [], []
    for case in dataset.split(args.split):
        prompt = render(case, dataset, warn_unverified=False)
        gen = cache.get(prompt.prompt_hash)
        if gen is not None:
            cases.append(case)
            rankings.append(gen.ranking)
    if not cases:
        print("No cached generation matches any current prompt hash. The prompt "
              "changed since the generations were made; regenerate.", file=sys.stderr)
        return 1

    # Applied here, before any arm is built, so the floor's sign balance and
    # the oracle's length both follow the CUT list. Matching them to the uncut
    # one would hand the references a budget the generation does not have.
    uncut_lens = np.array([len(r.genes) for r in rankings])
    if args.cap is not None:
        rankings = [r.truncate_at(args.cap) for r in rankings]

    revisions = {cache.get(render(c, dataset, warn_unverified=False).prompt_hash)
                 .model_revision for c in cases}
    truth = np.stack([c.true_lfc for c in cases])

    spec_lfc = PearsonDeltaSpec(definition_id="d3-shipped-lfc")
    spec_res = PearsonDeltaSpec(definition_id="d3-shipped-residual",
                                delta_definition="vs_control")

    def score(preds):
        return {
            "lfc": pearson_delta(preds, truth, spec_lfc, warn_unverified=False),
            "residual": pearson_delta(preds, truth, spec_res, control=mean_shift,
                                      warn_unverified=False),
        }

    # The decoder predicts a residual relative to the mean-shift baseline, and
    # takes one baseline per ranking. Every arm here shares the released one.
    decoder.bind_mean_shift(mean_shift)

    def predict(rs):
        return decoder.predict(rs, panel)

    print(f"Dataset   : {dataset.name}, {panel.n_genes:,} genes")
    print(f"Field     : {args.field!r}")
    print(f"Generations: {len(cases)} of {len(dataset.split(args.split))} "
          f"{args.split} cases  (all comparisons paired on these {len(cases)})")
    print(f"Revision  : {', '.join(sorted(revisions))}")
    if args.cap is None:
        print("Cap       : none -- the published configuration")
    else:
        print(f"Cap       : {args.cap:,} genes "
              f"({int((uncut_lens > args.cap).sum())} of {len(cases)} lists "
              f"cut). NOT the published configuration.")
    lens = np.array([len(r.genes) for r in rankings])
    ups = np.array([r.sign_counts[0] for r in rankings])
    print(f"List length: median {int(np.median(lens)):,} "
          f"[{lens.min():,}-{lens.max():,}] | up fraction "
          f"{ups.sum()/max(1, lens.sum()):.1%}\n")

    # The reference points, all on the same cases.
    d1 = score(np.broadcast_to(mean_shift, truth.shape))
    d3 = score(predict(rankings))
    # D2 -- the spec's "key arm": the decoder fed the mean-shift ranking the
    # prompt already carries, LM bypassed entirely. Its input is identical for
    # every case (the mean shift is dataset-wide), so it carries exactly zero
    # perturbation-specific signal while still being a real, well-formed
    # decoder input. That makes it the floor Sec. 1.1 actually defines -- "the
    # metric achievable when the decoder's input carries no
    # perturbation-specific signal" -- unlike the random-ranking floor, which
    # corrupts the input rather than merely uninforming it.
    # The cap applies to D2 as well. Its ranking is 1,000 genes, and leaving it
    # uncut while D3 is capped would compare three arms at three different
    # budgets -- which the truncation sweep shows is worth more than the effect
    # being measured, and would flatter D3 by penalising its own floor.
    d2_rankings = [c.mean_shift for c in cases]
    if args.cap is not None:
        d2_rankings = [r.truncate_at(args.cap) for r in d2_rankings]
    d2 = score(predict(d2_rankings))
    oracle_rs, floor_rs = [], []
    for case, r in zip(cases, rankings):
        residual = np.asarray(case.true_lfc) - mean_shift
        # The oracle is matched to this case's OWN generated list length, so the
        # ceiling is the best the decoder could do with a list of that size --
        # not with a differently sized one.
        o = GeneRanking.from_lfc(residual, panel, k=len(r.genes))
        oracle_rs.append(o)
        n_up, n_down = r.sign_counts
        floor_rs.append(random_ranking(panel, n_up, n_down, rng))
    oracle = score(predict(oracle_rs))
    floor = score(predict(floor_rs))

    print(f"{'arm':<28s} {'Pearson d (LFC)':>16s} {'residual':>12s}")
    for name, s in [("D1  mean shift only", d1), ("floor  random ranking", floor),
                    ("D2  decoder(mean-shift)", d2),
                    ("D3  real generation", d3), ("oracle  true DE ranking", oracle)]:
        res = np.nanmean(s["residual"]) if np.any(np.isfinite(s["residual"])) else np.nan
        res_txt = f"{res:+.4f}" if np.isfinite(res) else "   undef"
        print(f"  {name:<26s} {np.nanmean(s['lfc']):>+15.4f} {res_txt:>12s}")

    print(f"\nPaired differences over {len(cases)} cases (LFC):")
    d3_vs_d1 = paired_difference(d3["lfc"], d1["lfc"], n_boot=args.n_boot, seed=args.seed)
    or_vs_d1 = paired_difference(oracle["lfc"], d1["lfc"], n_boot=args.n_boot, seed=args.seed)
    d3_vs_fl = paired_difference(d3["lfc"], floor["lfc"], n_boot=args.n_boot, seed=args.seed)
    or_vs_fl = paired_difference(oracle["lfc"], floor["lfc"], n_boot=args.n_boot, seed=args.seed)
    d3_vs_d2 = paired_difference(d3["lfc"], d2["lfc"], n_boot=args.n_boot, seed=args.seed)
    or_vs_d2 = paired_difference(oracle["lfc"], d2["lfc"], n_boot=args.n_boot, seed=args.seed)
    print(f"  D3     - D2     : {d3_vs_d2}   <-- over the honest floor")
    print(f"  oracle - D2     : {or_vs_d2}")
    print(f"  D3     - D1     : {d3_vs_d1}")
    print(f"  oracle - D1     : {or_vs_d1}")
    print(f"  D3     - floor  : {d3_vs_fl}")
    print(f"  oracle - floor  : {or_vs_fl}")

    # Sec. 0 rule 4 and Sec. 7.3: four comparisons in one arm family is four
    # chances to find something, so the family is corrected rather than each
    # interval read on its own. The comparison that carries the hypothesis is
    # D3 - D1, and it has to survive the correction to be worth reporting.
    diffs = {
        "d3_vs_d1": np.asarray(d3["lfc"], dtype=float) - np.asarray(d1["lfc"], dtype=float),
        "oracle_vs_d1": np.asarray(oracle["lfc"], dtype=float) - np.asarray(d1["lfc"], dtype=float),
        "d3_vs_floor": np.asarray(d3["lfc"], dtype=float) - np.asarray(floor["lfc"], dtype=float),
        "oracle_vs_floor": np.asarray(oracle["lfc"], dtype=float) - np.asarray(floor["lfc"], dtype=float),
    }
    pvalues = {k: bootstrap_pvalue(v, n_boot=args.n_boot, seed=args.seed)
               for k, v in diffs.items()}
    holm = holm_correct(pvalues, family_alpha=0.05)
    print("\nHolm-Bonferroni within the arm family (4 comparisons, alpha=0.05):")
    floor_p = 1.0 / (args.n_boot + 1)
    for key in diffs:
        h = holm[key]
        at_floor = h["p_raw"] <= floor_p
        print(f"  {key:<16s} p={'<' if at_floor else '='}{h['p_raw']:.4f}  "
              f"adjusted={h['p_adjusted']:.4f}  "
              f"{'REJECTED' if h['rejected'] else 'not rejected'}")
    if any(holm[k]["p_raw"] <= floor_p for k in diffs):
        print(f"  A bootstrap p-value cannot go below 1/(n_boot+1) = {floor_p:.4g}, so a")
        print(f"  value at that floor means 'smaller than {floor_p:.4g}', not a measured")
        print("  figure. Raise --n-boot to resolve it further.")

    def fraction(num, den):
        return float(num.point / den.point) if den.point else float("nan")

    honest = fraction(d3_vs_d1, or_vs_d1)
    spec_f = fraction(d3_vs_fl, or_vs_fl)
    d2_f = fraction(d3_vs_d2, or_vs_d2)
    print("\nLM credit fraction -- how much of the decoder's expressible range the")
    print("real generation actually realises:")
    print(f"  D2-floor (D3-D2)/(oracle-D2)      : {d2_f:.3f}   <-- Sec. 1.1")
    print(f"  honest  (D3-D1)/(oracle-D1)       : {honest:.3f}")
    print(f"  spec    (D3-floor)/(oracle-floor) : {spec_f:.3f}")
    print("  The spec denominator starts from a CORRUPTED baseline, not an")
    print("  uninformed one, so it flatters the LM. Read the honest figure.")

    if d3_vs_d1.hi < 0:
        print("\n  NOTE: D3 is BELOW D1 -- the real generation scores WORSE than")
        print("        supplying no ranking at all. The ranking is actively costly.")
        if not holm["d3_vs_d1"]["rejected"]:
            print("        That difference does NOT survive Holm correction across the")
            print("        four comparisons, so read it as a point estimate only.")
    elif d3_vs_d1.lo > 0:
        print("\n  D3 beats D1: the generation carries information the mean shift "
              "lacks.")
    else:
        print("\n  D3 vs D1 straddles zero: on this many cases the generation is not"
              "\n  distinguishable from supplying no ranking at all.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": dataset.name,
        "split": args.split,
        "perturbation_field": args.field,
        "n_cases": len(cases),
        "n_cases_in_split": len(dataset.split(args.split)),
        "cap": args.cap,
        "is_published_configuration": args.cap is None,
        "n_lists_cut": int((uncut_lens > args.cap).sum())
        if args.cap is not None else 0,
        "model_revisions": sorted(revisions),
        "decoder_checkpoint": decoder.info.checkpoint_hash,
        "metric_definitions": [spec_lfc.definition_id, spec_res.definition_id],
        "holm_bonferroni": holm,
        "list_length": {"median": int(np.median(lens)), "min": int(lens.min()),
                        "max": int(lens.max())},
        "arms": {
            name: {"lfc": float(np.nanmean(s["lfc"])),
                   "residual": (float(np.nanmean(s["residual"]))
                                if np.any(np.isfinite(s["residual"])) else None)}
            for name, s in [("d1", d1), ("floor", floor), ("d2", d2),
                            ("d3", d3), ("oracle", oracle)]
        },
        "paired": {"d3_minus_d1": d3_vs_d1.to_dict(),
                   "oracle_minus_d1": or_vs_d1.to_dict(),
                   "d3_minus_floor": d3_vs_fl.to_dict(),
                   "oracle_minus_floor": or_vs_fl.to_dict(),
                   "d3_minus_d2": d3_vs_d2.to_dict(),
                   "oracle_minus_d2": or_vs_d2.to_dict()},
        "credit_fraction": {"honest": honest, "spec": spec_f,
                            "d2_floor": d2_f},
        "caveats": [
            "control profile pools all control cells; the released controls look "
            "like single deep cells, and normalise-then-log1p is not invariant to "
            "pooling depth",
            "generations truncate at max_new_tokens=8192 with an all-up tail, so "
            "n_up/n_down reflect where generation stopped",
            f"perturbation field label for CRISPRa is undocumented; this run "
            f"used {args.field!r}",
        ],
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
