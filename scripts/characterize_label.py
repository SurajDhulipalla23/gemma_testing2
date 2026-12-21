#!/usr/bin/env python
"""Is the perturbation field label load-bearing? A read-only probe.

Norman is CRISPR **activation**; the model card documents exactly one genetic
field label, ``Gene knockdown:``, and applies it to genetic perturbations as a
class. So every generation in this project has told the model "knockdown" about
an activation experiment. This script asks, from cached generations alone,
whether that label is doing any work.

The probe is the **perturbed gene itself**. Under CRISPRa the targeted gene goes
up almost by construction, so it is the one gene where a knockdown label and the
truth disagree maximally. If the label governs direction, the model should name
the perturbed gene as *down*; if the label is inert, it should name it as *up*
and agree with truth.

The probe lives in :mod:`cgablate.eval.label`. Two facts make it sharp rather
than suggestive, and both are checked there and in ``tests/test_label.py``:

* The knowledge-graph "sentences" carry no directional information. They are
  edge lists of ``GENE functional PARTNER`` lines -- not prose -- and not one of
  the 19,881 entries contains "knockdown", "activation", "overexpress",
  "repress" or any cognate. So the label is the **only** token in the entire
  prompt that states which direction the perturbation goes.
* The shipped decoder cannot carry the distinction either. Its features are
  ``[is_up, rank, n_up, n_down] + task_one_hot(8) + baseline`` and the task
  one-hot indexes a *decoding* task, not a perturbation type. Direction can
  therefore only enter through the LM, conditioned on the prompt text.

Nothing here runs the LM, so it costs nothing and can be re-run against any
cache.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import load_npz
from cgablate.eval.label import directional_entries, probe, summarise
from cgablate.pipeline.cache import GenerationCache
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS, GENETIC_FIELD,
                                            LABEL_IMPLIES_UP,
                                            load_kg_sentences,
                                            with_kg_descriptions)
from cgablate.pipeline.prompt import render
from cgablate.provenance import git_sha, write_json

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cache", default="artifacts/generations/norman_full.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--field", default=GENETIC_FIELD, choices=list(CANDIDATE_FIELDS),
                    help="the label the cache was generated under; the prompt "
                         "hash includes it")
    ap.add_argument("--out", default="artifacts/credit_table/label_probe.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cache = GenerationCache(args.cache)
    if len(cache) == 0:
        print(f"No generations in {args.cache}.", file=sys.stderr)
        return 1

    dataset = load_npz(args.dataset)
    kg = load_kg_sentences(Path(args.model_dir) / "kg_sentences.json")
    directional = directional_entries(kg)
    dataset, _ = with_kg_descriptions(dataset, kg, field=args.field,
                                      skip_missing=True)
    panel = dataset.panel

    cases, rankings = [], []
    for case in dataset.split(args.split):
        gen = cache.get(render(case, dataset, warn_unverified=False).prompt_hash)
        if gen is not None:
            cases.append(case)
            rankings.append(gen.ranking)
    if not cases:
        print(f"No cached generation matches a prompt rendered with "
              f"{args.field!r}. Pass the --field the cache was made under.",
              file=sys.stderr)
        return 1

    print(f"Field     : {args.field!r}")
    print(f"Cases     : {len(cases)} of {len(dataset.split(args.split))} "
          f"{args.split}")
    print()
    print(f"Knowledge-graph entries mentioning perturbation direction: "
          f"{len(directional)} of {len(kg):,}")
    if not directional:
        print("  None. The entries are functional-interaction edge lists, so the")
        print("  field label is the only part of the prompt that states which")
        print("  direction the perturbation goes.")
    print()

    result = probe(cases, rankings, panel)
    s = summarise(result["slots"])

    print(f"Perturbed-gene slots      : {s['slots']} "
          f"({s['in_panel']} in the panel)")
    print(f"  named by the model      : {s['named']} "
          f"({s['named_fraction']:.0%} of in-panel)")
    print()
    print("TRUTH -- the perturbed gene's own log-fold change:")
    print(f"  up   : {s['truth_up_fraction']:.0%}   "
          f"median LFC {s['truth_median_lfc']:+.3f}")
    print("  CRISPRa raises the targeted gene, so this is the direction the")
    print("  documented 'Gene knockdown:' label gets wrong.")
    if "model_up_fraction" in s:
        print()
        print(f"MODEL -- sign it gave the perturbed gene under {args.field!r}:")
        print(f"  up   : {s['model_up']} of {s['named']} "
              f"({s['model_up_fraction']:.0%})")
        print(f"  down : {s['model_down']} of {s['named']}")
        print(f"  agrees with truth : {s['sign_agreement']:.0%}")
        print(f"  median position in the emitted list: "
              f"{s['median_position']:.0f}")
        print()
        # What the label itself asserts about the perturbed gene. Reading the
        # up fraction without this is how an earlier version of this block
        # reported 95% up under 'Gene activation:' as the model DEFYING its
        # label, when up is exactly what that label implies. The same number
        # means opposite things in the two frames, so the frame has to be
        # named before the number is interpreted.
        implies_up = LABEL_IMPLIES_UP[args.field]
        follows_label = (s["model_up_fraction"] if implies_up
                         else 1.0 - s["model_up_fraction"])
        print(f"  {args.field!r} implies the gene goes "
              f"{'UP' if implies_up else 'DOWN'}; the model agrees")
        print(f"  with the label on {follows_label:.0%} of named slots.")
        print()
        if implies_up:
            # Label and biology point the same way, so agreement with one is
            # agreement with the other. This cache alone cannot separate them.
            print("  Here the label agrees with the biology, so this probe")
            print("  cannot tell the two apart -- a high up fraction is")
            print("  consistent with the model reading the label AND with it")
            print("  ignoring the label. Only the paired contrast across both")
            print("  labels separates them (scripts/score_label.py).")
        elif s["model_up_fraction"] >= 0.75:
            print("  The model calls the perturbed gene UP despite being told")
            print(f"  {args.field!r}. On this probe the label does not govern")
            print("  direction: the model reads it from the perturbation's own")
            print("  identity and the cell context, not from the label.")
        elif s["model_up_fraction"] <= 0.25:
            print("  The model follows the label rather than the biology. The")
            print("  label IS load-bearing and the documented one is wrong for")
            print("  this dataset; the reference condition is misspecified.")
        else:
            print("  Mixed: the label neither clearly governs direction nor is")
            print("  clearly inert. A paired contrast across labels is needed")
            print("  (scripts/score_label.py).")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": dataset.name,
        "split": args.split,
        "perturbation_field": args.field,
        "cache": args.cache,
        "n_cases": len(cases),
        "kg_entries": len(kg),
        "kg_directional_entries": len(directional),
        "summary": s,
        "slots": result["slots"],
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
