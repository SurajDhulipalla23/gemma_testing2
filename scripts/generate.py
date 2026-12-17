#!/usr/bin/env python
"""Run the frozen reference LM over rendered prompts and cache the generations.

This is Stage 1. It produces the ranked gene lists that every decoder-running
arm consumes, so it is deliberately boring: render the reference prompt, call
the model under the card's own inference settings, parse, cache, and report
honestly on what came back.

Two things it measures besides the generations themselves:

* **Throughput**, because the full D3 run is the expensive step of the whole
  project and the cost should be known before it is committed to rather than
  discovered half way through.
* **Parse health**, because a ranked list that parses to nothing is scored as
  an empty ranking, which is a silent zero rather than an error.

Generations are keyed by prompt hash, so re-running is free for cases already
done and a changed prompt invalidates exactly the cases it should.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cgablate.data import load_npz
from cgablate.pipeline.cache import GenerationCache
from cgablate.pipeline.lm import CachingBackend, HuggingFaceBackend
from cgablate.pipeline.perturbation import (
    CANDIDATE_FIELDS,
    GENETIC_FIELD,
    load_kg_sentences,
    with_kg_descriptions,
)
from cgablate.pipeline.prompt import render
from cgablate.provenance import git_sha, write_json


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cache", default="artifacts/generations/norman.jsonl")
    ap.add_argument("--split", default="test", choices=["train", "test", "all"])
    ap.add_argument("--limit", type=int, default=4,
                    help="cases to generate; the default is a smoke test, not a run")
    ap.add_argument("--sample", default="random", choices=["random", "head"],
                    help="how to pick a partial pass. 'head' takes the split in "
                         "order, which is ALPHABETICAL by perturbation and so "
                         "clusters cases into a few gene neighbourhoods; 'random' "
                         "draws without replacement and is the default for that "
                         "reason")
    ap.add_argument("--field", default=GENETIC_FIELD, choices=list(CANDIDATE_FIELDS),
                    help="perturbation field label (the CRISPRa gap; see "
                         "cgablate.pipeline.perturbation)")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--greedy", action="store_true",
                    help="deviate from the card's do_sample=True; recorded as such")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="artifacts/generations/run_report.json")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    kg_path = Path(args.model_dir) / "kg_sentences.json"

    dataset = load_npz(args.dataset)
    kg = load_kg_sentences(kg_path)
    dataset, dropped = with_kg_descriptions(dataset, kg, field=args.field,
                                            skip_missing=True)
    cases = list(dataset.cases if args.split == "all" else dataset.split(args.split))
    print(f"dataset   : {dataset.name}  panel={dataset.panel.n_genes:,} genes")
    print(f"cases     : {len(cases)} in split {args.split!r}"
          f"  ({len(dropped)} dropped for absent kg sentences)")
    print(f"field     : {args.field!r}")

    # A partial pass must be a sample of the split, not its alphabetical head.
    # The first 20 Norman cases span only 8 distinct first genes (CBL alone
    # accounts for 6), so they are gene neighbourhoods rather than independent
    # draws -- and the bootstrap over perturbations assumes exchangeable draws.
    if args.limit and args.limit < len(cases):
        if args.sample == "random":
            idx = np.random.default_rng(args.seed).choice(
                len(cases), size=args.limit, replace=False)
            selected = [cases[i] for i in sorted(idx)]
        else:
            selected = cases[: args.limit]
        n_first = len({c.perturbation.split("+")[0] for c in selected})
        print(f"sample    : {args.sample}, {len(selected)} cases spanning "
              f"{n_first} distinct first genes")
    else:
        selected = cases
    prompts = [render(c, dataset, warn_unverified=False) for c in selected]
    print(f"generating: {len(prompts)} of {len(cases)}\n")

    print(f"loading model from {args.model_dir} ...", flush=True)
    t0 = time.time()
    backend = HuggingFaceBackend(
        model_id=args.model_dir,
        panel=dataset.panel,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=not args.greedy,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
    )
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in backend.model.parameters())
    print(f"  loaded in {load_s:,.1f} s | {n_params/1e9:.2f}B params "
          f"| device={next(backend.model.parameters()).device} "
          f"| dtype={next(backend.model.parameters()).dtype}")
    print(f"  sampling: do_sample={not args.greedy} temperature={args.temperature} "
          f"max_new_tokens={args.max_new_tokens} seed={args.seed}")
    # The card's snippet sets only temperature and max_new_tokens; top_k and
    # top_p come from the SHIPPED generation_config.json and apply regardless.
    # Leaving them at the shipped values is what matches the reference, so they
    # are recorded rather than overridden.
    gc = backend.model.generation_config
    effective = {"do_sample": not args.greedy, "temperature": args.temperature,
                 "top_k": gc.top_k, "top_p": gc.top_p,
                 "max_new_tokens": args.max_new_tokens, "seed": args.seed}
    print(f"  shipped  : top_k={gc.top_k} top_p={gc.top_p} "
          f"(from generation_config.json, not overridden)")
    print(f"  stop ids : {backend.eos_token_ids}\n")

    cache = GenerationCache(args.cache)
    cached = CachingBackend(backend=backend, cache=cache)

    rows, elapsed = [], []
    tok = backend.tokenizer
    for i, (case, prompt) in enumerate(zip(selected, prompts), 1):
        fresh = prompt.prompt_hash not in cache
        t = time.time()
        gen = cached.generate(prompt)
        dt = time.time() - t
        n_new = len(tok.encode(gen.raw_text, add_special_tokens=False))
        if fresh:
            elapsed.append((dt, n_new))
        up, down = gen.ranking.sign_counts
        in_panel = sum(1 for g in gen.ranking.genes if dataset.panel.maybe_index(g) is not None)
        rows.append({
            "case_id": case.case_id,
            "perturbation": case.perturbation,
            "cached": not fresh,
            "seconds": round(dt, 2),
            "new_tokens": n_new,
            "named": len(gen.ranking.genes),
            "up": up, "down": down,
            "in_panel": in_panel,
            "truncated": bool(gen.truncated),
        })
        print(f"  [{i}/{len(prompts)}] {case.perturbation:<22s} "
              f"{'cache' if not fresh else f'{dt:6.1f}s'} "
              f"| {n_new:>5,} tok | {len(gen.ranking.genes):>4} named "
              f"(+{up}/-{down}) | in-panel {in_panel:>4}"
              f"{' | TRUNCATED' if gen.truncated else ''}", flush=True)

    print()
    if elapsed:
        secs = np.array([e[0] for e in elapsed])
        toks = np.array([e[1] for e in elapsed])
        rate = toks.sum() / secs.sum()
        print(f"throughput over {len(secs)} fresh generations:")
        print(f"  {secs.mean():,.1f} s/case (median {np.median(secs):,.1f})"
              f" | {rate:,.1f} new tokens/s")
        n_all = len(cases)
        total_h = secs.mean() * n_all / 3600
        print(f"  a full {n_all}-case pass over split {args.split!r}: "
              f"~{total_h:,.1f} h at this rate")
        print(f"  D3 needs one pass; the P-arms need one each, so the prompt-arm "
              f"family is ~{total_h*5:,.1f} h")
    else:
        print("every case was already cached; no timing collected")

    named = np.array([r["named"] for r in rows])
    in_panel = np.array([r["in_panel"] for r in rows])
    print(f"\nparse health: {int((named == 0).sum())} of {len(rows)} parsed to an "
          f"EMPTY ranking (scored as a silent zero, not an error)")
    if named.sum():
        print(f"  named genes: median {int(np.median(named)):,} "
              f"| in-panel fraction {in_panel.sum()/max(1, named.sum()):.1%}")
    print(f"  truncated at the token cap: {sum(r['truncated'] for r in rows)}")

    write_json(args.out, {
        "git_sha": git_sha(),
        "model_revision": backend.model_revision,
        "dataset": dataset.name,
        "dataset_notes": dataset.notes,
        "split": args.split,
        "perturbation_field": args.field,
        "sampling": effective,
        "n_params": int(n_params),
        "load_seconds": round(load_s, 1),
        "cases": rows,
        "dropped_for_absent_kg": dropped,
    })
    print(f"\nWrote {args.out}")
    print(f"Generations cached at {args.cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
