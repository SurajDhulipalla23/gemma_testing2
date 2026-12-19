#!/usr/bin/env python
"""How much does the D3 result depend on the control profile's scale?

The released ``controls_sample.json`` ships 100 individual K562 control cells,
each carrying a ``prompt_sentence`` that is that cell's own top-1000 genes
ranked by its own expression. Our panel's ``baseline_expression`` is instead a
pseudobulk profile pooled over all 9,702 control cells. The two agree on
*order* -- our top-1000 overlaps a released cell by 0.685, which is what two
released cells score against each other (0.692) -- but not on *level*: the
released cells detect ~32% of genes with a median nonzero of ~0.51, while the
pooled profile detects 76.8% with a median nonzero of 0.073.

That level matters, and asymmetrically. The shipped decoder's negative branch
is ``ctrl_safe * (exp(x / ctrl_safe) - 1)``, which is bounded below by
``-ctrl``: a prediction can never push expression below zero. Too small a
``ctrl`` therefore compresses **down-regulation predictions only**. D1 does not
pass through the decoder at all -- it is the mean shift broadcast -- so a
baseline that is too small moves D3, the floor and the oracle while leaving D1
fixed. If the headline ``D3 - D1`` is an artifact of baseline scale, that is
the mechanism, and this sweep is how it shows up.

The sweep scales only the ctrl feature the decoder reads. Targets, mean shift,
generations and rankings are held fixed, so what moves is attributable to the
decoder input and nothing else.

    python scripts/sensitivity_baseline.py --cache artifacts/generations/norman_full.jsonl
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cgablate.data import load_npz                                   # noqa: E402
from cgablate.decoder import ShippedExpressionDecoder                # noqa: E402
from cgablate.eval import PearsonDeltaSpec, paired_difference, pearson_delta  # noqa: E402
from cgablate.nulls import random_ranking                            # noqa: E402
from cgablate.pipeline.cache import GenerationCache                  # noqa: E402
from cgablate.pipeline.perturbation import load_kg_sentences, with_kg_descriptions  # noqa: E402
from cgablate.pipeline.prompt import render                          # noqa: E402
from cgablate.provenance import git_sha, write_json                  # noqa: E402
from cgablate.types import GeneRanking                               # noqa: E402

DEFAULT_SCALES = (1.0, 2.0, 4.0, 7.0, 10.0)


def scaled_panel(panel, factor: float):
    """The same panel with its baseline expression multiplied by ``factor``."""
    return dataclasses.replace(
        panel,
        baseline_expression=np.asarray(panel.baseline_expression, dtype=float) * factor,
        _index={},
    )


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--cache", default="artifacts/generations/norman_full.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--scales", type=float, nargs="+", default=list(DEFAULT_SCALES))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/credit_table/baseline_sensitivity.json")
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
    dataset, _ = with_kg_descriptions(dataset, kg, skip_missing=True)
    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = dataset.panel
    mean_shift = decoder.released_mean_shift(panel)

    cases, rankings = [], []
    for case in dataset.split(args.split):
        gen = cache.get(render(case, dataset, warn_unverified=False).prompt_hash)
        if gen is not None:
            cases.append(case)
            rankings.append(gen.ranking)
    if not cases:
        print("No cached generation matches any current prompt hash.", file=sys.stderr)
        return 1

    truth = np.stack([c.true_lfc for c in cases])
    spec = PearsonDeltaSpec(definition_id="baseline-sensitivity-lfc")
    decoder.bind_mean_shift(mean_shift)

    # Drawn once, outside the sweep: the floor must be the SAME random ranking
    # at every scale, or the sweep measures new draws as well as new scales.
    rng = np.random.default_rng(args.seed)
    oracle_rs, floor_rs = [], []
    for case, r in zip(cases, rankings):
        oracle_rs.append(GeneRanking.from_lfc(
            np.asarray(case.true_lfc) - mean_shift, panel, k=len(r.genes)))
        n_up, n_down = r.sign_counts
        floor_rs.append(random_ranking(panel, n_up, n_down, rng))

    base = np.asarray(panel.baseline_expression, dtype=float)
    nz = base[base > 0]
    print(f"Cases     : {len(cases)} of {len(dataset.split(args.split))}")
    print(f"Baseline  : detected {(base > 0).mean():.1%}, median nonzero "
          f"{np.median(nz):.4f}")
    print("A released K562 control cell detects ~32% at median nonzero ~0.51, so")
    print("the scale that matches one is around 7x. D1 never passes through the")
    print("decoder, so it is fixed across the sweep by construction.\n")

    # D1 is the mean shift broadcast: no decoder, therefore no ctrl, therefore
    # no scale dependence. Computed once and asserted to be exactly that.
    d1 = pearson_delta(np.broadcast_to(mean_shift, truth.shape), truth, spec,
                       warn_unverified=False)

    print(f"{'scale':>6s} {'D1':>9s} {'floor':>9s} {'D3':>9s} {'oracle':>9s}"
          f" {'D3-D1':>9s} {'95% CI':>22s} {'honest':>8s}")
    rows = []
    for factor in args.scales:
        p = scaled_panel(panel, factor)
        d3 = pearson_delta(decoder.predict(rankings, p), truth, spec,
                           warn_unverified=False)
        orc = pearson_delta(decoder.predict(oracle_rs, p), truth, spec,
                            warn_unverified=False)
        flr = pearson_delta(decoder.predict(floor_rs, p), truth, spec,
                            warn_unverified=False)
        d3_d1 = paired_difference(d3, d1, n_boot=args.n_boot, seed=args.seed)
        or_d1 = paired_difference(orc, d1, n_boot=args.n_boot, seed=args.seed)
        honest = d3_d1.point / or_d1.point if or_d1.point else float("nan")
        print(f"{factor:>6.1f} {np.nanmean(d1):>+9.4f} {np.nanmean(flr):>+9.4f} "
              f"{np.nanmean(d3):>+9.4f} {np.nanmean(orc):>+9.4f} "
              f"{d3_d1.point:>+9.4f} [{d3_d1.lo:>+8.4f},{d3_d1.hi:>+8.4f}] "
              f"{honest:>8.3f}")
        rows.append({
            "scale": factor,
            "d1": float(np.nanmean(d1)), "floor": float(np.nanmean(flr)),
            "d3": float(np.nanmean(d3)), "oracle": float(np.nanmean(orc)),
            "d3_minus_d1": d3_d1.to_dict(), "oracle_minus_d1": or_d1.to_dict(),
            "honest_fraction": float(honest),
        })

    signs = {r["d3_minus_d1"]["point"] < 0 for r in rows}
    excl = all(r["d3_minus_d1"]["hi"] < 0 for r in rows)
    print()
    if len(signs) == 1 and signs == {True} and excl:
        print("D3 stays below D1 at every scale, with the interval excluding zero")
        print("throughout: the headline result is not an artifact of baseline scale.")
    elif len(signs) > 1:
        print("D3 - D1 CHANGES SIGN across the sweep: the headline result depends on")
        print("the control profile's scale and must not be reported without it.")
    else:
        print("D3 stays below D1 but the interval does not exclude zero at every")
        print("scale: the direction survives, the significance does not.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": dataset.name,
        "n_cases": len(cases),
        "decoder_checkpoint": decoder.info.checkpoint_hash,
        "metric_definition": spec.definition_id,
        "baseline_detected": float((base > 0).mean()),
        "baseline_median_nonzero": float(np.median(nz)),
        "scales": rows,
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
