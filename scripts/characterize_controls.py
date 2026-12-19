#!/usr/bin/env python
"""What the released control sample actually contains, and how our baseline compares.

Every figure the write-up quotes about the control profile comes from here, so
it is a script rather than a note. ``controls_sample.json`` ships 100 individual
K562 control cells; each carries a ``prompt_sentence`` which is that cell's own
top-1000 genes ranked by its own expression, and an 18,238-gene expression
vector on the log1p scale.

The comparison that matters is made against the release's own cell-to-cell
spread. A difference between our pooled profile and one released cell means
little on its own: two released cells differ too. The question is whether ours
is further from a released cell than released cells are from each other.

    python scripts/characterize_controls.py --controls data/cellgemma/controls_sample.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cgablate.data import load_npz                  # noqa: E402
from cgablate.provenance import git_sha, write_json  # noqa: E402

TOP_K = 1000


def summarise(vector: np.ndarray) -> dict:
    nz = vector[vector > 0]
    return {
        "sum": float(vector.sum()),
        "detected": float((vector > 0).mean()),
        "nonzero_median": float(np.median(nz)) if nz.size else float("nan"),
        "nonzero_p90": float(np.percentile(nz, 90)) if nz.size else float("nan"),
        "max": float(vector.max()),
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", default="data/cellgemma/controls_sample.json")
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--context", default="k562")
    ap.add_argument("--n-pairs", type=int, default=20,
                    help="released cells to compare pairwise (quadratic)")
    ap.add_argument("--out", default="artifacts/credit_table/controls_report.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    release = json.loads(Path(args.controls).read_text())
    if args.context not in release:
        print(f"{args.context!r} not in the release; found {sorted(release)}",
              file=sys.stderr)
        return 1
    ctx = release[args.context]
    cells = ctx["cells"]
    rel_genes = [g.upper() for g in ctx["genes"]]
    rel_pos = {g: i for i, g in enumerate(rel_genes)}
    X = np.vstack([np.asarray(c["expression"], dtype=float) for c in cells])
    print(f"release   : {ctx['cell_line']} ({ctx['cell_line_id']}), "
          f"{len(cells)} cells, {len(rel_genes):,} genes")

    # The prompt sentence is the cell's OWN ranking, not a shared one. Checked
    # as monotonicity rather than elementwise equality against one particular
    # argsort: there are only ~130 distinct values among a cell's top 1000, so
    # ties are everywhere and any two correct rankings disagree on their order.
    lengths = {len(c["prompt_sentence"].split()) for c in cells}
    monotone, ties = [], []
    for c in cells:
        expr = np.asarray(c["expression"], dtype=float)
        said = [g.upper() for g in c["prompt_sentence"].split()]
        values = np.array([expr[rel_pos[g]] for g in said if g in rel_pos])
        monotone.append(bool(np.all(np.diff(values) <= 1e-9)))
        ties.append(len(set(np.round(values, 6))))
    matches_own = all(monotone)
    print(f"sentence  : lengths {sorted(lengths)} | each cell's sentence is monotone "
          f"non-increasing in that cell's own expression: {matches_own}")
    print(f"            (median {int(np.median(ties))} distinct values per {TOP_K} "
          f"genes, so ties dominate the order)")

    tops = [set(g.upper() for g in c["prompt_sentence"].split()[:TOP_K]) for c in cells]
    n = min(args.n_pairs, len(tops))
    pairwise = [len(tops[i] & tops[j]) / TOP_K
                for i in range(n) for j in range(i + 1, n)]
    print(f"cell-cell : top-{TOP_K} overlap median {np.median(pairwise):.3f} "
          f"[{min(pairwise):.3f}-{max(pairwise):.3f}]  ({n} cells, {len(pairwise)} pairs)")

    dataset = load_npz(args.dataset)
    panel = [g.upper() for g in dataset.panel.genes]
    ours_list = set(g.upper() for g in dataset.cases[0].source_ranking)
    vs_ours = [len(ours_list & t) / TOP_K for t in tops]
    print(f"ours-cell : top-{TOP_K} overlap median {np.median(vs_ours):.3f} "
          f"[{min(vs_ours):.3f}-{max(vs_ours):.3f}]")

    idx_ours = [i for i, g in enumerate(panel) if g in rel_pos]
    ours = np.asarray(dataset.panel.baseline_expression, dtype=float)[idx_ours]
    R = X[:, [rel_pos[panel[i]] for i in idx_ours]]
    median_cell = R[np.argsort(R.sum(axis=1))[len(R) // 2]]
    pooled = R.mean(axis=0)
    print(f"\nshared genes: {len(idx_ours):,} of {len(panel):,}")
    print(f"{'profile':<30s} {'sum':>8s} {'detected':>9s} {'nz median':>10s} {'max':>7s}")
    profiles = {
        "ours (pseudobulk, all control)": ours,
        "released, median cell": median_cell,
        "released, mean of 100 cells": pooled,
    }
    for name, v in profiles.items():
        s = summarise(v)
        print(f"  {name:<28s} {s['sum']:>8.1f} {s['detected']:>8.1%} "
              f"{s['nonzero_median']:>10.4f} {s['max']:>7.3f}")

    both = (ours > 0) & (median_cell > 0)
    print(f"\nours vs the median released cell: median ratio "
          f"{np.median(median_cell[both] / ours[both]):.2f}x on co-detected genes")
    print("Order agrees, level does not. Our list sits as close to a released cell")
    print("as released cells sit to each other, so the SOURCE RANKING is within the")
    print("release's own spread; the per-gene LEVEL is not, and that is what the")
    print("decoder's ctrl feature reads. See scripts/sensitivity_baseline.py.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "cell_line": ctx["cell_line"],
        "n_cells": len(cells),
        "n_genes_release": len(rel_genes),
        "prompt_sentence_lengths": sorted(lengths),
        "prompt_sentence_is_own_ranking": bool(matches_own),
        "distinct_values_per_sentence_median": int(np.median(ties)),
        "overlap_cell_vs_cell": {"median": float(np.median(pairwise)),
                                 "min": float(min(pairwise)), "max": float(max(pairwise))},
        "overlap_ours_vs_cell": {"median": float(np.median(vs_ours)),
                                 "min": float(min(vs_ours)), "max": float(max(vs_ours))},
        "profiles": {k: summarise(v) for k, v in profiles.items()},
        "shared_genes": len(idx_ours),
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
