#!/usr/bin/env python
"""Rebuild the Norman dataset with a per-cell ``Source:`` ranking.

The Phase 0 reproduction gate has not cleared: this harness reproduces the
model card's Norman baseline column (+0.5425 against 0.53 +/- 0.05) but not its
CellGemma column (+0.4688 against 0.74 +/- 0.02). Since both rows share the
adapter, the gene panel, the split and the metric definition, the discrepancy
is in Stage-1 generation -- and the largest known difference between this
harness's prompt and the card's is the ``Source:`` field. The card conditions
on one control cell; every generation here so far used a single *pooled*
control profile, identical across all 236 perturbations.

This script writes a new dataset whose ``source_ranking`` differs per case,
drawn from the real negative-control cells of the GEO release. Nothing else
changes, and the existing dataset is left alone: ``render`` reads
``case.source_ranking``, so the prompt hash moves on its own and the new
generations cannot collide with the cached pooled-Source ones.

What this does *not* do is match the released sentences exactly -- the release's
tie order is not a function of the released data. See
``cgablate.data.percell`` for the evidence and for what it costs (our rendering
of a given cell shares 0.929 of its genes with the release's rendering of that
same cell; two real cells share 0.529 with each other).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import load_npz, save_npz  # noqa: E402
from cgablate.data.adapters.norman import (NormanPreprocessing,  # noqa: E402
                                           _row_normalise, read_geo_counts)
from cgablate.data.percell import (TIE_BREAK, choose_cell,  # noqa: E402
                                   control_cell_mask, render_source)
from cgablate.provenance import git_sha, write_json  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz",
                    help="the pooled-Source dataset to start from")
    ap.add_argument("--geo-dir", default="data/norman")
    ap.add_argument("--out", default="artifacts/datasets/norman_percell.npz")
    ap.add_argument("--report", default="artifacts/datasets/percell_report.json")
    ap.add_argument("--k", type=int, default=1000,
                    help="Source list length; the release uses 1,000")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    prep = NormanPreprocessing()

    dataset = load_npz(args.dataset)
    panel = dataset.panel
    pooled = dataset.cases[0].source_ranking
    distinct_before = len({tuple(c.source_ranking) for c in dataset.cases})
    print(f"Dataset   : {dataset.name}, {panel.n_genes:,} genes, "
          f"{len(dataset.cases)} cases")
    print(f"Source now: {distinct_before} distinct ranking(s) across all cases"
          f"  <- the pooled profile\n")

    print(f"Reading the GEO release from {args.geo_dir} (1.1 GB, sparse) ...")
    counts, gene_symbols, guides = read_geo_counts(args.geo_dir, prep)
    print(f"  {counts.shape[0]:,} cells x {counts.shape[1]:,} genes")

    is_control = control_cell_mask(guides, prep.control_prefix)
    n_control = int(is_control.sum())
    print(f"  negative-control cells: {n_control:,} "
          f"({n_control / counts.shape[0]:.1%})")
    if n_control == 0:
        print("No control cells found; cannot build per-cell sources.",
              file=sys.stderr)
        return 1

    # Subset FIRST, then normalise: normalising 100k cells to throw away 90% of
    # them would cost minutes and gigabytes for nothing.
    ctrl = counts[is_control] if not hasattr(counts, "tocsr") else \
        counts.tocsr()[np.flatnonzero(is_control)]
    ctrl = _row_normalise(ctrl, prep.normalize_target_sum, prep.log1p)
    print(f"  normalised {ctrl.shape[0]:,} control cells "
          f"(CP{prep.normalize_target_sum:g} + log1p)")

    # Align the GEO gene order to the dataset panel.
    col = {g: i for i, g in enumerate(gene_symbols)}
    keep = np.array([col[g] for g in panel.genes if g in col])
    panel_genes = [g for g in panel.genes if g in col]
    print(f"  panel genes found in the GEO matrix: {len(panel_genes):,} "
          f"of {panel.n_genes:,}")

    dense = ctrl[:, keep]
    if hasattr(dense, "toarray"):
        dense = dense.toarray()
    dense = np.asarray(dense, dtype=float)

    print(f"\nRendering per-case Source lists (k={args.k}, "
          f"tie-break={TIE_BREAK!r}, seed={args.seed}) ...")
    new_cases, assigned, lengths = [], {}, []
    for case in dataset.cases:
        j = choose_cell(case.case_id, dense.shape[0], seed=args.seed)
        ranking = render_source(dense[j], panel_genes, k=args.k)
        lengths.append(len(ranking))
        assigned[case.case_id] = int(j)
        new_cases.append(replace(case, source_ranking=ranking))

    note = (f"source=per_cell; source_k={args.k}; source_tie_break={TIE_BREAK}; "
            f"source_seed={args.seed}; control_cells={dense.shape[0]}")
    out = replace(dataset, cases=tuple(new_cases),
                  notes=f"{dataset.notes}; {note}" if dataset.notes else note)

    distinct_after = len({tuple(c.source_ranking) for c in out.cases})
    lengths = np.array(lengths)
    print(f"  distinct Source rankings: {distinct_before} -> {distinct_after}")
    print(f"  list length: median {int(np.median(lengths)):,} "
          f"[{lengths.min():,}-{lengths.max():,}]")
    print(f"  distinct control cells used: {len(set(assigned.values()))}")

    # How far the new prompts move from the old ones, before any generation.
    def jac(a, b):
        A, B = set(a), set(b)
        return len(A & B) / len(A | B) if A | B else float("nan")
    vs_pooled = np.array([jac(c.source_ranking, pooled) for c in out.cases])
    pairs = [jac(out.cases[i].source_ranking, out.cases[j].source_ranking)
             for i in range(0, min(40, len(out.cases)))
             for j in range(i + 1, min(40, len(out.cases)))]
    print(f"\n  Jaccard, each new Source vs the old pooled one: "
          f"median {np.median(vs_pooled):.3f}")
    print(f"  Jaccard between two new per-case Sources        : "
          f"median {np.median(pairs):.3f}")
    print("  The second number is the one that matters: it is how much the")
    print("  prompt now varies across cases, which the pooled profile set to 0.")

    save_npz(args.out, out)
    write_json(args.report, {
        "git_sha": git_sha(),
        "dataset": dataset.name,
        "source_mode": "per_cell",
        "source_k": args.k,
        "tie_break": TIE_BREAK,
        "seed": args.seed,
        "n_control_cells": int(dense.shape[0]),
        "n_cases": len(out.cases),
        "distinct_source_rankings": {"before": distinct_before,
                                     "after": distinct_after},
        "source_length": {"median": int(np.median(lengths)),
                          "min": int(lengths.min()), "max": int(lengths.max())},
        "jaccard_vs_pooled_median": float(np.median(vs_pooled)),
        "jaccard_between_cases_median": float(np.median(pairs)),
        "assigned_cell_index": assigned,
        "caveat": ("the released tie order is not a function of the released "
                   "data, so these lists are not byte-identical to the card's; "
                   "see cgablate.data.percell"),
    })
    print(f"\nWrote {args.out}")
    print(f"Wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
