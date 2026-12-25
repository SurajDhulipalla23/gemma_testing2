#!/usr/bin/env python
"""Can any metric definition reproduce the model card's pair of Norman numbers?

The Phase 0 gate is failing in a specific, testable shape. This harness
reproduces the card's **baseline** column (+0.5425 against 0.53 +/- 0.05) but
not its **CellGemma** column (+0.4688 against 0.74 +/- 0.02), and the two rows
share the adapter, the panel, the split and the metric. Standing rule 4
(Sec. 0) and Sec. 13 both say a metric mismatch is the most dangerous silent
failure available, so before spending another 49 h of generation on a prompt
field, the cheap question gets asked first: **is there a metric definition under
which the published pair falls out of the predictions we already have?**

The question is sharp because the card's two numbers constrain each other. Any
candidate definition has to put the mean-shift baseline near 0.53 *and* the real
generation near 0.74 -- and our measurements have them the other way round
(D3 sits 0.08 *below* D1). A definition that merely inflates everything, as
scoring reconstructed expression instead of deltas does, moves both rows
together and cannot produce a 0.21 gap in the published direction. So the search
is for a definition that **reverses the ordering**, not one that raises the
level.

Axes swept (``spec.md`` Sec. 13's list, plus the three the dataclass does not
carry):

* **space** -- ``delta``, the log-space difference the adapter stores, or
  ``expression``, the reconstructed log1p profile ``baseline + delta``. Both
  rows of the card are correlations, and which quantity they correlate is the
  single largest unstated choice.
* **gene_set** -- all genes, non-zero truth, or top-k by true / predicted /
  union magnitude. A top-k restriction is the one axis with a plausible story
  for reversing the ordering, since a dataset-wide mean shift should fare worse
  on a specific perturbation's own strongest genes than a perturbation-specific
  prediction does.
* **normalization** -- raw or z-scored within the gene set.
* **statistic** -- Pearson or Spearman.
* **orientation** -- per perturbation across genes (what this project reports),
  per gene across perturbations, or one pooled correlation over every
  (perturbation, gene) pair. These are different numbers, and papers report all
  three under the same word.
* **aggregation** -- mean or median over whichever axis is not collapsed.

Orientation other than ``per_case`` is only swept with ``gene_set='all'``: a
per-case gene mask makes the matrix ragged, so "per gene across perturbations"
is not defined on it without inventing a convention the card certainly does not
state.

Coverage against the spec's own list: standing rule 4 names three axes -- delta
definition, gene set, normalisation -- and all three are swept here, with
``space`` standing in for the delta definition (the adapter already stores a
difference against control, so ``delta`` *is* the card's ``vs_control`` and
``expression`` undoes it; both ends of that axis are covered). ``statistic``,
``orientation`` and ``aggregation`` are three the spec does not name but which
papers vary silently under the same word "Pearson".

A row is reported as reproducing the card when the baseline lands inside
0.53 +/- 0.05 and the system inside 0.74 +/- 0.02 -- the card's own error bars,
not a tolerance chosen here.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import REGISTRY, load_npz  # noqa: E402
from cgablate.decoder import ShippedExpressionDecoder  # noqa: E402
from cgablate.pipeline.cache import GenerationCache  # noqa: E402
from cgablate.pipeline.perturbation import (CANDIDATE_FIELDS,  # noqa: E402
                                            GENETIC_FIELD, load_kg_sentences,
                                            with_kg_descriptions)
from cgablate.pipeline.prompt import render  # noqa: E402
from cgablate.provenance import git_sha, write_json  # noqa: E402
from cgablate.types import GeneRanking  # noqa: E402

SPACES = ("delta", "expression")
STATISTICS = ("pearson", "spearman")
ORIENTATIONS = ("per_case", "per_gene", "pooled")
AGGREGATIONS = ("mean", "median")
#: (gene_set, k); k is ignored where the gene set does not use it.
GENE_SETS = (
    ("all", 0),
    ("nonzero_truth", 0),
    ("true_top_k", 20),
    ("true_top_k", 50),
    ("true_top_k", 100),
    ("true_top_k", 200),
    ("predicted_top_k", 100),
    ("union_top_k", 100),
)


def gene_mask(pred_row, truth_row, gene_set, k):
    n = truth_row.shape[0]
    if gene_set == "all":
        return None  # None means "every gene", and skips the masking work
    if gene_set == "nonzero_truth":
        return truth_row != 0.0
    kk = min(k, n)
    mask = np.zeros(n, dtype=bool)
    if gene_set in ("true_top_k", "union_top_k"):
        mask[np.argsort(-np.abs(truth_row), kind="stable")[:kk]] = True
    if gene_set in ("predicted_top_k", "union_top_k"):
        mask[np.argsort(-np.abs(pred_row), kind="stable")[:kk]] = True
    return mask


def _rows_pearson(P, T):
    """Row-wise Pearson for two aligned matrices, vectorised.

    A row with no variance has no defined correlation and becomes NaN rather
    than 0.0, matching ``metrics.pearson``: counting a degenerate case as
    uncorrelated would drag every mean toward zero.

    "No variance" has to be judged *relative to the row's own level*, not
    against exact zero. ``mean`` over a strided view is not bit-exact, so a row
    that is genuinely constant centres to residue of order 1e-16 rather than to
    0.0 -- and an exact-zero guard then lets that residue through and scores it
    as though it were signal. That is not hypothetical: it is what made the
    ``expression``/``per_gene`` cells report a spurious 0.000000, and what made
    the provably-inert ``normalization`` axis appear to shift results by 1e-2,
    since z-scoring changes which rows survive the guard.

    So each centred row is rescaled by its own largest magnitude (which cannot
    change a correlation in exact arithmetic, and conditions the ratio for rows
    many orders of magnitude from unit scale), and a row counts as degenerate
    when its centred magnitude is within a few epsilons of its uncentred level.
    A row whose values are tiny but genuinely varying survives; a row that is
    flat to float precision does not.
    """
    Pc = P - P.mean(axis=1, keepdims=True)
    Tc = T - T.mean(axis=1, keepdims=True)
    tol = 8.0 * np.finfo(float).eps * P.shape[1]
    degenerate = np.zeros(P.shape[0], dtype=bool)
    for M, raw in ((Pc, P), (Tc, T)):
        spread = np.abs(M).max(axis=1, keepdims=True)
        level = np.abs(raw).max(axis=1, keepdims=True)
        degenerate |= (spread <= tol * level).ravel()
        np.divide(M, np.where(spread > 0, spread, 1.0), out=M)
    num = (Pc * Tc).sum(axis=1)
    den = np.linalg.norm(Pc, axis=1) * np.linalg.norm(Tc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(~degenerate & (den > 0), num / den, np.nan)
    return out


def _ranks(M):
    """Average-tie ranks along each row (ties matter: truth has many zeros)."""
    from scipy.stats import rankdata
    return rankdata(M, axis=1).astype(float)


def _normalize_rows(M, normalization):
    if normalization != "zscore":
        return M
    sd = M.std(axis=1, keepdims=True)
    centred = M - M.mean(axis=1, keepdims=True)
    return np.where(sd > 0, centred / np.where(sd > 0, sd, 1.0), centred)


def score(P, T, *, gene_set, k, normalization, statistic, orientation,
          aggregation):
    """One metric definition applied to one arm.

    Returns ``(value, nan_fraction)``. The second element is not decoration: in
    the ``per_gene`` orientation most genes barely move across perturbations, and
    an arm whose prediction is constant for a gene has no correlation there at
    all. A mean taken over the surviving minority is a different quantity from a
    mean over all genes, and without the fraction a reader cannot tell which one
    they are looking at.
    """
    if orientation == "per_gene":
        P, T = P.T, T.T            # rows become genes, columns perturbations
    if orientation == "pooled":
        p = P.reshape(1, -1)
        t = T.reshape(1, -1)
        if statistic == "spearman":
            p, t = _ranks(p), _ranks(t)
        p, t = _normalize_rows(p, normalization), _normalize_rows(t, normalization)
        vals = _rows_pearson(p, t)
    elif gene_set == "all":
        p, t = P, T
        if statistic == "spearman":
            p, t = _ranks(p), _ranks(t)
        p, t = _normalize_rows(p, normalization), _normalize_rows(t, normalization)
        vals = _rows_pearson(p, t)
    else:
        vals = np.empty(P.shape[0], dtype=float)
        for i in range(P.shape[0]):
            m = gene_mask(P[i], T[i], gene_set, k)
            pi, ti = P[i][m][None, :], T[i][m][None, :]
            if pi.shape[1] < 2:
                vals[i] = np.nan
                continue
            if statistic == "spearman":
                pi, ti = _ranks(pi), _ranks(ti)
            pi = _normalize_rows(pi, normalization)
            ti = _normalize_rows(ti, normalization)
            vals[i] = _rows_pearson(pi, ti)[0]

    nan_fraction = float(np.mean(np.isnan(vals)))
    if np.all(np.isnan(vals)):
        return float("nan"), nan_fraction
    value = float(np.nanmean(vals) if aggregation == "mean"
                  else np.nanmedian(vals))
    return value, nan_fraction


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="artifacts/datasets/norman.npz")
    ap.add_argument("--cache", default="artifacts/generations/norman_full.jsonl")
    ap.add_argument("--field", default=GENETIC_FIELD, choices=list(CANDIDATE_FIELDS))
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--model-dir", default="data/cellgemma/model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--top", type=int, default=12,
                    help="how many near-misses to print")
    ap.add_argument("--out", default="artifacts/credit_table/metric_audit.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    base = load_npz(args.dataset)
    kg = load_kg_sentences(Path(args.model_dir) / "kg_sentences.json")
    dataset, _ = with_kg_descriptions(base, kg, field=args.field,
                                      skip_missing=True)
    cache = GenerationCache(args.cache)
    cases, rankings = [], []
    for case in dataset.split(args.split):
        gen = cache.get(render(case, dataset, warn_unverified=False).prompt_hash)
        if gen is not None:
            cases.append(case)
            rankings.append(gen.ranking)
    if not cases:
        print(f"No cached generation resolves against {args.dataset} under "
              f"{args.field!r}.", file=sys.stderr)
        return 1

    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    panel = dataset.panel
    mean_shift = decoder.released_mean_shift(panel)
    decoder.bind_mean_shift(mean_shift)

    truth = np.stack([c.true_lfc for c in cases])
    oracle_rs = [GeneRanking.from_lfc(np.asarray(c.true_lfc) - mean_shift, panel,
                                      k=len(r.genes))
                 for c, r in zip(cases, rankings)]
    arms = {
        "D1_baseline": np.broadcast_to(mean_shift, truth.shape).copy(),
        "D3_system": decoder.predict(rankings, panel),
        "D7_oracle": decoder.predict(oracle_rs, panel),
    }
    ctrl = np.asarray(panel.baseline_expression, dtype=float)

    spec = REGISTRY.get(dataset.name)
    target_sys, target_base = spec.reported_full, spec.reported_baseline
    tol_sys, tol_base = 0.02, 0.05   # the card's own error bars

    print(f"Dataset   : {dataset.name}, {panel.n_genes:,} genes, "
          f"{len(cases)} cached test cases")
    print(f"Field     : {args.field!r}")
    print(f"Card target: baseline {target_base:.2f} +/- {tol_base:.2f}   "
          f"system {target_sys:.2f} +/- {tol_sys:.2f}")
    print(f"Reported here under the project's definition: baseline "
          f"{np.nanmean(_rows_pearson(arms['D1_baseline'], truth)):+.4f}  "
          f"system {np.nanmean(_rows_pearson(arms['D3_system'], truth)):+.4f}")
    print()

    rows = []
    for space in SPACES:
        offset = ctrl[None, :] if space == "expression" else 0.0
        T = truth + offset
        A = {k: v + offset for k, v in arms.items()}
        for (gene_set, k), norm, stat, orient, agg in itertools.product(
                GENE_SETS, ("none", "zscore"), STATISTICS, ORIENTATIONS,
                AGGREGATIONS):
            if orient != "per_case" and gene_set != "all":
                continue          # a per-case mask makes the matrix ragged
            if orient == "pooled" and agg == "median":
                continue          # nothing left to aggregate over
            kw = dict(gene_set=gene_set, k=k, normalization=norm,
                      statistic=stat, orientation=orient, aggregation=agg)
            scored = {name: score(M, T, **kw) for name, M in A.items()}
            vals = {name: v for name, (v, _) in scored.items()}
            nans = {f"nan_frac_{name}": f for name, (_, f) in scored.items()}
            rows.append({"space": space, **kw, **vals, **nans,
                         "max_nan_fraction": max(nans.values()),
                         "gap": vals["D3_system"] - vals["D1_baseline"]})

    # A definition that leaves most of its units undefined is not a candidate
    # for the card's metric, whatever number its surviving minority averages
    # to. The whole `per_gene` orientation fails this for D1 *by construction*:
    # the mean-shift baseline predicts one identical vector for every
    # perturbation, so each gene's prediction is constant across perturbations
    # and has no correlation with anything. That is a definitional
    # disqualification, not a numerical one -- the card's baseline column
    # cannot be a per-gene correlation at all.
    well_defined = [r for r in rows if r["max_nan_fraction"] <= 0.05]
    set_aside = [r for r in rows if r["max_nan_fraction"] > 0.05]

    def reproduces(r):
        return (abs(r["D1_baseline"] - target_base) <= tol_base
                and abs(r["D3_system"] - target_sys) <= tol_sys)

    hits = [r for r in well_defined if reproduces(r)]
    base_ok = [r for r in well_defined
               if abs(r["D1_baseline"] - target_base) <= tol_base]
    sys_ok = [r for r in well_defined
              if abs(r["D3_system"] - target_sys) <= tol_sys]
    gap_ok = [r for r in well_defined if r["gap"] >= 0.15]
    if set_aside:
        orients = sorted({r["orientation"] for r in set_aside})
        print(f"Set aside: {len(set_aside)} of {len(rows)} definitions leave "
              f"more than 5% of their units undefined ({', '.join(orients)}); "
              f"they are excluded from the verdict.")
        print("  For D1 in the per_gene orientation this is definitional: one "
              "vector is\n  predicted for every perturbation, so no gene varies "
              "across them.")
        print()

    def show(label, subset, n=None):
        print(f"{label} ({len(subset)} of {len(rows)} definitions)")
        for r in (subset if n is None else subset[:n]):
            print(f"  {r['space']:<10} {r['gene_set']:<15}"
                  f"{('k=' + str(r['k'])) if r['k'] else '':<7}"
                  f"{r['normalization']:<7}{r['statistic']:<9}"
                  f"{r['orientation']:<9}{r['aggregation']:<7}"
                  f" base {r['D1_baseline']:+.4f}  sys {r['D3_system']:+.4f}"
                  f"  gap {r['gap']:+.4f}  oracle {r['D7_oracle']:+.4f}"
                  f"{'  [' + format(r['max_nan_fraction'], '.0%') + ' undefined]' if r['max_nan_fraction'] > 0.05 else ''}")
        if not subset:
            print("  none")
        print()

    show("REPRODUCES BOTH CARD NUMBERS", hits)
    show("Baseline row lands inside 0.53 +/- 0.05", base_ok, args.top)
    show("System row lands inside 0.74 +/- 0.02", sys_ok, args.top)
    show("System beats baseline by >= 0.15 (the published direction)",
         sorted(gap_ok, key=lambda r: -r["gap"]), args.top)

    # The closest approach, by the card's own bars, so a reader can see how far
    # off the nearest definition is rather than only that none qualified.
    def distance(r):
        return (abs(r["D1_baseline"] - target_base) / tol_base
                + abs(r["D3_system"] - target_sys) / tol_sys)

    nearest = sorted((r for r in well_defined if np.isfinite(r["gap"])),
                     key=distance)
    show("Nearest definitions, by distance in units of the card's error bars",
         nearest, args.top)

    # Self-diagnostic. Rescaling a vector cannot change a Pearson correlation,
    # and z-scoring before ranking cannot change a Spearman one beyond ties it
    # creates in floating point, so this axis must be inert to within rounding.
    # It was not, before _rows_pearson was conditioned, and that is how the
    # cancellation in expression space was caught -- so the check stays.
    paired, inert_gap = {}, 0.0
    for r in rows:
        key = (r["space"], r["gene_set"], r["k"], r["statistic"],
               r["orientation"], r["aggregation"])
        paired.setdefault(key, {})[r["normalization"]] = r
    for v in paired.values():
        if len(v) == 2:
            inert_gap = max(inert_gap, max(
                abs(v["none"][a] - v["zscore"][a])
                for a in ("D1_baseline", "D3_system", "D7_oracle")))
    print(f"Self-check: the normalisation axis is inert by construction; "
          f"largest observed deviation {inert_gap:.2e}")
    print(f"  so the {len(rows)} rows are {len(paired)} distinct definitions.")
    print()

    # Each card number on its own, under the definition that gets closest to it.
    near_base = min(well_defined,
                    key=lambda r: abs(r["D1_baseline"] - target_base))
    near_sys = min((r for r in well_defined if np.isfinite(r["D3_system"])),
                   key=lambda r: abs(r["D3_system"] - target_sys))
    print("Each published number on its own:")
    print(f"  closest baseline  {near_base['D1_baseline']:+.4f} "
          f"({near_base['space']}/{near_base['gene_set']}/"
          f"{near_base['orientation']}/{near_base['aggregation']}) "
          f"-- the system scores {near_base['D3_system']:+.4f} there")
    print(f"  closest system    {near_sys['D3_system']:+.4f} "
          f"({near_sys['space']}/{near_sys['gene_set']}"
          f"{'/k=' + str(near_sys['k']) if near_sys['k'] else ''}/"
          f"{near_sys['orientation']}/{near_sys['aggregation']}) "
          f"-- the baseline scores {near_sys['D1_baseline']:+.4f} there")
    print()

    finite = [r for r in well_defined if np.isfinite(r["gap"])]
    best_gap = max(finite, key=lambda r: r["gap"]) if finite else None
    print("Verdict:")
    if hits:
        print(f"  {len(hits)} definition(s) reproduce the card. The gate may be")
        print("  a metric mismatch rather than a generation shortfall; every")
        print("  figure in RESULTS.md has to be recomputed under the winner.")
    else:
        print(f"  No definition among the {len(well_defined)} well-defined of "
              f"{len(rows)} reproduces the published pair.")
        if best_gap is not None:
            print(f"  The largest system-over-baseline gap available is "
                  f"{best_gap['gap']:+.4f} "
                  f"({best_gap['space']}/{best_gap['gene_set']}"
                  f"{'/k=' + str(best_gap['k']) if best_gap['k'] else ''}"
                  f"/{best_gap['normalization']}/{best_gap['statistic']}"
                  f"/{best_gap['orientation']}/{best_gap['aggregation']}), "
                  f"against the card's +{target_sys - target_base:.2f}.")
        print("  So the shortfall is not a scoring artefact: no choice of gene")
        print("  set, space, statistic, orientation or aggregation puts this")
        print("  generation above this baseline by the published margin. The")
        print("  discrepancy is in Stage-1 generation.")
        print("  Note what the two lines above show: each published number is")
        print("  individually reachable, but not by the same definition. Where")
        print("  the system reaches 0.74 the baseline is dragged up with it,")
        print("  and the gap the card reports never appears.")

    write_json(args.out, {
        "git_sha": git_sha(),
        "dataset": dataset.name,
        "field": args.field,
        "cache": args.cache,
        "n_cases": len(cases),
        "decoder_checkpoint": decoder.info.checkpoint_hash,
        "card": {"reported_full": target_sys, "reported_baseline": target_base,
                 "tolerance_full": tol_sys, "tolerance_baseline": tol_base},
        "n_definitions": len(rows),
        "n_reproducing": len(hits),
        "n_baseline_ok": len(base_ok),
        "n_system_ok": len(sys_ok),
        "n_gap_over_0.15": len(gap_ok),
        "n_well_defined": len(well_defined),
        "n_set_aside_undefined": len(set_aside),
        "n_distinct_definitions": len(paired),
        "normalization_axis_max_deviation": inert_gap,
        "closest_to_baseline_alone": near_base,
        "closest_to_system_alone": near_sys,
        "largest_gap": best_gap,
        "reproducing": hits,
        "nearest": nearest[:args.top],
        "rows": rows,
    })
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
