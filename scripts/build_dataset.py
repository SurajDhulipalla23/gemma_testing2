#!/usr/bin/env python3
"""Materialise a released dataset into the harness interchange format.

This is the Phase 0 step that :func:`cgablate.data.load_dataset` refuses to do
for you: convert a real release into ``artifacts/datasets/<name>.npz``.

Norman 2019 (GEO GSE133344) is implemented. Download the "filtered" release
first — the matrix is ~1.1 GB, so it is not fetched automatically:

.. code-block:: bash

    mkdir -p data/norman && cd data/norman
    B=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl
    for f in filtered_genes.tsv.gz filtered_barcodes.tsv.gz \\
             filtered_matrix.mtx.gz filtered_cell_identities.csv.gz; do
      curl -O "$B/GSE133344_$f"
    done

Then:

.. code-block:: bash

    python scripts/build_dataset.py norman --input data/norman

**The preprocessing is conventional, not verified.** Until the model card's own
filtering and normalisation are confirmed and recorded, anything computed from
the result is not comparable to published numbers; the written file carries
``verified_against_model_card: false`` so that is visible downstream rather than
forgotten.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from cgablate.data import save_npz
from cgablate.data.adapters import NormanPreprocessing, build_norman, read_geo_counts
from cgablate.data.loader import dataset_path
from cgablate.provenance import RunManifest, write_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["norman"], help="which adapter to run")
    p.add_argument("--input", required=True, help="directory holding the release files")
    p.add_argument("--out-root", default="artifacts/datasets")
    p.add_argument("--split", default="seen_2_2",
                   choices=["seen_2_2", "unseen_single", "all_train"])
    p.add_argument("--gene-selection", default="highly_variable",
                   choices=["highly_variable", "top_expressed", "dispersion_ratio", "all"])
    p.add_argument("--min-detection-rate", type=float, default=0.05,
                   help="minimum fraction of control cells detecting a gene")
    p.add_argument("--aggregation", default="pseudobulk",
                   choices=["pseudobulk", "per_cell_mean"],
                   help="pseudobulk matches the model card; per_cell_mean does not")
    p.add_argument("--decoder-dir",
                   help="a downloaded decoders/<dataset>/ directory. Its "
                        "mean_delta_global.json then supplies BOTH the reference "
                        "gene panel and the released mean shift, so neither is "
                        "our own choice (spec.md standing rule 4).")
    p.add_argument("--n-genes", type=int, default=2000)
    p.add_argument("--target-sum", type=float, default=1e4)
    p.add_argument("--no-log1p", action="store_true")
    p.add_argument("--min-cells-per-perturbation", type=int, default=20)
    p.add_argument("--source-length", type=int, default=1000)
    p.add_argument("--preprocessing-id", default="norman-geo-conventional-v1")
    p.add_argument("--mark-verified", action="store_true",
                   help="only pass this once the preprocessing has actually been "
                        "checked against the model card and recorded in the prereg")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    source = Path(args.input)
    if not source.is_dir():
        print(f"ERROR: {source} is not a directory", file=sys.stderr)
        return 2

    prep = NormanPreprocessing(
        gene_selection=args.gene_selection,
        n_genes=args.n_genes,
        normalize_target_sum=args.target_sum,
        log1p=not args.no_log1p,
        min_cells_per_perturbation=args.min_cells_per_perturbation,
        min_detection_rate=args.min_detection_rate,
        aggregation=args.aggregation,
        source_list_length=args.source_length,
        preprocessing_id=args.preprocessing_id,
        verified_against_model_card=args.mark_verified,
    )

    print(f"Reading {args.dataset} release from {source} ...")
    counts, symbols, guides = read_geo_counts(source, prep)
    print(f"  {counts.shape[0]:,} cells x {len(symbols):,} genes after QC")

    reference_genes = None
    mean_shift_override = None
    if args.decoder_dir:
        from cgablate.decoder.shipped import ShippedExpressionDecoder

        dec = ShippedExpressionDecoder.load(args.decoder_dir)
        reference_genes = sorted(dec.mean_delta)
        print(f"  reference panel from {dec.info.name}: "
              f"{len(reference_genes):,} genes ({dec.info.n_parameters:,} decoder params)")

    print(f"Building dataset (split={args.split}, aggregation={args.aggregation}, "
          f"genes={'reference' if reference_genes else args.gene_selection}) ...")
    dataset = build_norman(counts, symbols, guides, prep, split_strategy=args.split,
                           reference_genes=reference_genes)
    if args.decoder_dir:
        # Re-run with the released mean shift now that the panel is known, so
        # the vector lines up gene-for-gene with the panel it describes.
        mean_shift_override = dec.released_mean_shift(dataset.panel)
        cov = dec.mean_shift_coverage(dataset.panel)
        print(f"  released mean shift covers {cov:.1%} of the panel")
        dataset = build_norman(counts, symbols, guides, prep,
                               split_strategy=args.split,
                               reference_genes=reference_genes,
                               mean_shift_override=mean_shift_override)

    out = dataset_path(dataset.name, args.out_root)
    save_npz(out, dataset)

    train = dataset.split("train")
    test = dataset.split("test")
    effects = np.array([c.effect_size() for c in dataset.cases])
    manifest = RunManifest(
        run_kind="dataset_build",
        config={"args": vars(args), "preprocessing": prep.__dict__},
        extra={
            "dataset": dataset.name,
            "n_perturbations": len(dataset.cases),
            "n_train": len(train),
            "n_test": len(test),
            "n_genes": dataset.panel.n_genes,
            "preprocessing_fingerprint": prep.fingerprint,
            "verified_against_model_card": prep.verified_against_model_card,
        },
    )
    sidecar = write_json(Path(out).with_suffix(".manifest.json"), {
        "notes": dataset.notes,
        "effect_size_quantiles": {
            q: float(np.quantile(effects, v))
            for q, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))
        },
    }, manifest)

    print(f"\nWrote {out}")
    print(f"  manifest        : {sidecar}")
    print(f"  perturbations   : {len(dataset.cases)} "
          f"({len(train)} train / {len(test)} held out)")
    print(f"  gene panel      : {dataset.panel.n_genes}")
    print(f"  preprocessing   : {prep.preprocessing_id} [{prep.fingerprint}]")
    if not prep.verified_against_model_card:
        print("\n  NOT VERIFIED against the model card. Numbers computed from this "
              "file are not\n  comparable to published values until Phase 0 confirms "
              "the filtering and\n  normalisation (spec.md standing rule 4, Sec. 13).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
