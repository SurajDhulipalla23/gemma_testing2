#!/usr/bin/env python
"""Check the ``Mean Global prediction:`` field against what the release pins.

The card's prompt carries two gene-list fields: ``Source:``, the cell's own top
expressed genes, and ``Mean Global prediction:``, the dataset-wide mean-shifted
baseline *profile*. ``Source:`` is checkable against the released
``controls_sample.json`` and was checked on 2026-12-22. This script covers the
other one, which no release file states verbatim but which the release does pin
indirectly, in three ways:

1. **The mean shift itself.** ``decoders/norman/mean_delta_global.json`` ships
   the dataset-wide per-gene deltas. The field is built from them, so they must
   be reproduced exactly on the panel -- not approximately, and not with silent
   zero-fill for genes the release omits.

2. **The same mean shift on both sides of the experiment.** The prompt's field
   is rendered from ``case.mean_shift_lfc`` while every scored arm uses
   ``decoder.released_mean_shift(panel)``. Those are two different code paths to
   one quantity, and they travel through an npz round-trip that has silently
   dropped a field in this project before. If they ever diverge, the model is
   told one baseline and scored against another -- a failure that would look
   like a model result.

3. **The relationship between the two fields.** Under the card's structure
   ``Source:`` is per-cell and ``Mean Global prediction:`` is dataset-wide, so
   they should differ by roughly the cell-to-cell spread (two released control
   cells share 0.529 of their top-1,000). A rendering where the two fields are
   near-duplicates is not the card's prompt, whatever each field contains on its
   own: it hands the model the same list twice.

Check 3 is why this script exists rather than a line in the deviations log. The
pooled rendering used for every pass before 2026-12-24 put ``Source:`` and
``Mean Global prediction:`` at a Jaccard of 0.92 -- because with one pooled
control profile both fields are ``top_genes`` of the *same vector*, differing
only by a mean shift whose median magnitude is 0.0018. That is a structural
defect in the prompt, independent of the cell-state question, and the per-cell
rebuild fixed it as a side effect: the same measurement there reads 0.53.

Exits non-zero if checks 1 or 2 fail. Check 3 is reported with a threshold but
does not fail the run on its own, because what counts as "too similar" is a
judgement about the card's intent rather than a fact the release states.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from cgablate.data import load_npz  # noqa: E402
from cgablate.decoder import ShippedExpressionDecoder  # noqa: E402
from cgablate.pipeline.prompt import (REFERENCE_PREAMBLE,  # noqa: E402
                                      PromptTemplate, mean_global_list)
from cgablate.provenance import git_sha, write_json  # noqa: E402

#: Two released control cells share this much of their top-1,000 (median
#: Jaccard, measured on controls_sample.json). The two prompt fields should sit
#: near it, not near 1.0.
CELL_TO_CELL_JACCARD = 0.529

#: Above this, the two gene-list fields are near-duplicates of each other.
REDUNDANCY_THRESHOLD = 0.80


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+",
                    default=["artifacts/datasets/norman.npz",
                             "artifacts/datasets/norman_percell.npz"])
    ap.add_argument("--decoder-dir", default="data/cellgemma/decoders/norman")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0,
                    help="cases per dataset for the field-overlap check; "
                         "0 means all of them")
    ap.add_argument("--out", default="artifacts/credit_table/mean_global_audit.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    decoder = ShippedExpressionDecoder.load(args.decoder_dir)
    released_path = Path(args.decoder_dir) / "mean_delta_global.json"
    raw = json.loads(released_path.read_text())
    failures = []
    report = {"git_sha": git_sha(), "decoder_dir": args.decoder_dir,
              "decoder_checkpoint": decoder.info.checkpoint_hash,
              "released_entries": len(raw), "datasets": {}}

    print("1. The released mean shift, reproduced on the panel")
    first = load_npz(args.datasets[0])
    panel = first.panel
    released = decoder.released_mean_shift(panel)
    covered = [(i, g) for i, g in enumerate(panel.genes) if g.upper() in raw]
    uncovered = panel.n_genes - len(covered)
    max_err = max((abs(released[i] - raw[g.upper()]) for i, g in covered),
                  default=0.0)
    print(f"   panel {panel.n_genes:,} genes | released file {len(raw):,} entries")
    print(f"   coverage {decoder.mean_shift_coverage(panel):.4%} "
          f"| uncovered {uncovered}")
    print(f"   max |difference| on covered genes: {max_err:.3e}")
    if max_err != 0.0:
        failures.append(f"mean shift differs from the release by {max_err:.3e}")
    if uncovered:
        # Not a failure by itself -- the loader documents zero-fill -- but it
        # has to be visible, since a zero-filled gene is a gene the prompt
        # silently claims has no mean response.
        print(f"   NOTE: {uncovered} panel genes are absent from the release "
              f"and are zero-filled, not imputed.")
    report["mean_shift"] = {"coverage": decoder.mean_shift_coverage(panel),
                            "uncovered": uncovered, "max_abs_error": max_err}

    print("\n2. The same mean shift on both sides of the experiment")
    for path in args.datasets:
        ds = load_npz(path)
        case = next(iter(ds.split(args.split)))
        prompt_side = np.asarray(case.mean_shift_lfc, dtype=float)
        arm_side = decoder.released_mean_shift(ds.panel)
        err = float(np.abs(prompt_side - arm_side).max())
        ok = err == 0.0
        print(f"   {Path(path).name:<24} max |prompt - arm| = {err:.3e}  "
              f"{'ok' if ok else 'MISMATCH'}")
        if not ok:
            failures.append(f"{path}: prompt and arm mean shifts differ by {err:.3e}")
        report["datasets"].setdefault(path, {})["mean_shift_max_abs_error"] = err

    print("\n3. Are the two gene-list fields distinct, as the card's structure implies?")
    print(f"   (two released control cells share {CELL_TO_CELL_JACCARD:.3f}; "
          f"above {REDUNDANCY_THRESHOLD:.2f} the fields are near-duplicates)")
    template = PromptTemplate()
    for path in args.datasets:
        ds = load_npz(path)
        cases = list(ds.split(args.split))
        if args.limit:
            cases = cases[:args.limit]
        vals = [jaccard(mean_global_list(c, ds.panel, template.mean_global_length),
                        c.source_ranking) for c in cases]
        med = float(np.median(vals))
        distinct_sources = len({tuple(c.source_ranking) for c in cases})
        verdict = ("NEAR-DUPLICATE -- not the card's prompt structure"
                   if med > REDUNDANCY_THRESHOLD else "distinct, as expected")
        print(f"   {Path(path).name:<24} median Jaccard {med:.4f} over "
              f"{len(cases)} cases ({distinct_sources} distinct Source lists)"
              f"\n   {'':<24} -> {verdict}")
        report["datasets"].setdefault(path, {}).update(
            {"mean_global_vs_source_jaccard": med,
             "n_cases": len(cases),
             "distinct_source_lists": distinct_sources,
             "near_duplicate": med > REDUNDANCY_THRESHOLD})

    print("\n4. The preamble and labels are the verified reference text")
    checks = [
        ("preamble is REFERENCE_PREAMBLE", template.preamble == REFERENCE_PREAMBLE),
        ("preamble names the Source field", "'Source:'" in template.preamble),
        ("preamble names the Mean Global field",
         "'Mean Global prediction:'" in template.preamble),
        ("preamble asks for the residual", "residual" in template.preamble),
        ("template is marked verified", template.verified_against_reference),
    ]
    for label, ok in checks:
        print(f"   {'ok ' if ok else 'FAIL'} {label}")
        if not ok:
            failures.append(label)
    report["template_id"] = template.template_id

    print()
    if failures:
        print("FAILED:")
        for f in failures:
            print(f"  - {f}")
    else:
        print("All fidelity checks pass. The Mean Global field is built from the")
        print("released deltas exactly, and the prompt and the scored arms use")
        print("the same mean shift, so the field is not a candidate explanation")
        print("for the Phase 0 shortfall.")
    report["failures"] = failures
    write_json(args.out, report)
    print(f"\nWrote {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
