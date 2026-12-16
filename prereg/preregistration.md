# Preregistration — Credit Decomposition for CellGemma

**Status: DRAFT — not yet frozen.**
Per `spec.md` §0 rule 1, this document must be frozen, committed and tagged
**before** Phase 3 runs. It is a draft until Phase 0 and Phase 1 have passed
their gates, because two of its central entries — the exact metric definition
and the decoder's input interface — are *outputs* of those phases and cannot be
honestly written in advance.

Freeze procedure:

1. Phase 0 gate passes (`scripts/reproduce_modelcard.py` exits 0).
2. Phase 1 gate passes (`scripts/characterize_decoder.py` exits 0).
3. Phase 2 pilot produces variance and power estimates.
4. Fill in §2 and §3 below with the *measured* definitions, set status to
   FROZEN, commit, and tag `prereg-frozen`.
5. Every subsequent change goes in `deviations.md` with a date and a reason.
   Nothing in this file is edited after the tag.

---

## 1. Question and hypothesis

**Question.** When a fitted, dataset-specific decoder sits downstream of a
frozen generative model, how much of the reported metric is attributable to the
language model, to the decoder reproducing dataset marginals, and to the
mean-shift baseline supplied inside the prompt?

**Primary hypothesis (§1.2), preregistered.**

> The apparent gap over baseline does not track the LM credit fraction.

Operationalised as: across datasets, the Pearson correlation between the
model card's apparent gap and the measured LM credit fraction is **not
significantly positive**. A strong positive correlation refutes the
hypothesis; a near-zero or negative one supports it. Either outcome is
reported with equal prominence (§13: a null result is a result).

**Secondary hypotheses.**

- H2: D2 (decoder fed the mean-shift ranking, LM bypassed) recovers a
  substantial fraction of D3's delta over D1.
- H3: The LM's output has a high copy rate relative to the baseline supplied in
  its prompt, with materially lower edit accuracy (§3).
- H4: The decoder floor (D6) is well above the zero-change floor, i.e. a
  meaningful share of the metric is recoverable from dataset marginals alone.

---

## 2. Primary metric — TO BE FIXED BY PHASE 0

The primary metric is **Pearson Δ, computed exactly as the model card computes
it** (§0 rule 4). The following must be filled in from the reference code and
verified by `scripts/reproduce_modelcard.py` before this document is frozen:

| Choice | Value | Source |
|---|---|---|
| Delta definition | _TBD_ (`lfc` or `vs_control`) | reference code |
| Gene set | _TBD_ (`all` / `true_top_k` / …) | reference code |
| k (if top-k) | _TBD_ | reference code |
| Normalisation | _TBD_ (`none` / `zscore`) | reference code |
| Gene filtering | _TBD_ | dataset loader |
| Aggregation | per-perturbation, then mean | §7.3 |
| `definition_id` | _TBD_ | set by Phase 0 |
| Reproduction tolerance | 0.01 absolute | this document |

These are encoded in `cgablate.eval.PearsonDeltaSpec`, whose
`verified_against_model_card` flag stays `False` — and which warns on every call
— until Phase 0 passes. **No number in the paper may come from an unverified
spec.**

**Secondary metrics.** Top-k DE overlap (Jaccard, signed recall) at k ∈ {50, 100};
direction accuracy on true top-k DE genes; Arc `cell-eval` (PDS, DES, MAE) on
VCC; copy rate, edit magnitude, edit accuracy (§3). D1 is reported alongside
every arm.

**Known metric limitation, recorded in advance.** Arm D0 (predict no change) has
**no defined Pearson Δ**: a constant prediction has zero variance, so the
correlation is undefined. D0 is therefore reported under MAE and direction
accuracy only. This is a property of the metric the field reports, not of this
harness, and it is itself worth stating in the paper.

---

## 3. Decoder interface — TO BE FIXED BY PHASE 0/1

| Property | Value | Source |
|---|---|---|
| Side channels beyond the rank list | _TBD_ — must be none | Phase 0 audit |
| Parameter count | _TBD_ | Phase 1 |
| Architecture | _TBD_ | Phase 1 |
| Input encoding | _TBD_ (one-hot / rank-weighted / truncated at k) | Phase 1 |
| Output parameterisation | _TBD_ | Phase 1 |
| Training code released? | _TBD_ | Phase 0 |

If the Phase 0 audit finds a side channel (perturbation ID, cell metadata, raw
counts), the §4 ablation design is invalid as written and must be revised before
any arm is built. `cgablate.decoder.SideChannelAudit.require_clean()` enforces
this.

---

## 4. Arms

Frozen as specified in `spec.md` §4 and §5 and implemented declaratively in
`cgablate.arms.ARMS`. The four credit anchors are **D2, D3, D6, D7**, with D1
reported alongside every arm. If compute is short, these ship across all
datasets in preference to the full ladder on one dataset.

Retraining arms: **D6, D7, D9, D10**. All inherit
`configs/decoder_training.yaml` unchanged (§0 rule 2), enforced by
`assert_shared_protocol`. All get ≥ 5 seeds (§0 rule 3), enforced by
`assert_enough_seeds`.

Prompt-channel arms P1–P5 are secondary. **P5 is the control**: if neutral
reformatting alone shifts the metric, P1–P4 are confounded, the LM-side arms
become a robustness study, and the decoder-side ladder carries the paper
(§5). The decoder-side ladder is the primary analysis and is unaffected by
prompt brittleness.

---

## 5. Datasets and splits

Minimum viable scope: **Tahoe, Norman, L1000** — the two extremes of apparent
gap plus one middle. TISCH and VCC are added only if Phase 3 lands cleanly.

**Norman (implemented).** GEO GSE133344, K562 CRISPRa, 33,694 genes x 111,668
cells. The release names 290 distinct guide constructs resolving to 105 single
genes, 132 double perturbations and 4 pure-control guides. The model card's
"both genes seen" condition is implemented as `seen_2_2`: singles and controls
train, and the held-out set is the doubles whose two constituent genes each
appear as a single — which, on this release, is all 132. Doubles with an unseen
constituent would be *excluded* rather than assigned to either split, as they
answer a different question. The dataset-wide mean shift placed in the prompt is
averaged over **training perturbations only**.

Held-out discipline (§6): CellGemma was fine-tuned on these datasets. Documented
held-out splits are used where they exist; where they do not, results are
labelled **in-distribution** and the write-up must not imply generalisation that
was not tested. `DatasetSpec.in_distribution` carries this per dataset.

---

## 6. Statistical plan

- Bootstrap **over perturbations, never over cells** (§7.3). Cells within a
  perturbation are not independent.
- Arm comparisons are **paired** on the perturbation, since arms are scored on
  the same split.
- Retrained arms use a **nested bootstrap** reporting perturbation-sampling and
  training-seed variance **separately**. If seed variance dominates, that is
  reported prominently as a finding in its own right: it would mean published
  single-run decoder numbers are not reliable.
- The floor–ceiling band is resolved by a **paired** test on (ceiling − floor),
  not by asking whether the two marginal intervals overlap.
- Primary comparisons, Holm-corrected within the arm family:
  **D2 vs D3, D3 vs D6, D3 vs D7**, plus the cross-dataset credit-fraction
  contrast.
- Effect sizes with intervals are primary; p-values secondary.
- Power check from the Phase 2 pilot before committing to the Phase 3 sweep.
- Per-perturbation score *distributions* and the fraction of
  effectively-null-effect perturbations are reported for every dataset, not
  means alone (§7.2).

---

## 7. Preregistered interpretation thresholds (§7.4)

Encoded in `cgablate.credit.InterpretationThresholds` and evaluated
mechanically by `CreditDecomposition.interpretation()`, so the conclusion cannot
drift after the fact.

| Condition | Threshold | Reading |
|---|---|---|
| D2 recovers ≥ 80% of D3's delta over D1 | 0.80 | The headline number is substantially a decoder result. State it plainly. |
| D6 (floor) close to D3 | within 10% of band | The metric is dominated by dataset marginals; the benchmark is weak, independent of any model. |
| D7 (ceiling) close to D3 | within 10% of band | The LM saturates what the decoder can express; the **decoder** is the binding constraint. Flips the engineering recommendation. |
| D4 ≈ D3 but D5 ≪ D3 | paired CI excludes zero | Gene identity matters, fine-grained ranking does not. The useful output is a **set**, not a ranking — a much smaller model could produce it. |
| Ceiling not resolvably above floor | band CI includes zero, or \|band\| ≤ 0.02 | **Phase 1 gate.** The decoder cannot express perturbation-specific signal; the credit fraction is undefined and this becomes the paper. |

---

## 8. Null validation (§4.1)

Shuffle nulls are validated before use, and a failed null **stops the arm**
rather than appearing in a table with a caveat. D4 and D5 are checked for
different things, because they destroy different things:

- **D4** preserves identities, signs and class sizes by construction; what must
  be destroyed is rank agreement with the original ordering.
- **D5** replaces identities matched on expression decile *and* detection decile;
  what must be destroyed is per-perturbation identity information. The
  comparison excludes the original list's genes from both the matched and the
  mismatched truth, so that a draw which avoids re-picking the original genes is
  not scored as anti-informative.

Both must additionally preserve aggregate list statistics: length, up/down
counts, and expression and detection profiles. ≥ 20 realizations per case; the
null distribution is reported, not a point estimate.

---

## 9. What would falsify the hypothesis

A strong positive correlation between apparent gap and LM credit fraction
across ≥ 3 datasets, with D2 far below D3, D6 far below D3, and D7 far above
D3 — i.e. the LM doing real work in a decoder that is not the bottleneck. In
that case CellGemma is substantially what it claims to be, and that is published
with the same prominence (§13).

---

## 10. Scope boundaries (§14)

Not in this project: literature-vs-cell-state attribution; retraining or
fine-tuning CellGemma (weights stay frozen; only decoders are retrained);
improving the model; any clinical claim.
