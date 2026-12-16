# Credit Decomposition for Two-Stage Cell Models: Where Does CellGemma's Accuracy Actually Come From?

**Status:** specification / pre-implementation
**Primary model under test:** `google/cellgemma-e4b` (Apache 2.0)
**Deliverable:** `cellgemma-ablate` — a reusable credit-decomposition harness, a cross-dataset credit table, and a short paper.

---

## 0. Read this first (instructions for the implementing agent)

This document is the source of truth. Work in phases (§9). Phase 0 and Phase 1 are gates — do not build ablation arms until both pass.

Four standing rules:

1. **Preregister the arms and the metric before running.** Freeze §4–§7 into `prereg/preregistration.md`, commit, tag. Deviations go in `prereg/deviations.md` with a date and a reason.
2. **Any arm that retrains a decoder must match the reference training protocol exactly** — same architecture, initialization scheme, optimizer, schedule, epochs, early-stopping criterion, data split, and preprocessing. A decoder trained differently is a different experiment. Record the protocol in a single config that all retraining arms inherit.
3. **Every retrained decoder gets ≥5 seeds.** A single training run is not a result. Report mean and spread; if seed variance exceeds the effect you are claiming, you have no effect.
4. **Match the published metric exactly.** Pearson Δ must be computed as the model card computes it — same delta definition, same gene set, same normalization — so that arm (a) is directly comparable to published numbers. Verify this in Phase 0 before anything else.

---

## 1. Motivation and the question

CellGemma's reported gains over the mean-shift baseline are wildly uneven across datasets. From the model card's Pearson Δ table:

| Dataset / split | CellGemma | Mean-shift baseline | Apparent gap |
|---|---|---|---|
| Tahoe, unseen perturbation | 0.56 | 0.26 | +0.30 |
| Norman, both genes seen | 0.74 | 0.53 | +0.21 |
| TISCH, cross-study | 0.28 | 0.05 | +0.23 |
| VCC, unseen perturbation | 0.16 | 0.11 | +0.05 |
| L1000, unseen cell line | 0.15 | 0.13 | +0.02 |

Nobody has partitioned that credit. The system has three components that can each independently produce a good number, and only one of them is the foundation model:

- **The 4.5B-parameter language model**, which emits a ranked list of residual differentially expressed genes (`+GENE` up, `-GENE` down).
- **The `ExpressionDecoder`**, a small *dataset-specific* MLP, fitted per dataset, that maps that ranked list into continuous expression and log-fold-change vectors. The reported metric is computed on *its* output, not the LM's.
- **The mean-shift baseline supplied inside the prompt.** The prompt contains a `Mean Global prediction:` field carrying the dataset-wide mean-shift ranking — that is, the model is handed the baseline it is scored against, and the LM's output is defined as a *residual* relative to it.

So three mundane explanations are live before any biology is invoked: the decoder memorizes each dataset's average response; the LM largely copies the supplied baseline with cosmetic edits; or the metric is dominated by structure that was already in the prompt. Each is testable, cheaply, with frozen weights.

### 1.1 The contribution, stated precisely

The deliverable is a **credit decomposition** with three anchored quantities per dataset:

- **Decoder floor** — the metric achievable when the decoder's input carries no perturbation-specific signal. How much of the score is the decoder reproducing dataset marginals.
- **Decoder ceiling** — the metric achievable when the decoder is fed the *ground-truth* ranked DE gene list. The best any upstream model could score *through this decoder*.
- **LM credit fraction** — where the full system sits in that band:

```
LM credit fraction = (full_system − decoder_floor) / (decoder_ceiling − decoder_floor)
```

This is reportable for any two-stage model where a fitted decoder sits downstream of a frozen generative component — which describes a large and growing fraction of the field, and almost none of it reports the decomposition. The harness and the reporting template are as much the contribution as the CellGemma numbers.

### 1.2 The central hypothesis to test

> **The apparent gap over baseline does not track the LM credit fraction.**

If Tahoe's +0.30 is mostly decoder credit while L1000's +0.02 is mostly LM credit, the field's ranking of "where this model works" is inverted. That cross-dataset comparison is the paper. Either outcome is informative; the prediction is preregistered so neither can be rationalized after the fact.

### 1.3 Why CellGemma is the right vehicle

The pipeline is unusually legible. The LM-to-decoder interface is a **ranked gene list and nothing else** — a discrete, inspectable, directly manipulable object. You can shuffle it, truncate it, replace it, or substitute ground truth, all without touching weights. Most two-stage models pass a dense embedding and cannot be audited this way. Confirm in Phase 0 that the decoder has no side-channel (perturbation ID, cell metadata, raw counts); if it does, the design in §4 must be revised.

The model is also Apache 2.0 and ~4.5B effective parameters (~8B with embeddings), so the whole study runs on one 40GB GPU.

---

## 2. System under test

Confirm all of this from the model card and reference inference code before building arms.

```
<preamble>
<perturbation description>
Source: <top 1000 expressed genes of the baseline cell, ranked>
Mean Global prediction: <dataset-wide mean-shift gene ranking>
```

- **LM output:** ranked residual DE genes, `+GENE` / `-GENE`, relative to the mean-shift baseline.
- **Decoder:** small dataset-specific MLP, rank-list → continuous expression and LFC. Decoders per the model card: `tahoe`, `l1000`, `emeraldbay`, `sciplex` (chemical); `nadig/replogle`, `vcc`, `norman` (genetic); `parse`, `dong`, `tisch` (cytokine/clinical).
- Decoders do **not** transfer across assays with different normalization or sequencing technology. Never cross them.

**Things to measure and record in Phase 1, before any arm:** the decoder's exact parameter count, architecture, input encoding of the rank list (one-hot? rank-weighted? truncated at k?), output parameterization, and whether training code is released or must be reimplemented.

---

## 3. The reframing: score the edit, not the prediction

Because the mean-shift baseline is inside the prompt, the LM's contribution is *exactly its departure from it*. This motivates a measurement that should appear early in the paper and is cheap to compute:

- **Copy rate.** Rank correlation (Spearman, and top-k Jaccard) between the LM's output ranking and the `Mean Global prediction:` ranking it was given. A high copy rate means the LM is a copy-with-edits machine.
- **Edit magnitude.** Distance between the two rankings — how much the LM actually moved.
- **Edit accuracy.** Correlation between the LM's edit vector and the *true residual after the baseline is subtracted*. This is the honest question: given that the baseline was free, was the edit in the right direction?

A model can have high Pearson Δ, a high copy rate, and near-zero edit accuracy simultaneously. If that is the case here, it is the single most important sentence in the paper. Compute this before the full ablation ladder — it is one forward pass per case and may reshape the study.

---

## 4. Ablation ladder (decoder-side)

All arms evaluated with the same decoder family, same splits, same metric. Arms marked **[retrain]** require decoder retraining under the §0 rule 2 protocol with ≥5 seeds.

| # | Arm | Decoder input | Isolates |
|---|-----|---------------|----------|
| **D0** | Zero-change floor | — (predict no change) | Absolute floor |
| **D1** | Raw mean-shift | — (baseline reported directly, undecoded) | The published baseline column |
| **D2** | **Decoder(mean-shift)** | the mean-shift ranking from the prompt | **LM bypassed entirely.** The key arm. |
| **D3** | **Full system** | LM output | Reference condition; must match model card |
| **D4** | Sign-preserving shuffle | LM output, shuffled within up/down classes | Does *ordering* matter, or only the sign partition? |
| **D5** | Identity-shuffled, expression-matched | up/down counts preserved, gene identities replaced by expression-decile-matched random genes | Does gene *identity* matter at all? |
| **D6** | **Random-ranking decoder** [retrain] | decoder trained on random rankings | **Decoder floor.** How much is recoverable from dataset marginals alone. |
| **D7** | **Oracle-ranking decoder** [retrain] | ground-truth top-k DE ranking | **Decoder ceiling.** Best achievable through this decoder. |
| **D8** | Truncation ladder | LM output truncated to top-k, k ∈ {5, 10, 25, 50, 100, all} | Information-value curve of the LM's output |
| **D9** | Sign-counts-only | only the number of up/down genes, identities discarded | Lower bound on list information |
| **D10** | Perturbation-ID decoder [retrain] | mean-shift ranking + learned perturbation embedding | Can a tiny conditional model with the same information match the 4.5B LM? |

**D2, D6, D7, D3** are the four anchors for the credit fraction. Everything else is explanatory texture. If compute or time is short, ship those four across all datasets rather than the full ladder on one dataset.

### 4.1 Shuffle-null construction (easy to get wrong)

Naive shuffling changes list statistics in ways that confound the result — a random reordering will, on average, move highly expressed genes out of top ranks, and the decoder may be sensitive to that. Therefore:

- **D4** shuffles *within* sign class, preserving class sizes.
- **D5** matches replacement genes on baseline-expression decile *and* on detection rate, sampled from the same dataset.
- Generate ≥20 shuffle realizations per case and report the null distribution, not a point estimate.
- Verify the nulls are actually null: a correctly constructed shuffle should destroy per-perturbation specificity while preserving aggregate list statistics. Check both.

---

## 5. Prompt-channel ablations (LM-side)

These measure what the LM is conditioning on. Only the named field changes; everything else is held fixed.

| # | Arm | Change | Isolates |
|---|-----|--------|----------|
| **P1** | No baseline in prompt | remove `Mean Global prediction:` | How much the LM depends on being handed the baseline |
| **P2** | Shuffled baseline in prompt | permute the supplied ranking | Is the LM copying it? |
| **P3** | No cell state | remove `Source:` | Cell-state conditioning |
| **P4** | Mismatched cell state | `Source:` from a different cell, wrong cell type | Does it genuinely condition on the cell, or ignore it? |
| **P5** | Format control | semantically neutral reformatting (whitespace, field order where permitted) | **Control:** separates format brittleness from information loss |

**P5 is load-bearing.** If neutral reformatting alone degrades performance substantially, the LM is brittle to prompt structure and P1–P4 are confounded. Detect this in the pilot; if it fires, the LM-side arms become a robustness study and the decoder-side ladder (§4) carries the paper on its own. Note that §4 is unaffected by prompt brittleness, which is why it is the primary analysis.

---

## 6. Datasets

Chosen to **span the full range of apparent gaps**, since the cross-dataset comparison is the thesis (§1.2). Use only datasets with a shipped decoder.

| Dataset | Decoder | Apparent gap | Why included |
|---|---|---|---|
| **Tahoe** (unseen perturbation) | `tahoe` | +0.30 | Largest reported gap; chemical |
| **Norman** (both genes seen) | `norman` | +0.21 | Large gap, in-distribution, genetic; doubles available |
| **TISCH** (cross-study) | `tisch` | +0.23 | Large *relative* gap at very low absolute values — where correlation metrics are least stable |
| **VCC** (unseen perturbation) | `vcc` | +0.05 | Small gap; enables Arc `cell-eval` metrics for leaderboard comparability |
| **L1000** (unseen cell line) | `l1000` | +0.02 | Smallest reported gap; the negative control among datasets |

**Minimum viable scope:** Tahoe, Norman, and L1000 — the two extremes plus one middle. Add TISCH and VCC if Phase 3 lands cleanly. Do not start with five.

**Held-out discipline.** CellGemma was fine-tuned on these datasets. Use documented held-out splits where they exist; where they do not, label results as in-distribution. Credit decomposition is well-posed in-distribution, but the write-up must not imply generalization it has not tested.

---

## 7. Metrics and statistics

### 7.1 Metrics

- **Pearson Δ**, computed exactly as the model card computes it. Primary, for comparability.
- **Top-k DE overlap** (Jaccard, signed recall), k ∈ {50, 100}.
- **Direction accuracy** on true top-k DE genes.
- **Arc `cell-eval`** (PDS, DES, MAE) on VCC.
- **Copy rate, edit magnitude, edit accuracy** (§3).
- **D1 reported alongside every arm.** No arm is interpretable without the baseline on the same split.

Report arms as **delta over D1**, and additionally as position within the floor–ceiling band (§1.1).

### 7.2 A caution on correlation metrics at low absolute values

TISCH's 0.28-vs-0.05 is a large relative gain on a very small number, where Pearson Δ is unstable and sensitive to gene filtering and to how many near-zero-effect perturbations are in the split. For every dataset, report the distribution of per-perturbation scores, not only the mean, and report the fraction of perturbations with effectively null true effects. A mean driven by a tail is a different claim from a mean driven by the body.

### 7.3 Statistical plan

- **Bootstrap over perturbations**, never over cells; cells within a perturbation are not independent.
- For retrained-decoder arms, variance has two sources — perturbation sampling and training seed. Use a nested bootstrap and report both components separately. If seed variance dominates, say so prominently.
- Primary comparisons are preregistered: D2 vs D3, D3 vs D6, D3 vs D7, and the cross-dataset credit-fraction contrast. Holm-correct within the arm family.
- Report effect sizes with intervals. P-values secondary.
- Power check from the Phase 2 pilot before committing to the full sweep.

### 7.4 Preregistered interpretation thresholds

Write these into the preregistration so the conclusion cannot drift:

- **If D2 recovers ≥80% of D3's delta over D1:** the headline number is substantially a decoder result. State it plainly.
- **If D6 (floor) is close to D3:** the metric is dominated by dataset marginals and the benchmark is weak, independent of any model.
- **If D7 (ceiling) is close to D3:** the LM is already saturating what the decoder can express, and the decoder — not the LM — is the binding constraint. This flips the engineering recommendation entirely and is the most actionable possible finding.
- **If D4 ≈ D3 but D5 ≪ D3:** gene identity matters, fine-grained ranking does not. The LM's useful output is a *set*, not a ranking — which means a much smaller model could produce it.

---

## 8. Reference models

Not the point of the study, but they bound the result and cost little:

1. **Closed-form linear operator** (Zo-1 style, ~0.5M parameters, fitted in seconds on CPU) — recently competitive on unseen perturbations and across genetic and chemical tasks. If it matches the full stack, that bounds the value of the entire pipeline.
2. **Per-perturbation mean lookup** — for perturbations seen in training, the memorized average response. Pure memorization anchor.
3. **Nearest-neighbour retrieval** over training perturbations in a simple expression space.

These go in a single table alongside the credit decomposition, not in separate analysis.

---

## 9. Phases

### Phase 0 — Reproduction gate
- Environment, weights, decoders. Confirm the exact prompt template and the decoder's input interface from code.
- Reproduce ≥2 model-card Pearson Δ values to a stated tolerance, on different datasets (e.g. Norman seen/seen and L1000 unseen cell line).
- Confirm the decoder receives only the ranked gene list — no perturbation ID, cell metadata, or raw-count side channel.
- Determine whether decoder **training code** is released. If weights only, a faithful reimplementation is required and must reproduce shipped-decoder performance before any **[retrain]** arm is trusted.
- **Gate:** reproduction fails → stop and diagnose. Do not build arms on an unverified pipeline.

### Phase 1 — Decoder characterization
- Parameter count, architecture, input encoding, output parameterization.
- Establish **floor (D6)** and **ceiling (D7)** on one dataset with ≥5 seeds each.
- **Gate:** if ceiling ≈ floor, the decoder cannot express perturbation-specific signal at all and the entire metric is suspect — that becomes the paper, immediately. If the reimplemented decoder cannot match the shipped one, fix that before proceeding.

### Phase 2 — Pilot
- One dataset (Norman), full ladder, limited perturbation sample.
- Compute copy rate / edit accuracy (§3) — this may reshape the study.
- Run the P5 format control; pivot per §5 if it fires.
- Variance estimates, power analysis, finalize and commit preregistration.

### Phase 3 — Cross-dataset sweep
- Four anchors (D1, D2, D3, D6, D7) across all selected datasets. This is the thesis.
- Full ladder on Norman and Tahoe; anchors only elsewhere if compute is tight.

### Phase 4 — LM-side arms and reference models
- P1–P5; §8 reference models.

### Phase 5 — Analysis and release
- Credit table, floor–ceiling band figure, cross-dataset credit-fraction plot.
- Release `cellgemma-ablate`, the reporting template, the preregistration, and all cached generations.

---

## 10. Headline figures

1. **The band plot.** One row per dataset. For each, a horizontal band from decoder floor to decoder ceiling, with markers for D1 (raw baseline), D2 (decoder-only), and D3 (full system). The reader sees immediately how much room there was and how much of it the LM used.
2. **Credit fraction vs apparent gap.** Scatter, one point per dataset, with the preregistered hypothesis (§1.2) drawn as the null expectation. If the points do not lie on it, that is the result.
3. **Information-value curve.** Metric vs top-k truncation of the LM output (D8), showing how many genes of the ranked list actually matter.

---

## 11. Compute and cost

- **Model:** ~4.5B effective parameters; bf16 on one 40GB A100/H100, or a 24GB card with care.
- **Generation:** cheaper than it looks. D2, D4–D10 need **no new LM generation** — they reuse cached outputs from D3 with post-hoc manipulation. Only §5's prompt arms require fresh generation. Cache aggressively; generation is the only expensive step and it is largely a one-time cost per dataset.
- **Decoder retraining** is the volume: ~4 retrain arms × 5 datasets × 5 seeds = 100 training runs, but these are small MLPs — minutes each.
- **Rough budget:** single-digit to low-tens of GPU-hours total. This is an analysis-heavy, compute-light project. Spend the savings on more perturbations and more seeds.
- **Storage:** cache every generation, every rendered prompt, every trained decoder checkpoint. Reruns are the main time sink.

---

## 12. Repository layout

```
cellgemma-ablate/
  prereg/
    preregistration.md          # frozen before Phase 3
    deviations.md
  src/cgablate/
    pipeline/                   # prompt rendering, LM serving, caching
    decoder/                    # reference decoder, retraining protocol (single shared config)
    arms/                       # D0-D10, P1-P5 as declarative transforms on cached outputs
    nulls/                      # expression-matched shuffles, null validation
    eval/                       # metrics, cell-eval bridge, nested bootstrap
    credit/                     # floor/ceiling/credit-fraction computation
  configs/
    decoder_training.yaml       # inherited by every [retrain] arm - do not fork
    arms/                       # one per arm x dataset
  scripts/
    reproduce_modelcard.py
    characterize_decoder.py
    run_pilot.py
    run_sweep.py
  artifacts/
    generations/                # cached LM outputs, keyed by prompt hash
    decoders/                   # checkpoints, one dir per arm x seed
    credit_table/               # the publishable artifact
  tests/
  paper/
```

Conventions: every output carries the config hash, model revision, decoder checkpoint hash, and git SHA. Fixed seeds recorded in outputs. Arms are declarative transforms over cached generations, not bespoke scripts — this is what makes the harness reusable for other two-stage models.

---

## 13. Risks and kill criteria

| Risk | Mitigation / kill criterion |
|---|---|
| Decoder training code not released | Detected Phase 0. Reimplement and validate against shipped decoder before trusting any retrain arm. If it cannot be matched, drop D6/D7/D10 and ship the non-retraining ladder with the gap stated. |
| Decoder has a side channel beyond the rank list | Checked Phase 0; redesign §4 if present. |
| Seed variance swamps arm differences | Nested bootstrap; if it dominates, report that as the finding — it means published single-run decoder numbers are not reliable. |
| Shuffle nulls are not actually null | Validate explicitly (§4.1) before using them. |
| P5 format control fires | Decoder-side ladder is unaffected and carries the paper; LM-side becomes a robustness note. |
| Pearson Δ unstable on low-signal datasets | Report per-perturbation distributions and null-effect fractions, not means alone. |
| Metric definition mismatch with model card | Phase 0 gate. This is the most dangerous silent failure in the project. |

**A null result is a result.** If D2 is far below D3, D6 is far below D3, and D7 is far above D3, then the LM is doing real work in a decoder that is not the bottleneck — CellGemma is substantially what it claims to be, and that is worth publishing with the same prominence. Write the paper either way; do not let the hypothesis steer the analysis.

---

## 14. Scope boundaries

Explicitly **not** in this project:

- Whether the LM's knowledge comes from literature versus cell-state modeling. That is a separate study on gene-description prompt surgery; cite it as related work. (If both projects are being run, the §2 prompt-rendering and §11 caching layers should be shared code.)
- Retraining or fine-tuning CellGemma. Weights stay frozen; only decoders are retrained.
- Improving the model. This is an audit, not a method paper. Resist the pull toward "and here is our fix" — it weakens the finding and doubles the scope.
- Any clinical claim. The model card specifies research use only and that predictions require experimental validation.

---

## 15. Framing guidance for the write-up

The tone is audit, not takedown. The useful posture is: *this is a legitimately interesting system, here is a decomposition its own architecture makes possible, and here is what each component contributes.* Note explicitly that CellGemma is more auditable than most of its peers *because* its internal interface is a discrete gene list — that is a design virtue, and saying so costs nothing and buys credibility.

Lead with the floor–ceiling band, because it reframes the question from "is the number good" to "how much room was there, and who used it." Close with the reporting template and the argument that two-stage models should report credit decomposition by default. The target reader is someone deciding whether to commit a quarter of GPU budget to this model class; write for them.
