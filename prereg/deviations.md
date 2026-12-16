# Deviations from the specification

Every departure from `spec.md` gets an entry here with a date and a reason
(§0 rule 1). Entries are append-only.

---

## 2026-12-15 — D9 is implemented as a retraining arm

**Spec:** §4 lists **D9 (sign-counts-only)** without a `[retrain]` marker.

**Deviation:** D9 is implemented as a retraining arm
(`DecoderSource.RETRAINED`) using a 2-feature encoding
(`RankEncoding(sign_counts_only=True)`).

**Reason:** A frozen decoder has a fixed input width. "Only the number of up/down
genes, identities discarded" cannot be fed to a decoder whose input layer
expects one feature per gene; there is no way to express that input without
retraining. The alternatives were worse: feeding a count-matched random list
through the reference decoder would make D9 a near-duplicate of D5, and padding
a 2-vector into gene-width input would smuggle in an arbitrary encoding choice.

**Consequence:** D9 inherits the standard ≥ 5 seed requirement and the shared
training protocol. Its comparison to D3 is now a comparison across a retraining
boundary, which should be stated when it is reported.

---

## 2026-12-15 — D0 has no defined value under the primary metric

**Spec:** §4 lists **D0 (zero-change floor)** as the "absolute floor", reported
in the same Pearson Δ as every other arm.

**Deviation:** D0 is reported as `NaN` under Pearson Δ and is read under MAE and
direction accuracy instead.

**Reason:** Not a choice — an arithmetic fact. A constant prediction has zero
variance, so its Pearson correlation with anything is undefined. The harness
returns `NaN` rather than `0.0` deliberately, because silently coercing it to
zero would plant a fake floor in the band plot and drag any mean that included
it.

**Consequence:** Worth a sentence in the paper: the "absolute floor" of the
field's primary metric cannot be expressed in that metric. It is a small, clean
illustration of the broader point that the reported quantity is not measuring
what it is assumed to measure.

---

## 2026-12-15 — Band degeneracy is tested paired, not by marginal overlap

**Spec:** §7.4 gives thresholds for "D7 close to D3" and "D6 close to D3" but
does not state how to decide that the floor–ceiling band is resolvable at all.

**Deviation:** Degeneracy is decided by a **paired** bootstrap of
(ceiling − floor), not by asking whether the floor's and ceiling's marginal
confidence intervals overlap.

**Reason:** Both arms are scored on the same perturbations, so their marginal
intervals share most of their variance. Requiring the margins to be disjoint is
a much stricter and statistically wrong criterion — in testing it declared
bands degenerate whose paired difference was unambiguous and nearly
variance-free. The paired test is consistent with how every other arm
comparison in §7.3 is specified.

**Consequence:** Floor and ceiling seed variance is *not* folded into this test;
it is reported separately on each estimate, per §7.3. A band that is resolvable
on perturbation sampling but swamped by seed variance will therefore show as
"resolvable" with a prominent seed-dominance warning, which is the honest
presentation of that situation.

---

## 2026-12-15 — Reference decoder backend is the closed-form ridge, pending Phase 1

**Spec:** §2 describes the decoder as a "small dataset-specific MLP".

**Deviation:** `configs/decoder_training.yaml` ships with `backend: ridge`, the
exact closed-form linear decoder, rather than the torch MLP.

**Reason:** The shipped architecture is unknown until Phase 1 characterises it
from code, so any MLP configuration committed now would be a guess with the
authority of a config file. The ridge backend is exact (no training seed), runs
on CPU in seconds, and doubles as the §8 reference model #1, so it lets the
whole ladder, the nulls and the statistics be validated before the real decoder
is in hand.

**Consequence:** Floor and ceiling measured under this backend are the floor and
ceiling of *this* decoder, not of the shipped one, and must not be reported as
the latter. Phase 1 must switch `backend` to `mlp` with the measured
architecture and re-run. Until then, every artifact carries
`metric_definition_id` and the config hash so unmigrated results are
identifiable.

## 2026-12-15 — Norman gene-panel selection rewritten after it failed on real data

**Spec:** Sec. 13 requires the dataset preprocessing to match the model card's
own gene filtering, and names a metric mismatch the project's most dangerous
silent failure.

**Deviation:** The adapter's first `highly_variable` rule -- a raw
variance-to-mean ratio on control cells -- was replaced by dispersion z-scored
within expression bins, plus a new `min_detection_rate` floor (default 0.05).
The raw ratio is kept as an explicitly named `dispersion_ratio` option.

**Reason:** Measured on the real release (9,702 control cells, 19,791 eligible
genes), the raw ratio selected a 2,000-gene panel with **median detection rate
0.001** -- genes seen in about 0.1% of control cells. For a rare gene the ratio
is inflated by a handful of large values, so it outranks every genuinely
expressed gene. For comparison on the same cells: `top_expressed` gives median
detection 0.800, binned dispersion with the floor gives 0.296. A Pearson
computed over the original panel would have been measuring sampling noise, and
would have looked like a real number. The fixtures could not have caught this:
the pathology needs a realistic abundance distribution.

**Consequence:** Any result produced by the adapter before this change is void.
The panel is still not verified against the model card -- `min_detection_rate`
and the binning are conventional choices, both hashed into the preprocessing
fingerprint, and `verified_against_model_card` remains False.

---

## 2026-12-15 — Dataset `notes` were lost by the interchange format

**Spec:** Sec. 11 requires provenance to travel with every artifact.

**Deviation:** `save_npz`/`load_npz` now round-trip `Dataset.notes`.

**Reason:** `notes` carries the preprocessing id, the split, and the
`verified_against_model_card` flag. It was written but never read back, so a
dataset loaded from disk presented itself as having no provenance at all -- an
unverified dataset silently losing the fact that it is unverified.

**Consequence:** Datasets built before this change must be rebuilt to carry
their provenance. There is a regression test.

---

## 2026-12-15 — `characterize_decoder.py` no longer fabricates a reference decoder

**Spec:** Standing rule 2 -- any retraining arm must match the reference
training protocol exactly; Sec. 13 -- no silent metric substitution.

**Deviation:** The script built a `SimulatedLM` and fitted a "reference"
decoder from it on *every* path, including `--dataset norman`. It now does so
only under `--synthetic`, and reports which decoder it characterised.

**Reason:** Phase 1 runs only D6 and D7, which retrain under the shared protocol
and never read a reference decoder, so the published floor and ceiling were
unaffected -- verified by re-running: both are unchanged to four decimals. But
any REFERENCE arm added to that script later would have silently reported
simulated numbers against a real dataset.

**Consequence:** On real data the characterised decoder is now reported as a
protocol-matched refit (`decoder_is_shipped_checkpoint: false`), not as the
shipped checkpoint. A reference arm on real data fails loudly until the
checkpoint exists.

---

## 2026-12-15 — First real Phase 1 result (Norman), recorded before any LM arm

**Spec:** Sec. 9 -- establish the decoder floor and ceiling before building
ablation arms.

**Deviation:** None. Recorded here because it is the first measurement on real
data and it constrains how later arms may be read.

**Reason/result:** Norman GSE133344, 91,168 cells after QC, 2,000-gene panel,
131 held-out doubles, 5 seeds, ridge backend, metric id `phase1-draft`:

| arm | what it has | Pearson |
|-----|-------------|---------|
| D6 floor | no perturbation-specific signal | 0.5811 [0.5297, 0.6278] |
| D1 | raw in-prompt mean shift, no decoder | 0.5912 [0.5401, 0.6367] |
| D7 ceiling | ground-truth DE ranking | 0.8339 [0.8104, 0.8559] |

Paired band (ceiling - floor) = 0.2528 [0.2213, 0.2880]; the gate passes.
D1 - D6 = 0.0100 [0.0071, 0.0132], placing the raw mean shift 4.0% up the band.

**Consequence:** On this dataset, under this metric definition and this
preprocessing, a predictor with **no perturbation-specific information scores
about 0.58**, and only 0.25 of correlation separates that from a perfect DE
ranking. Any headline Pearson near 0.6 on Norman is therefore consistent with
zero perturbation-specific signal, which is what makes the credit fraction --
not the gap over baseline -- the quantity worth reporting. These are *this*
ridge decoder's numbers under an unverified metric and unverified
preprocessing; they are not CellGemma's and are not comparable to the model
card. D2 and D3 cannot be computed at all until the shipped decoder and cached
generations exist, and D2 correctly refuses rather than substituting a stand-in.

---

## 2026-12-16 — The reference artifacts were read; three assumptions were wrong

**Spec:** Standing rules 2 and 4 -- match the reference training protocol and the
published metric exactly. Phase 1 (Sec. 9) requires the decoder's actual
architecture, parameter count and input encoding to be read from code.

**What was found.** `google/cellgemma-e4b` was released 2026-12-01 and its card,
weights and decoders are public. `decoders/norman/` was downloaded (12,100
bytes) and loaded. Three assumptions baked into this harness were wrong:

1. **Decoder size.** Assumed a decoder on the order of 10^6 parameters; the
   ridge stand-in reported 4,002,000. The released decoder has
   `input_dim=12`, `hidden_dims=[32, 32, 32]` and **2,619 learnable
   parameters** -- about 1.7 million times smaller than the LM's 4.5B
   effective parameters. "The small dataset-specific MLP" is smaller than the
   phrase suggests by three orders of magnitude.

2. **Input encoding.** Assumed a vector over the gene panel (one-hot,
   rank-weighted or rank-reciprocal, possibly truncated). The real decoder
   scores **one (gene, rank) pair at a time** from twelve features --
   `[is_up, rank, n_up, n_down] + task_one_hot(8)` -- plus that gene's
   baseline expression. **No feature encodes gene identity.** Two different
   genes at the same position in the same-shaped list receive byte-identical
   input; there is a test for this. Every bit of gene-identity information in
   a prediction therefore arrives through which genes Stage 1 named and in
   what order, which is exactly the quantity the credit decomposition prices.
   A further consequence: genes Stage 1 does not name keep a residual of
   exactly zero and fall back to the mean shift.

3. **The prompt.** `DEFAULT_PREAMBLE` was a plausible paraphrase of our own
   invention and was wrong in every clause. The card gives the preamble
   verbatim and states that the template is fixed and that changing it
   degrades predictions. It is now transcribed word for word, with the Gemma 4
   turn wrapper, the `Target: ` suffix, the blank-line section separators and
   the evaluation sampling configuration (`do_sample=True`, `temperature=0.7`,
   `max_new_tokens=8192`). `verified_against_reference` is now True and
   `template_id` is `modelcard-2026-12-01`. P5 measures prompt-format
   sensitivity, so a wrong reference would have made P5 measure nothing.

**Consequence:** The ridge decoder is not a stand-in for the shipped one in any
useful sense -- different size, different input, different output
parameterisation. RETRAINED arms (D6, D7) remain valid as statements about a
protocol-matched refit. REFERENCE arms must use
`cgablate.decoder.shipped.ShippedExpressionDecoder`, which loads the released
weights rather than rebuilding them (`reimplemented=False`).

---

## 2026-12-16 — Our preprocessing does not match the card's; shipped-decoder numbers withheld

**Spec:** Sec. 13 -- a metric definition mismatch is the project's most
dangerous silent failure.

**Deviation/finding:** The shipped decoder was run on our Norman build and the
result is **not reportable**. Diagnostics:

- The card pseudobulks raw counts, then library-size normalises, then applies
  log1p. Our adapter normalises and log1p's *per cell*, then averages per
  perturbation. These do not commute.
- Against the released `k562` control cells in `controls_sample.json`, our
  panel's baseline expression is **3.1x smaller at the median** (0.171 vs
  0.536 over non-zeros). The decoder's output branch is
  `ctrl_safe * (exp(x / ctrl_safe) - 1)`, which is acutely sensitive to the
  scale of the baseline it is handed.
- Our panel is 2,000 highly variable genes; the reference gene set is about
  18,200 protein-coding genes.
- Our baseline is a mean across control cells; the card's is a single control
  cell's profile.

The symptom that exposed it: fed a **perfect** oracle DE ranking at k=10, the
shipped decoder scored -0.22 on the residual, *worse* than a random ranking at
-0.01. A decoder behaving sanely cannot do that. The numbers are therefore
evidence of an input mismatch, not a measurement of CellGemma, and are recorded
here rather than published.

For reference while this is fixed: the released `mean_delta_global.json` covers
80.8% of our panel and correlates +0.8703 with the mean shift our adapter
computes, so the adapter is close but not equivalent.

**Consequence:** No REFERENCE-arm result may be reported until the adapter
pseudobulks and uses the reference gene set. D6/D7 under the ridge refit are
unaffected, since they never touch the shipped decoder or its expected input
scale. Rebuilding requires re-downloading the GEO matrix, which was deleted at
the user's request after the previous build.

---

## 2026-12-16 — P1 and P3 inherit a preamble confound from the real prompt

**Spec:** Sec. 5 -- each prompt variant changes exactly one field.

**Deviation:** P1 (drop the in-prompt mean-shift field) and P3 (drop the source
field) leave the preamble untouched, so the prompt still says "You are given the
dataset-wide average prediction in 'Mean Global prediction:'" when that field
has been removed.

**Reason:** The alternative -- amending the preamble to match -- changes two
things at once in an arm whose purpose is to isolate one. Neither choice is
clean. Leaving the preamble fixed keeps the reference text exactly as released
and confines the change to the field itself.

**Consequence:** P1 and P3 measure "field removed, instructions unchanged", not
"field removed from a self-consistent prompt". A model that conditions on the
preamble's promise may react to the inconsistency rather than to the missing
information, which would inflate the apparent importance of both fields. Any P1
or P3 result must carry this caveat. A test pins the behaviour so it cannot
later be mistaken for a bug.

---

---

## Template for new entries

```
## YYYY-MM-DD — <one-line summary>

**Spec:** what the specification says.
**Deviation:** what was done instead.
**Reason:** why.
**Consequence:** what this changes about interpreting the results.
```
