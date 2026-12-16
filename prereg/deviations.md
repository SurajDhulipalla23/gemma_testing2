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

---

## Template for new entries

```
## YYYY-MM-DD — <one-line summary>

**Spec:** what the specification says.
**Deviation:** what was done instead.
**Reason:** why.
**Consequence:** what this changes about interpreting the results.
```
