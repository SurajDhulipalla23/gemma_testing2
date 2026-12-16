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

---

## Template for new entries

```
## YYYY-MM-DD — <one-line summary>

**Spec:** what the specification says.
**Deviation:** what was done instead.
**Reason:** why.
**Consequence:** what this changes about interpreting the results.
```
