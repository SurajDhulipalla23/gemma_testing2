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

## 2026-12-16 — CORRECTION: the earlier diagnosis was wrong about the cause

**What the previous entry said.** That the shipped decoder scoring a perfect
oracle ranking *below* random (-0.22 vs -0.01 at k=10) was caused by our
preprocessing handing it baseline expression 3.1x too small.

**What it actually was.** Testing the decoder outside the list lengths it
operates on. Probing the released weights directly: the sign convention is
correct (`is_up=1` produces a positive delta), but `rank` interacts with
`n_up`/`n_down`, and within a 25-gene list the predicted delta changes sign by
about rank 10. The card specifies `max_new_tokens=8192`, so real generations are
hundreds to thousands of genes long. At k=10-50 the decoder was being asked for
something it never sees in use, and the negative numbers were an artifact of our
probe, not of the decoder or of the data.

At realistic lengths it behaves exactly as its structure predicts. Fed a random
gene list it scores **0.000 on the residual at every k** -- the clean floor a
decoder with no gene-identity input must have, since a random list tells it
nothing.

**The preprocessing was also wrong**, and fixing it mattered independently (see
the next entry); but it was not the cause of this symptom. Recorded as a
correction rather than an edit, so the mistaken inference stays visible.

---

## 2026-12-16 — Pseudobulk rebuild reproduces the published baseline

**Spec:** Standing rule 4 -- match the published metric exactly. Phase 0.

**Change:** The adapter now follows the card's recipe: sum **raw counts** per
perturbation, then library-size normalise, then log1p (`aggregation="pseudobulk"`,
the default). The previous `per_cell_mean` path is kept, named honestly, and
does not match the card. The gene panel is now the decoder's own gene space,
taken from the released `mean_delta_global.json` (18,149 genes, of which 17,169
are present in the GEO release and 980 are absent and reported), and the
dataset-wide mean shift is the **released** vector rather than one we compute.

**Result -- the pipeline now reproduces the model card's own baseline:**

| quantity | ours | model card |
|---|---|---|
| D1, mean shift alone, Pearson on LFC | **+0.5432** | **0.53 ± 0.05** |

That is within a quarter of one standard deviation, computed on 131 held-out
doubles under the card's "both genes seen" condition. It is the first real
evidence that our Norman build and the published pipeline measure the same
thing. `verified_against_model_card` nevertheless stays False: one matching
number is agreement, not proof, and the remaining baseline-pooling question
below is unresolved.

**Open:** our control profile is pooled over all 9,702 control cells, while the
released `controls_sample.json` profiles look like single deeply-sequenced cells
(31.2% of genes detected, median non-zero 0.536 against our 0.073). Normalising
to a fixed library size and then taking log1p is not invariant to pooling depth,
because pooling detects more genes and so splits the same budget more ways. This
does not affect D1, which uses no baseline expression, but it does affect every
arm that runs the decoder.

---

## 2026-12-16 — First measurement of the shipped decoder's expressible range

**Spec:** Sec. 1.1 -- the credit decomposition needs a decoder floor and ceiling;
Sec. 9 Phase 1; Sec. 4 (D8) -- the truncation ladder.

**Method:** The released decoder (2,619 parameters) scored on 131 held-out Norman
doubles, fed three rankings at each length: the ground-truth residual ranking
(oracle), the same gene set with its order destroyed (shuffled), and a random
gene set (floor). Metric is Pearson on the LFC, which is the card's Pearson Δ.

| k | floor (random) | shuffled | oracle |
|---|---|---|---|
| 200 | +0.4340 | +0.4636 | +0.6131 |
| 500 | +0.3119 | +0.3957 | +0.6197 |
| 1000 | +0.2419 | +0.3777 | +0.6629 |
| 2000 | +0.1918 | +0.3921 | +0.7144 |
| 4000 | +0.1452 | +0.3811 | **+0.7450** |

Reproduced by ``scripts/characterize_shipped.py --seed 0``; the oracle column is
deterministic, the other two are random draws and move in the third decimal with
the seed. Figures above were first obtained from ad-hoc probes and have been
restated here as that script emits them.

Reference points on the same 131 perturbations: D1, the in-prompt mean shift
alone, is +0.5432; the card reports CellGemma 0.74 ± 0.02 and a mean-shift
baseline of 0.53 ± 0.05.

**Three findings.**

1. **A bad ranking is worse than no ranking.** The floor (+0.1418 at k=4000) sits
   far *below* the mean shift alone (+0.5432). Feeding the decoder a random gene
   list does not leave the baseline untouched -- it actively corrupts it, because
   every named gene receives a residual. Any "floor" defined as *random input*
   therefore understates the no-information level, and D6 as specified measures
   corruption rather than ignorance. The honest no-information reference for this
   system is D1, not D6.

2. **Order carries more than membership.** At k=2000, destroying the order of the
   oracle's own gene set costs 0.322 of the 0.523 the oracle gains over the
   floor; set membership alone retains the rest. On the residual metric the split
   is sharper: identity-only +0.283 against identity-plus-order +0.681.

3. **The published gap is approximately the whole expressible range.** The band
   from "mean shift alone" (+0.5432) to "oracle through this decoder" (+0.7450)
   is **0.2018 [0.1696, 0.2371]** paired. The card's published improvement for
   this split is 0.74 - 0.53 = **0.21**. The reported gain is therefore close to
   the entire range the decoder can express, and the published full-system score
   sits at the top of our oracle band.

**Consequence and caution.** Finding 3 bears directly on the preregistered
hypothesis, but it does not yet confirm it, and it admits more than one reading:
the LM's ranking may genuinely be near-oracle on this split; our oracle may be
weaker than a true ceiling; or the metric may saturate because the mean shift
already supplies most of the LFC. Distinguishing these needs D3 -- the real
generations through the real decoder -- which needs the 4.5B LM. What can be
said now is narrower and still useful: **on this split the decoder can express at
most about 0.20 of Pearson Δ above the baseline already supplied in its prompt**,
so no amount of Stage-1 improvement could have produced a larger gap than the one
reported. All numbers are under an unverified metric definition and the
unresolved pooling question above.

---

---

## Template for new entries


## 2026-12-16 -- Three reference-prompt errors found while wiring the LM

Found by transcribing the card's `build_prompt` and inference block against our
renderer, before any generation was run. All three were in the harness, not the
spec, and none would have surfaced as a failure: each produces a well-formed
prompt and a scoreable number.

**1. The Mean Global field was the wrong kind of object.** We rendered
`case.mean_shift.tokens`, a *signed* `+GENE`/`-GENE` residual ranking. The card
renders `top_genes(max(0, control + mean_delta))`: the genes of the mean-shifted
baseline **profile**, ranked by expression, highest first, zeros dropped, and
**unsigned**. Only the model's output carries signs. So we were handing the
model a differential list where it expects an expression list.

**2. The prompt never ended with `Target: `.** The card ends the prompt with
that cue after a single newline and the model continues from it. Without it,
nothing cues the list.

**3. The perturbation field used a bare description.** We wrote
`"CRISPRa activation of A and B (double)"`. The card requires the gene's
knowledge-graph sentence from `kg_sentences.json` "rather than the bare gene
symbol", with each gene of a combination written in full. The released entries
are not prose but multi-line blocks of functional relations, used verbatim after
the field label.

**Deviation:** none -- these are corrections toward the reference, not away from
it. No generation had been run, so nothing is invalidated retroactively.
**Reason:** standing rule 4 (match the published metric exactly) extends to the
input the metric is computed on.
**Consequence:** had any of the three survived into a D3 run, the arm would have
measured a model given a different prompt from the published one, and the credit
fraction would have been attributed to the LM's ability rather than to our
prompt error. Guarded by tests that assert the field is unsigned and
expression-ordered, and that the prompt ends with the cue.

## 2026-12-16 -- The CRISPRa field label is undocumented; resolved empirically, not guessed

The card gives exactly one genetic-perturbation label, `Gene knockdown:`, and
its worked example is a K562 CRISPRi knockdown. **Norman is CRISPR activation.**
The card lists Norman among the fine-tuning datasets and ships a `norman`
decoder, so the model has certainly seen CRISPRa data, but it never states the
label used for it.

**Deviation:** the label is an explicit parameter (`CANDIDATE_FIELDS`) rather
than a single silent choice. `Gene knockdown:` is the default because it is the
only label the card documents.
**Reason:** three readings are consistent with the card -- activation shares the
knockdown label, it has an undocumented label of its own, or the distinction is
carried only by the choice of decoder. Picking one in silence would bury a
prompt-format confound inside every arm, which is exactly what the P-family is
meant to expose.
**Consequence:** the choice must be resolved by generating under each label and
comparing against held-out truth before D3 is interpreted. Until then every
generation carries its label in the run report, and a reported LM credit
fraction is conditional on it.

## 2026-12-16 -- Four Norman genes absent from the released kg sentences; three recovered by documented rename

**Deviation:** `LEGACY_SYMBOL_ALIASES` maps `ELMSAN1 -> MIDEAS`,
`KIAA1804 -> MAP3K21`, `C3orf72 -> FOXL2NB`. `C19orf26` is *not* mapped: it
corresponds to the pseudogene `ZNF849P`, which the release does not carry, so
its 2 cases are dropped. 234 of 236 cases survive; 130 of 131 held out.
**Reason:** the 2019 Norman release predates HGNC renames, and
`kg_sentences.json` is keyed by the current symbol. Without the map these look
like missing data. The alias applies only when the original is absent **and**
the target present, so it can never redirect a gene the release already knows.
An absent gene raises rather than falling back to the bare symbol, because
substituting a symbol for a sentence changes the model's input invisibly.
**Consequence:** 2 held-out cases fewer than the nominal 131. Any comparison to
a published figure computed on all 131 carries that difference. Caught a bug in
the alias table itself on the way: keys were mixed-case while lookups upper-case
first, so `C3orf72` never matched; now pinned by a test.

## 2026-12-16 -- The LM backend diverged from the card's inference block in five ways

Written before the card was transcribed. `do_sample=False` against the card's
`True`; no `temperature` at all against `0.7`; `max_new_tokens=512` against
`8192`; the prompt tokenised raw rather than wrapped in the Gemma turn format
with `add_special_tokens=False`; and generation stopping only at EOS, not at the
end-of-turn token.

**Deviation:** the defaults are now the card's. The previous greedy default
survives as `--greedy` and is recorded as a deviation when used.
**Reason:** the old docstring argued greedy decoding avoids a variance component
the Sec. 7.3 plan does not model. That is true and it is still the wrong call:
it measures a different system from the one whose number is published. The
variance belongs in the statistical plan, not removed from the system. Separately,
512 tokens truncated any longer list and then scored it as complete, and a raw
tokenisation emits two `<bos>` tokens.
**Consequence:** generation is now a variance source that the nested bootstrap
must account for alongside training-seed variance. Seeds are recorded per run.
Measured prompt length is 4,491-5,486 tokens (median 4,896) on held-out cases,
inside the 8,192 the prompt may occupy when `max_new_tokens=8192` in a 16,384
context, so the two settings are jointly feasible.


## 2026-12-16 -- First real generations: the reference setup truncates every case

Measured on an M-series Mac (38.6 GB unified memory, `mps:0`, bfloat16), one
held-out case (`AHR+FEV`) at the card's own settings.

| | |
|---|---|
| time | 975.3 s for 8,192 new tokens (8.4 tok/s) |
| named genes | 2,446 (+1,493 / -953) |
| in panel | **100%** |
| stopped by | the token cap, **not** end-of-turn |

**The model does not finish within `max_new_tokens=8192`.** At ~3.35 tokens per
named gene, the cap admits roughly 2,450 genes of a list the model is still
extending. This is the card's own setting, so truncation is part of the
reference behaviour rather than a deviation of ours -- but it is not neutral.

**Truncation is not composition-neutral.** The sign mix drifts along the list:

| positions | share up-regulated |
|---|---|
| 0-200 | 48% |
| 1,000-1,200 | 71% |
| 2,200-2,446 | 100% |

The model interleaves up and down genes early, exhausts the down-regulated ones
it is confident about, and then emits only up-regulated genes. So cutting the
list at 8,192 tokens removes a tail that is **entirely up-regulated**, which
changes the `n_up`/`n_down` features the shipped decoder reads -- they are
global counts over the list, so they are counts over a truncated list.

**Deviation:** none; this is the reference configuration.
**Consequence:** two things to carry into D3. First, any arm that varies list
length (D8) is also varying sign composition, so the truncation ladder cannot
be read as a pure membership/ordering manipulation at lengths near the cap.
Second, the decoder's `n_up`/`n_down` inputs are properties of where generation
stopped as much as of what the model believes, which is a side channel the
Sec. 5 audit should name explicitly.

**Cost, now known rather than guessed:** 975 s/case gives **~35 h** for one
130-case pass over the held-out split, and ~176 h for the five-arm prompt
family. D3 is therefore a deliberate, scheduled run on this hardware, not
something to start incidentally. `--limit` defaults to a smoke test for that
reason, and generations are cached so a pass can be resumed rather than
repeated.


## 2026-12-16 -- First D3 result: the real generation does not beat supplying no ranking

20 of 130 held-out Norman cases, generated by `google/cellgemma-e4b` at the
card's own settings and scored through the **released** decoder. All four arms
paired on the same 20 cases, oracle list length matched to each case's own
generated length.

| arm | Pearson Δ (LFC) | on the residual |
|---|---|---|
| D1 mean shift alone | **+0.4970** | undefined (constant) |
| floor, random ranking | +0.2576 | +0.0052 |
| **D3, real generation** | **+0.4363** | +0.2210 |
| oracle, true DE ranking | +0.6157 | +0.5366 |

Paired over the 20 cases: **D3 − D1 = −0.0608 [−0.1360, +0.0156]**, and
oracle − D1 = +0.1187 [+0.0486, +0.2018].

**The real generation scores slightly below giving the decoder no ranking at
all, and the interval straddles zero.** On this sample the LM's contribution is
not distinguishable from zero. Meanwhile the spec's own credit fraction reads
**0.499** -- "the LM realises half the expressible range" -- because its
denominator starts from the corrupted floor rather than from the uninformed
baseline. The honest fraction is **−0.512**.

That is the preregistered hypothesis (Sec. 1.2) showing up in the first real
measurement: the apparent gap over baseline does not track the LM credit
fraction. It is one dataset, one sample and one metric definition, and it is
not yet evidence for the claim -- but it is the predicted shape.

**Deviation, and a flaw in our own run:** `--limit 20` took the split's first 20
cases, which is **alphabetical by perturbation**. Those 20 span only 8 distinct
first genes, with `CBL` alone accounting for 6. They are gene neighbourhoods,
not 20 independent draws, while the bootstrap over perturbations assumes
exchangeable draws -- so the stated interval overstates the effective sample
size. `--sample random` is now the default and the chosen sample's spread of
first genes is printed.
**Reason:** convenience. The subset was chosen to get the chain working, before
it was being read as an estimate.
**Consequence:** the point estimate stands as "D3 did not beat D1 on these
cases"; the confidence interval should not be quoted as a 20-case interval
until the pass is redrawn as a random sample. The ranking is strongly
non-uniform across the split (6 of 20 cases truncated at the token cap, list
lengths 229-3,218), so a clustered sample is a real risk rather than a
theoretical one.

**Still open, and all of it bears on reading this number:** the control profile
pools all 9,702 control cells while the released controls look like single deep
cells; the CRISPRa field label is undocumented and this run used the card's only
documented label; and truncation removes an all-up tail, so `n_up`/`n_down`
partly encode where generation stopped. [erratum 2026-12-22: "all-up" generalized one case; pooled over the 48 capped cases the tail is 64% up, not 100%.]

**Cost, corrected:** the single-case measurement of 975 s was unrepresentative.
Over 19 fresh generations the mean is 341.7 s with a **median of 117.4 s** --
the distribution is bimodal, 6 of 20 running to the 8,192-token cap at ~850 s
and the rest stopping at end-of-turn in 60-240 s. A full 130-case pass is
therefore **~12.3 h**, not the ~35 h a single case implied.

## 2026-12-17 -- The 20 cases redrawn at random: the result holds

**Spec:** §0 rule 1, and the bootstrap over perturbations in §6, both assume the
cases scored are exchangeable draws from the split.

**Deviation repaired:** the previous entry's clustered, alphabetical sample was
redrawn with `--sample random --seed 0`, which is now the default. The new 20
span **18 distinct first genes** (against 8) and **28 distinct genes across both
positions**, with no gene appearing in more than 3 of the 20 pairs. The two
samples **share 3 of 20 cases** (`AHR+KLF1`, `BAK1+TMSB4X`, `C3orf72+FOXL2`),
so the redraw is 17 fresh cases rather than a fully disjoint second sample; the
earlier generations are kept at `artifacts/generations/norman_ref.jsonl` and
the new ones at `artifacts/generations/norman_rand.jsonl`.

**Result** (all four arms paired on the same 20 cases, 2,000 bootstrap draws
over perturbations, metric `pearson_delta_lfc`):

```
arm                           Pearson d (LFC)     residual
  D1  mean shift only                +0.5328        undef
  floor  random ranking              +0.2523      +0.0003
  D3  real generation                +0.4812      +0.2926
  oracle  true DE ranking            +0.6541      +0.5665

  D3     - D1     : -0.0516 [-0.1272, 0.0301]
  oracle - D1     : +0.1213 [ 0.0282, 0.2372]
  D3     - floor  : +0.2289 [ 0.1621, 0.3004]
  oracle - floor  : +0.4018 [ 0.3330, 0.4773]

  honest  (D3-D1)/(oracle-D1)       : -0.425
  spec    (D3-floor)/(oracle-floor) : 0.570
```

**Consequence:** the finding survives the redraw, and the interval is now
quotable as a 20-case interval. `D3 - D1` is **-0.0516 [-0.1272, +0.0301]** --
the real generation is not distinguishable from supplying the decoder no
ranking at all, and its point estimate is on the wrong side of zero. The
clustered sample gave -0.0608 [-0.1360, +0.0156]; the two agree in sign and
magnitude across samples differing in 17 of 20 cases, which is what makes the
repair reassuring rather than merely tidier -- though with 3 cases shared the
two estimates are near-independent, not independent. The spec's own credit fraction reads **0.570** on exactly the same
generations, because its denominator starts from a corrupted floor rather than
an uninformed baseline. Both numbers come from one run of one arm on 20 of 130
cases of one dataset: this is the predicted shape of the preregistered
hypothesis, not yet evidence for it.

**Still open after the redraw:** Norman is a combinatorial design, so genes
recur across pairs (9 of the 28 appear more than once here). The bootstrap
resamples perturbations as exchangeable units, so the effective n is somewhat
below 20 and the interval is still mildly optimistic -- that is a property of
the dataset rather than of the draw, and it cannot be fixed by sampling. Every
caveat in the previous entry stands unchanged: the pooled control profile, the
undocumented CRISPRa field label, and the all-up truncation tail (5 of 20 cases
hit the 8,192-token cap here). [erratum 2026-12-22: "all-up" generalized one case; pooled over the 48 capped cases the tail is 64% up, not 100%.]

**Cost:** 20 fresh generations at a mean of 324.2 s, **median 147.1 s**, 9.9
new tokens/s, confirming the corrected projection -- a full 130-case pass is
**~11.7 h**.

## 2026-12-17 -- CORRECTION: the redraw is not disjoint from the first pass

**What was claimed:** commit 7c9d0fd, and the README and deviations entry it
carried, state that the random redraw "shares NO cases with the first pass".

**What is true:** the two 20-case samples **share 3 cases** -- `AHR+KLF1`,
`BAK1+TMSB4X` and `C3orf72+FOXL2`. The redraw is 17 fresh cases, not 20.

**How the error happened:** the overlap was checked with a throwaway preview
script that drew its sample from the **131** test cases *before* the
`kg_sentences` filter, while `scripts/generate.py` draws from the **130** that
survive it. Same seed, different population, therefore a different draw -- and
the preview's "already cached: 0 of 20" described a sample that was never run.
The real overlap only surfaced when the two caches were merged for the full
pass and 3 of 20 records deduplicated by prompt hash.

**Consequence:** the agreement between the two passes is across samples
differing in 17 of 20 cases rather than fully disjoint ones, so the two
estimates are near-independent rather than independent. The conclusion is
unchanged and the numbers are unchanged; only the strength of the
cross-sample argument is slightly weaker than stated.

**Lesson, applied:** a throwaway preview that duplicates production sampling
logic can silently disagree with it. The overlap figure now comes from the same
filter-then-sample path the generator uses, and the merge checks every cached
prompt hash against the current held-out prompts rather than trusting case ids.

## 2026-12-18 -- D3 on all 130 held-out cases: the generation is reliably worse than no ranking

**Spec:** §1.1 defines the LM credit fraction; §1.2 preregisters that the
apparent gap over baseline does not track it. §7.3 requires Holm-Bonferroni
within an arm family.

**Result** (130 of 130 held-out Norman cases, real generations through the
released decoder, all four arms paired on the same cases, 2,000 bootstrap draws
over perturbations, metric `pearson_delta_lfc`):

```
arm                           Pearson d (LFC)     residual
  D1  mean shift only                +0.5425        undef
  floor  random ranking              +0.2497      +0.0013
  D3  real generation                +0.4688      +0.2556
  oracle  true DE ranking            +0.6756      +0.5804

  D3     - D1     : -0.0737 [-0.1052, -0.0376]
  oracle - D1     : +0.1331 [+0.1023, +0.1713]
  D3     - floor  : +0.2191 [+0.1930, +0.2445]
  oracle - floor  : +0.4259 [+0.3959, +0.4552]

  honest  (D3-D1)/(oracle-D1)       : -0.553
  spec    (D3-floor)/(oracle-floor) : 0.514
```

**Consequence:** on 20 cases `D3 - D1` straddled zero; on 130 the interval
excludes it. The real generation does not merely fail to help the released
decoder, it **costs** it -0.0737 of Pearson delta against supplying no ranking
at all. All four comparisons survive Holm correction at family alpha 0.05
(adjusted p = 0.0020 each).

**Added in this commit, because the spec requires it and the scorer did not do
it:** `scripts/score_d3.py` now computes a bootstrap p-value per comparison and
Holm-corrects the family, writing the result into the artifact. It also prints
that a bootstrap p-value cannot fall below `1/(n_boot+1)`: all four raw values
sit exactly on that floor at `n_boot=2000`, so the honest reading is "below
1/2001", not "equal to 0.0005". Reporting a resolution floor as a measured
figure would overstate the precision of every arm comparison in the project.

**Pass health:** zero empty parses across all 130, 100% of named genes in-panel,
list lengths 100-3,222, median 925 named; 48 of 130 ran to the 8,192-token cap.

**Still open, unchanged by the larger sample:** the pooled control profile, the
undocumented CRISPRa field label, and the all-up truncation tail. [erratum 2026-12-22: "all-up" generalized one case; pooled over the 48 capped cases the tail is 64% up, not 100%.] The larger
sample fixes the sampling objection and nothing else -- it is still one dataset,
one arm and one metric definition, and the three caveats above are each capable
of moving the baseline this result is measured against.

## 2026-12-18 -- The control-profile question, resolved against the release (and my mechanism was backwards)

**The open caveat:** our panel's baseline is a pseudobulk profile pooled over
all 9,702 Norman control cells, while the released `controls_sample.json`
"looks like single deep cells". Normalise-then-log1p does not commute with
pooling depth, so the worry was that the baseline every arm is measured against
is on the wrong scale.

**What the release actually contains** (`scripts/characterize_controls.py`):
100 individual K562 control cells (CVCL_0004) over 18,238 genes. Each carries a
`prompt_sentence` of exactly 1,000 genes, and that sentence is **that cell's own
top-1000 ranked by its own expression** -- verified on all 100 cells as
monotonicity rather than elementwise equality, because there are a median of
**120 distinct values per 1,000 genes** and ties dominate the order, so any two
correct rankings disagree on their arrangement. So the reference `Source:` field
is per-cell and varies case to case; ours is one pooled ranking shared by all
130 cases.

**Order agrees; level does not.**

```
top-1000 overlap, released cell vs released cell : median 0.692 [0.581-0.785]
top-1000 overlap, OUR pooled list vs a released cell : median 0.685 [0.516-0.749]

profile                           sum   detected   nz median
  ours (pseudobulk, all control) 2957.6     76.8%      0.0730
  released, median cell          3999.2     32.0%      0.5147
  released, mean of 100 cells    3959.8     63.5%      0.1855
```

Our list sits as close to a released control cell as released cells sit to each
other, so as a **ranking** the pooled source is inside the release's own spread.
The per-gene **level** is not: 1.95x on co-detected genes against the median
released cell. (The 7x that the median-nonzero figures suggest compares medians
taken over different detection masks and overstates it; 1.95x is the paired
per-gene figure and is the honest one.)

**Why the level could have mattered, and the test.** The shipped decoder's
negative branch is `ctrl_safe * (exp(x / ctrl_safe) - 1)`, bounded below by
`-ctrl`, so a prediction can never drive expression below zero. Too small a
`ctrl` compresses **down-regulation predictions only**. D1 does not pass through
the decoder at all -- it is the mean shift broadcast -- so a ctrl scale error
moves D3, the floor and the oracle while leaving D1 fixed. That is a live
confound in the headline result, not a hypothetical one.
`scripts/sensitivity_baseline.py` sweeps the scale over the 130 cached
generations, changing only the ctrl feature and holding targets, mean shift and
rankings fixed:

```
 scale        D1     floor        D3    oracle     D3-D1                 95% CI   honest
   1.0   +0.5425   +0.2497   +0.4688   +0.6756   -0.0737 [-0.1052, -0.0376]   -0.553
   2.0   +0.5425   +0.2421   +0.4656   +0.6685   -0.0769 [-0.1087, -0.0409]   -0.610
   4.0   +0.5425   +0.2354   +0.4614   +0.6576   -0.0811 [-0.1126, -0.0459]   -0.704
   7.0   +0.5425   +0.2320   +0.4477   +0.6360   -0.0947 [-0.1259, -0.0614]   -1.013
  10.0   +0.5425   +0.2310   +0.4270   +0.6074   -0.1155 [-0.1453, -0.0835]   -1.779
```

**Consequence, and a correction to my own reasoning.** I expected a too-small
baseline to be *penalising* D3 and so to be manufacturing the result. It is the
other way round: raising ctrl toward the released single-cell scale makes
`D3 - D1` **more** negative, not less, and the interval excludes zero at every
scale tested. The pooled baseline flatters D3 if it does anything. The headline
finding is therefore conservative with respect to this caveat rather than
produced by it.

A second reading of the same sweep: every decoder-mediated arm degrades as ctrl
grows -- the oracle falls from +0.6756 to +0.6074 -- which is weak evidence that
a pooled-scale ctrl is closer to what this decoder was fitted against than a
single-cell-scale one. That is consistent with the division of labour the
release implies: the **prompt's** Source field is per-cell, while the decoder is
a per-dataset MLP fitted against aggregated targets.

**What is NOT resolved.** We have never run a pass with a genuine per-cell
Source ranking; that needs a new ~14 h generation pass, because the prompt
changes and every prompt hash with it. The rank-overlap figures say such a pass
would differ from this one about as much as two released control cells differ
from each other, which bounds the expected effect without measuring it. The
undocumented CRISPRa field label and the all-up truncation tail are untouched by
any of this. [erratum 2026-12-22: "all-up" generalized one case; pooled over the 48 capped cases the tail is 64% up, not 100%.]

## 2026-12-19 -- The field label is the prompt's only bit of direction, and the LM ignores it

**Spec:** Sec. 0 rule 4 requires matching the published metric exactly, which
means matching the published *input* exactly. Sec. 13 forbids silently
substituting a different input for the reference one.

**Deviation:** Every generation in this project has described a CRISPR
**activation** perturbation with the label `Gene knockdown:`.

**Reason:** It is the only genetic field label the model card documents, and the
card states it for genetic perturbations as a class: "Genetic perturbations:
`Gene knockdown:` followed by the gene's knowledge-graph sentence". `CRISPRa`
appears once in the entire card, in the dataset list ("Norman Combinatorial
CRISPRa"), nowhere near the prompt format. There is no `Gene activation:` label,
no activation branch in `build_prompt`, and no statement that Norman's prompt
differs from the worked K562 CRISPRi example. The label was therefore made an
explicit parameter (`CANDIDATE_FIELDS`) rather than guessed once in silence, and
the choice resolved by measurement.

**What was established first, at no cost.** Two structural checks show the label
is the *only* place perturbation direction could enter the system:

* The released knowledge-graph entries carry none. They are not prose but edge
  lists of `GENE functional PARTNER` lines (median 48 lines), and **0 of 19,881**
  mention knockdown, activation, repression, silencing or any cognate.
* The shipped decoder cannot carry it either. Its features are
  `[is_up, rank, n_up, n_down] + task_one_hot(8) + baseline`, and the task
  one-hot indexes a *decoding* task, not a perturbation type.

So direction reaches the output only through the LM, conditioned on one token.

A correction to the matcher behind the first figure: it originally listed
`knockdown` and `knock-down` as whole words and so would have reported an entry
saying "knocked down" as carrying no direction -- a broken matcher presented as
a measurement. It now matches the stem `knock`, over-matching deliberately,
because a false positive costs a look at the entry while a false negative
silently supports the claim being tested. The widened matcher still returns 0 of
19,881, so the finding survives a strictly more aggressive test.

**The probe.** Under CRISPRa the targeted gene rises almost by construction, so
the perturbed gene itself is where a knockdown label and the truth disagree
maximally. On all 130 held-out cases (`scripts/characterize_label.py`, read-only):

| | |
|---|---|
| truth: perturbed gene up | 246 of 247 in-panel slots (median LFC +0.452) |
| model names it at all | 103 of 247 (42%) |
| model calls it **up** | **88 of 103 (85%)** |
| model calls it down | 15 of 103 |
| sign agreement with truth | 85% |

**Consequence:** the documented label does not govern direction. Told
"knockdown" about an activation experiment, the model still predicts activation
biology -- for `AHR+KLF1` it emits `+KLF1` and opens its up-list with
`HBZ, HBG2, HBG1, HBA1, ALAS2, GYPB, BLVRB`, the erythroid programme KLF1
activation drives. Direction is read from the perturbation's identity and the
cell context, not from the label.

That was evidence the caveat is small, not proof it is absent: 15 of 103 slots
still went down, and the probe sees one gene per perturbation rather than the
scored vector. **The paired pass has now landed**, and it corrects the sentence
above in one respect.

**The measured label effect.** A second full generation pass over the same 130
cases under `Gene activation:` (130 records, all 130 prompt hashes distinct from
the knockdown cache, so the label did change every prompt), scored paired
(`scripts/score_label.py`):

| contrast | Pearson d | 95% CI | Holm adj. p |
|---|---|---|---|
| **D3(activation) - D3(knockdown)** | **+0.0285** | [+0.0031, +0.0546] | 0.0310 REJECTED |
| D3(knockdown) - D1 | -0.0737 | [-0.1052, -0.0376] | 0.0015 REJECTED |
| D3(activation) - D1 | **-0.0452** | [-0.0763, -0.0121] | 0.0110 REJECTED |

So the label **is** load-bearing, just not through direction. The documented
`Gene knockdown:` label was costing the reference system 0.0285 Pearson on this
dataset, and every earlier number in this project understates it by that much.
Where the effect comes from is visible before decoding: the activation label
roughly halves the emitted list (median 925 -> 538 genes, 48 -> 30 cases at the
token cap) while barely touching the up fraction (57.0% -> 56.9%) or the signs
of genes both passes name (median agreement 0.979 on shared genes; median
Jaccard only 0.196). It also makes the model name its own target far more often
(103 -> 131 of 247 slots) and call it up more confidently (85% -> 95%). The
label moves *how much and how long* the model says, and `n_up`/`n_down` carry
that straight into the decoder -- it does not move *which way*.

**Consequence for the headline: none.** Under the better label D3 is still
significantly **below** D1, so the central finding -- that a real generated
ranking scores worse than supplying no ranking at all -- holds under both
readings of the card. The honest credit fraction moves from -0.553 to **-0.435**
(`artifacts/credit_table/d3_shipped_activation130.json`); the spec figure moves
from 0.514 to 0.590. Both stay on the same side of every threshold that
matters. The caveat is now measured rather than bounded, and it is the
conservative direction for the preregistered hypothesis.

**A reading error this pass caused, and the fix.** The single-cache probe
classified a >=75% up fraction as "the label does not govern direction". That
branch was written in the knockdown frame, where up contradicts the label. Run
on the activation cache it reported 95% up as the model *defying* `Gene
activation:` -- when up is precisely what that label asserts. The same number
means opposite things in the two frames. `LABEL_IMPLIES_UP` now records what
each label claims, the probe names the frame before interpreting the number, and
under a label that agrees with the biology it says plainly that this probe
cannot separate label-following from biology-following and defers to the paired
contrast. Pinned by `TestLabelImpliesUp`.

A separate observation the probe turned up, not about the label: the model omits
its own perturbed gene from the ranking in 58% of in-panel slots, and when it
does name it the median position is 101. Whatever the decoder receives about the
targeted gene, it is usually nothing.

## 2026-12-22 -- The truncation tail runs backwards: the cap is propping the score up

**Spec:** Sec. 0 rule 4 requires matching the published metric exactly, and the
arm table treats the generated ranking as the LM's contribution. Neither
anticipates that the ranking's usefulness would depend on where generation
stopped.

**Deviation:** the 8,192-token cap bit on 48 of 130 held-out knockdown
generations (30 of 130 under `Gene activation:`), and `n_up`/`n_down` are
decoder inputs, so where generation stopped is itself part of what the decoder
is told. This was logged as a standing caveat three times without being
measured. It is now measured, and it points the other way.

**First, a correction.** The caveat was filed as "truncation removes an all-up
tail", generalized from a single case whose last 246 positions were 100% up.
Pooled over all 48 capped cases the up fraction drifts from 49% in the first 200
positions to 64% in the last 200. That is a real drift and not nothing, but it
is not an all-up tail, and the phrasing stood in the README and in four entries
of this log. The README is corrected. The four log entries are left as written,
because this is a dated record and rewriting past entries to match later
findings is how a log stops being evidence; each instead carries an inline
erratum pointing here.

**The stratified split is uninformative, and had to be marked as such.** Capped
cases give `D3 - D1 = -0.0784` against -0.0709 for the rest. Truncation is an
outcome of generation rather than an assignment, and the two groups differ from
the first token -- at absolute positions 200-400 the capped cases run 49% up
against 63%, and they alternate sign more (flip rate 0.80 vs 0.63). Reading that
table as the cap's effect confounds it with the kind of case that runs long.
`scripts/score_truncation.py` prints it under an explicit DESCRIPTIVE ONLY
header, and `TestScriptWiring` pins that the warning stays in the docstring.

**The experiment.** Cutting a list is something that can be done to every case,
so for each budget `k` every list longer than `k` is cut to it and the whole set
rescored -- the counterfactual a lower cap imposes, applied within case, at no
generation cost (`GeneRanking.truncate_at`, which returns the list unchanged
when the cap does not bind).

| cap k | D3 knockdown | D3 activation | oracle at k |
|---|---|---|---|
| 25 | +0.5416 | +0.5412 | +0.5362 |
| 50 | **+0.5449** | +0.5468 | +0.5458 |
| 100 | +0.5413 | **+0.5504** | +0.5881 |
| 200 | +0.5008 | +0.5200 | +0.6130 |
| 400 | +0.4672 | +0.4989 | +0.6167 |
| full | +0.4688 | +0.4973 | +0.6756 |
| D1 | +0.5425 | +0.5425 | -- |

Cutting to 100 genes beats the uncut list by +0.0725 [+0.0400, +0.1005]
(knockdown) and +0.0532 [+0.0264, +0.0779] (activation), Holm-corrected across
the grid in both. The damage saturates past ~400 genes: every budget from 400 up
is retained against the full list, so the deficit is incurred between genes 100
and 400. The shape replicates across both labels.

**The oracle rules out the obvious reading.** A long list is not merely too much
for a 2,619-parameter decoder: given the *true* ranking the decoder improves
monotonically with length (+0.5362 at k=25 to +0.6756 uncut). Long is good for
truth and bad for the LM. The tail is wrong information, not excess information.

**Consequence.** The cap was logged as something that might be depressing the
measured score; it is holding it up. The reference system as shipped would score
*lower* with a larger budget. `D3 < D1` still holds at every budget past 100
genes and at the full list, so the central finding stands -- but its diagnosis
changes: the deficit belongs to the tail, not to the ranking. At its best the
ranking is worth +0.0080 [+0.0003, +0.0157] (k=100, activation) or +0.0025
[+0.0004, +0.0045] (k=50, knockdown) over supplying nothing. Against a published
delta of 0.21 that is under 4%, so the preregistered hypothesis holds rather
than fails: the LM's ranking carries real signal in its first ~50-100 genes, and
that signal is a small fraction of the gap it is credited with.

**A second Holm family, and why.** The best budget is *chosen* by reading the
sweep, so quoting its interval uncorrected reports a selection effect as a
finding -- with nine budgets the best beats D1 by chance far more often than one
time in twenty. The nine vs-D1 comparisons are therefore corrected as their own
family; both optima survive (adjusted 0.0045 and 0.0370).

**And a defect the sweep exposed in the spec's own metric.** The credit fraction
is undefined near the optimum. Its denominator `oracle - D1` is +0.0034 at k=50
-- a perfect 50-gene ranking is worth almost nothing through this decoder -- so
the ratio reads +0.73 (knockdown) and +1.29 (activation), a credit fraction
above 1. At k=25 the oracle falls *below* D1 (-0.0062), the denominator turns
negative, and the ratio inverts sign while looking perfectly reasonable (+0.137).
None of those figures mean anything. This is the same defect as the spec's
`floor` denominator (2026-12-05) in the opposite direction: a ratio is only as
meaningful as the range it divides by, and where the expressible range collapses
only the absolute Pearson gain is readable. All figures above are quoted in
Pearson for that reason.

## 2026-12-22 -- The credit table at its best budget: the fraction is 0.16, not negative

**Spec:** Sec. 1.1 defines the credit fraction on the system as published. Every
figure in this project has been computed at the full generated list, which
2026-12-22 showed is the system's *worst* budget.

**Deviation:** `scripts/score_d3.py` takes a `--cap` that cuts every generated
list before any reference arm is built, so the whole credit table can be
recomputed at a chosen budget. The default is unchanged and is the published
configuration; the uncapped path reproduces the headline exactly (`D3 - D1 =
-0.0737 [-0.1052, -0.0376]`, honest -0.553, spec 0.514), which was checked
rather than assumed after the flag was added.

**Ordering matters and is pinned.** The cut is applied before the floor and the
oracle are constructed, because both are derived from the generated list: the
floor copies its sign balance and the oracle matches its length. Applying the
cap afterwards would hand the oracle a longer list than D3 and silently turn the
comparison into one between two different budgets. `TestCapFlagOnTheCreditTable`
checks the fixed ordering and also exhibits the failure the ordering prevents.

| arm | knockdown full | knockdown k=100 | activation full | activation k=100 |
|---|---|---|---|---|
| D1 | +0.5425 | +0.5425 | +0.5425 | +0.5425 |
| floor | +0.2497 | +0.5233 | +0.2822 | +0.5235 |
| D3 | +0.4688 | +0.5413 | +0.4973 | **+0.5504** |
| oracle | +0.6756 | +0.5881 | +0.6465 | +0.5876 |
| honest | -0.553 | -0.026 | -0.435 | **+0.176** |
| spec | 0.514 | 0.278 | 0.590 | 0.420 |

**Result.** At its best -- activation label, 100-gene cap -- the system clears D1
by +0.0080 [+0.0003, +0.0157], surviving Holm across the four-comparison arm
family (adjusted 0.0450). Under the documented label the same cap leaves D3
indistinguishable from no ranking at all (-0.0012 [-0.0079, +0.0057], adjusted
0.7286). The LM credit fraction in the best configuration is **0.176**.

**The cap was chosen by reading the sweep, so it is de-biased.** Selecting the
budget on half the cases and scoring on the other half, 200 times:

| | documented | activation |
|---|---|---|
| in-sample best | +0.0025 | +0.0080 |
| held out | +0.0018 [-0.0080, +0.0047] | +0.0072 [+0.0005, +0.0124] |
| selection bias | +0.0006 | +0.0007 |
| budget picked | 50 (184/200) | 100 (184/200) |

The bias is +0.0007 and 184 of 200 training halves pick the same budget, so the
optimum is a property of the system and not a fit to these 130 cases. The
de-biased fraction is 0.160. Under the documented label the held-out interval
straddles zero, which is the honest reading there. `TestSplitHalfDebiasing`
pins that the procedure reports a positive bias on pure noise -- a de-biasing
that returned zero there would simply endorse whatever the sweep picked.

**What the cap does to the floor is itself a finding.** The floor moves from
+0.2497 to +0.5233, nearly to D1. A 925-gene random ranking wrecks the
prediction; a 100-gene one barely dents it. That is the clearest demonstration
so far that the spec's floor measures corruption rather than ignorance
(2026-12-05): the spec fraction *falls* from 0.514 to 0.278 while the honest
fraction *rises* from -0.553 to -0.026 on the same data. Two denominators moving
in opposite directions on one dataset is what a badly chosen reference point
looks like.

**Consequence.** The headline for the system as published is unchanged, and the
scorer prints "NOT the published configuration" on every capped run so the two
cannot be confused. What the capped table adds is the answer to a different
question -- how much of the gap the LM could account for with the tail removed
-- and that answer is 0.16 of the expressible range, de-biased, against a
published delta of 0.21. The preregistered hypothesis survives both readings.
The gap does not track the LM credit fraction under either.

## 2026-12-22 -- Per-cell `Source:`, and the part of the card's prompt the release does not pin down

**Spec:** Sec. 0 rule 4 and Phase 0 require matching the published metric and
the reference condition exactly. `artifacts/credit_table/phase0_reproduction.json`
records `gate_passed: false`: this harness reproduces the card's Norman baseline
column (+0.5425 against 0.53 +/- 0.05) but not its CellGemma column (+0.4688
against 0.74 +/- 0.02). Both rows share the adapter, panel, split and metric, so
the discrepancy is in Stage-1 generation.

**Deviation being closed.** The card conditions on **one control cell**: the
`Source:` field is that cell's detected genes ranked by expression. Every
generation in this project used a single *pooled* control profile --
`source_ranking` was byte-identical across all 236 perturbations, so the prompt
carried no cell-level variation at all. This is the largest known difference
between the two prompts and the leading suspect for the gap.

**What the released sample pins down, and what it does not.** The shipped
`controls_sample.json` carries, for 100 real K562 control cells, both the raw
`expression` vector and the released `prompt_sentence`, so the ranking rule is
directly checkable. Checking it gave a clean answer and a hard limit:

* The rule is top-1,000 by **descending expression over detected genes**. Zero
  genes are dropped rather than padding the list.
* The **head reproduces exactly**: median 21 genes of exact prefix agreement
  (range 1-53), where expression values are distinct.
* The **tail cannot**. Pooled over 20 released cells, **942 of the 1,000
  positions** sit in a group of genes sharing one expression value -- every
  single-count gene maps to the same CP10K+log1p number -- and the top-1,000 cut
  falls *inside* the largest such group (median 92 of the 1,000 positions are
  drawn from a boundary group of ~221 panel genes). Which of those genes appear,
  and in what order, is decided entirely by tie-breaking.
* The release's tie order is **not a function of the released data**. It is not
  ascending gene index, not descending, not alphabetical, and is not explained
  by mean expression or detection rate across the sample. Two released cells
  share only 2 of 27 and 82 of their selected tie members, so it varies per
  cell -- consistent with inheriting the storage order of a sparse matrix row,
  which we are not given.

So no setting reproduces a released sentence byte-for-byte, and this project
does not claim to. `cgablate.data.percell.TIE_BREAK` applies one documented,
deterministic rule (panel order within a tie, via a stable sort) and the
dataset's `notes` records it.

**What that costs, measured rather than asserted.** Our rendering of a given
released cell shares **0.929** of its genes with the release's rendering of that
*same* cell (median Jaccard over the 100 cells). Two **real** released control
cells share only **0.529** with each other. The tie-break therefore perturbs ~7%
of a list whose membership already varies by ~47% between cells: which cell a
case draws matters roughly seven times more than how ties inside it are broken.

**The rebuild.** `scripts/build_percell_sources.py` reads the GEO release,
selects the 9,702 negative-control cells, normalises each (CP10K + log1p, the
adapter's own transform), restricts to the 17,169-gene panel -- all of which are
present in the GEO matrix -- and renders one Source list per case:

| | before | after |
|---|---|---|
| distinct Source rankings across 236 cases | **1** | **236** |
| Jaccard between two cases' Source lists | 1.000 (identical) | 0.433 |
| Jaccard of each new Source vs the old pooled one | -- | 0.523 |

A control cell is identified by parsing the guide rather than matching the
prefix, so `NegCtrl1_FOXA1` -- which carries a real perturbation in its other
half -- is excluded; the prefix match that looks equivalent would have
contaminated every Source list with perturbed cells. Cells are assigned by
`sha256(seed|case_id)` and not by the builtin `hash()`, which is salted per
process: a rebuild tomorrow would otherwise reassign every cell and invalidate a
cache that cost over a day of GPU time. `TestChooseCell` spawns a fresh
interpreter to pin that, since a single-process test cannot see it.

**Status (2026-12-24).** The 130-case pass has landed, 49.2 h of generation, and
is scored. **The Phase 0 gate stays open**: per-cell Source does not recover the
card's figure, so every figure in `RESULTS.md` continues to describe this
harness's reproduction rather than the published system. The deviation is closed
in the sense that it has been *measured*, not in the sense that it was the
cause. See the Result paragraph below, after the prediction it is scored
against.

**Prediction, recorded before the result.** The pooled profile shares 0.685 of
its top-1,000 with a released cell, while two released cells share 0.529 with
each other -- so the pooled profile sits *closer to a typical control cell than
two control cells sit to each other*. If the LM were sensitive enough to the
Source field for this to explain a 0.27 Pearson shortfall, its predictions
would also swing wildly with the choice of control cell, and the card's
+/- 0.02 on Norman says they do not. The expectation is therefore that per-cell
Source moves D3 by well under 0.05 and does **not** clear the gate. Recording it
here so the result cannot be rationalised either way after the fact.

**Result, scored against that prediction (2026-12-24).** The prediction held, in
the direction of slightly worse rather than better
(`artifacts/credit_table/source_contrast.json`, `scripts/score_source.py`):

```
D3(per-cell Source) - D3(pooled Source) = -0.0048 [-0.0254, +0.0153], p = 0.64
D3(per-cell) = +0.4640   vs   the card's 0.74 +/- 0.02   -> shortfall 0.276
```

Predicted |move| well under 0.05; measured 0.005. At a k=100 cap, where
case-level noise is smaller, the contrast resolves to -0.0065 [-0.0116,
-0.0010], Holm-adjusted 0.025 -- so per-cell Source is, if anything, *mildly
harmful*, and the pooled profile was the easier of the two inputs.

**Why this is a result and not a null.** The change propagated. The two prompts
share 0.521 of their `Source:` genes; the generations that came back share only
**0.285** (median Jaccard); and although both passes hit the token cap on 48 of
130 cases, they agree on *which* cases only 88 times out of 130. The LM is
therefore demonstrably conditioning on the cell -- it rewrites most of its gene
list when the cell changes -- and that conditioning does not reach the metric.
Sign agreement on the genes both passes name is 0.987, so what moves is
membership, not direction.

One reading of the project's earlier numbers does not survive this pass. Under
the pooled prompt the LM's best truncation budget beat the no-ranking baseline
by +0.0025 (k=50, Holm-adjusted 0.037, rejected); under per-cell Source the same
budget gives +0.0001 [-0.0014, +0.0017], adjusted 0.92, retained. The optimum's
*location* replicates (199 of 200 split-halves pick k=50); the small benefit at
it does not. `RESULTS.md` Sec. 3 now says so.

**Consequence.** The cell-state channel is ruled out as the cause of the Phase 0
shortfall. The remaining candidates are the `Mean Global prediction:` field
(P1/P2), the sampling protocol, and a metric definition that differs from the
card's in a way the reproducing baseline row would not expose. The pooled pass
remains the reported reference condition for every other arm, since re-running
the activation, label-contrast, truncation and D2 family on per-cell prompts
would cost ~50 h each and the two configurations agree to within 0.005.

## 2026-12-24 -- No metric definition reproduces the card's Norman pair

**Spec:** Sec. 0 rule 4 ("match the published metric exactly -- same delta
definition, same gene set, same normalization") and Sec. 13, which lists
"metric definition mismatch with model card" as *the most dangerous silent
failure in the project*. The Phase 0 gate is open: this harness reproduces the
card's Norman baseline column (+0.5425 against 0.53 +/- 0.05) but not its
CellGemma column (+0.4688 against 0.74 +/- 0.02).

**What was done.** Rather than assume this project's definition is the card's,
`scripts/audit_metric.py` applies every definition in a six-axis grid to the
predictions already cached, and asks which -- if any -- puts the baseline inside
0.53 +/- 0.05 *and* the system inside 0.74 +/- 0.02, the card's own error bars.
The axes are the three the spec names (delta definition, via a `delta` /
`expression` space; gene set, over all / non-zero-truth / top-k by true,
predicted and union magnitude; normalisation) and three it does not but which
papers vary silently under the one word "Pearson": the statistic (Pearson or
Spearman), the orientation (per perturbation across genes, per gene across
perturbations, or one pooled correlation), and the aggregation (mean or median).
152 rows, 76 distinct once the inert normalisation axis is collapsed, 136 well
defined.

**Result: nothing reproduces the card, on any of the three generation passes.**

| | knockdown | activation | per-cell Source |
|---|---|---|---|
| definitions reproducing both card numbers | 0 of 136 | 0 of 136 | 0 of 136 |
| largest system-over-baseline gap available | +0.0970 | +0.1083 | +0.0489 |
| the card's published gap | +0.21 | +0.21 | +0.21 |

**Why this is decisive and not merely unsuccessful.** The card's two numbers pin
each other, and each is individually reachable under a *different* definition:

```
delta / all genes      / per_case / mean    -> baseline +0.5425  system +0.4688
delta / true top-100   / per_case / median  -> baseline +0.7618  system +0.7408
```

Restricting to each perturbation's own strongest DE genes does lift the system
to the card's figure -- and lifts the mean-shift baseline to +0.7618 with it, so
the published gap inverts. There is no definition under which one row lands and
the other does not follow. The shortfall is therefore in Stage-1 generation, not
in scoring.

**A bug found by a self-check, and its blast radius.** The `normalization` axis
is *provably* inert: Pearson is affine-invariant and ranks are
monotone-invariant, so z-scoring before correlating cannot change a result. The
script asserts this and prints the largest deviation across the axis. It first
read 8.6e-3, which is 13 orders of magnitude too large.

The cause was not the normalisation. `mean()` over a strided view is not
bit-exact, so a row that is *genuinely constant* centres to residue of order
1e-16 instead of exactly 0.0, and a guard that tested `denominator == 0` let
that residue through and correlated it as though it were signal. Z-scoring
changed which rows survived the guard, which is how the discrepancy surfaced.
Degeneracy is now judged relative to each row's own level rather than against
exact zero, and the deviation reads 4.4e-16.

Scope of the bug, checked rather than assumed: **the project's reported numbers
are unaffected.** It can only bite a row with no variance, and in the per-case
orientation this project reports, all 130 rows of all four arms have
spread/level ~ 1.0 -- the minimum over every arm is 0.94, nowhere near a
boundary at ~3e-11. `cgablate.eval.metrics.pearson` carries the same exact-zero
guard and is left as it is for that reason; it is noted here rather than changed
so the next person to add an orientation knows what to watch for.

What the fix *did* change is the `per_gene` cells, which now read as undefined
instead of a spurious 0.000000 -- and that turns out to be a finding rather than
a nuisance. D1 predicts one identical vector for every perturbation, so under a
per-gene orientation no gene varies across perturbations and the correlation is
undefined for all 17,169 of them. **The card's baseline column cannot be a
per-gene correlation at all**, which eliminates that whole orientation on
definitional rather than numerical grounds. All 16 such rows are set aside from
the verdict and the count is printed.

**Consequence.** Two of the three leading explanations for the Phase 0 shortfall
are now spent: cell state (2026-12-22 entry, -0.005) and the metric definition
(this entry, 0 of 136). The live candidates are the `Mean Global prediction:`
field (P1/P2), the sampling protocol -- temperature 0.7 with one sample per
case, where greedy decoding and best-of-n are both untested -- and a Stage-1
difference not visible in the prompt at all. Every figure in `RESULTS.md`
continues to describe this harness's reproduction rather than the published
system.

## 2026-12-24 -- The Mean Global field checks out; the pooled prompt carried the same list twice

**Spec:** Sec. 0 rule 4 and Phase 0 require the reference condition to match the
card's. Two of the three candidate explanations for the open Phase 0 gate were
already spent (cell state, -0.005; metric definition, 0 of 136). The third was
the prompt's second gene-list field, `Mean Global prediction:`, which no release
file states verbatim.

**What the release does pin.** `decoders/norman/mean_delta_global.json` ships the
dataset-wide per-gene deltas the field is built from, so three things are
checkable without any generation (`scripts/audit_mean_global.py`):

| check | result |
|---|---|
| released mean shift reproduced on the panel | exact; 100% coverage of 17,169 genes, max abs difference 0.0 |
| the prompt's mean shift vs the scored arms' | identical; max abs difference 0.0, both datasets |
| field shape | unsigned profile list, per the card's own `build_prompt` |

The second row is the one worth having and the reason the script is a gate
rather than a note. The prompt renders the field from `case.mean_shift_lfc`;
every scored arm calls `decoder.released_mean_shift(panel)`. Those are two code
paths to one quantity, travelling through an npz round-trip that has silently
dropped a field in this project before (the `notes` regression). Had they
diverged, the model would have been told one baseline and scored against
another, and the discrepancy would have presented as a model result. A test
tampers with a dataset's `mean_shift_lfc` and asserts the audit exits non-zero,
so the check cannot rot into a no-op.

**What the audit found instead: a structural defect in every pooled prompt.**
Under the card's structure `Source:` is per-cell and `Mean Global prediction:`
is dataset-wide, so the two fields should differ by roughly the cell-to-cell
spread -- two released control cells share 0.529 of their top-1,000.

| rendering | median Jaccard, Mean Global vs Source |
|---|---|
| pooled (every pass before today) | **0.9175** |
| per-cell | 0.5175 |

With one pooled control profile, both fields are `top_genes` of the *same
vector*, separated only by a mean shift whose median magnitude is 0.0018. The
pooled prompt therefore handed the model the same list twice, in two fields the
preamble describes as different things. This is independent of the cell-state
question: it is a defect in the relationship between the fields, not in either
field's contents, and neither field is individually wrong.

**Consequence, and it cuts in the project's favour.** The per-cell rebuild of
2026-12-22 fixed *two* things rather than one -- it varied the cell state and it
restored the distinction between the two gene-list fields -- and D3 still moved
by only -0.005 [-0.0254, +0.0153]. The earlier entry's conclusion is therefore
stronger than it was stated to be, not weaker.

It also means every headline figure in `RESULTS.md` comes from a prompt carrying
this redundancy, which Sec. 0 now says in place rather than leaving implicit.
The pooled numbers remain the reported ones because the per-cell pass, which is
free of the defect, agrees with them to within 0.005 on every arm it was run
on -- that agreement is the evidence, not an assumption that the defect was
harmless.

**Status.** Three candidate explanations spent, the cheap ones exhausted. What
remains is the sampling protocol (temperature 0.7, one sample per case; greedy
and best-of-n untested) and a Stage-1 difference not visible in the prompt at
all, such as a different checkpoint or an undocumented post-processing step.
Each costs a ~49 h generation pass. The Phase 0 gate stays open.

```
## YYYY-MM-DD — <one-line summary>

**Spec:** what the specification says.
**Deviation:** what was done instead.
**Reason:** why.
**Consequence:** what this changes about interpreting the results.
```
