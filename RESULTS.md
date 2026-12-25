# Results: credit decomposition for `google/cellgemma-e4b` on Norman

The deliverable of [`spec.md`](spec.md) §1.1, stated once, with every figure
traceable to an artifact under `artifacts/credit_table/`. Conclusions are
adjudicated against the preregistered thresholds in §7.4 and the central
hypothesis in §1.2 — including where they cannot be adjudicated.

The posture is audit, not takedown (§15). CellGemma is more auditable than most
of its peers *because* its internal interface is a discrete gene list. None of
what follows would be measurable on a model that passed a dense vector between
its stages, and the decomposition below is possible only because the authors
chose a legible interface and shipped the decoder weights.

---

## 0. Read this before any number below

**The Phase 0 reproduction gate has not been cleared.** `artifacts/credit_table/phase0_reproduction.json`
records `gate_passed: false`. Specifically:

| | model card | this harness | |
|---|---|---|---|
| Norman, both genes seen — **baseline** | 0.53 ± 0.05 | **+0.5425** | reproduces |
| Norman, both genes seen — **CellGemma**, pooled `Source:` | 0.74 ± 0.02 | **+0.4688** | **does not reproduce** |
| Norman, both genes seen — **CellGemma**, per-cell `Source:` | 0.74 ± 0.02 | **+0.4640** | **does not reproduce** |

The baseline column reproduces inside the card's own error bar, which is
evidence that the dataset adapter, the gene panel, the split and the metric
definition are right — those are shared by both rows. The CellGemma row is
0.27 Pearson below the published figure, and the discrepancy is therefore in
the Stage-1 generation, not in the scoring.

**The leading candidate for that discrepancy has now been tested and ruled
out.** The `Source:` field should carry a *per-cell* expression ranking, and
every number in this project before 2026-12-24 used one pooled control profile
for all cases, because the released sample ships no Norman control cells. A
second full pass was generated with `Source:` rendered from a real negative
control cell per case, drawn from the GEO release — 130 cases, 49.2 h of
generation, the same label, the same decoder, the same metric
(`scripts/score_source.py`, `artifacts/credit_table/source_contrast.json`):

```
D3(per-cell Source) − D3(pooled Source) = −0.0048 [−0.0254, +0.0153], p = 0.64
```

A prediction was recorded in [`prereg/deviations.md`](prereg/deviations.md)
*before* that pass was scored — "well under 0.05, and does not clear the gate" —
and it held, in the direction of slightly *worse* rather than better.

The check that makes this informative rather than null is that **the change
propagated**. It was not a no-op the model ignored: the two prompts share only
0.521 of their `Source:` genes, the generations that came back share only 0.285
(Jaccard, median), and while 48 of 130 cases hit the token cap under both, they
agree on *which* cases only 88 times out of 130. So the model's output moved
substantially and the score did not — the variation Source induces is
orthogonal to the metric, not absent.

**The second candidate — a metric mismatch — is also ruled out, and it was the
one the spec feared most.** Standing rule 4 and §13 both name a metric
definition mismatch as the project's most dangerous silent failure, so rather
than assume this harness's definition is the card's, every definition was tried
(`scripts/audit_metric.py`, `artifacts/credit_table/metric_audit.json`). The
sweep crosses six axes — the three §0 rule 4 names (delta definition, gene set,
normalisation) and three it does not (Pearson vs Spearman, per-perturbation vs
per-gene vs pooled, mean vs median) — for 152 rows, 76 distinct after the
provably inert normalisation axis, 136 of them well defined.

| | result |
|---|---|
| definitions reproducing **both** card numbers | **0 of 136** |
| largest system-over-baseline gap available | **+0.0970** (knockdown) |
| the same, activation pass / per-cell pass | +0.1083 / +0.0489 |
| the card's published gap | **+0.21** |

The constraint that makes this decisive is that the card's two numbers pin each
other. Each is individually reachable — but not together:

| definition | baseline | system |
|---|---|---|
| delta / all genes / per-case / mean | **+0.5425** ✓ matches card | +0.4688 ✗ |
| delta / true top-100 / per-case / median | +0.7618 ✗ | **+0.7408** ✓ matches card |

Under the definition that puts the system at the card's 0.74, the mean-shift
baseline is dragged to 0.76 — *above* it, and the published gap vanishes. Under
the definition that puts the baseline at the card's 0.53, the system sits 0.08
below it. No definition does both, and none puts this generation above this
baseline by the published margin in any configuration. **So the shortfall is not
a scoring artefact: it is in Stage-1 generation.**

**The third candidate, the `Mean Global prediction:` field, is checkable against
the release and passes.** No release file states a full prompt, but the field is
built from `decoders/norman/mean_delta_global.json`, which the release does ship
(`scripts/audit_mean_global.py`):

| check | result |
|---|---|
| released mean shift reproduced on the panel | **exact**, 100% coverage, max \|difference\| 0.0 |
| prompt's mean shift vs the scored arms' | **identical**, max \|difference\| 0.0, both datasets |
| field shape | unsigned profile list, as the card's `build_prompt` defines it |

The second row is the one worth having. The prompt renders this field from
`case.mean_shift_lfc` while every scored arm calls
`decoder.released_mean_shift(panel)` — two code paths to one quantity, through
an npz round-trip that has silently dropped a field in this project before. Had
they diverged, the model would have been told one baseline and scored against
another, and the result would have read as a model finding.

**That audit did turn up a defect, though not in the field's contents.** Under
the card's structure `Source:` is per-cell and `Mean Global prediction:` is
dataset-wide, so the two should differ by roughly the cell-to-cell spread. They
did not, in every pass before 2026-12-24:

| rendering | median Jaccard, `Mean Global` vs `Source` |
|---|---|
| pooled (every pass before 2026-12-24) | **0.9175** — near-duplicate |
| per-cell | 0.5175 — matches the 0.529 between two real control cells |

With one pooled control profile both fields are `top_genes` of the *same vector*,
separated only by a mean shift of median magnitude 0.0018 — so the pooled prompt
handed the model the same list twice. **This means the per-cell rebuild fixed two
things, not one:** it varied the cell state *and* restored the distinction
between the prompt's two gene-list fields. D3 still moved by only −0.005, which
makes the negative result stronger rather than weaker.

The card's 0.74 also sits almost exactly at this decoder's oracle ceiling at
k=4,000 (+0.7450), which a near-oracle 4,000-gene list would be needed to reach
— and the generations here look nothing like that. What remains untested is the
sampling protocol (temperature 0.7, one sample per case) and P5, the format
control.

Every *headline* figure below is reported from the **pooled** pass, which is the
configuration the activation, label-contrast, truncation and D2 arms were all
measured under; re-running that family on per-cell prompts would cost another
~50 h per arm. Per-cell rows appear in §2 and §3, labelled, as robustness checks
on the pooled ones. The per-cell pass is the nearer of the two to the card's
documented prompt, so this is worth stating rather than leaving implicit — the
pooled figures stand because the two configurations agree to within 0.005
Pearson, not because pooled is the better reference. The one place the choice
does change a conclusion is flagged in §3.

State the cost of that choice plainly: the pooled pass carries the field
redundancy described above, so every headline figure below was produced from a
prompt whose two gene-list fields overlapped at 0.92 rather than ~0.53. The
per-cell pass is free of it and agrees to within 0.005 on every arm it was run
on — which is the evidence that the redundancy does not reach the conclusions,
and the reason the pooled numbers are still the ones reported.

**Consequence, stated plainly: everything below decomposes credit for *this
harness's reproduction* of CellGemma, not for the published system.** The
internal comparisons are sound, because every arm is paired on the same 130
perturbations, the same decoder checkpoint and the same metric definition. The
external claim — "this is where CellGemma's published accuracy comes from" — is
not established, and no figure here should be quoted as though it were.

---

## 1. The floor–ceiling band

Lead with this, per §15: it reframes the question from *is the number good* to
*how much room was there, and who used it.*

The band runs from the decoder floor to the decoder ceiling. §1.1 defines the
floor as "the metric achievable when the decoder's input carries no
perturbation-specific signal", and the arm that meets that definition exactly
is **D2**: the decoder fed the mean-shift ranking the prompt already carries.
Its input is *identical for all 130 cases* — the mean shift is dataset-wide —
so it has zero perturbation-specific information, while still being a real,
well-formed, dataset-appropriate decoder input.

Norman, both genes seen, 130 held-out perturbations, published configuration
(no cap, documented `Gene knockdown:` label), Pearson Δ on LFC:

```
  D2 floor                D3 full system        D1 raw baseline        D7 ceiling
  +0.4138                    +0.4688               +0.5425              +0.6756
  |---------------------------|--------------------|---------------------|
  0%                        21.0%                49.1%                 100%
```

| arm | Pearson Δ | position in band |
|---|---|---|
| D6-as-run, random ranking | +0.2497 | **below the floor** |
| **D2 — decoder(mean-shift), LM bypassed** | **+0.4138** | 0% (the floor) |
| **D3 — full system** | **+0.4688** | **21.0%** |
| D1 — raw mean shift, undecoded | +0.5425 | 49.1% |
| **D7 — oracle ranking through this decoder** | **+0.6756** | 100% (the ceiling) |

Two things in that table are worth stopping on.

**The raw baseline outscores the full system.** D1 sits at 49.1% of the band and
D3 at 21.0%. The dataset-wide mean shift, reported without passing through the
decoder at all, is a better predictor than the 4.5B-parameter two-stage system
whose prompt contains that very mean shift.

**The floor reproduces 88.3% of the full system's score.** D2 = +0.4138 against
D3 = +0.4688. A decoder that has never seen anything perturbation-specific
recovers seven eighths of the number, which is the §7.4 "benchmark is weak"
condition firing (§6 below).

---

## 2. The decomposition

```
LM credit fraction = (D3 − D2) / (D7 − D2)
```

| configuration | D2 floor | D3 system | D7 ceiling | **credit fraction** |
|---|---|---|---|---|
| **published** (knockdown, no cap) | +0.4138 | +0.4688 | +0.6756 | **0.210** |
| per-cell `Source:`, no cap | +0.4138 | +0.4640 | +0.6699 | 0.196 |
| activation label, no cap | +0.4138 | +0.4973 | +0.6465 | 0.359 |
| knockdown, 100-gene cap | +0.4973 | +0.5413 | +0.5881 | 0.484 |
| per-cell `Source:`, 100-gene cap | +0.4973 | +0.5348 | +0.5872 | 0.417 |
| **best** (activation, 100-gene cap) | +0.4973 | +0.5504 | +0.5876 | **0.588** |

The per-cell rows are the robustness check on this table rather than part of its
argument: the nearest-to-card prompt gives 0.196 against the published
configuration's 0.210, a difference well inside the spread the *other* knobs
produce (0.196 → 0.588 across labels and budgets). Which prompt variant is used
is not what the credit fraction is sensitive to.

Published configuration, paired over the same 130 perturbations, 2,000
bootstrap resamples over perturbations:

| contrast | Pearson Δ | 95% CI |
|---|---|---|
| D3 − D2 | **+0.0550** | [+0.0274, +0.0841] |
| D7 − D2 | +0.2618 | [+0.2373, +0.2910] |
| D3 − D1 | −0.0737 | [−0.1052, −0.0376] |
| D7 − D1 | +0.1331 | [+0.1023, +0.1713] |

**So the LM does contribute.** Against the floor the spec actually defines, D3
beats D2 by +0.0550 [+0.0274, +0.0841] — positive, with the interval clear of
zero. The repeated finding in this project's log that "the ranking is actively
costly" was always relative to **D1**, which is not a floor: D1 is the published
*baseline column*, and it is undecoded. Every number in that comparison was
correct; the reference point was the wrong one for §1.1's question.

**And the right comparison was never apples to apples in the card either.** The
card's table puts a decoded CellGemma column beside an undecoded mean-shift
column. Those are different pipelines. D2 is the decoded version of the same
information the baseline column carries, and it scores 0.13 Pearson *below* that
column — so the decoder destroys accuracy relative to its own input. Crossing
the decoder boundary mid-comparison is worth more than the gap being reported.

### The three denominators, and why they disagree

| denominator | published config | at the 100-gene cap |
|---|---|---|
| §1.1, floor = D2 | **0.210** | 0.484 |
| random-ranking floor ("spec" in the scripts) | 0.514 | 0.278 |
| D1 as floor ("honest" in the scripts) | −0.553 | −0.026 |

All three are computed from identical predictions. They disagree because two of
them divide by a range that does not mean what it appears to:

- A **random ranking** does not leave the baseline alone, it corrupts it: every
  named gene receives a residual. At the full list it scores +0.2497, *below*
  the floor and far below D1. It measures corruption, not ignorance.
- **D1** is not reachable through the decoder at all — D2 < D1 in every
  configuration — so a ratio against D1 can be negative while the system is
  genuinely above its own floor.

The clearest evidence that these are artifacts rather than readings: capping at
100 genes moves the random-ranking fraction *down* (0.514 → 0.278) and the D1
fraction *up* (−0.553 → −0.026) on the same predictions. Two denominators moving
in opposite directions on one dataset is what a badly chosen reference point
looks like. **Quote the D2 figure.**

---

## 3. D8, the information-value curve

§10's third headline figure. Every list longer than *k* cut to *k*, all 130
cases rescored — the counterfactual a lower cap imposes, applied within case
(`scripts/score_truncation.py`):

| cap *k* | D3 knockdown | D3 activation | D3 per-cell `Source:` | D7 at *k* |
|---|---|---|---|---|
| 25 | +0.5416 | +0.5412 | +0.5411 | +0.5362 |
| **50** | +0.5449 | +0.5468 | **+0.5425** | +0.5458 |
| **100** | +0.5413 | **+0.5504** | +0.5348 | +0.5881 |
| 200 | +0.5008 | +0.5200 | +0.4937 | +0.6130 |
| 400 | +0.4672 | +0.4989 | +0.4625 | +0.6167 |
| full | +0.4688 | +0.4973 | +0.4640 | +0.6756 |

**The LM's output is informative for roughly its first 50–100 genes and actively
harmful after that.** Cutting to 100 beats the uncut list by +0.0725 [+0.0400,
+0.1005] under the documented label and +0.0532 [+0.0264, +0.0779] under the
activation one, Holm-corrected across the grid in both; the damage saturates
past ~400 genes. The shape replicates across both labels.

The ceiling rules out the obvious explanation. Given the *true* ranking the
decoder improves monotonically with length (+0.5362 at k=25 to +0.6756 uncut).
Long is good for truth and bad for the LM, so the tail is **wrong information,
not excess information**.

The best budget is selected by reading this curve, so it is de-biased by
choosing *k* on half the cases and scoring on the other half, 200 times: held
out +0.0072 [+0.0005, +0.0124] against an in-sample +0.0080, a selection bias of
+0.0007, with 184 of 200 training halves picking the same budget. The optimum's
*location* is therefore a property of the system rather than a fit to these
cases; whether there is a measurable *gain* at it is the weaker claim, and the
per-cell pass below is where it fails.

**The 8,192-token cap is therefore propping the published number up, not
depressing it.** 48 of 130 knockdown generations ran into it, and the system
would score lower with a larger budget.

**The curve replicates on the per-cell `Source:` pass, but one part of the
reading does not.** The shape is the same and the optimum sits in the same
place — 199 of 200 training halves pick k=50 — but at that optimum the per-cell
pass scores +0.5425 against a D1 of +0.5425: a difference of **+0.0001
[−0.0014, +0.0017]**, Holm-adjusted p = 0.92, retained. Under the pooled prompt
the best budget beat D1 by +0.0025 (adjusted p = 0.037, rejected). So the one
configuration in which the LM's ranking looked like it *helped* — its own best
truncation, against no ranking at all — does not survive a change to the
prompt's `Source:` block that leaves the conclusion elsewhere untouched. An
effect of +0.002 that flips to zero when an orthogonal part of the prompt is
re-rendered is better read as noise than as the LM's residual contribution.
Both passes agree on the part that carries the section: the tail is harmful, and
the best achievable budget lands within 0.003 Pearson of the no-ranking baseline
— marginally above it under pooled `Source:`, level with it under per-cell.

---

## 4. The prompt's one bit of direction

Norman is CRISPR **activation**; the card documents one genetic field label,
`Gene knockdown:`, and applies it to genetic perturbations as a class. Two
structural checks make that label the only place perturbation direction can
enter: the released knowledge-graph entries are undirected edge lists (**0 of
19,881** contain any direction word), and the decoder's task one-hot indexes a
*decoding task*, not a perturbation type.

A paired pass over the same 130 cases under `Gene activation:`:

| contrast | Pearson Δ | 95% CI | Holm adj. p |
|---|---|---|---|
| D3(activation) − D3(knockdown) | **+0.0285** | [+0.0031, +0.0546] | 0.0310 |

The label is load-bearing, but not through direction — the model calls the
perturbed gene up under either label (85% under knockdown, 95% under
activation). It governs *how much* the model emits: the activation label roughly
halves the list (median 925 → 538 genes), and `n_up`/`n_down` are decoder
inputs. The documented label costs the system 0.0285 Pearson, so **the published
configuration is not this system's best configuration**, and figures computed
under it understate it by that much.

---

## 5. Arm coverage

What this project actually ran on real Norman data, against §4 and §5:

| arm | status |
|---|---|
| D1 raw mean-shift | run |
| **D2 decoder(mean-shift)** | **run** — the §1.1 floor |
| D3 full system | run, 130 cases, two labels |
| D7 oracle ranking | run **without retraining** — see below |
| D8 truncation ladder | run, 8 budgets, both labels |
| D0 zero-change | undefined under Pearson Δ (zero variance → NaN correlation) |
| D4 sign-preserving shuffle | implemented and tested; **not run on real generations** |
| D5 identity-shuffled, expression-matched | implemented and tested; **not run on real generations** |
| D6 random-ranking decoder **[retrain]** | **not run as specified** |
| D9 sign-counts-only | implemented; not run |
| D10 perturbation-ID decoder **[retrain]** | **not run** |
| P4 mismatched cell state | **partially addressed** — see below |
| P1, P2, P3, P5 prompt-channel arms | **none run** (one ~49 h generation pass each) |

**Two deviations from the spec's arm definitions matter for reading §2.** D6 and
D7 are both marked `[retrain]`: the spec wants a decoder *retrained* on random
rankings and on oracle rankings, under §0 rule 2's protocol with ≥5 seeds. What
ran here feeds those inputs to the **shipped** checkpoint instead. The ceiling is
therefore "best achievable through the released decoder as fitted", not "best
achievable by this decoder architecture" — a retrained oracle decoder could sit
higher, which would *lower* every credit fraction above. No retrained arm was
run, so §0 rule 3 (≥5 seeds) never came into force.

**P4 is partially addressed, and should not be read as run.** §5 defines P4 as
`Source:` taken from a different cell *of the wrong cell type*, asking whether
the LM genuinely conditions on cell state or ignores it. The pooled-vs-per-cell
contrast in §0 answers a weaker version of that question: it compares a real
K562 control cell against a pooled average of K562 control cells, same cell
type, so it tests sensitivity to *which* cell rather than to the wrong tissue.
On that weaker question the answer is clear and two-sided — the LM does condition
on `Source:` (the generated lists share only 0.285 of their genes between the two
renderings), and that conditioning does not reach the metric (−0.005). A real P4
with an A549 `Source:` on a K562 case would be a stronger test and is not run.

**P5, the format control, was never run, and it is load-bearing by the spec's own
argument.** §5 says that if neutral reformatting alone degrades performance, the
LM-side arms are confounded. §4 is unaffected by prompt brittleness, which is why
the decoder-side ladder carries this report — but the label result in §4 above is
a prompt-channel finding, and without P5 it cannot be separated from format
brittleness.

---

## 6. Preregistered thresholds (§7.4), adjudicated

> **If D2 recovers ≥80% of D3's delta over D1:** the headline number is
> substantially a decoder result.

**Does not evaluate as written.** The threshold presumes D3 > D1. Here D3 − D1 is
*negative* (−0.0737) and D2 − D1 is more negative still (−0.1287), so the ratio
is 175% and means nothing. The meaningful restatement: **D2 reproduces 88.3% of
D3's absolute Pearson Δ** (+0.4138 of +0.4688). On that reading the condition
fires, and the headline number is substantially a decoder result.

> **If D6 (floor) is close to D3:** the metric is dominated by dataset marginals
> and the benchmark is weak, independent of any model.

**Fires**, on the §1.1 floor. D2 is 88.3% of D3 in absolute terms, and D3 clears
it by only 21.0% of the floor-to-ceiling band. A decoder with no
perturbation-specific input whatsoever reproduces most of the score. This is the
strongest conclusion the Norman data supports, and it is about the benchmark
rather than about CellGemma. It does not depend on which prompt variant is used:
on the per-cell `Source:` pass the same two figures are 89.2% and 19.6%.

> **If D7 (ceiling) is close to D3:** the LM is saturating what the decoder can
> express, and the decoder is the binding constraint.

**Does not fire** in the published configuration: D7 − D3 = +0.2068, and D3 uses
only 21.0% of the band. At the 100-gene cap it comes closer — D7 − D3 = +0.0468
under the same label, leaving 51.6% of the band unused, and +0.0372 / 41.2% in
the best configuration — but still does not fire. The decoder is *not* the
binding constraint; the LM is not saturating it.

> **If D4 ≈ D3 but D5 ≪ D3:** gene identity matters, fine-grained ranking does
> not.

**Cannot be adjudicated.** Neither shuffle arm was run on real generations.

---

## 7. The central hypothesis (§1.2) — not adjudicated

> **The apparent gap over baseline does not track the LM credit fraction.**

**This cannot be tested with one dataset, and this project has one.** The
hypothesis is explicitly cross-dataset — §1.2 names Tahoe against L1000, and §10
draws it as a scatter with "one point per dataset". *Tracking* is a relationship
between two varying quantities. Norman supplies a single (gap, fraction) pair:
apparent gap +0.21, credit fraction 0.210. One point does not have a slope.

Earlier commits and README text in this repository said the preregistered
hypothesis "survives" or "holds". **That was an overstatement and is retracted
here.** What Norman establishes is a single point that is *consistent with* the
hypothesis — a large apparent gap (+0.21, the second largest in the card's
table) alongside a credit fraction of 0.210 and, in the published
configuration, a system that the raw baseline outscores. That is a necessary
condition, not a test.

The numerical agreement between the apparent gap (0.21 Pearson) and the credit
fraction (0.210, dimensionless) is a coincidence of units. It means nothing and
should not be quoted as though the two were the same quantity.

Testing §1.2 needs at least a second dataset. L1000 is the informative one — the
card's smallest apparent gap (+0.02), and the hypothesis predicts its credit
fraction should *not* be correspondingly small. `phase0_reproduction.json`
already names the missing L1000 adapter as a blocker.

---

## 8. What would change these conclusions

Ordered by how much they threaten the result, not by cost:

1. **Clearing the Phase 0 gate.** D3 is 0.27 Pearson below the published figure.
   If a corrected prompt recovers the card's 0.74, every arm here is
   re-measuring a system that was misconfigured, and §2's fraction is void. This
   is still the one that matters, but its three leading candidates are now
   spent. A genuine per-cell `Source:` ranking moves D3 by −0.005; no metric
   definition among 136 reproduces the published pair; and the
   `Mean Global prediction:` field reproduces the released deltas exactly, with
   the prompt and the scored arms provably using the same mean shift (§0). What
   is left is the sampling protocol — temperature 0.7 with one sample per case,
   where greedy decoding and best-of-n are both untested — and a Stage-1
   difference not visible in the prompt at all, such as a different checkpoint
   or an undocumented post-processing step. Each remaining candidate costs a
   ~49 h generation pass, so the cheap checks are now exhausted.
2. **A retrained oracle decoder (D7 as specified).** A higher ceiling lowers
   every credit fraction. The current ceiling is the released checkpoint's, not
   the architecture's.
3. **A second dataset.** Without it §1.2 is untestable and the headline
   contribution of the spec is unbuilt.
4. **P5, the format control.** Without it the label finding in §4 cannot be
   separated from prompt brittleness.
5. **D4 and D5.** They decide whether the LM's useful output is a set or a
   ranking, which is the difference between "a smaller model suffices" and "the
   ordering is the product".

---

## 9. The reporting template

The argument the harness is meant to carry (§15): **two-stage models should
report credit decomposition by default.** Three numbers per dataset, which any
such system can produce:

| quantity | how to compute it | why it is not optional |
|---|---|---|
| **decoder floor** | the decoder fed an input with no instance-specific signal — *not* a randomized or corrupted input | a random input scores *below* the floor and makes the system look better than it is (here: +0.2497 vs +0.4138) |
| **decoder ceiling** | the decoder fed ground truth, at the *same* list length the system produces | an unmatched length compares two budgets, and budget is worth more than the effect (§3) |
| **credit fraction** | (system − floor) / (ceiling − floor) | report the floor and ceiling alongside it: the ratio is unreadable where the band collapses |

Three traps this project fell into, offered as the practical content of the
template:

- **Do not use the published baseline column as the floor.** It is usually
  measured on the other side of the decoder. Here it is not even reachable
  through the decoder, and using it yields a credit fraction of −0.553 for a
  system that is genuinely 21% above its own floor.
- **Match every reference arm to the system's own list length.** The ceiling, the
  floor and the system must share a budget, or the comparison silently becomes
  a comparison between budgets.
- **Report the band, not only the ratio.** Where `ceiling − floor` collapses the
  fraction explodes: at a 50-gene cap this system's band is 0.0034 wide and the
  ratio reads 1.29. The absolute gain is the readable quantity there.

---

## Provenance

- **130 of 131** held-out Norman perturbations (`seen 2/2`). One is dropped:
  `C19orf26+TGFBR2`, because `C19orf26` has no entry in the released
  `kg_sentences.json` — it renames to `ZNF849P`, a pseudogene the release does
  not carry, so there is nothing to point it at. The reference prompt uses the
  knowledge-graph sentence rather than the bare symbol, so substituting the
  symbol would change the input the model is given. (A second perturbation,
  `C19orf26` alone, is missing for the same reason but sits in `train`.)
- Decoder: released `norman` checkpoint, 2,619 parameters, 12,100 bytes,
  hash `62db24f80bdbce44…`.
- LM revision `data/cellgemma/model@main#gen=f30e7fedb08b`, sampled at
  temperature 0.7, one sample per case per label.
- Three generation passes, 130 cases each, no prompt hash shared between them:
  pooled `Source:` under `Gene knockdown:`, the same under `Gene activation:`,
  and per-cell `Source:` under `Gene knockdown:`. The per-cell pass renders
  `Source:` from one of 9,702 GEO negative-control cells, assigned by
  `sha256(seed|case_id)`. Its tail is **not** byte-identical to the release's
  own rendering: 942 of 1,000 positions sit in an expression tie group and the
  release's tie order is not a function of any released field, so one documented
  rule (`gene_index`) is used instead. Cost of that choice, measured: our
  rendering of a released cell shares 0.929 with the release's rendering of the
  *same* cell, where two different released cells share 0.529 with each other.
- Metric: `d3-shipped-lfc` (Pearson Δ on LFC), 2,000 bootstrap resamples **over
  perturbations, never cells**; paired for every arm comparison;
  Holm–Bonferroni within each arm family. A bootstrap p cannot fall below
  1/(n_boot+1) = 0.0005.
- Artifacts: `d3_shipped_full130.json`, `d3_shipped_activation130.json`,
  `d3_shipped_full130_cap100.json`, `d3_shipped_activation130_cap100.json`,
  `truncation_knockdown.json`, `truncation_activation.json`,
  `label_contrast.json`, `phase1_shipped.json`, `phase0_reproduction.json`,
  `d3_shipped_percell130.json`, `d3_shipped_percell130_k100.json`,
  `truncation_percell130.json`, `source_contrast.json`,
  `source_contrast_k100.json`, `metric_audit.json`,
  `metric_audit_activation.json`, `metric_audit_percell.json`,
  `mean_global_audit.json`.
- 396 tests. Every deviation from `spec.md` is dated in
  [`prereg/deviations.md`](prereg/deviations.md).
