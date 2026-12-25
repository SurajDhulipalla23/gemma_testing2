# cellgemma-ablate

A credit-decomposition harness for two-stage cell models.

> **[RESULTS.md](RESULTS.md) is the spec's §1.1 deliverable**: the decomposition
> stated once, the preregistered thresholds adjudicated, and what the Norman
> data does and does not establish. Read it before any figure below. Note up
> front that the Phase 0 reproduction gate has **not** cleared — this harness
> reproduces the card's baseline column (+0.5425 vs 0.53 ± 0.05) but not its
> CellGemma column (+0.4688 vs 0.74 ± 0.02) — so everything here decomposes
> credit for *this reproduction*, not for the published system. Two suspects for
> that gap have since been tested and ruled out: a genuine per-cell `Source:`
> pass moves D3 by −0.005, to +0.4640, and none of 136 metric definitions
> reproduces the card's pair of numbers. The third, the `Mean Global prediction:`
> field, reproduces the released deltas exactly.

When a fitted, dataset-specific decoder sits downstream of a frozen generative
model, the reported metric is computed on **the decoder's** output. A good
number can therefore come from three places, only one of which is the
foundation model:

- the language model's ranked gene list,
- the decoder reproducing each dataset's average response,
- the mean-shift baseline that was handed to the model **inside its own prompt**.

This package partitions that credit. The full specification is [`spec.md`](spec.md);
read §0 first.

```
decoder floor    metric with no perturbation-specific signal in the input   (arm D6)
decoder ceiling  metric with the ground-truth DE ranking as input           (arm D7)
LM credit fraction = (full_system − floor) / (ceiling − floor)              (arm D3)
```

---

## What is here, and what is not

**Here and working:** the whole harness. Prompt rendering and the Sec. 5
variants, output parsing, a content-addressed generation cache, decoders and a
single shared retraining protocol, arms D0–D10 and P1–P5 as declarative
transforms, expression- and detection-matched shuffle nulls with their
validator, the metric layer, a nested bootstrap that splits perturbation from
seed variance, the credit decomposition with its preregistered interpretation
thresholds, the §8 reference models, and the four phase scripts. 152 tests.

**Not here:** any CellGemma result. No model weights, no shipped decoders and no
real expression data have been touched. Nothing in `artifacts/` is a
measurement of anything; it is synthetic-fixture output used to exercise the
pipeline.

Specifically still to do, and deliberately not guessed at:

| Gap | Why it is not filled in |
|---|---|
| Dataset adapters | **Norman 2019 is implemented** (see below). The others must match the model card's own gene filtering and normalisation; `load_dataset` **refuses** rather than improvising — §13 calls a metric mismatch the project's most dangerous silent failure. |
| Exact Pearson Δ definition | An output of Phase 0, not an input. `PearsonDeltaSpec.verified_against_model_card` is `False` and every call warns until `reproduce_modelcard.py` passes. |
| Exact prompt template | Must be confirmed against the reference inference code. `PromptTemplate.verified_against_reference` is `False` and rendering warns. |
| Shipped decoder architecture | An output of Phase 1. The config ships with the exact closed-form ridge backend instead of a guessed MLP; see `prereg/deviations.md`. |
| `cell-eval` PDS/DES adapter | Reimplementing someone else's leaderboard metric locally is the same class of error as the above. The bridge reports unavailable rather than faking it. |

The harness is built so these are **config changes, not rewrites**.

---

## Install and verify

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Everything runs on CPU with only `numpy` and `pyyaml`. `torch` is an optional
extra needed solely for the MLP decoder; the closed-form ridge decoder covers
the entire ladder.

## Run it end to end, with no weights and no data

```bash
python scripts/run_pilot.py --synthetic
```

That executes the complete Phase 2 pilot against a synthetic fixture: copy
rate and edit accuracy, the full ladder, the credit decomposition, null
validation, Holm-corrected comparisons, the P5 format control, and a power
check. The fixture is shaped like the real problem — a dataset-wide mean shift
plus a perturbation-specific residual — so the band collapses when the mean
shift dominates and opens when it does not, which is how the gate logic itself
gets tested.

```bash
python scripts/run_sweep.py --synthetic      # cross-dataset credit table
```

## Materialising real data

Norman et al. 2019 (GEO GSE133344, K562 CRISPRa Perturb-seq) has a working
adapter. Download the "filtered" release — the matrix is ~1.1 GB, so nothing is
fetched automatically:

```bash
mkdir -p data/norman && cd data/norman
B=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl
for f in filtered_genes.tsv.gz filtered_barcodes.tsv.gz filtered_matrix.mtx.gz filtered_cell_identities.csv.gz; do curl -O "$B/GSE133344_$f"; done
```

And the released decoder for that dataset — 12 KB of weights plus its
`mean_delta_global.json`, which supplies both the reference gene panel and the
published mean shift:

```bash
mkdir -p data/cellgemma/decoders/norman && cd data/cellgemma/decoders/norman
B=https://huggingface.co/google/cellgemma-e4b/resolve/main/decoders/norman
for f in config.json model.safetensors mean_delta_global.json; do curl -LO "$B/$f"; done
```

`data/` is gitignored: it holds gigabytes of third-party data that this section
tells you how to re-fetch, so it never belongs in the history.

```bash
python scripts/build_dataset.py norman --input data/norman
```

That writes `artifacts/datasets/norman.npz` plus a manifest recording the
preprocessing fingerprint. Three things the adapter gets right that are easy to
get wrong, all verified against the real release:

- The GEO matrix is **genes × cells**, the transpose of the AnnData convention.
- `barcodes.tsv` carries 223 more rows than `cell_identities.csv`; cells without
  a guide call are dropped **by barcode**, never aligned by position.
- Six of the 290 `guide_identity` strings carry a replicate-guide suffix
  (`HOXC13_NegCtrl0__HOXC13_NegCtrl0_1`). A numeric part is a replicate index,
  not a gene symbol.

The **mean shift supplied in the prompt is averaged over training perturbations
only**. Averaging over all of them would place each held-out perturbation's own
effect inside the baseline it is scored against, inflating D1 and D2 — the
anchors the whole decomposition rests on. There is a test for exactly this.

The preprocessing defaults (CP10K + log1p, binned-dispersion HVG on control
cells, singlets with good coverage) are *conventional, not verified*. The
written file and every downstream artifact carry
`verified_against_model_card: false` until Phase 0 confirms them.

Building the real release takes about 20 s and peaks near 16 GB of RAM: the
matrix is 362M non-zeros, 4.3 GB as CSR and **30 GB dense**, so the adapter is
sparse throughout and never densifies it.

## Stage 1: running the reference LM

The 4.5B-effective LM is ~15.6 GB and is not fetched automatically:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('google/cellgemma-e4b', local_dir='data/cellgemma/model', allow_patterns=['config.json','generation_config.json','tokenizer*.json','model*.safetensors','model.safetensors.index.json','kg_sentences.json'])"
```

Then generate. The default `--limit` is a smoke test, not a run:

```bash
python scripts/generate.py --limit 4 --cache artifacts/generations/norman_ref.jsonl
```

What this reproduces, measured on an M-series Mac (38.6 GB unified memory):

| | |
|---|---|
| load | 12.5 s, 7.73B params, `mps:0`, bfloat16 |
| architecture | `Gemma4ForCausalLM`, 42 layers, vocab 282,240 — matches the card |
| gene symbols | **single tokens**, so a 1,000-gene list costs ~1,000 tokens |
| prompt length | 4,491–5,486 tokens (median 4,896) across held-out cases |
| throughput | ~5.6 new tokens/s |

The prompt is the card's, field for field: the preamble verbatim, the
perturbation as each gene's knowledge-graph sentence after `Gene knockdown:`,
`Source:` as the top 1,000 genes of the control profile, `Mean Global
prediction:` as the top 1,000 of `max(0, control + mean_delta)` **unsigned**,
and a trailing `Target: ` cue. Sampling is the card's too — `do_sample=True`,
`temperature=0.7`, `max_new_tokens=8192`, with `top_k=64`/`top_p=0.95` coming
from the shipped `generation_config.json` rather than from us.

Generations are cached by prompt hash **and** decoding fingerprint. Mixing the
two is a real hazard rather than a hypothetical: a 256-token smoke run and an
8,192-token real run share a prompt hash, so without the fingerprint the
truncated list is served to the long run and scored as complete. A mismatch
raises `StaleGeneration` rather than being silently resolved.

Partial passes accumulate, so they can be merged into the cache a longer pass
reads:

```bash
python scripts/merge_generations.py artifacts/generations/norman_full.jsonl \
    artifacts/generations/norman_rand.jsonl artifacts/generations/norman_ref.jsonl
```

The merge keys on prompt hash, not case id — a case id survives a change of
prompt template, preprocessing or perturbation field and a prompt hash does
not — drops records whose prompt the current build no longer renders, refuses a
mix of model revisions outright, and **reports the overlap it deduplicated**.
That last part is not decoration: the overlap between two samples was once
reported here as zero when it was three, because it had been checked by a
preview script that sampled from the pre-filter population while the generator
sampled from the post-filter one.

### What the first real generation looks like

For `AHR+FEV`, capped at 256 tokens, the model emitted 120 genes, **100% of
them inside the panel**:

```
+FEV -METTL21A +CMPK2 -TEX30 +RSAD2 -MT-ND4L +HBG2 -TBX1 +SH3BGRL3 ...
```

Two things worth noting, neither of which the card states. `+FEV` comes first:
one of the two activated genes, predicted up, which is the cheapest available
check that the prompt is being read as intended. And the list **interleaves**
up and down genes rather than listing one group then the other, which is what
the decoder's rank features have to be derived from — rank restarting within
each sign group, not within the list.

At the card's full `max_new_tokens=8192` the same case takes **975 s** and names
**2,446 genes**, still 100% in-panel — and stops at the token cap rather than at
end-of-turn. The model does not finish its list within the card's own budget.

That truncation is not composition-neutral. The sign mix drifts along the list:

| positions | share up-regulated |
|---|---|
| 0–200 | 48% |
| 1,000–1,200 | 71% |
| 2,200–2,446 | **100%** |

The model interleaves while it still has confident down-regulated genes, then
emits only up-regulated ones. Cutting at 8,192 tokens therefore changes the
`n_up`/`n_down` counts the shipped decoder reads — those are global counts over
whatever the list happened to be when generation stopped.

**Corrected once all 130 were in:** that case's 100%-up tail is not what the
population does. Pooled over the 48 capped knockdown cases the up fraction
drifts from 49% in the first 200 positions to **64% in the last 200** — a real
drift, but nothing like all-up. The "all-up tail" phrasing that stood here, and
in four places in the deviations log, generalized one case to 48. The drift, and
what it costs, are measured in
[the truncation tail](#the-truncation-tail-the-cap-is-doing-the-system-a-favour).

**The cost of a real run.** That single case was unrepresentative. The
distribution is bimodal: cases that stop at end-of-turn take 60–240 s, cases
that run to the token cap take ~850 s, and 48 of the 130 hit the cap. Settled
rate is **~400 s per case**, so a full 130-case pass is **~14 h** — not the
~35 h one case implied. That is why `--limit` defaults to a smoke test, and why
generations are cached by prompt hash and decoding fingerprint: a pass is
resumable rather than repeatable on a whim, which this one needed twice.

**One hazard worth naming, because it cost 19 hours.** On MPS the allocator
keeps a finished generation's KV-cache blocks in its own pool rather than
returning them, so an 8,192-token pass ratchets its footprint up and never
comes back down — measured at 28 GB against 15.5 GB of bfloat16 weights on a
36 GB machine, with swap at 6.9 GB of 8 GB and 27M pageins. Past that point a
forward pass faults the weights back from disk token by token: three cases took
7.4 h, 5.6 h and 4.0 h against a ~400 s mean. `release_device_cache()` drains
the pool after each generation, which changes no output — same weights, same
sampling, same per-case seed. After the fix, 66 consecutive cases averaged
~400 s with no stall at all.

## The D3 result: all 130 held-out cases

Every held-out Norman case, generated by the real LM at the card's own settings
and scored through the **released** decoder, all four arms paired on the same
130 cases:

```bash
python scripts/score_d3.py --cache artifacts/generations/norman_full.jsonl
```

| arm | Pearson Δ (LFC) | on the residual |
|---|---|---|
| D1 — mean shift alone, no ranking | **+0.5425** | undefined (constant) |
| floor — random ranking | +0.2497 | +0.0013 |
| **D3 — the real generation** | **+0.4688** | +0.2556 |
| oracle — true DE ranking | +0.6756 | +0.5804 |

```
D3     - D1     : -0.0737 [-0.1052, -0.0376]
oracle - D1     : +0.1331 [+0.1023, +0.1713]
D3     - floor  : +0.2191 [+0.1930, +0.2445]
oracle - floor  : +0.4259 [+0.3959, +0.4552]
```

**The real generation scores reliably worse than supplying no ranking at all.**
On 20 cases this straddled zero; on all 130 the interval excludes it. All four
comparisons survive Holm-Bonferroni across the arm family at α = 0.05
(adjusted p = 0.0020 each) — though with 2,000 bootstrap draws that adjusted
value is the smallest the family can express, so read it as "below the
resolution floor" rather than as a measured figure.

The spec's own credit fraction reads **0.514** on exactly these generations.
The honest fraction is **−0.553**. Those two numbers come from the same 130
generations and the same decoder; they differ only in whether the denominator
starts from an uninformed baseline or a corrupted one.

This is the preregistered hypothesis (§1.2) measured rather than predicted: the
apparent gap over baseline does not track the LM credit fraction. The gap over
the spec's floor is real and large, +0.2191, and essentially all of it is the
mean shift that was handed to the decoder inside the prompt.

**What it took to get here, and what still limits it.** The pass is 130 of 130
with **zero empty parses, 100% of named genes in-panel**, list lengths 100–3,222
and a median of 925 named genes; 48 of the 130 ran to the 8,192-token cap.

Of the three caveats that stood when this number was first reported, the
control profile is now checked against the release and runs the *conservative*
way — see [the control profile, checked against the release](#the-control-profile-checked-against-the-release)
below. The CRISPRa field label is now measured rather than assumed: a paired
`Gene activation:` pass over the same 130 cases scores **+0.0285** higher
[+0.0031, +0.0546], so the documented label does cost the reference system
accuracy — but not enough to lift D3 above D1, and it changes list length
rather than direction. See
[the CRISPRa field label](#the-crispra-field-label-and-the-one-bit-of-direction-in-the-prompt).
Truncation is now measured too, and it runs backwards from how it was filed:
cutting the list *helps*, and the 8,192-token cap is doing the system a
favour — see
[the truncation tail](#the-truncation-tail-the-cap-is-doing-the-system-a-favour).
None of the three caveats is now untouched. It remains one dataset, one arm and
one metric definition.

Two earlier passes over 20 cases each agree with it and are kept in the log: a
clustered alphabetical sample (`D3 − D1 = −0.0608`) and a random redraw
(`−0.0516`), against the full pass's `−0.0737`.

### The control profile, checked against the release

The first of the three standing caveats is now answered. The released
`controls_sample.json` ships **100 individual K562 control cells**, and each
carries a `prompt_sentence` that is *that cell's own top-1000 genes ranked by
its own expression* — verified across all 100 as monotonicity rather than
elementwise equality, since a median of 120 distinct values per 1,000 genes
means ties dominate the order. The reference `Source:` field is therefore
per-cell; ours is one pooled ranking shared by all 130 cases.

```bash
python scripts/characterize_controls.py
```

**Order agrees, level does not.** Our pooled top-1000 overlaps a released
control cell by a median of **0.685**, and released cells overlap *each other*
by **0.692** — so as a ranking, the pooled source sits inside the release's own
cell-to-cell spread. The per-gene level is a different story: we detect 76.8% of
genes at a median nonzero of 0.073, against 32.0% at 0.515 for the median
released cell, a paired **1.95×** on co-detected genes.

That level is load-bearing, because the decoder's negative branch
`ctrl_safe * (exp(x / ctrl_safe) - 1)` is bounded below by `−ctrl`: too small a
ctrl compresses down-regulation predictions only. And **D1 never passes through
the decoder**, so a scale error moves D3 while leaving D1 fixed — exactly the
shape that could manufacture the headline result.

```bash
python scripts/sensitivity_baseline.py
```

| baseline scale | D1 | floor | D3 | oracle | D3 − D1 | 95% CI |
|---|---|---|---|---|---|---|
| 1× (ours) | +0.5425 | +0.2497 | +0.4688 | +0.6756 | −0.0737 | [−0.1052, −0.0376] |
| 2× | +0.5425 | +0.2421 | +0.4656 | +0.6685 | −0.0769 | [−0.1087, −0.0409] |
| 4× | +0.5425 | +0.2354 | +0.4614 | +0.6576 | −0.0811 | [−0.1126, −0.0459] |
| 7× | +0.5425 | +0.2320 | +0.4477 | +0.6360 | −0.0947 | [−0.1259, −0.0614] |
| 10× | +0.5425 | +0.2310 | +0.4270 | +0.6074 | −0.1155 | [−0.1453, −0.0835] |

**The correction runs the opposite way to the worry.** Raising ctrl toward the
released single-cell scale makes `D3 − D1` *more* negative, and the interval
excludes zero at every scale tested. The pooled baseline flatters D3 if it does
anything, so the headline finding is conservative with respect to this caveat
rather than produced by it. Every decoder-mediated arm also degrades as ctrl
grows — the oracle falls from +0.6756 to +0.6074 — which is weak evidence that a
pooled-scale ctrl is nearer what this decoder was fitted against, consistent
with the release's own division of labour: a per-cell prompt field, a
per-dataset decoder fitted against aggregated targets.

**Now resolved, and the bound above held.** A genuine per-cell `Source:` pass was
generated — 9,702 GEO negative-control cells, one assigned per case, 130 cases,
49.2 h — and scored against the pooled pass on the same cases:

```bash
python scripts/build_percell_sources.py     # the dataset
python scripts/score_source.py              # the paired contrast
```

| | pooled `Source:` | per-cell `Source:` |
|---|---|---|
| distinct Source lists over 130 cases | 1 | 130 |
| D3 | +0.4688 | **+0.4640** |
| D3 − D1 | −0.0737 [−0.1052, −0.0376] | −0.0785 [−0.1046, −0.0493] |

`D3(per-cell) − D3(pooled) = −0.0048 [−0.0254, +0.0153]`, p = 0.64. The
prediction recorded in [`prereg/deviations.md`](prereg/deviations.md) before the
pass was scored — "well under 0.05, and does not clear the gate" — held.

The informative part is that **the change propagated**: the two prompts share
0.521 of their `Source:` genes and the generations share only **0.285**, so the
LM rewrites most of its list when the cell changes, and none of that reaches the
metric. Sign agreement on shared genes is 0.987 — membership moves, direction
does not. The cell-state channel is therefore ruled out as the cause of the
Phase 0 shortfall.

### Is the gap a metric mismatch? No — and the two card numbers rule each other out

`spec.md` calls a metric definition mismatch "the most dangerous silent failure
in the project", so before spending another 49 h of generation on a prompt
field, every definition was tried against the predictions already in hand:

```bash
python scripts/audit_metric.py
```

Six axes — the three standing rule 4 names (delta definition, gene set,
normalisation) and three it does not (Pearson vs Spearman; per-perturbation vs
per-gene vs pooled; mean vs median) — give 152 rows, 76 distinct once the
provably inert normalisation axis is collapsed, 136 well defined.

**Nothing reproduces the card.** The largest system-over-baseline gap any
definition can produce is **+0.0970** (+0.1083 on the activation pass, +0.0489
on the per-cell pass) against the card's published **+0.21**. What makes this
decisive rather than merely unsuccessful is that the card's two numbers
constrain each other, and each is reachable alone:

| definition | baseline | system |
|---|---|---|
| delta / all genes / per-case / mean | **+0.5425** ← the card's 0.53 | +0.4688 |
| delta / true top-100 / per-case / median | +0.7618 | **+0.7408** ← the card's 0.74 |

Restricting to each perturbation's own strongest DE genes does lift the system
to 0.74 — and lifts the mean-shift baseline to 0.76 along with it, so the gap
inverts. There is no definition where one row lands and the other does not
follow.

Two notes on the implementation, since a negative result is only as good as the
search behind it. The `normalization` axis is *provably* inert — Pearson is
affine-invariant and ranks are monotone-invariant — so the script prints the
largest deviation across it as a self-check; it reads 4.4e-16. Getting there
exposed a real bug: `mean()` over a strided view is not bit-exact, so a row that
is genuinely constant centres to ~1e-16 rather than 0.0, and an exact-zero
guard scored that residue as signal. Degeneracy is now judged relative to each
row's own level. The project's reported per-case orientation was never affected
— all 130 rows of every arm have spread/level ≈ 1.0, nowhere near the boundary —
but the `per_gene` cells were, and they are now correctly undefined: D1 predicts
one vector for every perturbation, so no gene varies across them and **the
card's baseline column cannot be a per-gene correlation at all**.

### The Mean Global field: faithful, but the pooled prompt said it twice

No release file states a full prompt, so the second gene-list field cannot be
diffed directly. What the release *does* ship is the mean shift the field is
built from, which makes three things checkable without generating anything:

```bash
python scripts/audit_mean_global.py
```

| check | result |
|---|---|
| released mean shift reproduced on the panel | **exact** — 100% of 17,169 genes, max \|difference\| 0.0 |
| prompt's mean shift vs the scored arms' | **identical** — max \|difference\| 0.0 |
| field shape | unsigned profile list, per the card's `build_prompt` |

The middle row is why this is a gate and not a note. The prompt renders the
field from `case.mean_shift_lfc`; the arms call
`decoder.released_mean_shift(panel)`. Two code paths, one quantity, through an
npz round-trip that has silently dropped a field here before — and a divergence
would have meant telling the model one baseline and scoring it against another.
A test tampers with a dataset and asserts the audit exits non-zero.

**What it found instead was a defect in every pooled prompt.** `Source:` is
meant to be per-cell and `Mean Global prediction:` dataset-wide, so the two
should differ by about the cell-to-cell spread:

| rendering | median Jaccard, `Mean Global` vs `Source` |
|---|---|
| pooled | **0.9175** |
| per-cell | 0.5175 (two real control cells: 0.529) |

With one pooled control profile both fields are `top_genes` of the *same
vector*, separated only by a mean shift of median magnitude 0.0018 — the prompt
handed the model the same list twice, in two fields the preamble describes as
different things. Neither field is individually wrong; their relationship was.

This cuts in the project's favour: the per-cell rebuild fixed **two** things, not
one, and D3 still moved by only −0.005. The earlier negative result is stronger
than it was stated to be.

### The CRISPRa field label, and the one bit of direction in the prompt

The second standing caveat. Norman is CRISPR **activation**; the model card
documents exactly one genetic field label and states it for genetic
perturbations as a class:

> **Genetic perturbations:** `Gene knockdown:` followed by the gene's
> knowledge-graph sentence [...]

`CRISPRa` appears exactly once in the whole card, in the dataset list — "Norman
Combinatorial CRISPRa" — and nowhere near the prompt format. There is no
`Gene activation:` label, no activation code path in `build_prompt`, and no
statement that Norman's prompt differs. So every generation in this project has
told the model "knockdown" about an activation experiment.

**Two structural checks make the label the only place direction could enter.**

First, the knowledge-graph entries carry none. They are not prose: each is an
edge list of `GENE functional PARTNER` lines (median 48 lines, 1,103
characters), and **0 of 19,881** mention knockdown, activation, repression,
silencing or any cognate. The matcher behind that figure uses stems rather than
whole words — an earlier version listed `knockdown` and `knock-down` in full
and so would have missed a plain "knocked down", turning a measurement into a
broken matcher; `tests/test_label.py` pins that it can find direction words when
they are there.

Second, the shipped decoder cannot carry direction either. Its features are
`[is_up, rank, n_up, n_down] + task_one_hot(8) + baseline`, and the task
one-hot indexes a *decoding* task, not a perturbation type. Direction can only
reach the output through the LM, conditioned on the prompt text.

The field label is therefore a single bit of direction in the entire input.

**The probe: the perturbed gene itself.** Under CRISPRa the targeted gene rises
almost by construction, so it is the one gene where a knockdown label and the
truth disagree maximally. This reads off cached generations and costs nothing:

```bash
python scripts/characterize_label.py
```

On all 130 held-out cases, truth puts the perturbed gene up in **246 of 247**
in-panel slots (median LFC +0.452). The model, told `Gene knockdown:`, names the
perturbed gene in only 103 of those slots — it omits its own target more often
than not — and of the ones it names it calls **88 up and 15 down (85% up)**,
agreeing with truth 85% of the time.

**So the label does not govern direction.** The model reads direction from the
perturbation's identity and the cell context, not from the one token that states
it. `AHR+KLF1` shows it plainly. Told "knockdown", the model emits
`+KLF1` — the perturbed gene, marked up — and its up-list opens
`HBZ, HBG2, HBG1, HBA1, ALAS2, GYPB, BLVRB`: the erythroid programme that KLF1
*activation* drives. (The raw output interleaves up and down calls,
`+HBZ -STXBP5 +HBG2 -MEF2C ...`, so those are every other token rather than a
contiguous run.)

**But the label is still load-bearing.** A second full pass over the same 130
cases under `Gene activation:` settles it by measurement rather than by probe:

```bash
python scripts/score_label.py          # paired, both caches
```

| contrast | Pearson d | 95% CI | Holm adj. p |
|---|---|---|---|
| **D3(activation) − D3(knockdown)** | **+0.0285** | [+0.0031, +0.0546] | 0.0310 |
| D3(knockdown) − D1 | −0.0737 | [−0.1052, −0.0376] | 0.0015 |
| D3(activation) − D1 | **−0.0452** | [−0.0763, −0.0121] | 0.0110 |

The documented label was costing the reference system 0.0285 Pearson, so every
other number here understates it by that much. The mechanism is visible before
decoding: the activation label roughly **halves the emitted list** (median
925 → 538 genes; 48 → 30 cases at the token cap) while barely moving the up
fraction (57.0% → 56.9%) or the signs of genes both passes name (median
agreement 0.979 on shared genes, though median Jaccard is only 0.196). It also
makes the model name its own target far more often (103 → 131 slots) and call it
up more confidently (85% → 95%). The label changes *how much* the model says —
which `n_up`/`n_down` feed straight to the decoder — not *which way*.

**The headline is unaffected.** Under the better label D3 is still significantly
*below* D1, so a real generated ranking scores worse than no ranking at all on
both readings of the card. The honest credit fraction moves from −0.553 to
**−0.435**, the spec figure from 0.514 to 0.590; both stay on the same side of
every threshold that matters. The caveat is now measured, not bounded, and it
runs the conservative way.

One reading error this pass caused, since it is the kind that survives review:
the single-cache probe treated a high up fraction as proof the label is ignored.
That holds only in the knockdown frame, where up contradicts the label. Pointed
at the activation cache it called 95%-up the model *defying* `Gene activation:`,
when up is exactly what that label asserts — the same number, opposite
conclusions. `LABEL_IMPLIES_UP` now records what each label claims, and under a
label that agrees with the biology the probe says so and defers to the paired
contrast instead of reporting a verdict it cannot support.

### The truncation tail: the cap is doing the system a favour

The third standing caveat, and the one that inverted. The model never emits
end-of-turn on long cases, so **48 of the 130** knockdown generations ran into
the 8,192-token cap (30 of 130 under the activation label). That matters past
the missing genes, because `n_up` and `n_down` are decoder *inputs*: where
generation stopped is part of what the decoder is told.

**Splitting on truncation answers nothing.** Capped cases score `D3 − D1` of
−0.0784 and the rest −0.0709, which looks reassuring and means little:
truncation is an *outcome* of generation, not an assignment, and the two groups
differ from the first token. At absolute positions 200–400 the capped cases are
**49% up-calls against 63%** for the rest, and they alternate sign far more
(adjacent flip rate 0.80 vs 0.63). Cases that run long were already a different
kind of generation.

**Cutting a list, though, is something we can do to every case.** So for each
budget *k*, every list longer than *k* is cut to it and the whole set rescored —
the exact counterfactual a lower cap imposes, applied within case, needing no
new generation:

```bash
python scripts/score_truncation.py
```

| cap *k* | D3 (knockdown) | D3 (activation) | oracle at *k* |
|---|---|---|---|
| 25 | +0.5416 | +0.5412 | +0.5362 |
| **50** | **+0.5449** | +0.5468 | +0.5458 |
| **100** | +0.5413 | **+0.5504** | +0.5881 |
| 200 | +0.5008 | +0.5200 | +0.6130 |
| 400 | +0.4672 | +0.4989 | +0.6167 |
| 800 | +0.4625 | +0.4988 | +0.6343 |
| full | +0.4688 | +0.4973 | +0.6756 |
| *D1, no ranking* | *+0.5425* | *+0.5425* | — |

**The ranking is informative for about 50–100 genes and actively harmful after
that.** Cutting to 100 genes beats the uncut list by **+0.0725 [+0.0400,
+0.1005]** under the documented label and **+0.0532 [+0.0264, +0.0779]** under
the activation one, Holm-corrected across the grid in both. The damage
saturates past ~400 genes: `k400_vs_full` and everything above it is retained,
so the deficit is incurred between genes 100 and 400 and nothing after that
makes it worse. The shape replicates across both labels, which is the strongest
evidence here that it is a property of the system rather than of one pass.

**The oracle rules out the obvious explanation.** A long list is not simply too
much for a 2,619-parameter decoder to handle: given the *true* ranking the
decoder improves monotonically with length, +0.5362 at 25 genes to +0.6756 at
full. Long is good for truth and bad for the LM. The tail is not excess
information, it is wrong information.

**So the caveat runs opposite to how it was filed.** The cap was logged as
something that might be depressing the measured score. It is propping it up: the
reference system as shipped would score *lower* with a larger budget, and the
48 capped cases are the ones the cap rescued.

**What this does to the headline.** `D3 < D1` holds at every budget past 100
genes and at the full list, so a real generated ranking still scores worse than
no ranking at all. What changes is the diagnosis: the deficit is the tail's
doing, not the ranking's. At its best — `k=100` under the activation label — the
ranking is worth **+0.0080 [+0.0003, +0.0157]** over supplying nothing, and
`k=50` under the documented label **+0.0025 [+0.0004, +0.0045]**. Both survive
Holm across the nine-budget family (adjusted 0.0045 and 0.0370), and both are
reported with that family applied precisely because the best budget is *chosen*
by reading the sweep: with nine budgets, the best beats D1 by chance far more
often than one time in twenty.

Set against a published Δ of 0.21, a best case of +0.008 is the preregistered
hypothesis holding rather than failing. The LM's ranking carries real signal —
the first ~50–100 genes of it — and that signal is worth under 4% of the gap it
is credited with.

**One thing the sweep breaks.** The credit fraction is *undefined* near the
optimum. Its denominator is `oracle − D1`, and at `k=50` that is +0.0034 — a
perfect 50-gene ranking is itself worth almost nothing through this decoder. The
ratio then reads +0.73 (knockdown) and **+1.29** (activation), a "credit
fraction" above 1, and at `k=25` the oracle falls *below* D1 (−0.0062) so the
denominator turns negative and the ratio inverts. None of those numbers mean
anything. Where the expressible range collapses, only the absolute Pearson gain
is readable, which is why the figures above are quoted in Pearson and not as
fractions. It is the same defect as the spec's `floor` denominator, in the other
direction: a ratio is only as meaningful as the range it divides by.

### The credit table at its best budget

The figures above are all computed at the full list — the published
configuration, and the system's *worst* budget. Rescoring the whole table at a
100-gene cap gives the reference system its best shot. `scripts/score_d3.py`
takes `--cap` for this, applied before any reference arm is built so the floor's
sign balance and the oracle's length both follow the cut list:

```bash
python scripts/score_d3.py --cap 100
```

| arm | knockdown, full | knockdown, *k*=100 | activation, full | activation, *k*=100 |
|---|---|---|---|---|
| D1 mean shift | +0.5425 | +0.5425 | +0.5425 | +0.5425 |
| floor (random) | +0.2497 | +0.5233 | +0.2822 | +0.5235 |
| **D3 real** | +0.4688 | +0.5413 | +0.4973 | **+0.5504** |
| oracle (true DE) | +0.6756 | +0.5881 | +0.6465 | +0.5876 |
| **honest fraction** | −0.553 | −0.026 | −0.435 | **+0.176** |
| spec fraction | 0.514 | 0.278 | 0.590 | 0.420 |

At its best — the activation label at a 100-gene cap — the two-stage system
clears D1 by **+0.0080 [+0.0003, +0.0157]**, and that difference survives Holm
across the four-comparison arm family (adjusted 0.0450). Under the documented
label the same cap leaves D3 statistically indistinguishable from supplying no
ranking at all (−0.0012 [−0.0079, +0.0057], adjusted 0.7286).

So the **LM credit fraction is 0.176** in the system's best configuration. Not
negative, as the published configuration makes it look, and not the ~0.5 a
reader would infer from a 0.21 Pearson Δ attributed to a 4.5B-parameter LM.

**Note what the cap does to the floor.** It moves from +0.2497 to +0.5233 —
almost all the way to D1. That is the clearest demonstration yet that the floor
measures *corruption* rather than ignorance: a 925-gene random ranking wrecks the
prediction, a 100-gene one barely dents it, and neither tells you anything about
what the LM contributes. The spec fraction falls from 0.514 to 0.278 for the
same reason, while the honest fraction *rises*. Two denominators moving in
opposite directions on the same data is what a badly chosen reference looks like.

**The cap was chosen by looking at these cases, so it is de-biased.** Picking
the budget on half the cases and scoring it on the other half, 200 times over:

| | documented label | activation label |
|---|---|---|
| in-sample best | +0.0025 | +0.0080 |
| **held out** | **+0.0018** [−0.0080, +0.0047] | **+0.0072** [+0.0005, +0.0124] |
| selection bias | +0.0006 | +0.0007 |
| budget picked | 50 (184/200), 100 (16/200) | 100 (184/200), 50 (16/200) |

The bias is +0.0007, so the optimum is a real feature of the system rather than
a fit to these 130 cases — 184 of 200 training halves pick the same budget. The
de-biased credit fraction is **0.160** (0.0072 / 0.0451). Under the documented
label the held-out interval straddles zero, which is the honest reading there.

**This is not the published configuration**, and the scorer says so on every
capped run. A reader of the model card gets the uncapped system. The capped
figure answers a different question — how much of the gap the LM *could* account
for if the tail were cut — and 0.16 is the answer to that one. The
preregistered hypothesis survives both readings: 0.16 of the expressible range,
on a Δ of 0.21, is not where a 4.5B-parameter LM's credit is supposed to be.

### What the real data already shows

`google/cellgemma-e4b` is public, so the decoders are too. `decoders/norman/` is
**12,100 bytes: 2,619 learnable parameters**, against the LM's 4.5B effective
parameters. Its twelve input features are `[is_up, rank, n_up, n_down]` plus a
task one-hot, plus the gene's baseline expression — **no feature encodes gene
identity**. Two different genes at the same position in the same-shaped list get
byte-identical input. All gene-identity information therefore arrives through
which genes Stage 1 names and in what order, which is exactly what this project
sets out to price.

Build with the card's own preprocessing and the released decoder:

```bash
python scripts/build_dataset.py norman --input data/norman --decoder-dir data/cellgemma/decoders/norman
```

**The pipeline reproduces the published baseline.** On 131 held-out doubles
("both genes seen"), the in-prompt mean shift alone scores Pearson Δ **+0.5432**;
the card reports **0.53 ± 0.05**. That is the first evidence our build and the
published one measure the same quantity.

Every number below is produced by one command, so it can be checked rather
than taken on trust:

```bash
python scripts/characterize_shipped.py --dataset norman --decoder-dir data/cellgemma/decoders/norman
```

The shipped decoder's expressible range, same 131 perturbations, Pearson Δ:

| k | floor (random list) | shuffled | oracle |
|---|---|---|---|
| 200 | +0.4340 | +0.4636 | +0.6131 |
| 500 | +0.3119 | +0.3957 | +0.6197 |
| 1000 | +0.2419 | +0.3777 | +0.6629 |
| 2000 | +0.1918 | +0.3921 | +0.7144 |
| 4000 | +0.1452 | +0.3811 | **+0.7450** |

(`--seed 0`. The oracle column is deterministic; the floor and shuffled columns
are random draws and move in the third decimal with the seed.)

Three things follow:

- **A bad ranking is worse than no ranking.** The random-list floor (+0.142) is
  far *below* the mean shift alone (+0.543): every named gene gets a residual, so
  a random list corrupts the baseline rather than leaving it alone. D6 as
  specified measures corruption, not ignorance — the honest no-information
  reference here is D1.
- **Order carries more than membership.** At k=2000, destroying the oracle's
  ordering costs 0.322 of the 0.523 it gains over the floor.
- **The published gap is about the whole expressible range.** Mean shift
  (+0.5432) to oracle (+0.7450) is a band of **0.2018 [0.1696, 0.2371]**; the
  card's published improvement on this split is 0.74 − 0.53 = **0.21**. So on
  this split the decoder can express at most ~0.20 of Pearson Δ above the
  baseline already in its prompt, and no Stage-1 improvement could have produced
  a larger gap than the one reported.

That last point bears on the central hypothesis but does not settle it: the LM's
ranking may really be near-oracle here, our oracle may be a weak ceiling, or the
metric may saturate because the mean shift already supplies most of the LFC.
Separating those needs D3 — real generations through the real decoder — which
needs the 4.5B LM. Everything above is under an unverified metric definition and
an unresolved baseline-pooling question, both recorded in
[prereg/deviations.md](prereg/deviations.md).

## What the real data already shows

Phase 1 needs no LM, so it runs today. Norman, 91,168 cells after QC, 2,000-gene
panel, 131 held-out doubles, 5 seeds, ridge backend, metric id `phase1-draft`:

| arm | what it has | Pearson |
|-----|-------------|---------|
| D6 floor | no perturbation-specific signal | 0.5811 [0.5297, 0.6278] |
| D1 | raw in-prompt mean shift, no decoder | 0.5912 [0.5401, 0.6367] |
| D7 ceiling | ground-truth DE ranking | 0.8339 [0.8104, 0.8559] |

The paired band is 0.2528 [0.2213, 0.2880] and the gate passes. A predictor with
**no perturbation-specific information scores about 0.58**, and the raw mean
shift sits 4.0% up the band. Only 0.25 of correlation separates "knows nothing"
from "perfect DE ranking" — which is exactly why the credit fraction, not the
gap over baseline, is the quantity this project reports.

These are *this* ridge decoder's numbers under an unverified metric and
unverified preprocessing. They are **not CellGemma's** and are not comparable to
the model card. D2 and D3 need the shipped decoder and cached generations; D2
refuses to run rather than substitute a stand-in.

## The four phases

| Script | Phase | Gate |
|---|---|---|
| `scripts/build_dataset.py` | 0 — data | Convert a release into the interchange format. Norman implemented. |
| `scripts/characterize_shipped.py` | 1 — the **released** decoder | Parameter count, audit, D1 against the published baseline, and the truncation ladder. Needs no LM. |
| `scripts/reproduce_modelcard.py` | 0 — reproduction | Reproduce ≥ 2 model-card values on different datasets to tolerance. Exits non-zero otherwise. **Do not build arms on an unverified pipeline.** |
| `scripts/characterize_decoder.py` | 1 — decoder | Record parameters, architecture, encoding; establish floor and ceiling over ≥ 5 seeds. If the ceiling is not resolvably above the floor, *that is the paper*. |
| `scripts/run_pilot.py` | 2 — pilot | Full ladder on one dataset; compute copy rate first, since it may reshape the study. Finalise the preregistration. |
| `scripts/run_sweep.py` | 3 — sweep | The four anchors across datasets. **This is the thesis.** |

---

## Design notes worth knowing

**Arms are data, not code.** An arm is a row in `cgablate.arms.ARMS`: where its
decoder input comes from, which decoder consumes it, whether it retrains. One
`run_arm` interprets all of them, so adding an arm never adds a code path. This
is what makes the harness reusable for other two-stage models, which is as much
the contribution as any CellGemma number.

**The retraining protocol cannot be forked by accident.** `train_decoder` takes
the frozen config plus a *ranking function* and nothing else — there is no
argument through which an arm could vary the architecture or schedule. The only
degree of freedom is which list the decoder is fed, which is exactly what the
experiment varies. `assert_shared_protocol` fails any sweep whose arms disagree
on the config hash.

**Nulls are validated, and the validator can fail.** D4 and D5 are checked for
different things because they destroy different things — D4 for residual rank
agreement, D5 for residual identity information, with the original list's genes
excluded from both sides of that comparison so a well-built matched draw is not
scored as anti-informative. Both must preserve length, sign counts, and
expression and detection profiles. The test suite builds the naive shuffle the
spec warns about and asserts that validation **rejects** it.

**Nothing undefined is quietly turned into a number.** A zero-variance
correlation is `NaN`, not `0.0`. A collapsed floor–ceiling band yields `NaN`,
not a huge credit fraction. A decoder output that fails to beat the raw baseline
is reported as such instead of printing a recovery percentage over a negative
denominator.

**Provenance travels with every artifact**: config hash, git SHA, model
revision, decoder checkpoint hash, metric definition id, and seeds.

---

## Layout

```
spec.md                     the specification; §0 first
prereg/
  preregistration.md        DRAFT until the Phase 0/1 gates pass
  deviations.md             four recorded deviations, with reasons
src/cgablate/
  types.py                  GeneRanking — the whole LM↔decoder interface
  pipeline/                 prompts, parsing, caching, LM backends
  decoder/                  encoding, ridge + MLP, shared training protocol
  arms/                     D0–D10, P1–P5 as declarative transforms
  nulls/                    matched shuffles and their validation
  eval/                     metrics, edit scoring, nested bootstrap, cell-eval
  credit/                   floor, ceiling, credit fraction, cross-dataset contrast
  data/                     registry, interchange format, synthetic fixtures
    adapters/norman.py      Norman 2019 (GSE133344) -> interchange format
  reference/                §8 reference models
  runner.py                 one interpreter for every arm
configs/decoder_training.yaml   inherited by every [retrain] arm — do not fork
scripts/                    the four phases
```

## Scope

This is an audit harness, not a method paper. Weights stay frozen; only decoders
are retrained. No clinical claims — the model card specifies research use only
and that predictions require experimental validation.

A null result is a result: if the LM turns out to be doing real work in a
decoder that is not the bottleneck, that is published with the same prominence.

Apache-2.0.
