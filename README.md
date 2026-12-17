# cellgemma-ablate

A credit-decomposition harness for two-stage cell models.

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
emits only up-regulated ones. So cutting at 8,192 tokens removes an all-up tail,
and with it changes the `n_up`/`n_down` counts the shipped decoder reads — those
are global counts over whatever the list happened to be when generation stopped.

**The cost of a real run.** That single case was unrepresentative. Over 39
fresh generations across two passes the mean is 332.7 s but the **median is
134.9 s**: the distribution is bimodal, with 11 of the 39 running to the token
cap at ~850 s and the rest stopping at end-of-turn in 60–240 s. A full 130-case
pass is **~12.0 h**, not the ~35 h one case implied. That is why `--limit` defaults to a smoke test, and why generations are
cached by prompt hash and decoding fingerprint: a pass is resumable rather than
repeatable on a whim.

## The first D3 result

20 of 130 held-out cases, drawn at random from the split, generated by the real
LM and scored through the **released** decoder, every arm paired on the same 20
cases:

```bash
python scripts/score_d3.py --cache artifacts/generations/norman_rand.jsonl
```

| arm | Pearson Δ (LFC) | on the residual |
|---|---|---|
| D1 — mean shift alone, no ranking | **+0.5328** | undefined (constant) |
| floor — random ranking | +0.2523 | +0.0003 |
| **D3 — the real generation** | **+0.4812** | +0.2926 |
| oracle — true DE ranking | +0.6541 | +0.5665 |

Paired: **D3 − D1 = −0.0516 [−0.1272, +0.0301]**, oracle − D1 = +0.1213
[+0.0282, +0.2372].

**The real generation does not beat supplying no ranking at all.** It scores a
little below it, and the interval straddles zero, so on this sample the LM's
contribution is not distinguishable from zero. The spec's own credit fraction
nevertheless reads **0.570** — over half the expressible range — because its
denominator starts from the corrupted floor instead of the uninformed baseline.
The honest fraction is **−0.425**.

That is the preregistered hypothesis appearing in the first real measurement:
the apparent gap over baseline does not track the LM credit fraction.

**This is the second pass, and the first one is why.** The first 20 cases were
taken with `--limit`, which then meant the split's *alphabetical head*: they
spanned only 8 distinct first genes, `CBL` alone accounting for 6 — gene
neighbourhoods, not independent draws, while the bootstrap over perturbations
assumes exchangeable ones. `--sample random` is now the default. The redraw
spans **18 distinct first genes, 28 distinct genes across both positions**, and
shares **3 of its 20 cases** with the first pass (`AHR+KLF1`, `BAK1+TMSB4X`,
`C3orf72+FOXL2`); it returned `D3 − D1 = −0.0516` against the clustered run's
`−0.0608`. Agreement in sign and magnitude across two samples that differ in 17
of 20 cases is what makes the number worth reporting; a single clustered sample
would not have been. The two estimates are near-independent, not independent.

**Read it with these limits, which are not boilerplate.** One dataset, one
metric definition, one arm, 20 of 130 cases. Norman is a combinatorial design,
so genes recur across pairs — 9 of the 28 appear more than once — and the
bootstrap treats perturbations as exchangeable units, so the effective n is
somewhat below 20 and the interval is still mildly optimistic. That is a
property of the dataset, not of the draw, and sampling cannot fix it. Three open
questions also bear on the number: control-profile pooling, the undocumented
CRISPRa field label, and truncation removing an all-up tail (5 of these 20 cases
hit the 8,192-token cap).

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
