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
| Dataset adapters (Tahoe, Norman, L1000, …) | Must match the model card's own gene filtering and normalisation. `load_dataset` **refuses** rather than improvising — §13 calls a metric mismatch the project's most dangerous silent failure. |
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

## The four phases

| Script | Phase | Gate |
|---|---|---|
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
