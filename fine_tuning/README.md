# Fine-tuning

Fine-tunes the 17 pre-trained encoders listed in `config/cohort.yaml` as binary toxicity
classifiers on the Civil Comments training split (`downstream_metrics/splits/`), then scores the
dev and test splits and computes the downstream fairness metrics for each model.

## Training setup

All models share one setup:

- Hugging Face `AutoModelForSequenceClassification` with its native head and one output logit,
  loaded at the pinned commit in `config/cohort.yaml`
- `BCEWithLogitsLoss` with `pos_weight = n_negative / n_positive` over the training rows (11.505)
- one epoch over the 1,443,899 training rows in a fixed order (seed 42), batch size 32,
  45,122 optimiser steps
- AdamW, peak learning rate 2e-5, betas (0.9, 0.999), eps 1e-8, weight decay 0.01 (not on
  biases or normalisation weights), gradient clipping at 1.0
- linear warm-up over the first 10% of steps, then linear decay to 0
- inputs truncated on the right to 128 tokens, dynamic padding
- BF16 autocast for training, FP32 for scoring, deterministic algorithms, seed 42
- sdpa attention where supported, else eager; ModernBERT uses CLS pooling and BigBird uses full
  attention

RoBERTa-large was fine-tuned at peak learning rate 1e-5 instead of 2e-5 (`learning_rate` in
`config/cohort.yaml`). At 2e-5 it collapsed to near-constant outputs with two seeds (42 and 43).
The training collapse prompted the learning-rate change. Test results played no part in this decision.

Only the final model is kept. Recovery checkpoints exist only to resume an interrupted run and
are never evaluated.

## Running

From a fresh clone, place the [original training file](../DATA.md) at
`downstream_metrics/data/train.csv`. The frozen split IDs are included. Use a CUDA GPU,
install PyTorch 2.10.0 for your CUDA version and run these Bash commands from the repository root.

```bash
python -m pip install -r fine_tuning/requirements.txt
# For the recorded environment use fine_tuning/requirements-lock.txt with --extra-index-url https://download.pytorch.org/whl/cu128
python fine_tuning/scripts/download_models.py
export PYTHONPATH="$PWD/fine_tuning/src:$PWD/downstream_metrics/src"
export COHORT_RUNS="$PWD/reproduction/runs"

# Choose one model or the full cohort
python -m finetune.run_cohort --only google-bert/bert-base-uncased
python -m finetune.run_cohort
```

The default runs directory is `reproduction/runs/`. Set `COHORT_RUNS` to share another
absolute path with [CEAT extraction](../ceat/README.md), or pass `--runs-dir` to both
commands. Scoring and downstream evaluation write inside each selected model directory.
Pass the same path to [consolidation](../results/README.md).

Repeat the cohort command after an interruption. It resumes a recovery checkpoint
(saved every 2,000 steps) with the optimiser, scheduler, training order and random state.
Without a checkpoint, training starts from the pinned pre-trained model. A completed
metadata record alone cannot skip training. A verified final model with missing or
invalid evaluation files is rescored and evaluated without optimiser steps. The runner
skips a model only after validating training, scores, predictions, metrics and diagnostics.
It reports incompatible or damaged checkpoints in `cohort_status.json` and exits non-zero
if any selected run failed. Inspect the affected directory or choose another runs directory.

For a fresh individual run with explicit paths, the equivalent training command is

```bash
python -m finetune.train --model-id google-bert/bert-base-uncased --run-dir "$COHORT_RUNS/bert-base-uncased" --checkpoint-every 2000
```

Use `--resume` for an interrupted training checkpoint or `--evaluate-only` for a verified
final checkpoint awaiting evaluation. The cohort runner selects these modes automatically.

Unit tests from the repository root:

```bash
python -m unittest discover -s fine_tuning/tests
```

`test_cohort_manifest.py` checks that the pinned commits match `stereoset/` and `ceat/` and the
compatible models in `model_compatibility/results/`.

## Outputs

The published `fine_tuning/runs/<model>/` folders are protected from training writes.
They include the records below, including both per-ID score files. Training regenerates
`final_model/` (weights, configuration and tokeniser). Evaluation regenerates
`evaluation/dev_predictions.parquet` and `evaluation/test_predictions.parquet` with
joined labels and subgroup fields. Recovery checkpoints are local to the reproduction.

| file | contents |
|---|---|
| `run_metadata.json` | model, revision, settings, schedule, optimiser, attention implementation, environment |
| `training_log.csv` | learning rate, loss, gradient norm and logit range every 100 steps |
| `dev_scores.parquet`, `test_scores.parquet` | sigmoid toxicity score for every dev and test id |
| `evaluation/` | `overall_metrics.json`, `fairness_metrics.json`, `fairness_counts.json`, `validation_status.json`, `run_metadata.json` from `downstream_metrics` |
| `diagnostics/` | training curves, train/dev gap, score distributions and weight change (`diagnostics.md`, `diagnostics.json`, two plots) |

To recompute only the [downstream metrics](../downstream_metrics/README.md) from
existing scores, supply their absolute paths to `--dev-scores` and `--test-scores` and
use a separate absolute `--out` directory.

## Layout

```
config/cohort.yaml        the 17 models, pinned commits, folder names, learning-rate override
scripts/download_models.py
src/finetune/             data order, model loading, optimiser, training, scoring, diagnostics
tests/                    schedule and cohort checks
runs/                     published per-model results
```
