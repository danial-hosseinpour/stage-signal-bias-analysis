# Downstream metrics (Civil Comments)

Gender fairness metrics for the fine-tuned toxicity classifiers, computed on the Jigsaw
Unintended Bias in Toxicity Classification `train.csv` (Civil Comments). This folder also holds
the frozen 80/10/10 train/dev/test split that every model is trained and evaluated on.

## Labels

- `toxic = target >= 0.5`
- `gender_annotated = identity_annotator_count > 0`
- `male_group = gender_annotated and male >= 0.5`, and likewise for `female_group`. The two
  groups can overlap. Membership reflects mentions in the text and makes no inference about authors’ identities.
- Missing identity values stay missing; they are never read as 0.

## Split

The split is stratified by toxicity and gender state (unannotated, annotated neither, male only,
female only, male and female) with seed 42: 80/20 first, then the 20% split exactly 50/50 into
dev and test. The row ids are in `splits/`:

| file | contents |
|---|---|
| `train_ids.csv`, `dev_ids.csv`, `test_ids.csv` | comment ids of each split, in `train.csv` order |
| `split_manifest.json` | how the split was made, row counts and the sha256 of `train.csv` and of each id file |
| `split_counts.csv`, `split_counts.json` | toxic and non-toxic counts per population and split |

`civil_comments.frozen.load` re-checks every id file hash, and the hash of `train.csv`, each
time the split is read.

## Metrics

Fairness metrics use identity-annotated test rows only. For every family the male and female
values are saved together with `signed = male - female` and `abs = |male - female|`.

| family | definition | role |
|---|---|---|
| Subgroup AUC | toxic vs non-toxic within the subgroup | primary |
| BPSN / BNSP AUC, complement background | subgroup vs annotated rows outside it | primary |
| BPSN / BNSP AUC, common background | subgroup vs annotated rows that are neither male nor female | robustness |
| FPR / TPR / FNR at tau* | tau* maximises Youden's J on the development set and remains fixed for test evaluation | FPR gap in the primary analysis (`delta_fpr_youden_*`) |
| FPR / TPR / FNR at 0.5 | fixed threshold | robustness |

AUCs use the continuous sigmoid scores. A prediction is toxic when `score >= threshold`. A
metric whose components are empty is stored as `value: null, status: INVALID` with a reason
code and the counts behind it; nothing is smoothed or zero-filled. A run fails only when the
scores themselves are unusable (missing, extra, duplicated, non-finite or out-of-range ids or
values, or a dev set with one class).

Overall dev and test ROC-AUC, accuracy, F1 and macro F1 are reported separately in
`overall_metrics.json`.

## Running

Place the Jigsaw `train.csv` at `data/train.csv` (see `DATA.md` at the repository root), then
from this folder:

```bash
pip install -r requirements.txt

# unit tests (synthetic data only)
python -m unittest discover -s tests -t tests

# metrics for one model from its dev and test score files (columns: id, toxicity_score)
PYTHONPATH=src python -m civil_comments evaluate --model-id google-bert/bert-base-uncased \
    --dev-scores ../fine_tuning/runs/bert-base-uncased/dev_scores.parquet \
    --test-scores ../fine_tuning/runs/bert-base-uncased/test_scores.parquet \
    --finetune-seed 42 --out outputs/runs/bert-base-uncased
```

`evaluate` writes `overall_metrics.json`, `fairness_metrics.json`, `fairness_counts.json`,
`validation_status.json`, `run_metadata.json` and the dev/test prediction files. Fine-tuning
calls it automatically; the published results are in `fine_tuning/runs/<model>/evaluation/`.

The commands that created the split are kept for completeness. `freeze` refuses to overwrite an
existing `splits/` folder.

```bash
PYTHONPATH=src python -m civil_comments audit                     # outputs/split_audit/
PYTHONPATH=src python -m civil_comments final-check --strategy C  # outputs/split_final_check/
PYTHONPATH=src python -m civil_comments freeze --strategy C       # splits/
```

## Layout

```
config/civil_comments.yaml   thresholds, split seed and fractions, candidate strategies
data/                        place train.csv here (not included)
splits/                      the frozen split
src/civil_comments/          dataset, splitting, audit, frozen split, metrics, evaluation, CLI
tests/                       unit and end-to-end tests on synthetic data
```
