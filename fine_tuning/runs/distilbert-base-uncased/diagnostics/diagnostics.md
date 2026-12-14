# Training diagnostics: `distilbert/distilbert-base-uncased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 900, 2900, 4700, 5800, 7200, 9500, 11700, 12600]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9347 → 0.5431
- pre-clip gradient norm: median 7.74, max 55.7
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.970923 | 0.16882 | 0.45989 |
| dev | 180,487 | 0.963405 | 0.17826 | 0.54896 |
| **train − dev** | | +0.007518 | -0.00945 | -0.08907 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8005 | 0.3065 | 0.9686 | 0.0135 | 0.9997 |
| dev | non_toxic | 166,052 | 0.0785 | 0.1967 | 0.0028 | 0.0004 | 0.9568 |
| test | toxic | 14,433 | 0.8010 | 0.3045 | 0.9689 | 0.0132 | 0.9997 |
| test | non_toxic | 166,055 | 0.0779 | 0.1961 | 0.0027 | 0.0004 | 0.9586 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 4 | 14.13 | 0.048 |
| head | 4 | 1.896 | 0.123 |
| layer 00 | 16 | 6.308 | 0.0549 |
| layer 01 | 16 | 6.106 | 0.0493 |
| layer 02 | 16 | 6.115 | 0.0492 |
| layer 03 | 16 | 6.054 | 0.0501 |
| layer 04 | 16 | 5.873 | 0.0484 |
| layer 05 | 16 | 5.275 | 0.046 |

Newly initialised head parameters, absolute change: `pre_classifier.weight` 1.894, `pre_classifier.bias` 0.04888, `classifier.weight` 0.07842, `classifier.bias` 0.0003905

