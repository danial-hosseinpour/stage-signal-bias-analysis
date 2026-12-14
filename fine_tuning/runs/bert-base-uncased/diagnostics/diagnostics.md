# Training diagnostics: `google-bert/bert-base-uncased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 2700, 2900, 3500, 3700, 3900, 4700, 5800, 7400]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9463 → 0.5403
- pre-clip gradient norm: median 9.38, max 90.2
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.972867 | 0.16846 | 0.43653 |
| dev | 180,487 | 0.964524 | 0.18008 | 0.54026 |
| **train − dev** | | +0.008343 | -0.01162 | -0.10374 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8100 | 0.2999 | 0.9689 | 0.0068 | 0.9994 |
| dev | non_toxic | 166,052 | 0.0789 | 0.2001 | 0.0016 | 0.0006 | 0.9554 |
| test | toxic | 14,433 | 0.8099 | 0.2985 | 0.9690 | 0.0081 | 0.9994 |
| test | non_toxic | 166,055 | 0.0784 | 0.1997 | 0.0016 | 0.0006 | 0.9569 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 12.89 | 0.0519 |
| head | 2 | 0.03529 | 0.0638 |
| layer 00 | 16 | 6.232 | 0.0599 |
| layer 01 | 16 | 6.111 | 0.0573 |
| layer 02 | 16 | 6.095 | 0.0557 |
| layer 03 | 16 | 6.08 | 0.0557 |
| layer 04 | 16 | 6.049 | 0.0546 |
| layer 05 | 16 | 6.076 | 0.0548 |
| layer 06 | 16 | 6.024 | 0.0548 |
| layer 07 | 16 | 5.944 | 0.0554 |
| layer 08 | 16 | 5.75 | 0.0531 |
| layer 09 | 16 | 5.609 | 0.0507 |
| layer 10 | 16 | 5.402 | 0.0492 |
| layer 11 | 16 | 5.546 | 0.0513 |
| pooler | 2 | 1.585 | 0.0722 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.03526, `classifier.bias` 0.00139

