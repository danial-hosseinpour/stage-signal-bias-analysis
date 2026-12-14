# Training diagnostics: `FacebookAI/xlm-roberta-base`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [3100, 5800, 7000, 11700, 13200, 13400, 15100, 16900, 17300, 18200]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9635 → 0.5877
- pre-clip gradient norm: median 15.8, max 333
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.966613 | 0.18356 | 0.51000 |
| dev | 180,487 | 0.959568 | 0.19088 | 0.59101 |
| **train − dev** | | +0.007045 | -0.00732 | -0.08101 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7991 | 0.3157 | 0.9708 | 0.0069 | 0.9989 |
| dev | non_toxic | 166,052 | 0.0804 | 0.2022 | 0.0033 | 0.0013 | 0.9609 |
| test | toxic | 14,433 | 0.7989 | 0.3137 | 0.9708 | 0.0083 | 0.9989 |
| test | non_toxic | 166,055 | 0.0799 | 0.2015 | 0.0033 | 0.0013 | 0.9622 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 17.82 | 0.00621 |
| head | 4 | 1.275 | 0.0828 |
| layer 00 | 16 | 6.209 | 0.0332 |
| layer 01 | 16 | 6.108 | 0.0373 |
| layer 02 | 16 | 6.272 | 0.0403 |
| layer 03 | 16 | 6.231 | 0.0381 |
| layer 04 | 16 | 6.284 | 0.0356 |
| layer 05 | 16 | 6.335 | 0.0371 |
| layer 06 | 16 | 6.348 | 0.0373 |
| layer 07 | 16 | 6.214 | 0.038 |
| layer 08 | 16 | 5.977 | 0.0365 |
| layer 09 | 16 | 5.767 | 0.0371 |
| layer 10 | 16 | 5.383 | 0.0391 |
| layer 11 | 16 | 6.21 | 0.0463 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 1.272, `classifier.dense.bias` 0.03214, `classifier.out_proj.weight` 0.07663, `classifier.out_proj.bias` 0.0008622

