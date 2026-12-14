# Training diagnostics: `FacebookAI/roberta-base`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [2900, 4500, 5800, 7400, 11700, 13200, 13400, 14400, 15100, 18200]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.8835 → 0.5358
- pre-clip gradient norm: median 12.3, max 121
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.969334 | 0.18137 | 0.47426 |
| dev | 180,487 | 0.962328 | 0.19059 | 0.55969 |
| **train − dev** | | +0.007006 | -0.00922 | -0.08543 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8106 | 0.3031 | 0.9751 | 0.0050 | 0.9985 |
| dev | non_toxic | 166,052 | 0.0817 | 0.2030 | 0.0042 | 0.0037 | 0.9644 |
| test | toxic | 14,433 | 0.8102 | 0.3008 | 0.9755 | 0.0053 | 0.9985 |
| test | non_toxic | 166,055 | 0.0809 | 0.2021 | 0.0042 | 0.0037 | 0.9640 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 14.36 | 0.0175 |
| head | 4 | 1.327 | 0.0862 |
| layer 00 | 16 | 6.334 | 0.0387 |
| layer 01 | 16 | 6.256 | 0.0412 |
| layer 02 | 16 | 6.239 | 0.0411 |
| layer 03 | 16 | 6.253 | 0.0411 |
| layer 04 | 16 | 6.222 | 0.0422 |
| layer 05 | 16 | 6.227 | 0.0441 |
| layer 06 | 16 | 6.286 | 0.0434 |
| layer 07 | 16 | 6.068 | 0.0414 |
| layer 08 | 16 | 5.556 | 0.039 |
| layer 09 | 16 | 5.422 | 0.0402 |
| layer 10 | 16 | 5.512 | 0.0429 |
| layer 11 | 16 | 6.006 | 0.047 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 1.321, `classifier.dense.bias` 0.09932, `classifier.out_proj.weight` 0.08205, `classifier.out_proj.bias` 0.004244

