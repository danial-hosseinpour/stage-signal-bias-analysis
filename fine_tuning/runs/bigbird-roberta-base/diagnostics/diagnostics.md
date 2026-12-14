# Training diagnostics: `google/bigbird-roberta-base`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 2900, 5800, 7400, 13200, 13400, 14000, 15100, 20400]
- 2 parameter tensor(s) never changed: ['bert.pooler.bias', 'bert.pooler.weight']

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9358 → 0.4604
- pre-clip gradient norm: median 8.67, max 204
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.968526 | 0.18735 | 0.47948 |
| dev | 180,487 | 0.960660 | 0.19740 | 0.57509 |
| **train − dev** | | +0.007866 | -0.01005 | -0.09561 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8093 | 0.3078 | 0.9745 | 0.0063 | 0.9992 |
| dev | non_toxic | 166,052 | 0.0832 | 0.2072 | 0.0035 | 0.0018 | 0.9671 |
| test | toxic | 14,433 | 0.8113 | 0.3040 | 0.9749 | 0.0065 | 0.9992 |
| test | non_toxic | 166,055 | 0.0826 | 0.2062 | 0.0035 | 0.0018 | 0.9671 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 16.15 | 0.0392 |
| head | 4 | 1.783 | 0.116 |
| layer 00 | 16 | 6.35 | 0.0457 |
| layer 01 | 16 | 6.129 | 0.0447 |
| layer 02 | 16 | 6.087 | 0.0444 |
| layer 03 | 16 | 6.123 | 0.0452 |
| layer 04 | 16 | 6.089 | 0.0465 |
| layer 05 | 16 | 6.024 | 0.0474 |
| layer 06 | 16 | 5.907 | 0.0456 |
| layer 07 | 16 | 5.823 | 0.0442 |
| layer 08 | 16 | 5.612 | 0.0428 |
| layer 09 | 16 | 5.489 | 0.043 |
| layer 10 | 16 | 5.461 | 0.0448 |
| layer 11 | 16 | 5.845 | 0.051 |
| pooler | 2 | 0 | 0 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 1.782, `classifier.dense.bias` 0.04373, `classifier.out_proj.weight` 0.05151, `classifier.out_proj.bias` 0.001795

