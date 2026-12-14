# Training diagnostics: `microsoft/mpnet-base`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [2900, 5800, 13200, 13400, 15100, 23800, 29100, 32500, 34400, 36700]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9215 → 0.5743
- pre-clip gradient norm: median 6.66, max 119
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.967297 | 0.20341 | 0.48487 |
| dev | 180,487 | 0.962800 | 0.20723 | 0.53958 |
| **train − dev** | | +0.004497 | -0.00382 | -0.05472 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8254 | 0.2957 | 0.9822 | 0.0107 | 0.9984 |
| dev | non_toxic | 166,052 | 0.0888 | 0.2140 | 0.0059 | 0.0036 | 0.9735 |
| test | toxic | 14,433 | 0.8283 | 0.2911 | 0.9827 | 0.0116 | 0.9984 |
| test | non_toxic | 166,055 | 0.0881 | 0.2133 | 0.0059 | 0.0036 | 0.9752 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 4 | 10.8 | 0.0259 |
| head | 4 | 2.736 | 0.178 |
| layer 00 | 16 | 6.409 | 0.0356 |
| layer 01 | 16 | 6.101 | 0.0336 |
| layer 02 | 16 | 6.03 | 0.0333 |
| layer 03 | 16 | 6.039 | 0.0341 |
| layer 04 | 16 | 6.166 | 0.0358 |
| layer 05 | 16 | 6.514 | 0.0387 |
| layer 06 | 16 | 6.549 | 0.0393 |
| layer 07 | 16 | 5.943 | 0.0356 |
| layer 08 | 16 | 5.815 | 0.0351 |
| layer 09 | 16 | 6.02 | 0.0374 |
| layer 10 | 16 | 6.421 | 0.0415 |
| layer 11 | 16 | 6.519 | 0.0431 |
| other | 1 | 0.267 | 0.00564 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 2.733, `classifier.dense.bias` 0.08386, `classifier.out_proj.weight` 0.1065, `classifier.out_proj.bias` 0.003029

