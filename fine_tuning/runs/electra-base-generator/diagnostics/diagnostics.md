# Training diagnostics: `google/electra-base-generator`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 5800, 11700, 12600, 13200, 13400, 15100, 23800, 24500, 34400]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 1.0172 → 0.5432
- pre-clip gradient norm: median 10.6, max 92.9
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.963876 | 0.19917 | 0.51362 |
| dev | 180,487 | 0.960114 | 0.20136 | 0.55908 |
| **train − dev** | | +0.003763 | -0.00219 | -0.04546 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8102 | 0.3022 | 0.9689 | 0.0094 | 0.9980 |
| dev | non_toxic | 166,052 | 0.0894 | 0.2114 | 0.0051 | 0.0034 | 0.9611 |
| test | toxic | 14,433 | 0.8126 | 0.2986 | 0.9691 | 0.0083 | 0.9980 |
| test | non_toxic | 166,055 | 0.0890 | 0.2109 | 0.0051 | 0.0034 | 0.9620 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 7 | 14.73 | 0.0513 |
| head | 4 | 2.959 | 0.573 |
| layer 00 | 16 | 2.208 | 0.0344 |
| layer 01 | 16 | 2.223 | 0.0339 |
| layer 02 | 16 | 2.215 | 0.0329 |
| layer 03 | 16 | 2.231 | 0.033 |
| layer 04 | 16 | 2.185 | 0.0327 |
| layer 05 | 16 | 2.187 | 0.0326 |
| layer 06 | 16 | 2.19 | 0.0339 |
| layer 07 | 16 | 2.243 | 0.0342 |
| layer 08 | 16 | 2.326 | 0.0351 |
| layer 09 | 16 | 2.127 | 0.0316 |
| layer 10 | 16 | 2.007 | 0.0309 |
| layer 11 | 16 | 2.8 | 0.05 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 2.944, `classifier.dense.bias` 0.142, `classifier.out_proj.weight` 0.2605, `classifier.out_proj.bias` 0.0009197

