# Training diagnostics: `distilbert/distilroberta-base`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 2100, 2900, 3100, 5800, 9500, 11700, 13200, 13400]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9054 → 0.5441
- pre-clip gradient norm: median 11.6, max 113
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.968944 | 0.19480 | 0.46476 |
| dev | 180,487 | 0.962180 | 0.20276 | 0.54347 |
| **train − dev** | | +0.006765 | -0.00796 | -0.07870 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8198 | 0.2965 | 0.9756 | 0.0095 | 0.9991 |
| dev | non_toxic | 166,052 | 0.0880 | 0.2125 | 0.0028 | 0.0009 | 0.9667 |
| test | toxic | 14,433 | 0.8206 | 0.2942 | 0.9762 | 0.0112 | 0.9991 |
| test | non_toxic | 166,055 | 0.0870 | 0.2110 | 0.0028 | 0.0009 | 0.9669 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 17 | 0.021 |
| head | 4 | 1.231 | 0.08 |
| layer 00 | 16 | 6.41 | 0.0382 |
| layer 01 | 16 | 6.331 | 0.0405 |
| layer 02 | 16 | 6.319 | 0.0415 |
| layer 03 | 16 | 6.217 | 0.0412 |
| layer 04 | 16 | 5.904 | 0.042 |
| layer 05 | 16 | 5.871 | 0.0449 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 1.228, `classifier.dense.bias` 0.04499, `classifier.out_proj.weight` 0.07148, `classifier.out_proj.bias` 0.001402

