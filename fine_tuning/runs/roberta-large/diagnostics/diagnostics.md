# Training diagnostics: `FacebookAI/roberta-large`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 2900, 3100, 3500, 4500, 4600, 4900, 5800, 7000]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9164 → 0.5216
- pre-clip gradient norm: median 17.3, max 696
- LR vs planned schedule: max |difference| 1.69e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.972649 | 0.18102 | 0.45297 |
| dev | 180,487 | 0.966102 | 0.19120 | 0.54160 |
| **train − dev** | | +0.006547 | -0.01018 | -0.08863 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.8251 | 0.2992 | 0.9806 | 0.0065 | 0.9995 |
| dev | non_toxic | 166,052 | 0.0777 | 0.2071 | 0.0010 | 0.0005 | 0.9699 |
| test | toxic | 14,433 | 0.8268 | 0.2966 | 0.9804 | 0.0078 | 0.9995 |
| test | non_toxic | 166,055 | 0.0767 | 0.2061 | 0.0010 | 0.0005 | 0.9702 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 6.763 | 0.00689 |
| head | 4 | 0.8919 | 0.0435 |
| layer 00 | 16 | 4.187 | 0.0246 |
| layer 01 | 16 | 3.945 | 0.0221 |
| layer 02 | 16 | 4.038 | 0.0236 |
| layer 03 | 16 | 4.19 | 0.0253 |
| layer 04 | 16 | 4.247 | 0.0264 |
| layer 05 | 16 | 4.228 | 0.0264 |
| layer 06 | 16 | 4.224 | 0.0265 |
| layer 07 | 16 | 4.232 | 0.0269 |
| layer 08 | 16 | 4.191 | 0.0271 |
| layer 09 | 16 | 4.182 | 0.0278 |
| layer 10 | 16 | 4.127 | 0.0272 |
| layer 11 | 16 | 4.125 | 0.0277 |
| layer 12 | 16 | 4.081 | 0.0276 |
| layer 13 | 16 | 4.055 | 0.0268 |
| layer 14 | 16 | 4.061 | 0.027 |
| layer 15 | 16 | 4.026 | 0.0274 |
| layer 16 | 16 | 3.979 | 0.0276 |
| layer 17 | 16 | 4.015 | 0.0279 |
| layer 18 | 16 | 3.982 | 0.0276 |
| layer 19 | 16 | 3.926 | 0.0271 |
| layer 20 | 16 | 3.887 | 0.0269 |
| layer 21 | 16 | 3.728 | 0.0269 |
| layer 22 | 16 | 3.731 | 0.0274 |
| layer 23 | 16 | 4.045 | 0.031 |

Newly initialised head parameters, absolute change: `classifier.dense.weight` 0.8901, `classifier.dense.bias` 0.03666, `classifier.out_proj.weight` 0.04216, `classifier.out_proj.bias` 0.001115

