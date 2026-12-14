# Training diagnostics: `answerdotai/ModernBERT-large`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [1, 200, 600, 2900, 3100, 3400, 4600, 5800, 6900, 7600]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9367 → 0.5601
- pre-clip gradient norm: median 6.45, max 272
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.972658 | 0.14505 | 0.47663 |
| dev | 180,487 | 0.963371 | 0.16015 | 0.60011 |
| **train − dev** | | +0.009287 | -0.01510 | -0.12347 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7837 | 0.3216 | 0.9554 | 0.0077 | 1.0000 |
| dev | non_toxic | 166,052 | 0.0657 | 0.1847 | 0.0039 | 0.0000 | 0.9397 |
| test | toxic | 14,433 | 0.7833 | 0.3207 | 0.9561 | 0.0077 | 1.0000 |
| test | non_toxic | 166,055 | 0.0649 | 0.1836 | 0.0038 | 0.0000 | 0.9407 |

dev: share of scores < 1e-6: 0.3186%; > 1 − 1e-6: 0.1169%.

test: share of scores < 1e-6: 0.3108%; > 1 − 1e-6: 0.1097%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 2 | 13.73 | 0.0287 |
| final_norm | 1 | 0.09646 | 0.00258 |
| head | 4 | 1.852 | 0.016 |
| layer 00 | 5 | 8.366 | 0.0387 |
| layer 01 | 6 | 8.135 | 0.0318 |
| layer 02 | 6 | 8.096 | 0.032 |
| layer 03 | 6 | 8.09 | 0.0334 |
| layer 04 | 6 | 8.005 | 0.0313 |
| layer 05 | 6 | 8.14 | 0.0314 |
| layer 06 | 6 | 8.185 | 0.0319 |
| layer 07 | 6 | 8.029 | 0.0326 |
| layer 08 | 6 | 8.07 | 0.0321 |
| layer 09 | 6 | 8.049 | 0.0307 |
| layer 10 | 6 | 8.058 | 0.0312 |
| layer 11 | 6 | 7.973 | 0.0318 |
| layer 12 | 6 | 7.952 | 0.0312 |
| layer 13 | 6 | 7.937 | 0.031 |
| layer 14 | 6 | 7.926 | 0.031 |
| layer 15 | 6 | 7.998 | 0.0313 |
| layer 16 | 6 | 7.964 | 0.0321 |
| layer 17 | 6 | 7.919 | 0.0318 |
| layer 18 | 6 | 7.9 | 0.031 |
| layer 19 | 6 | 7.74 | 0.0312 |
| layer 20 | 6 | 7.703 | 0.0305 |
| layer 21 | 6 | 7.724 | 0.0306 |
| layer 22 | 6 | 7.43 | 0.0287 |
| layer 23 | 6 | 7.345 | 0.029 |
| layer 24 | 6 | 7.503 | 0.0281 |
| layer 25 | 6 | 7.569 | 0.0299 |
| layer 26 | 6 | 7.507 | 0.029 |
| layer 27 | 6 | 7.659 | 0.0279 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.11, `classifier.bias` 0.0002482

