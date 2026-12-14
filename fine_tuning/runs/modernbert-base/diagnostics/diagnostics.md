# Training diagnostics: `answerdotai/ModernBERT-base`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 900, 2500, 2900, 3400, 4600, 4700, 5800, 9500]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9237 → 0.5192
- pre-clip gradient norm: median 5.86, max 302
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.973399 | 0.14908 | 0.44454 |
| dev | 180,487 | 0.964905 | 0.16208 | 0.54674 |
| **train − dev** | | +0.008494 | -0.01300 | -0.10220 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7900 | 0.3077 | 0.9587 | 0.0128 | 1.0000 |
| dev | non_toxic | 166,052 | 0.0728 | 0.1865 | 0.0039 | 0.0000 | 0.9422 |
| test | toxic | 14,433 | 0.7901 | 0.3059 | 0.9592 | 0.0133 | 1.0000 |
| test | non_toxic | 166,055 | 0.0722 | 0.1859 | 0.0038 | 0.0000 | 0.9435 |

dev: share of scores < 1e-6: 0.2798%; > 1 − 1e-6: 0.0781%.

test: share of scores < 1e-6: 0.2615%; > 1 − 1e-6: 0.0820%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 2 | 13.49 | 0.0235 |
| final_norm | 1 | 0.07181 | 0.00173 |
| head | 4 | 1.391 | 0.0126 |
| layer 00 | 5 | 5.475 | 0.028 |
| layer 01 | 6 | 5.43 | 0.0227 |
| layer 02 | 6 | 5.378 | 0.0223 |
| layer 03 | 6 | 5.32 | 0.0224 |
| layer 04 | 6 | 5.408 | 0.0222 |
| layer 05 | 6 | 5.424 | 0.0223 |
| layer 06 | 6 | 5.403 | 0.0223 |
| layer 07 | 6 | 5.471 | 0.0219 |
| layer 08 | 6 | 5.46 | 0.022 |
| layer 09 | 6 | 5.326 | 0.022 |
| layer 10 | 6 | 5.413 | 0.0223 |
| layer 11 | 6 | 5.424 | 0.0223 |
| layer 12 | 6 | 5.376 | 0.0226 |
| layer 13 | 6 | 5.438 | 0.0229 |
| layer 14 | 6 | 5.367 | 0.0223 |
| layer 15 | 6 | 5.273 | 0.0225 |
| layer 16 | 6 | 5.118 | 0.021 |
| layer 17 | 6 | 4.983 | 0.0203 |
| layer 18 | 6 | 5.018 | 0.0201 |
| layer 19 | 6 | 5.011 | 0.0201 |
| layer 20 | 6 | 5.047 | 0.0202 |
| layer 21 | 6 | 5.182 | 0.0203 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.06218, `classifier.bias` 0.0003265

