# Training diagnostics: `google-bert/bert-base-multilingual-cased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 2900, 5800, 11700, 13200, 13400, 15100, 18200, 21700, 24500]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9300 → 0.5884
- pre-clip gradient norm: median 11.5, max 910
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.963732 | 0.19042 | 0.52261 |
| dev | 180,487 | 0.957205 | 0.19667 | 0.59137 |
| **train − dev** | | +0.006527 | -0.00625 | -0.06876 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7970 | 0.3124 | 0.9639 | 0.0081 | 0.9987 |
| dev | non_toxic | 166,052 | 0.0866 | 0.2066 | 0.0048 | 0.0024 | 0.9552 |
| test | toxic | 14,433 | 0.7974 | 0.3122 | 0.9660 | 0.0081 | 0.9987 |
| test | non_toxic | 166,055 | 0.0860 | 0.2062 | 0.0047 | 0.0024 | 0.9570 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 12.67 | 0.0285 |
| head | 2 | 0.06745 | 0.122 |
| layer 00 | 16 | 6.159 | 0.064 |
| layer 01 | 16 | 6.044 | 0.0606 |
| layer 02 | 16 | 6.06 | 0.0608 |
| layer 03 | 16 | 6.117 | 0.0605 |
| layer 04 | 16 | 6.086 | 0.0578 |
| layer 05 | 16 | 6.135 | 0.0569 |
| layer 06 | 16 | 6.094 | 0.0577 |
| layer 07 | 16 | 5.944 | 0.0561 |
| layer 08 | 16 | 5.518 | 0.0524 |
| layer 09 | 16 | 5.228 | 0.0486 |
| layer 10 | 16 | 5.462 | 0.0518 |
| layer 11 | 16 | 5.839 | 0.0564 |
| pooler | 2 | 1.402 | 0.0965 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.06728, `classifier.bias` 0.004774

