# Training diagnostics: `distilbert/distilbert-base-cased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 600, 900, 2500, 2900, 5800, 7400, 9500, 11700, 13200]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9481 → 0.5457
- pre-clip gradient norm: median 9.31, max 98
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.969194 | 0.16827 | 0.47930 |
| dev | 180,487 | 0.961396 | 0.17937 | 0.56995 |
| **train − dev** | | +0.007798 | -0.01109 | -0.09065 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7916 | 0.3120 | 0.9667 | 0.0088 | 0.9997 |
| dev | non_toxic | 166,052 | 0.0789 | 0.1949 | 0.0031 | 0.0005 | 0.9571 |
| test | toxic | 14,433 | 0.7922 | 0.3101 | 0.9677 | 0.0090 | 0.9997 |
| test | non_toxic | 166,055 | 0.0786 | 0.1948 | 0.0031 | 0.0005 | 0.9578 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 4 | 14.86 | 0.0606 |
| head | 4 | 1.721 | 0.112 |
| layer 00 | 16 | 6.387 | 0.0619 |
| layer 01 | 16 | 6.197 | 0.0551 |
| layer 02 | 16 | 6.147 | 0.0535 |
| layer 03 | 16 | 6.09 | 0.0532 |
| layer 04 | 16 | 5.962 | 0.0531 |
| layer 05 | 16 | 5.272 | 0.047 |

Newly initialised head parameters, absolute change: `pre_classifier.weight` 1.72, `pre_classifier.bias` 0.04568, `classifier.weight` 0.06236, `classifier.bias` 0.0006993

