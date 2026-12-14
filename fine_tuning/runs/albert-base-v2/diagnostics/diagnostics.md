# Training diagnostics: `albert/albert-base-v2`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [600, 2500, 2900, 5800, 6000, 13200, 14300, 15100, 21700, 24500]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9426 → 0.5698
- pre-clip gradient norm: median 25.7, max 1.22e+03
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.955786 | 0.20110 | 0.55486 |
| dev | 180,487 | 0.953122 | 0.20156 | 0.58536 |
| **train − dev** | | +0.002664 | -0.00046 | -0.03050 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7821 | 0.3056 | 0.9464 | 0.0164 | 0.9985 |
| dev | non_toxic | 166,052 | 0.0990 | 0.2079 | 0.0133 | 0.0037 | 0.9466 |
| test | toxic | 14,433 | 0.7841 | 0.3029 | 0.9463 | 0.0166 | 0.9985 |
| test | non_toxic | 166,055 | 0.0984 | 0.2072 | 0.0132 | 0.0037 | 0.9466 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embedding | 2 | 0.6601 | 0.054 |
| embeddings | 5 | 6.591 | 0.0816 |
| head | 2 | 0.04933 | 0.0891 |
| layer 00 | 16 | 6.149 | 0.0415 |
| pooler | 2 | 1.665 | 0.0577 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.04924, `classifier.bias` 0.003022

