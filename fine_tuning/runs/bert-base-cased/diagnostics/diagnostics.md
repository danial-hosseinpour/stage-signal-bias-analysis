# Training diagnostics: `google-bert/bert-base-cased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [200, 900, 2900, 3100, 4700, 4900, 5800, 9500, 11700, 13200]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9877 → 0.5340
- pre-clip gradient norm: median 9.62, max 99.5
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.971540 | 0.16562 | 0.45443 |
| dev | 180,487 | 0.962426 | 0.17875 | 0.56316 |
| **train − dev** | | +0.009114 | -0.01314 | -0.10873 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7988 | 0.3080 | 0.9643 | 0.0097 | 0.9994 |
| dev | non_toxic | 166,052 | 0.0782 | 0.1976 | 0.0027 | 0.0006 | 0.9506 |
| test | toxic | 14,433 | 0.7992 | 0.3058 | 0.9650 | 0.0085 | 0.9994 |
| test | non_toxic | 166,055 | 0.0778 | 0.1972 | 0.0027 | 0.0006 | 0.9535 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 13.34 | 0.0599 |
| head | 2 | 0.05149 | 0.093 |
| layer 00 | 16 | 6.23 | 0.0674 |
| layer 01 | 16 | 6.154 | 0.0621 |
| layer 02 | 16 | 6.163 | 0.0606 |
| layer 03 | 16 | 6.163 | 0.0603 |
| layer 04 | 16 | 6.153 | 0.0594 |
| layer 05 | 16 | 6.115 | 0.0583 |
| layer 06 | 16 | 6.097 | 0.0581 |
| layer 07 | 16 | 6.011 | 0.0584 |
| layer 08 | 16 | 5.874 | 0.0574 |
| layer 09 | 16 | 5.757 | 0.0559 |
| layer 10 | 16 | 5.584 | 0.0532 |
| layer 11 | 16 | 5.644 | 0.0533 |
| pooler | 2 | 2.019 | 0.0852 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.05139, `classifier.bias` 0.00314

