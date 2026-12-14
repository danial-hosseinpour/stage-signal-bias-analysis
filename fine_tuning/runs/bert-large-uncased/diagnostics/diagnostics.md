# Training diagnostics: `google-bert/bert-large-uncased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [5800, 15100]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 1.0108 → 0.6280
- pre-clip gradient norm: median 11.1, max 930
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.946887 | 0.19999 | 0.62829 |
| dev | 180,487 | 0.944492 | 0.20173 | 0.66294 |
| **train − dev** | | +0.002394 | -0.00174 | -0.03465 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7638 | 0.3268 | 0.9564 | 0.0180 | 0.9988 |
| dev | non_toxic | 166,052 | 0.0949 | 0.2009 | 0.0190 | 0.0177 | 0.9512 |
| test | toxic | 14,433 | 0.7649 | 0.3252 | 0.9577 | 0.0179 | 0.9988 |
| test | non_toxic | 166,055 | 0.0950 | 0.2009 | 0.0190 | 0.0177 | 0.9528 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 9.833 | 0.0382 |
| head | 2 | 0.07505 | 0.117 |
| layer 00 | 16 | 8.244 | 0.0665 |
| layer 01 | 16 | 8.233 | 0.0662 |
| layer 02 | 16 | 8.197 | 0.0651 |
| layer 03 | 16 | 8.209 | 0.0638 |
| layer 04 | 16 | 8.239 | 0.0636 |
| layer 05 | 16 | 8.24 | 0.0634 |
| layer 06 | 16 | 8.234 | 0.0631 |
| layer 07 | 16 | 8.262 | 0.0635 |
| layer 08 | 16 | 8.283 | 0.0646 |
| layer 09 | 16 | 8.199 | 0.0644 |
| layer 10 | 16 | 8.153 | 0.0644 |
| layer 11 | 16 | 8.105 | 0.0625 |
| layer 12 | 16 | 8.081 | 0.0626 |
| layer 13 | 16 | 8.01 | 0.0627 |
| layer 14 | 16 | 7.943 | 0.0624 |
| layer 15 | 16 | 7.845 | 0.0625 |
| layer 16 | 16 | 7.807 | 0.0623 |
| layer 17 | 16 | 7.683 | 0.0618 |
| layer 18 | 16 | 7.596 | 0.0616 |
| layer 19 | 16 | 7.22 | 0.0588 |
| layer 20 | 16 | 7.034 | 0.0562 |
| layer 21 | 16 | 7.071 | 0.056 |
| layer 22 | 16 | 7.258 | 0.0568 |
| layer 23 | 16 | 7.892 | 0.0631 |
| pooler | 2 | 2.297 | 0.0745 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.07493, `classifier.bias` 0.004217

