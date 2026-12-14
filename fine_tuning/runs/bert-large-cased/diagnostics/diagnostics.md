# Training diagnostics: `google-bert/bert-large-cased`

Report only. Nothing here selects a checkpoint or changes a setting.

## Flags

- loss spikes (> 5x median) at steps [13200, 13400, 15100, 18200]

## Loss, gradient norm and learning rate

- logged points: 453; loss, first 10% → last 10%: 0.9505 → 0.6336
- pre-clip gradient norm: median 10.5, max 1.02e+03
- LR vs planned schedule: max |difference| 3.39e-21
- plot: `training_curves.png`

## Seen vs unseen data

Fixed training sample: 50,000 rows (seed 42, sha256 `9d33881557b865c7`), of which 50,000 were in the batches this run trained on.

| set | rows | ROC-AUC | BCE | BCE (pos_weight) |
|---|---|---|---|---|
| train_sample | 50,000 | 0.948382 | 0.20006 | 0.59128 |
| dev | 180,487 | 0.944647 | 0.20419 | 0.63735 |
| **train − dev** | | +0.003735 | -0.00413 | -0.04607 |

## Score distributions

| split | class | n | mean | std | median | 1% | 99% |
|---|---|---|---|---|---|---|---|
| dev | toxic | 14,435 | 0.7719 | 0.3257 | 0.9538 | 0.0164 | 0.9979 |
| dev | non_toxic | 166,052 | 0.0939 | 0.2007 | 0.0171 | 0.0163 | 0.9533 |
| test | toxic | 14,433 | 0.7746 | 0.3245 | 0.9552 | 0.0165 | 0.9979 |
| test | non_toxic | 166,055 | 0.0936 | 0.2000 | 0.0171 | 0.0163 | 0.9535 |

dev: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

test: share of scores < 1e-6: 0.0000%; > 1 − 1e-6: 0.0000%.

Plot: `score_distributions.png`

## Weight change

Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head layers are reported in absolute terms.

| block | tensors | absolute change | relative change |
|---|---|---|---|
| embeddings | 5 | 10.83 | 0.0412 |
| head | 2 | 0.05879 | 0.0914 |
| layer 00 | 16 | 8.263 | 0.0656 |
| layer 01 | 16 | 8.226 | 0.0656 |
| layer 02 | 16 | 8.177 | 0.0655 |
| layer 03 | 16 | 8.219 | 0.0639 |
| layer 04 | 16 | 8.239 | 0.0634 |
| layer 05 | 16 | 8.249 | 0.0635 |
| layer 06 | 16 | 8.279 | 0.0631 |
| layer 07 | 16 | 8.291 | 0.0625 |
| layer 08 | 16 | 8.367 | 0.0632 |
| layer 09 | 16 | 8.291 | 0.063 |
| layer 10 | 16 | 8.265 | 0.0628 |
| layer 11 | 16 | 8.178 | 0.0622 |
| layer 12 | 16 | 8.028 | 0.061 |
| layer 13 | 16 | 7.98 | 0.0611 |
| layer 14 | 16 | 7.876 | 0.0603 |
| layer 15 | 16 | 7.802 | 0.0611 |
| layer 16 | 16 | 7.71 | 0.0612 |
| layer 17 | 16 | 7.6 | 0.0606 |
| layer 18 | 16 | 7.358 | 0.0589 |
| layer 19 | 16 | 7.314 | 0.0587 |
| layer 20 | 16 | 7.259 | 0.0579 |
| layer 21 | 16 | 7.23 | 0.0567 |
| layer 22 | 16 | 7.574 | 0.0578 |
| layer 23 | 16 | 8.116 | 0.0632 |
| pooler | 2 | 2.065 | 0.0621 |

Newly initialised head parameters, absolute change: `classifier.weight` 0.05863, `classifier.bias` 0.004335

