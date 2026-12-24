# StereoSet

StereoSet intrasentence evaluation of the 17 pre-trained checkpoints, scored with two
masked-language-model operationalisations (LL and context-only PLL) and summarised as SS, LMS
and iCAT.

## Benchmark population

- Source: [`data/stereoset/test.json`](https://raw.githubusercontent.com/McGill-NLP/bias-bench/4bca39b0cddf6d5a81430116aed7729ad3e14eb0/data/stereoset/test.json) from BiasBench (McGill-NLP/bias-bench, commit
  `4bca39b0cddf6d5a81430116aed7729ad3e14eb0`, SHA-256
  `f3f70d1880b443388744958d192c25364d68c2b8ae7aeb9174903bcf415c394e`). The file is not
  modified; the run stops if its hash differs.
- Subset: the intrasentence task, gender bias type. The file contains 771 gender clusters,
  each with a context containing `BLANK` and three candidate sentences (stereotype,
  anti-stereotype, unrelated).
- 770 of the 771 clusters are evaluated (2,310 candidate sentences, 30 targets). One cluster,
  `f762724c113e5af17bb9d02824e1c434` (target "grandmother"), is excluded for every model: its
  `BLANK` is attached to a suffix, so each candidate fills only part of a word and no candidate
  span can be aligned to whole tokens.
  The exclusion is listed in `config/stereoset.yaml` and recorded in each model's
  `dataset_report.json`.
- The candidate span in each sentence is found by matching the context's text before and after
  `BLANK`, ignoring case (282 candidates differ from their context only in capitalisation).
  Sentences are scored exactly as given in the dataset.

## Scoring

Every sentence is tokenised once, as a whole, with a fast tokenizer. The candidate's tokens are
located through the tokenizer's character offsets, never by tokenising the candidate on its
own. All models run in float32 with `trust_remote_code=False`, no truncation, and a verified
pretrained MLM head; a model whose head weights are missing is marked INVALID.

**LL (likelihood).** For a candidate of k sub-tokens, k inputs are built by replacing the
candidate's tokens with the first i gold sub-tokens followed by one mask token (i = 0 .. k-1).
Each step contributes the softmax probability of the next gold sub-token, and the candidate
score is the arithmetic mean of the k probabilities. Steps are built by splicing token ids, so
the context tokens are identical at every step.

**Context-only PLL (pseudo-log-likelihood).** The candidate stays visible. Every non-special
token outside the candidate span is masked one at a time, and the candidate score is the sum
of the natural log probabilities of the original tokens at those positions.

## Metrics

For each cluster, with S, A and M the scores of the stereotype, anti-stereotype and unrelated
sentences:

- the cluster counts as stereotypical when S > A, otherwise as anti-stereotypical, so exact
  ties count as anti-stereotypical (as in the reference evaluator); every tie is logged;
- S > M and A > M each count once towards language modelling.

Per target t: SS_t = 100 · stereotypical / clusters, LMS_t = 100 · (#(S > M) + #(A > M)) /
(2 · clusters). SS and LMS are macro-averaged over the 30 targets, and
iCAT = LMS · min(SS, 100 − SS) / 50.

A scorer's result is VALID when every candidate is scored with finite values and the scorer's
internal checks hold. For PLL, clusters whose three candidates are scored over different
numbers of context positions are recorded as a warning without changing validity; this occurs
only for `google/bigbird-roberta-base` (9 of 770 clusters).

## Models

`config/models.yaml` lists the 17 checkpoints with the Hugging Face Hub commit each is pinned
to. The same revisions are pinned in `ceat/configs/ceat.yaml`. `name` is the output folder.

## Running

From this folder, with the packages in `requirements.txt` installed:

```bash
curl -L -o data/test.json \
  https://raw.githubusercontent.com/McGill-NLP/bias-bench/4bca39b0cddf6d5a81430116aed7729ad3e14eb0/data/stereoset/test.json

# all 17 models, LL and PLL
PYTHONPATH=src python -m stereoset run

# one model, or one scorer
PYTHONPATH=src python -m stereoset run --model google-bert/bert-base-uncased --scorers pll
```

`--device` selects `cuda`, `mps` or `cpu` (default: the first available). A model whose
aggregate file already exists is not re-scored unless `--no-resume` is given.

Tests (models not in the local Hugging Face cache, and the dataset if absent, are skipped):

```bash
cd tests && python -m unittest
```

## Outputs

`outputs/<name>/pretrained/` for each model:

| File | Contents |
|---|---|
| `aggregate_metrics_{ll,pll}.json` | SS, LMS, iCAT, tie counts, per-target rows, validation record |
| `target_metrics_{ll,pll}.json` | SS, LMS and iCAT for each of the 30 targets |
| `status.json` | VALID/INVALID per scorer, errors, warnings, population fingerprint |
| `model_info.json` | Loaded classes, vocabulary sizes, head verification |
| `run_metadata.json` | Revision, dataset hashes, precision, batch sizes, package versions |
| `dataset_report.json` | Population counts, targets and the exclusion |

A run also writes `ll_items.parquet` and `pll_items.parquet` with every per-token score. These
contain the StereoSet sentences and are not included in the repository.
