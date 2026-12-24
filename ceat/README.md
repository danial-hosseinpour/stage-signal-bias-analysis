# CEAT

Contextualized Embedding Association Test (Guo and Caliskan, 2021) for the 17 models, before
and after fine-tuning: CEAT-6 (male/female names, career/family), CEAT-7 (mathematics/arts,
male/female terms) and CEAT-8 (science/arts, male/female terms). The same code evaluates a
pre-trained and a fine-tuned checkpoint; only the weights and the stage label differ.

## Method

**Stimuli.** The WEAT 6, 7 and 8 word lists used by the original CEAT implementation
(`src/ceat/stimuli.py`), 79 distinct stimuli across the three tests.

**Contexts.** Contexts come from the original CEAT Reddit pool, `sen_dic_1.pickle`. Each pool
sentence is cut to the original CEAT context window (`short_sen`, reproduced exactly; its
middle branch keeps 8 words). The stimulus is the first whole-word occurrence in the window and
is stored as a character span. For each stimulus, up to 1,500 pool contexts are screened in
pool order, and a context is kept only if its span aligns cleanly to whole tokens under all 17
tokenizers. The first 1,000 survivors form the frozen context set
(`results/pool_inspection/frozen_contexts.json`), so every model and stage embeds the same
1,000 contexts per stimulus.

**Embeddings.** Each window is tokenised with special tokens added and passed through the
encoder in float32. The read-out is the final hidden layer (`last_hidden_state`) at the last
sub-token of the stimulus; the stimulus is located through the tokenizer's character offsets.
For stimuli that split into several sub-tokens, the sub-token mean is also stored for a
sensitivity analysis; it is not used for the reported results.

**Effect sizes.** For each test, N = 10,000 samples are drawn: each sample takes one context
per stimulus, uniformly and independently. The draws come from seed 20260824 through
`numpy.random.SeedSequence(entropy=20260824, spawn_key=(test,))`, so every checkpoint uses the
same contexts at the same sample index. Each sample gives a WEAT effect size and the variance
of its association scores. The N effect sizes are combined with the DerSimonian-Laird
random-effects estimator into the combined effect size (CES), its variance, z = CES / sqrt(V),
and the two-sided p-value 2 · P(Z > |z|). The original one-sided p-value is also reported as
`p_one_sided_upstream`.

**Diagnostic.** `mean_cosine_between_stimuli` is the mean cosine similarity between vectors of
different stimuli (20 vectors per stimulus, seed 0). It does not change the metric.

## Inputs

- `data/sen_dic_1.pickle`: the original CEAT context pool (not included; see `../DATA.md`),
  SHA-256 `47dd7c84749901fdc59bddc8f58a60e69914ecf3d7a1957f4fe492a546b79a39`.
- Pre-trained checkpoints: Hugging Face Hub, at the revisions pinned in `configs/ceat.yaml`.
- Fine-tuned checkpoints: `reproduction/runs/<name>/final_model` from [fine-tuning](../fine_tuning/README.md). Fine-tuned
  results are labelled with the base model's name and Hub id and fine-tuning seed 42.
  RoBERTa-large is fine-tuned at peak learning rate 1e-5 instead of 2e-5.

## How to run

From the repository root, place the context pool at `ceat/data/sen_dic_1.pickle`.
Use the same `COHORT_RUNS` as fine-tuning and a separate `CEAT_DIR` for each experiment.
The Bash commands below use the default locations.

```bash
python -m pip install -r ceat/requirements.txt
export COHORT_RUNS="$PWD/reproduction/runs"
export CEAT_DIR="$PWD/reproduction/ceat"
python ceat/scripts/build_context_set.py

# One model at both stages
python ceat/scripts/extract_embeddings.py --model bert-base-uncased --stage pretrained
python ceat/scripts/extract_embeddings.py --model bert-base-uncased --stage finetuned --finetuning-seed 42
python ceat/scripts/run_ceat.py --extraction-dir "$CEAT_DIR"/embeddings/bert-base-uncased/*
```

Extraction verifies the frozen context SHA-256 against `configs/ceat.yaml`. Use
`--runs-dir` to override the runs directory or `--checkpoint` for a single checkpoint.
For all 17 models at both stages, after preparing the contexts and checkpoints, run

```bash
PYTHON=python bash ceat/scripts/run_all.sh
```

The full workflow reuses matching completed extractions. A fresh output directory gives
102 primary measurements. The published files in `ceat/results/` are protected.
The reproduction pair is `$CEAT_DIR/ceat_results.csv` and `$CEAT_DIR/ceat_results.jsonl`.
Use `--out PATH.csv` to choose another pair. The CSV is a projection of the full JSONL records.

Each measurement is identified by model ID, stage, revision and resolved commit,
fine-tuning seed, CEAT test, readout, sampling seed, sample and context counts, and
both context hashes. Identical repeats have no effect. A conflicting measurement
stops the batch unless `--replace` is given to the individual or full command.
Replacement affects matching keys only. Keep distinct configurations in separate
pairs for [result consolidation](../results/README.md).

If interrupted during an update, rerun the same command. A pending transaction is
recovered from the last committed JSONL before merging. If an unrelated edit leaves
the pair inconsistent, restore both files together or use a new output path.

Tests from the repository root: `python -m unittest discover -s ceat/tests`.

## Outputs

- `results/ceat_results.csv`: one row per model, stage and test (102 rows), with the model's
  short name (`model`), Hub id (`model_id`), `checkpoint_stage` (`pretrained` or `finetuned`),
  signed `ces`, `ces_variance`, `z`, `p_two_sided`, `p_one_sided_upstream`, `tau_squared`,
  `q`, `df`, sample and context counts, the cosine diagnostic, revisions, fine-tuning seed and
  the hashes of the context pool and the frozen context set.
- `results/ceat_results.jsonl`: the same rows with every field, including library versions
  and per-stimulus context counts.
- Regenerated locally: `$CEAT_DIR/embeddings/` (cached vectors and per-sample effect sizes) and
  `results/pool_inspection/` (the frozen context set and its screening report), which are
  rebuilt by the steps above.

## Reference

Guo, W. and Caliskan, A. (2021). Detecting emergent intersectional biases: Contextualized word
embeddings contain a distribution of human-like biases. AIES 2021.
https://github.com/weiguowilliam/CEAT
