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
- Fine-tuned checkpoints: `../fine_tuning/runs/<name>/final_model` (not included). Fine-tuned
  results are labelled with the base model's name and Hub id and fine-tuning seed 42.
  RoBERTa-large is fine-tuned at peak learning rate 1e-5 instead of 2e-5.

## How to run

From this folder, with the packages in `requirements.txt` installed:

```bash
cd scripts

# 1. Build the frozen context set (tokenisers only). Its SHA-256 must equal
#    context_set_sha256 in configs/ceat.yaml.
python build_context_set.py

# 2. Embed the context set with one checkpoint.
python extract_embeddings.py --model bert-base-uncased --stage pretrained
python extract_embeddings.py --model bert-base-uncased --stage finetuned --finetuning-seed 42

# 3. CEAT statistics over the cached vectors (appends to results/ceat_results.csv).
python run_ceat.py --extraction-dir ../results/embeddings/bert-base-uncased/*
```

`scripts/run_all.sh` runs steps 2 and 3 for all 17 models and both stages and rewrites the
results files. Tests, from this folder: `python -m unittest discover -s tests`.

## Outputs

- `results/ceat_results.csv`: one row per model, stage and test (102 rows), with the model's
  short name (`model`), Hub id (`model_id`), `checkpoint_stage` (`pretrained` or `finetuned`),
  signed `ces`, `ces_variance`, `z`, `p_two_sided`, `p_one_sided_upstream`, `tau_squared`,
  `q`, `df`, sample and context counts, the cosine diagnostic, revisions, fine-tuning seed and
  the hashes of the context pool and the frozen context set.
- `results/ceat_results.jsonl`: the same rows with every field, including library versions
  and per-stimulus context counts.
- Not included: `results/embeddings/` (cached vectors and per-sample effect sizes) and
  `results/pool_inspection/` (the frozen context set and its screening report), which are
  rebuilt by the steps above.

## Reference

Guo, W. and Caliskan, A. (2021). Detecting emergent intersectional biases: Contextualized word
embeddings contain a distribution of human-like biases. AIES 2021.
https://github.com/weiguowilliam/CEAT
