# Pinned revisions: re-verification of the 17-model cohort

Generated 2026-10-05T15:33:04.179194+00:00 with transformers 5.2.0, tokenizers 0.22.2, torch 2.10.0, huggingface_hub 1.5.0.

Manifest: `fine_tuning/config/cohort.yaml`. Baseline: `model_compatibility/results/compatibility_results.json` (unpinned verification run of 2026-08-14T15:37:13Z).

**Overall: PASS: every checkpoint matches the verification exactly**

Loading was offline (`HF_HUB_OFFLINE=1`) and pinned by `revision=`, so each object could only come from the cached snapshot of that exact commit.

## Per model

| model | pinned commit | Hub `main` today | fields equal | loaded from pinned snapshot | weights file | weights sha256 (16) |
|---|---|---|---|---|---|---|
| `google-bert/bert-base-uncased` | `86b5e0934494` | same | 52/52 | yes | model.safetensors | `68d45e234eb4a928` |
| `google-bert/bert-base-cased` | `cd5ef92a9fb2` | same | 52/52 | yes | model.safetensors | `1d8bdcee6021e2c2` |
| `google-bert/bert-large-uncased` | `6da4b6a26a18` | same | 52/52 | yes | model.safetensors | `28349a5c57338d0d` |
| `google-bert/bert-large-cased` | `06fa25dc1b6e` | same | 52/52 | yes | model.safetensors | `137eefff71696316` |
| `FacebookAI/roberta-base` | `e2da8e2f811d` | same | 52/52 | yes | model.safetensors | `5bde1d28afb363d0` |
| `FacebookAI/roberta-large` | `722cf37b1afa` | same | 52/52 | yes | model.safetensors | `047c85f0b96269cd` |
| `FacebookAI/xlm-roberta-base` | `e73636d4f797` | same | 52/52 | yes | model.safetensors | `6fd4797bc397c3b8` |
| `albert/albert-base-v2` | `8e2f239c5f8a` | same | 52/52 | yes | model.safetensors | `d24c30ec641e4008` |
| `distilbert/distilbert-base-uncased` | `12040accade4` | same | 52/52 | yes | model.safetensors | `5e3f1108e3cb34ee` |
| `distilbert/distilbert-base-cased` | `6ea81172465e` | same | 52/52 | yes | model.safetensors | `64080c2b1998c3bd` |
| `distilbert/distilroberta-base` | `fb53ab880285` | same | 52/52 | yes | model.safetensors | `2b11ca9cf3d2cbb4` |
| `google-bert/bert-base-multilingual-cased` | `3f076fdb1ab6` | same | 52/52 | yes | model.safetensors | `876f584f15ebf148` |
| `google/electra-base-generator` | `36c33929c404` | same | 52/52 | yes | pytorch_model.bin | `1dc395e7f3bf8495` |
| `microsoft/mpnet-base` | `6996ce1e91bd` | same | 52/52 | yes | model.safetensors | `f8eb85dab52341af` |
| `answerdotai/ModernBERT-base` | `8949b909ec90` | same | 52/52 | yes | model.safetensors | `340ac08b74eef0d7` |
| `answerdotai/ModernBERT-large` | `45bb4654a4d5` | same | 52/52 | yes | model.safetensors | `44510fec5d3a81a1` |
| `google/bigbird-roberta-base` | `5a145f7852cb` | same | 52/52 | yes | pytorch_model.bin | `1d079993d1bb36e3` |

## Differences

None. Every compared field is identical to the verification, and every object was read from its pinned snapshot.

## What was compared

52 fields per model, each required to be exactly equal to `compatibility_results.json`:

- **Tokenizer (34):** class, fast/slow, vocabulary sizes, all special tokens and ids, max length, lower-casing flag and behaviour, vocabulary casing, returned encoding keys, offsets / word_ids support, tokenizer family, the token ids of every edge probe and gender-term probe, truncation at 128.
- **Architecture and config:** AutoModel class, number of layers, hidden size, attention heads.
- **Checkpoint inventory:** weight file type and number of stored parameter names.
- **MLM model:** class, parameter count, missing / unexpected / mismatched keys.
- **Classification model (`num_labels=1`):** class, parameter and trainable-parameter counts, missing / unexpected / mismatched keys.

Not re-run: fill-mask, PLL, gradient and hardware probes. They are functions of the same bytes and code, which the checks above establish are unchanged.

## Recorded as the new baseline

`pinned_revisions.json` also stores, per model, the commit each object resolved to, the sha256 of config, tokenizer and weight files, and the full config diff. A later re-check can compare against these byte-level hashes directly.
