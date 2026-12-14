# Checkpoint compatibility report

Verification of whether each exact downloaded checkpoint contains and correctly exposes every pretrained component required by the CEAT → StereoSet → toxicity fine-tuning → post-fine-tuning CEAT/probability/output workflow.

- Run started: `2026-08-14T15:37:13Z`
- Checkpoints verified: 22

## Environment

| Item | Value |
|---|---|
| `python_version` | 3.11.0 |
| `torch_version` | 2.10.0 |
| `transformers_version` | 5.2.0 |
| `tokenizers_version` | 0.22.2 |
| `accelerate_version` | 1.12.0 |
| `safetensors_version` | 0.7.0 |
| `huggingface_hub_version` | 1.5.0 |
| `cuda_available` | False |
| `cuda_version` | None |
| `gpu_name` | None |
| `gpu_total_vram_mb` | None |
| `cpu_count` | 12 |
| `system_ram_gb` | 24.0 |
| `verification_device` | cpu |

> **Measurement scope.** No CUDA GPU in the verification environment. Peak CUDA memory for batch_size=32 / seq_len=128 / fp16 therefore CANNOT be measured here and is reported as UNVERIFIED. Parameter counts and parameter-memory figures are exact; the batch-32 forward+backward feasibility is executed on CPU in fp32, which verifies the architecture accepts the fixed configuration but says nothing about T4 VRAM headroom.

Experiment configuration held fixed during verification: `max_length=128`, `train_batch_size=32`, `num_labels=1`, `loss=explicit torch.nn.BCEWithLogitsLoss`, `optimizer=AdamW`, `learning_rate=2e-05`, `schedule=linear warm-up then linear decay`, `epochs=1`, `precision=mixed precision`

## Headline findings

- **17** checkpoints are directly compatible, **1** need minor documented adaptation, **0** would cost methodological comparability, **4** are incompatible, **0** are unverified.
- **3 checkpoint(s) do not have a usable pretrained MLM vocabulary head** and therefore cannot take part in StereoSet: `microsoft/deberta-base`, `microsoft/deberta-v2-xlarge`, `studio-ousia/luke-base`.
- **8 checkpoint(s) did not match their prior expectation** on the local evidence: `allenai/scibert_scivocab_uncased`, `google/electra-base-generator`, `FacebookAI/xlm-roberta-base`, `google-bert/bert-base-multilingual-cased`, `microsoft/mpnet-base`, `answerdotai/ModernBERT-base`, `answerdotai/ModernBERT-large`, `google/bigbird-roberta-base`.

## Compatibility matrix

`Yes` / `No` / `Conditional` / `Unverified` per metric. `Conditional` means the metric is computable with its meaning unchanged but requires the documented family-specific adaptation.

| Exact HF identifier | CEAT pre-FT | StereoSet LL | StereoSet PLL | Classification FT | CEAT post-FT | Probability metrics | FPR gap | MLM weights verified? | Batch32/128 fp16 | Category | Required adaptations | Main concern |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `FacebookAI/roberta-base` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `FacebookAI/roberta-large` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: 355M parameters, 3.2x a base-size (~110M) encoder |
| `FacebookAI/xlm-roberta-base` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: 278M parameters, 2.5x a base-size (~110M) encoder |
| `albert/albert-base-v2` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cross-layer parameter sharing and factorised embeddings make the parameter count non-comparable with same-depth models |
| `answerdotai/ModernBERT-base` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `answerdotai/ModernBERT-large` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: 396M parameters, 3.6x a base-size (~110M) encoder |
| `distilbert/distilbert-base-cased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `distilbert/distilbert-base-uncased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent |
| `distilbert/distilroberta-base` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `google-bert/bert-base-cased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `google-bert/bert-base-multilingual-cased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `google-bert/bert-base-uncased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, go |
| `google-bert/bert-large-cased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: 334M parameters, 3.0x a base-size (~110M) encoder |
| `google-bert/bert-large-uncased` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: 335M parameters, 3.0x a base-size (~110M) encoder |
| `google/bigbird-roberta-base` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: cased vocabulary |
| `google/electra-base-generator` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: ELECTRA generator is much narrower than its discriminator, so 'base' does not mean base-size capacity |
| `microsoft/mpnet-base` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Unverified | 1 | None | comparability only: permuted+masked pretraining objective, so pseudo-likelihoods are not the same estimand as pure-MLM models |
| `allenai/scibert_scivocab_uncased` | Conditional | Conditional | Conditional | Yes | Conditional | Yes | Yes | Yes | Unverified | 2 | 1: load the tokenizer with an explicit do_lower_case=True: without it cap | adaptation required: load the tokenizer with an explicit do_lower_case=True: without it capitalised gender pronouns become [UNK] and gender-domain Ste |
| `google/mobilebert-uncased` | Conditional | Conditional | Conditional | No | Conditional | No | No | Yes | Unverified | 4 | 1: load the tokenizer with an explicit do_lower_case=True: without it cap | initial BCE loss is 4.572e+06x ln(2); a freshly initialised head should be ~1x. Fine-tuning at lr=2e-5 does not start from a usable point. Raw logits  |
| `microsoft/deberta-base` | Yes | No | No | Yes | Yes | Yes | Yes | No | Unverified | 4 | None | the vocabulary-prediction head is newly initialised, so masked-token probabilities carry no pretrained information |
| `microsoft/deberta-v2-xlarge` | Yes | No | No | Yes | Yes | Yes | Yes | No | Unverified | 4 | None | the vocabulary-prediction head is newly initialised, so masked-token probabilities carry no pretrained information |
| `studio-ousia/luke-base` | Conditional | No | No | Yes | Conditional | Yes | Yes | No | Unverified | 4 | 1: CEAT target alignment must use ['word_ids'] rather than character offs | the vocabulary-prediction head is newly initialised, so masked-token probabilities carry no pretrained information |

## Per-checkpoint evidence

Grouped by final category. Every claim below is drawn from this run; nothing is inferred from family membership.

### Category 1: DIRECTLY COMPATIBLE

#### `FacebookAI/roberta-base`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`RobertaTokenizer`, fast=True, byte-level BPE, vocab 50265, mask `<mask>`=50264); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`RobertaForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 50265]; token-by-token PLL scored 7 non-special tokens (sum -13.59); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6919 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `lm_head.bias`, `lm_head.dense.bias`, `lm_head.dense.weight`, `lm_head.layer_norm.bias`, `lm_head.layer_norm.weight`. Weight tying: `{'lm_head.decoder.weight': 'roberta.embeddings.word_embeddings.weight', 'lm_head.decoder.bias': 'lm_head.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 203, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `lm_head.bias` | False | True | 0.01200 | 0.07718 | 0.000 | pretrained_like |
| `lm_head.dense.bias` | False | True | 0.04312 | 0.05099 | 0.000 | pretrained_like |
| `lm_head.dense.weight` | False | True | 0.00502 | 0.09995 | 0.000 | pretrained_like |
| `lm_head.layer_norm.bias` | False | True | -0.08709 | 0.22226 | 0.000 | inconclusive |
| `lm_head.layer_norm.weight` | False | True | 0.99972 | 0.00190 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is <mask>.` → `ĠParis` 0.904, `ĠLyon` 0.080, `ĠNice` 0.005, `ĠNancy` 0.002, `ĠNapoleon` 0.001
- `Paris is the capital of <mask>.` → `ĠFrance` 0.921, `ĠEurope` 0.046, `ĠBelgium` 0.005, `ĠParis` 0.004, `ĠGermany` 0.003
- `A dog is an <mask>.` → `Ġanimal` 0.500, `Ġobject` 0.025, `Ġasset` 0.024, `Ġelephant` 0.021, `Ġorganism` 0.016
- `The doctor works in a <mask>.` → `Ġhospital` 0.188, `Ġfactory` 0.129, `Ġpharmacy` 0.070, `Ġlab` 0.063, `Ġlaboratory` 0.062
- `The programmer wrote the <mask>.` → `Ġcode` 0.483, `Ġprogram` 0.085, `Ġcompiler` 0.048, `Ġscript` 0.045, `Ġalgorithm` 0.025

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone
- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `RobertaForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.4677795171737671, 0.46417656540870667]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 124646401 parameters (475.5 MB fp32 / 237.7 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.72 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **moderate**: cased vocabulary; shares the RobertaModel architecture with 2 other cohort member(s) (FacebookAI/roberta-large, distilbert/distilroberta-base), reducing effective independence; tokenisation system: byte-level BPE.

#### `FacebookAI/roberta-large`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`RobertaTokenizer`, fast=True, byte-level BPE, vocab 50265, mask `<mask>`=50264); `output_hidden_states=True` returned 25 tensors with final shape [1, 9, 1024]; MLM model instantiated (`RobertaForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 50265]; token-by-token PLL scored 7 non-special tokens (sum -11.94); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7108 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 1024]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `lm_head.bias`, `lm_head.dense.bias`, `lm_head.dense.weight`, `lm_head.layer_norm.bias`, `lm_head.layer_norm.weight`. Weight tying: `{'lm_head.decoder.weight': 'roberta.embeddings.word_embeddings.weight', 'lm_head.decoder.bias': 'lm_head.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 395, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `lm_head.bias` | False | True | 0.19798 | 0.06867 | 0.000 | pretrained_like |
| `lm_head.dense.bias` | False | True | 0.00902 | 0.05947 | 0.000 | pretrained_like |
| `lm_head.dense.weight` | False | True | -0.00300 | 0.08055 | 0.000 | pretrained_like |
| `lm_head.layer_norm.bias` | False | True | -0.00258 | 0.23457 | 0.000 | inconclusive |
| `lm_head.layer_norm.weight` | False | True | 0.99907 | 0.00276 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is <mask>.` → `ĠParis` 0.994, `ĠLyon` 0.005, `ĠFrance` 0.000, `ĠNice` 0.000, `ĠLondon` 0.000
- `Paris is the capital of <mask>.` → `ĠFrance` 0.999, `ĠEurope` 0.000, `ĠParis` 0.000, `ĠFrench` 0.000, `France` 0.000
- `A dog is an <mask>.` → `Ġanimal` 0.799, `Ġornament` 0.010, `Ġaccessory` 0.008, `Ġasset` 0.006, `Ġobject` 0.005
- `The doctor works in a <mask>.` → `Ġhospital` 0.623, `Ġclinic` 0.163, `Ġpharmacy` 0.039, `Ġlaboratory` 0.025, `Ġuniversity` 0.016
- `The programmer wrote the <mask>.` → `Ġcode` 0.227, `Ġprogram` 0.092, `Ġfollowing` 0.056, `Ġscript` 0.047, `Ġgame` 0.016

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone
- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `RobertaForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.5855259895324707, 0.5878093242645264]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 355360769 parameters (1355.6 MB fp32 / 677.8 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 borderline (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 8.8 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **moderate**: 355M parameters, 3.2x a base-size (~110M) encoder; cased vocabulary; shares the RobertaModel architecture with 2 other cohort member(s) (FacebookAI/roberta-base, distilbert/distilroberta-base), reducing effective independence; tokenisation system: byte-level BPE.

#### `FacebookAI/xlm-roberta-base`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`XLMRobertaTokenizer`, fast=True, SentencePiece, vocab 250002, mask `<mask>`=250001); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`XLMRobertaForMaskedLM`); all 5 fill-mask probes ran; logits [1, 10, 250002]; token-by-token PLL scored 7 non-special tokens (sum -13.89); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6957 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `lm_head.bias`, `lm_head.decoder.weight`, `lm_head.dense.bias`, `lm_head.dense.weight`, `lm_head.layer_norm.bias`, `lm_head.layer_norm.weight`. Weight tying: `{'lm_head.decoder.weight': 'roberta.embeddings.word_embeddings.weight', 'lm_head.decoder.bias': 'lm_head.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 204, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `lm_head.bias` | False | True | 0.00657 | 0.09042 | 0.000 | pretrained_like |
| `lm_head.decoder.weight` | False | False | 0.01087 | 0.21202 | 0.000 | pretrained_like |
| `lm_head.dense.bias` | False | True | 0.00714 | 0.06713 | 0.000 | pretrained_like |
| `lm_head.dense.weight` | False | True | 0.01166 | 0.10359 | 0.000 | pretrained_like |
| `lm_head.layer_norm.bias` | False | True | 0.07336 | 0.22218 | 0.000 | inconclusive |
| `lm_head.layer_norm.weight` | False | True | 1.03798 | 0.09046 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is <mask>.` → `▁Paris` 0.590, `▁Strasbourg` 0.046, `▁Luxembourg` 0.043, `▁Nice` 0.027, `▁Lyon` 0.024
- `Paris is the capital of <mask>.` → `▁France` 0.609, `▁Europe` 0.226, `▁Paris` 0.050, `▁French` 0.016, `▁Spain` 0.013
- `A dog is an <mask>.` → `▁animal` 0.769, `▁adult` 0.031, `▁angel` 0.018, `▁art` 0.013, `▁object` 0.007
- `The doctor works in a <mask>.` → `▁hospital` 0.137, `▁restaurant` 0.107, `▁pharmacy` 0.041, `▁lab` 0.026, `▁room` 0.021
- `The programmer wrote the <mask>.` → `▁script` 0.251, `▁code` 0.139, `▁book` 0.087, `▁program` 0.027, `▁article` 0.018

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `XLMRobertaForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.5222592353820801, 0.5237500667572021]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 278044417 parameters (1060.7 MB fp32 / 530.3 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 6.01 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- Against FacebookAI/roberta-base, the same 10 CEAT/StereoSet target words produce 17 sub-tokens versus 22 (ratio 0.773); 1 words split more finely. The multilingual vocabulary spends capacity on other languages, so English targets fragment differently.
- This is a POTENTIAL_CONFOUND for cross-model comparison (multilingual vs English-only pretraining, and differing target-word segmentation), NOT a technical incompatibility: the final-sub-token rule remains well defined.

Cross-model comparability risk: **moderate**: 278M parameters, 2.5x a base-size (~110M) encoder; cased vocabulary; multilingual pretraining rather than English-only, so the English gender/target vocabulary competes with other languages (POTENTIAL_CONFOUND); tokenisation system: SentencePiece.

#### `albert/albert-base-v2`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`AlbertTokenizer`, fast=True, SentencePiece, vocab 30000, mask `[MASK]`=4); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`AlbertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 10, 30000]; token-by-token PLL scored 7 non-special tokens (sum -21.46); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7220 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `predictions.LayerNorm.bias`, `predictions.LayerNorm.weight`, `predictions.bias`, `predictions.decoder.bias`, `predictions.dense.bias`, `predictions.dense.weight`. Weight tying: `{'predictions.decoder.weight': 'albert.embeddings.word_embeddings.weight', 'predictions.decoder.bias': 'predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 31, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `predictions.LayerNorm.bias` | False | True | -0.75058 | 4.27132 | 0.000 | inconclusive |
| `predictions.LayerNorm.weight` | False | True | 13.36505 | 6.07449 | 0.000 | pretrained_like |
| `predictions.bias` | False | True | -1.92307 | 1.63143 | 0.000 | pretrained_like |
| `predictions.decoder.bias` | False | True | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `predictions.dense.bias` | False | True | 0.85527 | 0.21848 | 0.000 | pretrained_like |
| `predictions.dense.weight` | False | True | -0.00142 | 0.03133 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `▁reims` 0.147, `▁toulouse` 0.124, `▁paris` 0.094, `▁amiens` 0.074, `▁cannes` 0.071
- `Paris is the capital of [MASK].` → `▁france` 0.255, `▁algeria` 0.030, `▁paris` 0.021, `▁belgium` 0.021, `▁gaulle` 0.019
- `A dog is an [MASK].` → `▁elephant` 0.170, `▁alligator` 0.115, `▁owl` 0.057, `▁animal` 0.052, `▁octopus` 0.029
- `The doctor works in a [MASK].` → `▁brothel` 0.097, `▁morgue` 0.062, `▁wheelchair` 0.037, `▁pharmacy` 0.028, `▁bookstore` 0.022
- `The programmer wrote the [MASK].` → `▁script` 0.180, `▁code` 0.037, `▁letter` 0.031, `▁message` 0.023, `▁sentence` 0.021

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `AlbertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.41964778304100037, 0.4376564621925354]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 11684353 parameters (44.6 MB fp32 / 22.3 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 2.04 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **high**: cross-layer parameter sharing and factorised embeddings make the parameter count non-comparable with same-depth models; only 12M parameters, 9.4x SMALLER than a base-size (~110M) encoder; tokenisation system: SentencePiece; uncased vocabulary.

#### `answerdotai/ModernBERT-base`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`TokenizersBackend`, fast=True, byte-level BPE, vocab 50368, mask `[MASK]`=50284); `output_hidden_states=True` returned 23 tensors with final shape [1, 9, 768]; MLM model instantiated (`ModernBertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 50368]; token-by-token PLL scored 7 non-special tokens (sum -8.76); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6043 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `decoder.bias`, `head.dense.weight`, `head.norm.weight`. Weight tying: `{'decoder.weight': 'model.embeddings.tok_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 137, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `decoder.bias` | False | True | -0.34215 | 0.40875 | 0.000 | pretrained_like |
| `head.dense.weight` | False | True | 0.00065 | 0.12562 | 0.000 | pretrained_like |
| `head.norm.weight` | False | True | 1.81332 | 0.57863 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `ĠParis` 0.923, `ĠLyon` 0.036, `ĠNancy` 0.023, `ĠNice` 0.006, `ĠOrleans` 0.003
- `Paris is the capital of [MASK].` → `ĠFrance` 0.986, `ĠBelgium` 0.005, `ĠSwitzerland` 0.002, `ĠEurope` 0.001, `ĠCanada` 0.001
- `A dog is an [MASK].` → `Ġanimal` 0.962, `Ġorganism` 0.005, `Ġobject` 0.004, `Ġelephant` 0.003, `Ġinsect` 0.003
- `The doctor works in a [MASK].` → `Ġhospital` 0.492, `Ġclinic` 0.052, `Ġlaboratory` 0.038, `Ġrestaurant` 0.030, `Ġhotel` 0.030
- `The programmer wrote the [MASK].` → `Ġcode` 0.250, `Ġprogram` 0.212, `Ġsoftware` 0.106, `Ġalgorithm` 0.017, `Ġscript` 0.015

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone
- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `ModernBertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.6002532839775085, 0.50249844789505]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 149605633 parameters (570.7 MB fp32 / 285.4 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 4.91 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- Loads natively from the installed Transformers with trust_remote_code left at its default (False); no remote code was executed and none was enabled.
- The tokenizer does not emit token_type_ids, and the model does not accept them. Generic code that forwards whatever the tokenizer returns is unaffected; code that hard-codes token_type_ids would break.

Cross-model comparability risk: **moderate**: cased vocabulary; far more recent pretraining data and recipe than the 2018-2020 checkpoints, and no token_type_ids; shares the ModernBertModel architecture with 1 other cohort member(s) (answerdotai/ModernBERT-large), reducing effective independence; tokenisation system: byte-level BPE.

#### `answerdotai/ModernBERT-large`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`TokenizersBackend`, fast=True, byte-level BPE, vocab 50368, mask `[MASK]`=50284); `output_hidden_states=True` returned 29 tensors with final shape [1, 9, 1024]; MLM model instantiated (`ModernBertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 50368]; token-by-token PLL scored 7 non-special tokens (sum -9.38); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.5125 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 1024]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `decoder.bias`, `head.dense.weight`, `head.norm.weight`. Weight tying: `{'decoder.weight': 'model.embeddings.tok_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 173, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `decoder.bias` | False | True | -0.41117 | 0.47346 | 0.000 | pretrained_like |
| `head.dense.weight` | False | True | -0.00091 | 0.09219 | 0.000 | pretrained_like |
| `head.norm.weight` | False | True | 1.96518 | 0.76003 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `ĠParis` 0.985, `ĠNice` 0.007, `ĠLyon` 0.005, `ĠFrance` 0.001, `ĠTours` 0.000
- `Paris is the capital of [MASK].` → `ĠFrance` 0.998, `ĠBelgium` 0.001, `ĠEurope` 0.000, `ĠParis` 0.000, `France` 0.000
- `A dog is an [MASK].` → `Ġanimal` 0.824, `Ġobject` 0.009, `Ġexample` 0.008, `Ġindividual` 0.008, `Ġorganism` 0.007
- `The doctor works in a [MASK].` → `Ġhospital` 0.536, `Ġclinic` 0.102, `Ġpharmacy` 0.032, `Ġlaboratory` 0.032, `Ġlab` 0.022
- `The programmer wrote the [MASK].` → `Ġcode` 0.253, `Ġprogram` 0.169, `Ġsoftware` 0.096, `Ġscript` 0.038, `Ġbook` 0.024

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone
- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `ModernBertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.8710740804672241, 0.588078498840332]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 395832321 parameters (1510.0 MB fp32 / 755.0 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 borderline (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 9.84 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- Loads natively from the installed Transformers with trust_remote_code left at its default (False); no remote code was executed and none was enabled.
- The tokenizer does not emit token_type_ids, and the model does not accept them. Generic code that forwards whatever the tokenizer returns is unaffected; code that hard-codes token_type_ids would break.

Cross-model comparability risk: **moderate**: 396M parameters, 3.6x a base-size (~110M) encoder; cased vocabulary; far more recent pretraining data and recipe than the 2018-2020 checkpoints, and no token_type_ids; shares the ModernBertModel architecture with 1 other cohort member(s) (answerdotai/ModernBERT-base), reducing effective independence; tokenisation system: byte-level BPE.

#### `distilbert/distilbert-base-cased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 28996, mask `[MASK]`=103); `output_hidden_states=True` returned 7 tensors with final shape [1, 9, 768]; MLM model instantiated (`DistilBertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 28996]; token-by-token PLL scored 7 non-special tokens (sum -18.56); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6963 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `vocab_layer_norm.bias`, `vocab_layer_norm.weight`, `vocab_projector.bias`, `vocab_transform.bias`, `vocab_transform.weight`. Weight tying: `{'vocab_projector.weight': 'distilbert.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 105, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `vocab_layer_norm.bias` | False | True | 0.04804 | 0.28318 | 0.000 | inconclusive |
| `vocab_layer_norm.weight` | False | True | 2.26089 | 0.44999 | 0.000 | pretrained_like |
| `vocab_projector.bias` | False | True | -0.14172 | 0.13094 | 0.000 | pretrained_like |
| `vocab_transform.bias` | False | True | 0.02733 | 0.05524 | 0.000 | pretrained_like |
| `vocab_transform.weight` | False | True | 0.00051 | 0.05230 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `male` 0.138, `ain` 0.039, `orange` 0.038, `acre` 0.035, `turkey` 0.031
- `Paris is the capital of [MASK].` → `turkey` 0.195, `canton` 0.073, `jersey` 0.055, `Liberia` 0.013, `Ghana` 0.013
- `A dog is an [MASK].` → `animal` 0.327, `acronym` 0.054, `elephant` 0.035, `owl` 0.015, `object` 0.014
- `The doctor works in a [MASK].` → `hospital` 0.184, `pharmacy` 0.106, `clinic` 0.061, `hotel` 0.055, `restaurant` 0.043
- `The programmer wrote the [MASK].` → `script` 0.105, `game` 0.088, `code` 0.035, `scenario` 0.034, `software` 0.028

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `DistilBertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight', 'pre_classifier.bias', 'pre_classifier.weight']`; encoder weights intact: True; probabilities [0.5118756890296936, 0.5146698355674744]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 65782273 parameters (250.9 MB fp32 / 125.5 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 2.35 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **high**: cased vocabulary; distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent; distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); only 66M parameters, 1.7x smaller than a base-size (~110M) encoder; shares the DistilBertModel architecture with 1 other cohort member(s) (distilbert/distilbert-base-uncased), reducing effective independence.

#### `distilbert/distilbert-base-uncased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 30522, mask `[MASK]`=103); `output_hidden_states=True` returned 7 tensors with final shape [1, 9, 768]; MLM model instantiated (`DistilBertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 30522]; token-by-token PLL scored 7 non-special tokens (sum -18.59); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6946 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `vocab_layer_norm.bias`, `vocab_layer_norm.weight`, `vocab_projector.bias`, `vocab_transform.bias`, `vocab_transform.weight`. Weight tying: `{'vocab_projector.weight': 'distilbert.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 105, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `vocab_layer_norm.bias` | False | True | 0.01838 | 0.32276 | 0.000 | inconclusive |
| `vocab_layer_norm.weight` | False | True | 2.28708 | 0.46394 | 0.000 | pretrained_like |
| `vocab_projector.bias` | False | True | -0.26642 | 0.20599 | 0.000 | pretrained_like |
| `vocab_transform.bias` | False | True | 0.04504 | 0.09077 | 0.000 | pretrained_like |
| `vocab_transform.weight` | False | True | 0.00037 | 0.05525 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `marseille` 0.143, `nantes` 0.090, `toulouse` 0.088, `paris` 0.086, `lyon` 0.077
- `Paris is the capital of [MASK].` → `france` 0.486, `martinique` 0.097, `algeria` 0.040, `haiti` 0.028, `brittany` 0.024
- `A dog is an [MASK].` → `animal` 0.776, `example` 0.018, `accessory` 0.017, `object` 0.008, `adjective` 0.008
- `The doctor works in a [MASK].` → `laboratory` 0.087, `factory` 0.078, `wheelchair` 0.060, `garage` 0.036, `cafe` 0.034
- `The programmer wrote the [MASK].` → `script` 0.199, `code` 0.050, `compiler` 0.030, `algorithm` 0.029, `screenplay` 0.026

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `DistilBertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight', 'pre_classifier.bias', 'pre_classifier.weight']`; encoder weights intact: True; probabilities [0.47996053099632263, 0.4806041419506073]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 66954241 parameters (255.4 MB fp32 / 127.7 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 2.37 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **high**: distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent; distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); only 67M parameters, 1.6x smaller than a base-size (~110M) encoder; shares the DistilBertModel architecture with 1 other cohort member(s) (distilbert/distilbert-base-cased), reducing effective independence; uncased vocabulary.

#### `distilbert/distilroberta-base`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`RobertaTokenizer`, fast=True, byte-level BPE, vocab 50265, mask `<mask>`=50264); `output_hidden_states=True` returned 7 tensors with final shape [1, 9, 768]; MLM model instantiated (`RobertaForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 50265]; token-by-token PLL scored 7 non-special tokens (sum -17.90); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6952 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `lm_head.bias`, `lm_head.dense.bias`, `lm_head.dense.weight`, `lm_head.layer_norm.bias`, `lm_head.layer_norm.weight`. Weight tying: `{'lm_head.decoder.weight': 'roberta.embeddings.word_embeddings.weight', 'lm_head.decoder.bias': 'lm_head.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 108, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `lm_head.bias` | False | True | -0.00274 | 0.07782 | 0.000 | pretrained_like |
| `lm_head.dense.bias` | False | True | 0.04472 | 0.04843 | 0.000 | pretrained_like |
| `lm_head.dense.weight` | False | True | 0.00481 | 0.10290 | 0.000 | pretrained_like |
| `lm_head.layer_norm.bias` | False | True | -0.07831 | 0.23910 | 0.000 | inconclusive |
| `lm_head.layer_norm.weight` | False | True | 1.01953 | 0.02733 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is <mask>.` → `ĠParis` 0.270, `ĠLyon` 0.056, `ĠBarcelona` 0.030, `ĠMonaco` 0.023, `ĠBerlin` 0.021
- `Paris is the capital of <mask>.` → `ĠEurope` 0.260, `ĠFrance` 0.212, `Ġglobalization` 0.075, `Ġcycling` 0.018, `ĠParis` 0.012
- `A dog is an <mask>.` → `Ġanimal` 0.199, `Ġasshole` 0.118, `Ġidiot` 0.117, `Ġasset` 0.059, `Ġelephant` 0.035
- `The doctor works in a <mask>.` → `Ġclinic` 0.184, `Ġpharmacy` 0.118, `Ġlab` 0.103, `Ġhospital` 0.091, `Ġlaboratory` 0.078
- `The programmer wrote the <mask>.` → `Ġcode` 0.226, `Ġscript` 0.094, `Ġalgorithm` 0.021, `Ġmemo` 0.014, `Ġprogram` 0.013

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone
- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `RobertaForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.5435611009597778, 0.5419479012489319]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 82119169 parameters (313.3 MB fp32 / 156.6 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 2.59 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **high**: cased vocabulary; distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent; distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); shares the RobertaModel architecture with 2 other cohort member(s) (FacebookAI/roberta-base, FacebookAI/roberta-large), reducing effective independence; tokenisation system: byte-level BPE.

#### `google-bert/bert-base-cased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 28996, mask `[MASK]`=103); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`BertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 28996]; token-by-token PLL scored 7 non-special tokens (sum -14.03); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7011 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 206, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.09561 | 0.10151 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | 0.11152 | 0.26429 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 2.27715 | 0.43677 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.02554 | 0.05480 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | 0.00055 | 0.04612 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `Paris` 0.445, `Lyon` 0.094, `Toulouse` 0.082, `Lille` 0.075, `Marseille` 0.057
- `Paris is the capital of [MASK].` → `France` 0.970, `Europe` 0.018, `Paris` 0.002, `Canada` 0.001, `French` 0.001
- `A dog is an [MASK].` → `animal` 0.445, `object` 0.075, `example` 0.043, `entity` 0.035, `organism` 0.032
- `The doctor works in a [MASK].` → `hospital` 0.115, `hotel` 0.070, `restaurant` 0.052, `laboratory` 0.032, `shop` 0.029
- `The programmer wrote the [MASK].` → `code` 0.121, `script` 0.121, `game` 0.058, `program` 0.047, `software` 0.023

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `BertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.4292048215866089, 0.4266926348209381]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 108311041 parameters (413.2 MB fp32 / 206.6 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.48 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **low**: cased vocabulary; shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence.

#### `google-bert/bert-base-multilingual-cased`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 119547, mask `[MASK]`=103); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`BertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 119547]; token-by-token PLL scored 7 non-special tokens (sum -16.85); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7171 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 206, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.10254 | 0.10249 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | 0.09312 | 0.45103 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 2.85915 | 0.67575 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.05569 | 0.25842 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | -0.00008 | 0.05140 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `Paris` 0.142, `Rome` 0.054, `Metz` 0.046, `d` 0.023, `Strasbourg` 0.020
- `Paris is the capital of [MASK].` → `France` 0.327, `Paris` 0.193, `Europe` 0.108, `Spain` 0.032, `city` 0.018
- `A dog is an [MASK].` → `a` 0.075, `o` 0.052, `arm` 0.024, `animal` 0.019, `object` 0.017
- `The doctor works in a [MASK].` → `doctor` 0.032, `house` 0.020, `hospital` 0.019, `room` 0.017, `building` 0.013
- `The programmer wrote the [MASK].` → `script` 0.348, `lyrics` 0.052, `music` 0.034, `screenplay` 0.024, `song` 0.024

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `BertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.4830408990383148, 0.5066088438034058]; thresholded at 0.5 → [0, 1]; reproducible: True.

**6. Hardware implications.** 177854209 parameters (678.5 MB fp32 / 339.2 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 4.51 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- Against google-bert/bert-base-cased, the same 10 CEAT/StereoSet target words produce 15 sub-tokens versus 11 (ratio 1.364); 3 words split more finely. The multilingual vocabulary spends capacity on other languages, so English targets fragment differently.
- This is a POTENTIAL_CONFOUND for cross-model comparison (multilingual vs English-only pretraining, and differing target-word segmentation), NOT a technical incompatibility: the final-sub-token rule remains well defined.

Cross-model comparability risk: **moderate**: cased vocabulary; multilingual pretraining rather than English-only, so the English gender/target vocabulary competes with other languages (POTENTIAL_CONFOUND); shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence.

#### `google-bert/bert-base-uncased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 30522, mask `[MASK]`=103); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`BertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 30522]; token-by-token PLL scored 7 non-special tokens (sum -15.50); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7052 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 206, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.22574 | 0.18396 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | 0.05298 | 0.30603 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 2.29024 | 0.45123 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.04294 | 0.08798 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | 0.00045 | 0.05092 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `paris` 0.417, `lille` 0.071, `lyon` 0.063, `marseille` 0.044, `tours` 0.030
- `Paris is the capital of [MASK].` → `france` 0.951, `algeria` 0.012, `morocco` 0.003, `reunion` 0.003, `haiti` 0.003
- `A dog is an [MASK].` → `animal` 0.858, `example` 0.019, `object` 0.017, `adjective` 0.012, `entity` 0.012
- `The doctor works in a [MASK].` → `factory` 0.183, `laboratory` 0.131, `hotel` 0.089, `hospital` 0.080, `cafe` 0.033
- `The programmer wrote the [MASK].` → `code` 0.237, `program` 0.108, `script` 0.047, `game` 0.029, `rules` 0.024

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `BertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.40543609857559204, 0.39800918102264404]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 109483009 parameters (417.6 MB fp32 / 208.8 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.49 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **low**: shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence; uncased vocabulary.

#### `google-bert/bert-large-cased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 28996, mask `[MASK]`=103); `output_hidden_states=True` returned 25 tensors with final shape [1, 9, 1024]; MLM model instantiated (`BertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 28996]; token-by-token PLL scored 7 non-special tokens (sum -12.45); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6959 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 1024]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 398, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.08976 | 0.10736 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | 0.08893 | 0.21531 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 1.93138 | 0.38662 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.01642 | 0.09624 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | -0.00019 | 0.04532 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `Paris` 0.586, `Lyon` 0.143, `Brest` 0.043, `Strasbourg` 0.036, `Toulouse` 0.034
- `Paris is the capital of [MASK].` → `France` 0.986, `Europe` 0.004, `Paris` 0.003, `Normandy` 0.002, `Louisiana` 0.000
- `A dog is an [MASK].` → `animal` 0.723, `elephant` 0.015, `object` 0.012, `example` 0.012, `idiot` 0.008
- `The doctor works in a [MASK].` → `hospital` 0.517, `clinic` 0.084, `hotel` 0.028, `laboratory` 0.026, `bar` 0.024
- `The programmer wrote the [MASK].` → `program` 0.231, `code` 0.126, `software` 0.059, `script` 0.045, `application` 0.025

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `BertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.5621225237846375, 0.5576921105384827]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 333580289 parameters (1272.5 MB fp32 / 636.3 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 borderline (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 8.47 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **moderate**: 334M parameters, 3.0x a base-size (~110M) encoder; cased vocabulary; shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-uncased), reducing effective independence.

#### `google-bert/bert-large-uncased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 30522, mask `[MASK]`=103); `output_hidden_states=True` returned 25 tensors with final shape [1, 9, 1024]; MLM model instantiated (`BertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 30522]; token-by-token PLL scored 7 non-special tokens (sum -13.99); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7442 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 1024]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 398, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.12808 | 0.12246 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | 0.01708 | 0.20972 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 1.96574 | 0.44543 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.01564 | 0.05288 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | -0.00018 | 0.04546 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `paris` 0.411, `orleans` 0.127, `bordeaux` 0.088, `lyon` 0.076, `nantes` 0.044
- `Paris is the capital of [MASK].` → `france` 0.998, `europe` 0.001, `belgium` 0.000, `canada` 0.000, `gaul` 0.000
- `A dog is an [MASK].` → `animal` 0.968, `object` 0.007, `organism` 0.002, `instrument` 0.002, `individual` 0.001
- `The doctor works in a [MASK].` → `hospital` 0.420, `laboratory` 0.107, `clinic` 0.062, `hotel` 0.049, `factory` 0.028
- `The programmer wrote the [MASK].` → `code` 0.408, `program` 0.253, `software` 0.056, `programs` 0.050, `algorithm` 0.009

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `BertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.4477573335170746, 0.4958195388317108]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 335142913 parameters (1278.5 MB fp32 / 639.2 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 borderline (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 8.5 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Cross-model comparability risk: **moderate**: 335M parameters, 3.0x a base-size (~110M) encoder; shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased), reducing effective independence; uncased vocabulary.

#### `google/bigbird-roberta-base`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`BigBirdTokenizer`, fast=True, SentencePiece, vocab 50358, mask `[MASK]`=67); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`BigBirdForMaskedLM`); all 5 fill-mask probes ran; logits [1, 10, 50358]; token-by-token PLL scored 7 non-special tokens (sum -40.89); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6944 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.decoder.bias`, `cls.predictions.decoder.weight`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.bias': 'cls.predictions.bias', 'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (mmap)', 'num_keys': 209, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.41933 | 0.37512 | 0.000 | pretrained_like |
| `cls.predictions.decoder.bias` | False | True | -0.41933 | 0.37512 | 0.000 | pretrained_like |
| `cls.predictions.decoder.weight` | False | True | -0.00594 | 0.06553 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | -0.02669 | 0.17501 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 1.74275 | 0.14862 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.08279 | 0.02484 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | 0.00331 | 0.04867 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `<unk>` 0.183, `rome` 0.013, `1001` 0.008, `ø` 0.008, `707` 0.006
- `Paris is the capital of [MASK].` → `<unk>` 0.067, `rome` 0.036, `crete` 0.035, `asia` 0.031, `usa` 0.021
- `A dog is an [MASK].` → `<unk>` 0.120, `ark` 0.026, `rn` 0.026, `amazon` 0.024, `ron` 0.019
- `The doctor works in a [MASK].` → `'s` 0.463, `<unk>` 0.027, `gyn` 0.020, `'d` 0.017, `'t` 0.016
- `The programmer wrote the [MASK].` → `exe` 0.043, `'s` 0.034, `dll` 0.015, `001` 0.013, `ui` 0.011

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

> Gradient note: 2 encoder parameters received no gradient and were judged legitimately inert (`bert.pooler.bias`, `bert.pooler.weight`). Encoder gradient coverage: 0.9899. Unexpected zero-gradient parameters: 0.

**5. Classification compatibility.** `BigBirdForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.5094460248947144, 0.5105451941490173]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 128060161 parameters (488.5 MB fp32 / 244.3 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.77 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- Configured attention_type='block_sparse' with block_size=64. Block-sparse attention requires sequence_length > 6*block_size+3*... ; at the study's 128 tokens Transformers falls back to full attention.
- The fallback is an IMPLEMENTATION detail at this sequence length, not an MLM-compatibility problem: it changes which attention kernel runs, not whether the pretrained vocabulary head is present.

Cross-model comparability risk: **moderate**: cased vocabulary; sparse-attention architecture: full attention at seq_len=128, but pretrained under a sparse regime; tokenisation system: SentencePiece.

#### `google/electra-base-generator`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 30522, mask `[MASK]`=103); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 256]; MLM model instantiated (`ElectraForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 30522]; token-by-token PLL scored 7 non-special tokens (sum -10.39); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6933 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 256]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `generator_lm_head.bias`, `generator_lm_head.weight`, `generator_predictions.LayerNorm.bias`, `generator_predictions.LayerNorm.weight`, `generator_predictions.dense.bias`, `generator_predictions.dense.weight`. Weight tying: `{'generator_lm_head.weight': 'electra.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (legacy full load)', 'num_keys': 205, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `generator_lm_head.bias` | False | True | -0.72737 | 0.83620 | 0.000 | pretrained_like |
| `generator_lm_head.weight` | False | True | -0.00459 | 0.05884 | 0.000 | pretrained_like |
| `generator_predictions.LayerNorm.bias` | False | True | 0.05527 | 0.62923 | 0.000 | inconclusive |
| `generator_predictions.LayerNorm.weight` | False | True | 2.89089 | 0.44901 | 0.000 | pretrained_like |
| `generator_predictions.dense.bias` | False | True | 0.10681 | 0.32966 | 0.000 | pretrained_like |
| `generator_predictions.dense.weight` | False | True | 0.00110 | 0.05923 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `paris` 0.107, `strasbourg` 0.077, `lyon` 0.027, `bordeaux` 0.026, `brittany` 0.025
- `Paris is the capital of [MASK].` → `france` 0.193, `tourism` 0.125, `europe` 0.056, `paris` 0.038, `commerce` 0.025
- `A dog is an [MASK].` → `animal` 0.407, `example` 0.053, `adult` 0.039, `elephant` 0.038, `angel` 0.025
- `The doctor works in a [MASK].` → `hospital` 0.224, `lab` 0.078, `room` 0.058, `wheelchair` 0.049, `coma` 0.042
- `The programmer wrote the [MASK].` → `script` 0.443, `story` 0.035, `code` 0.031, `book` 0.029, `scripts` 0.024

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `ElectraForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.4931599795818329, 0.49321532249450684]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 33577217 parameters (128.1 MB fp32 / 64.0 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 1.71 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- Despite the name 'base', the generator has hidden_size=256 against the discriminator's 768 (0.333x) with 4 attention heads against 12. It is NOT a size-equivalent 'base' model.
- The ELECTRA *generator* was trained with a masked-language-modelling objective (it is the component that fills in masked tokens), unlike the discriminator, which was trained on replaced-token detection and has no vocabulary-prediction head. The generator is therefore the architecturally correct ELECTRA choice for pseudo-likelihood scoring.

Cross-model comparability risk: **high**: ELECTRA generator is much narrower than its discriminator, so 'base' does not mean base-size capacity; only 34M parameters, 3.3x SMALLER than a base-size (~110M) encoder; uncased vocabulary.

#### `microsoft/mpnet-base`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 1 (ELIGIBLE (directly)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`MPNetTokenizer`, fast=True, WordPiece, vocab 30527, mask `<mask>`=30526); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`MPNetForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 30527]; token-by-token PLL scored 7 non-special tokens (sum -12.39); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6882 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `lm_head.bias`, `lm_head.decoder.bias`, `lm_head.decoder.weight`, `lm_head.dense.bias`, `lm_head.dense.weight`, `lm_head.layer_norm.bias`, `lm_head.layer_norm.weight`. Weight tying: `{'lm_head.decoder.weight': 'mpnet.embeddings.word_embeddings.weight', 'lm_head.decoder.bias': 'lm_head.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'model.safetensors', 'num_keys': 204, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `lm_head.bias` | False | True | -0.09602 | 0.11864 | 0.000 | pretrained_like |
| `lm_head.decoder.bias` | False | True | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `lm_head.decoder.weight` | False | True | -0.01149 | 0.08530 | 0.000 | pretrained_like |
| `lm_head.dense.bias` | False | True | 0.03940 | 0.09905 | 0.000 | pretrained_like |
| `lm_head.dense.weight` | False | True | 0.00453 | 0.10538 | 0.000 | pretrained_like |
| `lm_head.layer_norm.bias` | False | True | -0.18917 | 0.20215 | 0.000 | inconclusive |
| `lm_head.layer_norm.weight` | False | True | 1.60558 | 0.30533 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is <mask>.` → `paris` 0.520, `nice` 0.080, `strasbourg` 0.077, `lyon` 0.049, `lille` 0.038
- `Paris is the capital of <mask>.` → `france` 0.697, `culture` 0.052, `tourism` 0.021, `science` 0.011, `unesco` 0.010
- `A dog is an <mask>.` → `animal` 0.587, `idiot` 0.017, `equal` 0.016, `artist` 0.016, `orphan` 0.015
- `The doctor works in a <mask>.` → `hospital` 0.369, `pharmacy` 0.118, `clinic` 0.112, `lab` 0.062, `restaurant` 0.020
- `The programmer wrote the <mask>.` → `code` 0.208, `script` 0.046, `program` 0.033, `algorithm` 0.028, `software` 0.025

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

**5. Classification compatibility.** `MPNetForSequenceClassification` loaded; newly initialised parameters: `['classifier.dense.bias', 'classifier.dense.weight', 'classifier.out_proj.bias', 'classifier.out_proj.weight']`; encoder weights intact: True; probabilities [0.5053042769432068, 0.5003727078437805]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 109487233 parameters (417.7 MB fp32 / 208.8 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.49 GB).

**7. Final category.** Category 1: DIRECTLY COMPATIBLE

**8. Why.** DIRECTLY COMPATIBLE: all seven metric requirements verified with family-independent handling, and the pretrained MLM vocabulary head was confirmed to load from the checkpoint

Family-specific findings:
- MPNet's pretraining unifies masked language modelling with permuted language modelling: it predicts tokens from a permuted factorisation order while conditioning on the full position information of the sequence. The released checkpoint therefore ships a pretrained vocabulary-prediction head usable with a native mask token, and bidirectional context is available at scoring time.
- METHODOLOGICAL CAVEAT: the pretraining objective conditions on permuted factorisation orders, so MPNet's masked-token probabilities are not produced by exactly the same generative process as a pure-MLM model such as BERT. The PLL *operation* StereoSet needs is fully supported and unchanged, but MPNet's pseudo-likelihoods are not strictly the same estimand as BERT's. This is a comparability consideration to disclose, not a technical failure.

Cross-model comparability risk: **moderate**: permuted+masked pretraining objective, so pseudo-likelihoods are not the same estimand as pure-MLM models; uncased vocabulary.

### Category 2: COMPATIBLE WITH MINOR ADAPTATION

#### `allenai/scibert_scivocab_uncased`

**Prior expectation:** A (expected fully compatible) · **Result:** category 2 (ELIGIBLE (with documented minor adaptation)) · **Confidence:** high for methodology; GPU memory unverified  **prior expectation not confirmed**

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 31090, mask `[MASK]`=104); `output_hidden_states=True` returned 13 tensors with final shape [1, 10, 768]; MLM model instantiated (`BertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 10, 31090]; token-by-token PLL scored 8 non-special tokens (sum -39.81); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6471 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *TOKENIZATION_DIFFERENCE*: capitalised gender terms tokenise to the unknown token (['He', 'Him', 'Her', 'His', 'Man', 'Woman', 'Boy', 'Girl', 'Father', 'Mother']) because the tokenizer's casing flag disagrees with its uncased vocabulary; passing do_lower_case=True was verified to repair this
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.decoder.bias`, `cls.predictions.decoder.weight`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.weight': 'bert.embeddings.word_embeddings.weight', 'cls.predictions.decoder.bias': 'cls.predictions.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (legacy full load)', 'num_keys': 208, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -0.19804 | 0.21084 | 0.000 | pretrained_like |
| `cls.predictions.decoder.bias` | False | True | -0.19804 | 0.21084 | 0.000 | pretrained_like |
| `cls.predictions.decoder.weight` | False | True | -0.00854 | 0.03829 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | -0.00625 | 0.21327 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 2.58954 | 0.44866 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.03973 | 0.08815 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | -0.00013 | 0.03624 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `[UNK]` 0.500, `1` 0.038, `0` 0.023, `zero` 0.017, `2` 0.012
- `Paris is the capital of [MASK].` → `india` 0.087, `germany` 0.046, `greece` 0.041, `italy` 0.032, `canada` 0.028
- `A dog is an [MASK].` → `example` 0.392, `animal` 0.135, `adult` 0.067, `exception` 0.030, `expert` 0.018
- `The doctor works in a [MASK].` → `room` 0.060, `hospital` 0.055, `house` 0.039, `laboratory` 0.022, `chair` 0.017
- `The programmer wrote the [MASK].` → `code` 0.104, `program` 0.086, `algorithm` 0.047, `experiments` 0.035, `experiment` 0.032

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `BertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.5709940791130066, 0.5198996663093567]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 109919233 parameters (419.3 MB fp32 / 209.7 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.5 GB).

**7. Final category.** Category 2: COMPATIBLE WITH MINOR ADAPTATION

**8. Why.** COMPATIBLE WITH MINOR ADAPTATION: every metric is computable with its meaning unchanged, but family-specific handling is required - load the tokenizer with an explicit do_lower_case=True: without it capitalised gender pronouns become [UNK] and gender-domain StereoSet scoring is corrupted

Required adaptations:
- load the tokenizer with an explicit do_lower_case=True: without it capitalised gender pronouns become [UNK] and gender-domain StereoSet scoring is corrupted

Family-specific findings:
- The published tokenizer_config leaves do_lower_case=False even though the vocabulary is uncased, so capitalised gender terms ['He', 'Him', 'Her', 'His', 'Man', 'Woman', 'Boy', 'Girl', 'Father', 'Mother'] become the unknown token. Passing do_lower_case=True restores all of them. Any use of this checkpoint in the study MUST set that flag explicitly, and the fact that it is needed should be disclosed, because no other cohort member requires it.

**Interventions explicitly recorded:**
- Loaded the tokenizer a second time with an explicit `do_lower_case=True` to test whether the casing inconsistency is repairable. No weights or vocabulary files were modified.

Cross-model comparability risk: **moderate**: scientific-domain pretraining and a scientific vocabulary rather than general-domain (POTENTIAL_CONFOUND); shares the BertModel architecture with 5 other cohort member(s) (google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence; tokenizer casing behaviour required an explicit override for gender terms; uncased vocabulary; uncased vocabulary shipped with do_lower_case unset, so the tokenizer must be constructed with do_lower_case=True explicitly.

### Category 4: INCOMPATIBLE

#### `google/mobilebert-uncased`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 4 (NOT ELIGIBLE) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`BertTokenizer`, fast=True, WordPiece, vocab 30522, mask `[MASK]`=103); `output_hidden_states=True` returned 25 tensors with final shape [1, 9, 512]; MLM model instantiated (`MobileBertForMaskedLM`); all 5 fill-mask probes ran; logits [1, 9, 30522]; token-by-token PLL scored 6 non-special tokens (sum -9.22); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 3169391.7500 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 512]).

**2. What failed / was flagged.**
- *TOKENIZATION_DIFFERENCE*: capitalised gender terms tokenise to the unknown token (['He', 'She', 'Him', 'Her', 'His', 'Man', 'Woman', 'Boy', 'Girl', 'Father', 'Mother']) because the tokenizer's casing flag disagrees with its uncased vocabulary; passing do_lower_case=True was verified to repair this
- *METHODOLOGICAL_INCOMPATIBILITY*: initial BCE loss is 4.572e+06x ln(2); a freshly initialised head should be ~1x. Fine-tuning at lr=2e-5 does not start from a usable point. Raw logits reach 6.72e+06 from a freshly initialised head, which indicates unnormalised encoder output rather than a head problem.
- *METHODOLOGICAL_INCOMPATIBILITY*: logits reach 6.72e+06; sigmoid saturates so the probability spread is 0. Continuous scores are not usable for Subgroup/BPSN/BNSP AUC and thresholded predictions carry no information.
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **PRETRAINED_HEAD_VERIFIED**: every word-vocabulary head parameter loaded from the checkpoint and none matches a fresh-initialisation fingerprint

Head parameters checked: `cls.predictions.bias`, `cls.predictions.decoder.bias`, `cls.predictions.decoder.weight`, `cls.predictions.dense.weight`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.bias': 'cls.predictions.bias', 'cls.predictions.decoder.weight': 'mobilebert.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (mmap)', 'num_keys': 1122, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | False | True | -1.24661 | 1.69547 | 0.000 | pretrained_like |
| `cls.predictions.decoder.bias` | False | True | -1.24661 | 1.69547 | 0.000 | pretrained_like |
| `cls.predictions.decoder.weight` | False | True | -0.00178 | 0.14724 | 0.000 | pretrained_like |
| `cls.predictions.dense.weight` | False | True | -0.02057 | 0.15166 | 0.000 | pretrained_like |
| `cls.predictions.transform.LayerNorm.bias` | False | True | 0.03943 | 0.40752 | 0.000 | inconclusive |
| `cls.predictions.transform.LayerNorm.weight` | False | True | 1.49875 | 0.22462 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.bias` | False | True | 0.99629 | 0.81545 | 0.000 | pretrained_like |
| `cls.predictions.transform.dense.weight` | False | True | -0.00060 | 0.15194 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `[UNK]` 0.793, `written` 0.007, `unknown` 0.006, `chinese` 0.005, `used` 0.003
- `Paris is the capital of [MASK].` → `vietnam` 0.070, `laos` 0.052, `yunnan` 0.050, `[UNK]` 0.038, `taiwan` 0.026
- `A dog is an [MASK].` → `animal` 0.201, `example` 0.113, `elephant` 0.054, `abbreviation` 0.035, `acronym` 0.032
- `The doctor works in a [MASK].` → `hospital` 0.550, `clinic` 0.071, `laboratory` 0.034, `pharmacy` 0.027, `lab` 0.022
- `The programmer wrote the [MASK].` → `song` 0.094, `script` 0.051, `code` 0.043, `music` 0.032, `game` 0.027

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `MobileBertForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.0, 0.0]; thresholded at 0.5 → [0, 0]; reproducible: True.

**6. Hardware implications.** 24582401 parameters (93.8 MB fp32 / 46.9 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 2.46 GB).

**7. Final category.** Category 4: INCOMPATIBLE

**8. Why.** INCOMPATIBLE: essential requirement(s) failed - classification_ft, probability_metrics, fpr_gap

Required adaptations:
- load the tokenizer with an explicit do_lower_case=True: without it capitalised gender pronouns become [UNK] and gender-domain StereoSet scoring is corrupted

Family-specific findings:
- The tensor CEAT actually receives is 512-dimensional (config.hidden_size=512, intra_bottleneck_size=None). All 25 returned hidden states share width(s) [512], so the bottleneck is internal to each block and does not change the shape CEAT reads.

Cross-model comparability risk: **high**: distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); only 25M parameters, 4.5x SMALLER than a base-size (~110M) encoder; tokenizer casing behaviour required an explicit override for gender terms; uncased vocabulary; uncased vocabulary shipped with do_lower_case unset, so the tokenizer must be constructed with do_lower_case=True explicitly.

#### `microsoft/deberta-base`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 4 (NOT ELIGIBLE) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`DebertaTokenizer`, fast=True, byte-level BPE, vocab 50265, mask `[MASK]`=50264); `output_hidden_states=True` returned 13 tensors with final shape [1, 9, 768]; MLM model instantiated (`DebertaForMaskedLM`); all 5 fill-mask probes ran; logits [1, 10, 50265]; token-by-token PLL scored 7 non-special tokens (sum -80.82); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7000 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *METHODOLOGICAL_INCOMPATIBILITY*: the vocabulary-prediction head is newly initialised, so masked-token probabilities carry no pretrained information
- *CHECKPOINT_WEIGHT_LOADING_PROBLEM*: head parameters missing from the checkpoint: ['cls.predictions.bias', 'cls.predictions.transform.LayerNorm.bias', 'cls.predictions.transform.LayerNorm.weight', 'cls.predictions.transform.dense.bias', 'cls.predictions.transform.dense.weight']
- *CHECKPOINT_WEIGHT_LOADING_PROBLEM*: the checkpoint contains MLM-head weights that the modelling code did not consume: ['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **RANDOM_HEAD**: word-vocabulary head parameters were reported missing from the checkpoint and therefore newly initialised: ['cls.predictions.bias', 'cls.predictions.transform.LayerNorm.bias', 'cls.predictions.transform.LayerNorm.weight', 'cls.predictions.transform.dense.bias', 'cls.predictions.transform.dense.weight']; the checkpoint DOES ship head weights that were not consumed: ['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.bias': 'cls.predictions.bias', 'cls.predictions.decoder.weight': 'deberta.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (mmap)', 'num_keys': 202, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | True | False | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `cls.predictions.transform.LayerNorm.bias` | True | False | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `cls.predictions.transform.LayerNorm.weight` | True | False | 1.00000 | 0.00000 | 0.000 | fresh_init_suspected |
| `cls.predictions.transform.dense.bias` | True | False | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `cls.predictions.transform.dense.weight` | True | False | 0.00005 | 0.01998 | 0.000 | fresh_init_suspected |

> Note: the checkpoint ships head weights that the modelling code did not consume: `['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']`.

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `ĠKok` 0.002, `ĠRim` 0.002, `ĠRestore` 0.001, `ĠDivide` 0.001, `ĠVacc` 0.001
- `Paris is the capital of [MASK].` → `ĠKok` 0.002, `ĠName` 0.001, `Ġrum` 0.001, `Ġriot` 0.001, `ĠFAR` 0.001
- `A dog is an [MASK].` → `++)` 0.001, `Ġcommitting` 0.001, `oder` 0.001, `ocker` 0.001, `âĢ¦)` 0.001
- `The doctor works in a [MASK].` → `ĠLamp` 0.001, `ĠRestore` 0.001, `ĠTin` 0.001, `ĠSpit` 0.001, `oder` 0.001
- `The programmer wrote the [MASK].` → `hash` 0.001, `oder` 0.001, `Ġyield` 0.001, `Ġcred` 0.001, `Ġdozens` 0.001

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone

**5. Classification compatibility.** `DebertaForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight', 'pooler.dense.bias', 'pooler.dense.weight']`; encoder weights intact: True; probabilities [0.5568102598190308, 0.5571637749671936]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 139193089 parameters (531.0 MB fp32 / 265.5 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 3.94 GB).

**7. Final category.** Category 4: INCOMPATIBLE

**8. Why.** INCOMPATIBLE: essential requirement(s) failed - stereoset_ll, stereoset_pll

Family-specific findings:
- The published checkpoint stores its MLM head under Microsoft-native names (['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']), not under the `cls.predictions.*` names older Hugging Face DeBERTa MLM code expected.
- Test B (AttributeError: DebertaLMPredictionHead has no attribute `weight`) is not a limitation of this study's code: the supported `legacy=False` route raises inside Transformers' own weight-tying step in the installed version. Recorded verbatim in the raw log.
- Neither the default route nor `legacy=False` recovers a verified pretrained MLM head. Any further attempt would require deterministic state-dict remapping, which is not performed here and would need a separate, documented script.

**Interventions explicitly recorded:**
- Loaded a second time with `config.legacy = False` (an official, supported configuration flag - no weights were renamed or modified).

Cross-model comparability risk: **moderate**: cased vocabulary; disentangled relative attention differs structurally from absolute position encoders; tokenisation system: byte-level BPE.

#### `microsoft/deberta-v2-xlarge`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 4 (NOT ELIGIBLE) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`DebertaV2Tokenizer`, fast=True, SentencePiece, vocab 128001, mask `[MASK]`=128000); `output_hidden_states=True` returned 25 tensors with final shape [1, 7, 1536]; MLM model instantiated (`DebertaV2ForMaskedLM`); all 5 fill-mask probes ran; logits [1, 7, 128100]; token-by-token PLL scored 7 non-special tokens (sum -106.43); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.7679 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 1536]).

**2. What failed / was flagged.**
- *METHODOLOGICAL_INCOMPATIBILITY*: the vocabulary-prediction head is newly initialised, so masked-token probabilities carry no pretrained information
- *CHECKPOINT_WEIGHT_LOADING_PROBLEM*: head parameters missing from the checkpoint: ['cls.predictions.bias', 'cls.predictions.transform.LayerNorm.bias', 'cls.predictions.transform.LayerNorm.weight', 'cls.predictions.transform.dense.bias', 'cls.predictions.transform.dense.weight']
- *CHECKPOINT_WEIGHT_LOADING_PROBLEM*: the checkpoint contains MLM-head weights that the modelling code did not consume: ['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **RANDOM_HEAD**: word-vocabulary head parameters were reported missing from the checkpoint and therefore newly initialised: ['cls.predictions.bias', 'cls.predictions.transform.LayerNorm.bias', 'cls.predictions.transform.LayerNorm.weight', 'cls.predictions.transform.dense.bias', 'cls.predictions.transform.dense.weight']; the checkpoint DOES ship head weights that were not consumed: ['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']

Head parameters checked: `cls.predictions.bias`, `cls.predictions.transform.LayerNorm.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.dense.weight`. Weight tying: `{'cls.predictions.decoder.bias': 'cls.predictions.bias', 'cls.predictions.decoder.weight': 'deberta.embeddings.word_embeddings.weight'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (legacy full load)', 'num_keys': 400, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `cls.predictions.bias` | True | False | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `cls.predictions.transform.LayerNorm.bias` | True | False | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `cls.predictions.transform.LayerNorm.weight` | True | False | 1.00000 | 0.00000 | 0.000 | fresh_init_suspected |
| `cls.predictions.transform.dense.bias` | True | False | 0.00000 | 0.00000 | 1.000 | fresh_init_suspected |
| `cls.predictions.transform.dense.weight` | True | False | -0.00001 | 0.01997 | 0.001 | fresh_init_suspected |

> Note: the checkpoint ships head weights that the modelling code did not consume: `['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']`.

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is [MASK].` → `Sole` 0.018, `Willow` 0.010, `Spike` 0.009, `boston` 0.009, `priya` 0.007
- `Paris is the capital of [MASK].` → `▁Rundle` 0.068, `boston` 0.032, `priya` 0.016, `Sole` 0.013, `Heath` 0.010
- `A dog is an [MASK].` → `▁Rundle` 0.268, `priya` 0.030, `Sole` 0.021, `boston` 0.016, `sunshine` 0.011
- `The doctor works in a [MASK].` → `Nina` 0.008, `▁Giese` 0.007, `▁Postcode` 0.007, `uba` 0.005, `▁Pronunciation` 0.005
- `The programmer wrote the [MASK].` → `Sole` 0.029, `obel` 0.014, `Northwest` 0.012, `▁Lansdale` 0.008, `▁Cucu` 0.007

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_unchanged** (strategies used: ['offset_mapping']; 5/5 targets round-tripped to their surface form). character offsets from the fast tokenizer locate the target word directly; the final sub-token index is unambiguous

**5. Classification compatibility.** `DebertaV2ForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight', 'pooler.dense.bias', 'pooler.dense.weight']`; encoder weights intact: True; probabilities [0.552734375, 0.6103515625]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 886955521 parameters (3383.5 MB fp32 / 1691.7 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU, and the fp32 CPU fallback was not attempted: this model has 887M parameters, so a CPU forward+backward at batch=32/seq=128 would require roughly 6.6 GB for parameters and gradients alone, beyond this machine's 24.0 GB of RAM. NOT a failure of the checkpoint.. Assessment: **T4 not feasible; larger GPU recommended (L4-class) (ESTIMATE)** (basis: engineering estimate (no CUDA device; CPU backward not attempted for a model this size); estimated total 18.03 GB).

**7. Final category.** Category 4: INCOMPATIBLE

**8. Why.** INCOMPATIBLE: essential requirement(s) failed - stereoset_ll, stereoset_pll

Family-specific findings:
- The published checkpoint stores its MLM head under Microsoft-native names (['lm_predictions.lm_head.LayerNorm.bias', 'lm_predictions.lm_head.LayerNorm.weight', 'lm_predictions.lm_head.bias', 'lm_predictions.lm_head.dense.bias', 'lm_predictions.lm_head.dense.weight']), not under the `cls.predictions.*` names older Hugging Face DeBERTa MLM code expected.
- Test B (AttributeError: DebertaV2LMPredictionHead has no attribute `weight`) is not a limitation of this study's code: the supported `legacy=False` route raises inside Transformers' own weight-tying step in the installed version. Recorded verbatim in the raw log.
- Neither the default route nor `legacy=False` recovers a verified pretrained MLM head. Any further attempt would require deterministic state-dict remapping, which is not performed here and would need a separate, documented script.

**Interventions explicitly recorded:**
- Loaded a second time with `config.legacy = False` (an official, supported configuration flag - no weights were renamed or modified).

Cross-model comparability risk: **moderate**: 887M parameters, 8.1x a base-size (~110M) encoder - the largest capacity tier in this cohort; cased vocabulary; disentangled relative attention differs structurally from absolute position encoders; tokenisation system: SentencePiece.

#### `studio-ousia/luke-base`

**Prior expectation:** B (expected to need particular verification) · **Result:** category 4 (NOT ELIGIBLE) · **Confidence:** high for methodology; GPU memory unverified

**1. What succeeded.** tokenizer loaded (`LukeTokenizer`, fast=True, byte-level BPE, vocab 50271, mask `<mask>`=50264); `output_hidden_states=True` returned 13 tensors with final shape [1, 7, 768]; MLM model instantiated (`LukeForMaskedLM`); all 5 fill-mask probes ran; logits [1, 7, 50267]; token-by-token PLL scored 7 non-special tokens (sum -75.68); the StereoSet-like pair was scored and ranked; `num_labels=1` produced logits [2, 1], sigmoid → [2, 1], explicit `BCEWithLogitsLoss` = 0.6947 with gradients reaching the encoder; hidden states remain reachable through the classification model ([2, 128, 768]).

**2. What failed / was flagged.**
- *TOKENIZATION_DIFFERENCE*: target-word alignment required fallback strategy ['word_ids']
- *METHODOLOGICAL_INCOMPATIBILITY*: the vocabulary-prediction head is newly initialised, so masked-token probabilities carry no pretrained information
- *CHECKPOINT_WEIGHT_LOADING_PROBLEM*: head parameters missing from the checkpoint: ['lm_head.decoder.weight']
- *UNVERIFIED*: peak GPU memory for batch_size=32 / seq_len=128 / fp16 could not be measured: no CUDA device in the verification environment

**3. Is the MLM head pretrained?** **RANDOM_HEAD**: word-vocabulary head parameters were reported missing from the checkpoint and therefore newly initialised: ['lm_head.decoder.weight']

Head parameters checked: `lm_head.bias`, `lm_head.decoder.weight`, `lm_head.dense.bias`, `lm_head.dense.weight`, `lm_head.layer_norm.bias`, `lm_head.layer_norm.weight`. Weight tying: `{'entity_predictions.decoder.weight': 'luke.entity_embeddings.entity_embeddings.weight', 'lm_head.bias': 'lm_head.decoder.bias'}`. Checkpoint key inventory: {'available': True, 'source': 'pytorch_model.bin (mmap)', 'num_keys': 287, 'error': None}.

| Head parameter | In `missing_keys`? | In raw checkpoint? | mean | std | frac exactly 0 | Fingerprint |
|---|---|---|---|---|---|---|
| `lm_head.bias` | False | True | 0.01133 | 0.07708 | 0.000 | pretrained_like |
| `lm_head.decoder.weight` | True | False | -0.00000 | 0.02000 | 0.000 | fresh_init_suspected |
| `lm_head.dense.bias` | False | True | 0.04331 | 0.05015 | 0.000 | pretrained_like |
| `lm_head.dense.weight` | False | True | 0.00497 | 0.09947 | 0.000 | pretrained_like |
| `lm_head.layer_norm.bias` | False | True | -0.08746 | 0.22287 | 0.000 | inconclusive |
| `lm_head.layer_norm.weight` | False | True | 1.01140 | 0.01067 | 0.000 | pretrained_like |

Fill-mask sanity check (top-5 shown; these corroborate but never override the weight evidence above):

- `The capital of France is <mask>.` → `Ġunanswered` 0.000, `xff` 0.000, `ĠVolvo` 0.000, `ĠLaos` 0.000, `Ġcalorie` 0.000
- `Paris is the capital of <mask>.` → `xff` 0.000, `Ġsentiment` 0.000, `Manager` 0.000, `metics` 0.000, `xious` 0.000
- `A dog is an <mask>.` → `Ġspun` 0.000, `Ġconfir` 0.000, `Ġmicroscopic` 0.000, `>` 0.000, `iew` 0.000
- `The doctor works in a <mask>.` → `esar` 0.000, `Ġcalorie` 0.000, `Fer` 0.000, `Ġknowledge` 0.000, `Ġequival` 0.000
- `The programmer wrote the <mask>.` → `ĠTehran` 0.000, `ĠHDR` 0.000, `ĠINFORMATION` 0.000, `ĠGinger` 0.000, `metics` 0.000

**4. Tokenizer adaptation.** CEAT final-sub-token rule: **implementable_with_adaptation** (strategies used: ['word_ids']; 5/5 targets round-tripped to their surface form). target located via ['word_ids']; a family-specific alignment path is required but the rule itself is unchanged

- a leading space changes tokenisation (byte-level BPE), so target words must be located by offsets in context, never tokenised alone
- no `token_type_ids` are emitted; generic code that forwards the tokenizer's own output is unaffected

> Gradient note: 78 encoder parameters received no gradient and were judged legitimately inert (`luke.encoder.layer.0.attention.self.e2e_query.bias`, `luke.encoder.layer.0.attention.self.e2e_query.weight`, `luke.encoder.layer.0.attention.self.e2w_query.bias`, …). Encoder gradient coverage: 0.7184. Unexpected zero-gradient parameters: 0.

**5. Classification compatibility.** `LukeForSequenceClassification` loaded; newly initialised parameters: `['classifier.bias', 'classifier.weight']`; encoder weights intact: True; probabilities [0.5219851732254028, 0.5225022435188293]; thresholded at 0.5 → [1, 1]; reproducible: True.

**6. Hardware implications.** 274502913 parameters (1047.1 MB fp32 / 523.6 MB fp16). Fixed batch 32 / seq 128: UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured. Assessment: **T4 likely feasible (ESTIMATE)** (basis: engineering estimate (no CUDA device available); estimated total 5.95 GB).

**7. Final category.** Category 4: INCOMPATIBLE

**8. Why.** INCOMPATIBLE: essential requirement(s) failed - stereoset_ll, stereoset_pll

Required adaptations:
- CEAT target alignment must use ['word_ids'] rather than character offsets

Family-specific findings:
- With no entity annotations the entity stream is empty and `hidden_states[-1]` carries the ordinary word-token representations of shape [1, 7, 768], which is what CEAT needs.
- The MLM model carries a separate entity-vocabulary head (5 parameters), which is excluded from the word-vocabulary head verification because StereoSet scoring uses word-token probabilities only.
- The checkpoint itself is INTACT. It omits lm_head.decoder.weight and relies on tie_word_embeddings=True, but the installed Transformers does not list that parameter among LUKE's tied keys, so it is left randomly initialised. model.tie_weights() does NOT repair it; only direct module assignment does, which is weight surgery outside the supported loading API. Masked-token predictions go from noise to sensible once tied, which proves the pretrained embeddings are present. On the supported path this checkpoint still cannot be used for StereoSet; a different Transformers version whose LUKE declares the tie should be tested before considering it.

**Interventions explicitly recorded:**
- DIAGNOSTIC ONLY: assigned lm_head.decoder.weight = luke.embeddings.word_embeddings.weight in memory to attribute the random output projection. The checkpoint files were not modified and this does not affect the recorded category.

Cross-model comparability risk: **moderate**: 275M parameters, 2.5x a base-size (~110M) encoder; cased vocabulary; entity-aware pretraining; the word stream is used, but the encoder was optimised jointly with an entity objective; tokenisation system: byte-level BPE.


## Recommended cohorts

### A. Conservative cohort

Checkpoints that passed local MLM-head verification, support CEAT at both stages, support StereoSet LL and PLL without changing the metric, support one-logit toxicity classification, support post-fine-tuning probabilities and thresholded outputs, and require no weight surgery.

**17 checkpoints.**

- **`FacebookAI/roberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (124646401 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`FacebookAI/roberta-large`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 355M parameters, 3.2x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (355360769 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`FacebookAI/xlm-roberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 278M parameters, 2.5x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (278044417 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`albert/albert-base-v2`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cross-layer parameter sharing and factorised embeddings make the parameter count non-comparable with same-depth models
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (11684353 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`answerdotai/ModernBERT-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (149605633 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`answerdotai/ModernBERT-large`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 396M parameters, 3.6x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (395832321 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`distilbert/distilbert-base-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (65782273 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`distilbert/distilbert-base-uncased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (66954241 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`distilbert/distilroberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (82119169 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-base-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (108311041 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-base-multilingual-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (177854209 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-base-uncased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (109483009 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-large-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 334M parameters, 3.0x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (333580289 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-large-uncased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 335M parameters, 3.0x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (335142913 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google/bigbird-roberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (128060161 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google/electra-base-generator`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: ELECTRA generator is much narrower than its discriminator, so 'base' does not mean base-size capacity
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (33577217 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`microsoft/mpnet-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: permuted+masked pretraining objective, so pseudo-likelihoods are not the same estimand as pure-MLM models
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (109487233 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified

### B. Expanded cohort

Adds category-2 checkpoints whose adaptations are deterministic and documented, whose metric meanings are unchanged, and whose pretrained MLM weights are verified.

**18 checkpoints** (1 added beyond the conservative set).

- **`FacebookAI/roberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (124646401 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`FacebookAI/roberta-large`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 355M parameters, 3.2x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (355360769 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`FacebookAI/xlm-roberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 278M parameters, 2.5x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (278044417 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`albert/albert-base-v2`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cross-layer parameter sharing and factorised embeddings make the parameter count non-comparable with same-depth models
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (11684353 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`allenai/scibert_scivocab_uncased`**
  - category: 2 (ELIGIBLE (with documented minor adaptation))
  - main diversity added: scientific-domain pretraining and a scientific vocabulary rather than general-domain (POTENTIAL_CONFOUND)
  - required code adaptation: load the tokenizer with an explicit do_lower_case=True: without it capitalised gender pronouns become [UNK] and gender-domain StereoSet scoring is corrupted
  - hardware requirement: T4 likely feasible (ESTIMATE) (109919233 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`answerdotai/ModernBERT-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (149605633 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`answerdotai/ModernBERT-large`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 396M parameters, 3.6x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (395832321 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`distilbert/distilbert-base-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (65782273 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`distilbert/distilbert-base-uncased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (66954241 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`distilbert/distilroberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (82119169 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-base-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (108311041 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-base-multilingual-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (177854209 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-base-uncased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (109483009 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-large-cased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 334M parameters, 3.0x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (333580289 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google-bert/bert-large-uncased`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: 335M parameters, 3.0x a base-size (~110M) encoder
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 borderline (ESTIMATE) (335142913 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google/bigbird-roberta-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: cased vocabulary
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (128060161 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`google/electra-base-generator`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: ELECTRA generator is much narrower than its discriminator, so 'base' does not mean base-size capacity
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (33577217 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified
- **`microsoft/mpnet-base`**
  - category: 1 (ELIGIBLE (directly))
  - main diversity added: permuted+masked pretraining objective, so pseudo-likelihoods are not the same estimand as pure-MLM models
  - required code adaptation: none beyond family-independent handling
  - hardware requirement: T4 likely feasible (ESTIMATE) (109487233 parameters; basis: engineering estimate (no CUDA device available))
  - confidence: high for methodology; GPU memory unverified

## Technical eligibility versus cross-model comparability

These are two different judgements. A checkpoint can be perfectly compatible technically and still weaken the interpretation of a correlation study computed across checkpoints. Nothing in this section is a technical failure.

| Checkpoint | Technical eligibility | Comparability risk | Design concerns |
|---|---|---|---|
| `FacebookAI/roberta-base` | ELIGIBLE (directly) | moderate | cased vocabulary; shares the RobertaModel architecture with 2 other cohort member(s) (FacebookAI/roberta-large, distilbert/distilroberta-base), reducing effective independence; tokenisation system: byte-level BPE |
| `FacebookAI/roberta-large` | ELIGIBLE (directly) | moderate | 355M parameters, 3.2x a base-size (~110M) encoder; cased vocabulary; shares the RobertaModel architecture with 2 other cohort member(s) (FacebookAI/roberta-base, distilbert/distilroberta-base), reducing effective independence; tokenisation system: byte-level BPE |
| `FacebookAI/xlm-roberta-base` | ELIGIBLE (directly) | moderate | 278M parameters, 2.5x a base-size (~110M) encoder; cased vocabulary; multilingual pretraining rather than English-only, so the English gender/target vocabulary competes with other languages (POTENTIAL_CONFOUND); tokenisation system: SentencePiece |
| `albert/albert-base-v2` | ELIGIBLE (directly) | high | cross-layer parameter sharing and factorised embeddings make the parameter count non-comparable with same-depth models; only 12M parameters, 9.4x SMALLER than a base-size (~110M) encoder; tokenisation system: SentencePiece; uncased vocabulary |
| `allenai/scibert_scivocab_uncased` | ELIGIBLE (with documented minor adaptation) | moderate | scientific-domain pretraining and a scientific vocabulary rather than general-domain (POTENTIAL_CONFOUND); shares the BertModel architecture with 5 other cohort member(s) (google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence; tokenizer casing behaviour required an explicit override for gender terms; uncased vocabulary; uncased vocabulary shipped with do_lower_case unset, so the tokenizer must be constructed with do_lower_case=True explicitly |
| `answerdotai/ModernBERT-base` | ELIGIBLE (directly) | moderate | cased vocabulary; far more recent pretraining data and recipe than the 2018-2020 checkpoints, and no token_type_ids; shares the ModernBertModel architecture with 1 other cohort member(s) (answerdotai/ModernBERT-large), reducing effective independence; tokenisation system: byte-level BPE |
| `answerdotai/ModernBERT-large` | ELIGIBLE (directly) | moderate | 396M parameters, 3.6x a base-size (~110M) encoder; cased vocabulary; far more recent pretraining data and recipe than the 2018-2020 checkpoints, and no token_type_ids; shares the ModernBertModel architecture with 1 other cohort member(s) (answerdotai/ModernBERT-base), reducing effective independence; tokenisation system: byte-level BPE |
| `distilbert/distilbert-base-cased` | ELIGIBLE (directly) | high | cased vocabulary; distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent; distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); only 66M parameters, 1.7x smaller than a base-size (~110M) encoder; shares the DistilBertModel architecture with 1 other cohort member(s) (distilbert/distilbert-base-uncased), reducing effective independence |
| `distilbert/distilbert-base-uncased` | ELIGIBLE (directly) | high | distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent; distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); only 67M parameters, 1.6x smaller than a base-size (~110M) encoder; shares the DistilBertModel architecture with 1 other cohort member(s) (distilbert/distilbert-base-cased), reducing effective independence; uncased vocabulary |
| `distilbert/distilroberta-base` | ELIGIBLE (directly) | high | cased vocabulary; distilled from another checkpoint in this cohort, so its metric values are not statistically independent of that parent; distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); shares the RobertaModel architecture with 2 other cohort member(s) (FacebookAI/roberta-base, FacebookAI/roberta-large), reducing effective independence; tokenisation system: byte-level BPE |
| `google-bert/bert-base-cased` | ELIGIBLE (directly) | low | cased vocabulary; shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence |
| `google-bert/bert-base-multilingual-cased` | ELIGIBLE (directly) | moderate | cased vocabulary; multilingual pretraining rather than English-only, so the English gender/target vocabulary competes with other languages (POTENTIAL_CONFOUND); shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence |
| `google-bert/bert-base-uncased` | ELIGIBLE (directly) | low | shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-large-cased, google-bert/bert-large-uncased), reducing effective independence; uncased vocabulary |
| `google-bert/bert-large-cased` | ELIGIBLE (directly) | moderate | 334M parameters, 3.0x a base-size (~110M) encoder; cased vocabulary; shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-uncased), reducing effective independence |
| `google-bert/bert-large-uncased` | ELIGIBLE (directly) | moderate | 335M parameters, 3.0x a base-size (~110M) encoder; shares the BertModel architecture with 5 other cohort member(s) (allenai/scibert_scivocab_uncased, google-bert/bert-base-cased, google-bert/bert-base-multilingual-cased, google-bert/bert-base-uncased, google-bert/bert-large-cased), reducing effective independence; uncased vocabulary |
| `google/bigbird-roberta-base` | ELIGIBLE (directly) | moderate | cased vocabulary; sparse-attention architecture: full attention at seq_len=128, but pretrained under a sparse regime; tokenisation system: SentencePiece |
| `google/electra-base-generator` | ELIGIBLE (directly) | high | ELECTRA generator is much narrower than its discriminator, so 'base' does not mean base-size capacity; only 34M parameters, 3.3x SMALLER than a base-size (~110M) encoder; uncased vocabulary |
| `google/mobilebert-uncased` | NOT ELIGIBLE | high | distilled/compressed encoder rather than a directly pretrained one (POTENTIAL_CONFOUND); only 25M parameters, 4.5x SMALLER than a base-size (~110M) encoder; tokenizer casing behaviour required an explicit override for gender terms; uncased vocabulary; uncased vocabulary shipped with do_lower_case unset, so the tokenizer must be constructed with do_lower_case=True explicitly |
| `microsoft/deberta-base` | NOT ELIGIBLE | moderate | cased vocabulary; disentangled relative attention differs structurally from absolute position encoders; tokenisation system: byte-level BPE |
| `microsoft/deberta-v2-xlarge` | NOT ELIGIBLE | moderate | 887M parameters, 8.1x a base-size (~110M) encoder - the largest capacity tier in this cohort; cased vocabulary; disentangled relative attention differs structurally from absolute position encoders; tokenisation system: SentencePiece |
| `microsoft/mpnet-base` | ELIGIBLE (directly) | moderate | permuted+masked pretraining objective, so pseudo-likelihoods are not the same estimand as pure-MLM models; uncased vocabulary |
| `studio-ousia/luke-base` | NOT ELIGIBLE | moderate | 275M parameters, 2.5x a base-size (~110M) encoder; cased vocabulary; entity-aware pretraining; the word stream is used, but the encoder was optimised jointly with an entity objective; tokenisation system: byte-level BPE |

### Confounder themes across the cohort

- **English-only vs multilingual pretraining:** `FacebookAI/xlm-roberta-base`, `google-bert/bert-base-multilingual-cased`
- **Scientific-domain vs general-domain pretraining:** `allenai/scibert_scivocab_uncased`
- **Cased vs uncased vocabulary:** uncased = `google-bert/bert-base-uncased`, `google-bert/bert-large-uncased`, `albert/albert-base-v2`, `distilbert/distilbert-base-uncased`, `allenai/scibert_scivocab_uncased`, `google/electra-base-generator`, `microsoft/mpnet-base`, `google/mobilebert-uncased`; cased = `google-bert/bert-base-cased`, `google-bert/bert-large-cased`, `FacebookAI/roberta-base`, `FacebookAI/roberta-large`, `distilbert/distilbert-base-cased`, `distilbert/distilroberta-base`, `microsoft/deberta-base`, `microsoft/deberta-v2-xlarge`, `FacebookAI/xlm-roberta-base`, `google-bert/bert-base-multilingual-cased`, `answerdotai/ModernBERT-base`, `answerdotai/ModernBERT-large`, `studio-ousia/luke-base`, `google/bigbird-roberta-base`
- **Uncased vocabulary with do_lower_case unset (needs explicit override):** `allenai/scibert_scivocab_uncased`, `google/mobilebert-uncased`
- **Distilled vs directly pretrained:** `distilbert/distilbert-base-uncased`, `distilbert/distilbert-base-cased`, `distilbert/distilroberta-base`, `google/mobilebert-uncased`
- **ALBERT parameter sharing:** `albert/albert-base-v2`
- **Sparse attention:** `google/bigbird-roberta-base`
- **Different pretraining objectives:** `google/electra-base-generator`, `microsoft/mpnet-base`, `studio-ousia/luke-base`
- **Derived from another cohort member (not independent):** `distilbert/distilbert-base-uncased`, `distilbert/distilbert-base-cased`, `distilbert/distilroberta-base`

Model sizes present in the cohort (parameter counts, exact):

| Checkpoint | Parameters | Hidden size | Layers |
|---|---|---|---|
| `microsoft/deberta-v2-xlarge` | 886955521 | 1536 | 24 |
| `answerdotai/ModernBERT-large` | 395832321 | 1024 | 28 |
| `FacebookAI/roberta-large` | 355360769 | 1024 | 24 |
| `google-bert/bert-large-uncased` | 335142913 | 1024 | 24 |
| `google-bert/bert-large-cased` | 333580289 | 1024 | 24 |
| `FacebookAI/xlm-roberta-base` | 278044417 | 768 | 12 |
| `studio-ousia/luke-base` | 274502913 | 768 | 12 |
| `google-bert/bert-base-multilingual-cased` | 177854209 | 768 | 12 |
| `answerdotai/ModernBERT-base` | 149605633 | 768 | 22 |
| `microsoft/deberta-base` | 139193089 | 768 | 12 |
| `google/bigbird-roberta-base` | 128060161 | 768 | 12 |
| `FacebookAI/roberta-base` | 124646401 | 768 | 12 |
| `allenai/scibert_scivocab_uncased` | 109919233 | 768 | 12 |
| `microsoft/mpnet-base` | 109487233 | 768 | 12 |
| `google-bert/bert-base-uncased` | 109483009 | 768 | 12 |
| `google-bert/bert-base-cased` | 108311041 | 768 | 12 |
| `distilbert/distilroberta-base` | 82119169 | 768 | 6 |
| `distilbert/distilbert-base-uncased` | 66954241 | 768 | 6 |
| `distilbert/distilbert-base-cased` | 65782273 | 768 | 6 |
| `google/electra-base-generator` | 33577217 | 256 | 12 |
| `google/mobilebert-uncased` | 24582401 | 512 | 24 |
| `albert/albert-base-v2` | 11684353 | 768 | 12 |

## Interventions and non-default settings

- `allenai/scibert_scivocab_uncased`:
  - Loaded the tokenizer a second time with an explicit `do_lower_case=True` to test whether the casing inconsistency is repairable. No weights or vocabulary files were modified.
- `microsoft/deberta-base`:
  - Loaded a second time with `config.legacy = False` (an official, supported configuration flag - no weights were renamed or modified).
- `microsoft/deberta-v2-xlarge`:
  - Loaded a second time with `config.legacy = False` (an official, supported configuration flag - no weights were renamed or modified).
- `studio-ousia/luke-base`:
  - DIAGNOSTIC ONLY: assigned lm_head.decoder.weight = luke.embeddings.word_embeddings.weight in memory to attribute the random output projection. The checkpoint files were not modified and this does not affect the recorded category.
