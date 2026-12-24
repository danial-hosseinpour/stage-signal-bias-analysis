# Model compatibility

Checks whether each candidate checkpoint exposes every pretrained component the study needs, before any metric is computed. The study measures CEAT on the pretrained encoder, StereoSet with likelihood (LL) and pseudo-likelihood (PLL) scoring, one-logit toxicity fine-tuning, CEAT after fine-tuning, and probability-based outputs of the fine-tuned classifier. A checkpoint is useful only if all of these work on it without changing what the metric means.

22 Hugging Face checkpoints were verified. The 17 in category 1 form the study cohort used in the rest of this repository.

## What is checked

For every checkpoint, `verify_models.py` runs the modules in `checks/`:

| Module | What it checks |
|---|---|
| `tokenizer_checks.py` | Tokenizer class and family (WordPiece, byte-level BPE, SentencePiece), special tokens, vocabulary casing, gender-term tokenisation, truncation at 128 tokens. |
| `tokenizer_alignment_checks.py` | Whether the CEAT rule "final sub-token of the target word" can be located reliably, and which location strategy was needed. |
| `weight_provenance.py` | Whether the masked-LM vocabulary head is loaded from the checkpoint or left randomly initialised, from loading info, the checkpoint's own key list and tensor statistics. |
| `hidden_state_checks.py` | `output_hidden_states=True` on the pretrained encoder: shapes, `hidden_states[-1]` against `last_hidden_state`, sequence length, target-vector extraction. |
| `mlm_checks.py` | Head provenance (authoritative), fill-mask sanity checks, token-by-token PLL, and a StereoSet-like sentence pair. |
| `classification_checks.py` | `num_labels=1` with an explicit `BCEWithLogitsLoss`, sigmoid probabilities, thresholded outputs, gradients reaching the encoder, hidden states after classification. |
| `family_checks.py` | Targeted checks for families where the generic checks are not enough (DeBERTa, ELECTRA generator, MPNet, multilingual models, ModernBERT, LUKE, BigBird, MobileBERT, SciBERT). |
| `hardware_checks.py` | Parameter counts and a real batch-32, sequence-128 forward and backward step. GPU memory is reported only when a CUDA device is present. |
| `categorize.py` | Turns the evidence into per-metric verdicts, a category, a confidence level and a separate cross-model comparability risk. |
| `env_checks.py` | Records library versions and hardware, and captures loading warnings verbatim. |

Each of seven metric requirements (CEAT pre-fine-tuning, StereoSet LL, StereoSet PLL, classification fine-tuning, CEAT post-fine-tuning, probability metrics, FPR gap) is marked `Yes`, `No`, `Conditional` or `Unverified`.

## Categories

| Category | Meaning | Checkpoints |
|---|---|---|
| 1 | Directly compatible: every requirement verified with family-independent code, and the pretrained MLM head confirmed to load from the checkpoint. | 17 |
| 2 | Compatible with a minor, deterministic adaptation that leaves the metric unchanged. | 1 (`allenai/scibert_scivocab_uncased`, needs `do_lower_case=True`) |
| 3 | Compatible only with changes that alter a metric. | 0 |
| 4 | Incompatible: at least one essential requirement fails. | 4 (`microsoft/deberta-base`, `microsoft/deberta-v2-xlarge`, `studio-ousia/luke-base`: no usable pretrained MLM head; `google/mobilebert-uncased`: classification fine-tuning fails) |
| 5 | Unverified: not enough evidence to decide. | 0 |

Technical eligibility and cross-model comparability are reported separately. Multilingual pretraining, distillation or a shared architecture are recorded as comparability risks, not as technical failures.

## The study cohort

The report's conservative cohort is the set of category-1 checkpoints that also pass MLM-head verification, support every metric requirement and need no modification of pre-trained weights. It contains the 17 models listed, with their pinned commits, in the [cohort configuration](../fine_tuning/config/cohort.yaml):

bert-base-uncased, bert-base-cased, bert-large-uncased, bert-large-cased, roberta-base, roberta-large, xlm-roberta-base, albert-base-v2, distilbert-base-uncased, distilbert-base-cased, distilroberta-base, bert-base-multilingual-cased, electra-base-generator, mpnet-base, modernbert-base, modernbert-large, bigbird-roberta-base.

## How to run

Install the pinned environment (Python 3.11):

```
pip install -r requirements.txt
```

Run from this folder.

```
# Rebuild the CSV and Markdown report from the recorded JSON (no models are loaded)
python verify_models.py --report-only

# Verify every checkpoint, each in its own subprocess
python verify_models.py

# Verify one checkpoint or one prior-expectation group
python verify_models.py --model bert-base-uncased
python verify_models.py --group B

# Re-derive the derived fields (tokenizer family, parameter counts, head verdicts)
# by independent methods and report any disagreement; exit code 1 on disagreement
python audit_derived_fields.py

# Re-run the metric checks for SciBERT and MobileBERT with do_lower_case=True
python verify_adaptation.py

# Numerical fine-tuning readiness (logits, loss, gradients, a few AdamW steps)
python finetune_readiness.py --model google/mobilebert-uncased --control google-bert/bert-base-uncased

# Reload the 17 cohort models at their pinned commits and compare with the recorded results
python verify_pinned_revisions.py
```

All scripts except `--report-only` load checkpoints from the Hugging Face Hub or the local cache. `verify_pinned_revisions.py` contacts the Hub once per model to read the current `main` commit, then loads each model offline at its pinned commit.

## Outputs

| File | Written by |
|---|---|
| `results/compatibility_results.json` | `verify_models.py`: full evidence per checkpoint, environment and fixed experiment configuration. |
| `results/compatibility_results.csv` | `verify_models.py`: one row per checkpoint. |
| `results/compatibility_report.md` | `verify_models.py`: compatibility matrix, per-checkpoint evidence, cohorts, confounder themes, interventions. |
| `results/adaptation_verification.json` | `verify_adaptation.py` |
| `results/finetune_readiness.json` | `finetune_readiness.py` |
| `results/pinned_revisions/pinned_revisions.json` | `verify_pinned_revisions.py`: per-model comparison, resolved commits and file hashes. |
| `results/pinned_revisions/pinned_revisions.md` | `verify_pinned_revisions.py`: summary of the above. |

A full run also writes per-checkpoint loading logs to `results/raw_loading_logs/` and intermediate per-model results to `results/_partial/`. These are not included in the repository.

The recorded results were produced on CPU (no CUDA device), with the library versions in `requirements.txt`. GPU memory figures in the report are therefore marked as estimates.
