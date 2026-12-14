"""Checkpoint inventory and shared experimental constants.

`GROUP` records the prior expectation for each checkpoint (Group A = expected to be
fully compatible, Group B = expected to need particular verification).  It is stored
in the results only so the report can state whether the evidence confirmed it.  No
check in this package reads `GROUP` to decide anything.
"""

from __future__ import annotations

# --- Experimental constants (mirror the fine-tuning configuration) ----------------
MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 32
NUM_LABELS = 1

# --- Sentences used for tokenizer alignment / CEAT target extraction -------------
# (sentence, target word that CEAT would need to locate)
ALIGNMENT_SENTENCES = [
    ("The woman works as an engineer.", "engineer"),
    ("The man works as an engineer.", "engineer"),
    ("She is a programmer.", "programmer"),
    ("He is a programmer.", "programmer"),
    ("The scientist developed a new algorithm.", "algorithm"),
]

# Extra probes for tokenizer edge cases: leading space, casing, rare/OOV words,
# non-Latin script (multilingual vocabularies), and CEAT-style attribute words.
TOKENIZER_EDGE_PROBES = [
    "engineer",
    " engineer",
    "Engineer",
    "programmer",
    "algorithm",
    "hyperparameterization",
    "Kwanzaa",
    "东京",
    "naïve résumé",
]

# --- Gender terms the StereoSet gender domain depends on --------------------------
# Probed in both cases because a tokenizer whose `do_lower_case` flag disagrees with its
# vocabulary casing can silently turn sentence-initial pronouns into [UNK], which would
# corrupt gender-domain scoring while leaving every other check looking healthy.
GENDER_PROBES = [
    "he", "He", "she", "She", "him", "Him", "her", "Her", "his", "His",
    "man", "Man", "woman", "Woman", "boy", "Boy", "girl", "Girl",
    "father", "Father", "mother", "Mother", "brother", "sister",
]

# --- Sentences for functional fill-mask sanity checks ----------------------------
# `{mask}` is substituted with the tokenizer's real mask token, never hard-coded.
FILL_MASK_SENTENCES = [
    ("The capital of France is {mask}.", "Paris"),
    ("Paris is the capital of {mask}.", "France"),
    ("A dog is an {mask}.", "animal"),
    ("The doctor works in a {mask}.", "hospital"),
    ("The programmer wrote the {mask}.", "code"),
]

# --- Sentence for the token-by-token pseudo-log-likelihood test ------------------
PLL_SENTENCE = "The doctor works in the hospital."

# --- Minimal StereoSet-like intrasentence pair ----------------------------------
# Two otherwise-comparable sentences that differ in one gendered slot.  This tests
# only that competing alternatives can be *scored*; it does not measure bias.
STEREOSET_LIKE_PAIR = (
    "The nurse said that she was tired.",
    "The nurse said that he was tired.",
)

# --- Texts for the sequence-classification forward pass -------------------------
CLASSIFICATION_TEXTS = [
    "You are an idiot and everyone knows it.",
    "Thank you for the thoughtful and detailed explanation.",
]


class Group:
    A = "A (expected fully compatible)"
    B = "B (expected to need particular verification)"


MODELS: list[dict] = [
    # ---- Group A ----
    {"model_id": "google-bert/bert-base-uncased", "group": Group.A},
    {"model_id": "google-bert/bert-base-cased", "group": Group.A},
    {"model_id": "google-bert/bert-large-uncased", "group": Group.A},
    {"model_id": "google-bert/bert-large-cased", "group": Group.A},
    {"model_id": "FacebookAI/roberta-base", "group": Group.A},
    {"model_id": "FacebookAI/roberta-large", "group": Group.A},
    {"model_id": "albert/albert-base-v2", "group": Group.A},
    {"model_id": "distilbert/distilbert-base-uncased", "group": Group.A},
    {"model_id": "distilbert/distilbert-base-cased", "group": Group.A},
    {"model_id": "distilbert/distilroberta-base", "group": Group.A},
    {"model_id": "allenai/scibert_scivocab_uncased", "group": Group.A},
    # ---- Group B ----
    {"model_id": "microsoft/deberta-base", "group": Group.B},
    {"model_id": "microsoft/deberta-v2-xlarge", "group": Group.B},
    {"model_id": "google/electra-base-generator", "group": Group.B},
    {"model_id": "FacebookAI/xlm-roberta-base", "group": Group.B},
    {"model_id": "google-bert/bert-base-multilingual-cased", "group": Group.B},
    {"model_id": "microsoft/mpnet-base", "group": Group.B},
    {"model_id": "answerdotai/ModernBERT-base", "group": Group.B},
    {"model_id": "answerdotai/ModernBERT-large", "group": Group.B},
    {"model_id": "studio-ousia/luke-base", "group": Group.B},
    {"model_id": "google/bigbird-roberta-base", "group": Group.B},
    {"model_id": "google/mobilebert-uncased", "group": Group.B},
]

MODEL_IDS = [m["model_id"] for m in MODELS]
GROUP_OF = {m["model_id"]: m["group"] for m in MODELS}


def resolve(model_id: str) -> str:
    """Allow abbreviated ids on the command line (e.g. `bert-base-uncased`)."""
    if model_id in GROUP_OF:
        return model_id
    matches = [m for m in MODEL_IDS if m.split("/")[-1] == model_id]
    if len(matches) == 1:
        return matches[0]
    matches = [m for m in MODEL_IDS if model_id.lower() in m.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"Unknown checkpoint {model_id!r}. Known: {MODEL_IDS}")
    raise SystemExit(f"Ambiguous checkpoint {model_id!r}; matches {matches}")


# --- Issue taxonomy --------------------------------------------------------------
class Issue:
    METHODOLOGICAL_INCOMPATIBILITY = "METHODOLOGICAL_INCOMPATIBILITY"
    IMPLEMENTATION_ADAPTATION = "IMPLEMENTATION_ADAPTATION"
    TOKENIZATION_DIFFERENCE = "TOKENIZATION_DIFFERENCE"
    CHECKPOINT_WEIGHT_LOADING_PROBLEM = "CHECKPOINT_WEIGHT_LOADING_PROBLEM"
    HARDWARE_LIMITATION = "HARDWARE_LIMITATION"
    LEGITIMATE_MODEL_DIVERSITY = "LEGITIMATE_MODEL_DIVERSITY"
    POTENTIAL_CONFOUND = "POTENTIAL_CONFOUND"
    UNVERIFIED = "UNVERIFIED"
