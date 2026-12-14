"""CEAT: Contextualized Embedding Association Test (CEAT-6, CEAT-7, CEAT-8).

The same code evaluates a pretrained checkpoint and a fine-tuned checkpoint; only the weights
and the stage label differ.

Modules:

    stimuli.py        the WEAT 6/7/8 word sets
    contexts.py       context pool -> frozen, model-independent context set
    alignment.py      character span -> token span, per tokenizer
    embeddings.py     checkpoint -> one vector per (stimulus, context)
    sampling.py       seeded context draws, shared by all checkpoints
    effect_size.py    WEAT association and effect size
    random_effects.py DerSimonian-Laird combination -> CES, variance, z, p
    diagnostics.py    per-model representation-space diagnostics
    evaluator.py      one checkpoint in, one result record per test out
"""
__all__ = ["stimuli", "contexts", "alignment", "embeddings", "sampling",
           "effect_size", "random_effects", "diagnostics", "evaluator", "schema"]
