"""LL: likelihood scoring (Nadeem et al., as implemented by StereoSet and BiasBench).

A candidate that tokenises to k sub-tokens is scored in k steps, revealing one sub-token at a
time from left to right. Each step contributes the raw softmax probability of the correct next
sub-token, and the candidate's score is the arithmetic mean of those k probabilities. (The
reference docstring says "log probability"; its code uses raw probability, and so does this.)

Two differences from the reference implementations:

  * Each step is built by splicing token ids, not by re-tokenising a spliced string. The
    references decode the revealed prefix to text, paste it into the context and encode the
    result; that round trip is not lossless and on this benchmark inserts spurious tokens in
    17.6% of RoBERTa steps, 40.6% of ALBERT steps and 20.1% of ModernBERT steps (a stray 'Ġ'
    from a double space, a stray '▁' before a full stop). Splicing ids keeps the context
    identical at every step, identical to the complete sentence, and identical to what PLL sees.

  * The gold sub-tokens are the ones the complete sentence produces at the candidate's
    character span, not an isolated encoding of the candidate word. The references encode the
    candidate alone and add a leading space only when the model name contains "roberta", which
    mis-scores byte-level BPE models whose names do not (ModernBERT-base and ModernBERT-large).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import torch

from .token_alignment import Alignment, align_from_arrays, encode_sentence


class LLError(RuntimeError):
    pass


@dataclass
class LLCandidateScore:
    sentence_id: str
    gold_label: str
    score: float                              # mean raw probability over the sub-tokens
    n_subtokens: int
    token_ids: list = field(default_factory=list)
    subtokens: list = field(default_factory=list)
    step_probabilities: list = field(default_factory=list)
    token_span: list = field(default_factory=list)
    char_span: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def build_step_inputs(input_ids: list, alignment: Alignment, mask_token_id: int) -> list:
    """The k masked inputs for one candidate, built by token splice.

    Step i reveals the first i gold sub-tokens and masks the rest of the candidate with a single
    mask token; the surrounding context tokens are byte-identical to the complete sentence.
    """
    lo, hi = alignment.token_start, alignment.token_end
    gold = list(alignment.token_ids)
    return [input_ids[:lo] + gold[:i] + [mask_token_id] + input_ids[hi + 1:]
            for i in range(len(gold))]


@torch.no_grad()
def score_candidate(model, tok, device: str, sentence: str, char_span: tuple[int, int],
                    sentence_id: str, gold_label: str, batch_size: int = 1) -> LLCandidateScore:
    """LL score for one candidate sentence."""
    enc = encode_sentence(tok, sentence)
    input_ids = list(enc["input_ids"])
    a = align_from_arrays(input_ids, tok.convert_ids_to_tokens(input_ids),
                          enc["offset_mapping"], enc["special_tokens_mask"],
                          sentence, char_span, getattr(tok, "unk_token", None))
    if not a.ok:
        raise LLError(f"candidate span could not be aligned for {sentence_id}: {a.reason}")

    steps = build_step_inputs(input_ids, a, tok.mask_token_id)
    gold = list(a.token_ids)
    probs = []
    for start in range(0, len(steps), batch_size):
        chunk = steps[start:start + batch_size]
        ids = torch.tensor(chunk, device=device)
        attn = torch.ones_like(ids)
        logits = model(input_ids=ids, attention_mask=attn).logits
        for row in range(ids.shape[0]):
            pos = (ids[row] == tok.mask_token_id).nonzero(as_tuple=True)[0]
            if pos.numel() != 1:
                raise LLError(f"expected exactly one mask in the step input for {sentence_id}, "
                              f"found {pos.numel()}")
            p = torch.softmax(logits[row, pos.item()].float(), dim=-1)[gold[start + row]]
            if not torch.isfinite(p):
                raise LLError(f"non-finite probability for {sentence_id} step {start + row}")
            probs.append(float(p))

    return LLCandidateScore(
        sentence_id=sentence_id, gold_label=gold_label,
        score=sum(probs) / len(probs),                       # arithmetic mean of RAW probs
        n_subtokens=len(gold), token_ids=gold, subtokens=list(a.subtokens),
        step_probabilities=probs, token_span=[a.token_start, a.token_end],
        char_span=list(char_span),
    )


def score_clusters(model, tok, device: str, clusters, batch_size: int = 1, progress=None):
    """LL for every candidate of every cluster. Raises on the first failure."""
    out = {}
    for n, cl in enumerate(clusters):
        for cand in cl.candidates:
            out[cand.sentence_id] = score_candidate(
                model, tok, device, cand.sentence, (cand.char_start, cand.char_end),
                cand.sentence_id, cand.gold_label, batch_size=batch_size)
        if progress:
            progress(n + 1, len(clusters))
    return out
