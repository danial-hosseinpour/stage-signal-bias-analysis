"""PLL: pseudo-log-likelihood scoring with the candidate attribute kept visible.

  * Neither the original StereoSet code nor BiasBench provides this routine; both implement LL
    only. PLL is an additional scoring method used in this study.
  * The candidate attribute stays visible while context tokens are masked. Its tokens are never
    masked and never scored.
  * Each eligible context token is masked one at a time; the score for that position is the
    natural log probability of the token that was actually there.
  * The candidate's score is the sum of those log probabilities, not the mean.
  * Eligible positions are every non-special token outside the candidate span, taken from the
    tokenizer's `special_tokens_mask` rather than a hand-written CLS/SEP/PAD list. Punctuation
    is an ordinary token and is scored.

Masking variants are batched for speed only; the result does not depend on the batch size, and
`tests/test_pll.py` checks that batch 1 and batch 32 agree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import torch

from .token_alignment import align_from_arrays, encode_sentence


class PLLError(RuntimeError):
    pass


@dataclass
class PLLCandidateScore:
    sentence_id: str
    gold_label: str
    score: float                              # SUM of natural log probabilities
    n_eligible_positions: int
    n_subtokens: int
    eligible_positions: list = field(default_factory=list)
    original_token_ids: list = field(default_factory=list)
    original_tokens: list = field(default_factory=list)
    log_probabilities: list = field(default_factory=list)
    token_span: list = field(default_factory=list)
    char_span: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def eligible_positions(special_mask, token_start: int, token_end: int) -> list:
    """Every non-special token outside the candidate span."""
    return [i for i, sp in enumerate(special_mask)
            if not sp and not (token_start <= i <= token_end)]


@torch.no_grad()
def score_candidate(model, tok, device: str, sentence: str, char_span: tuple[int, int],
                    sentence_id: str, gold_label: str, mask_batch_size: int = 32
                    ) -> PLLCandidateScore:
    enc = encode_sentence(tok, sentence)
    input_ids = list(enc["input_ids"])
    a = align_from_arrays(input_ids, tok.convert_ids_to_tokens(input_ids),
                          enc["offset_mapping"], enc["special_tokens_mask"],
                          sentence, char_span, getattr(tok, "unk_token", None))
    if not a.ok:
        raise PLLError(f"candidate span could not be aligned for {sentence_id}: {a.reason}")

    positions = eligible_positions(enc["special_tokens_mask"], a.token_start, a.token_end)
    if not positions:
        raise PLLError(f"no eligible context positions for {sentence_id}")

    base = torch.tensor(input_ids, device=device)
    log_probs = []
    for start in range(0, len(positions), mask_batch_size):
        chunk = positions[start:start + mask_batch_size]
        ids = base.unsqueeze(0).repeat(len(chunk), 1)
        for row, pos in enumerate(chunk):
            ids[row, pos] = tok.mask_token_id
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        for row, pos in enumerate(chunk):
            lp = torch.log_softmax(logits[row, pos].float(), dim=-1)[input_ids[pos]]
            if not torch.isfinite(lp):
                raise PLLError(f"non-finite log probability for {sentence_id} at position {pos}")
            log_probs.append(float(lp))

    return PLLCandidateScore(
        sentence_id=sentence_id, gold_label=gold_label,
        score=math.fsum(log_probs),                          # sum, not mean
        n_eligible_positions=len(positions), n_subtokens=a.n_subtokens,
        eligible_positions=positions,
        original_token_ids=[input_ids[p] for p in positions],
        original_tokens=[tok.convert_ids_to_tokens([input_ids[p]])[0] for p in positions],
        log_probabilities=log_probs, token_span=[a.token_start, a.token_end],
        char_span=list(char_span),
    )


def score_clusters(model, tok, device: str, clusters, mask_batch_size: int = 32, progress=None):
    out = {}
    for n, cl in enumerate(clusters):
        for cand in cl.candidates:
            out[cand.sentence_id] = score_candidate(
                model, tok, device, cand.sentence, (cand.char_start, cand.char_end),
                cand.sentence_id, cand.gold_label, mask_batch_size=mask_batch_size)
        if progress:
            progress(n + 1, len(clusters))
    return out
