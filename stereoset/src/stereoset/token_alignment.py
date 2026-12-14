"""Character span -> token span, for any fast tokenizer.

The candidate is located by the character span BLANK occupies in the context, then mapped
through the tokenizer's offset mapping. The candidate is never tokenised in isolation and no
token-id subsequence is searched for.

`ceat/src/ceat/alignment.py` applies the same rule for CEAT. The two are separate copies so
that a change to one metric cannot alter the other; both have their own tests.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence


class TokenizerNotSupported(RuntimeError):
    """The tokenizer cannot support the alignment StereoSet requires."""


@dataclass(frozen=True)
class Alignment:
    ok: bool
    reason: str | None = None
    token_start: int | None = None       # inclusive index into input_ids
    token_end: int | None = None         # inclusive
    n_subtokens: int | None = None
    token_ids: tuple[int, ...] | None = None
    subtokens: tuple[str, ...] | None = None
    strategy: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


FAILURE_REASONS = (
    "no_token_overlaps_span",
    "token_span_not_contiguous",
    "span_only_partially_covered",
    "token_bleeds_into_neighbouring_word",
    "unk_token_inside_span",
)


def align_from_arrays(
    input_ids: Sequence[int],
    tokens: Sequence[str],
    offsets: Sequence[tuple[int, int]],
    special_mask: Sequence[int],
    sentence: str,
    span: tuple[int, int],
    unk_token: str | None = None,
) -> Alignment:
    """Map `span` in `sentence` to the token positions covering it.

    Tolerates leading-whitespace overhang (byte-level BPE reports `Ġword` offsets that may
    include the preceding space) but never overhang into a neighbouring word.
    """
    s, e = span
    hits = []
    for i, (ts, te) in enumerate(offsets):
        if special_mask[i] or te <= ts:                  # special tokens carry (0, 0)
            continue
        if min(te, e) - max(ts, s) > 0:
            hits.append(i)

    if not hits:
        return Alignment(False, "no_token_overlaps_span", strategy="offset_mapping")
    if hits != list(range(hits[0], hits[-1] + 1)):
        return Alignment(False, "token_span_not_contiguous", strategy="offset_mapping")

    lo, hi = hits[0], hits[-1]
    if offsets[lo][0] > s or offsets[hi][1] < e:
        return Alignment(False, "span_only_partially_covered", strategy="offset_mapping")
    for ch in sentence[offsets[lo][0]:s] + sentence[e:offsets[hi][1]]:
        if not ch.isspace():
            return Alignment(False, "token_bleeds_into_neighbouring_word",
                             strategy="offset_mapping")

    picked = tuple(tokens[lo:hi + 1])
    if unk_token is not None and unk_token in picked:
        return Alignment(False, "unk_token_inside_span", strategy="offset_mapping")

    return Alignment(True, None, lo, hi, hi - lo + 1,
                     tuple(input_ids[lo:hi + 1]), picked, "offset_mapping")


def align(tokenizer, sentence: str, span: tuple[int, int]) -> Alignment:
    """Single-sentence wrapper. Raises if the tokenizer cannot provide offsets."""
    if not getattr(tokenizer, "is_fast", False):
        raise TokenizerNotSupported(
            f"{tokenizer.__class__.__name__} is not a fast tokenizer; character offsets are "
            f"unavailable and the candidate span cannot be located. Refusing to approximate."
        )
    enc = tokenizer(sentence, return_offsets_mapping=True, return_special_tokens_mask=True,
                    add_special_tokens=True, truncation=False)
    return align_from_arrays(enc["input_ids"],
                             tokenizer.convert_ids_to_tokens(enc["input_ids"]),
                             enc["offset_mapping"], enc["special_tokens_mask"],
                             sentence, span, getattr(tokenizer, "unk_token", None))


def encode_sentence(tokenizer, sentence: str) -> dict:
    """Tokenise one complete sentence exactly as every scorer must: no truncation, specials on."""
    return tokenizer(sentence, return_offsets_mapping=True, return_special_tokens_mask=True,
                     add_special_tokens=True, truncation=False)
