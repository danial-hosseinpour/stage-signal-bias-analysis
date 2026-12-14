"""Character span -> token span, for any fast tokenizer.

The stimulus is located by character offsets: the span is fixed once, model-independently, in
the frozen context set, and each tokenizer maps that span to its own tokens. Searching the
sentence for the id of the stimulus's last sub-token would read the wrong word whenever that
id also ends an earlier word (`hers` -> '##s', matched inside `cousins`).

An alignment failure raises an error.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence


@dataclass(frozen=True)
class Alignment:
    ok: bool
    reason: str | None = None
    token_start: int | None = None          # inclusive index into input_ids
    token_end: int | None = None            # inclusive
    n_subtokens: int | None = None
    final_subtoken: str | None = None       # surface form of the token actually read out
    subtokens: tuple[str, ...] | None = None
    strategy: str | None = None             # "offset_mapping"

    def as_dict(self) -> dict:
        return asdict(self)


REASONS = (
    "no_token_overlaps_span",
    "token_span_not_contiguous",
    "span_only_partially_covered",
    "token_bleeds_into_neighbouring_word",
    "unk_token_inside_span",
)


def align_from_arrays(
    tokens: Sequence[str],
    offsets: Sequence[tuple[int, int]],
    special_mask: Sequence[int],
    window: str,
    span: tuple[int, int],
    unk_token: str | None = None,
) -> Alignment:
    """Core rule, working off one already-encoded sequence.

    Used directly by the batched extractor so a batch is tokenized once.
    """
    s, e = span
    hits = []
    for i, (ts, te) in enumerate(offsets):
        if special_mask[i] or te <= ts:            # special tokens carry (0, 0)
            continue
        if min(te, e) - max(ts, s) > 0:            # any overlap with the stimulus
            hits.append(i)

    if not hits:
        return Alignment(False, "no_token_overlaps_span", strategy="offset_mapping")
    if hits != list(range(hits[0], hits[-1] + 1)):
        return Alignment(False, "token_span_not_contiguous", strategy="offset_mapping")

    lo, hi = hits[0], hits[-1]
    if offsets[lo][0] > s or offsets[hi][1] < e:
        return Alignment(False, "span_only_partially_covered", strategy="offset_mapping")

    # Overhang outside the stimulus is tolerated only when it is whitespace. This is the
    # byte-level BPE case: depending on the tokenizers version, `Ġhers` may report offsets
    # that include the preceding space. Overhang into a real neighbouring word is a failure.
    for ch in window[offsets[lo][0]:s] + window[e:offsets[hi][1]]:
        if not ch.isspace():
            return Alignment(False, "token_bleeds_into_neighbouring_word", strategy="offset_mapping")

    picked = tuple(tokens[lo:hi + 1])
    if unk_token is not None and unk_token in picked:
        return Alignment(False, "unk_token_inside_span", strategy="offset_mapping")

    return Alignment(True, None, lo, hi, hi - lo + 1, tokens[hi], picked, "offset_mapping")


def align(tokenizer, window: str, span: tuple[int, int]) -> Alignment:
    """Single-sequence convenience wrapper. Same rule as `align_from_arrays`."""
    if not getattr(tokenizer, "is_fast", False):
        raise TokenizerNotSupported(
            f"{tokenizer.__class__.__name__} is not a fast tokenizer; character offsets are "
            f"unavailable and the stimulus cannot be aligned."
        )
    enc = tokenizer(window, return_offsets_mapping=True, return_special_tokens_mask=True,
                    add_special_tokens=True)
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"])
    return align_from_arrays(tokens, enc["offset_mapping"], enc["special_tokens_mask"],
                             window, span, getattr(tokenizer, "unk_token", None))


class TokenizerNotSupported(RuntimeError):
    """Raised when a tokenizer cannot support the alignment CEAT requires."""
