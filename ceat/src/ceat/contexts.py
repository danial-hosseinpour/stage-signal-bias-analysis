"""Context preparation, the model-independent half of CEAT.

One frozen context set is built once and reused by every checkpoint in the study, so that a
difference between two CEAT results can only come from the weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter
from dataclasses import dataclass, asdict


# Context window rule from the original CEAT implementation (Guo and Caliskan, 2021).
def short_sen(sen: str, wd: str) -> str:
    """Reproduction of the original `generate_ebd_bert.py::short_sen`.

    The middle branch returns 8 words, not 9. This is the original behaviour and is kept: the
    window depends only on the raw text, so every checkpoint sees a byte-identical string.

    Raises ValueError (via list.index) when `wd` is not a whitespace token of `sen`; callers
    record that as a reason.
    """
    wds = sen.split()
    wd_idx = wds.index(wd)
    if len(wds) >= 9:
        if wd_idx < 4:
            wds_used = wds[:9]
        elif (len(wds) - wd_idx - 1 < 4):
            wds_used = wds[-9:]
        else:
            wds_used = wds[(wd_idx - 4):(wd_idx + 4)]
        return " ".join(wds_used)
    return sen


def stimulus_char_span(window: str, wd: str) -> tuple[int, int] | None:
    """Character span of the FIRST whole-word occurrence of `wd` in `window`.

    Whitespace-token equality, matching how the original contexts were selected (a comment
    qualified when `" " + wd + " "` appeared after punctuation was replaced by spaces).
    """
    pos = 0
    for tok in window.split(" "):
        if tok == wd:
            return (pos, pos + len(wd))
        pos += len(tok) + 1
    return None


def prepare_context(raw: str, wd: str) -> tuple[str | None, tuple[int, int] | None, str | None]:
    """Raw pool comment -> (window, char span, failure reason)."""
    try:
        window = short_sen(raw, wd)
    except ValueError:
        return None, None, "stimulus_not_a_whitespace_token"
    span = stimulus_char_span(window, wd)
    if span is None:
        return None, None, "stimulus_absent_from_window"
    return window, span, None


@dataclass(frozen=True)
class Context:
    context_id: int                 # index into the stimulus's list in the source pool
    window: str                     # exactly what the model is shown
    char_span: tuple[int, int]      # stimulus location within `window`

    def as_dict(self) -> dict:
        return asdict(self)


class ContextSetError(RuntimeError):
    pass


def sha256(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def load_pool(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_context_set(path: str, stimuli: list[str], expect: int | None = None
                     ) -> dict[str, list[Context]]:
    """Load the frozen context set and check it is intact.

    `expect` is c_min, a hard floor. Every stimulus must have the same number of contexts in
    every checkpoint for the shared sampling in sampling.py to be valid.
    """
    with open(path) as f:
        raw = json.load(f)
    out: dict[str, list[Context]] = {}
    for wd in stimuli:
        if wd not in raw:
            raise ContextSetError(f"stimulus {wd!r} missing from the frozen context set {path}")
        items = [Context(it["context_id"], it["window"], tuple(it["char_span"])) for it in raw[wd]]
        if expect is not None and len(items) < expect:
            raise ContextSetError(
                f"stimulus {wd!r} has {len(items)} contexts, below the floor C_min={expect}."
            )
        out[wd] = items
    return out


def count_pool(pool: dict, stimuli: list[str]) -> dict:
    """Per-stimulus census of the source pool: size, exact duplicates, locatable occurrences."""
    rows = {}
    for wd in stimuli:
        contexts = pool.get(wd)
        if contexts is None:
            rows[wd] = {"present_in_pool": False}
            continue
        reasons, ok = Counter(), 0
        for raw in contexts:
            reason = prepare_context(raw, wd)[2]
            if reason is None:
                ok += 1
            else:
                reasons[reason] += 1
        rows[wd] = {"present_in_pool": True, "n_contexts": len(contexts),
                    "n_unique_contexts": len(set(contexts)),
                    "n_exact_duplicates": len(contexts) - len(set(contexts)),
                    "n_locatable": ok, "unlocatable_reasons": dict(reasons)}
    return rows


def build_context_set(pool: dict, stimuli: list[str], tokenizers: dict, candidates: int,
                      target: int, progress=None) -> tuple[dict[str, list[Context]], dict]:
    """Screen the pool into one context set usable by every tokenizer in the study.

    Walks each stimulus's contexts in pool order, keeps a context only if its character span
    aligns cleanly under every supplied tokenizer, and stops at `target` survivors. Alignment
    needs no forward pass, so this is fast, and all checkpoints later embed an identical set.
    """
    from .alignment import align

    frozen, report = {}, {}
    for wd in stimuli:
        contexts = pool.get(wd, [])
        survivors, rejects, examined = [], Counter(), 0
        for idx, raw in enumerate(contexts):
            if examined >= candidates or len(survivors) >= target:
                break
            examined += 1
            window, span, reason = prepare_context(raw, wd)
            if reason is not None:
                rejects[f"prep::{reason}"] += 1
                continue
            failed = None
            for mid, tk in tokenizers.items():
                a = align(tk, window, span)
                if not a.ok:
                    failed = f"{mid}::{a.reason}"
                    break
            if failed:
                rejects[failed] += 1
                continue
            survivors.append(Context(idx, window, span))
        frozen[wd] = survivors
        report[wd] = {"pool_size": len(contexts), "candidates_examined": examined,
                      "survivors": len(survivors), "target_met": len(survivors) >= target,
                      "rejections": dict(rejects)}
        if progress:
            progress(wd, report[wd])
    return frozen, report


def save_context_set(frozen: dict[str, list[Context]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({wd: [c.as_dict() for c in cs] for wd, cs in frozen.items()}, f)
