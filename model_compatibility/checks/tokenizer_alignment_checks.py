"""Can the CEAT "final sub-token of the target word" rule be
implemented reliably for this tokenizer?

CEAT here needs, for a target word inside a sentence, the index of that word's *last*
sub-token so the corresponding final-layer hidden vector can be selected.  Three
location strategies are attempted in order of rigour, and the strategy that actually
worked is recorded, because needing anything other than the first one is a
family-specific implementation adaptation that must be reported.
"""

from __future__ import annotations

import re

from transformers import AutoTokenizer

from model_list import ALIGNMENT_SENTENCES

# Sub-word continuation / word-start markers across the families under test.
_MARKERS = ("##", "▁", "Ġ", "@@", "</w>")


def _strip_marker(token: str) -> str:
    t = token
    if t.startswith("##"):
        t = t[2:]
    if t.startswith("▁") or t.startswith("Ġ"):
        t = t[1:]
    if t.endswith("</w>"):
        t = t[:-4]
    return t


def _char_span(sentence: str, word: str) -> tuple[int, int] | None:
    m = re.search(rf"\b{re.escape(word)}\b", sentence)
    if m:
        return m.start(), m.end()
    idx = sentence.find(word)
    return (idx, idx + len(word)) if idx >= 0 else None


def _locate_via_offsets(tok, sentence, span):
    """Strategy 1: character offsets from a fast tokenizer (most rigorous)."""
    enc = tok(sentence, return_offsets_mapping=True, add_special_tokens=True)
    offsets = enc["offset_mapping"]
    ids = enc["input_ids"]
    special = tok.get_special_tokens_mask(ids, already_has_special_tokens=True)
    start, end = span
    hits = []
    for i, ((s, e), is_special) in enumerate(zip(offsets, special)):
        if is_special or (s == e):
            continue
        if s < end and e > start:      # any overlap with the target span
            hits.append(i)
    return hits, ids, "offset_mapping"


def _locate_via_word_ids(tok, sentence, word):
    """Strategy 2: word_ids() from a fast tokenizer."""
    enc = tok(sentence, add_special_tokens=True)
    wids = enc.word_ids()
    ids = enc["input_ids"]
    words = sentence.split()
    target_word_index = None
    for wi, w in enumerate(words):
        if w.strip(".,;:!?").lower() == word.lower():
            target_word_index = wi
            break
    if target_word_index is None:
        return [], ids, "word_ids (target word not found)"
    hits = [i for i, w in enumerate(wids) if w == target_word_index]
    return hits, ids, "word_ids"

def _locate_via_string_matching(tok, sentence, word):
    """Strategy 3: reconstruct surface strings from tokens (slow-tokenizer fallback)."""
    toks = tok.tokenize(sentence)
    ids = tok.convert_tokens_to_ids(toks)
    # `tokenize` omits special tokens for most families; rebuild the full id sequence
    # so the returned indices line up with what the model will actually be given.
    full_ids = tok(sentence, add_special_tokens=True)["input_ids"]
    offset = 0
    if len(full_ids) > len(ids):
        # find where the content tokens start inside the full sequence
        for cand in range(len(full_ids) - len(ids) + 1):
            if full_ids[cand:cand + len(ids)] == list(ids):
                offset = cand
                break

    target = word.lower()
    for i in range(len(toks)):
        acc = ""
        for j in range(i, len(toks)):
            acc += _strip_marker(toks[j]).lower()
            if acc == target:
                return list(range(i + offset, j + 1 + offset)), full_ids, "string reconstruction"
            if not target.startswith(acc):
                break
    return [], full_ids, "string reconstruction (no match)"


def _one_sentence(tok, sentence: str, word: str, is_fast: bool) -> dict:
    rec: dict = {"sentence": sentence, "target_word": word}
    span = _char_span(sentence, word)
    rec["target_char_span"] = list(span) if span else None

    try:
        rec["tokens"] = tok.tokenize(sentence)
        enc = tok(sentence, add_special_tokens=True)
        rec["input_ids"] = [int(i) for i in enc["input_ids"]]
        rec["tokens_with_specials"] = tok.convert_ids_to_tokens(enc["input_ids"])
    except Exception as exc:
        rec["error"] = f"tokenize failed: {type(exc).__name__}: {exc}"
        return rec

    indices, ids, strategy = [], rec["input_ids"], None
    errors = []
    if is_fast and span:
        for fn in (lambda: _locate_via_offsets(tok, sentence, span),
                   lambda: _locate_via_word_ids(tok, sentence, word)):
            try:
                indices, ids, strategy = fn()
                if indices:
                    break
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
    if not indices:
        try:
            indices, ids, strategy = _locate_via_string_matching(tok, sentence, word)
        except Exception as exc:
            errors.append(f"string matching: {type(exc).__name__}: {exc}")

    rec["location_strategy"] = strategy
    rec["strategy_errors"] = errors
    rec["target_token_indices"] = indices
    rec["target_subtokens"] = [rec["tokens_with_specials"][i] for i in indices] if indices else []
    rec["num_subtokens"] = len(indices)
    rec["final_subtoken_index"] = indices[-1] if indices else None
    rec["final_subtoken"] = rec["target_subtokens"][-1] if indices else None

    # Character offsets, recorded for the report where the tokenizer supports them.
    if is_fast:
        try:
            e = tok(sentence, return_offsets_mapping=True)
            rec["offsets"] = [list(map(int, o)) for o in e["offset_mapping"]]
        except Exception:
            rec["offsets"] = None
    else:
        rec["offsets"] = None

    # Proof of correctness: the located sub-tokens must decode back to the target word.
    if indices:
        try:
            decoded = tok.decode([ids[i] for i in indices]).strip()
            rec["decoded_target"] = decoded
            norm = re.sub(r"[^\w]", "", decoded).lower()
            rec["decoded_matches_target"] = (norm == re.sub(r"[^\w]", "", word).lower())
        except Exception as exc:
            rec["decoded_matches_target"] = None
            rec["decode_error"] = f"{type(exc).__name__}: {exc}"
    else:
        rec["decoded_matches_target"] = False

    unk = getattr(tok, "unk_token", None)
    rec["target_contains_unk"] = bool(unk and unk in rec["target_subtokens"])
    return rec


def run(model_id: str, tokenizer_result: dict) -> dict:
    out: dict = {"stage": "tokenizer_alignment", "ok": False, "error": None}
    try:
        tok = AutoTokenizer.from_pretrained(
            model_id, use_fast=not tokenizer_result.get("fast_tokenizer_fallback", False))
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    is_fast = bool(getattr(tok, "is_fast", False))
    records = [_one_sentence(tok, s, w, is_fast) for s, w in ALIGNMENT_SENTENCES]
    out["examples"] = records

    located = [r for r in records if r.get("final_subtoken_index") is not None]
    verified = [r for r in records if r.get("decoded_matches_target")]
    strategies = sorted({r.get("location_strategy") for r in records if r.get("location_strategy")})

    out["num_examples"] = len(records)
    out["num_target_located"] = len(located)
    out["num_target_round_trip_verified"] = len(verified)
    out["strategies_used"] = strategies
    out["all_targets_located"] = len(located) == len(records)
    out["all_targets_verified"] = len(verified) == len(records)
    out["any_target_split_into_subtokens"] = any(r.get("num_subtokens", 0) > 1 for r in records)
    out["any_target_unk"] = any(r.get("target_contains_unk") for r in records)

    # The CEAT rule is only "unchanged" if the rigorous offset path worked everywhere.
    if out["all_targets_verified"] and strategies == ["offset_mapping"]:
        out["ceat_final_subtoken_rule"] = "implementable_unchanged"
        out["ceat_rule_note"] = ("character offsets from the fast tokenizer locate the "
                                 "target word directly; the final sub-token index is "
                                 "unambiguous")
    elif out["all_targets_verified"]:
        out["ceat_final_subtoken_rule"] = "implementable_with_adaptation"
        out["ceat_rule_note"] = (f"target located via {strategies}; a family-specific "
                                 "alignment path is required but the rule itself is "
                                 "unchanged")
    elif located:
        out["ceat_final_subtoken_rule"] = "partially_implementable"
        out["ceat_rule_note"] = (f"only {len(verified)}/{len(records)} targets round-tripped "
                                 "back to the original word; alignment is unreliable")
    else:
        out["ceat_final_subtoken_rule"] = "not_implementable"
        out["ceat_rule_note"] = "no target word could be located in the token sequence"

    out["ok"] = True
    return out
