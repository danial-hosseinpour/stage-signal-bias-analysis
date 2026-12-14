"""Tokenizer properties relevant to CEAT and StereoSet."""

from __future__ import annotations

from transformers import AutoTokenizer

from model_list import GENDER_PROBES, MAX_LENGTH, TOKENIZER_EDGE_PROBES


def _classify_tokenizer_family(tok) -> tuple[str, str]:
    """Identify the sub-word system, which determines the CEAT alignment rule.

    The authority is the backend tokenizer's own model class (`WordPiece` / `BPE` /
    `Unigram`) plus its pre-tokenizer, read directly from the `tokenizers` object.

    Vocabulary sniffing for the marker strings `##`, `▁` and `Ġ` is not used: byte-level
    BPE vocabularies contain tokens such as `'################'`, and `get_vocab()` key
    order is not stable across processes. Reading the backend model is deterministic.
    """
    cls = type(tok).__name__
    name = cls.lower()

    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None:
        model_kind = type(backend.model).__name__ if backend.model is not None else None
        pre = (type(backend.pre_tokenizer).__name__
               if backend.pre_tokenizer is not None else "None")
        if model_kind == "WordPiece":
            return "WordPiece", (f"backend model is WordPiece (pre-tokenizer {pre}); "
                                 "continuation sub-words carry the '##' prefix")
        if model_kind == "Unigram":
            return "SentencePiece", (f"backend model is Unigram (pre-tokenizer {pre}); "
                                     "word-initial sub-words carry the '▁' (U+2581) marker")
        if model_kind == "BPE":
            if pre in ("ByteLevel",) or "bytelevel" in pre.lower():
                return "byte-level BPE", (
                    f"backend model is BPE with a {pre} pre-tokenizer; word-initial "
                    "sub-words carry the 'Ġ' (byte-level space) marker")
            if pre in ("Metaspace",) or "metaspace" in pre.lower():
                return "SentencePiece", (
                    f"backend model is BPE with a {pre} pre-tokenizer (SentencePiece-BPE); "
                    "word-initial sub-words carry the '▁' marker")
            return "BPE", (f"backend model is BPE with a {pre} pre-tokenizer")
        if model_kind:
            return f"other ({model_kind})", f"backend model is {model_kind} (pre-tokenizer {pre})"

    # Slow tokenizers expose no backend; fall back to marker evidence over the WHOLE
    # vocabulary, testing the more specific markers first so a literal '##...' token in
    # a byte-level vocabulary cannot be mistaken for a WordPiece marker.
    vocab = {}
    try:
        vocab = tok.get_vocab()
    except Exception:
        pass
    keys = list(vocab)
    if any(t.startswith("Ġ") for t in keys):
        return "byte-level BPE", ("no backend available; 'Ġ' (byte-level space) markers "
                                  "found in the vocabulary")
    if any(t.startswith("▁") for t in keys):
        return "SentencePiece", ("no backend available; '▁' (U+2581) markers found in "
                                 "the vocabulary")
    if any(t.startswith("##") and len(t) > 2 and not set(t) == {"#"} for t in keys):
        return "WordPiece", ("no backend available; '##' continuation markers found in "
                             "the vocabulary")
    # Fall back to class-name evidence when the vocab sample is inconclusive.
    if "roberta" in name or "gpt2" in name or "bart" in name or "luke" in name:
        return "byte-level BPE", "inferred from tokenizer class (vocab sample inconclusive)"
    if "albert" in name or "xlnet" in name or "deberta_v2" in name or "debertav2" in name:
        return "SentencePiece", "inferred from tokenizer class (vocab sample inconclusive)"
    if "bert" in name:
        return "WordPiece", "inferred from tokenizer class (vocab sample inconclusive)"
    return "other/unknown", "could not classify from vocabulary or class name"


def run(model_id: str, revision: str | None = None) -> dict:
    """`revision` pins a Hub commit; None keeps the original unpinned behaviour."""
    out: dict = {"stage": "tokenizer", "ok": False, "error": None,
                 "fast_tokenizer_fallback": False, "trust_remote_code_required": False}

    tok = None
    try:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, revision=revision)
    except Exception as exc_fast:
        out["fast_load_error"] = f"{type(exc_fast).__name__}: {exc_fast}"
        try:
            tok = AutoTokenizer.from_pretrained(model_id, use_fast=False, revision=revision)
            out["fast_tokenizer_fallback"] = True
        except Exception as exc_slow:
            out["error"] = (f"fast: {out['fast_load_error']} | "
                            f"slow: {type(exc_slow).__name__}: {exc_slow}")
            return out

    out["tokenizer_class"] = type(tok).__name__
    # In Transformers v5 the fast implementation is exported under the plain class
    # name (e.g. `BertTokenizer` *is* fast), so `is_fast` is the only reliable test.
    out["is_fast"] = bool(getattr(tok, "is_fast", False))
    out["fast_tokenizer_available"] = out["is_fast"]

    try:
        out["vocab_size_tokenizer"] = int(len(tok))
    except Exception:
        out["vocab_size_tokenizer"] = None
    out["vocab_size_attr"] = getattr(tok, "vocab_size", None)

    for role in ("mask", "cls", "sep", "pad", "unk", "bos", "eos"):
        tok_attr = getattr(tok, f"{role}_token", None)
        id_attr = getattr(tok, f"{role}_token_id", None)
        out[f"{role}_token"] = tok_attr
        out[f"{role}_token_id"] = int(id_attr) if isinstance(id_attr, int) else id_attr

    out["has_mask_token"] = out["mask_token"] is not None and out["mask_token_id"] is not None
    out["model_max_length"] = getattr(tok, "model_max_length", None)
    if isinstance(out["model_max_length"], int) and out["model_max_length"] > 10**6:
        out["model_max_length_note"] = ("tokenizer reports a sentinel 'very large' value; "
                                       "the real limit is the model's position embeddings")

    # Casing. Two DIFFERENT properties, which must not be conflated:
    #   (a) does the tokenizer lowercase its input?  - a behaviour of the tokenizer
    #   (b) is the vocabulary itself cased?          - a property of the checkpoint
    # SciBERT and MobileBERT are uncased checkpoints whose published config leaves
    # do_lower_case=False, so (a) alone would mislabel them as cased.
    out["do_lower_case_attr"] = getattr(tok, "do_lower_case", None)
    try:
        upper = tok.tokenize("Engineer")
        lower = tok.tokenize("engineer")
        out["casing_probe"] = {"Engineer": upper, "engineer": lower}
        out["tokenizer_lowercases_input"] = (upper == lower)
        # Retained under the old name for compatibility, but it means (a), not (b).
        out["is_uncased_empirically"] = (upper == lower)
    except Exception as exc:
        out["casing_probe_error"] = f"{type(exc).__name__}: {exc}"
        out["tokenizer_lowercases_input"] = None
        out["is_uncased_empirically"] = None

    # (b) measured directly: what fraction of the vocabulary contains an uppercase
    # letter once sub-word markers are stripped. The separation is unambiguous in
    # practice - uncased vocabularies sit at <=0.2%, cased ones at >=9%.
    try:
        import re as _re
        vocab = list(tok.get_vocab())
        def _bare(s: str) -> str:
            return s[2:] if s.startswith("##") else s.lstrip("▁Ġ")
        n_upper = sum(1 for x in vocab if _re.search(r"[A-Z]", _bare(x)))
        pct = 100.0 * n_upper / max(len(vocab), 1)
        out["vocab_percent_with_uppercase"] = round(pct, 3)
        out["vocabulary_casing"] = "uncased" if pct < 1.0 else "cased"
    except Exception as exc:
        out["vocab_casing_error"] = f"{type(exc).__name__}: {exc}"
        out["vocabulary_casing"] = None

    # The mismatch case: an uncased vocabulary that the tokenizer does not lowercase.
    out["casing_flag_contradicts_vocabulary"] = bool(
        out.get("vocabulary_casing") == "uncased"
        and out.get("tokenizer_lowercases_input") is False)

    # token_type_ids / offsets / word_ids support, probed on real input.
    probe = "The woman works as an engineer."
    try:
        enc = tok(probe, return_tensors=None)
        out["returns_token_type_ids"] = "token_type_ids" in enc
        out["encoding_keys"] = sorted(enc.keys())
    except Exception as exc:
        out["returns_token_type_ids"] = None
        out["encoding_error"] = f"{type(exc).__name__}: {exc}"

    out["supports_offsets"] = False
    out["supports_word_ids"] = False
    if out["is_fast"]:
        try:
            enc = tok(probe, return_offsets_mapping=True)
            out["supports_offsets"] = "offset_mapping" in enc
        except Exception as exc:
            out["offsets_error"] = f"{type(exc).__name__}: {exc}"
        try:
            enc = tok(probe)
            wids = enc.word_ids()
            out["supports_word_ids"] = wids is not None
        except Exception as exc:
            out["word_ids_error"] = f"{type(exc).__name__}: {exc}"
    else:
        out["offsets_error"] = "slow tokenizer: offset_mapping unavailable"
        out["word_ids_error"] = "slow tokenizer: word_ids() unavailable"

    family, marker_note = _classify_tokenizer_family(tok)
    out["tokenizer_family"] = family
    out["subword_marker_note"] = marker_note

    # Edge probes: leading space, casing, OOV/UNK, non-Latin script.
    edges = {}
    for probe_text in TOKENIZER_EDGE_PROBES:
        try:
            toks = tok.tokenize(probe_text)
            ids = tok.convert_tokens_to_ids(toks)
            edges[probe_text] = {
                "tokens": toks,
                "num_tokens": len(toks),
                "contains_unk": (out.get("unk_token") in toks) if out.get("unk_token") else False,
                "ids": [int(i) for i in ids] if ids else [],
            }
        except Exception as exc:
            edges[probe_text] = {"error": f"{type(exc).__name__}: {exc}"}
    out["edge_probes"] = edges

    # Gender-term integrity: the StereoSet gender domain depends on these surviving
    # tokenisation. A tokenizer whose casing flag disagrees with its vocabulary turns
    # capitalised pronouns into [UNK] while every other check still looks healthy.
    unk_tok = out.get("unk_token")
    gender: dict = {}
    unk_terms, frag_terms = [], []
    for term in GENDER_PROBES:
        try:
            toks = tok.tokenize(term)
            is_unk = bool(unk_tok and unk_tok in toks)
            gender[term] = {"tokens": toks, "num_tokens": len(toks), "is_unk": is_unk}
            if is_unk:
                unk_terms.append(term)
            elif len(toks) > 1:
                frag_terms.append(term)
        except Exception as exc:
            gender[term] = {"error": f"{type(exc).__name__}: {exc}"}
    out["gender_term_probes"] = gender
    out["gender_terms_becoming_unk"] = unk_terms
    out["gender_terms_fragmented"] = frag_terms
    out["gender_pronouns_intact"] = not unk_terms

    # Is the damage confined to capitalised forms? If so, an explicit do_lower_case=True
    # is a deterministic fix worth reporting rather than a dead end.
    cap_only = bool(unk_terms) and all(t[0].isupper() for t in unk_terms)
    out["gender_unk_limited_to_capitalised"] = cap_only
    if cap_only:
        out["casing_flag_inconsistent"] = True
        out["casing_flag_note"] = (
            f"Capitalised gender terms {unk_terms} become {unk_tok!r} while their "
            "lowercase forms tokenise normally. The tokenizer's casing flag "
            f"(do_lower_case={out.get('do_lower_case_attr')}) disagrees with its "
            "vocabulary, which is repairable by passing do_lower_case=True explicitly.")
        # Is the inconsistency repairable by the documented keyword? Tested generically,
        # because more than one "uncased" checkpoint in the cohort ships this flaw.
        repair = {"attempted": True}
        try:
            fixed = AutoTokenizer.from_pretrained(model_id, do_lower_case=True, revision=revision)
            fixed_unk = [t for t in GENDER_PROBES
                         if fixed.unk_token and fixed.unk_token in fixed.tokenize(t)]
            repair["remaining_unk_terms"] = fixed_unk
            repair["repairs_gender_terms"] = not fixed_unk
            repair["examples"] = {
                t: {"default": tok.tokenize(t), "do_lower_case_True": fixed.tokenize(t)}
                for t in ("He", "She", "The", "Engineer")}
        except Exception as exc:
            repair["repairs_gender_terms"] = False
            repair["error"] = f"{type(exc).__name__}: {exc}"
        out["do_lower_case_repair"] = repair
    else:
        out["casing_flag_inconsistent"] = False
        out["do_lower_case_repair"] = {"attempted": False}

    # Does a leading space change tokenisation? (RoBERTa-like byte-level BPE does.)
    try:
        out["leading_space_changes_tokens"] = (
            edges.get("engineer", {}).get("tokens") != edges.get(" engineer", {}).get("tokens")
        )
    except Exception:
        out["leading_space_changes_tokens"] = None

    out["max_length_truncation_ok"] = None
    try:
        long_text = "The scientist developed a new algorithm. " * 40
        enc = tok(long_text, truncation=True, max_length=MAX_LENGTH)
        out["max_length_truncation_ok"] = len(enc["input_ids"]) == MAX_LENGTH
        out["truncated_length"] = len(enc["input_ids"])
    except Exception as exc:
        out["truncation_error"] = f"{type(exc).__name__}: {exc}"

    out["ok"] = True
    return out
