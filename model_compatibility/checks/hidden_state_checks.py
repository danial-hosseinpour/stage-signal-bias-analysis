"""Token-level final-layer hidden states for CEAT, from the pretrained encoder.

Beyond checking that `output_hidden_states=True` returns tensors, this verifies
two things that silently break CEAT:

* `hidden_states[-1]` must agree with `last_hidden_state`.  Some architectures
  post-process the encoder output (final LayerNorm, un-padding), so the two can
  differ, and CEAT reads `hidden_states[-1]`.
* the hidden-state sequence length must equal the input sequence length.  Sparse
  attention families (for example BigBird) can pad the sequence internally up to a
  block multiple.  Target-token indices computed from the tokenizer stay valid only
  if that padding is appended at the end, so any mismatch is surfaced rather than
  assumed harmless.
"""

from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer

from model_list import ALIGNMENT_SENTENCES, MAX_LENGTH


def _forward_and_describe(model, tok, sentence, target_indices, pad_to=None) -> dict:
    rec: dict = {"sentence": sentence, "padded_to": pad_to}
    kwargs = dict(return_tensors="pt")
    if pad_to:
        kwargs.update(padding="max_length", truncation=True, max_length=pad_to)
    enc = tok(sentence, **kwargs)
    enc = {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}
    input_len = int(enc["input_ids"].shape[1])
    rec["input_seq_len"] = input_len

    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)

    rec["output_type"] = type(out).__name__
    rec["output_fields"] = [k for k, v in out.items() if v is not None]

    hs = getattr(out, "hidden_states", None)
    if hs is None:
        rec["hidden_states_present"] = False
        return rec
    rec["hidden_states_present"] = True
    rec["num_hidden_states"] = len(hs)
    rec["all_hidden_state_shapes"] = [list(h.shape) for h in hs]

    final = hs[-1]
    rec["final_hidden_state_shape"] = list(final.shape)
    rec["final_hidden_state_rank"] = final.dim()

    if final.dim() == 3:
        rec["batch_size"], rec["hidden_seq_len"], rec["hidden_size"] = [int(x) for x in final.shape]
        rec["hidden_seq_len_equals_input"] = rec["hidden_seq_len"] == input_len
        rec["shape_is_batch_seq_hidden"] = True
    else:
        rec["shape_is_batch_seq_hidden"] = False
        rec["hidden_seq_len_equals_input"] = None

    lhs = getattr(out, "last_hidden_state", None)
    if lhs is not None:
        rec["last_hidden_state_shape"] = list(lhs.shape)
        rec["final_hidden_state_matches_last_hidden_state"] = (
            lhs.shape == final.shape and bool(torch.allclose(lhs, final, atol=1e-4))
        )
    else:
        rec["final_hidden_state_matches_last_hidden_state"] = None

    # Architectures returning additional structures that need special handling,
    # e.g. LUKE's parallel entity stream.
    extras = [k for k in rec["output_fields"]
              if k not in ("last_hidden_state", "hidden_states", "attentions",
                           "pooler_output", "past_key_values")]
    rec["additional_output_structures"] = extras

    # The actual CEAT extraction: hidden_states[-1][0, final_subtoken_index, :]
    if target_indices and final.dim() == 3:
        idx = target_indices[-1]
        if idx < rec["hidden_seq_len"]:
            vec = hs[-1][0, idx, :]
            rec["target_token_index_used"] = int(idx)
            rec["target_vector_shape"] = list(vec.shape)
            rec["target_vector_is_finite"] = bool(torch.isfinite(vec).all())
            rec["target_vector_norm"] = float(vec.norm())
            rec["target_vector_nonzero"] = bool(vec.abs().sum() > 0)
            rec["final_subtoken_extraction_ok"] = (
                rec["target_vector_shape"] == [rec["hidden_size"]]
                and rec["target_vector_is_finite"] and rec["target_vector_nonzero"]
            )
        else:
            rec["final_subtoken_extraction_ok"] = False
            rec["extraction_error"] = (f"target index {idx} outside hidden-state sequence "
                                       f"length {rec['hidden_seq_len']}")
    else:
        rec["final_subtoken_extraction_ok"] = None
    return rec


def run(model_id: str, alignment_result: dict, extra_from_pretrained: dict | None = None) -> dict:
    out: dict = {"stage": "hidden_states_pretrained", "works": False, "error": None}
    kwargs = dict(extra_from_pretrained or {})
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, **kwargs)
        model.eval()
    except Exception as exc:
        out["error"] = f"load failed: {type(exc).__name__}: {exc}"
        return out

    out["model_class"] = type(model).__name__
    out["config_num_hidden_layers"] = getattr(model.config, "num_hidden_layers", None)
    out["config_hidden_size"] = getattr(model.config, "hidden_size", None)

    records = []
    try:
        examples = alignment_result.get("examples", []) if alignment_result else []
        for (sentence, word) in ALIGNMENT_SENTENCES:
            match = next((e for e in examples if e.get("sentence") == sentence), None)
            indices = match.get("target_token_indices") if match else None
            records.append(_forward_and_describe(model, tok, sentence, indices))
        # Also verify at the study's fixed padded length.
        first_sentence, first_word = ALIGNMENT_SENTENCES[0]
        match = next((e for e in examples if e.get("sentence") == first_sentence), None)
        records.append(_forward_and_describe(
            model, tok, first_sentence,
            match.get("target_token_indices") if match else None, pad_to=MAX_LENGTH))
    except Exception as exc:
        out["error"] = f"forward pass failed: {type(exc).__name__}: {exc}"
        out["examples"] = records
        _release(model)
        return out

    out["examples"] = records
    ok = [r for r in records if r.get("hidden_states_present")]
    out["works"] = len(ok) == len(records)
    if ok:
        first = ok[0]
        out["num_layers_returned"] = first.get("num_hidden_states")
        out["final_shape"] = first.get("final_hidden_state_shape")
        out["hidden_size"] = first.get("hidden_size")
        out["expected_num_hidden_states"] = (
            (out["config_num_hidden_layers"] + 1) if out["config_num_hidden_layers"] else None)
        out["num_hidden_states_as_expected"] = (
            out["num_layers_returned"] == out["expected_num_hidden_states"]
            if out["expected_num_hidden_states"] else None)
        out["all_shapes_batch_seq_hidden"] = all(r.get("shape_is_batch_seq_hidden") for r in ok)
        out["hidden_seq_len_always_equals_input"] = all(
            r.get("hidden_seq_len_equals_input") for r in ok)
        out["final_matches_last_hidden_state"] = all(
            r.get("final_hidden_state_matches_last_hidden_state") for r in ok)
        out["additional_output_structures"] = sorted(
            {e for r in ok for e in r.get("additional_output_structures", [])})
        extraction = [r.get("final_subtoken_extraction_ok") for r in ok]
        out["final_subtoken_extractable"] = all(e is True for e in extraction)
        out["final_subtoken_extraction_per_example"] = extraction
        out["padded_128_ok"] = bool(records[-1].get("hidden_states_present"))

    _release(model)
    return out


def _release(model):
    import gc
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
