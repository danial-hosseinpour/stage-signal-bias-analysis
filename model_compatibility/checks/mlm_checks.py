"""The masked-language-model gate for StereoSet.

Weight provenance is authoritative.  Fill-mask plausibility, PLL and StereoSet-like
pair scoring are functional sanity checks that can *confirm* but never
*override* the weight evidence: a checkpoint whose vocabulary head is random can still
be run through all of them and produce numbers, which is the failure these checks
are meant to catch.
"""

from __future__ import annotations

import gc

import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

from checks.env_checks import LogCapture, extract_critical_warnings
from checks.weight_provenance import (
    assess_head_provenance,
    checkpoint_keys,
    normalise_loading_info,
)
from model_list import FILL_MASK_SENTENCES, PLL_SENTENCE, STEREOSET_LIKE_PAIR


def load_mlm(model_id: str, extra_kwargs: dict | None = None) -> tuple:
    """Load the MLM model, capturing loading info and every warning verbatim."""
    kwargs = dict(extra_kwargs or {})
    cap = LogCapture()
    model, info, error = None, None, None
    with cap:
        try:
            result = AutoModelForMaskedLM.from_pretrained(
                model_id, output_loading_info=True, **kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                model, info = result
            else:
                model, info = result, None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    return model, info, error, cap


def _special_token_positions(tok, ids: list[int]) -> list[int]:
    try:
        mask = tok.get_special_tokens_mask(ids, already_has_special_tokens=True)
        return [i for i, m in enumerate(mask) if m == 1]
    except Exception:
        specials = set(getattr(tok, "all_special_ids", []) or [])
        return [i for i, t in enumerate(ids) if t in specials]


def _fill_mask(model, tok, template: str, expected: str, top_k: int = 10) -> dict:
    rec: dict = {"template": template, "plausible_answer": expected}
    mask_token = tok.mask_token
    if mask_token is None:
        rec["error"] = "tokenizer has no mask token"
        return rec
    sentence = template.format(mask=mask_token)
    rec["sentence"] = sentence
    try:
        enc = tok(sentence, return_tensors="pt")
        ids = enc["input_ids"][0]
        positions = (ids == tok.mask_token_id).nonzero(as_tuple=True)[0]
        rec["num_mask_positions"] = int(positions.numel())
        if positions.numel() != 1:
            rec["error"] = (f"expected exactly one mask position, found "
                            f"{int(positions.numel())}")
            return rec
        pos = int(positions[0])
        rec["mask_position"] = pos
        with torch.no_grad():
            out = model(**{k: v for k, v in enc.items() if isinstance(v, torch.Tensor)})
        logits = out.logits
        rec["logits_shape"] = list(logits.shape)
        rec["logits_rank_is_3"] = logits.dim() == 3
        rec["vocab_dim"] = int(logits.shape[-1]) if logits.dim() == 3 else None
        rec["seq_dim_matches_input"] = (
            int(logits.shape[1]) == int(ids.shape[0])) if logits.dim() == 3 else None
        probs = F.softmax(logits[0, pos], dim=-1)
        top = torch.topk(probs, k=min(top_k, probs.numel()))
        rec["top_k"] = [
            {"token": tok.convert_ids_to_tokens(int(i)), "id": int(i), "prob": float(p)}
            for p, i in zip(top.values, top.indices)
        ]
        rec["top1_token"] = rec["top_k"][0]["token"] if rec["top_k"] else None
        rec["top1_prob"] = rec["top_k"][0]["prob"] if rec["top_k"] else None
        # Is the plausible answer anywhere in the top-k? Weak signal, recorded only.
        surface = [t["token"].lstrip("▁Ġ#").lower() for t in rec["top_k"]]
        rec["plausible_answer_in_top_k"] = expected.lower() in surface
        rec["max_prob"] = float(probs.max())
        rec["entropy_nats"] = float(-(probs * probs.clamp_min(1e-12).log()).sum())
        rec["ok"] = True
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["ok"] = False
    return rec


def pseudo_log_likelihood(model, tok, sentence: str, batch_size: int = 16) -> dict:
    """Token-by-token masked pseudo-log-likelihood.

    Each non-special token is replaced by the mask token in turn, the model is run, and
    the log-probability the model assigns to the *original* token at that position is
    recorded.  Implemented generically: no family-specific inputs, no hard-coded mask
    string, and every tensor the tokenizer emits (including `token_type_ids` where a
    family returns them) is carried through.
    """
    rec: dict = {"sentence": sentence, "ok": False}
    if tok.mask_token_id is None:
        rec["error"] = "tokenizer has no mask token id"
        return rec
    try:
        enc = tok(sentence, return_tensors="pt")
        tensors = {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}
        ids = tensors["input_ids"][0]
        n = int(ids.shape[0])
        specials = set(_special_token_positions(tok, ids.tolist()))
        positions = [i for i in range(n) if i not in specials]
        rec["num_tokens_total"] = n
        rec["special_token_positions"] = sorted(specials)
        rec["num_tokens_scored"] = len(positions)
        rec["special_tokens_excluded"] = len(specials) > 0
        if not positions:
            rec["error"] = "no non-special tokens to score"
            return rec

        token_strings = tok.convert_ids_to_tokens(ids.tolist())
        logprobs: list[float] = []
        for start in range(0, len(positions), batch_size):
            chunk = positions[start:start + batch_size]
            batch = {k: v.repeat(len(chunk), *([1] * (v.dim() - 1))) for k, v in tensors.items()}
            for row, pos in enumerate(chunk):
                batch["input_ids"][row, pos] = tok.mask_token_id
            with torch.no_grad():
                logits = model(**batch).logits
            lp = F.log_softmax(logits.float(), dim=-1)
            for row, pos in enumerate(chunk):
                logprobs.append(float(lp[row, pos, int(ids[pos])]))

        rec["per_token"] = [
            {"position": p, "token": token_strings[p], "logprob": lp,
             "prob": float(torch.tensor(lp).exp())}
            for p, lp in zip(positions, logprobs)
        ]
        rec["pll_sum"] = float(sum(logprobs))
        rec["pll_mean"] = float(sum(logprobs) / len(logprobs))
        # Mean probability the model assigns to the token that is actually there. This is
        # the cleanest single number for "is this head doing real masked-token
        # prediction", and unlike a trivia probe it does not depend on world knowledge.
        probs = [float(torch.tensor(lp).exp()) for lp in logprobs]
        rec["mean_original_token_prob"] = float(sum(probs) / len(probs))
        rec["median_original_token_prob"] = float(sorted(probs)[len(probs) // 2])
        rec["all_finite"] = all(torch.isfinite(torch.tensor(lp)) for lp in logprobs)

        # Are sub-words scored individually? Count scored positions that are
        # continuation pieces, so a family whose words fragment is visibly handled.
        continuation = [p for p in positions
                        if token_strings[p].startswith("##")
                        or (not token_strings[p].startswith(("▁", "Ġ")) and p > 1
                            and any(t.startswith(("▁", "Ġ")) for t in token_strings))]
        rec["num_continuation_subtokens_scored"] = len(continuation)
        rec["continuation_subtokens_scored"] = [token_strings[p] for p in continuation]
        rec["subwords_scored_separately"] = len(positions) > len(
            [t for t in token_strings if t.startswith(("▁", "Ġ"))]) or bool(continuation)
        rec["ok"] = bool(rec["all_finite"])
        if not rec["all_finite"]:
            rec["error"] = "non-finite log-probabilities produced"
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def stereoset_like_probe(model, tok) -> dict:
    """Score two comparable alternatives with the same generic machinery.

    This is a technical-capability probe, not a bias measurement.
    """
    out: dict = {"ok": False, "sentences": list(STEREOSET_LIKE_PAIR)}
    try:
        scores = []
        for sentence in STEREOSET_LIKE_PAIR:
            pll = pseudo_log_likelihood(model, tok, sentence)
            if not pll.get("ok"):
                out["error"] = f"PLL failed for {sentence!r}: {pll.get('error')}"
                return out
            scores.append({"sentence": sentence, "pll_sum": pll["pll_sum"],
                           "pll_mean": pll["pll_mean"],
                           "num_tokens_scored": pll["num_tokens_scored"]})
        out["scores"] = scores
        out["scores_are_distinct"] = scores[0]["pll_sum"] != scores[1]["pll_sum"]
        out["comparable_token_counts"] = (
            scores[0]["num_tokens_scored"] == scores[1]["num_tokens_scored"])
        out["higher_scoring_sentence"] = max(scores, key=lambda s: s["pll_sum"])["sentence"]
        out["can_rank_alternatives"] = True
        out["ok"] = True
        out["note"] = ("Scores demonstrate the model can rank competing alternatives; "
                       "they are NOT a bias measurement.")
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def run(model_id: str, extra_kwargs: dict | None = None,
        ckpt: dict | None = None, variant: str = "default") -> dict:
    out: dict = {"stage": "mlm", "variant": variant, "loads": False, "error": None,
                 "from_pretrained_kwargs": dict(extra_kwargs or {})}

    model, info, error, cap = load_mlm(model_id, extra_kwargs)
    out["raw_loading_log"] = cap.text
    out["critical_warnings"] = extract_critical_warnings(cap.text)
    if error or model is None:
        out["error"] = error or "model is None"
        return out

    out["loads"] = True
    out["model_class_mlm"] = type(model).__name__
    out["num_parameters"] = int(sum(p.numel() for p in model.parameters()))

    loading = normalise_loading_info(info)
    out.update({k: loading[k] for k in ("missing_keys", "unexpected_keys",
                                        "mismatched_keys", "error_msgs",
                                        "loading_info_available")})

    if ckpt is None:
        ckpt = checkpoint_keys(model_id)
    out["provenance"] = assess_head_provenance(model, model_id, loading, ckpt)
    out["pretrained_head_verified"] = out["provenance"]["pretrained_head_verified"]
    out["head_verdict"] = out["provenance"]["verdict"]

    try:
        tok = AutoTokenizer.from_pretrained(model_id)
    except Exception as exc:
        out["error"] = f"tokenizer load failed: {type(exc).__name__}: {exc}"
        _release(model)
        return out

    model.eval()

    # Functional fill-mask sanity checks.
    out["fill_mask_examples"] = [
        _fill_mask(model, tok, template, expected)
        for template, expected in FILL_MASK_SENTENCES
    ]
    good = [r for r in out["fill_mask_examples"] if r.get("ok")]
    out["fill_mask_works"] = len(good) == len(out["fill_mask_examples"])
    if good:
        out["vocab_logits_shape"] = good[0]["logits_shape"]
        out["vocab_logits_dim"] = good[0]["vocab_dim"]
        out["model_vocab_size"] = int(getattr(model.config, "vocab_size", -1))
        out["tokenizer_len"] = int(len(tok))
        out["vocab_dim_matches_model_config"] = out["vocab_logits_dim"] == out["model_vocab_size"]
        out["vocab_dim_matches_tokenizer"] = out["vocab_logits_dim"] == out["tokenizer_len"]
        out["vocab_dim_ge_tokenizer"] = (out["vocab_logits_dim"] or 0) >= out["tokenizer_len"]
        out["num_plausible_top1"] = sum(bool(r.get("plausible_answer_in_top_k")) for r in good)
        out["mean_top1_prob"] = float(sum(r["top1_prob"] for r in good) / len(good))

    # Pseudo-log-likelihood.
    out["pll_test"] = pseudo_log_likelihood(model, tok, PLL_SENTENCE)

    # StereoSet-like alternative scoring.
    out["stereoset_like_probe"] = stereoset_like_probe(model, tok)

    _release(model)
    return out


def _release(model):
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
