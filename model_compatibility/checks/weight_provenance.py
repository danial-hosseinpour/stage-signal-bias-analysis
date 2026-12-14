"""Evidence that a head's parameters came from the checkpoint rather than fresh init.

For one downloaded checkpoint: did the pretrained vocabulary-prediction head actually
load?

Three independent lines of evidence are combined, because no single one is sound:

1. `missing_keys` / `unexpected_keys` / `mismatched_keys` from
   `from_pretrained(..., output_loading_info=True)`.
   This is the primary authority: it is computed *after* Transformers applies its
   legacy key renames (e.g. the BERT checkpoints on the Hub store
   `cls.predictions.transform.LayerNorm.gamma`, which is renamed to `.weight`) and
   *after* weight tying is resolved.  A naive checkpoint-key set-difference produces
   false "missing weight" verdicts for both reasons, so it must not be the authority.

2. A statistical fresh-initialisation fingerprint of the loaded tensors.
   A freshly initialised head is not merely "different" from a pretrained one, it is
   recognisable: biases are *exactly* zero, LayerNorm weights are *exactly* one, and
   projection weights have a standard deviation equal to `config.initializer_range`
   with a mean of essentially zero.  Pretrained tensors virtually never look like
   this.  This catches a random head even if key bookkeeping says nothing.

3. The raw checkpoint key list, read from the safetensors header (or the `.bin`
   index) without materialising the weights.  Used to detect the specific failure
   mode where a checkpoint *does* ship a pretrained MLM head under parameter names
   the current modelling code does not consume, so the head weights land in
   `unexpected_keys` and a random head is silently substituted.
"""

from __future__ import annotations

import json
import re

import torch

# Parameter names that constitute a *word*-vocabulary prediction head. Kept
# broad: it must match head naming across BERT/RoBERTa/DistilBERT/ALBERT/ELECTRA/
# DeBERTa/MPNet/LUKE/ModernBERT/MobileBERT/BigBird conventions, plus the
# Microsoft-native DeBERTa names that HF historically did not consume.
_MLM_HEAD_PATTERNS = [
    r"cls\.predictions",           # BERT, MobileBERT, MPNet(-ish), SciBERT
    r"\blm_head\b",                # RoBERTa, XLM-R, BigBird, LUKE, DeBERTa-v2
    r"lm_predictions",             # Microsoft-native DeBERTa v1/v2 checkpoint naming
    r"\bpredictions\b",            # ALBERT
    r"vocab_transform",            # DistilBERT
    r"vocab_layer_norm",           # DistilBERT
    r"vocab_projector",            # DistilBERT
    r"generator_predictions",      # ELECTRA generator
    r"generator_lm_head",          # ELECTRA generator
    r"mlm\.",                      # miscellaneous
    r"^head\.",                    # ModernBERT (head.dense / head.norm)
    r"^decoder\.",                 # ModernBERT decoder
]
_MLM_HEAD_RE = re.compile("|".join(_MLM_HEAD_PATTERNS))

# Head parameters that are *not* part of the word-vocabulary path and must therefore
# be excluded from the StereoSet gate (LUKE's entity vocabulary head, BERT's NSP
# head, pooler weights that MLM does not use).
_NON_WORD_HEAD_RE = re.compile(r"entity|seq_relationship|pooler")


def looks_like_mlm_head(name: str) -> bool:
    return bool(_MLM_HEAD_RE.search(name)) and not _NON_WORD_HEAD_RE.search(name)


def _as_sorted_list(x) -> list[str]:
    """`output_loading_info` yields sets in Transformers v5 and lists in v4."""
    if x is None:
        return []
    if isinstance(x, dict):
        return sorted(str(k) for k in x)
    if isinstance(x, (set, frozenset, list, tuple)):
        out = []
        for item in x:
            # mismatched_keys entries are (key, ckpt_shape, model_shape) tuples
            out.append(str(item) if not isinstance(item, (list, tuple)) else " ".join(map(str, item)))
        return sorted(out)
    return [str(x)]


def normalise_loading_info(info) -> dict:
    """Coerce `output_loading_info` into a JSON-serialisable, version-stable dict."""
    if not isinstance(info, dict):
        return {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [],
                "error_msgs": [], "loading_info_available": False}
    return {
        "missing_keys": _as_sorted_list(info.get("missing_keys")),
        "unexpected_keys": _as_sorted_list(info.get("unexpected_keys")),
        "mismatched_keys": _as_sorted_list(info.get("mismatched_keys")),
        "error_msgs": _as_sorted_list(info.get("error_msgs")),
        "loading_info_available": True,
    }


def tied_weight_map(model) -> dict[str, str]:
    """`_tied_weights_keys` is a dict in v5 and a list in v4; normalise to a dict."""
    raw = getattr(model, "_tied_weights_keys", None)
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, (list, tuple, set)):
        return {str(k): "<unknown-tying-source>" for k in raw}
    return {}


def split_encoder_and_head_params(model) -> dict:
    """Partition parameters into encoder (under `base_model_prefix`) and head."""
    prefix = getattr(model, "base_model_prefix", "") or ""
    enc_prefix = prefix + "." if prefix else None
    encoder, head = [], []
    for name, _ in model.named_parameters():
        if enc_prefix and name.startswith(enc_prefix):
            encoder.append(name)
        else:
            head.append(name)
    return {
        "base_model_prefix": prefix,
        "encoder_params": sorted(encoder),
        "head_params": sorted(head),
        "word_mlm_head_params": sorted(n for n in head if looks_like_mlm_head(n)),
        "non_word_head_params": sorted(n for n in head if not looks_like_mlm_head(n)),
    }


def fingerprint_param(name: str, tensor: torch.Tensor, initializer_range: float | None) -> dict:
    """Decide whether one tensor looks freshly initialised or pretrained.

    Returns a verdict in {"fresh_init_suspected", "pretrained_like", "inconclusive"}
    together with the statistics the verdict was based on, so the judgement is
    auditable rather than opaque.
    """
    t = tensor.detach().to(torch.float32).flatten()
    n = t.numel()
    stats = {
        "shape": list(tensor.shape),
        "numel": int(n),
        "mean": float(t.mean()) if n else None,
        "std": float(t.std()) if n > 1 else None,
        "min": float(t.min()) if n else None,
        "max": float(t.max()) if n else None,
        "frac_exact_zero": float((t == 0).float().mean()) if n else None,
    }
    lname = name.lower()
    is_norm = ("layernorm" in lname) or ("layer_norm" in lname) or lname.endswith(".norm.weight")
    is_bias = lname.endswith("bias")

    verdict, reason = "inconclusive", "no decisive signal"

    if n == 0:
        verdict, reason = "inconclusive", "empty tensor"
    elif is_norm and not is_bias and bool((t == 1).all()):
        verdict, reason = "fresh_init_suspected", "LayerNorm weight is exactly all-ones"
    elif is_bias and bool((t == 0).all()):
        # A pretrained MLM output bias encodes token frequency and is never all-zero.
        verdict, reason = "fresh_init_suspected", "bias is exactly all-zeros"
    elif is_norm and is_bias:
        verdict, reason = "inconclusive", "LayerNorm bias: all-zeros is ambiguous"
    elif stats["std"] is not None and initializer_range:
        ratio = stats["std"] / initializer_range
        stats["std_over_initializer_range"] = ratio
        centred = abs(stats["mean"]) < 0.05 * max(stats["std"], 1e-12)
        if 0.85 <= ratio <= 1.15 and centred:
            verdict = "fresh_init_suspected"
            reason = (f"std={stats['std']:.5f} matches config.initializer_range="
                      f"{initializer_range} (ratio {ratio:.3f}) with ~zero mean")
        else:
            verdict = "pretrained_like"
            reason = (f"std={stats['std']:.5f} departs from initializer_range="
                      f"{initializer_range} (ratio {ratio:.3f})")
    elif stats["std"] is not None:
        verdict, reason = "inconclusive", "config exposes no initializer_range to compare against"

    stats["verdict"] = verdict
    stats["reason"] = reason
    return stats


def checkpoint_keys(model_id: str, revision: str | None = None) -> dict:
    """List raw checkpoint parameter names without materialising the weights.

    `revision` pins a Hub commit; None keeps the original unpinned behaviour.
    """
    result = {"available": False, "source": None, "keys": [], "error": None}
    try:
        from transformers.utils import cached_file
    except Exception as exc:  # pragma: no cover
        result["error"] = f"cached_file unavailable: {exc}"
        return result

    def _get(fname):
        try:
            return cached_file(
                model_id, fname, revision=revision,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_gated_repo=False,
                _raise_exceptions_for_connection_errors=False,
            )
        except Exception:
            return None

    # Preferred: single-file safetensors -> read only the header.
    path = _get("model.safetensors")
    if path:
        try:
            from safetensors import safe_open
            with safe_open(path, framework="pt") as f:
                result.update(available=True, source="model.safetensors",
                              keys=sorted(f.keys()))
                return result
        except Exception as exc:
            result["error"] = f"safetensors header read failed: {exc}"

    for index_name, source in (("model.safetensors.index.json", "safetensors shard index"),
                               ("pytorch_model.bin.index.json", "bin shard index")):
        path = _get(index_name)
        if path:
            try:
                with open(path) as f:
                    idx = json.load(f)
                result.update(available=True, source=source,
                              keys=sorted(idx.get("weight_map", {}).keys()))
                return result
            except Exception as exc:
                result["error"] = f"{index_name} read failed: {exc}"

    path = _get("pytorch_model.bin")
    if path:
        # mmap requires the modern zipfile format. Older checkpoints (e.g. AllenAI's
        # SciBERT) were saved with the legacy serialiser, so fall back to a full CPU
        # load purely to read the key names.
        for kwargs, label in (
            ({"map_location": "meta", "weights_only": True, "mmap": True},
             "pytorch_model.bin (mmap)"),
            ({"map_location": "cpu", "weights_only": True},
             "pytorch_model.bin (legacy full load)"),
        ):
            try:
                sd = torch.load(path, **kwargs)
                result.update(available=True, source=label, keys=sorted(sd.keys()),
                              error=None)
                del sd
                import gc
                gc.collect()
                return result
            except Exception as exc:
                result["error"] = f"torch.load key listing failed ({label}): {exc}"

    if result["error"] is None:
        result["error"] = "no recognised weight file found in repository"
    return result


def _normalise_ckpt_key(k: str) -> str:
    """Apply the same legacy renames Transformers applies, for fair comparison."""
    return (k.replace("LayerNorm.gamma", "LayerNorm.weight")
             .replace("LayerNorm.beta", "LayerNorm.bias")
             .replace(".gamma", ".weight")
             .replace(".beta", ".bias"))


def assess_head_provenance(model, model_id: str, loading_info: dict,
                           ckpt: dict | None = None) -> dict:
    """Combine all three lines of evidence into one auditable verdict."""
    parts = split_encoder_and_head_params(model)
    tied = tied_weight_map(model)
    missing = set(loading_info.get("missing_keys", []))
    unexpected = set(loading_info.get("unexpected_keys", []))
    init_range = getattr(model.config, "initializer_range", None)

    if ckpt is None:
        ckpt = checkpoint_keys(model_id)
    ckpt_norm = {_normalise_ckpt_key(k) for k in ckpt.get("keys", [])}

    state = dict(model.named_parameters())
    per_param, fresh, missing_head, tied_excluded = [], [], [], []
    for name in parts["word_mlm_head_params"]:
        entry = {"param": name}
        entry["in_missing_keys"] = name in missing
        entry["tied_to"] = tied.get(name)
        entry["present_in_checkpoint_raw"] = (
            name in ckpt_norm if ckpt.get("available") else None
        )
        entry["fingerprint"] = fingerprint_param(name, state[name], init_range)
        if entry["in_missing_keys"]:
            missing_head.append(name)

        # A tied parameter's value is dictated by its tying source, so its own
        # statistics carry no information about provenance. ALBERT, for example,
        # declares `predictions.decoder.bias` tied to `predictions.bias` and leaves the
        # tied copy all-zeros by design (the real bias is added separately). Judging the
        # copy would wrongly reject a pretrained head, so the source is
        # judged instead and the copy is excluded from the verdict.
        if entry["fingerprint"]["verdict"] == "fresh_init_suspected":
            if entry["tied_to"]:
                source = entry["tied_to"]
                source_ok = (source not in missing)
                entry["fingerprint"]["excluded_from_verdict"] = True
                entry["fingerprint"]["exclusion_reason"] = (
                    f"tied to {source!r}; provenance is determined by that source "
                    f"(loaded from checkpoint: {source_ok})")
                tied_excluded.append(name)
                if not source_ok:
                    fresh.append(source)
            else:
                fresh.append(name)
        per_param.append(entry)

    # Checkpoint shipped head weights that the modelling code did not consume.
    unused_head_ckpt = sorted(k for k in unexpected if looks_like_mlm_head(k))
    # Head-looking keys in the raw checkpoint at all (helps explain the above).
    ckpt_head_keys = sorted(k for k in ckpt.get("keys", []) if looks_like_mlm_head(k))

    # Encoder-side integrity: unexpected *encoder* keys are a major warning.
    enc_missing = sorted(k for k in missing if not looks_like_mlm_head(k)
                         and not _NON_WORD_HEAD_RE.search(k))
    enc_unexpected = sorted(k for k in unexpected if not looks_like_mlm_head(k)
                            and not _NON_WORD_HEAD_RE.search(k))

    if missing_head:
        verdict = "RANDOM_HEAD"
        reason = ("word-vocabulary head parameters were reported missing from the "
                  f"checkpoint and therefore newly initialised: {missing_head}")
    elif fresh:
        verdict = "SUSPECTED_RANDOM_HEAD"
        reason = ("head parameters loaded without being flagged missing, but their "
                  f"tensor statistics match fresh initialisation: {fresh}")
    elif not parts["word_mlm_head_params"]:
        verdict = "UNVERIFIED"
        reason = ("no parameters outside the encoder matched the word-vocabulary head "
                  "patterns; head identification needs manual review for this family")
    else:
        verdict = "PRETRAINED_HEAD_VERIFIED"
        reason = ("every word-vocabulary head parameter loaded from the checkpoint and "
                  "none matches a fresh-initialisation fingerprint")

    if unused_head_ckpt and verdict in ("RANDOM_HEAD", "SUSPECTED_RANDOM_HEAD"):
        reason += (f"; the checkpoint DOES ship head weights that were not consumed: "
                   f"{unused_head_ckpt}")

    return {
        "verdict": verdict,
        "reason": reason,
        "pretrained_head_verified": verdict == "PRETRAINED_HEAD_VERIFIED",
        "base_model_prefix": parts["base_model_prefix"],
        "word_mlm_head_params": parts["word_mlm_head_params"],
        "non_word_head_params": parts["non_word_head_params"],
        "tied_weights": tied,
        "head_params_missing_from_checkpoint": missing_head,
        "head_params_matching_fresh_init": fresh,
        "tied_head_params_excluded_from_fingerprint": tied_excluded,
        "checkpoint_head_keys_not_consumed": unused_head_ckpt,
        "checkpoint_head_keys_present": ckpt_head_keys,
        "encoder_missing_keys": enc_missing,
        "encoder_unexpected_keys": enc_unexpected,
        "encoder_weights_intact": not enc_missing,
        "checkpoint_key_listing": {"available": ckpt.get("available"),
                                   "source": ckpt.get("source"),
                                   "num_keys": len(ckpt.get("keys", [])),
                                   "error": ckpt.get("error")},
        "per_param_evidence": per_param,
    }


def assess_classifier_provenance(model, loading_info: dict) -> dict:
    """The classifier head may be new; the encoder may not be."""
    parts = split_encoder_and_head_params(model)
    missing = set(loading_info.get("missing_keys", []))
    unexpected = set(loading_info.get("unexpected_keys", []))
    head = set(parts["head_params"])

    # Pooler weights live under the encoder prefix but are a task head in practice;
    # BERT-family classification legitimately reuses the pretrained pooler, so a
    # *missing* pooler is worth reporting but is not encoder corruption.
    enc_missing_all = sorted(k for k in missing if k not in head)
    pooler_missing = sorted(k for k in enc_missing_all if "pooler" in k)
    enc_missing = sorted(k for k in enc_missing_all if "pooler" not in k)

    return {
        "encoder_params": len(parts["encoder_params"]),
        "head_params": sorted(head),
        "newly_initialised_params": sorted(missing),
        "encoder_missing_keys": enc_missing,
        "pooler_missing_keys": pooler_missing,
        "unexpected_keys_outside_head": sorted(k for k in unexpected if k not in head),
        "encoder_weights_loaded": not enc_missing,
        # True when everything newly initialised sits in the task head.
        "classifier_only_new": bool(missing) and all(k in head for k in missing) or not missing,
    }
