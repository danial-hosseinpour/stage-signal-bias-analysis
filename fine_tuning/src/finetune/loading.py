"""Load one cohort model with the settings used for fine-tuning.

  * pinned `revision` / `tokenizer_revision` from config/cohort.yaml
  * native head: AutoModelForSequenceClassification(num_labels=1)
  * ModernBERT pooling set to "cls"
  * BigBird attention_type="original_full"
  * ModernBERT: sdpa, never compiled (`reference_compile` is a no-op in transformers 5.2.0)
  * every other model: sdpa if supported, else eager
  * the attention implementation in effect is read back and must match the request
  * right-side truncation at 128 tokens, dynamic padding
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / "config" / "cohort.yaml"
MAX_LENGTH = 128
NUM_LABELS = 1
SEED = 42


class LoadingError(RuntimeError):
    pass


def cohort(path: Path = COHORT) -> list[dict]:
    return yaml.safe_load(path.read_text())["models"]


def entry(model_id: str, path: Path = COHORT) -> dict:
    for m in cohort(path):
        if m["model_id"] == model_id:
            return m
    raise LoadingError(f"{model_id} is not in {path}")


def model_kwargs(model_id: str) -> dict:
    """Family-specific from_pretrained arguments, excluding the attention implementation."""
    if model_id.startswith("answerdotai/ModernBERT"):
        # reference_compile is deprecated in transformers 5.2.0: the config forces it to None
        # and the modelling code never compiles. `_no_compile_guarantee` checks this.
        return {"classifier_pooling": "cls"}
    if model_id == "google/bigbird-roberta-base":
        return {"attention_type": "original_full"}
    return {}


def _no_compile_guarantee(model) -> dict:
    """Confirm nothing in the ModernBERT stack can torch.compile itself."""
    import inspect
    import transformers.models.modernbert.modeling_modernbert as mm
    src = inspect.getsource(mm)
    out = {"config.reference_compile": getattr(model.config, "reference_compile", None),
           "modeling_code_calls_torch_compile": "torch.compile" in src or "compile(" in src}
    if out["config.reference_compile"] is not None or out["modeling_code_calls_torch_compile"]:
        raise LoadingError(f"ModernBERT may compile itself: {out}")
    return out


def load_tokenizer(m: dict):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(m["model_id"], revision=m["tokenizer_revision"])
    tok.truncation_side = "right"
    return tok


def tokenize(tok, texts: list[str]):
    """max_length 128, right truncation, padding to the longest row of the batch."""
    return tok(texts, max_length=MAX_LENGTH, truncation=True, padding="longest",
               return_tensors="pt")


def load_model(m: dict, seed: int = SEED):
    """Return (model, loading_info, record). `record` states every setting actually in effect."""
    import torch
    from transformers import AutoModelForSequenceClassification

    mid = m["model_id"]
    extra = model_kwargs(mid)
    attempts = ["sdpa", "eager"]
    errors = {}
    for impl in attempts:
        torch.manual_seed(seed)          # new head layers start identically every run
        try:
            model, info = AutoModelForSequenceClassification.from_pretrained(
                mid, revision=m["revision"], num_labels=NUM_LABELS,
                attn_implementation=impl, output_loading_info=True, **extra)
        except (ValueError, NotImplementedError) as exc:
            if mid.startswith("answerdotai/ModernBERT"):
                raise LoadingError(f"{mid}: sdpa is required but failed: {exc}") from exc
            errors[impl] = f"{type(exc).__name__}: {exc}"
            continue
        actual = getattr(model.config, "_attn_implementation", None)
        if actual != impl:
            raise LoadingError(f"{mid}: requested attn_implementation={impl!r}, model reports "
                               f"{actual!r}")
        record = {"attn_implementation_requested": impl,
                  "attn_implementation_in_effect": actual,
                  "sdpa_rejected_because": errors.get("sdpa"),
                  "extra_from_pretrained_kwargs": extra}
        for attr in ("attention_type", "classifier_pooling", "reference_compile"):
            if hasattr(model.config, attr):
                record[f"config.{attr}"] = getattr(model.config, attr)
        if mid.startswith("answerdotai/ModernBERT"):
            record["no_compile"] = _no_compile_guarantee(model)
        for k, v in extra.items():
            if record.get(f"config.{k}") != v:
                raise LoadingError(f"{mid}: {k}={v!r} requested but config reports "
                                   f"{record.get(f'config.{k}')!r}")
        return model, info, record
    raise LoadingError(f"{mid}: no attention implementation loads: {errors}")
