"""Loading a checkpoint for StereoSet, with an explicitly verified pretrained MLM head.

`trust_remote_code` defaults to False and precision is float32. A model whose MLM head is
missing, newly initialised or mismatched is INVALID for StereoSet and raises here: StereoSet
scores masked-token probabilities, so a random head gives numbers that look plausible and mean
nothing.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict, field

import torch
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

# Parameter-name fragments that identify the vocabulary-prediction head across architectures.
HEAD_MARKERS = ("lm_head", "cls.predictions", "predictions.", "mlm_head", "generator_lm_head",
                "vocab_projector", "vocab_transform", "vocab_layer_norm", "decoder.")


class ModelLoadError(RuntimeError):
    """The checkpoint cannot be used for StereoSet."""


class MLMHeadInvalid(ModelLoadError):
    """The vocabulary-prediction head is not pretrained."""


@dataclass
class ModelInfo:
    model_id: str
    revision: str | None
    resolved_commit: str | None
    model_class: str
    tokenizer_class: str
    tokenizer_is_fast: bool
    vocab_size_model: int
    vocab_size_tokenizer: int
    mask_token: str | None
    mask_token_id: int | None
    model_max_length: int
    device: str
    dtype: str
    trust_remote_code: bool
    head_param_count: int
    missing_keys: list = field(default_factory=list)
    unexpected_keys: list = field(default_factory=list)
    mismatched_keys: list = field(default_factory=list)
    head_missing_keys: list = field(default_factory=list)
    load_warnings: list = field(default_factory=list)
    mlm_head_verified: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_head_param(name: str) -> bool:
    return any(marker in name for marker in HEAD_MARKERS)


def load_tokenizer(model_id: str, revision: str | None = None, trust_remote_code: bool = False):
    try:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, revision=revision,
                                            trust_remote_code=trust_remote_code)
    except Exception as exc:
        raise ModelLoadError(f"{model_id}: tokenizer failed to load: {exc!r}") from exc
    if not getattr(tok, "is_fast", False):
        raise ModelLoadError(
            f"{model_id}: no fast tokenizer available ({tok.__class__.__name__}). StereoSet "
            f"locates the candidate by character offsets, which slow tokenizers cannot provide."
        )
    if tok.mask_token is None or tok.mask_token_id is None:
        raise ModelLoadError(f"{model_id}: tokenizer has no mask token; MLM scoring is impossible")
    return tok


def load_model(model_id: str, revision: str | None = None, device: str | None = None,
               dtype: torch.dtype = torch.float32, trust_remote_code: bool = False):
    """Load an MLM checkpoint and verify its head. Returns (tokenizer, model, ModelInfo)."""
    tok = load_tokenizer(model_id, revision, trust_remote_code)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model, info = AutoModelForMaskedLM.from_pretrained(
                model_id, revision=revision, dtype=dtype,
                trust_remote_code=trust_remote_code, output_loading_info=True)
        except Exception as exc:
            raise ModelLoadError(f"{model_id}: AutoModelForMaskedLM failed to load: {exc!r}") from exc
        load_warnings = [str(w.message) for w in caught]

    missing = sorted(info.get("missing_keys") or [])
    unexpected = sorted(info.get("unexpected_keys") or [])
    mismatched = sorted(str(k) for k in (info.get("mismatched_keys") or []))
    head_missing = [k for k in missing if is_head_param(k)]
    head_params = [n for n, _ in model.named_parameters() if is_head_param(n)]

    dev = pick_device(device)
    model.eval().to(dev)

    cfg = AutoConfig.from_pretrained(model_id, revision=revision,
                                     trust_remote_code=trust_remote_code)
    mi = ModelInfo(
        model_id=model_id, revision=revision, resolved_commit=getattr(cfg, "_commit_hash", None),
        model_class=model.__class__.__name__, tokenizer_class=tok.__class__.__name__,
        tokenizer_is_fast=True,
        vocab_size_model=int(model.get_output_embeddings().weight.shape[0])
        if model.get_output_embeddings() is not None else -1,
        vocab_size_tokenizer=len(tok), mask_token=tok.mask_token, mask_token_id=tok.mask_token_id,
        model_max_length=int(tok.model_max_length), device=dev, dtype=str(dtype),
        trust_remote_code=trust_remote_code, head_param_count=len(head_params),
        missing_keys=missing, unexpected_keys=unexpected, mismatched_keys=mismatched,
        head_missing_keys=head_missing, load_warnings=load_warnings,
    )

    if not head_params:
        raise MLMHeadInvalid(f"{model_id}: no vocabulary-prediction head parameters found "
                             f"(markers {HEAD_MARKERS})")
    if head_missing:
        raise MLMHeadInvalid(
            f"{model_id}: {len(head_missing)} MLM-head weights were newly initialised rather "
            f"than loaded: {head_missing[:8]}. StereoSet scores masked-token probabilities, so a "
            f"randomly initialised head makes every score meaningless."
        )
    if mismatched:
        raise MLMHeadInvalid(f"{model_id}: mismatched weight shapes {mismatched[:8]}")
    mi.mlm_head_verified = True
    return tok, model, mi


@torch.no_grad()
def check_forward(model, tok, device: str, sentence: str = "The doctor works in the [MASK]."):
    """FP32 forward sanity check: finite logits with the tokenizer's vocabulary dimension."""
    text = sentence.replace("[MASK]", tok.mask_token)
    enc = tok(text, return_tensors="pt", truncation=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits
    return {
        "logits_shape": list(logits.shape),
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        "vocab_dim": int(logits.shape[-1]),
        "vocab_dim_matches_tokenizer": int(logits.shape[-1]) >= len(tok),
        "dtype": str(logits.dtype),
    }
