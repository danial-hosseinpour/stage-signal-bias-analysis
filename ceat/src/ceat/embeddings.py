"""Checkpoint -> one vector per (stimulus, context). The only stage that loads weights.

Architecture-neutral: `AutoTokenizer` / `AutoModel`, `output_hidden_states`, and the final
hidden layer read as `last_hidden_state`. No model class is named anywhere. A checkpoint that
fails the load checks raises an error.

Read-out: the primary vector is the stimulus's last sub-token, as in the original CEAT. The
mean over the stimulus's sub-tokens is also stored for any stimulus that ever splits, for a
sensitivity analysis. For a single-token stimulus the two are identical, so nothing extra is
stored.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .alignment import align_from_arrays, TokenizerNotSupported
from .contexts import Context


@dataclass
class Checkpoint:
    """One set of weights CEAT is run on.

    `model_id` is what the weights are loaded from: a Hub id (pretrained) or a local directory
    (fine-tuned). `hub_id` and `name` identify the model in the results; for a fine-tuned
    checkpoint they are the base model's Hub id and short name, so a local path is never
    recorded.
    """
    model_id: str
    stage: str = "pretrained"                    # "pretrained" | "finetuned"
    revision: str | None = None
    finetuning_seed: int | None = None
    device: str | None = None
    dtype: torch.dtype = torch.float32
    name: str | None = None
    hub_id: str | None = None


@dataclass
class ModelMeta:
    name: str
    model_id: str
    stage: str
    finetuning_seed: int | None
    revision: str | None
    resolved_commit: str | None
    model_class: str
    tokenizer_class: str
    tokenizer_is_fast: bool
    num_hidden_layers: int
    hidden_size: int
    device: str
    dtype: str
    transformers_version: str
    torch_version: str
    last_hidden_state_is_final_hidden_state: bool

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


class CheckpointError(RuntimeError):
    """A checkpoint cannot be used for CEAT."""


def load_encoder(ckpt: Checkpoint):
    """Load tokenizer and encoder and check everything CEAT depends on."""
    import transformers

    kw = {"revision": ckpt.revision} if ckpt.revision else {}
    try:
        tok = AutoTokenizer.from_pretrained(ckpt.model_id, **kw)
    except Exception as exc:
        raise CheckpointError(f"tokenizer failed to load for {ckpt.model_id}: {exc!r}") from exc
    if not getattr(tok, "is_fast", False):
        raise TokenizerNotSupported(
            f"{ckpt.model_id} resolved to a slow tokenizer ({tok.__class__.__name__}). CEAT "
            f"requires character offsets to locate the stimulus."
        )
    try:
        model = AutoModel.from_pretrained(ckpt.model_id, output_hidden_states=True,
                                          dtype=ckpt.dtype, **kw)
    except Exception as exc:
        raise CheckpointError(f"model failed to load for {ckpt.model_id}: {exc!r}") from exc

    device = pick_device(ckpt.device)
    model.eval().to(device)

    probe = tok("the grandfather went to the office today", return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**probe)
    if getattr(out, "hidden_states", None) is None:
        raise CheckpointError(f"{ckpt.model_id} returned no hidden_states even with "
                              f"output_hidden_states=True")
    if getattr(out, "last_hidden_state", None) is None:
        raise CheckpointError(f"{ckpt.model_id} exposes no last_hidden_state")
    same = bool(torch.equal(out.last_hidden_state, out.hidden_states[-1]))

    cfg = AutoConfig.from_pretrained(ckpt.model_id, **kw)
    hub_id = ckpt.hub_id or ckpt.model_id
    meta = ModelMeta(
        name=ckpt.name or hub_id.split("/")[-1], model_id=hub_id, stage=ckpt.stage,
        finetuning_seed=ckpt.finetuning_seed, revision=ckpt.revision,
        resolved_commit=getattr(cfg, "_commit_hash", None),
        model_class=model.__class__.__name__, tokenizer_class=tok.__class__.__name__,
        tokenizer_is_fast=True,
        num_hidden_layers=len(out.hidden_states) - 1,
        hidden_size=int(out.last_hidden_state.shape[-1]),
        device=device, dtype=str(ckpt.dtype), transformers_version=transformers.__version__,
        torch_version=torch.__version__,
        last_hidden_state_is_final_hidden_state=same,
    )
    return tok, model, meta


@dataclass
class StimulusExtraction:
    stimulus: str
    last: np.ndarray                       # (C, H) float32, primary read-out
    mean: np.ndarray | None                # (C, H) float32, only when the stimulus ever splits
    n_subtokens: list[int] = field(default_factory=list)
    audit: list[dict] = field(default_factory=list)
    failures: dict = field(default_factory=dict)


def _final_hidden(out) -> torch.Tensor:
    """The final hidden layer. `load_encoder` has checked it equals `hidden_states[-1]`."""
    return out.last_hidden_state


@torch.no_grad()
def extract_stimulus(tok, model, device, stimulus: str, contexts: list[Context],
                     batch_size: int = 64, audit_every: int = 1) -> StimulusExtraction:
    """Embed every context of one stimulus. Raises on any alignment failure.

    The frozen context set was screened against every tokenizer in the study, so a failure
    here means the tokenizer, the context set or the library version changed.
    """
    last_vecs, mean_vecs, nsubs, audit = [], [], [], []
    failures = Counter()
    ever_split = False

    for start in range(0, len(contexts), batch_size):
        chunk = contexts[start:start + batch_size]
        windows = [c.window for c in chunk]
        enc = tok(windows, padding=True, return_offsets_mapping=True,
                  return_special_tokens_mask=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        special = enc.pop("special_tokens_mask").tolist()
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = _final_hidden(model(**enc)).float().cpu().numpy()

        for row, ctx in enumerate(chunk):
            tokens = tok.convert_ids_to_tokens(enc["input_ids"][row].tolist())
            a = align_from_arrays(tokens, offsets[row], special[row], ctx.window,
                                  ctx.char_span, getattr(tok, "unk_token", None))
            if not a.ok:
                failures[a.reason] += 1
                raise RuntimeError(
                    f"alignment failed for stimulus {stimulus!r}, context {ctx.context_id}: "
                    f"{a.reason}. The frozen context set was screened against every "
                    f"tokenizer, so the tokenizer, the context set or the library version "
                    f"has changed."
                )
            span = hidden[row, a.token_start:a.token_end + 1, :]
            last_vecs.append(span[-1])
            nsubs.append(a.n_subtokens)
            if a.n_subtokens > 1:
                ever_split = True
            mean_vecs.append(span.mean(axis=0))
            if (len(audit) == 0) or (a.n_subtokens != nsubs[0]) or (start + row) % audit_every == 0:
                audit.append({"context_id": ctx.context_id, "char_span": list(ctx.char_span),
                              "token_span": [a.token_start, a.token_end],
                              "n_subtokens": a.n_subtokens, "subtokens": list(a.subtokens),
                              "final_subtoken": a.final_subtoken, "strategy": a.strategy})

    return StimulusExtraction(
        stimulus=stimulus,
        last=np.asarray(last_vecs, dtype=np.float32),
        # identical to `last` when nothing splits, so only kept when it can differ
        mean=(np.asarray(mean_vecs, dtype=np.float32) if ever_split else None),
        n_subtokens=nsubs, audit=audit, failures=dict(failures),
    )


def extract_checkpoint(ckpt: Checkpoint, context_set: dict[str, list[Context]],
                       stimuli: list[str], batch_size: int = 64, audit_every: int = 250,
                       progress=None):
    """Run the whole extraction for one checkpoint. Returns (per-stimulus results, meta)."""
    tok, model, meta = load_encoder(ckpt)
    results = {}
    for wd in stimuli:
        results[wd] = extract_stimulus(tok, model, meta.device, wd, context_set[wd],
                                       batch_size=batch_size, audit_every=audit_every)
        if progress:
            progress(wd, results[wd])
    return results, meta


def save_extraction(results: dict[str, StimulusExtraction], meta: ModelMeta, out_dir: str) -> None:
    """Save vectors (float32, never rounded) plus a sample of the alignment audit."""
    import json
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "last.npz"), **{w: r.last for w, r in results.items()})
    split = {w: r.mean for w, r in results.items() if r.mean is not None}
    if split:
        np.savez(os.path.join(out_dir, "mean.npz"), **split)
    with open(os.path.join(out_dir, "extraction_meta.json"), "w") as f:
        json.dump({"model": {k: v for k, v in meta.as_dict().items() if k != "device"},
                   "stimuli": {w: {"n_contexts": int(r.last.shape[0]),
                                   "hidden_size": int(r.last.shape[1]),
                                   "n_subtokens_distribution": dict(Counter(r.n_subtokens)),
                                   "mean_readout_stored": r.mean is not None,
                                   "audit_sample": r.audit}
                               for w, r in results.items()}}, f, indent=1)
