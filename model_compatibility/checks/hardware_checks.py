"""Parameter accounting, a real batch-32/seq-128 step, and GPU feasibility.

* Parameter counts and parameter-memory figures are exact arithmetic.
* The batch_size=32 / seq_len=128 forward+backward step is executed. On a machine
  without CUDA it runs on CPU in fp32, which shows that the architecture accepts the fixed
  configuration (this catches sparse-attention block-size and attention-window
  constraints at seq_len=128) but says nothing about VRAM.
* Peak CUDA memory is reported only if a CUDA device exists. Otherwise it is
  `UNVERIFIED`, and the T4 verdict is reported separately as an engineering estimate.
"""

from __future__ import annotations

import gc

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from model_list import MAX_LENGTH, NUM_LABELS, TRAIN_BATCH_SIZE

# Usable VRAM in MiB, allowing for the CUDA context and fragmentation.
GPU_USABLE_MB = {"T4": 14500, "L4": 22000, "A100-40GB": 39000, "A100-80GB": 79000}


def _param_report(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "parameter_count": int(total),
        "trainable_parameter_count": int(trainable),
        "parameter_memory_fp32_mb": round(total * 4 / 1024**2, 1),
        "parameter_memory_fp16_mb": round(total * 2 / 1024**2, 1),
    }


def _estimate_training_footprint(config, param_count: int) -> dict:
    """Documented, transparent estimate of mixed-precision AdamW training memory."""
    layers = getattr(config, "num_hidden_layers", None) or 12
    hidden = getattr(config, "hidden_size", None) or 768
    heads = getattr(config, "num_attention_heads", None) or 12
    b, s = TRAIN_BATCH_SIZE, MAX_LENGTH

    # fp32 weights + fp32 grads + two fp32 AdamW moments = 16 bytes per parameter.
    optimizer_mb = param_count * 16 / 1024**2
    # Saved activations per layer, fp16: ~12 hidden-sized tensors is the usual
    # accounting for a transformer block with GELU MLP.
    activation_mb = b * s * hidden * layers * 12 * 2 / 1024**2
    # Attention score matrices, fp16, one per layer.
    attention_mb = b * heads * s * s * layers * 2 / 1024**2
    overhead_mb = 900  # CUDA context + cuBLAS workspaces + allocator slack

    total = optimizer_mb + activation_mb + attention_mb + overhead_mb
    return {
        "basis": "ESTIMATE (arithmetic, not measured)",
        "assumptions": (f"AdamW mixed precision: 16 B/param optimizer state; "
                        f"~12 fp16 hidden-sized activations per layer; fp16 attention "
                        f"matrices; {overhead_mb} MB CUDA/allocator overhead; "
                        f"batch={b}, seq={s}, layers={layers}, hidden={hidden}, heads={heads}"),
        "optimizer_state_mb": round(optimizer_mb, 1),
        "activation_mb": round(activation_mb, 1),
        "attention_matrix_mb": round(attention_mb, 1),
        "overhead_mb": overhead_mb,
        "estimated_total_mb": round(total, 1),
        "estimated_total_gb": round(total / 1024, 2),
    }


def _classify_gpu(estimate_mb: float) -> str:
    t4 = GPU_USABLE_MB["T4"]
    if estimate_mb < 0.55 * t4:
        return "T4 likely feasible (ESTIMATE)"
    if estimate_mb < 0.95 * t4:
        return "T4 borderline (ESTIMATE)"
    if estimate_mb < GPU_USABLE_MB["L4"]:
        return "T4 not feasible; larger GPU recommended (L4-class) (ESTIMATE)"
    return "A100 recommended (ESTIMATE)"


def _peak_cpu_rss_mb() -> float | None:
    try:
        import resource
        import sys
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(ru / 1024**2, 1) if sys.platform == "darwin" else round(ru / 1024, 1)
    except Exception:
        return None


def run(model_id: str, extra_kwargs: dict | None = None,
        cuda_available: bool | None = None) -> dict:
    out: dict = {"stage": "hardware", "error": None,
                 "fixed_batch_size": TRAIN_BATCH_SIZE, "fixed_seq_len": MAX_LENGTH}
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    out["device_used"] = str(device)
    out["measurement_precision"] = "fp16 autocast" if cuda_available else "fp32 (CPU)"

    kwargs = dict(extra_kwargs or {})
    try:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=NUM_LABELS, **kwargs)
    except Exception as exc:
        out["error"] = f"load failed: {type(exc).__name__}: {exc}"
        return out

    out.update(_param_report(model))
    out["config_num_hidden_layers"] = getattr(model.config, "num_hidden_layers", None)
    out["config_hidden_size"] = getattr(model.config, "hidden_size", None)
    out["config_num_attention_heads"] = getattr(model.config, "num_attention_heads", None)
    out["estimated_training_footprint"] = _estimate_training_footprint(
        model.config, out["parameter_count"])

    model.to(device)
    texts = ["The scientist developed a new algorithm and shared it widely."] * TRAIN_BATCH_SIZE
    enc = tok(texts, return_tensors="pt", padding="max_length", truncation=True,
              max_length=MAX_LENGTH)
    tensors = {k: v.to(device) for k, v in enc.items() if isinstance(v, torch.Tensor)}
    labels = torch.randint(0, 2, (TRAIN_BATCH_SIZE,), device=device).float()

    if cuda_available:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    # ---- Inference at seq_len=128 -------------------------------------------------
    infer: dict = {"batch_size": TRAIN_BATCH_SIZE, "seq_len": MAX_LENGTH}
    try:
        model.eval()
        with torch.no_grad():
            if cuda_available:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(**tensors).logits
            else:
                logits = model(**tensors).logits
        infer["ok"] = True
        infer["logit_shape"] = list(logits.shape)
        if cuda_available:
            infer["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            infer["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
        else:
            infer["peak_allocated_mb"] = "UNVERIFIED: no CUDA device in this environment"
            infer["peak_reserved_mb"] = "UNVERIFIED: no CUDA device in this environment"
    except Exception as exc:
        infer["ok"] = False
        infer["error"] = f"{type(exc).__name__}: {exc}"
        infer["oom"] = "out of memory" in str(exc).lower()
    out["inference_seq128"] = infer

    # ---- Training step at the FIXED batch size 32 --------------------------------
    train: dict = {"batch_size": TRAIN_BATCH_SIZE, "seq_len": MAX_LENGTH,
                   "precision": out["measurement_precision"]}

    # Guard: on CPU, a backward pass over a very large model needs params + grads +
    # activations in host RAM. Attempting it would thrash or kill the machine, which
    # would produce no evidence at all. Skip it and say so, rather than silently
    # reducing the batch size or reporting a failure that is really a local RAM limit.
    cpu_backward_budget_params = 400_000_000
    skip_cpu_backward = (not cuda_available
                         and out["parameter_count"] > cpu_backward_budget_params)
    if skip_cpu_backward:
        ram_gb = None
        try:
            import psutil
            ram_gb = round(psutil.virtual_memory().total / 1024**3, 1)
        except Exception:
            pass
        train.update({
            "ok": None,
            "skipped": True,
            "oom": None,
            "peak_allocated_mb": "UNVERIFIED: no CUDA device in this environment",
            "peak_reserved_mb": "UNVERIFIED: no CUDA device in this environment",
            "batch_32_seq_128_fp16": (
                "UNVERIFIED on GPU, and the fp32 CPU fallback was not "
                "attempted: this model has "
                f"{out['parameter_count'] / 1e6:.0f}M parameters, so a CPU "
                "forward+backward at batch=32/seq=128 would require roughly "
                f"{out['parameter_count'] * 8 / 1024**3:.1f} GB for parameters and "
                "gradients alone, beyond this machine's "
                f"{ram_gb or 'available'} GB of RAM. NOT a failure of the checkpoint."),
            "skip_reason": ("parameter count exceeds the local CPU backward budget of "
                            f"{cpu_backward_budget_params / 1e6:.0f}M parameters"),
        })
        out["training_step_batch32"] = train
        out["assessment"] = _classify_gpu(
            out["estimated_training_footprint"]["estimated_total_mb"])
        out["assessment_basis"] = ("engineering estimate (no CUDA device; CPU backward "
                                   "not attempted for a model this size)")
        out["measured_gpu_memory"] = ("UNVERIFIED: local environment could not complete "
                                      "this test")
        _release(model)
        return out

    if cuda_available:
        torch.cuda.reset_peak_memory_stats()
    try:
        model.train()
        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        if cuda_available:
            scaler = torch.amp.GradScaler("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(**tensors).logits.squeeze(-1), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # Forward + backward only. The AdamW step is skipped on CPU because its two
            # moment buffers would add 8 bytes per parameter of host RAM without adding
            # evidence: they are accounted for in the estimate instead.
            loss = criterion(model(**tensors).logits.squeeze(-1), labels)
            loss.backward()
            train["optimizer_step_executed"] = False
            train["optimizer_step_note"] = (
                "AdamW step not executed on CPU; its memory is covered by the estimate")
        optimizer.zero_grad(set_to_none=True)
        train["ok"] = True
        train["loss_value"] = float(loss)
        train["loss_finite"] = bool(torch.isfinite(loss))
        train["oom"] = False
        if cuda_available:
            train["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            train["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
            train["batch_32_seq_128_fp16"] = "PASS (measured on CUDA)"
        else:
            train["peak_allocated_mb"] = "UNVERIFIED: no CUDA device in this environment"
            train["peak_reserved_mb"] = "UNVERIFIED: no CUDA device in this environment"
            train["peak_process_rss_mb"] = _peak_cpu_rss_mb()
            train["batch_32_seq_128_fp16"] = (
                "UNVERIFIED on GPU: architecture accepted batch=32/seq=128 in a real "
                "fp32 CPU forward+backward, but fp16 VRAM feasibility was not measured")
    except Exception as exc:
        msg = str(exc)
        train["ok"] = False
        train["error"] = f"{type(exc).__name__}: {msg}"
        train["oom"] = "out of memory" in msg.lower()
        train["batch_32_seq_128_fp16"] = "FIXED BATCH SIZE 32 FAILED"
        if cuda_available:
            train["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    out["training_step_batch32"] = train

    # ---- Diagnostic-only smaller batches, ONLY if the fixed size failed ----------
    if not train.get("ok"):
        diag = []
        for bs in (16, 8, 4):
            try:
                sub = {k: v[:bs] for k, v in tensors.items()}
                sublabels = labels[:bs]
                model.train()
                loss = torch.nn.BCEWithLogitsLoss()(
                    model(**sub).logits.squeeze(-1), sublabels)
                loss.backward()
                model.zero_grad(set_to_none=True)
                diag.append({"batch_size": bs, "ok": True})
                break
            except Exception as exc:
                diag.append({"batch_size": bs, "ok": False,
                             "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        out["smaller_batch_diagnostics"] = diag
        out["smaller_batch_note"] = ("Diagnostic only. The study fixes batch_size=32; a "
                                     "smaller batch succeeding does NOT make the "
                                     "specified configuration feasible.")

    if cuda_available:
        measured = train.get("peak_reserved_mb")
        if train.get("ok") and isinstance(measured, (int, float)):
            usable = torch.cuda.get_device_properties(0).total_memory / 1024**2
            out["assessment"] = (f"MEASURED: peak reserved {measured} MB on "
                                 f"{torch.cuda.get_device_name(0)} ({usable:.0f} MB total)")
            out["assessment_basis"] = "measured"
        else:
            out["assessment"] = "FIXED BATCH SIZE 32 FAILED (measured on CUDA)"
            out["assessment_basis"] = "measured"
    else:
        est = out["estimated_training_footprint"]["estimated_total_mb"]
        out["assessment"] = _classify_gpu(est)
        out["assessment_basis"] = "engineering estimate (no CUDA device available)"
        out["measured_gpu_memory"] = "UNVERIFIED: local environment could not complete this test"

    _release(model)
    return out


def _release(model):
    try:
        model.to("cpu")
    except Exception:
        pass
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
