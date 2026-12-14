"""Final score generation: FP32, no autocast, TF32 off, eval mode.

Rows are scored in the order given (the frozen id order), never re-sorted by length, with the
training tokenization (right truncation at 128, dynamic padding). `toxicity_score =
sigmoid(logit)` is computed in float64 from the FP32 logit.
"""
from __future__ import annotations

import numpy as np


def fp32_mode() -> dict:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"matmul_allow_tf32": False, "cudnn_allow_tf32": False,
            "float32_matmul_precision": "highest", "autocast": False}


def logits(model, tok, texts: list[str], batch_size: int, device) -> np.ndarray:
    import torch
    from finetune import loading
    fp32_mode()
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = loading.tokenize(tok, texts[i:i + batch_size]).to(device)
            lg = model(**enc).logits.float().squeeze(-1)
            out.append(lg.double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def scores(model, tok, texts: list[str], batch_size: int, device) -> np.ndarray:
    lg = logits(model, tok, texts, batch_size, device)
    return 1.0 / (1.0 + np.exp(-lg))
