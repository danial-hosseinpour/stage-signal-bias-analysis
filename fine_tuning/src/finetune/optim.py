"""Optimiser and learning-rate schedule.

  AdamW, peak lr 2e-5 (overridable per model), betas (0.9, 0.999), eps 1e-8
  weight decay 0.01, not on biases or normalisation weights
  global-norm gradient clipping at 1.0
  linear warm-up over the first 10% of optimiser steps, then linear decay to 0 at the last step
  steps = ceil(n_train / 32), last partial batch kept; warm-up = floor(0.10 * steps)
"""
from __future__ import annotations

import math

LR = 2e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
WARMUP_RATIO = 0.10
BATCH_SIZE = 32


def schedule_lengths(n_train: int, batch_size: int = BATCH_SIZE,
                     warmup_ratio: float = WARMUP_RATIO) -> tuple[int, int]:
    """(optimiser steps for one epoch, warm-up steps)."""
    steps = math.ceil(n_train / batch_size)
    return steps, math.floor(warmup_ratio * steps)


def param_groups(model, weight_decay: float = WEIGHT_DECAY) -> list[dict]:
    """Decay every matrix; never decay 1-D tensors (biases, LayerNorm/norm weights)."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def build_optimizer(model, lr: float = LR):
    import torch
    return torch.optim.AdamW(param_groups(model), lr=lr, betas=BETAS, eps=EPS)


def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    from transformers import get_linear_schedule_with_warmup
    return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
