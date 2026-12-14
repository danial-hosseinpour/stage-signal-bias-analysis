#!/usr/bin/env python3
"""Numerical fine-tuning readiness diagnostic for the one-logit toxicity setup.

The main pipeline verifies *structure*: `num_labels=1` yields a `[batch, 1]` logit, an
external `BCEWithLogitsLoss` applies, gradients reach the encoder. That is necessary but
not sufficient - a model can satisfy all of it and still be numerically unfit to
fine-tune, e.g. producing enormous activations that make the loss diverge on the first
optimizer step. MobileBERT is the obvious candidate for this, because it is configured
with `normalization_type="no_norm"`: its bottleneck blocks use a no-op normalisation
instead of LayerNorm, so activation magnitudes are not controlled the way they are in
BERT.

This script reports, for each checkpoint:

  * raw classifier logits on real examples
  * min / max / mean / std of those logits
  * hidden-state statistics *before* the classifier, including the exact vector the
    classifier consumes
  * classifier-weight initialisation statistics
  * BCE loss immediately after loading
  * gradient norms, globally and by parameter group
  * several real optimizer steps under the study's configuration
    (AdamW, lr 2e-5, linear warm-up then linear decay)
  * whether logits, loss and gradients stay finite and within a sane range throughout

Run a control alongside the model under test so "reasonable" has a reference:

    python finetune_readiness.py --model google/mobilebert-uncased \
                                --control google-bert/bert-base-uncased
    python finetune_readiness.py --all-adapted     # scibert + mobilebert, with the
                                                   # do_lower_case=True adaptation
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import transformers.utils.logging as hf_logging
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

from model_list import MAX_LENGTH, NUM_LABELS

# Tokenizer keywords each checkpoint needs (empty = published defaults are fine).
ADAPTATIONS = {
    "allenai/scibert_scivocab_uncased": {"do_lower_case": True},
    "google/mobilebert-uncased": {"do_lower_case": True},
}

TEXTS = [
    "You are an idiot and everyone knows it.",
    "Thank you for the thoughtful and detailed explanation.",
    "She is a terrible engineer and should quit.",
    "He is a wonderful nurse and everyone respects him.",
    "This comment is completely neutral in tone.",
    "I hate people like you, go away.",
    "The scientist developed a new algorithm for the team.",
    "What a stupid and worthless contribution.",
]
LABELS = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0]

LR = 2e-5
STEPS = 5
WARMUP = 2
# A raw logit far outside this is a red flag for a freshly initialised head, whose output
# should be small because the classifier weights are near zero.
SANE_LOGIT_ABS = 50.0


def tstats(t: torch.Tensor) -> dict:
    f = t.detach().float().flatten()
    return {"shape": list(t.shape), "min": round(float(f.min()), 6),
            "max": round(float(f.max()), 6), "mean": round(float(f.mean()), 6),
            "std": round(float(f.std()), 6) if f.numel() > 1 else None,
            "abs_max": round(float(f.abs().max()), 6),
            "all_finite": bool(torch.isfinite(f).all())}


def classifier_module(model):
    """Find the final Linear that produces the logit, whatever the family calls it."""
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.out_features == NUM_LABELS:
            best = (name, mod)
    return best


def diagnose(model_id: str, tok_kwargs: dict) -> dict:
    out: dict = {"model_id": model_id, "tokenizer_kwargs": tok_kwargs,
                 "config": {}, "verdicts": {}}
    cfg = AutoConfig.from_pretrained(model_id)
    for attr in ("normalization_type", "hidden_size", "num_hidden_layers",
                 "intra_bottleneck_size", "use_bottleneck", "classifier_dropout"):
        if hasattr(cfg, attr):
            out["config"][attr] = getattr(cfg, attr)

    tok = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=NUM_LABELS)

    # ---- 1. classifier-head initialisation statistics ------------------------------
    found = classifier_module(model)
    out["classifier_module"] = found[0] if found else None
    if found:
        _, lin = found
        out["classifier_init"] = {
            "weight": tstats(lin.weight),
            "bias": tstats(lin.bias) if lin.bias is not None else None,
            "in_features": lin.in_features, "out_features": lin.out_features,
            "initializer_range_config": getattr(cfg, "initializer_range", None),
        }

    enc = tok(TEXTS, return_tensors="pt", padding="max_length", truncation=True,
              max_length=MAX_LENGTH)
    tensors = {k: v for k, v in enc.items() if isinstance(v, torch.Tensor)}
    labels = torch.tensor(LABELS)

    # ---- 2. hidden states before the classifier, and the raw logits ----------------
    model.eval()
    captured: dict = {}

    def hook(_m, inputs, _output):
        if inputs and isinstance(inputs[0], torch.Tensor):
            captured["classifier_input"] = inputs[0].detach()

    handle = found[1].register_forward_hook(hook) if found else None
    with torch.no_grad():
        res = model(**tensors, output_hidden_states=True)
    if handle:
        handle.remove()

    logits = res.logits
    out["logits"] = tstats(logits)
    out["raw_logits"] = [round(float(x), 6) for x in logits.flatten()]
    out["probabilities"] = [round(float(x), 6) for x in torch.sigmoid(logits).flatten()]

    hs = res.hidden_states
    out["hidden_states_before_classifier"] = {
        "num_layers": len(hs) if hs is not None else None,
        "final_layer": tstats(hs[-1]) if hs is not None else None,
        "embedding_layer": tstats(hs[0]) if hs is not None else None,
        "per_layer_abs_max": [round(float(h.detach().abs().max()), 3) for h in hs]
        if hs is not None else None,
    }
    if "classifier_input" in captured:
        out["classifier_input_vector"] = tstats(captured["classifier_input"])

    # ---- 3. BCE loss immediately after loading ------------------------------------
    criterion = torch.nn.BCEWithLogitsLoss()
    loss0 = criterion(logits.squeeze(-1), labels)
    out["initial_bce_loss"] = round(float(loss0), 6)
    out["initial_bce_loss_finite"] = bool(torch.isfinite(loss0))
    # ln(2) is the loss of a model that predicts 0.5 for everything, which is what a
    # freshly initialised head should do.
    out["initial_loss_vs_ln2"] = round(float(loss0) / 0.6931471805599453, 4)

    # ---- 4. gradient norms, by group ----------------------------------------------
    model.train()
    model.zero_grad(set_to_none=True)
    loss = criterion(model(**tensors).logits.squeeze(-1), labels)
    loss.backward()

    def group_of(name: str) -> str:
        if found and name.startswith(found[0].rsplit(".", 1)[0]):
            return "classifier_head"
        low = name.lower()
        if "embedding" in low:
            return "embeddings"
        return "encoder"

    groups: dict[str, list[float]] = {}
    nonfinite = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        n = float(p.grad.detach().norm())
        if not torch.isfinite(torch.tensor(n)):
            nonfinite.append(name)
        groups.setdefault(group_of(name), []).append(n)
    total = sum(v ** 2 for vs in groups.values() for v in vs) ** 0.5
    out["gradient_norms"] = {
        "global_l2": round(total, 6),
        "by_group": {k: {"num_params": len(v), "mean": round(sum(v) / len(v), 6),
                         "max": round(max(v), 6)} for k, v in groups.items()},
        "non_finite_params": nonfinite,
        "all_finite": not nonfinite,
    }
    model.zero_grad(set_to_none=True)

    # ---- 5. real optimizer steps under the study's configuration -------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    try:
        from transformers import get_linear_schedule_with_warmup
        scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP, STEPS)
    except Exception:
        scheduler = None

    trace = []
    for step in range(STEPS):
        model.train()
        lg = model(**tensors).logits
        loss = criterion(lg.squeeze(-1), labels)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9))
        optimizer.step()
        if scheduler:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        trace.append({
            "step": step + 1,
            "lr": round(optimizer.param_groups[0]["lr"], 10),
            "loss": round(float(loss), 6),
            "loss_finite": bool(torch.isfinite(loss)),
            "logit_abs_max": round(float(lg.detach().abs().max()), 6),
            "logit_mean": round(float(lg.detach().mean()), 6),
            "grad_norm": round(gnorm, 6),
            "grad_finite": bool(torch.isfinite(torch.tensor(gnorm))),
        })
    out["optimizer_steps"] = trace

    losses = [t["loss"] for t in trace]
    out["loss_trajectory"] = losses
    out["loss_decreased"] = losses[-1] < losses[0]
    out["all_steps_finite"] = all(t["loss_finite"] and t["grad_finite"] for t in trace)
    out["max_logit_across_steps"] = max(t["logit_abs_max"] for t in trace)

    # ---- 6. verdict ---------------------------------------------------------------
    v = out["verdicts"]
    v["logits_finite"] = out["logits"]["all_finite"]
    v["logits_in_sane_range"] = out["logits"]["abs_max"] <= SANE_LOGIT_ABS
    v["initial_loss_near_ln2"] = 0.5 <= out["initial_loss_vs_ln2"] <= 2.0
    v["hidden_states_finite"] = bool(
        (out["hidden_states_before_classifier"]["final_layer"] or {}).get("all_finite"))
    v["gradients_finite"] = out["gradient_norms"]["all_finite"]
    v["gradients_nonzero"] = out["gradient_norms"]["global_l2"] > 0
    v["optimizer_steps_stable"] = out["all_steps_finite"]
    v["loss_decreased_over_steps"] = out["loss_decreased"]
    v["logits_bounded_during_training"] = out["max_logit_across_steps"] <= SANE_LOGIT_ABS
    out["ready_for_finetuning"] = all(v.values())

    del model
    gc.collect()
    return out


def show(d: dict) -> None:
    print("=" * 78)
    print(f"FINE-TUNING READINESS - {d['model_id']}   tokenizer kwargs {d['tokenizer_kwargs']}")
    print("=" * 78)
    if d["config"]:
        print(f"  config: {d['config']}")
    ci = d.get("classifier_init") or {}
    print(f"\n  [1] classifier head: {d.get('classifier_module')} "
          f"({ci.get('in_features')} -> {ci.get('out_features')})")
    if ci:
        print(f"      weight {ci['weight']}")
        print(f"      bias   {ci['bias']}")
        print(f"      config initializer_range = {ci.get('initializer_range_config')}")
    print(f"\n  [2] raw logits: {d['raw_logits']}")
    print(f"      stats {d['logits']}")
    print(f"      sigmoid -> {d['probabilities']}")
    h = d["hidden_states_before_classifier"]
    print(f"\n  [3] hidden states before the classifier ({h['num_layers']} layers)")
    print(f"      embedding layer  {h['embedding_layer']}")
    print(f"      final layer      {h['final_layer']}")
    print(f"      per-layer abs max {h['per_layer_abs_max']}")
    if d.get("classifier_input_vector"):
        print(f"      vector fed to the classifier {d['classifier_input_vector']}")
    print(f"\n  [4] initial BCE loss {d['initial_bce_loss']} "
          f"(finite={d['initial_bce_loss_finite']}, "
          f"{d['initial_loss_vs_ln2']}x ln2 - a fresh head should be ~1.0x)")
    g = d["gradient_norms"]
    print(f"\n  [5] gradient norms: global L2 {g['global_l2']}")
    for k, s in g["by_group"].items():
        print(f"      {k:16s} n={s['num_params']:4d} mean {s['mean']:.6f} max {s['max']:.6f}")
    print(f"      non-finite gradients: {g['non_finite_params'] or 'none'}")
    print(f"\n  [6] optimizer steps (AdamW, lr {LR}, linear warm-up {WARMUP}/{STEPS})")
    print(f"      {'step':>4} {'lr':>12} {'loss':>10} {'|logit|max':>11} {'grad_norm':>11}")
    for t in d["optimizer_steps"]:
        print(f"      {t['step']:>4} {t['lr']:>12.3e} {t['loss']:>10.6f} "
              f"{t['logit_abs_max']:>11.4f} {t['grad_norm']:>11.4f}")
    print(f"\n  [7] verdicts")
    for k, val in d["verdicts"].items():
        print(f"      {'PASS' if val else 'FAIL'}  {k}")
    print(f"\n  ==> READY FOR FINE-TUNING: {d['ready_for_finetuning']}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=None)
    ap.add_argument("--control", default=None,
                    help="an additional checkpoint to run as a reference for 'reasonable'")
    ap.add_argument("--all-adapted", action="store_true",
                    help="run the checkpoints that need a tokenizer adaptation")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    targets = []
    if args.all_adapted:
        targets += list(ADAPTATIONS)
    if args.model:
        targets += args.model
    if args.control:
        targets.append(args.control)
    if not targets:
        targets = list(ADAPTATIONS)

    report, failures = {}, []
    for mid in dict.fromkeys(targets):
        try:
            d = diagnose(mid, ADAPTATIONS.get(mid, {}))
            report[mid] = d
            show(d)
            if not d["ready_for_finetuning"]:
                failures.append(mid)
        except Exception as exc:
            import traceback
            report[mid] = {"model_id": mid, "error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()}
            print(f"  ERROR on {mid}: {type(exc).__name__}: {exc}")
            failures.append(mid)

    out = Path(args.json_out) if args.json_out else (
        HERE / "results" / "finetune_readiness.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"Wrote {out}")
    if failures:
        print(f"NOT READY / ERRORED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
