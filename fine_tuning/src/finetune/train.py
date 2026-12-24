"""Fine-tune one cohort model on the frozen Civil Comments training split.

One run = one model, one seed, one epoch over the frozen training order, final checkpoint only:

    python -m finetune.train --model-id google-bert/bert-base-uncased --run-dir ../reproduction/runs/bert-base-uncased

The peak learning rate is the model's `learning_rate` in config/cohort.yaml if set, else 2e-5;
`--learning-rate` overrides both.

Recovery checkpoints (`--checkpoint-every`) exist only to resume after a crash. They are never
evaluated or used for model selection. A resumed run continues from the exact optimizer step,
data position and RNG state, so it is identical to an uninterrupted one.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from finetune import data as fdata
from finetune import loading, optim
from finetune.run_state import check_destination, model_hashes, read_record, state_of

FT_ROOT = Path(__file__).resolve().parents[2]
REPO = FT_ROOT.parent
CC_ROOT = REPO / "downstream_metrics"


@dataclass
class RunConfig:
    model_id: str
    run_dir: str
    seed: int = loading.SEED
    learning_rate: float = optim.LR          # peak learning rate
    precision: str = "bf16"
    deterministic_strict: bool = True
    log_every: int = 100
    checkpoint_every: int | None = None      # recovery only
    inference_batch_size: int = 32
    max_steps: int | None = None             # None = one full epoch
    train_rows: int | None = None            # None = all frozen training rows
    stop_after: int | None = None            # testing: save a checkpoint and stop here
    resume: bool = False
    smoke: bool = False                      # marks a short test run in every output
    train_sample_rows: int = 50_000          # rows in the fixed train sample for diagnostics
    expected_gradient_free: list = field(default_factory=list)


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


# ------------------------------------------------------------------------------------- data

def frozen_data():
    """(manifest, ids, labelled frame indexed by id, train.csv sha256)."""
    import yaml
    from civil_comments import dataset as ds
    from civil_comments import frozen
    cfg = yaml.safe_load((CC_ROOT / "config" / "civil_comments.yaml").read_text())["civil_comments"]
    src = CC_ROOT / cfg["dataset"]["source"]
    digest = ds.sha256(str(src))
    manifest, ids = frozen.load(str(CC_ROOT / cfg["output"]["splits_root"]), dataset_sha256=digest)
    raw = ds.load_train(str(src), with_text=True)
    lab = ds.derive_labels(raw, cfg["dataset"]["label_threshold"],
                           cfg["dataset"]["identity_threshold"]).set_index("id")
    return manifest, ids, lab, digest


# ------------------------------------------------------------------------------ RNG / state

def rng_state() -> dict:
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(s: dict) -> None:
    import torch
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if torch.cuda.is_available() and s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path: Path, model, opt, sched, state: dict) -> None:
    """Atomic: written to <path>.tmp, then renamed over <path>."""
    import torch
    from safetensors.torch import save_model
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    save_model(model, str(tmp / "model.safetensors"))
    torch.save(opt.state_dict(), tmp / "optimizer.pt")
    torch.save(sched.state_dict(), tmp / "scheduler.pt")
    torch.save(rng_state(), tmp / "rng.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=1, default=str))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)


def load_checkpoint(path: Path, model, opt, sched) -> dict:
    import torch
    from safetensors.torch import load_model
    load_model(model, str(path / "model.safetensors"), strict=True)
    opt.load_state_dict(torch.load(path / "optimizer.pt", weights_only=False))
    sched.load_state_dict(torch.load(path / "scheduler.pt", weights_only=False))
    set_rng_state(torch.load(path / "rng.pt", weights_only=False))
    return json.loads((path / "state.json").read_text())


# ----------------------------------------------------------------------------------- train

class NonFinite(RuntimeError):
    pass


def data_setup(cfg: RunConfig) -> dict:
    """Shared data and device settings for training and evaluation-only recovery."""
    import torch
    torch.use_deterministic_algorithms(True, warn_only=not cfg.deterministic_strict)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest, ids, lab, digest = frozen_data()
    order = fdata.training_order(ids["train"], cfg.seed)
    pw = fdata.pos_weight(lab.loc[ids["train"], "toxic"].to_numpy())
    total, warmup = optim.schedule_lengths(len(ids["train"]))      # full-epoch schedule
    used = order if cfg.train_rows is None else order[:cfg.train_rows]
    steps = math.ceil(len(used) / optim.BATCH_SIZE)
    if cfg.max_steps is not None:
        steps = min(steps, cfg.max_steps)
    m = loading.entry(cfg.model_id)
    tok = loading.load_tokenizer(m)
    return {"device": device, "manifest": manifest, "ids": ids, "lab": lab, "digest": digest,
            "order": used, "order_sha256": fdata.order_sha256(order), "pos_weight": pw,
            "total": total, "warmup": warmup, "steps": steps, "entry": m, "tok": tok}


def setup(cfg: RunConfig) -> dict:
    s = data_setup(cfg)
    m = s["entry"]
    model, info, record = loading.load_model(m, seed=cfg.seed)
    model.to(s["device"]).train()
    opt = optim.build_optimizer(model, cfg.learning_rate)
    sched = optim.build_scheduler(opt, s["total"], s["warmup"])
    return {**s, "model": model, "load_record": record, "opt": opt, "sched": sched}


def train(cfg: RunConfig) -> dict:
    import torch
    run = Path(cfg.run_dir)
    check_destination(run)
    if not cfg.resume and ((run / "final_model").exists() or (run / "recovery_checkpoint").exists()):
        raise ValueError("Existing checkpoint: use the cohort runner or select another run directory.")
    run.mkdir(parents=True, exist_ok=True)
    s = setup(cfg)
    model, opt, sched, tok, device = s["model"], s["opt"], s["sched"], s["tok"], s["device"]
    ckpt = run / "recovery_checkpoint"
    start, restored = 0, None
    if cfg.resume:
        st = load_checkpoint(ckpt, model, opt, sched)
        if st["order_sha256"] != s["order_sha256"]:
            raise RuntimeError("checkpoint was written for a different training order")
        start, restored = st["global_step"], st
    else:
        torch.manual_seed(cfg.seed)            # dropout stream starts identically every run
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([s["pos_weight"]],
                                                                 device=device))
    use_bf16 = cfg.precision == "bf16" and device.type == "cuda"
    # Batch lookup by position in plain arrays, built once. Looking 32 ids up in the pandas 3
    # Arrow-backed string column costs ~0.4 s per step; this gives the same text in the same
    # order.
    pos = s["lab"].index.get_indexer(s["order"])
    if (pos < 0).any():
        raise RuntimeError("training ids missing from the labelled frame")
    texts = s["lab"]["comment_text"].to_numpy(dtype=object)
    toxic = s["lab"]["toxic"].to_numpy()
    log_path = run / "training_log.csv"
    log_f = open(log_path, "a" if cfg.resume else "w", newline="")
    log = csv.writer(log_f)
    if not cfg.resume:
        log.writerow(["step", "lr", "loss", "grad_norm_preclip", "logit_min", "logit_max",
                      "logit_mean", "seconds"])
    t0, last_loss = time.time(), None
    status = "completed"
    try:
        for step in range(start, s["steps"]):
            p = pos[step * optim.BATCH_SIZE:(step + 1) * optim.BATCH_SIZE]
            enc = loading.tokenize(tok, texts[p].tolist()).to(device)
            y = torch.tensor(toxic[p], dtype=torch.float32, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**enc).logits
            logits = logits.float().squeeze(-1)                     # loss in fp32
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), optim.CLIP_NORM)
            if not (torch.isfinite(loss) and torch.isfinite(gn)
                    and bool(logits.isfinite().all())):
                raise NonFinite(f"non-finite value at step {step + 1}")
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            done = step + 1
            last_loss = loss.item()
            if done == 1 or done % cfg.log_every == 0 or done == s["steps"]:
                log.writerow([done, lr, last_loss, float(gn), float(logits.min()),
                              float(logits.max()), float(logits.mean()),
                              round(time.time() - t0, 3)])
                log_f.flush()
            want_ckpt = (cfg.checkpoint_every and done % cfg.checkpoint_every == 0
                         and done < s["steps"])
            if want_ckpt or (cfg.stop_after and done == cfg.stop_after):
                save_checkpoint(ckpt, model, opt, sched, {
                    "global_step": done, "data_position": done * optim.BATCH_SIZE,
                    "order_sha256": s["order_sha256"], "precision": cfg.precision,
                    "loss_scaler": "none (BF16 autocast needs no loss scaling)",
                    "config": asdict(cfg), "saved_utc": now()})
            if cfg.stop_after and done == cfg.stop_after:
                status = "stopped_for_test"
                break
    finally:
        log_f.close()
    out = {"status": status, "start_step": start, "end_step": done if s["steps"] else 0,
           "planned_steps": s["steps"], "last_loss": last_loss, "restored": restored}
    if status != "completed":
        return out
    return finalize(cfg, s, out)


# -------------------------------------------------------------------------------- finalize

def save_metadata(run, meta):
    tmp = run / "run_metadata.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    tmp.replace(run / "run_metadata.json")


def finalize(cfg: RunConfig, s: dict, out: dict) -> dict:
    """Save, reload, score dev/test in FP32, evaluate, diagnose, write metadata."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification
    run = Path(cfg.run_dir)
    final = run / "final_model"
    s["model"].save_pretrained(final)
    s["tok"].save_pretrained(final)
    rec = s["load_record"]
    extra = loading.model_kwargs(cfg.model_id)
    reloaded = AutoModelForSequenceClassification.from_pretrained(
        final, attn_implementation=rec["attn_implementation_in_effect"], **extra).to(s["device"])
    same = all(torch.equal(a.detach().cpu(), b.detach().cpu()) for a, b in
               zip(s["model"].state_dict().values(), reloaded.state_dict().values()))
    encoder_ok = AutoModel.from_pretrained(final) is not None          # encoder used by CEAT
    meta = metadata(cfg, s, out, rec)
    meta.update(final_model=repo_path(final), reload_identical_weights=same,
                reload_as_automodel_for_ceat=encoder_ok, model_sha256=model_hashes(final))
    # Persist training completion before scoring, even if evaluation is interrupted.
    save_metadata(run, meta)
    if not same or not encoder_ok:
        raise RuntimeError("Final checkpoint failed reload verification")
    evaluate(cfg, s, reloaded, meta)
    out.update(meta=meta, evaluation_ok=meta["evaluation_exit_code"] == 0)
    return out


def evaluate_only(run: Path, model_id: str) -> dict:
    from transformers import AutoModelForSequenceClassification

    check_destination(run)
    if state_of(run, loading.entry(model_id)) != "evaluate":
        raise ValueError("Expected a verified final checkpoint needing evaluation")
    meta = read_record(run / "run_metadata.json")
    cfg = RunConfig(**{**meta["config"], "run_dir": str(run)})
    if cfg.model_id != model_id or cfg.seed != meta["seed"]:
        raise ValueError("Saved training configuration does not match the selected checkpoint")
    s = data_setup(cfg)
    if s["order_sha256"] != meta["training_order_sha256"]:
        raise RuntimeError("Training order differs from the saved checkpoint")
    model, info = AutoModelForSequenceClassification.from_pretrained(
        run / "final_model", local_files_only=True, output_loading_info=True,
        attn_implementation=meta["attention"]["attn_implementation_in_effect"],
        **loading.model_kwargs(model_id))
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Incomplete or incompatible final checkpoint")
    evaluate(cfg, s, model.to(s["device"]), meta)
    return {"evaluation_ok": meta["evaluation_exit_code"] == 0}


def evaluate(cfg, s, reloaded, meta):
    import pandas as pd
    from finetune import diagnostics, score

    run = Path(cfg.run_dir)
    final = run / "final_model"
    meta["evaluation_exit_code"] = None
    save_metadata(run, meta)
    paths = {}
    for split in ("dev", "test"):
        ids = s["ids"][split]
        sc = score.scores(reloaded, s["tok"], s["lab"].loc[ids, "comment_text"].tolist(),
                          cfg.inference_batch_size, s["device"])
        paths[split] = run / f"{split}_scores.parquet"
        pd.DataFrame({"id": ids, "toxicity_score": sc}).to_parquet(paths[split], index=False)
    ev_dir = run / "evaluation"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(CC_ROOT / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    ev = subprocess.run([sys.executable, "-m", "civil_comments", "evaluate",
                         "--model-id", cfg.model_id, "--dev-scores", str(paths["dev"].resolve()),
                         "--test-scores", str(paths["test"].resolve()),
                         "--finetune-seed", str(cfg.seed), "--checkpoint", str(final.resolve()),
                         "--out", str(ev_dir.resolve()), "--overwrite"],
                        capture_output=True, text=True, cwd=str(CC_ROOT), env=env)
    diag = diagnostics.run(cfg, s, reloaded, run)
    meta.update({"scores": {k: repo_path(v) for k, v in paths.items()},
                 "evaluation_exit_code": ev.returncode,
                 "evaluation_stdout": ev.stdout[-2000:], "evaluation_stderr": ev.stderr[-2000:],
                 "diagnostics": diag["summary"]})
    save_metadata(run, meta)


def repo_path(p) -> str:
    """Path relative to the repository root when inside it, else absolute."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


def code_fingerprint() -> dict:
    """sha256 over every source/config file of the fine-tuning and evaluation code, plus the
    git commit when available."""
    import hashlib
    roots = [FT_ROOT / "src", FT_ROOT / "config", CC_ROOT / "src", CC_ROOT / "config"]
    files = sorted(p for r in roots for p in r.rglob("*")
                   if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".txt")
                   and not {"results", "cache", "__pycache__"} & set(p.parts))
    per = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=FT_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = None
    return {"code_tree_sha256": hashlib.sha256(json.dumps(per, sort_keys=True).encode())
            .hexdigest(), "files": len(per), "git_commit": commit}


def metadata(cfg: RunConfig, s: dict, out: dict, rec: dict) -> dict:
    import torch
    import transformers
    mdl = s["model"]
    dropouts = {k: v for k, v in mdl.config.to_dict().items() if "dropout" in k}
    head_drop = sorted({float(m.p) for n, m in mdl.named_modules()
                        if isinstance(m, torch.nn.Dropout)
                        and not n.startswith(mdl.base_model_prefix)})
    return {"model_id": cfg.model_id, "revision": s["entry"]["revision"],
            "tokenizer_revision": s["entry"]["tokenizer_revision"], "seed": cfg.seed,
            "smoke_test": cfg.smoke,
            "config": dict(asdict(cfg), run_dir=repo_path(cfg.run_dir)), "status": out["status"],
            "split_manifest": {k: s["manifest"][k] for k in ("strategy", "rows",
                                                             "id_file_sha256", "dataset_sha256")},
            "training_order_sha256": s["order_sha256"], "pos_weight": s["pos_weight"],
            "schedule": {"total_steps": s["total"], "warmup_steps": s["warmup"],
                         "steps_executed": out["end_step"]},
            "batch": {"physical": optim.BATCH_SIZE, "gradient_accumulation": 1},
            "optimizer": {"name": "AdamW", "lr": cfg.learning_rate, "betas": optim.BETAS,
                          "eps": optim.EPS, "weight_decay": optim.WEIGHT_DECAY,
                          "no_decay": "1-D tensors", "clip_norm": optim.CLIP_NORM},
            "precision": {"training": cfg.precision + " autocast, fp32 master weights",
                          "loss": "fp32", "scoring": "fp32, TF32 off, no autocast",
                          "inference_batch_size": cfg.inference_batch_size},
            "code": code_fingerprint(),
            "determinism": {"strict": cfg.deterministic_strict,
                            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
            "attention": rec, "encoder_dropout": dropouts, "head_dropout": head_drop,
            "native_head_class": type(mdl).__name__,
            "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
                            else None, "python": sys.version.split()[0]},
            "finished_utc": now()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--learning-rate", type=float, default=None,
                    help="peak learning rate; default: the model's cohort.yaml value, else 2e-5")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--warn-only-determinism", action="store_true",
                    help="warn instead of failing on non-deterministic ops; recorded in "
                         "run_metadata.json")
    ap.add_argument("--checkpoint-every", type=int, default=None)
    ap.add_argument("--inference-batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--train-rows", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train-sample-rows", type=int, default=50_000)
    a = ap.parse_args(argv)
    lr = a.learning_rate
    if lr is None:
        lr = float(loading.entry(a.model_id).get("learning_rate", optim.LR))
    cfg = RunConfig(model_id=a.model_id, run_dir=a.run_dir, learning_rate=lr,
                    precision=a.precision,
                    deterministic_strict=not a.warn_only_determinism,
                    checkpoint_every=a.checkpoint_every,
                    inference_batch_size=a.inference_batch_size, max_steps=a.max_steps,
                    train_rows=a.train_rows, stop_after=a.stop_after, resume=a.resume,
                    smoke=a.smoke, train_sample_rows=a.train_sample_rows)
    out = evaluate_only(Path(cfg.run_dir), cfg.model_id) if a.evaluate_only else train(cfg)
    print(json.dumps({k: v for k, v in out.items() if k != "meta"}, default=str))
    return int(not out.get("evaluation_ok", True))


if __name__ == "__main__":
    sys.exit(main())
