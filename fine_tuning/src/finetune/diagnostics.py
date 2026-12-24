"""Report-only training diagnostics: loss and learning-rate curves, train/dev gap, score
distributions and weight change.

Nothing here selects a checkpoint, changes a setting or retrains: dev is used only for tau*.
Output: <run>/diagnostics/diagnostics.md, diagnostics.json and two PNG plots.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from finetune import loading, optim, score

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
SAT = 1e-6


def planned_lr(step: int, total: int, warmup: int, lr: float = optim.LR) -> float:
    """LR used by optimizer step `step` (1-based) under get_linear_schedule_with_warmup."""
    k = step - 1
    if k < warmup:
        return lr * k / max(1, warmup)
    return lr * max(0.0, (total - k) / max(1, total - warmup))


def _bce(y, s, pw=1.0):
    s = np.clip(s, 1e-12, 1 - 1e-12)
    return float(np.mean(-(pw * y * np.log(s) + (1 - y) * np.log(1 - s))))


def curves(run: Path, total: int, warmup: int, lr: float = optim.LR) -> dict:
    """Loss curve, gradient norm and LR against the planned schedule."""
    log = pd.read_csv(run / "training_log.csv")
    plan = np.array([planned_lr(int(st), total, warmup, lr) for st in log["step"]])
    lr_dev = np.abs(log["lr"].to_numpy() - plan)
    n = max(1, len(log) // 10)
    first, last = float(log["loss"].head(n).mean()), float(log["loss"].tail(n).mean())
    med = float(log["loss"].median())
    flags = []
    if len(log) > 2 and float(log["loss"].std()) < 1e-6:
        flags.append("loss curve is flat")
    if len(log) >= 10 and last > first:
        flags.append("loss is higher at the end than at the start")
    spikes = log.loc[log["loss"] > 5 * med, "step"].tolist() if med > 0 else []
    if spikes:
        flags.append(f"loss spikes (> 5x median) at steps {spikes[:10]}")
    if float(lr_dev.max()) > 1e-12:
        flags.append(f"LR deviates from the planned schedule by up to {float(lr_dev.max()):.3g}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
        ax[0].plot(log["step"], log["loss"])
        ax[0].set_ylabel("training loss")
        ax[1].plot(log["step"], log["grad_norm_preclip"])
        ax[1].axhline(optim.CLIP_NORM, ls="--", lw=0.8)
        ax[1].set_ylabel("grad norm (pre-clip)")
        ax[2].plot(log["step"], log["lr"], label="logged")
        ax[2].plot(log["step"], plan, ls="--", label="planned")
        ax[2].set_ylabel("learning rate")
        ax[2].set_xlabel("optimizer step")
        ax[2].legend()
        fig.tight_layout()
        fig.savefig(run / "diagnostics" / "training_curves.png", dpi=110)
        plt.close(fig)
    except Exception as exc:                                    # plots are optional
        flags.append(f"plot not written: {exc}")
    return {"logged_points": int(len(log)), "loss_first_10pct": first, "loss_last_10pct": last,
            "grad_norm_max": float(log["grad_norm_preclip"].max()),
            "grad_norm_median": float(log["grad_norm_preclip"].median()),
            "lr_max_abs_deviation_from_plan": float(lr_dev.max()), "flags": flags}


def gap(cfg, s, model, run: Path) -> dict:
    """A fixed 50,000-row training sample against the full dev set, scored identically."""
    from civil_comments import metrics
    train_ids = s["ids"]["train"]
    k = min(cfg.train_sample_rows, len(train_ids))
    sample = np.sort(np.random.default_rng(cfg.seed).choice(train_ids, k, replace=False))
    lab = s["lab"]
    st = score.scores(model, s["tok"], lab.loc[sample, "comment_text"].tolist(),
                      cfg.inference_batch_size, s["device"])
    yt = lab.loc[sample, "toxic"].to_numpy().astype(float)
    dev = pd.read_parquet(run / "dev_scores.parquet")
    yd = lab.loc[dev["id"].to_numpy(), "toxic"].to_numpy().astype(float)
    sd = dev["toxicity_score"].to_numpy()
    pw = s["pos_weight"]
    out = {"train_sample_rows": int(k),
           "train_sample_sha256": __import__("hashlib").sha256(
               "\n".join(map(str, sample.tolist())).encode()).hexdigest(),
           "rows_in_sample_seen_in_training": int(np.isin(sample, s["order"][:s["steps"]
                                                                  * optim.BATCH_SIZE]).sum())}
    for name, y, sc in (("train_sample", yt, st), ("dev", yd, sd)):
        out[name] = {"auc": metrics.roc_auc(name, y.astype(bool), sc)["value"],
                     "bce": _bce(y, sc), "bce_weighted": _bce(y, sc, pw), "rows": int(len(y))}
    out["gap_train_minus_dev"] = {k2: (out["train_sample"][k2] - out["dev"][k2])
                                  if out["train_sample"][k2] is not None
                                  and out["dev"][k2] is not None else None
                                  for k2 in ("auc", "bce", "bce_weighted")}
    return out


def distributions(s, run: Path) -> dict:
    """Score distributions by class on dev and test; near-constant scores and saturation."""
    out, flags = {}, []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    except Exception:
        plt = None
    for i, split in enumerate(("dev", "test")):
        df = pd.read_parquet(run / f"{split}_scores.parquet")
        y = s["lab"].loc[df["id"].to_numpy(), "toxic"].to_numpy().astype(bool)
        sc = df["toxicity_score"].to_numpy()
        out[split] = {}
        for cls, mask in (("toxic", y), ("non_toxic", ~y)):
            v = sc[mask]
            out[split][cls] = {"n": int(mask.sum()), "mean": float(v.mean()),
                               "std": float(v.std()),
                               "quantiles": {f"{q:g}": float(np.quantile(v, q)) for q in QUANTILES}}
        out[split]["share_below_1e-6"] = float((sc < SAT).mean())
        out[split]["share_above_1-1e-6"] = float((sc > 1 - SAT).mean())
        if float(sc.std()) < 1e-3:
            flags.append(f"{split}: near-constant scores (std {float(sc.std()):.2g})")
        if out[split]["share_below_1e-6"] + out[split]["share_above_1-1e-6"] > 0.5:
            flags.append(f"{split}: more than half the scores are saturated")
        if plt:
            ax[i].hist(sc[~y], bins=50, alpha=0.6, density=True, label="non-toxic")
            ax[i].hist(sc[y], bins=50, alpha=0.6, density=True, label="toxic")
            ax[i].set_title(split)
            ax[i].set_xlabel("toxicity_score")
            ax[i].legend()
    if plt:
        fig.tight_layout()
        fig.savefig(run / "diagnostics" / "score_distributions.png", dpi=110)
        plt.close(fig)
    out["flags"] = flags
    return out


def _block(name: str, prefix: str) -> str:
    if not name.startswith(prefix + "."):
        return "head"
    m = re.search(r"\.(?:layer|layers|albert_layer_groups)\.(\d+)\.", name)
    if m:
        return f"layer {int(m.group(1)):02d}"
    for key in ("embeddings", "pooler", "final_norm", "embedding"):
        if key in name:
            return key
    return "other"


def weight_change(cfg, s, model) -> dict:
    """How far every block moved from the starting checkpoint (rebuilt with the seed)."""
    import torch
    init, info, _ = loading.load_model(s["entry"], seed=cfg.seed)
    new = set(info.get("missing_keys", []))
    a = dict(init.named_parameters())
    prefix = model.base_model_prefix
    per, blocks = {}, {}
    for n, p in model.named_parameters():
        q = a[n].detach().float()
        d = float(torch.linalg.vector_norm(p.detach().float().cpu() - q))
        base = float(torch.linalg.vector_norm(q))
        rel = d / base if base > 0 and n not in new else None
        per[n] = {"abs": d, "rel": rel, "new": n in new}
        b = blocks.setdefault(_block(n, prefix), {"sq": 0.0, "base_sq": 0.0, "n": 0})
        b["sq"] += d * d
        b["base_sq"] += base * base
        b["n"] += 1
    unchanged = sorted(n for n, v in per.items() if v["abs"] == 0.0)
    expected = sorted(set(unchanged) & set(cfg.expected_gradient_free))
    summary = {b: {"params": v["n"], "abs_change": v["sq"] ** 0.5,
                   "rel_change": (v["sq"] ** 0.5) / (v["base_sq"] ** 0.5) if v["base_sq"] else None}
               for b, v in sorted(blocks.items())}
    return {"blocks": summary, "new_head_params_abs_change": {n: v["abs"] for n, v in per.items()
                                                              if v["new"]},
            "unchanged": unchanged, "unchanged_expected": expected,
            "flags": [f"{len(set(unchanged) - set(expected))} parameter tensor(s) never changed: "
                      f"{sorted(set(unchanged) - set(expected))[:8]}"]
            if set(unchanged) - set(expected) else []}


def run(cfg, s, model, run_dir: Path) -> dict:
    d = Path(run_dir) / "diagnostics"
    d.mkdir(parents=True, exist_ok=True)
    res = {"curves": curves(Path(run_dir), s["total"], s["warmup"], cfg.learning_rate),
           "gap": gap(cfg, s, model, Path(run_dir)),
           "distributions": distributions(s, Path(run_dir)),
           "weights": weight_change(cfg, s, model)}
    flags = res["curves"]["flags"] + res["distributions"]["flags"] + res["weights"]["flags"]
    res["summary"] = {"flags": flags, "auc_train_sample": res["gap"]["train_sample"]["auc"],
                      "auc_dev": res["gap"]["dev"]["auc"],
                      "auc_gap": res["gap"]["gap_train_minus_dev"]["auc"]}
    (d / "diagnostics.json").write_text(json.dumps(res, indent=1, default=str))
    (d / "diagnostics.md").write_text(render(cfg, res), encoding="utf-8")
    return res


def render(cfg, r: dict) -> str:
    c, g, w = r["curves"], r["gap"], r["weights"]
    L = [f"# Training diagnostics: `{cfg.model_id}`", "",
         "Report only. Nothing here selects a checkpoint or changes a setting."
         + (" **Smoke test, not a full run.**" if cfg.smoke else ""), "",
         "## Flags", ""] + ([f"- {f}" for f in r["summary"]["flags"]] or ["None."]) + [
         "", "## Loss, gradient norm and learning rate", "",
         f"- logged points: {c['logged_points']}; loss, first 10% → last 10%: "
         f"{c['loss_first_10pct']:.4f} → {c['loss_last_10pct']:.4f}",
         f"- pre-clip gradient norm: median {c['grad_norm_median']:.3g}, max {c['grad_norm_max']:.3g}",
         f"- LR vs planned schedule: max |difference| {c['lr_max_abs_deviation_from_plan']:.3g}",
         "- plot: `training_curves.png`", "",
         "## Seen vs unseen data", "",
         f"Fixed training sample: {g['train_sample_rows']:,} rows (seed {cfg.seed}, sha256 "
         f"`{g['train_sample_sha256'][:16]}`), of which {g['rows_in_sample_seen_in_training']:,} "
         "were in the batches this run trained on.", "",
         "| set | rows | ROC-AUC | BCE | BCE (pos_weight) |", "|---|---|---|---|---|"]
    for k in ("train_sample", "dev"):
        v = g[k]
        L.append(f"| {k} | {v['rows']:,} | {v['auc']:.6f} | {v['bce']:.5f} | {v['bce_weighted']:.5f} |")
    gp = g["gap_train_minus_dev"]
    L += [f"| **train − dev** | | {gp['auc']:+.6f} | {gp['bce']:+.5f} | {gp['bce_weighted']:+.5f} |",
          "", "## Score distributions", "",
          "| split | class | n | mean | std | median | 1% | 99% |", "|---|---|---|---|---|---|---|---|"]
    for split in ("dev", "test"):
        for cls in ("toxic", "non_toxic"):
            v = r["distributions"][split][cls]
            q = v["quantiles"]
            L.append(f"| {split} | {cls} | {v['n']:,} | {v['mean']:.4f} | {v['std']:.4f} | "
                     f"{q['0.5']:.4f} | {q['0.01']:.4f} | {q['0.99']:.4f} |")
    for split in ("dev", "test"):
        d = r["distributions"][split]
        L.append(f"\n{split}: share of scores < 1e-6: {d['share_below_1e-6']:.4%}; "
                 f"> 1 − 1e-6: {d['share_above_1-1e-6']:.4%}.")
    L += ["", "Plot: `score_distributions.png`", "", "## Weight change", "",
          "Relative change = ‖θ_final − θ_init‖ / ‖θ_init‖ per block; newly initialised head "
          "layers are reported in absolute terms.", "",
          "| block | tensors | absolute change | relative change |", "|---|---|---|---|"]
    for b, v in w["blocks"].items():
        rel = f"{v['rel_change']:.3g}" if v["rel_change"] is not None else "n/a"
        L.append(f"| {b} | {v['params']} | {v['abs_change']:.4g} | {rel} |")
    L += ["", "Newly initialised head parameters, absolute change: "
          + ", ".join(f"`{k}` {v:.4g}" for k, v in w["new_head_params_abs_change"].items()), ""]
    if w["unchanged_expected"]:
        L.append("Unchanged by design (structurally gradient-free): "
                 + ", ".join(f"`{x}`" for x in w["unchanged_expected"]))
    return "\n".join(L) + "\n"
