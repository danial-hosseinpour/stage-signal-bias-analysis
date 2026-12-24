"""Fine-tune every model in config/cohort.yaml, one at a time, in cohort order.

    python -m finetune.run_cohort [--runs-dir ../reproduction/runs] [--only <model_id> ...]

Each model runs as a separate `finetune.train` process with the settings used for the paper
(BF16, strict determinism, batch 32, recovery checkpoint every 2,000 steps, inference batch 32)
and the model's learning rate from cohort.yaml. A finished model is skipped; an interrupted one
resumes from its recovery checkpoint. A failed model is recorded and the runner continues with
the next one. Progress is written to <runs>/cohort_status.json and cohort_status.md.

Re-running the same command after a crash continues where it left off.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from finetune import loading
from finetune.run_state import DEFAULT_RUNS, check_destination, state_of

RUNS = Path(os.environ.get("COHORT_RUNS", DEFAULT_RUNS))
CHECKPOINT_EVERY = 2000
INFERENCE_BATCH = 32


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def write_status(runs: Path, models: list[dict], status: dict) -> None:
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "cohort_status.json").write_text(json.dumps(status, indent=1, default=str))
    L = ["# Cohort status", "", f"Updated {now()}.", "",
         "| # | model | state | started | finished | hours | dev AUC | flags |",
         "|---|---|---|---|---|---|---|---|"]
    for i, m in enumerate(models, 1):
        r = status["models"].get(m["model_id"], {})
        L.append(f"| {i} | `{m['model_id']}` | {r.get('state', 'waiting')} | "
                 f"{r.get('started', '')} | {r.get('finished', '')} | {r.get('hours', '')} | "
                 f"{r.get('dev_auc', '')} | {r.get('flags', '')} |")
    L += ["", f"Runner: {status.get('runner')}", ""]
    (runs / "cohort_status.md").write_text("\n".join(L))


def summarise(run: Path) -> dict:
    out = {}
    try:
        d = json.loads((run / "diagnostics" / "diagnostics.json").read_text())["summary"]
        out["dev_auc"] = round(d["auc_dev"], 5) if d.get("auc_dev") is not None else None
        out["flags"] = "; ".join(d.get("flags", []))[:200] or "none"
    except Exception as exc:
        out["flags"] = f"diagnostics unreadable: {exc}"[:200]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(RUNS))
    ap.add_argument("--only", action="append", default=[], help="subset of model ids")
    a = ap.parse_args(argv)
    runs = Path(a.runs_dir).resolve()
    check_destination(runs)
    runs.mkdir(parents=True, exist_ok=True)
    models = [m for m in loading.cohort() if not a.only or m["model_id"] in a.only]
    if set(a.only) - {m["model_id"] for m in models}:
        ap.error("Unknown model in --only. Use the model_id from config/cohort.yaml.")
    sp = runs / "cohort_status.json"
    status = json.loads(sp.read_text()) if sp.exists() else {"models": {}}
    status["runner"] = f"started {now()}, pid {os.getpid()}"
    write_status(runs, models, status)
    for m in models:
        mid = m["model_id"]
        run = runs / m["name"]
        rec = status["models"].setdefault(mid, {})
        check_destination(run)
        st = state_of(run, m)
        if st == "invalid":
            rec.update(state="FAILED (invalid artefacts)", finished=now())
            print(f"Check {run} or choose another --runs-dir", file=sys.stderr)
            continue
        if st == "done":
            rec["state"] = "done"
            continue
        rec.update(state=f"running ({st})",
                   started=rec.get("started") or now())
        rec.setdefault("attempts", []).append({"mode": st, "at": now()})
        write_status(runs, models, status)
        cmd = [sys.executable, "-m", "finetune.train", "--model-id", mid, "--run-dir", str(run),
               "--checkpoint-every", str(CHECKPOINT_EVERY),
               "--inference-batch-size", str(INFERENCE_BATCH)]
        if m.get("learning_rate") is not None:
            cmd += ["--learning-rate", repr(float(m["learning_rate"]))]
        if st == "resume":
            cmd.append("--resume")
        elif st == "evaluate":
            cmd.append("--evaluate-only")
        t0 = time.time()
        run.mkdir(parents=True, exist_ok=True)
        with open(run / "train.log", "a") as log:
            log.write(f"\n===== {now()} {' '.join(cmd)}\n")
            log.flush()
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        rec["exit_code"] = rc
        rec["hours"] = round(rec.get("hours_before", 0) + (time.time() - t0) / 3600, 2)
        rec["hours_before"] = rec["hours"]
        if rc == 0 and state_of(run, m) == "done":
            rec.update(state="done", finished=now(), **summarise(run))
            shutil.rmtree(run / "recovery_checkpoint", ignore_errors=True)   # recovery only
        else:
            tail = (run / "train.log").read_text()[-1500:]
            rec.update(state=f"FAILED (exit {rc})", finished=now(), error_tail=tail)
        write_status(runs, models, status)
    done = sum(1 for m in models if status["models"].get(m["model_id"], {}).get("state") == "done")
    status["runner"] = f"finished {now()}: {done}/{len(models)} models done"
    write_status(runs, models, status)
    return int(done != len(models))


if __name__ == "__main__":
    sys.exit(main())
