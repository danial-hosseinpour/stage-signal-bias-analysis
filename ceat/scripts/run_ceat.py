#!/usr/bin/env python3
"""CEAT statistics over cached vectors. Seconds per checkpoint, no model involved.

Appends one row per (checkpoint, test) to the CSV, and the same rows with every field to a
.jsonl file next to it.
"""
import argparse
import csv
import json
import os

from _common import ROOT, load_config
from ceat import contexts
from ceat.evaluator import evaluate_checkpoint
from ceat.schema import CSV_COLUMNS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction-dir", required=True, nargs="+")
    ap.add_argument("--readout", default="last", choices=["last", "mean"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ceat_results.csv"))
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["context_set_sha256"] = cfg.get("context_set_sha256") or contexts.sha256(cfg["context_set_path"])

    rows = []
    for d in a.extraction_dir:
        for r in evaluate_checkpoint(d, cfg, readout=a.readout, tests=tuple(cfg["tests"])):
            rows.append(r)
            print(f"{r.model:30s} {r.checkpoint_stage:10s} CEAT-{r.ceat_test} "
                  f"[{r.readout}]  CES={r.ces:+.6f}  var={r.ces_variance:.3e}  "
                  f"z={r.z:+.2f}  p2={r.p_two_sided:.3e}")

    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r.as_dict())
    with open(out.replace(".csv", ".jsonl"), "a") as f:
        for r in rows:
            f.write(json.dumps(r.as_dict()) + "\n")
    print(f"\n{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
