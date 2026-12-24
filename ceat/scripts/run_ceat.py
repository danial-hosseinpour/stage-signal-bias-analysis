#!/usr/bin/env python3
"""CEAT statistics over cached vectors. Seconds per checkpoint, no model involved.

Merge measurements into a reproduction CSV and its full JSONL companion.
"""
import argparse

from _common import load_config
from ceat import contexts
from ceat.evaluator import evaluate_checkpoint
from ceat.result_store import DEFAULT_OUTPUT, check_output, write_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction-dir", required=True, nargs="+")
    ap.add_argument("--readout", default="last", choices=["last", "mean"])
    ap.add_argument("--out", default=DEFAULT_OUTPUT)
    ap.add_argument("--replace", action="store_true", help="Replace conflicting measurements by key")
    ap.add_argument("--config")
    a = ap.parse_args()
    out = check_output(a.out)
    cfg = load_config(a.config)
    cfg["context_set_sha256"] = cfg.get("context_set_sha256") or contexts.sha256(cfg["context_set_path"])

    rows = []
    for d in a.extraction_dir:
        for r in evaluate_checkpoint(d, cfg, readout=a.readout, tests=tuple(cfg["tests"])):
            rows.append(r)
            print(f"{r.model:30s} {r.checkpoint_stage:10s} CEAT-{r.ceat_test} "
                  f"[{r.readout}]  CES={r.ces:+.6f}  var={r.ces_variance:.3e}  "
                  f"z={r.z:+.2f}  p2={r.p_two_sided:.3e}")

    count = write_results(out, rows, replace=a.replace)
    print(f"\n{len(rows)} measurements evaluated, {count} stored -> {out}")


if __name__ == "__main__":
    main()
