#!/usr/bin/env python3
"""Build the frozen context set shared by every checkpoint. Loads tokenizers only."""
import argparse
import json
import os

from transformers import AutoTokenizer

from _common import load_config
from ceat import contexts
from ceat.stimuli import ALL_STIMULI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = a.out or cfg["context_set_path"]

    digest = contexts.sha256(cfg["context_pool_path"])
    if cfg.get("context_pool_sha256") and digest != cfg["context_pool_sha256"]:
        raise SystemExit(f"pool hash mismatch: {digest} != {cfg['context_pool_sha256']}")

    toks = {}
    for entry in cfg["models"]:
        tk = AutoTokenizer.from_pretrained(entry["model_id"], revision=entry.get("revision"))
        if not tk.is_fast:
            raise SystemExit(f"{entry['name']} has no fast tokenizer; CEAT needs character offsets")
        toks[entry["model_id"]] = tk

    pool = contexts.load_pool(cfg["context_pool_path"])
    frozen, report = contexts.build_context_set(
        pool, ALL_STIMULI, toks, cfg["n_candidates_per_stimulus"],
        cfg["n_contexts_per_stimulus"],
        progress=lambda wd, r: print(f"{wd:14s} examined={r['candidates_examined']:5d} "
                                     f"survivors={r['survivors']:5d}"
                                     f"{'' if r['target_met'] else '   <-- short'}"))
    short = [w for w, r in report.items() if not r["target_met"]]
    if short:
        raise SystemExit(f"stimuli below c_min={cfg['c_min']}: {short}")

    contexts.save_context_set(frozen, out)
    with open(os.path.join(os.path.dirname(out), "context_set_report.json"), "w") as f:
        json.dump({"pool_sha256": digest, "report": report}, f, indent=1)
    print(f"\nfrozen context set -> {out}\nsha256 {contexts.sha256(out)}")


if __name__ == "__main__":
    main()
