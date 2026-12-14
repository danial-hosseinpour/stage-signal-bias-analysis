#!/usr/bin/env python3
"""Embed the frozen context set with one checkpoint.

    python extract_embeddings.py --model bert-base-uncased --stage pretrained
    python extract_embeddings.py --model bert-base-uncased --stage finetuned --finetuning-seed 42

A pretrained checkpoint is loaded from the Hub at the revision pinned in the config. A
fine-tuned checkpoint is loaded from fine_tuning/runs/<name>/final_model unless --checkpoint
is given; its results are labelled with the base model's name and Hub id.
"""
import argparse
import os
import time

from _common import ROOT, find_model, load_config
from ceat import contexts
from ceat.embeddings import Checkpoint, extract_checkpoint, save_extraction
from ceat.stimuli import ALL_STIMULI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="short model name from the config")
    ap.add_argument("--stage", default="pretrained", choices=["pretrained", "finetuned"])
    ap.add_argument("--checkpoint", help="fine-tuned checkpoint directory")
    ap.add_argument("--revision", help="overrides the pinned revision (pretrained only)")
    ap.add_argument("--finetuning-seed", type=int)
    ap.add_argument("--device")
    ap.add_argument("--out")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    entry = find_model(cfg, a.model)

    if a.stage == "pretrained":
        source, revision = entry["model_id"], a.revision or entry.get("revision")
    else:
        source = a.checkpoint or os.path.join(os.path.dirname(ROOT), "fine_tuning", "runs",
                                              entry["name"], "final_model")
        revision = None
        if not os.path.isdir(source):
            raise SystemExit(f"fine-tuned checkpoint not found: {source}")

    digest = contexts.sha256(cfg["context_set_path"])
    if cfg.get("context_set_sha256") and digest != cfg["context_set_sha256"]:
        raise SystemExit(f"context set hash mismatch: {digest} != {cfg['context_set_sha256']}")

    cset = contexts.load_context_set(cfg["context_set_path"], ALL_STIMULI, expect=cfg["c_min"])
    out = a.out or os.path.join(ROOT, "results", "embeddings", entry["name"], a.stage)
    t0 = time.perf_counter()
    res, meta = extract_checkpoint(
        Checkpoint(source, a.stage, revision, a.finetuning_seed, a.device,
                   name=entry["name"], hub_id=entry["model_id"]),
        cset, ALL_STIMULI, batch_size=cfg["batch_size"], audit_every=cfg["audit_every"],
        progress=lambda wd, r: print(f"  {wd:14s} {r.last.shape} "
                                     f"split={'yes' if r.mean is not None else 'no'}", flush=True))
    save_extraction(res, meta, os.path.normpath(out))
    print(f"done in {time.perf_counter()-t0:.0f}s -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
