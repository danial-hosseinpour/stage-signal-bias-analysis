#!/usr/bin/env python3
"""Embed the frozen context set with one checkpoint.

    python extract_embeddings.py --model bert-base-uncased --stage pretrained
    python extract_embeddings.py --model bert-base-uncased --stage finetuned --finetuning-seed 42

A pretrained checkpoint is loaded from the Hub at the revision pinned in the config. A
fine-tuned checkpoint is loaded from reproduction/runs/<name>/final_model unless --checkpoint
is given; its results are labelled with the base model's name and Hub id.
"""
import argparse
import json
import os
import time
from pathlib import Path

from _common import find_model, load_config
from ceat import contexts
from ceat.embeddings import Checkpoint, extract_checkpoint, save_extraction
from ceat.stimuli import ALL_STIMULI
from ceat.result_store import DEFAULT_OUTPUT, REPRODUCTION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="short model name from the config")
    ap.add_argument("--stage", default="pretrained", choices=["pretrained", "finetuned"])
    ap.add_argument("--checkpoint", help="fine-tuned checkpoint directory")
    ap.add_argument("--runs-dir", default=os.environ.get("COHORT_RUNS", REPRODUCTION / "runs"))
    ap.add_argument("--reuse", action="store_true", help="Reuse a matching completed extraction")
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
        source = a.checkpoint or os.path.join(a.runs_dir, entry["name"], "final_model")
        revision = None
        if not os.path.isdir(source):
            raise SystemExit(f"fine-tuned checkpoint not found: {source}")

    digest = contexts.sha256(cfg["context_set_path"])
    if cfg.get("context_set_sha256") and digest != cfg["context_set_sha256"]:
        raise SystemExit(f"context set hash mismatch: {digest} != {cfg['context_set_sha256']}")

    out = a.out or os.path.join(DEFAULT_OUTPUT.parent, "embeddings", entry["name"], a.stage)
    marker = Path(out) / "extraction_source.json"
    identity = {"model_id": entry["model_id"], "stage": a.stage, "revision": revision,
                "seed": a.finetuning_seed, "contexts": digest}
    if a.stage == "finetuned":
        checkpoint = Path(source).resolve()
        identity["checkpoint"] = str(checkpoint)
        identity["files"] = {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                             for p in checkpoint.iterdir() if p.is_file()}
    if (a.reuse and marker.is_file() and (marker.parent / "last.npz").is_file()
            and (marker.parent / "extraction_meta.json").is_file()
            and json.loads(marker.read_text(encoding="utf-8")) == identity):
        print(f"Reusing {out}")
        return
    cset = contexts.load_context_set(cfg["context_set_path"], ALL_STIMULI, expect=cfg["c_min"])
    t0 = time.perf_counter()
    res, meta = extract_checkpoint(
        Checkpoint(source, a.stage, revision, a.finetuning_seed, a.device,
                   name=entry["name"], hub_id=entry["model_id"]),
        cset, ALL_STIMULI, batch_size=cfg["batch_size"], audit_every=cfg["audit_every"],
        progress=lambda wd, r: print(f"  {wd:14s} {r.last.shape} "
                                     f"split={'yes' if r.mean is not None else 'no'}", flush=True))
    marker.unlink(missing_ok=True)
    save_extraction(res, meta, os.path.normpath(out))
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(identity), encoding="utf-8")
    temporary.replace(marker)
    print(f"done in {time.perf_counter()-t0:.0f}s -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
