#!/usr/bin/env python3
"""Download the 17 pinned checkpoints into the local Hugging Face cache and verify them.

Each model is fetched at its pinned commit (fine_tuning/config/cohort.yaml); TF/Flax/ONNX
weights are skipped. Every file whose sha256 is recorded in
model_compatibility/results/pinned_revisions/pinned_revisions.json is re-hashed and must match.
Training and evaluation can then run offline.

    python3 fine_tuning/scripts/download_models.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
COHORT = REPO / "fine_tuning" / "config" / "cohort.yaml"
PINNED = REPO / "model_compatibility" / "results" / "pinned_revisions" / "pinned_revisions.json"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    from huggingface_hub import hf_hub_download, snapshot_download

    recorded = {r["model_id"]: r["files"] for r in json.loads(PINNED.read_text())["models"]}
    models = yaml.safe_load(COHORT.read_text())["models"]
    bad = []
    for m in models:
        mid, rev = m["model_id"], m["revision"]
        files = recorded[mid]
        weights = [f for f in files if f in ("model.safetensors", "pytorch_model.bin")]
        print(f"{mid} @ {rev[:12]} ...", flush=True)
        snapshot_download(mid, revision=rev, allow_patterns=["*.json", "*.txt", "*.model"]
                          + weights)
        if m["tokenizer_revision"] != rev:
            snapshot_download(mid, revision=m["tokenizer_revision"],
                              allow_patterns=["*.json", "*.txt", "*.model"])
        for fname, info in files.items():
            want_rev = rev if fname in ("config.json", *weights) else m["tokenizer_revision"]
            path = hf_hub_download(mid, fname, revision=want_rev)
            got = _sha256(path)
            ok = got == info["sha256"]
            if not ok:
                bad.append((mid, fname, got, info["sha256"]))
            print(f"  {fname:28s} {'ok' if ok else 'SHA256 MISMATCH'}")
    if bad:
        print("\nFAIL: files differ from the recorded hashes:")
        for b in bad:
            print("  ", *b)
        return 1
    print(f"\nPASS: all {len(models)} checkpoints cached at their pinned commits; "
          "every recorded file matches.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
