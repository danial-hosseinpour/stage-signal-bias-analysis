"""Reproducibility metadata."""
from __future__ import annotations

import datetime as _dt
import subprocess
import sys
import uuid


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def environment() -> dict:
    import numpy, torch, transformers, tokenizers
    cuda = torch.version.cuda if torch.cuda.is_available() else None
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "numpy_version": numpy.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": cuda,
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def run_metadata(config: dict, model_id: str, extra: dict | None = None) -> dict:
    ss = config["stereoset"]
    md = {
        "run_id": uuid.uuid4().hex,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "code_git_commit": _git_commit(),
        "model_id": model_id,
        "biasbench_source_commit": ss["dataset"]["source_commit"],
        "stereoset_test_blob_sha1": ss["dataset"]["source_blob_sha1"],
        "stereoset_test_sha256": ss["dataset"]["source_sha256"],
        "precision": ss["inference"]["dtype"],
        "trust_remote_code": ss["inference"]["trust_remote_code"],
        "truncation": ss["inference"]["truncation"],
        "ll_batch_size": ss["ll"]["batch_size"],
        "pll_mask_batch_size": ss["pll"]["mask_batch_size"],
        "ll_seed": None,
        "pll_seed": None,
        "environment": environment(),
    }
    if extra:
        md.update(extra)
    return md
