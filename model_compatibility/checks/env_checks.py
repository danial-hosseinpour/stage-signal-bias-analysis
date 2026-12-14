"""Record the exact environment, and capture library warnings verbatim.

Model-loading behaviour is version-dependent, so every result file is stamped with
the environment that produced it.  The log-capture context manager keeps the loading
warnings verbatim rather than paraphrased.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import logging
import os
import sys
import warnings


def _version(mod_name: str) -> str | None:
    try:
        return importlib.import_module(mod_name).__version__
    except Exception:
        try:
            from importlib.metadata import version
            return version(mod_name)
        except Exception:
            return None


def environment_info() -> dict:
    import torch

    info = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "transformers_version": _version("transformers"),
        "tokenizers_version": _version("tokenizers"),
        "accelerate_version": _version("accelerate"),
        "safetensors_version": _version("safetensors"),
        "huggingface_hub_version": _version("huggingface_hub"),
        "sentencepiece_version": _version("sentencepiece"),
        "numpy_version": _version("numpy"),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": None,
        "gpu_name": None,
        "gpu_count": 0,
        "gpu_total_vram_mb": None,
        "bf16_supported": None,
    }

    if torch.cuda.is_available():
        try:
            info["cudnn_version"] = torch.backends.cudnn.version()
        except Exception:
            pass
        info["gpu_count"] = torch.cuda.device_count()
        names, vram = [], 0
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            names.append(props.name)
            vram += props.total_memory
        info["gpu_name"] = ", ".join(names)
        info["gpu_total_vram_mb"] = round(vram / 1024**2, 1)
        try:
            info["bf16_supported"] = torch.cuda.is_bf16_supported()
        except Exception:
            pass

    try:
        import psutil
        info["system_ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        info["system_ram_gb"] = None

    # Hub mode matters for reproducibility: an offline run resolves everything from the
    # local cache, so no result can depend on a live network fetch.
    info["hf_hub_offline"] = os.environ.get("HF_HUB_OFFLINE", "0") not in ("0", "", None)
    info["sentencepiece_installed"] = _version("sentencepiece") is not None
    info["blobfile_installed"] = _version("blobfile") is not None

    # The compute device actually used for the checks below.
    info["verification_device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return info


def summarise_hardware_capability(env: dict) -> dict:
    """What this machine can and cannot measure about GPU feasibility."""
    if env["cuda_available"]:
        return {
            "can_measure_gpu_memory": True,
            "note": (f"CUDA GPU present ({env['gpu_name']}, "
                     f"{env['gpu_total_vram_mb']} MB); peak-memory probes are measured."),
        }
    return {
        "can_measure_gpu_memory": False,
        "note": ("No CUDA GPU in the verification environment. "
                 "Peak CUDA memory for batch_size=32 / seq_len=128 / fp16 therefore "
                 "CANNOT be measured here and is reported as UNVERIFIED. Parameter "
                 "counts and parameter-memory figures are exact; the batch-32 "
                 "forward+backward feasibility is executed on CPU in fp32, which "
                 "verifies the architecture accepts the fixed configuration but says "
                 "nothing about T4 VRAM headroom."),
    }


class LogCapture:
    """Capture `transformers` logging, `warnings`, and stdout/stderr verbatim."""

    def __init__(self):
        self.records: list[str] = []
        self._buffers: list[io.StringIO] = []
        self._handler: logging.Handler | None = None
        self._warn_ctx = None
        self._caught: list = []
        self._redirects: list = []

    def __enter__(self):
        buf = io.StringIO()
        self._buffers.append(buf)

        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("[%(levelname)s %(name)s] %(message)s"))
        self._handler = handler
        for logger_name in ("transformers", "huggingface_hub", "accelerate", "torch"):
            logger = logging.getLogger(logger_name)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)

        self._warn_ctx = warnings.catch_warnings(record=True)
        self._caught = self._warn_ctx.__enter__()
        warnings.simplefilter("always")

        # Transformers v5 prints its "LOAD REPORT" table straight to stdout/stderr.
        self._redirects = [contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf)]
        for r in self._redirects:
            r.__enter__()
        return self

    def __exit__(self, *exc):
        for r in reversed(self._redirects):
            try:
                r.__exit__(*exc)
            except Exception:
                pass
        self._redirects = []

        for w in self._caught:
            self.records.append(f"[WARNING {w.category.__name__}] {w.message}")
        try:
            self._warn_ctx.__exit__(*exc)
        except Exception:
            pass

        if self._handler is not None:
            for logger_name in ("transformers", "huggingface_hub", "accelerate", "torch"):
                logging.getLogger(logger_name).removeHandler(self._handler)
            self._handler = None

        text = self._buffers[-1].getvalue()
        if text.strip():
            self.records.append(text.rstrip())
        return False

    @property
    def text(self) -> str:
        return "\n".join(self.records)

    def lines(self) -> list[str]:
        return [ln for ln in self.text.splitlines() if ln.strip()]


# Loading-warning phrases that are always reported.
CRITICAL_WARNING_PATTERNS = [
    "were not used when initializing",
    "were not initialized from the model checkpoint",
    "newly initialized",
    "You should probably TRAIN this model",
    "not used when initializing",
    "weights of the model checkpoint were not used",
    "size mismatch",
    "randomly initialized",
]


def extract_critical_warnings(log_text: str) -> list[str]:
    hits = []
    for line in log_text.splitlines():
        if any(pat.lower() in line.lower() for pat in CRITICAL_WARNING_PATTERNS):
            hits.append(line.strip())
    return hits
