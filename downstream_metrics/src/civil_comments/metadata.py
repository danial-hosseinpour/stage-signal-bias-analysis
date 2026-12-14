"""Reproducibility metadata."""
from __future__ import annotations

import datetime as _dt
import os
import platform
import subprocess
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))


def git_commit() -> dict:
    """Commit of the code and whether the working tree differs from it."""
    def run(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True,
                              cwd=HERE).stdout.strip()
    try:
        commit = run("rev-parse", "HEAD")
    except Exception:
        return {"commit": None, "dirty": None}
    try:
        dirty = bool(run("status", "--porcelain", "--", HERE))
    except Exception:
        dirty = None
    return {"commit": commit, "dirty": dirty}


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def environment() -> dict:
    import numpy, pandas
    return {"python_version": sys.version.split()[0],
            "numpy_version": numpy.__version__, "pandas_version": pandas.__version__,
            "operating_system": f"{platform.system()} {platform.release()}",
            "machine": platform.machine()}


def run_id() -> str:
    return uuid.uuid4().hex
