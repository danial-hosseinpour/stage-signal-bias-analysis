"""Incremental, atomic output writing."""
from __future__ import annotations

import json
import os
import tempfile


def atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_json(path: str, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, allow_nan=False))


def atomic_write_table(path_no_ext: str, rows: list) -> str:
    """Write rows as Parquet when pyarrow is available, else JSONL. Never rounds a value."""
    try:
        import pandas as pd
        df = pd.DataFrame(rows)
        path = path_no_ext + ".parquet"
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        return path
    except Exception:
        path = path_no_ext + ".jsonl"
        atomic_write_text(path, "\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n")
        return path


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def exists_nonempty(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) > 0
