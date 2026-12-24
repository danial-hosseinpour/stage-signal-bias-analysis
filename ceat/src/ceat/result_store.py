"""Publish paired CEAT tables. JSONL is the complete record, CSV its projection."""
import csv
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path

from .schema import CSV_COLUMNS

PUBLISHED = Path(__file__).resolve().parents[2] / "results" / "ceat_results.csv"
REPRODUCTION = PUBLISHED.parents[2] / "reproduction"
DEFAULT_OUTPUT = Path(os.environ.get("CEAT_DIR", REPRODUCTION / "ceat")) / PUBLISHED.name
IDENTITY = (
    "model_id", "checkpoint_stage", "model_revision", "resolved_commit", "finetuning_seed",
    "ceat_test", "readout", "ceat_random_seed", "n_samples", "n_contexts_per_stimulus",
    "context_pool_sha256", "context_set_sha256",
)


def check_output(path):
    path = Path(path).absolute()
    if path.suffix != ".csv":
        raise ValueError("Expected a .csv output path")
    if path.with_suffix("").resolve() == PUBLISHED.with_suffix("").resolve():
        raise ValueError("Published CEAT results are read-only")
    for target in (path, path.with_suffix(".jsonl")):
        if target.is_symlink():
            raise ValueError(f"Refusing to replace a symbolic link: {target}")
    return path


@contextmanager
def writer_lock(path):
    # The OS releases the lock even when the writer is killed.
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def write_temp(path, text):
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def write_results(path, measurements, *, replace=False):
    """Merge by measurement identity. A conflicting observation requires explicit consent."""
    path = check_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    detail = path.with_suffix(".jsonl")
    pending = path.with_suffix(".jsonl.pending")
    staged = path.with_suffix(".csv.tmp")
    with writer_lock(path.with_suffix(".lock")):
        previous = []
        if detail.exists():
            previous = [json.loads(line) for line in detail.read_text(encoding="utf-8").splitlines()]
        if pending.exists():
            # JSONL is renamed last. A pending file means CSV may be ahead of it.
            restore_csv(path, staged, previous)
            pending.unlink()
        if path.exists() != detail.exists():
            raise ValueError("Missing CEAT companion file. Restore the pair or use another --out.")
        if path.exists():
            with path.open(encoding="utf-8", newline="") as stream:
                if list(csv.reader(stream)) != list(csv.reader(io.StringIO(csv_text(previous)))):
                    raise ValueError("CSV and JSONL disagree. Restore the pair or use another --out.")

        merged = {}
        for row in previous:
            key = tuple(row[field] for field in IDENTITY)
            if key in merged:
                raise ValueError("Existing CEAT results contain duplicate measurements")
            merged[key] = row
        incoming = {}
        for measurement in measurements:
            row = measurement.as_dict()
            key = tuple(row[field] for field in IDENTITY)
            if key in incoming and incoming[key] != row:
                raise ValueError("Conflicting measurements in one batch")
            if key in merged and merged[key] != row and not replace:
                raise ValueError("Measurement already exists with different values. Use --replace or another --out.")
            incoming[key] = row
        merged.update(incoming)
        rows = list(merged.values())
        if rows == previous:
            return len(rows)
        payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
        try:
            write_temp(pending, payload)
            write_temp(staged, csv_text(rows))
            staged.replace(path)
            pending.replace(detail)
        except BaseException:
            if pending.exists():
                restore_csv(path, staged, previous)
                pending.unlink()
            raise
        finally:
            staged.unlink(missing_ok=True)
        return len(rows)


def restore_csv(path, staged, previous):
    if previous:
        write_temp(staged, csv_text(previous))
        staged.replace(path)
    else:
        path.unlink(missing_ok=True)
