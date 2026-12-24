"""Inspect persisted artefacts without loading a model or starting training."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from safetensors import SafetensorError, safe_open

from finetune import loading, optim

FT_ROOT = Path(__file__).resolve().parents[2]
SPLITS = FT_ROOT.parent / "downstream_metrics" / "splits"
DEFAULT_RUNS = FT_ROOT.parent / "reproduction" / "runs"
INVALID_RECORD = (OSError, ValueError, TypeError, KeyError, AttributeError, SafetensorError)


def check_destination(path: Path) -> None:
    if path.resolve().is_relative_to((FT_ROOT / "runs").resolve()):
        raise ValueError("Published runs are read-only. Select a reproduction directory.")


def read_record(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or not record:
        raise ValueError(f"Invalid record: {path}")
    return record


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        return checksum.hexdigest()


def model_hashes(final: Path) -> dict:
    return {p.name: digest(p) for p in final.iterdir() if p.is_file()}


def valid_model(final: Path, meta: dict) -> bool:
    if not read_record(final / "config.json").get("model_type"):
        return False
    read_record(final / "tokenizer_config.json")
    if not read_record(final / "tokenizer.json").get("model"):
        return False
    index = final / "model.safetensors.index.json"
    if index.exists():
        mapping = read_record(index)["weight_map"]
        if not isinstance(mapping, dict) or not mapping:
            return False
        for name in set(mapping.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                return False
            with safe_open(final / name, framework="np") as shard:
                if set(shard.keys()) != {k for k, v in mapping.items() if v == name}:
                    return False
    else:
        with safe_open(final / "model.safetensors", framework="np") as weights:
            if not weights.keys():
                return False
    # Older runs predate the file manifest. Their reload checks and tensor
    # headers are still available, but a byte-level comparison is impossible.
    return "model_sha256" not in meta or meta["model_sha256"] == model_hashes(final)


def valid_training(run, entry, meta):
    manifest = read_record(SPLITS / "split_manifest.json")
    cfg = meta["config"]
    if (meta["model_id"] != entry["model_id"] or meta["revision"] != entry["revision"]
            or meta["tokenizer_revision"] != entry["tokenizer_revision"]
            or meta["seed"] != loading.SEED or meta["smoke_test"]
            or cfg["model_id"] != meta["model_id"] or cfg["seed"] != meta["seed"]
            or cfg["learning_rate"] != float(entry.get("learning_rate", optim.LR))
            or cfg["train_rows"] is not None or cfg["max_steps"] is not None
            or meta["status"] != "completed" or not meta["reload_identical_weights"]
            or not meta["reload_as_automodel_for_ceat"]):
        return False
    if any(meta["split_manifest"][k] != manifest[k]
           for k in ("rows", "dataset_sha256", "id_file_sha256")):
        return False
    steps = optim.schedule_lengths(manifest["rows"]["train"])[0]
    if meta["schedule"]["steps_executed"] != steps or meta["schedule"]["total_steps"] != steps:
        return False
    with (run / "training_log.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or int(rows[-1]["step"]) != steps:
        return False
    if not all(math.isfinite(float(row[key])) for row in rows
               for key in ("step", "loss", "lr", "grad_norm_preclip")):
        return False
    return valid_model(run / "final_model", meta)


def valid_evaluation(run: Path, meta: dict) -> bool:
    import pandas as pd
    from civil_comments.evaluator import PREDICTION_COLUMNS, iter_records, validation_status

    directory = run / "evaluation"
    record = read_record(directory / "run_metadata.json")
    if (record.get("failed") or record["model_id"] != meta["model_id"]
            or record["finetune_seed"] != meta["seed"]
            or record["dataset_sha256"] != meta["split_manifest"]["dataset_sha256"]):
        return False
    overall = read_record(directory / "overall_metrics.json")
    fairness = read_record(directory / "fairness_metrics.json")
    counts = read_record(directory / "fairness_counts.json")
    status = read_record(directory / "validation_status.json")
    values = [r for tree in (overall, fairness) for r in iter_records(tree)]
    if len({r["metric"] for r in values}) != 70 or not all(math.isfinite(r["value"]) for r in values):
        return False
    if (status["run_status"] != "COMPLETE" or status["metrics_total"] != 70
            or status != validation_status(overall, fairness)
            or not math.isfinite(record["tau_star"])
            or overall["tau_star"] != record["tau_star"] or fairness["tau_star"] != record["tau_star"]
            or counts["test_all_rows"]["total"]["total"] != meta["split_manifest"]["rows"]["test"]
            or not counts["test_identity_annotated"]):
        return False
    for split in ("dev", "test"):
        path = run / f"{split}_scores.parquet"
        if digest(path) != record[f"{split}_scores_sha256"]:
            return False
        scores = pd.read_parquet(path)
        predictions = pd.read_parquet(directory / f"{split}_predictions.parquet")
        split_path = SPLITS / f"{split}_ids.csv"
        if digest(split_path) != meta["split_manifest"]["id_file_sha256"][split]:
            return False
        ids = pd.read_csv(split_path)["id"]
        if (not set(PREDICTION_COLUMNS).issubset(predictions)
                or not predictions["split"].eq(split).all()
                or not scores["id"].equals(ids)
                or not scores["toxicity_score"].between(0, 1).all()
                or not scores.equals(predictions[["id", "toxicity_score"]])):
            return False
    diagnostics = run / "diagnostics"
    summary = read_record(diagnostics / "diagnostics.json")["summary"]
    return (bool(summary) and summary == meta["diagnostics"]
            and meta["model_id"] in (diagnostics / "diagnostics.md").read_text(encoding="utf-8"))


def state_of(run: Path, model=None) -> str:
    """Prefer a verified final checkpoint over a stale recovery checkpoint."""
    if not run.exists():
        return "fresh"
    if not run.is_dir():
        return "invalid"
    recovery = run / "recovery_checkpoint"
    fallback = "fresh"
    if recovery.exists():
        fallback = "invalid"
        try:
            state = read_record(recovery / "state.json")
            files = ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng.pt")
            if (state["global_step"] > 0 and state["order_sha256"]
                    and (not model or state["config"]["model_id"] == model["model_id"])
                    and all((recovery / f).is_file() and (recovery / f).stat().st_size for f in files)):
                fallback = "resume"
        except INVALID_RECORD:
            pass
    final = run / "final_model"
    if not final.exists():
        return fallback
    try:
        meta = read_record(run / "run_metadata.json")
        entry = model or loading.entry(meta["model_id"])
        if not valid_training(run, entry, meta):
            return "invalid"
    except (loading.LoadingError, *INVALID_RECORD, csv.Error):
        return "resume" if fallback == "resume" else "invalid"
    try:
        if meta.get("evaluation_exit_code") == 0 and valid_evaluation(run, meta):
            return "done"
    except INVALID_RECORD:
        pass
    return "evaluate"
