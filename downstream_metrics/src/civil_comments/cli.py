"""Command line interface: `audit` (dataset audit and candidate splits), `final-check` (pre-freeze
check of one candidate split), `freeze` (write the split ids once), `evaluate` (one model's
metrics)."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml

from . import audit as au
from . import dataset as ds
from . import evaluator as ev
from . import final_check as fc
from . import frozen
from . import metadata as md
from . import report
from . import splitting as sp
from .io_utils import atomic_write_frame, atomic_write_json, atomic_write_text, read_json

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.dirname(HERE)


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def _repo_path(p: str) -> str:
    """Path relative to the repository root when inside it, else absolute."""
    p = os.path.abspath(p)
    rel = os.path.relpath(p, REPO)
    return p if rel.startswith(os.pardir) else rel


def load_config(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "config", "civil_comments.yaml")) as f:
        cfg = yaml.safe_load(f)["civil_comments"]
    sp_ = cfg["split"]
    total = sp_["train_fraction"] + sp_["dev_fraction"] + sp_["test_fraction"]
    if abs(total - 1.0) > 1e-12:
        raise SystemExit(f"split fractions sum to {total}, not 1")
    cfg["dataset"]["source"] = _abs(cfg["dataset"]["source"])
    for k in ("audit_root", "splits_root", "runs_root"):
        cfg["output"][k] = _abs(cfg["output"][k])
    return cfg


def _labels(cfg: dict, path: str, with_text: bool):
    raw = ds.load_train(path, with_text=with_text)
    d = cfg["dataset"]
    return raw, ds.derive_labels(raw, d["label_threshold"], d["identity_threshold"])


def _print_counts(counts: pd.DataFrame, split_names=("all", "train", "dev", "test")) -> None:
    """Counts of the reported populations for the dataset and every split."""
    get = counts.set_index(["split", "population", "class"])["count"]
    pops = ("total", "gender_annotated", "unannotated", "male", "female", "male_and_female",
            "male_only", "female_only", "annotated_neither")
    print(f"{'population':<22}" + "".join(f"{s:>12}" for s in split_names))
    for p in pops:
        print(f"{p:<22}" + "".join(f"{int(get[(s, p, 'all')]):>12,}" for s in split_names))
    if "test" in split_names:
        print("\nTEST toxic / non-toxic:")
        for p in pops + ("male_background", "female_background", "common_background"):
            print(f"  {p:<22}{int(get[('test', p, 'toxic')]):>10,}"
                  f"{int(get[('test', p, 'non_toxic')]):>12,}")


# ---------------------------------------------------------------------------------------- audit

def cmd_audit(args) -> int:
    cfg = load_config(args.config)
    path = _abs(args.data) if args.data else cfg["dataset"]["source"]
    out = cfg["output"]["audit_root"]
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Place Jigsaw train.csv there or pass --data.")
    print(f"Hashing {path} ...")
    digest = ds.sha256(path)
    raw = ds.load_train(path, with_text=True)
    d = cfg["dataset"]
    dataset_audit = au.dataset_audit(raw, d["label_threshold"], d["identity_threshold"])
    duplicates = au.duplicate_audit(raw)
    atomic_write_json(os.path.join(out, "dataset_audit.json"),
                      {"source": _repo_path(path), "source_sha256": digest,
                       "dataset": dataset_audit,
                       "duplicates": duplicates})
    print(f"{dataset_audit['total_rows']:,} rows; "
          f"{dataset_audit['identity_annotator_count']['gt_0']:,} identity-annotated; "
          f"{dataset_audit['target']['ge_threshold']:,} toxic.")

    labels = ds.derive_labels(raw, d["label_threshold"], d["identity_threshold"])
    warnings = []
    xc = dataset_audit["annotation_cross_check"]
    if not xc["agree"]:
        warnings.append(
            f"Annotation metadata and male/female values disagree: "
            f"{xc['metadata_annotated_but_male_or_female_missing']:,} annotated rows lack a "
            f"value; {xc['metadata_not_annotated_but_male_or_female_present']:,} unannotated "
            f"rows carry one (treated as unannotated).")
    n_inconsistent = int((labels["gender_state"] == ds.INCONSISTENT_STATE).sum())
    if n_inconsistent:
        warnings.append(f"{n_inconsistent:,} rows are `{ds.INCONSISTENT_STATE}`; freeze is "
                        f"blocked until their treatment is decided.")
    if duplicates["duplicated_id_rows"]:
        warnings.append(f"{duplicates['duplicated_id_rows']:,} rows share an id; the split "
                        f"cannot be expressed as disjoint id sets.")
    if duplicates["duplicated_text_values"]:
        warnings.append(f"{duplicates['duplicated_text_values']:,} comment texts occur more "
                        f"than once ({duplicates['rows_in_duplicate_text_groups']:,} rows); "
                        f"reported, not acted on.")

    strategies, all_counts = {}, []
    for key, columns in cfg["split"]["strategies"].items():
        split = sp.make_split(labels, columns, cfg["split"]["seed"],
                              cfg["split"]["dev_fraction"], cfg["split"]["test_fraction"])
        counts = sp.count_table(labels, split)
        a = sp.assess(labels, split, counts, cfg)
        a["columns"] = list(columns)
        a["n_strata"] = int(pd.Series(sp.strata_keys(labels, columns)).nunique())
        a["small_strata"] = sp.small_strata(labels, columns, cfg)
        a["cross_split_duplicates"] = au.cross_split_duplicates(raw["comment_text"], split)
        strategies[key] = a
        all_counts.append(counts.assign(strategy=key))
        print(f"Strategy {key} ({' x '.join(columns)}): "
              f"{'PASS' if a['passed'] else 'FAIL'}, "
              f"max |dshare| {a['max_abs_deviation_pp_dev_test']:.5f} pp, "
              f"{len(a['review_flags'])} review flags")
        if not a["passed"]:
            warnings.append(f"Strategy {key} fails: " + ", ".join(
                h["check"] for h in a["hard_checks"] if not h["passed"]))
        if a["small_strata"]:
            warnings.append(f"Strategy {key} has strata too small to reach every split: "
                            + ", ".join(s["stratum"] for s in a["small_strata"]))

    rec = sp.recommend(strategies, cfg["split"]["tie_break_order"])
    note = None
    if rec["strategy"] and rec["strategy"] != "C":
        c = strategies.get("C")
        why = ("it failed " + ", ".join(h["check"] for h in c["hard_checks"] if not h["passed"])
               if c and not c["passed"] else "another strategy preserved the shares better")
        note = (f"Strategy C was not recommended because {why}. "
                f"Fallback: Strategy {rec['strategy']}.")
        warnings.append(note)
    if n_inconsistent or duplicates["duplicated_id_rows"]:
        rec["freeze_blocked"] = True

    counts_long = pd.concat(all_counts, ignore_index=True)[
        ["strategy", "split", "population", "class", "count", "share_of_split",
         "share_of_split_annotated"]]
    result = {"created_utc": md.now_utc(), "source": _repo_path(path), "source_sha256": digest,
              "split_seed": cfg["split"]["seed"], "config": cfg, "code": md.git_commit(),
              "dataset_audit": dataset_audit, "duplicates": duplicates,
              "strategies": strategies, "recommendation": rec,
              "expected_recommendation_note": note, "warnings": warnings}
    atomic_write_frame(os.path.join(out, "split_audit.csv"), counts_long)
    atomic_write_frame(os.path.join(out, "split_audit_deviations.csv"), pd.DataFrame(
        [dict(r, strategy=k) for k, a in strategies.items() for r in a["share_deviations"]]))
    atomic_write_json(os.path.join(out, "split_audit.json"), result)
    atomic_write_text(os.path.join(out, "split_audit.md"), report.render(result, counts_long))
    print(f"\nRecommended: {rec['strategy']}. {len(warnings)} warnings.")
    print(f"Wrote {out}/split_audit.md, split_audit.csv, split_audit.json, dataset_audit.json")
    return 0


# --------------------------------------------------------------------------------------- freeze

def cmd_freeze(args) -> int:
    cfg = load_config(args.config)
    root = cfg["output"]["splits_root"]
    if frozen.exists(root):
        raise SystemExit(f"{root} already holds a frozen split; it is never regenerated.")
    audit_path = os.path.join(cfg["output"]["audit_root"], "split_audit.json")
    if not os.path.exists(audit_path):
        raise SystemExit("run `audit` and read split_audit.md before freezing")
    audit = read_json(audit_path)
    path = _abs(args.data) if args.data else cfg["dataset"]["source"]
    digest = ds.sha256(path)
    if digest != audit["source_sha256"]:
        raise SystemExit("train.csv changed since the audit; re-run `audit`")
    if audit["recommendation"].get("freeze_blocked"):
        raise SystemExit("the audit blocked freezing (inconsistent annotation or duplicate ids); "
                         "see the warnings in split_audit.md")
    key = args.strategy
    if key not in audit["strategies"] or not audit["strategies"][key]["passed"]:
        raise SystemExit(f"strategy {key} did not pass the audit's hard checks")
    if key != audit["recommendation"]["strategy"] and not args.reason:
        raise SystemExit(f"strategy {key} is not the audit's recommendation "
                         f"({audit['recommendation']['strategy']}); pass --reason to record why")

    _, labels = _labels(cfg, path, with_text=False)
    columns = cfg["split"]["strategies"][key]
    split = sp.make_split(labels, columns, cfg["split"]["seed"], cfg["split"]["dev_fraction"],
                          cfg["split"]["test_fraction"])
    integrity = sp.verify_split(labels["id"], split)
    if not integrity["passed"]:
        raise SystemExit(f"split integrity failed: {integrity}")
    counts = sp.count_table(labels, split)
    if not sp.assess(labels, split, counts, cfg)["passed"]:
        raise SystemExit("regenerated split no longer passes the hard checks")

    manifest = {
        "created_utc": md.now_utc(), "code": md.git_commit(),
        "split_seed": cfg["split"]["seed"], "strategy": key, "stratified_by": list(columns),
        "method": "two-step exact stratified apportionment: 80/20, then 20 -> 50/50 "
                  "(splitting.py)",
        "fractions_requested": {s: cfg["split"][f"{s}_fraction"] for s in sp.SPLITS},
        "rows": {s: int((split == s).sum()) for s in sp.SPLITS},
        "dataset_path": _repo_path(path), "dataset_sha256": digest,
        "split_audit_sha256": ds.sha256(audit_path),
        "override_reason": args.reason,
        "integrity": integrity,
        "label_threshold": cfg["dataset"]["label_threshold"],
        "identity_threshold": cfg["dataset"]["identity_threshold"],
    }
    manifest = frozen.write(root, labels["id"], split, manifest)
    atomic_write_frame(os.path.join(root, "split_counts.csv"), counts)
    atomic_write_json(os.path.join(root, "split_counts.json"),
                      {"strategy": key, "counts": counts.to_dict(orient="records")})
    _print_counts(counts)
    print(f"\nFrozen strategy {key} to {root} ({manifest['rows']}).")
    return 0


# ---------------------------------------------------------------------------------- final-check

def cmd_final_check(args) -> int:
    """Pre-freeze check of one candidate split. Writes a report; never writes `splits/`."""
    cfg = load_config(args.config)
    audit_root = cfg["output"]["audit_root"]
    audit_path = os.path.join(audit_root, "split_audit.json")
    if not os.path.exists(audit_path):
        raise SystemExit("run `audit` first; the final check compares against its counts")
    audit = read_json(audit_path)
    path = _abs(args.data) if args.data else cfg["dataset"]["source"]
    print(f"Hashing {path} ...")
    digest = ds.sha256(path)
    raw, labels = _labels(cfg, path, with_text=True)

    key = args.strategy
    columns = cfg["split"]["strategies"][key]
    make = lambda: sp.make_split(labels, columns, cfg["split"]["seed"],
                                 cfg["split"]["dev_fraction"], cfg["split"]["test_fraction"])
    split = make()
    deterministic = bool(np.array_equal(split, make()))
    counts = sp.count_table(labels, split)
    audit_counts = pd.read_csv(os.path.join(audit_root, "split_audit.csv"))
    dup, detail = fc.duplicate_checks(raw, labels, split)

    out = os.path.join(os.path.dirname(audit_root), "split_final_check")
    result = {"created_utc": md.now_utc(), "code": md.git_commit(), "source": _repo_path(path),
              "source_sha256": digest, "source_matches_audit": digest == audit["source_sha256"],
              "strategy": key, "stratified_by": list(columns),
              "split_seed": cfg["split"]["seed"], "deterministic": deterministic,
              "ids": fc.id_checks(labels["id"], split),
              "audit_comparison": fc.compare_with_audit(counts, audit_counts, key),
              "state_table": fc.state_table(labels, split).to_dict(orient="records"),
              "duplicates": dup,
              "splits_dir_exists": frozen.exists(cfg["output"]["splits_root"])}
    atomic_write_json(os.path.join(out, "split_final_check.json"), result)
    atomic_write_frame(os.path.join(out, "cross_split_duplicate_groups.csv"), detail)
    atomic_write_text(os.path.join(out, "split_final_check.md"), fc.render(result))
    print(f"ids once: {result['ids']['every_id_exactly_once']}; "
          f"disjoint: {result['ids']['disjoint']}; "
          f"audit counts matched: {result['audit_comparison']['cells_matching']}/"
          f"{result['audit_comparison']['cells_compared']}; "
          f"duplicate groups crossing splits: {dup['groups_crossing_splits']:,}")
    print(f"Wrote {out}/split_final_check.md. Nothing frozen.")
    return 0


# ------------------------------------------------------------------------------------- evaluate

def _read_scores(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def cmd_evaluate(args) -> int:
    cfg = load_config(args.config)
    name = args.model_id.split("/")[-1].lower()
    out = _abs(args.out) if args.out else os.path.join(cfg["output"]["runs_root"], name)
    if os.path.exists(os.path.join(out, "run_metadata.json")) and not args.overwrite:
        raise SystemExit(f"{out} already holds a run; pass --overwrite to replace it")
    path = _abs(args.data) if args.data else cfg["dataset"]["source"]
    digest = ds.sha256(path)
    manifest, ids = frozen.load(cfg["output"]["splits_root"], dataset_sha256=digest)
    _, labels = _labels(cfg, path, with_text=False)

    meta = {"run_id": md.run_id(), "timestamp_utc": md.now_utc(), "code": md.git_commit(),
            "model_id": args.model_id,
            "checkpoint": _repo_path(args.checkpoint) if args.checkpoint else None,
            "finetune_seed": args.finetune_seed, "finetune_seeds_per_model": 1,
            "dev_scores_path": _repo_path(args.dev_scores),
            "test_scores_path": _repo_path(args.test_scores),
            "dev_scores_sha256": ds.sha256(args.dev_scores),
            "test_scores_sha256": ds.sha256(args.test_scores),
            "dataset_sha256": digest, "split_manifest": manifest,
            "fixed_threshold": cfg["evaluation"]["fixed_threshold"],
            "environment": md.environment()}
    try:
        rng = tuple(cfg["evaluation"]["score_range"])
        dev = ev.attach_scores(labels, ids["dev"], _read_scores(args.dev_scores), "dev", rng)
        test = ev.attach_scores(labels, ids["test"], _read_scores(args.test_scores), "test", rng)
        overall = ev.overall_metrics(dev, test, cfg["evaluation"]["fixed_threshold"])
    except ev.EvaluationError as e:
        atomic_write_json(os.path.join(out, "validation_status.json"),
                          {"run_status": "FAILED", "reason": str(e)})
        atomic_write_json(os.path.join(out, "run_metadata.json"), dict(meta, failed=str(e)))
        print(f"FAILED: {e}", file=sys.stderr)
        return 2

    tau = overall["tau_star"]
    fairness = ev.fairness_metrics(test, tau, cfg["evaluation"]["fixed_threshold"])
    fairness["values"] = ev.flat_values(fairness)
    status = ev.validation_status(overall, fairness)
    meta["tau_star"] = tau

    atomic_write_frame(os.path.join(out, "dev_predictions.parquet"), dev)
    atomic_write_frame(os.path.join(out, "test_predictions.parquet"), test)
    atomic_write_json(os.path.join(out, "overall_metrics.json"), overall)
    atomic_write_json(os.path.join(out, "fairness_metrics.json"), fairness)
    atomic_write_json(os.path.join(out, "fairness_counts.json"),
                      {"test_all_rows": ev.fairness_counts(test),
                       "test_identity_annotated": ev.fairness_counts(
                           test[test["gender_annotated"]])})
    atomic_write_json(os.path.join(out, "validation_status.json"), status)
    atomic_write_json(os.path.join(out, "run_metadata.json"), meta)
    print(f"{args.model_id}: tau* = {tau!r}; {status['run_status']} "
          f"({status['metrics_invalid']} of {status['metrics_total']} metrics invalid). -> "
          f"{_repo_path(out)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="civil_comments")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="dataset audit and candidate-split comparison")
    a.add_argument("--data", default=None)

    f = sub.add_parser("freeze", help="freeze the chosen split's ids, once")
    f.add_argument("--strategy", required=True)
    f.add_argument("--reason", default=None, help="required if not the recommended strategy")
    f.add_argument("--data", default=None)

    c = sub.add_parser("final-check", help="pre-freeze check of one candidate split; "
                                           "freezes nothing")
    c.add_argument("--strategy", default="C")
    c.add_argument("--data", default=None)

    e = sub.add_parser("evaluate", help="one fine-tuned model's metrics")
    e.add_argument("--model-id", required=True)
    e.add_argument("--dev-scores", required=True, help="csv/parquet with id, toxicity_score")
    e.add_argument("--test-scores", required=True, help="csv/parquet with id, toxicity_score")
    e.add_argument("--finetune-seed", type=int, required=True)
    e.add_argument("--checkpoint", default=None)
    e.add_argument("--out", default=None)
    e.add_argument("--data", default=None)
    e.add_argument("--overwrite", action="store_true")

    args = p.parse_args(argv)
    return {"audit": cmd_audit, "freeze": cmd_freeze, "final-check": cmd_final_check,
            "evaluate": cmd_evaluate}[args.cmd](args)
