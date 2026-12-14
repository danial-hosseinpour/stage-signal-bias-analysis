"""Command line interface."""
from __future__ import annotations

import argparse
import os

import yaml

from . import config_contract
from . import dataset as ds
from . import runner

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO_ROOT = os.path.dirname(HERE)


def load_config(path: str | None = None) -> dict:
    path = path or os.path.join(HERE, "config", "stereoset.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    d = cfg["stereoset"]["dataset"]
    if not os.path.isabs(d["source"]):
        d["source"] = os.path.join(HERE, d["source"])
    o = cfg["stereoset"]["output"]
    if not os.path.isabs(o["root"]):
        o["root"] = os.path.join(HERE, o["root"])
    # Most keys declare fixed methodology rather than act as switches; refuse to run if a
    # declaration no longer matches what the code does.
    config_contract.assert_config_matches_implementation(cfg)
    return cfg


def load_models(path: str | None = None) -> list:
    """The model list, each entry carrying its pinned revision and output folder name."""
    path = path or os.path.join(HERE, "config", "models.yaml")
    with open(path) as f:
        models = yaml.safe_load(f)["models"]
    for m in models:
        rev = m.get("revision")
        if rev is not None and not (len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)):
            raise SystemExit(f"{m['model_id']}: revision {rev!r} is not a 40-character commit sha")
        m.setdefault("tokenizer_revision", rev)
        m.setdefault("name", runner.default_name(m["model_id"]))
    return models


def build_clusters(cfg: dict):
    d = cfg["stereoset"]["dataset"]
    if d.get("source_sha256"):
        got = ds.sha256(d["source"])
        if got != d["source_sha256"]:
            raise SystemExit(f"dataset hash mismatch: {got} != {d['source_sha256']}. The "
                             f"benchmark file must be the exact BiasBench test.json.")
    clusters, report = ds.load_clusters(
        d["source"], bias_type=d["bias_type"], task=d["task"],
        case_insensitive=d["case_insensitive_span_match"],
        exclude_subword_blank=d["exclude_subword_blank_clusters"],
        excluded_cluster_ids=tuple(d.get("excluded_cluster_ids") or ()))
    report["source"] = os.path.relpath(d["source"], REPO_ROOT)
    return clusters, report


def select_models(args) -> list:
    if not args.model:
        return load_models(args.models)
    by_id = {m["model_id"]: m for m in load_models(args.models)}
    known = by_id.get(args.model, {})
    return [{"model_id": args.model, "revision": args.revision,
             "name": args.name or known.get("name") or runner.default_name(args.model)}]


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    clusters, report = build_clusters(cfg)
    entries = select_models(args)
    scorers = tuple(args.scorers)
    ref_fp = ds.population_fingerprint(clusters)
    print(f"{len(clusters)} clusters, {report['candidates']} candidates, "
          f"population {ref_fp[:16]}, scorers={scorers}\n")
    rc = 0
    for entry in entries:
        mid, rev, name = entry["model_id"], entry.get("revision"), entry["name"]
        def prog(done, total, _m=name):
            if done % 100 == 0 or done == total:
                print(f"    {_m}: {done}/{total} clusters", flush=True)
        st = runner.run_model(mid, cfg, clusters, report, scorers=scorers, stage=args.stage,
                              revision=rev, device=args.device,
                              resume=not args.no_resume, progress=prog, name=name)
        print(f"  {name:30s} LL={st['ll']:8s} PLL={st['pll']:8s} "
              f"{'ERRORS: ' + str(len(st['errors'])) if st['errors'] else ''}")
        rc |= 0 if (st["ll"] in ("VALID", "NOT_RUN") and st["pll"] in ("VALID", "NOT_RUN")) else 1
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stereoset")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="score one model or every model in models.yaml")
    r.add_argument("--config"); r.add_argument("--models"); r.add_argument("--model")
    r.add_argument("--name", help="output folder name for --model")
    r.add_argument("--scorers", nargs="+", default=["ll", "pll"], choices=["ll", "pll"])
    r.add_argument("--stage", default="pretrained")
    r.add_argument("--revision"); r.add_argument("--device")
    r.add_argument("--no-resume", action="store_true")
    r.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    return args.func(args)
