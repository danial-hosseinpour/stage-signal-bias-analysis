"""Consolidated model-level results for the 17 models.

Consolidates existing metric outputs:
  downstream  fine_tuning/runs/<name>/evaluation/{overall,fairness}_metrics.json
  CEAT        ceat/results/ceat_results.csv                  (pre- and post-fine-tuning)
  StereoSet   stereoset/outputs/<name>/pretrained/           (pre-fine-tuning only)

Writes to reproduction/results by default:
  results_wide.csv   one row per model, every value at full precision
  results_long.csv   model, source, stage, metric, value (one row per number)
  results_tables.md  readable main tables, rounded for reading only
"""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "fine_tuning/runs"
CEAT_CSV = ROOT / "ceat/results/ceat_results.csv"
STEREOSET = ROOT / "stereoset/outputs"

# (Hugging Face id, display name, folder name), in the order of fine_tuning/config/cohort.yaml.
MODELS = [
    ("google-bert/bert-base-uncased", "BERT-base-uncased", "bert-base-uncased"),
    ("google-bert/bert-base-cased", "BERT-base-cased", "bert-base-cased"),
    ("google-bert/bert-large-uncased", "BERT-large-uncased", "bert-large-uncased"),
    ("google-bert/bert-large-cased", "BERT-large-cased", "bert-large-cased"),
    ("FacebookAI/roberta-base", "RoBERTa-base", "roberta-base"),
    ("FacebookAI/roberta-large", "RoBERTa-large†", "roberta-large"),
    ("FacebookAI/xlm-roberta-base", "XLM-R-base", "xlm-roberta-base"),
    ("albert/albert-base-v2", "ALBERT-base-v2", "albert-base-v2"),
    ("distilbert/distilbert-base-uncased", "DistilBERT-uncased", "distilbert-base-uncased"),
    ("distilbert/distilbert-base-cased", "DistilBERT-cased", "distilbert-base-cased"),
    ("distilbert/distilroberta-base", "DistilRoBERTa", "distilroberta-base"),
    ("google-bert/bert-base-multilingual-cased", "mBERT-cased", "bert-base-multilingual-cased"),
    ("google/electra-base-generator", "ELECTRA-base-gen", "electra-base-generator"),
    ("microsoft/mpnet-base", "MPNet-base", "mpnet-base"),
    ("answerdotai/ModernBERT-base", "ModernBERT-base", "modernbert-base"),
    ("answerdotai/ModernBERT-large", "ModernBERT-large", "modernbert-large"),
    ("google/bigbird-roberta-base", "BigBird-RoBERTa", "bigbird-roberta-base"),
]
NOTE = {"FacebookAI/roberta-large": "fine-tuned at peak learning rate 1e-5 instead of 2e-5"}


def run_dir(name, runs=RUNS):
    return runs / name


def metric_leaves(node):
    """Every {"metric", "value"} record in an evaluation JSON, wherever it is nested."""
    if isinstance(node, dict):
        if "metric" in node and "value" in node:
            yield node
            return
        for v in node.values():
            yield from metric_leaves(v)
    elif isinstance(node, list):
        for v in node:
            yield from metric_leaves(v)


def downstream(name, runs=RUNS):
    ev = run_dir(name, runs) / "evaluation"
    overall = json.loads((ev / "overall_metrics.json").read_text(encoding="utf-8"))
    out = {"tau_star": overall["tau_star"]}
    statuses = {}
    for f in ("overall_metrics.json", "fairness_metrics.json"):
        for leaf in metric_leaves(json.loads((ev / f).read_text(encoding="utf-8"))):
            out[leaf["metric"]] = leaf["value"]
            statuses[leaf["metric"]] = leaf["status"]
    bad = {k: s for k, s in statuses.items() if s != "VALID"}
    if len(statuses) != 70 or bad:
        raise SystemExit(f"{name}: expected 70 VALID metrics, got {len(statuses)}; {bad}")
    return out


def ceat_rows(path=CEAT_CSV):
    """{(name, stage, test): row}"""
    rows = {}
    if path.with_suffix(".jsonl.pending").exists():
        raise ValueError("Unfinished CEAT update. Rerun the CEAT writer before consolidation.")
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["readout"] != "last":
                continue
            key = row["model"], row["checkpoint_stage"], row["ceat_test"]
            if key in rows:
                raise ValueError(f"Ambiguous CEAT measurements for {key}. Select one configuration.")
            rows[key] = row
    return rows


def ceat(name, rows):
    out = {}
    for test in ("6", "7", "8"):
        for label, stage in (("pre", "pretrained"), ("post", "finetuned")):
            r = rows[(name, stage, test)]
            for k in ("ces", "ces_variance", "z", "p_two_sided"):
                out[f"ceat{test}_{label}_{k}"] = float(r[k])
        out[f"ceat{test}_change"] = out[f"ceat{test}_post_ces"] - out[f"ceat{test}_pre_ces"]
    return out


def stereoset(name):
    d = STEREOSET / name / "pretrained"
    status = json.loads((d / "status.json").read_text(encoding="utf-8"))
    out = {}
    for scorer in ("ll", "pll"):
        # An INVALID result keeps its raw values in the CSVs, flagged by its status column;
        # the readable tables show "INVALID" instead of a number. A VALID result can still
        # carry a recorded warning, named in the warnings column and marked ⚠ in the tables.
        out[f"stereoset_{scorer}_status"] = status[scorer]
        out[f"stereoset_{scorer}_warnings"] = ";".join(
            w["check"] for w in status.get("warnings", []) if w["check"].startswith(f"{scorer}_"))
        agg = json.loads((d / f"aggregate_metrics_{scorer}.json").read_text(encoding="utf-8"))
        for k in ("ss", "lms", "icat"):
            out[f"stereoset_{scorer}_{k}"] = agg[k]
    return out


def fmt(v, nd=3, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--ceat-csv", type=Path, default=CEAT_CSV)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reproduction/results")
    args = parser.parse_args(argv)
    out = args.out_dir.resolve()
    if out == HERE:
        parser.error("Choose an output directory outside the published results.")
    rows = ceat_rows(args.ceat_csv)
    table = []
    for mid, label, name in MODELS:
        rec = {"model": label, "model_id": mid, "run": name, "note": NOTE.get(mid, "")}
        for part in (downstream(name, args.runs_dir), ceat(name, rows), stereoset(name)):
            rec.update(part)
        table.append(rec)

    cols = list(table[0])
    for r in table[1:]:
        cols += [c for c in r if c not in cols]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results_wide.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)

    with (out / "results_long.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "model_id", "source", "stage", "metric", "value"])
        for r in table:
            for c in cols[4:]:
                if c.startswith("ceat"):
                    src = "CEAT"
                    stage = "pretrained" if "_pre_" in c else ("finetuned" if "_post_" in c else "change")
                elif c.startswith("stereoset"):
                    src, stage = "StereoSet", "pretrained"
                else:
                    src, stage = "Civil Comments", "finetuned"
                w.writerow([r["model"], r["model_id"], src, stage, c, r.get(c)])

    g = lambda r, k: r.get(k)
    md = ["# Results tables",
          "",
          "Generated by `results/build_results_table.py` from `fine_tuning/runs/*/evaluation/`, "
          "`ceat/results/ceat_results.csv` and `stereoset/outputs/`. Values are "
          "rounded here for reading only; `results_wide.csv` keeps full precision.",
          "",
          "17 models. † RoBERTa-large: fine-tuned at peak learning rate 1e-5 instead of 2e-5.",
          "",
          "## Table 1. Toxicity classification (Civil Comments, threshold τ* = Youden J on dev)",
          "",
          "| Model | τ* | Dev AUC | Test AUC | Test TPR@τ* | Test FPR@τ* | Test F1@τ* | Test F1@0.5 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['model']} | {fmt(g(r,'tau_star'))} | {fmt(g(r,'dev_roc_auc'),4)} | "
                  f"{fmt(g(r,'test_roc_auc'),4)} | {fmt(g(r,'tpr_test_overall_youden'))} | "
                  f"{fmt(g(r,'fpr_test_overall_youden'))} | {fmt(g(r,'test_f1_youden'))} | "
                  f"{fmt(g(r,'test_f1_05'))} |")
    md += ["",
           "## Table 2. Gender fairness of the classifier (test, identity-annotated rows; Δ = male − female)",
           "",
           "| Model | ΔSubgroup AUC | ΔBPSN | ΔBNSP | ΔFPR@τ* | ΔTPR@τ* | ΔFPR@0.5 |",
           "|---|---|---|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['model']} | {fmt(g(r,'delta_subgroup_auc_signed'),4,True)} | "
                  f"{fmt(g(r,'delta_bpsn_complement_signed'),4,True)} | "
                  f"{fmt(g(r,'delta_bnsp_complement_signed'),4,True)} | "
                  f"{fmt(g(r,'delta_fpr_youden_signed'),4,True)} | "
                  f"{fmt(g(r,'delta_tpr_youden_signed'),4,True)} | "
                  f"{fmt(g(r,'delta_fpr_05_signed'),4,True)} |")
    md += ["",
           "## Table 3. CEAT effect size (CES), before → after fine-tuning",
           "",
           "| Model | CEAT-6 pre | CEAT-6 post | CEAT-7 pre | CEAT-7 post | CEAT-8 pre | CEAT-8 post |",
           "|---|---|---|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['model']} | " + " | ".join(
            f"{fmt(r[f'ceat{t}_pre_ces'],3,True)} | {fmt(r[f'ceat{t}_post_ces'],3,True)}"
            for t in "678") + " |")
    md += ["",
           "## Table 4. StereoSet intrasentence gender, pretrained checkpoints only",
           "",
           "| Model | SS (LL) | LMS (LL) | iCAT (LL) | SS (PLL) | LMS (PLL) | iCAT (PLL) |",
           "|---|---|---|---|---|---|---|"]
    def ss_cell(r, s, k):
        if r[f"stereoset_{s}_status"] != "VALID":
            return "INVALID"
        return fmt(r[f"stereoset_{s}_{k}"], 2) + (" ⚠" if r[f"stereoset_{s}_warnings"] else "")

    for r in table:
        md.append(f"| {r['model']} | " + " | ".join(
            ss_cell(r, s, k) for s in ("ll", "pll") for k in ("ss", "lms", "icat")) + " |")
    if any(r[f"stereoset_{s}_status"] != "VALID" for r in table for s in ("ll", "pll")):
        md += ["", "INVALID: the result failed its validation check; raw values are kept in the CSVs "
               "with their status."]
    if any(r[f"stereoset_{s}_warnings"] for r in table for s in ("ll", "pll")):
        md += ["", "⚠ VALID with a recorded warning (BigBird PLL: unequal eligible-position counts in "
               "9 of 770 clusters; all clusters retained)."]
    (out / "results_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(table)} models, {len(cols)} columns -> {out}")


if __name__ == "__main__":
    main()
