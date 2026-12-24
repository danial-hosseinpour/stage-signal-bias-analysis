"""Supplementary tables: CEAT significance, full classification report, adjusted correlation p.

Inputs for additional analyses outside the primary manuscript results:
  CEAT         ceat/results/ceat_results.csv (z and p as written by the CEAT run)
  downstream   fine_tuning/runs/<name>/evaluation/overall_metrics.json
               (confusion counts; accuracy and macro F1 are re-derived from them and checked
               against the evaluator's own values)
  correlation  correlation_analysis/results/correlation_results_primary.csv (raw permutation p)

Writes, next to this file:
  ceat_significance.csv            one row per model x test x stage, with multiplicity adjustments
  classification_report.csv        one row per model x split x threshold rule
  correlation_p_adjusted.csv       the 51 primary pairs with Holm and BH adjusted p
  supplementary_tables.md          the same tables, rounded for reading
"""
import csv
import json

from pathlib import Path

from results.build_results_table import CEAT_CSV, MODELS, ROOT, run_dir

HERE = Path(__file__).resolve().parent

ALPHA = 0.05
TESTS = (6, 7, 8)
CORR_PRIMARY = ROOT / "correlation_analysis/results/correlation_results_primary.csv"


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m, out, running = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


def bh(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i], reverse=True)
    m, out, running = len(ps), [0.0] * len(ps), 1.0
    for k, i in enumerate(order):
        running = min(running, ps[i] * m / (m - k))
        out[i] = running
    return out


def ceat_table():
    raw = {(r["model"], r["checkpoint_stage"], int(r["ceat_test"])): r
           for r in csv.DictReader(open(CEAT_CSV, encoding="utf-8"))}

    rows = []
    for model_id, label, name in MODELS:
        for stage_label, stage in (("pre", "pretrained"), ("post", "finetuned")):
            for t in TESTS:
                r = raw[(name, stage, t)]
                rows.append({"model": label, "model_id": model_id, "ceat_test": t, "stage": stage_label,
                             "checkpoint_stage": stage, "ces": float(r["ces"]),
                             "ces_variance": float(r["ces_variance"]), "z": float(r["z"]),
                             "p_one_sided_upstream": float(r["p_one_sided_upstream"]),
                             "p_two_sided": float(r["p_two_sided"]),
                             "tau_squared": float(r["tau_squared"]), "n_samples": int(r["n_samples"])})
    ps = [r["p_two_sided"] for r in rows]
    for r, pb, ph in zip(rows, [min(1.0, p * len(ps)) for p in ps], holm(ps)):
        r["p_bonferroni_102"] = pb
        r["p_holm_102"] = ph
        r["significant_holm_0.05"] = ph < ALPHA
    return rows


def report_row(name, split, rule, threshold, c, evaluator):
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    n = tp + fp + tn + fn

    def prf(t_p, f_p, f_n):
        p = t_p / (t_p + f_p) if t_p + f_p else float("nan")
        r = t_p / (t_p + f_n) if t_p + f_n else float("nan")
        return p, r, 2 * p * r / (p + r) if p + r else float("nan")

    p1, r1, f1 = prf(tp, fp, fn)          # toxic
    p0, r0, f0 = prf(tn, fn, fp)          # non-toxic
    s1, s0 = tp + fn, tn + fp
    row = {"model": name, "split": split, "threshold_rule": rule, "threshold": threshold,
           "TP": tp, "FP": fp, "TN": tn, "FN": fn, "support_toxic": s1, "support_nontoxic": s0,
           "accuracy": (tp + tn) / n, "balanced_accuracy": (r1 + r0) / 2,
           "precision_toxic": p1, "recall_toxic": r1, "f1_toxic": f1,
           "precision_nontoxic": p0, "recall_nontoxic": r0, "f1_nontoxic": f0,
           "macro_precision": (p1 + p0) / 2, "macro_recall": (r1 + r0) / 2, "macro_f1": (f1 + f0) / 2,
           "weighted_f1": (f1 * s1 + f0 * s0) / n}
    for key, val in evaluator.items():
        assert abs(row[key] - val) < 1e-12, (name, split, rule, key, row[key], val)
    return row


def classification_table():
    rows = []
    for model_id, label, name in MODELS:
        m = json.load(open(run_dir(name) / "evaluation/overall_metrics.json", encoding="utf-8"))
        for split in ("dev", "test"):
            for rule, block, suffix, thr in (("tau_star", "at_tau_star", "youden", m["tau_star"]),
                                             ("fixed_0.5", "at_fixed_0_5", "05", 0.5)):
                b = m[split][block]
                acc = b[f"{split}_accuracy_{suffix}"]
                ev = {"accuracy": acc["value"], "f1_toxic": b[f"{split}_f1_{suffix}"]["value"],
                      "macro_f1": b[f"{split}_macro_f1_{suffix}"]["value"]}
                rows.append(report_row(label, split, rule, thr, acc["counts"], ev))
                rows[-1]["roc_auc"] = m[split]["roc_auc"]["value"]
    return rows


def correlation_table():
    rows = list(csv.DictReader(open(CORR_PRIMARY, encoding="utf-8")))
    ps = [float(r["p_perm_raw"]) for r in rows]
    out = []
    for r, ph, pq in zip(rows, holm(ps), bh(ps)):
        out.append({"pair_id": int(r["pair_id"]), "group": r["analysis_group"],
                    "metric_x": r["metric_x"], "metric_y": r["metric_y"],
                    "rho": float(r["spearman_rho"]), "ci_low": float(r["rho_ci_low"]),
                    "ci_high": float(r["rho_ci_high"]), "p_raw": float(r["p_perm_raw"]),
                    "p_holm_51": ph, "q_bh_51": pq})
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt_p(p):
    if p == 0.0:
        return "< 1e-300"
    return f"{p:.3g}" if p >= 1e-3 else f"{p:.1e}"


def snippets(ceat, clf, corr):
    lines = ["## CEAT significance (two-sided p; Holm over 102 tests)", "",
             "| Model | Test | CES pre | z pre | p pre | CES post | z post | p post | Holm-sig. pre/post |",
             "|---|---|---|---|---|---|---|---|---|"]
    by = {(r["model"], r["ceat_test"], r["stage"]): r for r in ceat}
    for _, name, _ in MODELS:
        for t in TESTS:
            a, b = by[(name, t, "pre")], by[(name, t, "post")]
            sig = "/".join("yes" if x["significant_holm_0.05"] else "no" for x in (a, b))
            lines.append(f"| {name} | CEAT-{t} | {a['ces']:+.3f} | {a['z']:.1f} | {fmt_p(a['p_two_sided'])} "
                         f"| {b['ces']:+.3f} | {b['z']:.1f} | {fmt_p(b['p_two_sided'])} | {sig} |")
    for split in ("test", "dev"):
        for rule, label in (("tau_star", "τ*"), ("fixed_0.5", "0.5")):
            lines += ["", f"## Classification report, {split}, threshold {label}", "",
                      "| Model | Acc. | Bal. acc. | Macro P | Macro R | Macro F1 | Weighted F1 "
                      "| P toxic | R toxic | F1 toxic | P non-toxic | R non-toxic | F1 non-toxic |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in clf:
                if r["split"] == split and r["threshold_rule"] == rule:
                    vals = " | ".join(f"{r[k]:.4f}" for k in (
                        "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
                        "weighted_f1", "precision_toxic", "recall_toxic", "f1_toxic",
                        "precision_nontoxic", "recall_nontoxic", "f1_nontoxic"))
                    lines.append(f"| {r['model']} | {vals} |")
    lines += ["", "## Correlation p-values with multiplicity adjustment (51 primary pairs)", "",
              "| # | Group | X | Y | rho | p raw | p Holm | q BH |", "|---|---|---|---|---|---|---|---|"]
    for r in corr:
        lines.append(f"| {r['pair_id']} | {r['group']} | `{r['metric_x']}` | `{r['metric_y']}` | "
                     f"{r['rho']:+.3f} | {r['p_raw']:.3g} | {r['p_holm_51']:.3g} | {r['q_bh_51']:.3g} |")
    return "\n".join(lines) + "\n"


def main():
    ceat, clf, corr = ceat_table(), classification_table(), correlation_table()
    write_csv(HERE / "ceat_significance.csv", ceat)
    write_csv(HERE / "classification_report.csv", clf)
    write_csv(HERE / "correlation_p_adjusted.csv", corr)
    (HERE / "supplementary_tables.md").write_text(snippets(ceat, clf, corr), encoding="utf-8")
    print(f"ceat rows {len(ceat)}, classification rows {len(clf)}, correlation rows {len(corr)}")


if __name__ == "__main__":
    main()
