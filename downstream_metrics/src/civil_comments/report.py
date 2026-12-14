"""split_audit.md: a rendering of split_audit.json; it computes nothing."""
from __future__ import annotations

import pandas as pd

TABLE_POPULATIONS = ("total", "gender_annotated", "unannotated", "male", "female", "male_only",
                     "female_only", "male_and_female", "annotated_neither", "male_background",
                     "female_background", "common_background")


def _md(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _n(x):
    return f"{x:,}"


def _counts_table(counts: pd.DataFrame) -> str:
    get = counts.set_index(["split", "population", "class"])["count"]
    rows = []
    for p in TABLE_POPULATIONS:
        for c in ("all", "toxic", "non_toxic"):
            label = p if c == "all" else f"&nbsp;&nbsp;{p} · {c}"
            rows.append([label] + [_n(int(get[(s, p, c)]))
                                   for s in ("all", "train", "dev", "test")])
    return _md(rows, ["population", "source", "train", "dev", "test"])


def render(result: dict, counts: pd.DataFrame) -> str:
    ds, dup = result["dataset_audit"], result["duplicates"]
    t, iac, xc = ds["target"], ds["identity_annotator_count"], ds["annotation_cross_check"]
    rec = result["recommendation"]
    L = [
        "# Split audit: Civil Comments / Jigsaw `train.csv`",
        "",
        f"Generated {result['created_utc']} from `{result['source']}` "
        f"(sha256 `{result['source_sha256']}`), split seed **{result['split_seed']}**.",
        "",
        "**Nothing is frozen by this report.** The split is frozen only by "
        "`python -m civil_comments freeze --strategy <X>`.",
        "",
        "## 1. Dataset",
        "",
        _md([
            ["total rows", _n(ds["total_rows"])],
            ["target missing", _n(t["missing"])],
            ["target min / max / mean", f"{t['min']} / {t['max']} / {t['mean']:.6f}"],
            ["target >= 0.5 (toxic)", _n(t["ge_threshold"])],
            ["target < 0.5", _n(t["lt_threshold"])],
            ["identity_annotator_count == 0", _n(iac["eq_0"])],
            ["identity_annotator_count > 0", _n(iac["gt_0"])],
            ["identity_annotator_count missing", _n(iac["missing"])],
            ["identity_annotator_count min / max", f"{iac['min']} / {iac['max']}"],
            ["empty comment_text", _n(ds["comment_text"]["empty"])],
        ], ["quantity", "value"]),
        "",
        "Target histogram (10 equal bins on [0, 1]): "
        + ", ".join(_n(c) for c in t["histogram_counts"]) + ".",
        "",
        _md([[c, _n(ds[c]["non_missing"]), _n(ds[c]["missing"]), ds[c]["min"], ds[c]["max"],
              _n(ds[c]["exactly_0_5"]), _n(ds[c]["ge_threshold"])] for c in ("male", "female")],
            ["column", "non-missing", "missing", "min", "max", "exactly 0.5", ">= 0.5"]),
        "",
        _md([[k.replace("_", " "), _n(v)] for k, v in ds["value_presence"].items()],
            ["male/female value presence", "rows"]),
        "",
        "### Annotation cross-check",
        "",
        _md([[k.replace("_", " "), _n(v)] for k, v in xc.items() if k != "agree"],
            ["metadata (`identity_annotator_count > 0`) vs values (`male`, `female`)", "rows"]),
        "",
        ("Metadata and values **agree**." if xc["agree"] else
         "**Warning: metadata and values disagree.** Rows annotated by metadata but missing a "
         "male/female value have unknowable gender membership (state "
         "`annotated_values_missing`) and block the freeze. Rows "
         "with values but `identity_annotator_count == 0` are treated as unannotated, as the "
         "annotator count is authoritative."),
        "",
        "## 2. Candidate strategies",
        "",
    ]
    comp_rows = []
    for k, a in result["strategies"].items():
        comp_rows.append([
            k, " × ".join(a["columns"]), a["n_strata"], "PASS" if a["passed"] else "FAIL",
            " / ".join(f"{a['split_fractions'][s]:.6f}" for s in ("train", "dev", "test")),
            _n(a["annotated_test_rows"]), f"{a['annotated_test_over_all_rows']:.4%}",
            f"{a['annotated_test_over_all_annotated']:.4%}",
            f"{a['max_abs_deviation_pp_dev_test']:.5f}",
            f"{a['mean_abs_deviation_pp_dev_test']:.5f}",
            len(a["review_flags"]),
            _n(a["cross_split_duplicates"]["groups_spanning_multiple_splits"])])
    L += [_md(comp_rows, ["strategy", "stratified by", "strata", "hard checks",
                          "train / dev / test", "annotated test rows", "÷ all rows",
                          "÷ all annotated", "max abs Δshare pp (dev, test)",
                          "mean abs Δshare pp", "review flags", "dup-text groups across splits"]),
          "",
          "`abs Δshare` is the absolute difference, in percentage points, between a cell's share "
          "of the split and its share of the source, over toxicity × annotation × gender-state "
          "cells in dev and test.",
          ""]

    L += ["## 3. Recommendation", ""]
    if rec["strategy"]:
        L += [f"**Recommended: Strategy {rec['strategy']}.** {rec['reason']}", ""]
    else:
        L += [f"**No strategy can be recommended:** {rec['reason']}", ""]
    if result.get("expected_recommendation_note"):
        L += [result["expected_recommendation_note"], ""]

    for k, a in result["strategies"].items():
        L += [f"## Strategy {k}: {' × '.join(a['columns'])}", ""]
        sub = counts[counts["strategy"] == k]
        L += [_counts_table(sub), ""]
        get = sub.set_index(["split", "population", "class"])["count"]
        key = [[p, _n(int(get[("test", p, "toxic")])), _n(int(get[("test", p, "non_toxic")]))]
               for p in ("male", "female", "male_and_female", "annotated_neither",
                         "male_background", "female_background", "common_background")]
        L += ["TEST cells that the fairness metrics consume:", "",
              _md(key, ["test population", "toxic", "non-toxic"]), ""]
        failed = [h for h in a["hard_checks"] if not h["passed"]]
        L += ["Hard checks: " + ("all passed." if not failed else
                                 "FAILED: " + ", ".join(h["check"] for h in failed)), ""]
        if a["small_strata"]:
            L += ["Strata too small to reach every split: "
                  + ", ".join(f"`{s['stratum']}` ({s['rows']})" for s in a["small_strata"]), ""]
        if a["review_flags"]:
            L += ["Review flags:", ""] + [f"- {f}" for f in a["review_flags"]] + [""]
        x = a["cross_split_duplicates"]
        L += [f"Duplicate text across splits: {_n(x['groups_spanning_multiple_splits'])} of "
              f"{_n(x['duplicate_text_groups'])} duplicate-text groups span more than one split "
              f"({_n(x['rows_in_spanning_groups'])} rows; train–dev "
              f"{_n(x['groups_spanning_by_pair']['train_dev'])}, train–test "
              f"{_n(x['groups_spanning_by_pair']['train_test'])}, dev–test "
              f"{_n(x['groups_spanning_by_pair']['dev_test'])}). "
              f"{_n(x['test_rows_whose_text_also_in_train'])} test rows have a text that also "
              f"occurs in train.", ""]

    L += [
        "## Duplicate text",
        "",
        _md([["unique ids", _n(dup["unique_ids"])],
             ["rows sharing an id with another row", _n(dup["duplicated_id_rows"])],
             ["distinct comment_text values occurring more than once",
              _n(dup["duplicated_text_values"])],
             ["rows in duplicate-text groups", _n(dup["rows_in_duplicate_text_groups"])],
             ["largest duplicate-text group", _n(dup["largest_duplicate_text_group"])]],
            ["quantity", "value"]),
        "",
        "Exact string equality only. No row was removed and the split was not redesigned "
        "around duplicates; identical texts can carry different annotations. "
        "Cross-split occurrence per strategy is reported in each strategy section above.",
        "",
        "## Warnings",
        "",
    ]
    warnings = result["warnings"]
    L += ([f"- {w}" for w in warnings] if warnings else ["None."]) + [""]
    return "\n".join(L)
