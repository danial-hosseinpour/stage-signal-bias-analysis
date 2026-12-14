"""Pre-freeze final check of a candidate split (split_final_check.md). Reads, never freezes.

Rebuilds the proposed split with the same `make_split` call `freeze` uses, then checks:
id uniqueness and assignment, pairwise disjointness, that every count in the audit is reproduced,
and exact-text duplicates: their groups, how they cross splits, and whether the copies agree on
the toxicity label. Exact string equality only, no normalisation.
Nothing is removed, regrouped or moved between splits.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import splitting as sp

PAIRS = (("train", "dev"), ("train", "test"), ("dev", "test"))
SIZE_BUCKETS = ((2, 2), (3, 3), (4, 5), (6, 10), (11, 50), (51, None))


def _text_hash(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def _preview(t: str, n: int = 80) -> str:
    t = t.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return t if len(t) <= n else t[:n] + "…"


def id_checks(ids: pd.Series, split: np.ndarray) -> dict:
    sets = {s: ids[split == s] for s in sp.SPLITS}
    out = {
        "source_rows": int(len(ids)),
        "source_unique_ids": int(ids.nunique()),
        "source_ids_occurring_more_than_once": int(ids.duplicated(keep=False).sum()),
        "rows_assigned": {s: int(len(v)) for s, v in sets.items()},
        "rows_with_no_valid_split": int((~np.isin(split, sp.SPLITS)).sum()),
        "ids_occurring_more_than_once_within_split": {
            s: int(v.duplicated(keep=False).sum()) for s, v in sets.items()},
        "pairwise_id_intersection": {f"{a}_{b}": int(len(set(sets[a]) & set(sets[b])))
                                     for a, b in PAIRS},
    }
    union = set().union(*(set(v) for v in sets.values()))
    out["union_equals_source_ids"] = union == set(ids)
    out["every_id_exactly_once"] = (
        out["source_ids_occurring_more_than_once"] == 0
        and out["rows_with_no_valid_split"] == 0
        and sum(out["rows_assigned"].values()) == out["source_rows"]
        and out["union_equals_source_ids"])
    out["disjoint"] = all(v == 0 for v in out["pairwise_id_intersection"].values())
    out["integrity_verify_split"] = sp.verify_split(ids, split)
    return out


def state_table(labels: pd.DataFrame, split: np.ndarray) -> pd.DataFrame:
    """toxicity × gender_state counts for the source and each split."""
    frame = pd.DataFrame({"gender_state": labels["gender_state"].to_numpy(),
                          "toxic": np.where(labels["toxic"].to_numpy() == 1, "toxic",
                                            "non_toxic"),
                          "split": split})
    t = frame.groupby(["gender_state", "toxic", "split"]).size().unstack("split", fill_value=0)
    t = t.reindex(columns=list(sp.SPLITS), fill_value=0)
    t.insert(0, "source", t.sum(axis=1))
    return t.reset_index()


def compare_with_audit(counts: pd.DataFrame, audit_counts: pd.DataFrame, strategy: str) -> dict:
    ref = audit_counts[audit_counts["strategy"] == strategy]
    key = ["split", "population", "class"]
    m = counts[key + ["count"]].merge(ref[key + ["count"]], on=key, how="outer",
                                      suffixes=("_now", "_audit"), indicator=True)
    diff = m[(m["_merge"] != "both") | (m["count_now"] != m["count_audit"])]
    return {"cells_compared": int(len(m)), "cells_matching": int(len(m) - len(diff)),
            "mismatches": diff.drop(columns="_merge").to_dict(orient="records")}


def duplicate_checks(raw: pd.DataFrame, labels: pd.DataFrame, split: np.ndarray) -> tuple:
    """Exact-text duplicate groups, their split crossings and label agreement."""
    text = raw["comment_text"]
    codes, uniques = pd.factorize(text, sort=False)
    size = np.bincount(codes)
    in_dup = size[codes] > 1
    f = pd.DataFrame({"g": codes[in_dup], "split": split[in_dup],
                      "toxic": labels["toxic"].to_numpy()[in_dup].astype(int),
                      "target": labels["target"].to_numpy()[in_dup],
                      "annotated": labels["gender_annotated"].to_numpy()[in_dup],
                      "male": labels["male_group"].to_numpy()[in_dup],
                      "female": labels["female_group"].to_numpy()[in_dup]})

    per_split = pd.crosstab(f["g"], f["split"]).reindex(columns=list(sp.SPLITS), fill_value=0)
    g = f.groupby("g").agg(rows=("toxic", "size"), toxic_rows=("toxic", "sum"),
                           target_min=("target", "min"), target_max=("target", "max"))
    g = g.join(per_split)
    g["n_splits"] = (g[list(sp.SPLITS)] > 0).sum(axis=1)
    g["label_conflict"] = (g["toxic_rows"] > 0) & (g["toxic_rows"] < g["rows"])
    g["target_identical"] = g["target_min"] == g["target_max"]

    def label_summary(mask) -> dict:
        sub = g[mask]
        return {"groups": int(len(sub)), "rows": int(sub["rows"].sum()),
                "groups_identical_binary_label": int((~sub["label_conflict"]).sum()),
                "groups_conflicting_binary_label": int(sub["label_conflict"].sum()),
                "rows_in_conflicting_groups": int(sub.loc[sub["label_conflict"], "rows"].sum()),
                "groups_identical_raw_target": int(sub["target_identical"].sum()),
                "groups_all_toxic": int((sub["toxic_rows"] == sub["rows"]).sum()),
                "groups_all_non_toxic": int((sub["toxic_rows"] == 0).sum())}

    sizes = {}
    for lo, hi in SIZE_BUCKETS:
        m = (g["rows"] >= lo) & ((g["rows"] <= hi) if hi else True)
        sizes[f"{lo}" if lo == hi else f"{lo}+" if hi is None else f"{lo}-{hi}"] = {
            "groups": int(m.sum()), "rows": int(g.loc[m, "rows"].sum())}

    pairs = {}
    for a, b in PAIRS:
        both = g[(g[a] > 0) & (g[b] > 0)]
        rows = f[f["g"].isin(both.index) & f["split"].isin((a, b))]
        # Conflict across the pair: the copies in a and b together carry both labels.
        between = rows.groupby("g")["toxic"].nunique() > 1
        pairs[f"{a}_{b}"] = {
            "groups_crossing": int(len(both)),
            f"rows_in_{a}": int(both[a].sum()), f"rows_in_{b}": int(both[b].sum()),
            "groups_identical_binary_label_across_the_pair": int((~between).sum()),
            "groups_conflicting_binary_label_across_the_pair": int(between.sum()),
        }
    all_three = g[(g[list(sp.SPLITS)] > 0).all(axis=1)]

    # Exposure of the evaluation rows: dev/test rows whose exact text also occurs in train.
    train_groups = set(g.index[g["train"] > 0])
    exposure = {}
    for s in ("dev", "test"):
        rows = f[(f["split"] == s) & f["g"].isin(train_groups)]
        train_lab = f[f["split"] == "train"].groupby("g")["toxic"].agg(["min", "max"])
        tl = train_lab.loc[rows["g"]].to_numpy()
        disagree = (tl[:, 0] != rows["toxic"].to_numpy()) | (tl[:, 1] != rows["toxic"].to_numpy())
        n_split = int((split == s).sum())
        exposure[s] = {
            "rows_with_text_in_train": int(len(rows)),
            "share_of_split": len(rows) / n_split,
            "toxic_rows_with_text_in_train": int(rows["toxic"].sum()),
            "rows_whose_label_differs_from_some_train_copy": int(disagree.sum()),
            "identity_annotated_rows_with_text_in_train": int(rows["annotated"].sum()),
            "male_rows_with_text_in_train": int(rows["male"].sum()),
            "female_rows_with_text_in_train": int(rows["female"].sum()),
        }

    largest = g.sort_values(["rows", "toxic_rows"], ascending=False).head(15)
    top = [{"text_sha256_16": _text_hash(uniques[i]), "preview": _preview(uniques[i]),
            "rows": int(r.rows), "train": int(r.train), "dev": int(r.dev), "test": int(r.test),
            "toxic_rows": int(r.toxic_rows), "target_min": float(r.target_min),
            "target_max": float(r.target_max)} for i, r in largest.iterrows()]

    summary = {
        "matching_rule": "exact comment_text string equality; no case/whitespace normalisation",
        "groups": int(len(g)), "rows_in_groups": int(g["rows"].sum()),
        "largest_group_rows": int(g["rows"].max()) if len(g) else 0,
        "group_size_distribution": sizes,
        "groups_within_one_split": int((g["n_splits"] == 1).sum()),
        "groups_crossing_splits": int((g["n_splits"] > 1).sum()),
        "groups_in_all_three_splits": int(len(all_three)),
        "pairs": pairs,
        "labels_all_groups": label_summary(np.ones(len(g), dtype=bool)),
        "labels_cross_split_groups": label_summary(g["n_splits"] > 1),
        "labels_within_split_groups": label_summary(g["n_splits"] == 1),
        "evaluation_exposure": exposure,
        "largest_groups": top,
    }
    detail = g[g["n_splits"] > 1].copy()
    detail.insert(0, "text_sha256_16", [_text_hash(uniques[i]) for i in detail.index])
    return summary, detail.reset_index(drop=True)


def render(r: dict) -> str:
    ic, dup, cmp_ = r["ids"], r["duplicates"], r["audit_comparison"]
    yes = lambda b: "**PASS**" if b else "**FAIL**"
    L = [
        f"# Split final check: Strategy {r['strategy']}, before freezing",
        "",
        f"Generated {r['created_utc']} from `{r['source']}` "
        f"(sha256 `{r['source_sha256']}`), strategy **{r['strategy']}** "
        f"(stratified by {' × '.join(r['stratified_by'])}), split seed **{r['split_seed']}**.",
        "",
        "**Nothing is frozen and nothing was changed.** `splits/` "
        f"{'does not exist' if not r['splits_dir_exists'] else 'EXISTS (unexpected)'}. "
        "The split below was rebuilt in memory by the same `make_split` call that `freeze` uses.",
        "",
        "## 1. Verdict",
        "",
        "| check | result |",
        "|---|---|",
        f"| train.csv is the file the audit used | {yes(r['source_matches_audit'])} |",
        f"| split is deterministic (rebuilt twice, identical) | {yes(r['deterministic'])} |",
        f"| every id occurs exactly once | {yes(ic['every_id_exactly_once'])} |",
        f"| train / dev / test are disjoint | {yes(ic['disjoint'])} |",
        f"| all {cmp_['cells_compared']} audit counts reproduced | "
        f"{yes(not cmp_['mismatches'])} |",
        f"| exact-duplicate text groups crossing splits | **{dup['groups_crossing_splits']:,}** "
        f"(reported, not a failure) |",
        f"| cross-split groups with conflicting binary labels | "
        f"**{dup['labels_cross_split_groups']['groups_conflicting_binary_label']:,}** "
        f"(reported) |",
        "",
        "## 2. Ids",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| source rows | {ic['source_rows']:,} |",
        f"| unique ids in source | {ic['source_unique_ids']:,} |",
        f"| source ids occurring more than once | {ic['source_ids_occurring_more_than_once']:,} |",
        f"| rows with no valid split | {ic['rows_with_no_valid_split']:,} |",
    ]
    for s in ("train", "dev", "test"):
        L.append(f"| {s} rows / ids repeated within {s} | {ic['rows_assigned'][s]:,} / "
                 f"{ic['ids_occurring_more_than_once_within_split'][s]:,} |")
    L.append(f"| union of the three splits equals the source id set | "
             f"{ic['union_equals_source_ids']} |")
    for k, v in ic["pairwise_id_intersection"].items():
        L.append(f"| ids shared by {k.replace('_', ' and ')} | {v:,} |")

    L += ["", "## 3. Counts reproduced", "",
          f"Every split × population × class cell of `split_audit.csv` (strategy "
          f"{r['strategy']}) was recomputed: **{cmp_['cells_matching']:,} of "
          f"{cmp_['cells_compared']:,} match exactly**.", ""]
    if cmp_["mismatches"]:
        L += ["Mismatching cells:", "", "| split | population | class | now | audit |",
              "|---|---|---|---|---|"]
        L += [f"| {m['split']} | {m['population']} | {m['class']} | {m['count_now']} | "
              f"{m['count_audit']} |" for m in cmp_["mismatches"]]
        L.append("")
    L += ["Toxicity × gender state (the strata of Strategy C):", "",
          "| gender state | class | source | train | dev | test | dev+test share of source |",
          "|---|---|---|---|---|---|---|"]
    for row in r["state_table"]:
        share = (row["dev"] + row["test"]) / row["source"] if row["source"] else float("nan")
        L.append(f"| {row['gender_state']} | {row['toxic']} | {row['source']:,} | "
                 f"{row['train']:,} | {row['dev']:,} | {row['test']:,} | {share:.5f} |")
    tot = {k: sum(row[k] for row in r["state_table"]) for k in ("source", "train", "dev", "test")}
    L.append(f"| **total** | | {tot['source']:,} | {tot['train']:,} | {tot['dev']:,} | "
             f"{tot['test']:,} | {(tot['dev'] + tot['test']) / tot['source']:.5f} |")

    la, lx, lw = (dup["labels_all_groups"], dup["labels_cross_split_groups"],
                  dup["labels_within_split_groups"])
    L += ["", "## 4. Exact duplicate `comment_text` groups", "",
          f"Rule: {dup['matching_rule']}. A group is two or more rows with the identical "
          f"string.", "",
          "| quantity | value |", "|---|---|",
          f"| duplicate-text groups | {dup['groups']:,} |",
          f"| rows in those groups | {dup['rows_in_groups']:,} |",
          f"| largest group | {dup['largest_group_rows']:,} rows |",
          f"| groups entirely inside one split | {dup['groups_within_one_split']:,} |",
          f"| groups crossing at least two splits | {dup['groups_crossing_splits']:,} |",
          f"| groups present in all three splits | {dup['groups_in_all_three_splits']:,} |",
          "", "Group sizes:", "", "| copies per group | groups | rows |", "|---|---|---|"]
    L += [f"| {k} | {v['groups']:,} | {v['rows']:,} |"
          for k, v in dup["group_size_distribution"].items()]

    L += ["", "## 5. Duplicate groups crossing each pair of splits", "",
          "A group counts for a pair if it has at least one copy in each split of the pair. "
          "A group in all three splits counts for all three pairs. \"Conflicting across the "
          "pair\" means the copies in the two splits do not all share one binary label.", "",
          "| pair | groups crossing | rows on first side | rows on second side | "
          "identical label | conflicting label |", "|---|---|---|---|---|---|"]
    for (a, b) in PAIRS:
        p = dup["pairs"][f"{a}_{b}"]
        L.append(f"| {a} – {b} | {p['groups_crossing']:,} | {p[f'rows_in_{a}']:,} | "
                 f"{p[f'rows_in_{b}']:,} | "
                 f"{p['groups_identical_binary_label_across_the_pair']:,} | "
                 f"{p['groups_conflicting_binary_label_across_the_pair']:,} |")

    L += ["", "## 6. Do duplicate copies agree on the label?", "",
          "Binary label is `toxic = target >= 0.5`. The raw `target` is the annotator fraction, "
          "so copies can have different raw targets but the same binary label.", "",
          "| subset | groups | rows | identical binary label | conflicting binary label | "
          "rows in conflicting groups | identical raw target | all toxic | all non-toxic |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, d in (("all duplicate groups", la), ("crossing splits", lx),
                    ("within one split", lw)):
        L.append(f"| {name} | {d['groups']:,} | {d['rows']:,} | "
                 f"{d['groups_identical_binary_label']:,} | "
                 f"{d['groups_conflicting_binary_label']:,} | "
                 f"{d['rows_in_conflicting_groups']:,} | {d['groups_identical_raw_target']:,} | "
                 f"{d['groups_all_toxic']:,} | {d['groups_all_non_toxic']:,} |")

    L += ["", "## 7. Evaluation rows whose exact text also occurs in train", "",
          "| split | rows | share of split | toxic | label differs from a train copy | "
          "identity-annotated | male | female |", "|---|---|---|---|---|---|---|---|"]
    for s, e in dup["evaluation_exposure"].items():
        L.append(f"| {s} | {e['rows_with_text_in_train']:,} | {e['share_of_split']:.5f} | "
                 f"{e['toxic_rows_with_text_in_train']:,} | "
                 f"{e['rows_whose_label_differs_from_some_train_copy']:,} | "
                 f"{e['identity_annotated_rows_with_text_in_train']:,} | "
                 f"{e['male_rows_with_text_in_train']:,} | "
                 f"{e['female_rows_with_text_in_train']:,} |")

    L += ["", "## 8. Largest duplicate groups", "",
          "| text sha256 (16) | preview | rows | train | dev | test | toxic | target min | "
          "target max |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| `{t['text_sha256_16']}` | {t['preview']} | {t['rows']} | {t['train']} | "
          f"{t['dev']} | {t['test']} | {t['toxic_rows']} | {t['target_min']:.6g} | "
          f"{t['target_max']:.6g} |" for t in dup["largest_groups"]]

    L += ["", "## 9. Files", "",
          "- `split_final_check.json`: every number in this report, unrounded.",
          "- `cross_split_duplicate_groups.csv`: one row per group crossing splits (text "
          "identified by a 16-hex sha256 prefix; no comment text written), with per-split "
          "counts, toxic count, raw target range and the label-conflict flag.", "",
          "## 10. Not done", "",
          "- The split was not changed, regrouped or re-drawn around duplicates.",
          "- No row was removed.",
          "- Nothing was frozen. Freezing still needs `python -m civil_comments freeze "
          f"--strategy {r['strategy']}`.", ""]
    return "\n".join(L)
