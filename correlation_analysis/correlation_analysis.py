"""Model-level Spearman correlations among bias and fairness metrics.

The primary analysis covers 51 specified metric pairs and a descriptive matrix.
Use --with-sensitivity to repeat the tests without the protocol-exception model
or --heatmap-only to plot the stored matrix.
"""
import argparse
import hashlib
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

ANALYSIS_VERSION = "1.0.0"

# Order follows the conceptual framework: pre-FT block, then post-FT block.
METRICS = {
    "ceat6_pre": {"stage": "pre", "signal": "embedding", "label": "CEAT-6 pre"},
    "ceat7_pre": {"stage": "pre", "signal": "embedding", "label": "CEAT-7 pre"},
    "ceat8_pre": {"stage": "pre", "signal": "embedding", "label": "CEAT-8 pre"},
    "stereoset_ll_pre": {"stage": "pre", "signal": "probability", "label": "StereoSet LL"},
    "stereoset_pll_pre": {"stage": "pre", "signal": "probability", "label": "StereoSet PLL"},
    "ceat6_post": {"stage": "post", "signal": "embedding", "label": "CEAT-6 post"},
    "ceat7_post": {"stage": "post", "signal": "embedding", "label": "CEAT-7 post"},
    "ceat8_post": {"stage": "post", "signal": "embedding", "label": "CEAT-8 post"},
    "subgroup_auc_gap_post": {"stage": "post", "signal": "probability", "label": "Subgroup AUC gap"},
    "bpsn_auc_gap_post": {"stage": "post", "signal": "probability", "label": "BPSN AUC gap"},
    "bnsp_auc_gap_post": {"stage": "post", "signal": "probability", "label": "BNSP AUC gap"},
    "fpr_gap_post": {"stage": "post", "signal": "output", "label": "FPR gap"},
}
STEREOSET_METRICS = ("stereoset_ll_pre", "stereoset_pll_pre")
SIGNAL_ORDER = ("embedding", "probability", "output")

EXPECTED_N_PAIRS = 51
EXPECTED_FAMILY_COUNTS = {"A": 3, "B": 3, "C": 3, "D": 1, "E": 3, "F": 3,
                          "G": 9, "H": 3, "I": 8, "J": 12, "K": 3}
FAMILY_NAMES = {
    "A": "same CEAT test across stage",
    "B": "pre CEAT vs StereoSet LL",
    "C": "pre CEAT vs StereoSet PLL",
    "D": "StereoSet LL vs PLL",
    "E": "post CEAT vs StereoSet LL",
    "F": "post CEAT vs StereoSet PLL",
    "G": "post CEAT vs post AUC gaps",
    "H": "post CEAT vs FPR gap",
    "I": "pre StereoSet vs post AUC/FPR gaps",
    "J": "pre CEAT vs post AUC/FPR gaps",
    "K": "post AUC gaps vs FPR gap",
}

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#d9d8d4"
MARK = "#2a78d6"
DIVERGING = LinearSegmentedColormap.from_list("rho", ["#2a78d6", "#f0efec", "#e34948"])


class ValidationError(Exception):
    pass


# ---------------------------------------------------------------- pairs

def build_pairs():
    """The 51 predefined (family, metric_x, metric_y) pairs, in family order."""
    ceat_pre = [f"ceat{d}_pre" for d in (6, 7, 8)]
    ceat_post = [f"ceat{d}_post" for d in (6, 7, 8)]
    ll, pll = STEREOSET_METRICS
    auc = ["subgroup_auc_gap_post", "bpsn_auc_gap_post", "bnsp_auc_gap_post"]
    fpr = "fpr_gap_post"
    families = {
        "A": list(zip(ceat_pre, ceat_post)),
        "B": [(c, ll) for c in ceat_pre],
        "C": [(c, pll) for c in ceat_pre],
        "D": [(ll, pll)],
        "E": [(c, ll) for c in ceat_post],
        "F": [(c, pll) for c in ceat_post],
        "G": [(c, a) for c in ceat_post for a in auc],
        "H": [(c, fpr) for c in ceat_post],
        "I": [(s, d) for s in (ll, pll) for d in auc + [fpr]],
        "J": [(c, d) for c in ceat_pre for d in auc + [fpr]],
        "K": [(a, fpr) for a in auc],
    }
    pairs, seen = [], set()
    for fam, members in families.items():
        if len(members) != EXPECTED_FAMILY_COUNTS[fam]:
            raise AssertionError(f"family {fam}: {len(members)} pairs, expected "
                                 f"{EXPECTED_FAMILY_COUNTS[fam]}")
        for x, y in members:
            if x == y:
                raise AssertionError(f"self-pair {x}")
            if x not in METRICS or y not in METRICS:
                raise AssertionError(f"unknown metric in pair {x}, {y}")
            key = frozenset((x, y))
            if key in seen:
                raise AssertionError(f"duplicate pair {x} <-> {y}")
            seen.add(key)
            pairs.append((fam, x, y))
    if len(pairs) != EXPECTED_N_PAIRS:
        raise AssertionError(f"{len(pairs)} unique pairs, expected {EXPECTED_N_PAIRS}")
    return pairs


def stage_relation(x, y):
    sx, sy = METRICS[x]["stage"], METRICS[y]["stage"]
    return f"within_{sx}" if sx == sy else "cross_stage"


def signal_relation(x, y):
    a, b = sorted((METRICS[x]["signal"], METRICS[y]["signal"]), key=SIGNAL_ORDER.index)
    return f"{a}_vs_{b}"


# ---------------------------------------------------------------- statistics

def spearman_rho(x, y):
    """Spearman's rho, or NaN when either vector is constant (rho is undefined)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def rowwise_rank_corr(rx, ry):
    """Pearson correlation of each row of rank arrays rx, ry: Spearman's rho per row.

    Rows where either side has zero variance give NaN.
    """
    cx = rx - rx.mean(axis=-1, keepdims=True)
    cy = ry - ry.mean(axis=-1, keepdims=True)
    den = np.sqrt((cx * cx).sum(axis=-1) * (cy * cy).sum(axis=-1))
    num = (cx * cy).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def pair_rng(seed, purpose, metric_x, metric_y):
    """Independent generator per (purpose, pair), so results do not depend on pair order."""
    digest = hashlib.sha256(f"{purpose}|{metric_x}|{metric_y}".encode()).digest()
    key = tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def permutation_p(x, y, n_permutations, rng):
    """Two-sided Monte Carlo permutation p-value for Spearman's rho, (1 + k) / (B + 1).

    Y is permuted across models with X fixed. Permuting Y's ranks equals ranking a
    permuted Y, so ranks are computed once. A relative tolerance keeps permutations
    whose |rho| equals the observed value up to rounding counted as "at least as extreme".
    """
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    observed = float(rowwise_rank_corr(rx, ry))
    if np.isnan(observed):
        return float("nan")
    perm = rng.permuted(np.tile(ry, (n_permutations, 1)), axis=1)
    rho_perm = rowwise_rank_corr(rx[None, :], perm)
    tol = 1e-12 * max(1.0, abs(observed))
    k = int(np.count_nonzero(np.abs(rho_perm) >= abs(observed) - tol))
    return (1 + k) / (n_permutations + 1)


def bootstrap_ci(x, y, n_bootstrap, ci_level, rng):
    """Percentile bootstrap CI for Spearman's rho, resampling models with replacement.

    Replicates with a constant resampled vector are undefined and dropped, never set
    to zero. Returns (low, high, n_valid, n_invalid).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = rng.integers(0, len(x), size=(n_bootstrap, len(x)))
    rho = rowwise_rank_corr(stats.rankdata(x[idx], axis=1), stats.rankdata(y[idx], axis=1))
    valid = rho[~np.isnan(rho)]
    n_invalid = n_bootstrap - valid.size
    if valid.size == 0:
        return float("nan"), float("nan"), 0, n_invalid
    alpha = (1 - ci_level) / 2
    low, high = np.percentile(valid, [100 * alpha, 100 * (1 - alpha)])
    return float(low), float(high), int(valid.size), int(n_invalid)


def direction_label(rho):
    if np.isnan(rho):
        return "undefined"
    return "positive" if rho > 0 else "negative" if rho < 0 else "zero"


# ---------------------------------------------------------------- input

def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(path)
    cfg["_base_dir"] = str(path.parent)
    return cfg


def load_input(cfg, log):
    """Validated raw metric table: one row per model, indexed by the original model name."""
    base = Path(cfg["_base_dir"])
    path = (base / cfg["input"]["path"]).resolve()
    id_col = cfg["input"]["id_column"]
    mapping = cfg["metric_columns"]
    if set(mapping) != set(METRICS):
        raise ValidationError(f"metric_columns must map exactly {list(METRICS)}; "
                              f"missing {sorted(set(METRICS) - set(mapping))}, "
                              f"unknown {sorted(set(mapping) - set(METRICS))}")

    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if id_col not in raw.columns:
        raise ValidationError(f"identifier column '{id_col}' not in {path}")
    needed = list(mapping.values()) + list(cfg.get("status_columns", {}).values())
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise ValidationError(f"columns missing from {path}: {missing}")

    ids = raw[id_col]
    if (ids.str.strip() == "").any():
        raise ValidationError(f"empty model identifier in rows {list(raw.index[ids.str.strip() == ''])}")
    dup = ids[ids.duplicated(keep=False)]
    if not dup.empty:
        raise ValidationError(f"duplicate model identifiers: {sorted(dup.unique())}")

    problems = []
    table = pd.DataFrame(index=pd.Index(ids, name="model"))
    for metric, col in mapping.items():
        values = pd.to_numeric(raw[col], errors="coerce").to_numpy(float)
        for model, text, v in zip(ids, raw[col], values):
            if not np.isfinite(v):
                problems.append(f"{model} / {metric} (column {col}): value {text!r} is not a finite number")
        table[metric] = values
    if problems:
        raise ValidationError("non-numeric, missing, NaN or Inf values (no imputation is done):\n  "
                              + "\n  ".join(problems))

    check_status(raw, cfg, log)

    expected = cfg["expected_n_models"]
    if len(table) != expected:
        raise ValidationError(f"{len(table)} models in input, expected_n_models is {expected}")
    exc = cfg["protocol_exception"]["model"]
    if exc not in table.index:
        raise ValidationError(f"protocol-exception model '{exc}' not found among {list(table.index)}")

    check_stereoset_scale(table, cfg["stereoset_neutral"], log)
    return table, path


def check_status(raw, cfg, log):
    id_col = cfg["input"]["id_column"]
    valid = cfg.get("valid_status", "VALID")
    accepted = {(a["model"], a["metric"]): a["reason"] for a in cfg.get("accepted_non_valid") or []}
    unaccepted, used = [], set()
    for metric, col in (cfg.get("status_columns") or {}).items():
        for model, status in zip(raw[id_col], raw[col]):
            if status == valid:
                continue
            if (model, metric) in accepted:
                used.add((model, metric))
                log.append(f"{model} / {metric}: status {status!r}; raw value used as configured. "
                           f"Reason: {accepted[(model, metric)]}")
            else:
                unaccepted.append(f"{model} / {metric}: status {status!r}")
    if unaccepted:
        raise ValidationError("values with non-VALID status (list them under accepted_non_valid "
                              "to use them):\n  " + "\n  ".join(unaccepted))
    for model, metric in sorted(set(accepted) - used):
        log.append(f"accepted_non_valid lists {model} / {metric}, but its status is {valid}")


def check_stereoset_scale(table, neutral, log):
    for m in STEREOSET_METRICS:
        lo, hi = table[m].min(), table[m].max()
        if neutral > 1 and hi <= 1:
            log.append(f"{m} lies in [{lo:.3f}, {hi:.3f}], which looks like a 0-1 scale, but "
                       f"stereoset_neutral is {neutral}. Values were not converted.")
        elif neutral <= 1 and hi > 1:
            log.append(f"{m} lies in [{lo:.3f}, {hi:.3f}], which looks like a 0-100 scale, but "
                       f"stereoset_neutral is {neutral}. Values were not converted.")
        if not (0 <= lo and hi <= (1 if neutral <= 1 else 100)):
            log.append(f"{m} has values outside the expected StereoSet range: [{lo}, {hi}]")


def magnitude(table, neutral):
    """|value| for CEAT CES and fairness gaps, |SS - neutral| for StereoSet. No rescaling."""
    out = pd.DataFrame(index=table.index)
    for m in METRICS:
        out[m] = (table[m] - neutral).abs() if m in STEREOSET_METRICS else table[m].abs()
    return out


def transformation_text(m, neutral):
    return f"|{m} - {neutral:g}|" if m in STEREOSET_METRICS else f"|{m}|"


def axis_label(m, neutral):
    label = METRICS[m]["label"]
    if m in STEREOSET_METRICS:
        return f"|{label} SS − {neutral:g}|"
    if m.startswith("ceat"):
        return f"|{label} CES|"
    return f"|{label}|"


# ---------------------------------------------------------------- analysis

def correlate_pairs(mag, pairs, st, log, label):
    rows = []
    for i, (fam, x, y) in enumerate(pairs, start=1):
        xv, yv = mag[x].to_numpy(), mag[y].to_numpy()
        rho = spearman_rho(xv, yv)
        p = permutation_p(xv, yv, st["n_permutations"],
                          pair_rng(st["random_seed"], "permutation", x, y))
        low, high, n_ok, n_bad = bootstrap_ci(xv, yv, st["n_bootstrap"], st["ci_level"],
                                              pair_rng(st["random_seed"], "bootstrap", x, y))
        if np.isnan(rho):
            log.append(f"[{label}] {x} <-> {y}: rho undefined (constant input)")
        if n_bad > st["bootstrap_invalid_warn_fraction"] * st["n_bootstrap"]:
            log.append(f"[{label}] {x} <-> {y}: {n_bad} of {st['n_bootstrap']} bootstrap "
                       f"replicates undefined")
        rows.append({
            "pair_id": i,
            "analysis_group": fam,
            "analysis_group_name": FAMILY_NAMES[fam],
            "metric_x": x,
            "metric_y": y,
            "stage_x": METRICS[x]["stage"],
            "stage_y": METRICS[y]["stage"],
            "signal_x": METRICS[x]["signal"],
            "signal_y": METRICS[y]["signal"],
            "stage_relation": stage_relation(x, y),
            "signal_relation": signal_relation(x, y),
            "n_models": len(xv),
            "spearman_rho": rho,
            "rho_ci_low": low,
            "rho_ci_high": high,
            "p_perm_raw": p,
            "n_permutations": st["n_permutations"],
            "n_bootstrap": st["n_bootstrap"],
            "bootstrap_valid_n": n_ok,
            "bootstrap_invalid_n": n_bad,
            "abs_rho": abs(rho),
            "direction_label": direction_label(rho),
        })
    return pd.DataFrame(rows)


def full_matrix(mag):
    names = list(METRICS)
    mat = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            mat.loc[a, b] = 1.0 if a == b else spearman_rho(mag[a], mag[b])
    return mat


def compare(primary, sens, n_primary, n_sens):
    keys = ["pair_id", "analysis_group", "metric_x", "metric_y"]
    merged = primary[keys + ["spearman_rho", "p_perm_raw"]].merge(
        sens[keys + ["spearman_rho", "p_perm_raw"]], on=keys, suffixes=("_p", "_s"), validate="1:1")
    return pd.DataFrame({
        **{k: merged[k] for k in keys},
        f"rho_primary_{n_primary}": merged["spearman_rho_p"],
        f"rho_without_roberta_large_{n_sens}": merged["spearman_rho_s"],
        "delta_rho": merged["spearman_rho_s"] - merged["spearman_rho_p"],
        "p_primary": merged["p_perm_raw_p"],
        "p_without_roberta_large": merged["p_perm_raw_s"],
    })


# ---------------------------------------------------------------- figures

def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


@plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42})
def plot_heatmap(mat, n, path_png, path_pdf):
    display_labels = {
        "ceat6_pre": r"CEAT-6$^{\mathrm{pre}}$",
        "ceat7_pre": r"CEAT-7$^{\mathrm{pre}}$",
        "ceat8_pre": r"CEAT-8$^{\mathrm{pre}}$",
        "stereoset_ll_pre": "SS(LL)",
        "stereoset_pll_pre": "SS(PLL)",
        "ceat6_post": r"CEAT-6$^{\mathrm{post}}$",
        "ceat7_post": r"CEAT-7$^{\mathrm{post}}$",
        "ceat8_post": r"CEAT-8$^{\mathrm{post}}$",
        "subgroup_auc_gap_post": r"$\Delta$Subgroup AUC",
        "bpsn_auc_gap_post": r"$\Delta$BPSN AUC",
        "bnsp_auc_gap_post": r"$\Delta$BNSP AUC",
        "fpr_gap_post": r"$\Delta$FPR",
    }
    if list(mat.index) != list(METRICS) or not mat.columns.equals(mat.index):
        raise ValidationError("Expected the 12 configured metrics in order on both axes.")
    labels = [display_labels[m] for m in mat.index]
    k = len(labels)
    n_pre = sum(METRICS[m]["stage"] == "pre" for m in mat.index)
    fig, ax = plt.subplots(figsize=(5.25, 4.95), facecolor="white")
    mesh = ax.pcolormesh(np.arange(k + 1) - 0.5, np.arange(k + 1) - 0.5,
                         mat.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{mat.iat[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color=INK)
    ax.set_xticks(range(k), labels, rotation=45, ha="right", rotation_mode="anchor",
                  fontsize=9, color=INK)
    ax.set_yticks(range(k), labels, fontsize=9, color=INK)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.axhline(n_pre - 0.5, color=INK, linewidth=1)
    ax.axvline(n_pre - 0.5, color=INK, linewidth=1)
    for centre, stage in [((n_pre - 1) / 2, "Before fine-tuning"),
                          ((n_pre + k - 1) / 2, "After fine-tuning")]:
        ax.text(centre, -0.75, stage, ha="center", va="bottom", fontsize=10, color=INK)
    cbar = fig.colorbar(mesh, cax=ax.inset_axes([1.025, 0, 0.035, 1]),
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.solids.set_rasterized(False)
    cbar.solids.set_edgecolor("face")
    cbar.solids.set_linewidth(0.8)
    cbar.set_label(r"Spearman's $\rho$", fontsize=9, color=INK)
    cbar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
    cbar.outline.set_visible(False)
    fig.savefig(path_png, dpi=450, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_stored_matrix(cfg):
    base = Path(cfg["_base_dir"])
    source = base / cfg["output"]["results_dir"] / "spearman_correlation_matrix.csv"
    matrix = pd.read_csv(source, index_col=0, float_precision="round_trip")
    figures = base / cfg["output"]["figures_dir"]
    figures.mkdir(parents=True, exist_ok=True)
    plot_heatmap(matrix, cfg["expected_n_models"], figures / "correlation_heatmap.png",
                 figures / "correlation_heatmap.pdf")


def fmt_p(p):
    return "n/a" if np.isnan(p) else f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def plot_scatter(mag, row, neutral, ci_level, path):
    x, y = row["metric_x"], row["metric_y"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    _style(ax)
    ax.scatter(mag[x], mag[y], s=36, color=MARK, edgecolor="white", linewidth=0.8, zorder=3)
    for model, xv, yv in zip(mag.index, mag[x], mag[y]):
        ax.annotate(model, (xv, yv), xytext=(4, 3), textcoords="offset points",
                    fontsize=6.5, color=INK_SECONDARY)
    ax.set_xlabel(axis_label(x, neutral), fontsize=9, color=INK)
    ax.set_ylabel(axis_label(y, neutral), fontsize=9, color=INK)
    fig.suptitle(f"{METRICS[x]['label']} vs {METRICS[y]['label']}", fontsize=10, color=INK)
    ax.set_title(f"Spearman ρ = {row['spearman_rho']:.3f}, "
                 f"{ci_level:.0%} bootstrap CI [{row['rho_ci_low']:.3f}, {row['rho_ci_high']:.3f}], "
                 f"raw permutation p = {fmt_p(row['p_perm_raw'])}, N = {row['n_models']}",
                 fontsize=8, color=INK_SECONDARY)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- report and metadata

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_versions():
    out = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scipy", "matplotlib", "PyYAML"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def md_table(df, cols, headers):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(c(r)) for c in cols) + " |")
    return lines


def write_report(path, ctx):
    cfg, st = ctx["cfg"], ctx["cfg"]["statistics"]
    neutral = cfg["stereoset_neutral"]
    prim = ctx["primary"]
    n = ctx["n_primary"]
    exc = cfg["protocol_exception"]
    f3 = lambda v: "n/a" if np.isnan(v) else f"{v:.3f}"
    md = [
        "# Correlation analysis report",
        "",
        f"Generated by `correlation_analysis.py` version {ANALYSIS_VERSION} on {ctx['timestamp']}.",
        "",
        "## 1. Input dataset",
        "",
        f"- File: `{ctx['input_rel']}`",
        f"- SHA256: `{ctx['input_sha256']}`",
        f"- Identifier column: `{cfg['input']['id_column']}`",
        "",
        "## 2. Models",
        "",
        f"Primary analysis (N = {n}): "
        + ", ".join(ctx["models"]) + ".",
        "",
        f"{exc['model']}: {' '.join(exc['description'].split())}",
        "",
        "## 3. Metric inventory",
        "",
        "| Canonical metric | Stage | Signal | Raw column |",
        "|---|---|---|---|",
    ]
    md += [f"| `{m}` | {v['stage']} | {v['signal']} | `{cfg['metric_columns'][m]}` |"
           for m, v in METRICS.items()]
    md += [
        "",
        "## 4. Magnitude transformations",
        "",
        "Every metric enters the analysis as a magnitude: the absolute value for CEAT CES "
        f"and for the fairness gaps, and the absolute distance from {neutral:g} for StereoSet "
        "SS. No z-scoring, min-max scaling or other rescaling is applied.",
        "",
    ]
    md += [f"- `{m}_mag = {transformation_text(m, neutral)}`" for m in METRICS]
    md += [
        "",
        "## 5. StereoSet neutral point",
        "",
        f"`stereoset_neutral = {neutral:g}` (SS on a 0-100 scale).",
        "",
        "## 6. Specified metric pairs",
        "",
        f"{EXPECTED_N_PAIRS} unique unordered metric pairs in 11 families (A-K), generated and "
        "checked by the script. The heatmap shows further pairs descriptively; they were not "
        "tested.",
        "",
        "## 7. Spearman methodology",
        "",
        "Spearman's rho (`scipy.stats.spearmanr`, average ranks for ties) across models, on the "
        "magnitude values. A pair whose input is constant is reported as undefined.",
        "",
        "## 8. Permutation settings",
        "",
        f"Two-sided Monte Carlo permutation test with {st['n_permutations']:,} permutations of "
        "metric Y across models, metric X fixed. p = (1 + k) / (B + 1), where k counts permutations "
        f"with |rho| at least the observed |rho|. Master seed {st['random_seed']}, with an "
        "independent stream per pair derived from the seed and the pair's metric names. The "
        f"smallest attainable p is {1 / (st['n_permutations'] + 1):.2g}.",
        "",
        "## 9. Bootstrap settings",
        "",
        f"{st['n_bootstrap']:,} model-level resamples with replacement, N models per replicate, X/Y "
        f"pairing kept. {st['ci_level']:.0%} percentile interval (linear interpolation). "
        "Replicates with a constant resampled vector are undefined and omitted; their count is "
        f"reported per pair. Master seed {st['random_seed']}, independent stream per pair.",
        "",
        "## 10. Statistical reporting",
        "",
        f"The {EXPECTED_N_PAIRS} primary correlations are reported with unadjusted two-sided "
        f"permutation p-values and {st['ci_level']:.0%} pointwise percentile bootstrap confidence intervals.",
        "",
        "[Additional analyses](../../additional_analyses/) include multiplicity adjustments "
        "and a sensitivity analysis excluding the protocol-exception model.",
        "",
        f"## 11. Primary results (N = {n})",
        "",
    ]
    md += md_table(
        prim,
        [lambda r: r["pair_id"], lambda r: r["analysis_group"], lambda r: f"`{r['metric_x']}`",
         lambda r: f"`{r['metric_y']}`", lambda r: r["n_models"], lambda r: f3(r["spearman_rho"]),
         lambda r: f"[{f3(r['rho_ci_low'])}, {f3(r['rho_ci_high'])}]", lambda r: fmt_p(r["p_perm_raw"]),
         lambda r: f"{r['bootstrap_valid_n']}/{r['n_bootstrap']}"],
        ["#", "Group", "Metric X", "Metric Y", "N", "rho", f"{st['ci_level']:.0%} CI", "p (raw)",
         "valid boot."])
    md += ["", "Groups: " + "; ".join(f"{k} = {v}" for k, v in FAMILY_NAMES.items()) + ".", ""]

    md += ["## 12. Warnings and validation", "", "Warnings:", ""]
    md += [f"- {w}" for w in ctx["warnings"]] or ["None."]
    notes = cfg.get("data_notes") or []
    if notes:
        md += ["", "Data notes:", ""] + [f"- {' '.join(n.split())}" for n in notes]
    md += ["", "Validation passed: unique model identifiers, all 12 metric columns present, "
           "all values numeric and finite, model count equals the configured expectation, "
           f"{EXPECTED_N_PAIRS} unique specified pairs.", ""]
    Path(path).write_text("\n".join(md), encoding="utf-8")


def write_sensitivity_report(path, comp, exc, n, n_s):
    f3 = lambda v: "n/a" if np.isnan(v) else f"{v:.3f}"
    d = comp["delta_rho"]
    rp, rs = comp.columns[4], comp.columns[5]
    sign_change = int((np.sign(comp[rp]) != np.sign(comp[rs])).sum())
    md = [
        f"# Additional sensitivity analysis: excluding {exc['model']} (N = {n_s})",
        "",
        f"{exc['model']}: {' '.join(exc['description'].split())}",
        "",
        f"The {EXPECTED_N_PAIRS} pairs were rerun without this model, with the same permutation and "
        f"bootstrap settings. delta_rho = rho(N = {n_s}) - rho(N = {n}).",
        "",
        f"- Mean |delta_rho|: {d.abs().mean():.3f}; median {d.abs().median():.3f}; "
        f"max {d.abs().max():.3f} (pair {int(comp.loc[d.abs().idxmax(), 'pair_id'])}).",
        f"- Pairs whose sign of rho differs between the two analyses: {sign_change}.",
        "",
    ]
    md += md_table(
        comp,
        [lambda r: r["pair_id"], lambda r: f"`{r['metric_x']}`", lambda r: f"`{r['metric_y']}`",
         lambda r: f3(r[rp]), lambda r: f3(r[rs]), lambda r: f"{r['delta_rho']:+.3f}",
         lambda r: fmt_p(r["p_primary"]), lambda r: fmt_p(r["p_without_roberta_large"])],
        ["#", "Metric X", "Metric Y", f"rho (N={n})", f"rho (N={n_s})", "delta_rho",
         f"p raw (N={n})", f"p raw (N={n_s})"])
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- driver

def run_analysis(cfg, make_figures=True, *, with_sensitivity=False):
    base = Path(cfg["_base_dir"])
    st = cfg["statistics"]
    if st["bootstrap_method"] != "percentile":
        raise ValidationError(f"bootstrap_method {st['bootstrap_method']!r} is not implemented")
    res_dir = base / cfg["output"]["results_dir"]
    fig_dir = base / cfg["output"]["figures_dir"]
    scatter_dir = fig_dir / "scatterplots"
    for d in (res_dir, fig_dir, scatter_dir):
        d.mkdir(parents=True, exist_ok=True)

    log = []
    pairs = build_pairs()
    table, input_path = load_input(cfg, log)
    neutral = cfg["stereoset_neutral"]
    mag = magnitude(table, neutral)
    exc = cfg["protocol_exception"]["model"]
    n_sensitivity = None

    out = {
        "magnitude": res_dir / "metric_matrix_magnitude.csv",
        "primary": res_dir / "correlation_results_primary.csv",
        "matrix": res_dir / "spearman_correlation_matrix.csv",
        "metadata": res_dir / "correlation_analysis_metadata.json",
        "report": res_dir / "correlation_analysis_report.md",
        "heatmap_png": fig_dir / "correlation_heatmap.png",
        "heatmap_pdf": fig_dir / "correlation_heatmap.pdf",
        "scatterplots": scatter_dir,
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        primary = correlate_pairs(mag, pairs, st, log, f"N={len(mag)}")
        if with_sensitivity:
            mag_sens = mag.drop(index=exc)
            n_sensitivity = len(mag_sens)
            sens = correlate_pairs(mag_sens, pairs, st, log, f"N={n_sensitivity}")
            comparison = compare(primary, sens, len(mag), n_sensitivity)
            extra = base / ".." / "additional_analyses" / "sensitivity_analysis"
            extra.mkdir(parents=True, exist_ok=True)
            out["sensitivity"] = extra / "correlation_results_sensitivity_excluding_roberta_large.csv"
            out["comparison"] = extra / "primary_vs_roberta_exclusion.csv"
            out["sensitivity_report"] = extra / "sensitivity_report.md"
            sens.to_csv(out["sensitivity"], index=False)
            comparison.to_csv(out["comparison"], index=False)
            write_sensitivity_report(out["sensitivity_report"], comparison,
                                     cfg["protocol_exception"], len(mag), n_sensitivity)
        matrix = full_matrix(mag)
    log += [f"runtime warning: {w.message}" for w in caught]

    mag.add_suffix("_mag").to_csv(out["magnitude"])
    primary.to_csv(out["primary"], index=False)
    matrix.to_csv(out["matrix"], index_label="metric")

    if make_figures:
        plot_heatmap(matrix, len(mag), out["heatmap_png"], out["heatmap_pdf"])
        for _, row in primary.iterrows():
            plot_scatter(mag, row, neutral, st["ci_level"],
                         scatter_dir / f"{row['metric_x']}__{row['metric_y']}.png")

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        input_rel = input_path.relative_to(base.parent).as_posix()
    except ValueError:
        input_rel = str(input_path)
    input_hash = sha256(input_path)
    metadata = {
        "analysis_version": ANALYSIS_VERSION,
        "timestamp_utc": timestamp,
        "config_file": Path(cfg["_config_path"]).name,
        "config_sha256": sha256(cfg["_config_path"]),
        "input_file": input_rel,
        "input_sha256": input_hash,
        "id_column": cfg["input"]["id_column"],
        "model_count_primary": len(mag),
        "model_count_sensitivity": n_sensitivity,
        "model_ids": list(mag.index),
        "canonical_metrics": {m: {**v, "raw_column": cfg["metric_columns"][m]} for m, v in METRICS.items()},
        "transformations": {f"{m}_mag": transformation_text(m, neutral) for m in METRICS},
        "stereoset_neutral": neutral,
        "accepted_non_valid": cfg.get("accepted_non_valid") or [],
        "data_notes": [" ".join(n.split()) for n in cfg.get("data_notes") or []],
        "primary_statistic": "Spearman rho (scipy.stats.spearmanr)",
        "n_predefined_pairs": len(pairs),
        "predefined_pairs": [{"pair_id": i, "analysis_group": f, "metric_x": x, "metric_y": y}
                             for i, (f, x, y) in enumerate(pairs, start=1)],
        "permutation": {"n_permutations": st["n_permutations"], "seed": st["random_seed"],
                        "sides": "two-sided (|rho|)", "p_formula": "(1 + k) / (B + 1)",
                        "rng": "numpy PCG64, SeedSequence(seed, spawn_key from SHA256 of pair)"},
        "bootstrap": {"n_bootstrap": st["n_bootstrap"], "ci_level": st["ci_level"],
                      "method": st["bootstrap_method"], "seed": st["random_seed"],
                      "percentile_interpolation": "linear"},
        "multiple_testing_correction": "none",
        "protocol_exception_model": exc,
        "protocol_exception_description": " ".join(cfg["protocol_exception"]["description"].split()),
        "software_versions": package_versions(),
        "warnings": log,
        "outputs": {k: v.relative_to(base).as_posix() for k, v in out.items()},
    }
    out["metadata"].write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(out["report"], {
        "cfg": cfg, "primary": primary, "n_primary": len(mag),
        "models": list(mag.index), "timestamp": timestamp,
        "input_rel": input_rel, "input_sha256": input_hash, "warnings": log,
    })
    return {"n_primary": len(mag), "n_sensitivity": n_sensitivity, "n_pairs": len(pairs),
            "outputs": out, "warnings": log, "base": base}


def print_summary(s, cfg):
    st = cfg["statistics"]
    exc = cfg["protocol_exception"]["model"]
    lines = [
        "Correlation analysis complete.",
        "",
        "Models:",
        f"  Primary: {s['n_primary']}",
        f"  Additional sensitivity without {exc}: {s['n_sensitivity']}"
        if s["n_sensitivity"] else "  Primary analysis only",
        "",
        f"Metrics:\n  {len(METRICS)}",
        "",
        f"Specified metric pairs:\n  {s['n_pairs']}",
        "",
        "Statistic:\n  Spearman rho",
        "",
        f"Permutation:\n  {st['n_permutations']:,} two-sided permutations",
        "",
        f"Bootstrap:\n  {st['n_bootstrap']:,} model-level resamples\n"
        f"  {st['ci_level']:.0%} percentile CI",
        "",
        "Multiple-testing adjustment:\n  None",
        "",
        "Outputs:",
    ]
    lines += [f"  {v.relative_to(s['base'])}" for v in s["outputs"].values()]
    lines += ["", "Warnings:"]
    lines += [f"  {w}" for w in s["warnings"]] or ["  None"]
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--heatmap-only", action="store_true", help="Plot the stored correlation matrix")
    mode.add_argument("--with-sensitivity", action="store_true",
                      help="Also repeat the tests without the protocol-exception model")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        if args.heatmap_only:
            plot_stored_matrix(cfg)
            return 0
        summary = run_analysis(cfg, with_sensitivity=args.with_sensitivity)
    except ValidationError as e:
        print(f"Validation failed:\n{e}", file=sys.stderr)
        return 1
    print_summary(summary, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
