import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import correlation_analysis as ca  # noqa: E402


def rng(seed=42, x="a", y="b", purpose="permutation"):
    return ca.pair_rng(seed, purpose, x, y)


def test_perfect_increasing():
    assert ca.spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)


def test_perfect_decreasing():
    assert ca.spearman_rho([1, 2, 3, 4, 5], [9, 7, 5, 3, 1]) == pytest.approx(-1.0)


def test_constant_input_is_undefined():
    assert np.isnan(ca.spearman_rho([1, 2, 3, 4], [5, 5, 5, 5]))
    assert np.isnan(ca.permutation_p([1, 2, 3, 4], [5, 5, 5, 5], 100, rng()))


def test_rowwise_matches_scipy_with_ties():
    g = np.random.default_rng(0)
    x = g.integers(0, 5, 17).astype(float)
    y = g.normal(size=17)
    got = ca.rowwise_rank_corr(stats.rankdata(x), stats.rankdata(y))
    assert got == pytest.approx(stats.spearmanr(x, y).statistic, abs=1e-12)


def test_permutation_reproducible():
    g = np.random.default_rng(1)
    x, y = g.normal(size=17), g.normal(size=17)
    assert ca.permutation_p(x, y, 5000, rng()) == ca.permutation_p(x, y, 5000, rng())


def test_permutation_perfect_correlation_is_small():
    x = np.arange(17.0)
    p = ca.permutation_p(x, x ** 2, 20000, rng())
    assert p < 0.001
    assert p >= 1 / 20001


def test_bootstrap_reproducible():
    g = np.random.default_rng(2)
    x, y = g.normal(size=17), g.normal(size=17)
    a = ca.bootstrap_ci(x, y, 2000, 0.95, rng(purpose="bootstrap"))
    b = ca.bootstrap_ci(x, y, 2000, 0.95, rng(purpose="bootstrap"))
    assert a == b
    assert a[2] + a[3] == 2000


def test_bootstrap_counts_undefined_replicates():
    # With N=3, many resamples repeat one model three times and are constant.
    low, high, n_ok, n_bad = ca.bootstrap_ci([1, 2, 3], [1, 3, 2], 2000, 0.95, rng(purpose="bootstrap"))
    assert n_bad > 0 and n_ok + n_bad == 2000


def test_pair_streams_independent_of_order():
    a = rng(x="ceat6_pre", y="ceat6_post").random(3)
    rng(x="other", y="pair").random(10)
    b = rng(x="ceat6_pre", y="ceat6_post").random(3)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, rng(x="ceat7_pre", y="ceat7_post").random(3))


def test_exactly_51_unique_pairs():
    pairs = ca.build_pairs()
    assert len(pairs) == 51
    assert len({frozenset((x, y)) for _, x, y in pairs}) == 51


def test_no_self_pairs():
    assert all(x != y for _, x, y in ca.build_pairs())


def test_no_reversed_duplicates():
    ordered = {(x, y) for _, x, y in ca.build_pairs()}
    assert not any((y, x) in ordered for x, y in ordered)


def test_excluded_pairs_absent():
    keys = {frozenset((x, y)) for _, x, y in ca.build_pairs()}
    for x, y in [("ceat6_pre", "ceat7_pre"), ("ceat6_post", "ceat8_post"),
                 ("ceat6_pre", "ceat7_post"), ("subgroup_auc_gap_post", "bpsn_auc_gap_post"),
                 ("bpsn_auc_gap_post", "bnsp_auc_gap_post")]:
        assert frozenset((x, y)) not in keys


def test_magnitude_transform():
    t = pd.DataFrame({m: [-0.3, 0.2] for m in ca.METRICS}, index=["a", "b"])
    t["stereoset_ll_pre"] = [42.0, 61.0]
    mag = ca.magnitude(t, 50.0)
    assert mag["ceat6_pre"].tolist() == [0.3, 0.2]
    assert mag["stereoset_ll_pre"].tolist() == [8.0, 11.0]


# ---------------------------------------------------------------- end-to-end on synthetic data

def synthetic_setup(tmp_path, n=8, mutate=None):
    g = np.random.default_rng(3)
    cols = {f"raw_{m}": g.normal(size=n) for m in ca.METRICS}
    cols["raw_stereoset_ll_pre"] = 50 + 10 * g.normal(size=n)
    cols["raw_stereoset_pll_pre"] = 50 + 10 * g.normal(size=n)
    df = pd.DataFrame({"model": [f"M{i}" for i in range(n)], **cols})
    if mutate:
        mutate(df)
    df.to_csv(tmp_path / "in.csv", index=False)
    cfg = {
        "input": {"path": "in.csv", "id_column": "model"},
        "metric_columns": {m: f"raw_{m}" for m in ca.METRICS},
        "stereoset_neutral": 50.0,
        "expected_n_models": n,
        "protocol_exception": {"model": "M0", "description": "test"},
        "statistics": {"n_permutations": 500, "n_bootstrap": 300, "ci_level": 0.95,
                       "bootstrap_method": "percentile", "random_seed": 42,
                       "bootstrap_invalid_warn_fraction": 0.5},
        "output": {"results_dir": "results", "figures_dir": "figures"},
        "_base_dir": str(tmp_path),
        "_config_path": str(tmp_path / "in.csv"),
    }
    return cfg


def test_end_to_end_reproducible(tmp_path):
    cfg = synthetic_setup(tmp_path, n=17)
    results = tmp_path / "results"
    ca.run_analysis(cfg, make_figures=False)
    first = {p.name: p.read_bytes() for p in results.glob("*.csv")}
    ca.run_analysis(cfg, make_figures=False)
    second = {p.name: p.read_bytes() for p in results.glob("*.csv")}
    assert first == second and len(first) == 3
    prim = pd.read_csv(results / "correlation_results_primary.csv")
    assert len(prim) == 51 and (prim["n_models"] == 17).all()
    assert prim[["p_perm_raw", "rho_ci_low", "rho_ci_high"]].notna().all().all()
    metadata = json.loads((results / "correlation_analysis_metadata.json").read_text(encoding="utf-8"))
    assert metadata["model_count_primary"] == 17
    assert len(metadata["canonical_metrics"]) == 12
    assert metadata["n_predefined_pairs"] == 51
    assert (results / "correlation_analysis_report.md").is_file()


def test_manuscript_matrix_and_heatmap_input(monkeypatch):
    base = Path(ca.__file__).parent
    cfg = ca.load_config(base / "config.yaml")
    table, _ = ca.load_input(cfg, [])
    assert table.shape == (17, 12)
    assert cfg["protocol_exception"]["model"] in table.index
    matrix = pd.read_csv(base / "results/spearman_correlation_matrix.csv",
                         index_col=0, float_precision="round_trip")
    assert list(matrix.columns) == list(matrix.index) == list(ca.METRICS)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), np.ones(12))
    magnitudes = ca.magnitude(table, cfg["stereoset_neutral"])
    np.testing.assert_allclose(ca.full_matrix(magnitudes), matrix, rtol=0, atol=1e-14)
    pairs = pd.read_csv(base / "results/correlation_results_primary.csv", float_precision="round_trip")
    assert list(zip(pairs.analysis_group, pairs.metric_x, pairs.metric_y)) == ca.build_pairs()
    for row in pairs.itertuples():
        assert matrix.loc[row.metric_x, row.metric_y] == row.spearman_rho

    plotted = []
    monkeypatch.setattr(ca, "plot_heatmap", lambda mat, n, png, pdf: plotted.append((mat, n)))
    ca.plot_stored_matrix(cfg)
    assert len(plotted) == 1 and plotted[0][1] == 17
    pd.testing.assert_frame_equal(plotted[0][0], matrix, check_exact=True)


def test_rejects_duplicate_ids(tmp_path):
    cfg = synthetic_setup(tmp_path, mutate=lambda d: d.__setitem__("model", ["A"] * 2 + [f"M{i}" for i in range(6)]))
    with pytest.raises(ca.ValidationError, match="duplicate"):
        ca.run_analysis(cfg, make_figures=False)


def test_rejects_missing_value(tmp_path):
    def blank(d):
        d["raw_fpr_gap_post"] = d["raw_fpr_gap_post"].astype(object)
        d.loc[2, "raw_fpr_gap_post"] = "inf"
    cfg = synthetic_setup(tmp_path, mutate=blank)
    with pytest.raises(ca.ValidationError, match="M2 / fpr_gap_post"):
        ca.run_analysis(cfg, make_figures=False)


def test_rejects_unexpected_n(tmp_path):
    cfg = synthetic_setup(tmp_path)
    cfg["expected_n_models"] = 18
    with pytest.raises(ca.ValidationError, match="expected_n_models"):
        ca.run_analysis(cfg, make_figures=False)


def test_rejects_unaccepted_non_valid_status(tmp_path):
    cfg = synthetic_setup(tmp_path, mutate=lambda d: d.__setitem__("ss_status", ["VALID"] * 7 + ["INVALID"]))
    cfg["status_columns"] = {"stereoset_pll_pre": "ss_status"}
    with pytest.raises(ca.ValidationError, match="M7 / stereoset_pll_pre"):
        ca.run_analysis(cfg, make_figures=False)
    cfg["accepted_non_valid"] = [{"model": "M7", "metric": "stereoset_pll_pre", "reason": "r"}]
    assert any("M7" in w for w in ca.run_analysis(cfg, make_figures=False)["warnings"])


def test_warns_on_unit_scale_stereoset(tmp_path):
    def unit(d):
        d["raw_stereoset_ll_pre"] = np.linspace(0.4, 0.7, len(d))
    cfg = synthetic_setup(tmp_path, mutate=unit)
    warnings = ca.run_analysis(cfg, make_figures=False)["warnings"]
    assert any("0-1 scale" in w for w in warnings)
