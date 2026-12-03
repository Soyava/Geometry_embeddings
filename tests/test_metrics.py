"""Tests for error labels, linear nDCG@10, Brier score, risk-coverage, calibration, and bootstrap."""

from __future__ import annotations

import math

import numpy as np
import pytest

from geo_qpp.metrics import (
    compute_brier_score,
    compute_error_label,
    compute_ndcg_at_k,
    compute_qpp_summary,
    compute_reliability_bins,
    compute_risk_at_coverage,
    compute_risk_coverage_curve,
    compute_spearman_neg_ndcg,
    paired_bootstrap_diff,
)


def test_error_label_rank_10_vs_rank_11_boundary() -> None:
    retrieved = [f"d{i}" for i in range(1, 16)]
    assert compute_error_label(retrieved, {"d1"}, cutoff=10) == 0
    assert compute_error_label(retrieved, {"d10"}, cutoff=10) == 0
    assert compute_error_label(retrieved, {"d11"}, cutoff=10) == 1
    assert compute_error_label(retrieved, {"d99"}, cutoff=10) == 1

    with pytest.raises(ValueError, match="non-empty"):
        compute_error_label(retrieved, set(), cutoff=10)

    with pytest.raises(ValueError, match="duplicate"):
        compute_error_label(["d1", "d1", "d2"], {"d2"}, cutoff=3)


def test_ndcg_at_10_uses_linear_gain_and_excludes_self() -> None:
    # Graded relevance (like NFCorpus): d_a=2, d_b=1, d_self=2 (must be ignored for query_id='d_self').
    qrels = {"d_a": 2.0, "d_b": 1.0, "d_zero": 0.0, "d_self": 2.0}
    retrieved = ["d_b", "d_zero", "d_a", "d_other"]

    # Manual linear DCG (Eq. 5.11):
    # rank 1: 1 / log2(2) = 1.0
    # rank 2: 0 / log2(3) = 0.0
    # rank 3: 2 / log2(4) = 2 / 2 = 1.0
    # Ideal (excluding d_self): [2, 1] -> 2/log2(2) + 1/log2(3) = 2 + 1/log2(3)
    expected_dcg = 1.0 / math.log2(2) + 2.0 / math.log2(4)
    expected_idcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_linear = expected_dcg / expected_idcg

    # Contrast with exponential gain (2^r - 1) to guarantee linear gain is implemented.
    exp_dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(4)
    exp_idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert abs(expected_linear - (exp_dcg / exp_idcg)) > 0.03

    val = compute_ndcg_at_k(retrieved, qrels, query_id="d_self", k=10)
    assert val == pytest.approx(expected_linear, abs=1e-14)

    assert compute_ndcg_at_k(["d_a", "d_b"], qrels, query_id="d_self", k=10) == pytest.approx(1.0, abs=1e-14)
    assert compute_ndcg_at_k(["d_other"], qrels, query_id="d_self", k=10) == pytest.approx(0.0, abs=1e-14)

    with pytest.raises(ValueError, match="no positive relevant"):
        compute_ndcg_at_k(["d_other"], {"d_self": 1.0}, query_id="d_self", k=10)


def test_brier_score_exact_and_validation() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.8, 0.2, 0.4, 0.1])
    expected = float(np.mean([(0.8 - 1) ** 2, 0.2**2, (0.4 - 1) ** 2, 0.1**2]))
    assert compute_brier_score(y, p) == pytest.approx(expected, abs=1e-15)

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_brier_score(y, np.array([1.2, 0.2, 0.4, 0.1]))


def test_risk_at_coverage_ceiling_and_label_free_tie_breaking() -> None:
    # N = 11 -> ceil(0.9 * 11) = ceil(9.9) = 10 -> actual coverage 10/11.
    qids = [f"q_{i:02d}" for i in range(11)]
    # All equal predicted probabilities: tie-break must pick q_00 .. q_09 regardless of input order!
    p = np.full(11, 0.5)
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])  # only q_10 is an error

    res_orig = compute_risk_at_coverage(y, p, qids, target_coverage=0.9)
    assert res_orig["n_selected"] == 10
    assert res_orig["actual_coverage"] == pytest.approx(10 / 11, abs=1e-15)
    assert res_orig["risk"] == pytest.approx(0.0, abs=1e-15)

    # Reverse input order: must still exclude q_10 and return identical risk = 0.0.
    res_rev = compute_risk_at_coverage(y[::-1], p[::-1], qids[::-1], target_coverage=0.9)
    assert res_rev == res_orig

    curve = compute_risk_coverage_curve(y[::-1], p[::-1], qids[::-1])
    assert list(curve["query_id"]) == qids
    assert curve.iloc[9]["risk"] == pytest.approx(0.0, abs=1e-15)
    assert curve.iloc[10]["risk"] == pytest.approx(1 / 11, abs=1e-15)


def test_reliability_bins_boundaries_and_empty_bins() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.05, 0.95, 1.0])
    bins = compute_reliability_bins(y, p, n_bins=10)

    assert len(bins) == 10
    assert int(bins["count"].sum()) == 4
    assert int(bins.iloc[0]["count"]) == 2
    assert bins.iloc[0]["observed_error_rate"] == pytest.approx(0.0)
    assert int(bins.iloc[9]["count"]) == 2
    assert bins.iloc[9]["observed_error_rate"] == pytest.approx(1.0)
    assert int(bins.iloc[4]["count"]) == 0
    assert math.isnan(float(bins.iloc[4]["mean_pred_prob"]))


def test_qpp_summary_edge_cases_single_class_and_b0_constant() -> None:
    qids = ["q1", "q2", "q3", "q4"]
    ndcg = np.array([0.9, 0.7, 0.2, 0.0])

    # Single class y_true -> AUROC and AP undefined (NaN).
    summary_single = compute_qpp_summary(np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.3, 0.4]), qids, ndcg)
    assert math.isnan(float(summary_single["auroc"]))
    assert math.isnan(float(summary_single["ap"]))

    # Constant predictor B0 -> Spearman undefined (NaN), AUROC == 0.5.
    y = np.array([0, 0, 1, 1])
    p_const = np.full(4, 0.5)
    summary_b0 = compute_qpp_summary(y, p_const, qids, ndcg)
    assert summary_b0["auroc"] == pytest.approx(0.5)
    assert math.isnan(float(summary_b0["spearman_neg_ndcg10"]))
    assert math.isnan(compute_spearman_neg_ndcg(p_const, ndcg))

    # Perfect risk predictor -> AUROC = 1, AP = 1, Spearman(p, -nDCG) = 1.
    p_perf = np.array([0.1, 0.2, 0.8, 0.9])
    summary_perf = compute_qpp_summary(y, p_perf, qids, ndcg)
    assert summary_perf["auroc"] == pytest.approx(1.0)
    assert summary_perf["ap"] == pytest.approx(1.0)
    assert summary_perf["spearman_neg_ndcg10"] == pytest.approx(1.0)


def test_paired_bootstrap_diff_reproducibility_and_direction() -> None:
    rng = np.random.default_rng(7)
    n = 120
    qids = [f"q{i}" for i in range(n)]
    y = np.array([0] * 60 + [1] * 60)
    p_good = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.12, size=n), 0.0, 1.0)
    p_weak = np.clip(0.45 + 0.1 * y + rng.normal(0.0, 0.2, size=n), 0.0, 1.0)
    ndcg = np.clip(0.8 - 0.7 * y + rng.normal(0.0, 0.05, size=n), 0.0, 1.0)

    # Identical predictors -> exact zero diff and zero CI.
    same = paired_bootstrap_diff(y, p_good, p_good, qids, metric="auroc", n_boot=300, seed=42)
    assert same["point_diff"] == pytest.approx(0.0)
    assert same["ci_low"] == pytest.approx(0.0)
    assert same["ci_high"] == pytest.approx(0.0)

    # Better predictor strictly outperforms weaker predictor on AUROC and Brier (lower is better).
    auroc_diff_1 = paired_bootstrap_diff(y, p_good, p_weak, qids, metric="auroc", n_boot=500, seed=42)
    auroc_diff_2 = paired_bootstrap_diff(y, p_good, p_weak, qids, metric="auroc", n_boot=500, seed=42)
    assert auroc_diff_1 == auroc_diff_2
    assert auroc_diff_1["point_diff"] > 0.2
    assert auroc_diff_1["ci_low"] > 0.0

    brier_diff = paired_bootstrap_diff(y, p_good, p_weak, qids, metric="brier", n_boot=500, seed=42)
    assert brier_diff["point_diff"] < 0.0
    assert brier_diff["ci_high"] < 0.0

    spearman_diff = paired_bootstrap_diff(
        y, p_good, p_weak, qids, metric="spearman_neg_ndcg10", n_boot=300, seed=42, ndcg_at_10=ndcg
    )
    assert spearman_diff["point_diff"] > 0.0
    assert spearman_diff["ci_low"] > 0.0

    ap_diff = paired_bootstrap_diff(y, p_good, p_weak, qids, metric="ap", n_boot=300, seed=42)
    assert ap_diff["point_diff"] > 0.0
    assert ap_diff["ci_low"] > 0.0

    rc_diff = paired_bootstrap_diff(
        y, p_good, p_weak, qids, metric="risk_at_coverage", n_boot=300, seed=42, target_coverage=0.9
    )
    assert rc_diff["n_valid_boot"] == 300
    assert rc_diff["point_diff"] <= 0.0

    # Degenerate bootstrap: single-class labels -> 0 valid AUROC draws without crashing.
    degen = paired_bootstrap_diff(
        np.zeros(6, dtype=int),
        np.linspace(0.1, 0.6, 6),
        np.linspace(0.2, 0.7, 6),
        [f"q{i}" for i in range(6)],
        metric="auroc",
        n_boot=100,
        seed=42,
    )
    assert degen["n_valid_boot"] == 0
    assert math.isnan(float(degen["ci_low"]))


def test_audit_regression_guards_and_boundary_precision() -> None:
    # BUG 1 regression: NaN / fractional floats / swapped (p_pred, y_true) must raise ValueError.
    with pytest.raises(ValueError, match="NaN or Inf"):
        compute_brier_score(np.array([np.nan, 1.0]), np.array([0.2, 0.8]))
    with pytest.raises(ValueError, match="exact binary"):
        compute_brier_score(np.array([0.5, 1.5]), np.array([0.2, 0.8]))
    with pytest.raises(ValueError, match="exact binary"):
        compute_qpp_summary(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]), ["q1", "q2", "q3", "q4"])

    # BUG 2 regression: NaN / Inf relevance scores in qrels must raise ValueError in nDCG.
    with pytest.raises(ValueError, match="Non-finite relevance grade"):
        compute_ndcg_at_k(["d1", "d2"], {"d1": float("nan"), "d2": 1.0}, k=10)
    with pytest.raises(ValueError, match="Non-finite relevance grade"):
        compute_ndcg_at_k(["d1", "d2"], {"d1": float("inf"), "d2": 1.0}, k=10)

    # WARN 2 regression: exact decimal boundary values 0.0, 0.1, ..., 1.0 land in expected bins.
    p_grid = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    bins = compute_reliability_bins(np.zeros(11, dtype=int), p_grid, n_bins=10)
    assert bins["count"].tolist() == [1, 1, 1, 1, 1, 1, 1, 1, 1, 2]

    # WARN 5 regression: exact decimal coverage ceil(0.14 * 100) == 14 (no IEEE-754 overshoot).
    rc = compute_risk_at_coverage(
        np.zeros(100, dtype=int),
        np.linspace(0.0, 1.0, 100),
        [f"q{i:03d}" for i in range(100)],
        target_coverage=0.14,
    )
    assert rc["n_selected"] == 14

    # Single-query summary with ndcg_at_10 returns NaN for Spearman consistently without raising.
    single = compute_qpp_summary(np.array([1]), np.array([0.7]), ["q1"], ndcg_at_10=np.array([0.0]))
    assert math.isnan(float(single["spearman_neg_ndcg10"]))
    assert math.isnan(float(single["auroc"]))

