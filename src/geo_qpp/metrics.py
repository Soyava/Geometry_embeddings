"""Target error labels, retrieval metrics, calibration, risk-coverage, and paired bootstrap."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def _validate_binary_and_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    name: str = "scores",
) -> tuple[np.ndarray, np.ndarray]:
    y_raw = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if y_raw.ndim != 1 or s.ndim != 1 or y_raw.shape[0] != s.shape[0]:
        raise ValueError(f"y_true {y_raw.shape} and {name} {s.shape} must be 1D arrays of equal length")
    if y_raw.shape[0] == 0:
        raise ValueError(f"y_true and {name} must be non-empty")
    if y_raw.dtype.kind not in ("i", "u", "b", "f"):
        raise ValueError(f"y_true must be numeric or boolean binary values, got dtype {y_raw.dtype}")
    if y_raw.dtype.kind == "f" and not np.all(np.isfinite(y_raw)):
        raise ValueError("y_true contains NaN or Inf values")
    if not np.all((y_raw == 0) | (y_raw == 1)):
        raise ValueError("y_true must contain only exact binary values 0 and 1")
    y = y_raw.astype(np.int64, copy=False)
    if not np.all(np.isfinite(s)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return y, s


def _validate_binary_and_probs(
    y_true: np.ndarray,
    p_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y, p = _validate_binary_and_scores(y_true, p_pred, name="p_pred")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_pred values must lie in [0, 1]")
    return y, p


def compute_error_label(
    retrieved_doc_ids: Sequence[str],
    relevant_docs: AbstractSet[str],
    cutoff: int = 10,
) -> int:
    """Compute binary search error Y(q) = I[R(q) intersect T_10(q) == empty] (Eq. 5.1)."""
    if cutoff < 1:
        raise ValueError(f"cutoff must be >= 1 (got {cutoff})")
    if not relevant_docs:
        raise ValueError("relevant_docs R(q) must be non-empty when computing error label")

    top_docs = list(retrieved_doc_ids[:cutoff])
    if len(set(top_docs)) != len(top_docs):
        raise ValueError("retrieved_doc_ids contain duplicate document IDs within top cutoff")

    return 1 if relevant_docs.isdisjoint(top_docs) else 0


def compute_ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    query_qrels: Mapping[str, float],
    query_id: str | None = None,
    k: int = 10,
) -> float:
    """Compute nDCG@k with linear gain r_i / log2(i + 1) per trec_eval ndcg_cut (Eq. 5.11)."""
    if k < 1:
        raise ValueError(f"k must be >= 1 (got {k})")

    top_docs = list(retrieved_doc_ids[:k])
    if len(set(top_docs)) != len(top_docs):
        raise ValueError("retrieved_doc_ids contain duplicate document IDs within top k")

    for doc_id, raw_score in query_qrels.items():
        score_val = float(raw_score)
        if not math.isfinite(score_val):
            raise ValueError(f"Non-finite relevance grade {raw_score!r} for doc_id {doc_id!r}")

    discounts = np.log2(np.arange(2, k + 2, dtype=np.float64))

    dcg = 0.0
    for idx, doc_id in enumerate(top_docs):
        if query_id is not None and doc_id == query_id:
            grade = 0.0
        else:
            grade = max(0.0, float(query_qrels.get(doc_id, 0.0)))
        dcg += grade / float(discounts[idx])

    pos_grades = sorted(
        (
            float(score)
            for doc_id, score in query_qrels.items()
            if (query_id is None or doc_id != query_id) and float(score) > 0.0
        ),
        reverse=True,
    )[:k]
    if not pos_grades:
        raise ValueError("Cannot compute nDCG@k when query has no positive relevant documents")

    idcg = sum(grade / float(discounts[idx]) for idx, grade in enumerate(pos_grades))
    return float(dcg / idcg)


def compute_brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Compute Brier score BS = (1/N) sum (p_i - Y_i)^2 (Eq. 5.9)."""
    y, p = _validate_binary_and_probs(y_true, p_pred)
    return float(np.mean((p - y.astype(np.float64)) ** 2))


def _sort_by_risk_and_id(
    p_pred: np.ndarray,
    query_ids: Sequence[str],
) -> np.ndarray:
    if len(query_ids) != p_pred.shape[0]:
        raise ValueError(f"len(query_ids)={len(query_ids)} != len(p_pred)={p_pred.shape[0]}")
    order = sorted(range(p_pred.shape[0]), key=lambda i: (float(p_pred[i]), str(query_ids[i])))
    return np.asarray(order, dtype=np.int64)


def compute_risk_at_coverage(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    query_ids: Sequence[str],
    target_coverage: float = 0.9,
) -> dict[str, float | int]:
    """Compute selective risk at coverage ceil(target_coverage * N) / N (Eq. 5.10, p. 33).

    Accepts probabilities or unbounded real-valued risk scores (lower = less risky).
    Equal risk scores are broken deterministically by query_id without using labels.
    """
    if not (0.0 < target_coverage <= 1.0):
        raise ValueError(f"target_coverage must be in (0, 1], got {target_coverage}")
    y, scores = _validate_binary_and_scores(y_true, p_pred, name="p_pred")
    order = _sort_by_risk_and_id(scores, query_ids)

    n = y.shape[0]
    m = min(n, math.ceil(Decimal(str(target_coverage)) * Decimal(n)))
    selected = order[:m]

    return {
        "target_coverage": float(target_coverage),
        "actual_coverage": float(m / n),
        "n_selected": int(m),
        "risk": float(np.mean(y[selected])),
    }


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    query_ids: Sequence[str],
) -> pd.DataFrame:
    """Compute risk-coverage curve across all prefixes m = 1..N in deterministic risk order."""
    y, scores = _validate_binary_and_scores(y_true, p_pred, name="p_pred")
    order = _sort_by_risk_and_id(scores, query_ids)

    n = y.shape[0]
    y_sorted = y[order]
    s_sorted = scores[order]
    cum_errors = np.cumsum(y_sorted, dtype=np.float64)
    counts = np.arange(1, n + 1, dtype=np.int64)

    return pd.DataFrame(
        {
            "n_selected": counts,
            "coverage": counts / float(n),
            "risk": cum_errors / counts.astype(np.float64),
            "threshold_prob": s_sorted,
            "query_id": [str(query_ids[int(i)]) for i in order],
        }
    )


def compute_reliability_bins(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute calibration reliability diagram statistics over fixed equal-width bins (Section 5.6)."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1 (got {n_bins})")
    y, p = _validate_binary_and_probs(y_true, p_pred)

    edges = np.arange(n_bins + 1, dtype=np.float64) / float(n_bins)
    rows: list[dict[str, float | int]] = []
    for bin_idx in range(n_bins):
        lo = float(edges[bin_idx])
        hi = float(edges[bin_idx + 1])
        if bin_idx < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        count = int(np.sum(mask))
        rows.append(
            {
                "bin_index": bin_idx,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "mean_pred_prob": float(np.mean(p[mask])) if count > 0 else float("nan"),
                "observed_error_rate": float(np.mean(y[mask])) if count > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compute_spearman_neg_ndcg(
    p_pred: np.ndarray,
    ndcg_at_10: np.ndarray,
) -> float:
    """Compute Spearman rank correlation between predicted risk p(q) and -nDCG@10 (Sections 5.6-5.7)."""
    p = np.asarray(p_pred, dtype=np.float64)
    ndcg = np.asarray(ndcg_at_10, dtype=np.float64)
    if p.ndim != 1 or ndcg.ndim != 1 or p.shape[0] != ndcg.shape[0]:
        raise ValueError("p_pred and ndcg_at_10 must be 1D arrays of equal length")
    if p.shape[0] == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(ndcg))):
        raise ValueError("p_pred and ndcg_at_10 must be non-empty finite arrays")
    if p.shape[0] < 2 or float(np.ptp(p)) == 0.0 or float(np.ptp(ndcg)) == 0.0:
        return float("nan")
    stat = spearmanr(p, -ndcg).statistic
    return float(stat) if stat is not None else float("nan")


def compute_qpp_summary(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    query_ids: Sequence[str],
    ndcg_at_10: np.ndarray | None = None,
    target_coverage: float = 0.9,
    risk_scores: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute all QPP evaluation metrics for one predictor on one collection (Sections 5.6-5.7).

    When `risk_scores` is provided (e.g., raw uncalibrated PDQPP risk score per Section 5.4),
    ranking metrics (AUROC, AP, selective risk@coverage, Spearman) use `risk_scores`, while
    Brier score strictly uses calibrated probabilities `p_pred` in [0, 1].
    """
    y, p = _validate_binary_and_probs(y_true, p_pred)
    if risk_scores is None:
        r = p
    else:
        _, r = _validate_binary_and_scores(y, risk_scores, name="risk_scores")
    if len(query_ids) != y.shape[0]:
        raise ValueError(f"len(query_ids)={len(query_ids)} != len(y_true)={y.shape[0]}")

    n_queries = int(y.shape[0])
    n_errors = int(np.sum(y))
    error_rate = float(n_errors / n_queries)

    if len(np.unique(y)) < 2:
        auroc = float("nan")
        ap = float("nan")
    else:
        auroc = float(roc_auc_score(y, r))
        ap = float(average_precision_score(y, r))

    brier = compute_brier_score(y, p)
    rc = compute_risk_at_coverage(y, r, query_ids, target_coverage=target_coverage)

    if ndcg_at_10 is not None:
        spearman_val = compute_spearman_neg_ndcg(r, ndcg_at_10)
    else:
        spearman_val = float("nan")

    return {
        "n_queries": n_queries,
        "n_errors": n_errors,
        "error_rate": error_rate,
        "auroc": auroc,
        "ap": ap,
        "brier": brier,
        "risk_at_coverage": float(rc["risk"]),
        "actual_coverage": float(rc["actual_coverage"]),
        "spearman_neg_ndcg10": spearman_val,
    }


def _evaluate_single_metric(
    metric: str,
    y: np.ndarray,
    p: np.ndarray,
    query_ids: Sequence[str],
    target_coverage: float,
    ndcg: np.ndarray | None,
    risk_scores: np.ndarray | None = None,
) -> float:
    r = p if risk_scores is None else risk_scores
    if metric == "auroc":
        return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, r))
    if metric == "ap":
        return float("nan") if len(np.unique(y)) < 2 else float(average_precision_score(y, r))
    if metric == "brier":
        return float(np.mean((p - y.astype(np.float64)) ** 2))
    if metric == "risk_at_coverage":
        return float(compute_risk_at_coverage(y, r, query_ids, target_coverage=target_coverage)["risk"])
    if metric == "spearman_neg_ndcg10":
        if ndcg is None:
            raise ValueError("ndcg_at_10 is required for metric='spearman_neg_ndcg10'")
        return compute_spearman_neg_ndcg(r, ndcg)
    raise ValueError(
        f"Unsupported metric {metric!r}; expected one of "
        "['auroc', 'ap', 'brier', 'risk_at_coverage', 'spearman_neg_ndcg10']"
    )


def paired_bootstrap_diff(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    query_ids: Sequence[str],
    metric: str = "auroc",
    n_boot: int = 10000,
    seed: int = 42,
    ci: float = 0.95,
    target_coverage: float = 0.9,
    ndcg_at_10: np.ndarray | None = None,
    risk_scores_a: np.ndarray | None = None,
    risk_scores_b: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute paired bootstrap confidence interval for metric(a) - metric(b) (Section 5.7)."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1 (got {n_boot})")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    y, pa = _validate_binary_and_probs(y_true, p_a)
    _, pb = _validate_binary_and_probs(y_true, p_b)
    ra = pa if risk_scores_a is None else _validate_binary_and_scores(y, risk_scores_a, "risk_scores_a")[1]
    rb = pb if risk_scores_b is None else _validate_binary_and_scores(y, risk_scores_b, "risk_scores_b")[1]
    if len(query_ids) != y.shape[0]:
        raise ValueError(f"len(query_ids)={len(query_ids)} != len(y_true)={y.shape[0]}")

    ndcg_arr = None
    if ndcg_at_10 is not None:
        ndcg_arr = np.asarray(ndcg_at_10, dtype=np.float64)
        if ndcg_arr.shape != y.shape or not np.all(np.isfinite(ndcg_arr)):
            raise ValueError("ndcg_at_10 must be a finite 1D array matching y_true")

    qid_list = [str(qid) for qid in query_ids]
    val_a = _evaluate_single_metric(metric, y, pa, qid_list, target_coverage, ndcg_arr, ra)
    val_b = _evaluate_single_metric(metric, y, pb, qid_list, target_coverage, ndcg_arr, rb)
    point_diff = float(val_a - val_b)

    rng = np.random.default_rng(seed)
    n = y.shape[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    n_valid = 0

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_s = y[idx]
        pa_s = pa[idx]
        pb_s = pb[idx]
        ra_s = ra[idx]
        rb_s = rb[idx]
        qids_s = [qid_list[int(i)] for i in idx] if metric == "risk_at_coverage" else qid_list
        ndcg_s = ndcg_arr[idx] if ndcg_arr is not None else None

        ma = _evaluate_single_metric(metric, y_s, pa_s, qids_s, target_coverage, ndcg_s, ra_s)
        mb = _evaluate_single_metric(metric, y_s, pb_s, qids_s, target_coverage, ndcg_s, rb_s)
        if math.isfinite(ma) and math.isfinite(mb):
            diffs[n_valid] = ma - mb
            n_valid += 1

    valid = diffs[:n_valid]
    if n_valid == 0:
        return {
            "point_diff": point_diff,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "boot_mean": float("nan"),
            "boot_std": float("nan"),
            "n_valid_boot": 0,
        }

    alpha = 1.0 - ci
    ci_low, ci_high = np.percentile(valid, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "point_diff": point_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "boot_mean": float(np.mean(valid)),
        "boot_std": float(np.std(valid, ddof=1)) if n_valid > 1 else 0.0,
        "n_valid_boot": int(n_valid),
    }


def paired_bootstrap_suite(
    y_true: np.ndarray,
    predictions_by_model: Mapping[str, tuple[np.ndarray, np.ndarray]],
    query_ids: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    metrics: Sequence[str] = ("auroc", "ap", "brier", "risk_at_coverage", "spearman_neg_ndcg10"),
    n_boot: int = 10000,
    seed: int = 42,
    ci: float = 0.95,
    target_coverage: float = 0.9,
    ndcg_at_10: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute paired bootstrap CIs across multiple (model_a, model_b) pairs and metrics using shared draws.

    `predictions_by_model` maps model_name -> (risk_scores, calibrated_probs).
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1 (got {n_boot})")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    if not pairs:
        raise ValueError("pairs must be non-empty")

    unique_models: list[str] = []
    for a, b in pairs:
        if a not in predictions_by_model or b not in predictions_by_model:
            raise ValueError(f"Unknown model in pair ({a!r}, {b!r})")
        for m in (a, b):
            if m not in unique_models:
                unique_models.append(m)

    first_risk, first_prob = predictions_by_model[unique_models[0]]
    y, _ = _validate_binary_and_probs(y_true, first_prob)
    n = y.shape[0]
    if len(query_ids) != n:
        raise ValueError(f"len(query_ids)={len(query_ids)} != len(y_true)={n}")

    validated: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model_name in unique_models:
        r_raw, p_raw = predictions_by_model[model_name]
        _, p_arr = _validate_binary_and_probs(y, p_raw)
        _, r_arr = _validate_binary_and_scores(y, r_raw, name=f"{model_name}.risk_scores")
        validated[model_name] = (r_arr, p_arr)

    ndcg_arr: np.ndarray | None = None
    if ndcg_at_10 is not None:
        ndcg_arr = np.asarray(ndcg_at_10, dtype=np.float64)
        if ndcg_arr.shape != (n,) or not np.all(np.isfinite(ndcg_arr)):
            raise ValueError("ndcg_at_10 must be a finite 1D array matching y_true")

    qid_list = [str(qid) for qid in query_ids]
    lex_order = sorted(range(n), key=lambda i: qid_list[i])
    qid_lex_rank = np.empty(n, dtype=np.int64)
    for pos, orig_idx in enumerate(lex_order):
        qid_lex_rank[orig_idx] = pos

    m_sel = min(n, math.ceil(Decimal(str(target_coverage)) * Decimal(n)))

    # Point estimates on full dataset
    point_vals: dict[tuple[str, str], float] = {}
    for model_name in unique_models:
        r_arr, p_arr = validated[model_name]
        for metric in metrics:
            point_vals[(model_name, metric)] = _evaluate_single_metric(
                metric, y, p_arr, qid_list, target_coverage, ndcg_arr, r_arr
            )

    # Pre-allocate metric matrix per (model, metric)
    boot_scores: dict[tuple[str, str], np.ndarray] = {
        (model_name, metric): np.full(n_boot, np.nan, dtype=np.float64)
        for model_name in unique_models
        for metric in metrics
    }

    rng = np.random.default_rng(seed)
    y_float = y.astype(np.float64)
    need_auroc = "auroc" in metrics
    need_ap = "ap" in metrics
    need_brier = "brier" in metrics
    need_rc = "risk_at_coverage" in metrics
    need_spearman = "spearman_neg_ndcg10" in metrics

    if need_spearman and ndcg_arr is None:
        raise ValueError("ndcg_at_10 is required when 'spearman_neg_ndcg10' is in metrics")

    for b_idx in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_s = y[idx]
        y_s_f = y_float[idx]
        has_both_classes = int(np.sum(y_s)) not in (0, n)
        lex_s = qid_lex_rank[idx] if need_rc else None
        neg_ndcg_s = -ndcg_arr[idx] if (need_spearman and ndcg_arr is not None) else None
        ndcg_nonconst = bool(neg_ndcg_s is not None and float(np.ptp(neg_ndcg_s)) > 0.0)

        for model_name in unique_models:
            r_arr, p_arr = validated[model_name]
            r_s = r_arr[idx]
            p_s = p_arr[idx]

            if need_brier:
                boot_scores[(model_name, "brier")][b_idx] = float(np.mean((p_s - y_s_f) ** 2))
            if need_auroc and has_both_classes:
                boot_scores[(model_name, "auroc")][b_idx] = float(roc_auc_score(y_s, r_s))
            if need_ap and has_both_classes:
                boot_scores[(model_name, "ap")][b_idx] = float(average_precision_score(y_s, r_s))
            if need_rc and lex_s is not None:
                order = np.lexsort((lex_s, r_s))
                boot_scores[(model_name, "risk_at_coverage")][b_idx] = float(np.mean(y_s[order[:m_sel]]))
            if need_spearman and neg_ndcg_s is not None and ndcg_nonconst and float(np.ptp(r_s)) > 0.0:
                stat = spearmanr(r_s, neg_ndcg_s).statistic
                if stat is not None and math.isfinite(float(stat)):
                    boot_scores[(model_name, "spearman_neg_ndcg10")][b_idx] = float(stat)

    alpha = 1.0 - ci
    rows: list[dict[str, object]] = []
    for model_a, model_b in pairs:
        for metric in metrics:
            p_diff = float(point_vals[(model_a, metric)] - point_vals[(model_b, metric)])
            diff_arr = boot_scores[(model_a, metric)] - boot_scores[(model_b, metric)]
            valid = diff_arr[np.isfinite(diff_arr)]
            n_valid = int(valid.shape[0])
            if n_valid == 0:
                ci_low = ci_high = boot_mean = boot_std = float("nan")
            else:
                ci_low, ci_high = np.percentile(valid, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
                boot_mean = float(np.mean(valid))
                boot_std = float(np.std(valid, ddof=1)) if n_valid > 1 else 0.0
            rows.append(
                {
                    "comparison": f"{model_a} - {model_b}",
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "point_diff": p_diff,
                    "ci_low": float(ci_low),
                    "ci_high": float(ci_high),
                    "boot_mean": boot_mean,
                    "boot_std": boot_std,
                    "n_valid_boot": n_valid,
                }
            )
    return pd.DataFrame(rows)
