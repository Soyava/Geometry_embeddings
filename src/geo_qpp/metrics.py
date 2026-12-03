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


def _validate_binary_and_probs(
    y_true: np.ndarray,
    p_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_raw = np.asarray(y_true)
    p = np.asarray(p_pred, dtype=np.float64)
    if y_raw.ndim != 1 or p.ndim != 1 or y_raw.shape[0] != p.shape[0]:
        raise ValueError(f"y_true {y_raw.shape} and p_pred {p.shape} must be 1D arrays of equal length")
    if y_raw.shape[0] == 0:
        raise ValueError("y_true and p_pred must be non-empty")
    if y_raw.dtype.kind not in ("i", "u", "b", "f"):
        raise ValueError(f"y_true must be numeric or boolean binary values, got dtype {y_raw.dtype}")
    if y_raw.dtype.kind == "f" and not np.all(np.isfinite(y_raw)):
        raise ValueError("y_true contains NaN or Inf values")
    if not np.all((y_raw == 0) | (y_raw == 1)):
        raise ValueError("y_true must contain only exact binary values 0 and 1")
    y = y_raw.astype(np.int64, copy=False)
    if not np.all(np.isfinite(p)):
        raise ValueError("p_pred contains NaN or Inf values")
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

    Equal predicted probabilities are broken deterministically by query_id without using labels.
    """
    if not (0.0 < target_coverage <= 1.0):
        raise ValueError(f"target_coverage must be in (0, 1], got {target_coverage}")
    y, p = _validate_binary_and_probs(y_true, p_pred)
    order = _sort_by_risk_and_id(p, query_ids)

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
    y, p = _validate_binary_and_probs(y_true, p_pred)
    order = _sort_by_risk_and_id(p, query_ids)

    n = y.shape[0]
    y_sorted = y[order]
    p_sorted = p[order]
    cum_errors = np.cumsum(y_sorted, dtype=np.float64)
    counts = np.arange(1, n + 1, dtype=np.int64)

    return pd.DataFrame(
        {
            "n_selected": counts,
            "coverage": counts / float(n),
            "risk": cum_errors / counts.astype(np.float64),
            "threshold_prob": p_sorted,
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
) -> dict[str, float | int]:
    """Compute all QPP evaluation metrics for one predictor on one collection (Sections 5.6-5.7)."""
    y, p = _validate_binary_and_probs(y_true, p_pred)
    if len(query_ids) != y.shape[0]:
        raise ValueError(f"len(query_ids)={len(query_ids)} != len(y_true)={y.shape[0]}")

    n_queries = int(y.shape[0])
    n_errors = int(np.sum(y))
    error_rate = float(n_errors / n_queries)

    if len(np.unique(y)) < 2:
        auroc = float("nan")
        ap = float("nan")
    else:
        auroc = float(roc_auc_score(y, p))
        ap = float(average_precision_score(y, p))

    brier = compute_brier_score(y, p)
    rc = compute_risk_at_coverage(y, p, query_ids, target_coverage=target_coverage)

    if ndcg_at_10 is not None:
        spearman_val = compute_spearman_neg_ndcg(p, ndcg_at_10)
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
) -> float:
    if metric == "auroc":
        return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, p))
    if metric == "ap":
        return float("nan") if len(np.unique(y)) < 2 else float(average_precision_score(y, p))
    if metric == "brier":
        return float(np.mean((p - y.astype(np.float64)) ** 2))
    if metric == "risk_at_coverage":
        return float(compute_risk_at_coverage(y, p, query_ids, target_coverage=target_coverage)["risk"])
    if metric == "spearman_neg_ndcg10":
        if ndcg is None:
            raise ValueError("ndcg_at_10 is required for metric='spearman_neg_ndcg10'")
        return compute_spearman_neg_ndcg(p, ndcg)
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
) -> dict[str, float | int]:
    """Compute paired bootstrap confidence interval for metric(p_a) - metric(p_b) (Section 5.7)."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1 (got {n_boot})")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    y, pa = _validate_binary_and_probs(y_true, p_a)
    _, pb = _validate_binary_and_probs(y_true, p_b)
    if len(query_ids) != y.shape[0]:
        raise ValueError(f"len(query_ids)={len(query_ids)} != len(y_true)={y.shape[0]}")

    ndcg_arr = None
    if ndcg_at_10 is not None:
        ndcg_arr = np.asarray(ndcg_at_10, dtype=np.float64)
        if ndcg_arr.shape != y.shape or not np.all(np.isfinite(ndcg_arr)):
            raise ValueError("ndcg_at_10 must be a finite 1D array matching y_true")

    qid_list = [str(qid) for qid in query_ids]
    val_a = _evaluate_single_metric(metric, y, pa, qid_list, target_coverage, ndcg_arr)
    val_b = _evaluate_single_metric(metric, y, pb, qid_list, target_coverage, ndcg_arr)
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
        qids_s = [qid_list[int(i)] for i in idx] if metric == "risk_at_coverage" else qid_list
        ndcg_s = ndcg_arr[idx] if ndcg_arr is not None else None

        ma = _evaluate_single_metric(metric, y_s, pa_s, qids_s, target_coverage, ndcg_s)
        mb = _evaluate_single_metric(metric, y_s, pb_s, qids_s, target_coverage, ndcg_s)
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
