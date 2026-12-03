"""Projection-Displacement-Based QPP (PDQPP; Datta et al., ACM TOIS 2025, Ref [9])."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from geo_qpp.retrieval import RetrievalResult


def compute_pdqpp_score(
    query_embedding: np.ndarray,
    top_doc_embeddings: np.ndarray,
    top_scores: np.ndarray,
    k1: int = 5,
    k2: int = 50,
    k3: int = 50,
    denom_eps: float = 1e-12,
    unit_norm_tol: float = 1e-3,
) -> float:
    """Compute PDQPP quality score matching Datta et al. (2025) Eqs. (4)-(6) and PDQPP.py.

    Higher returned PDQPP value corresponds to lower projection displacement (higher predicted
    retrieval quality / lower error risk). Risk direction and probability calibration are learned
    strictly on source collections in `PDQPPTransferPredictor`.
    """
    if k1 < 1:
        raise ValueError(f"k1 (pivots) must be >= 1 (got {k1})")
    if k2 < 2:
        raise ValueError(f"k2 (score std cutoff) must be >= 2 (got {k2})")
    if k3 < 1:
        raise ValueError(f"k3 (top docs cutoff) must be >= 1 (got {k3})")
    if denom_eps <= 0.0:
        raise ValueError(f"denom_eps must be > 0 (got {denom_eps})")

    q = np.asarray(query_embedding, dtype=np.float64)
    d = np.asarray(top_doc_embeddings, dtype=np.float64)
    s = np.asarray(top_scores, dtype=np.float64)

    if q.ndim != 1 or d.ndim != 2 or s.ndim != 1:
        raise ValueError(
            f"Expected shapes q:(m,), d:(N_top, m), s:(N_top,), got {q.shape}, {d.shape}, {s.shape}"
        )
    if d.shape[1] != q.shape[0] or d.shape[0] != s.shape[0]:
        raise ValueError(
            f"Dimension mismatch: q={q.shape}, d={d.shape}, s={s.shape}"
        )
    needed = max(k1, k2, k3)
    if d.shape[0] < needed:
        raise ValueError(f"Expected at least {needed} retrieved docs/scores, got {d.shape[0]}")

    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(d[:needed])) and np.all(np.isfinite(s[:needed]))):
        raise ValueError("PDQPP inputs contain NaN or Inf values")

    q_norm = float(np.linalg.norm(q))
    d_norms = np.linalg.norm(d[:needed], axis=1)
    if abs(q_norm - 1.0) > unit_norm_tol or float(np.max(np.abs(d_norms - 1.0))) > unit_norm_tol:
        raise ValueError("PDQPP requires L2-normalized query and document embeddings")

    # General projection inner product for arbitrary non-zero vectors (exact for unit norms too):
    # q_v . d_v = ((q . v) / ||v||^2) * ((d . v) / ||v||^2) * ||v||^2 = (q . v)(d . v) / ||v||^2.
    pivots = d[:k1]  # (k1, m)
    targets = d[:k3]  # (k3, m)
    pivot_norm_sq = np.sum(pivots * pivots, axis=1, keepdims=True)  # (k1, 1)

    orig_scores = q @ targets.T  # (k3,)
    if float(np.max(np.abs(orig_scores - s[:k3]))) > 1e-4:
        raise ValueError("top_scores[:k3] do not match dot products q @ top_doc_embeddings[:k3].T")

    q_dot_v = pivots @ q  # (k1,)
    v_dot_d = pivots @ targets.T  # (k1, k3)
    proj_scores = (q_dot_v[:, None] * v_dot_d) / pivot_norm_sq  # (k1, k3)

    displacements = orig_scores[None, :] - proj_scores  # (k1, k3)
    pdd_per_pivot = np.std(displacements, axis=1, ddof=0)  # Eq. (5) & PDQPP.py np.std
    mean_pdd = float(np.mean(pdd_per_pivot))

    den = float(np.std(s[:k2], ddof=1))  # PDQPP.py pandas .std() (ddof=1)
    if mean_pdd <= 1e-15 and den <= denom_eps:
        return 0.0
    return float(-mean_pdd / max(den, denom_eps))


def pdqpp_column_name(k1: int, k2: int, k3: int) -> str:
    """Canonical feature column name for a PDQPP (k1, k2, k3) configuration."""
    return f"pdqpp_k1_{k1}_k2_{k2}_k3_{k3}"


def build_pdqpp_grid_table(
    query_ids: Sequence[str],
    query_embeddings: np.ndarray,
    retrieval: RetrievalResult,
    doc_embeddings: np.ndarray,
    collection_name: str,
    encoder_name: str,
    k1: int = 5,
    k2_grid: Sequence[int] = (5, 10, 50, 100),
    k3_grid: Sequence[int] = (5, 10, 50, 100),
    denom_eps: float = 1e-12,
) -> pd.DataFrame:
    """Precompute PDQPP scores over the full (k2, k3) grid strictly without accessing qrels."""
    q_ids_list = [str(qid) for qid in query_ids]
    if q_ids_list != retrieval.query_ids:
        raise ValueError("query_ids order must match retrieval.query_ids")

    q_emb = np.asarray(query_embeddings, dtype=np.float64)
    d_emb = np.asarray(doc_embeddings, dtype=np.float64)
    if q_emb.shape[0] != len(q_ids_list):
        raise ValueError(f"query_embeddings rows {q_emb.shape[0]} != len(query_ids) {len(q_ids_list)}")

    max_k2 = max(int(v) for v in k2_grid)
    max_k3 = max(int(v) for v in k3_grid)
    needed = max(int(k1), max_k2, max_k3)
    if retrieval.scores.shape[1] < needed or retrieval.doc_indices.shape[1] < needed:
        raise ValueError(f"Retrieval depth {retrieval.scores.shape[1]} < required PDQPP depth {needed}")

    rows: list[dict[str, object]] = []
    for i, qid in enumerate(q_ids_list):
        q_vec = q_emb[i]
        top_idx = retrieval.doc_indices[i, :needed]
        top_docs = d_emb[top_idx]
        top_scores = retrieval.scores[i, :needed].astype(np.float64, copy=False)

        # Compute pivot projections once for max_k3, then slice cleanly for every (k2, k3).
        pivots = top_docs[:k1]
        targets_max = top_docs[:max_k3]
        pivot_norm_sq = np.sum(pivots * pivots, axis=1, keepdims=True)
        orig_max = q_vec @ targets_max.T
        q_dot_v = pivots @ q_vec
        v_dot_d_max = pivots @ targets_max.T
        disp_max = orig_max[None, :] - (q_dot_v[:, None] * v_dot_d_max) / pivot_norm_sq

        mean_pdd_by_k3 = {
            int(k3): float(np.mean(np.std(disp_max[:, : int(k3)], axis=1, ddof=0)))
            for k3 in k3_grid
        }
        den_by_k2 = {
            int(k2): float(np.std(top_scores[: int(k2)], ddof=1))
            for k2 in k2_grid
        }

        row: dict[str, object] = {
            "collection": collection_name,
            "encoder": encoder_name,
            "query_id": qid,
        }
        for k2 in k2_grid:
            k2_i = int(k2)
            den = den_by_k2[k2_i]
            for k3 in k3_grid:
                k3_i = int(k3)
                mean_pdd = mean_pdd_by_k3[k3_i]
                if mean_pdd <= 1e-15 and den <= denom_eps:
                    val = 0.0
                else:
                    val = float(-mean_pdd / max(den, denom_eps))
                row[pdqpp_column_name(k1, k2_i, k3_i)] = val
        rows.append(row)

    return pd.DataFrame(rows)
