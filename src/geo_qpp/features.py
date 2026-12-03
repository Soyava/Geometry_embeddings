"""Retrieval score statistics, control lengths, coherence, and local geometry (Section 5.3)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from geo_qpp.retrieval import RetrievalResult

SCORE_FEATURE_NAMES: tuple[str, ...] = (
    "s1",
    "gap_1_2",
    "gap_1_10",
    "mean_top10",
    "std_top10",
    "slope_top50",
    "p90_minus_p10_top50",
)

CONTROL_FEATURE_NAMES: tuple[str, ...] = (
    "query_token_len",
    "mean_doc_token_len_top50",
)

COHERENCE_FEATURE_NAMES: tuple[str, ...] = ("coherence",)

EXTRA_GEOMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "pairwise_sim_var",
    "erank_norm",
    "pc1_share",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "B1_max_score": ("s1",),
    "B1_gap_1_2": ("gap_1_2",),
    "B2": SCORE_FEATURE_NAMES + CONTROL_FEATURE_NAMES,
    "B3": SCORE_FEATURE_NAMES + CONTROL_FEATURE_NAMES + COHERENCE_FEATURE_NAMES,
    "B4": (
        SCORE_FEATURE_NAMES
        + CONTROL_FEATURE_NAMES
        + COHERENCE_FEATURE_NAMES
        + EXTRA_GEOMETRY_FEATURE_NAMES
    ),
    "GEOM_ONLY": COHERENCE_FEATURE_NAMES + EXTRA_GEOMETRY_FEATURE_NAMES,
}


def compute_score_features(
    scores: np.ndarray,
    k: int = 50,
    monotonic_tol: float = 1e-6,
) -> dict[str, float]:
    """Compute baseline retrieval score statistics on the top-K scores (Section 5.3).

    Features:
      - s1, s1 - s2, s1 - s10
      - mean and sample standard deviation (ddof=1) of top-10 scores
      - OLS linear slope of score on rank position i = 1..K
      - P90 - P10 difference (linear interpolation) on top-K scores
    """
    if k < 10:
        raise ValueError(f"k must be >= 10 (got {k})")

    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape {arr.shape}")
    if arr.shape[0] < k:
        raise ValueError(f"Expected at least {k} scores, got {arr.shape[0]}")

    top = arr[:k]
    if not np.all(np.isfinite(top)):
        raise ValueError("Top-K scores contain NaN or Inf values")
    if np.any(np.diff(top) > monotonic_tol):
        raise ValueError("Top-K scores must be sorted in non-increasing order")

    top10 = top[:10]
    ranks = np.arange(1, k + 1, dtype=np.float64)
    ranks_centered = ranks - np.mean(ranks)
    scores_centered = top - np.mean(top)
    slope = float(np.dot(ranks_centered, scores_centered) / np.dot(ranks_centered, ranks_centered))

    p90, p10 = np.percentile(top, [90.0, 10.0], method="linear")

    return {
        "s1": float(top[0]),
        "gap_1_2": float(top[0] - top[1]),
        "gap_1_10": float(top[0] - top[9]),
        "mean_top10": float(np.mean(top10)),
        "std_top10": float(np.std(top10, ddof=1)),
        "slope_top50": slope,
        "p90_minus_p10_top50": float(p90 - p10),
    }


def compute_local_geometry(
    doc_embeddings: np.ndarray,
    k: int = 50,
    zero_cov_tol: float = 1e-13,
    unit_norm_tol: float = 1e-3,
) -> dict[str, float]:
    """Compute coherence C(q), pairwise variance V(q), normalized erank e_r(q), and PC1 share h(q).

    Implements Equations (5.3)-(5.6) and diagnostic quantities for Equation (5.7) in float64.
    By Section 5.3 convention, when covariance is completely zero (tr(S) <= zero_cov_tol),
    both normalized effective rank e_r(q) and first PC share h(q) are set to 0.0.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2 for local geometry (got {k})")
    if zero_cov_tol < 0.0:
        raise ValueError(f"zero_cov_tol must be >= 0 (got {zero_cov_tol})")

    arr = np.asarray(doc_embeddings, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"doc_embeddings must be 2D, got shape {arr.shape}")
    if arr.shape[0] < k or arr.shape[1] < 1:
        raise ValueError(f"doc_embeddings shape {arr.shape} is insufficient for k={k}")

    z = arr[:k]
    if not np.all(np.isfinite(z)):
        raise ValueError("doc_embeddings contain NaN or Inf values")

    norms = np.linalg.norm(z, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > unit_norm_tol:
        raise ValueError(
            f"doc_embeddings must be L2-normalized (max |norm - 1| = {max_norm_err:.3e})"
        )

    m = z.shape[1]

    # Pairwise off-diagonal similarities a_ij = z_i^T z_j for i < j (Eqs. 5.3, 5.4).
    gram = z @ z.T
    iu = np.triu_indices(k, k=1)
    pairwise = gram[iu]
    coherence = float(np.mean(pairwise))
    pairwise_sim_var = float(np.mean((pairwise - coherence) ** 2))

    # Mean vector mu and sample covariance matrix S = 1/(K-1) X_c^T X_c (Eq. 5.5).
    mu = np.mean(z, axis=0)
    mean_norm_sq = float(np.dot(mu, mu))
    centered = z - mu

    # Eigenvalues of S computed via SVD of centered matrix for non-negativity and precision.
    max_rank = min(m, k - 1)
    svdvals = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = (svdvals[:max_rank] ** 2) / float(k - 1)
    cov_trace = float(np.sum(eigenvalues))

    if cov_trace <= zero_cov_tol:
        erank = 0.0
        erank_norm = 0.0
        pc1_share = 0.0
    else:
        positive = eigenvalues[eigenvalues > 1e-15 * cov_trace]
        u = positive / float(np.sum(positive))
        pc1_share = float(min(1.0, u[0]))
        entropy = float(-np.sum(u * np.log(u)))
        erank = float(np.exp(entropy))
        erank_norm = float(min(1.0, erank / float(max_rank)))

    return {
        "coherence": coherence,
        "pairwise_sim_var": pairwise_sim_var,
        "erank": erank,
        "erank_norm": erank_norm,
        "pc1_share": pc1_share,
        "mean_norm_sq": mean_norm_sq,
        "cov_trace": cov_trace,
    }


def verify_geometry_identities(
    geom: Mapping[str, float],
    k: int = 50,
    atol: float = 1e-6,
) -> bool:
    """Check Equation (5.7): C(q) = (K ||mu||^2 - 1)/(K - 1) and tr(S) = 1 - C(q)."""
    if k < 2:
        raise ValueError(f"k must be >= 2 (got {k})")
    expected_coherence = (k * float(geom["mean_norm_sq"]) - 1.0) / float(k - 1)
    expected_trace = 1.0 - float(geom["coherence"])
    c_ok = abs(float(geom["coherence"]) - expected_coherence) <= atol
    tr_ok = abs(float(geom["cov_trace"]) - expected_trace) <= atol
    return bool(c_ok and tr_ok)


def build_feature_table(
    retrieval: RetrievalResult,
    doc_embeddings: np.ndarray,
    query_token_lens: np.ndarray,
    doc_token_lens: np.ndarray,
    collection_name: str,
    encoder_name: str,
    k: int = 50,
    zero_cov_tol: float = 1e-13,
) -> pd.DataFrame:
    """Build per-query feature table strictly from retrieval outputs without using qrels."""
    n_queries = len(retrieval.query_ids)
    q_lens = np.asarray(query_token_lens, dtype=np.float64)
    d_lens = np.asarray(doc_token_lens, dtype=np.float64)
    d_emb = np.asarray(doc_embeddings)

    if q_lens.shape != (n_queries,):
        raise ValueError(f"query_token_lens shape {q_lens.shape} != ({n_queries},)")
    if d_lens.shape != (d_emb.shape[0],):
        raise ValueError(f"doc_token_lens shape {d_lens.shape} != ({d_emb.shape[0]},)")
    if retrieval.scores.shape[1] < k or retrieval.doc_indices.shape[1] < k:
        raise ValueError(f"RetrievalResult depth {retrieval.scores.shape[1]} < k={k}")

    rows: list[dict[str, object]] = []
    for i, query_id in enumerate(retrieval.query_ids):
        top_idx = retrieval.doc_indices[i, :k]
        score_feats = compute_score_features(retrieval.scores[i, :k], k=k)
        geom_feats = compute_local_geometry(d_emb[top_idx], k=k, zero_cov_tol=zero_cov_tol)

        row: dict[str, object] = {
            "collection": collection_name,
            "encoder": encoder_name,
            "query_id": query_id,
            **score_feats,
            "query_token_len": float(q_lens[i]),
            "mean_doc_token_len_top50": float(np.mean(d_lens[top_idx])),
            **geom_feats,
        }
        rows.append(row)

    return pd.DataFrame(rows)
