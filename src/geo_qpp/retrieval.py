"""Exact cosine retrieval over full corpus with self-exclusion and deterministic tie-breaking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalResult:
    """Top-K retrieval output per query."""

    query_ids: list[str]
    doc_ids: list[list[str]]
    scores: np.ndarray  # shape: (n_queries, top_k)
    doc_indices: np.ndarray  # shape: (n_queries, top_k), indices into corpus doc_embeddings


def _validate_unit_matrix(arr: np.ndarray, name: str, unit_norm_tol: float) -> None:
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    norms = np.linalg.norm(arr.astype(np.float64, copy=False), axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    if max_err > unit_norm_tol:
        raise ValueError(f"{name} vectors are not unit-normalized (max |norm - 1| = {max_err:.3e})")


def exact_cosine_search(
    query_embeddings: np.ndarray,
    query_ids: Sequence[str],
    doc_embeddings: np.ndarray,
    doc_ids: Sequence[str],
    top_k: int = 100,
    batch_size: int = 256,
    unit_norm_tol: float = 1e-3,
) -> RetrievalResult:
    """Perform exact cosine similarity search over normalized embeddings (Sections 3.4 & 5.2).

    - Excludes any corpus document whose doc_id equals query_id.
    - Breaks exact similarity ties deterministically by ascending doc_id string.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k})")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1 (got {batch_size})")

    q_arr = np.asarray(query_embeddings)
    d_arr = np.asarray(doc_embeddings)
    _validate_unit_matrix(q_arr, "query_embeddings", unit_norm_tol)
    _validate_unit_matrix(d_arr, "doc_embeddings", unit_norm_tol)

    if q_arr.shape[1] != d_arr.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: queries={q_arr.shape[1]}, docs={d_arr.shape[1]}"
        )

    q_id_list = [str(qid) for qid in query_ids]
    d_id_list = [str(did) for did in doc_ids]

    if len(q_id_list) != q_arr.shape[0]:
        raise ValueError(f"len(query_ids)={len(q_id_list)} != query_embeddings.shape[0]={q_arr.shape[0]}")
    if len(d_id_list) != d_arr.shape[0]:
        raise ValueError(f"len(doc_ids)={len(d_id_list)} != doc_embeddings.shape[0]={d_arr.shape[0]}")
    if len(set(q_id_list)) != len(q_id_list):
        raise ValueError("Duplicate query_ids detected in exact_cosine_search")
    if len(set(d_id_list)) != len(d_id_list):
        raise ValueError("Duplicate doc_ids detected in exact_cosine_search")

    doc_id_to_idx = {did: idx for idx, did in enumerate(d_id_list)}
    n_queries = len(q_id_list)
    n_docs = len(d_id_list)

    for qid in q_id_list:
        available = n_docs - (1 if qid in doc_id_to_idx else 0)
        if available < top_k:
            raise ValueError(
                f"Query {qid!r} has only {available} valid candidate documents after self-exclusion, "
                f"fewer than top_k={top_k}"
            )

    # Precompute unique lexicographical rank of each doc_id for O(1) deterministic tie-breaking.
    lex_order = sorted(range(n_docs), key=lambda idx: d_id_list[idx])
    lex_rank = np.empty(n_docs, dtype=np.int64)
    for rank_pos, orig_idx in enumerate(lex_order):
        lex_rank[orig_idx] = rank_pos

    compute_dtype = np.float64 if (q_arr.dtype == np.float64 and d_arr.dtype == np.float64) else np.float32
    q_mat = q_arr.astype(compute_dtype, copy=False)
    d_mat_t = d_arr.astype(compute_dtype, copy=False).T

    out_doc_indices = np.empty((n_queries, top_k), dtype=np.int64)
    out_scores = np.empty((n_queries, top_k), dtype=compute_dtype)
    out_doc_ids: list[list[str]] = []

    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        sim_block = q_mat[start:end] @ d_mat_t  # shape: (batch, n_docs)

        for local_i, global_i in enumerate(range(start, end)):
            qid = q_id_list[global_i]
            row_scores = sim_block[local_i]
            self_idx = doc_id_to_idx.get(qid)
            if self_idx is not None:
                row_scores = row_scores.copy()
                row_scores[self_idx] = -np.inf

            # Find exact k-th largest score threshold, then break boundary & interior ties by doc_id.
            kth_pos = n_docs - top_k
            threshold = np.partition(row_scores, kth_pos)[kth_pos]

            strict_idx = np.flatnonzero(row_scores > threshold)
            if strict_idx.size > 0:
                strict_order = np.lexsort((lex_rank[strict_idx], -row_scores[strict_idx]))
                strict_idx = strict_idx[strict_order]

            needed = top_k - strict_idx.size
            if needed > 0:
                tie_idx = np.flatnonzero(row_scores == threshold)
                tie_order = np.argsort(lex_rank[tie_idx])
                chosen_ties = tie_idx[tie_order[:needed]]
                selected = np.concatenate([strict_idx, chosen_ties])
            else:
                selected = strict_idx[:top_k]

            selected_scores = row_scores[selected]
            if not np.all(np.isfinite(selected_scores)):
                raise RuntimeError(f"Non-finite retrieved score encountered for query {qid!r}")

            out_doc_indices[global_i] = selected
            out_scores[global_i] = selected_scores
            selected_doc_ids = [d_id_list[int(idx)] for idx in selected]
            out_doc_ids.append(selected_doc_ids)

    return RetrievalResult(
        query_ids=q_id_list,
        doc_ids=out_doc_ids,
        scores=out_scores,
        doc_indices=out_doc_indices,
    )
