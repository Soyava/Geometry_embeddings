"""Artifact persistence and reproducibility helpers (Section 5.7)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from geo_qpp.data import CollectionData, filter_evaluatable_queries
from geo_qpp.metrics import compute_error_label, compute_ndcg_at_k
from geo_qpp.retrieval import RetrievalResult


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def save_embeddings_npz(
    path: str | Path,
    ids: Sequence[str],
    embeddings: np.ndarray,
    token_lengths: np.ndarray,
) -> None:
    """Persist IDs, L2-normalized float32 embeddings, and pre-truncation token counts."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    id_arr = np.asarray([str(x) for x in ids], dtype=np.str_)
    emb_arr = np.asarray(embeddings, dtype=np.float32)
    len_arr = np.asarray(token_lengths, dtype=np.int32)
    if emb_arr.ndim != 2 or id_arr.shape[0] != emb_arr.shape[0] or len_arr.shape[0] != emb_arr.shape[0]:
        raise ValueError(
            f"Mismatched shapes: ids={id_arr.shape}, embeddings={emb_arr.shape}, token_lengths={len_arr.shape}"
        )
    np.savez(out_path, ids=id_arr, embeddings=emb_arr, token_lengths=len_arr)


def load_embeddings_npz(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load persisted IDs, embeddings, and pre-truncation token lengths."""
    with np.load(Path(path), allow_pickle=False) as data:
        ids = [str(x) for x in data["ids"].tolist()]
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        token_lengths = np.asarray(data["token_lengths"], dtype=np.int32)
    return ids, embeddings, token_lengths


def save_retrieval_artifacts(
    npz_path: str | Path,
    parquet_path: str | Path,
    retrieval: RetrievalResult,
) -> None:
    """Save RetrievalResult to compact .npz and human-inspectable long-form .parquet."""
    npz_out = Path(npz_path)
    pq_out = Path(parquet_path)
    npz_out.parent.mkdir(parents=True, exist_ok=True)
    pq_out.parent.mkdir(parents=True, exist_ok=True)

    q_arr = np.asarray(retrieval.query_ids, dtype=np.str_)
    d_arr = np.asarray(retrieval.doc_ids, dtype=np.str_)
    scores_arr = np.asarray(retrieval.scores)
    idx_arr = np.asarray(retrieval.doc_indices, dtype=np.int64)

    np.savez(npz_out, query_ids=q_arr, doc_ids=d_arr, scores=scores_arr, doc_indices=idx_arr)

    n_queries, top_k = scores_arr.shape
    long_df = pd.DataFrame(
        {
            "query_id": np.repeat(q_arr, top_k),
            "rank": np.tile(np.arange(1, top_k + 1, dtype=np.int32), n_queries),
            "doc_id": d_arr.reshape(-1),
            "score": scores_arr.reshape(-1).astype(np.float32, copy=False),
        }
    )
    long_df.to_parquet(pq_out, index=False)


def load_retrieval_npz(path: str | Path) -> RetrievalResult:
    """Load RetrievalResult from saved .npz archive."""
    with np.load(Path(path), allow_pickle=False) as data:
        query_ids = [str(x) for x in data["query_ids"].tolist()]
        doc_ids = [[str(d) for d in row] for row in data["doc_ids"].tolist()]
        scores = np.asarray(data["scores"])
        doc_indices = np.asarray(data["doc_indices"], dtype=np.int64)
    return RetrievalResult(
        query_ids=query_ids,
        doc_ids=doc_ids,
        scores=scores,
        doc_indices=doc_indices,
    )


def save_features_parquet(path: str | Path, df: pd.DataFrame) -> None:
    """Persist per-query feature table to Parquet."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)


def load_features_parquet(path: str | Path) -> pd.DataFrame:
    """Load per-query feature table from Parquet."""
    return pd.read_parquet(Path(path))


def build_and_save_eval_labels(
    parquet_path: str | Path,
    retrieval: RetrievalResult,
    data: CollectionData,
    cutoff: int = 10,
) -> tuple[pd.DataFrame, int]:
    """Compute binary error Y(q), linear nDCG@10, and best relevant rank for evaluatable queries.

    Strictly separates target relevance label computation from retrieval and feature extraction.
    """
    valid_query_ids, relevant_sets, n_excluded_empty_rq = filter_evaluatable_queries(data)
    qid_to_row = {qid: idx for idx, qid in enumerate(retrieval.query_ids)}

    rows: list[dict[str, object]] = []
    for qid in valid_query_ids:
        if qid not in qid_to_row:
            raise ValueError(f"Evaluatable query {qid!r} missing from RetrievalResult")
        row_idx = qid_to_row[qid]
        retrieved_docs = retrieval.doc_ids[row_idx]
        rel_docs = relevant_sets[qid]

        error_y = compute_error_label(retrieved_docs, rel_docs, cutoff=cutoff)
        in_corpus_qrels = {doc_id: score for doc_id, score in data.qrels[qid].items() if doc_id in data.corpus}
        ndcg10 = compute_ndcg_at_k(retrieved_docs, in_corpus_qrels, query_id=qid, k=cutoff)

        best_rank = -1
        for rank_pos, doc_id in enumerate(retrieved_docs, start=1):
            if doc_id in rel_docs:
                best_rank = rank_pos
                break

        rows.append(
            {
                "query_id": qid,
                "error_y": int(error_y),
                "ndcg_at_10": float(ndcg10),
                "n_relevant_in_corpus": int(len(rel_docs)),
                "best_relevant_rank_top100": int(best_rank),
            }
        )

    eval_df = pd.DataFrame(rows)
    out_path = Path(parquet_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_parquet(out_path, index=False)
    return eval_df, n_excluded_empty_rq
