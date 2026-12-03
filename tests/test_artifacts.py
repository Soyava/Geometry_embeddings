"""Tests for artifact persistence, split-query isolation, and pinned passport revisions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geo_qpp.artifacts import (
    build_and_save_eval_labels,
    load_embeddings_npz,
    load_features_parquet,
    load_retrieval_npz,
    save_embeddings_npz,
    save_features_parquet,
    save_retrieval_artifacts,
    sha256_file,
)
from geo_qpp.config import load_passport
from geo_qpp.data import CollectionData, DocumentRecord, get_split_queries
from geo_qpp.encoder import l2_normalize
from geo_qpp.features import build_feature_table
from geo_qpp.retrieval import exact_cosine_search

PASSPORT_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_passport.yaml"


def test_passport_pins_40_hex_revisions_for_all_repos() -> None:
    passport = load_passport(PASSPORT_PATH)
    for name, spec in passport.collections.items():
        assert spec.dataset_revision is not None and len(spec.dataset_revision) == 40, name
        assert spec.qrels_revision is not None and len(spec.qrels_revision) == 40, name
    for name, enc in passport.encoders.items():
        assert enc.revision is not None and len(enc.revision) == 40, name


def test_get_split_queries_keeps_zero_score_test_queries_without_train_queries() -> None:
    corpus = {"d1": DocumentRecord("d1", "", "alpha")}
    queries = {"q_train": "train q", "q_test_pos": "pos q", "q_test_zero": "zero q"}
    qrels = {"q_test_pos": {"d1": 1.0}, "q_test_zero": {"d1": 0.0}}
    data = CollectionData(name="toy", corpus=corpus, queries=queries, qrels=qrels)

    split_q = get_split_queries(data)
    assert list(split_q.keys()) == ["q_test_pos", "q_test_zero"]
    assert split_q["q_test_pos"] == "pos q"
    assert split_q["q_test_zero"] == "zero q"


def test_artifacts_roundtrip_and_eval_labels(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_docs, n_q, dim = 65, 4, 16
    d_ids = [f"d{i:02d}" for i in range(n_docs)]
    q_ids = [f"q{i:02d}" for i in range(n_q)]
    d_emb = l2_normalize(rng.normal(size=(n_docs, dim)).astype(np.float32))
    q_emb = l2_normalize(rng.normal(size=(n_q, dim)).astype(np.float32))
    d_lens = rng.integers(20, 200, size=n_docs, dtype=np.int32)
    q_lens = np.array([5, 8, 12, 7], dtype=np.int32)

    emb_path = tmp_path / "corpus.npz"
    save_embeddings_npz(emb_path, d_ids, d_emb, d_lens)
    loaded_ids, loaded_emb, loaded_lens = load_embeddings_npz(emb_path)
    assert loaded_ids == d_ids
    np.testing.assert_array_equal(loaded_emb, d_emb)
    np.testing.assert_array_equal(loaded_lens, d_lens)
    assert len(sha256_file(emb_path)) == 64

    retrieval = exact_cosine_search(q_emb, q_ids, d_emb, d_ids, top_k=55)
    ret_npz = tmp_path / "ret.npz"
    ret_pq = tmp_path / "ret.parquet"
    save_retrieval_artifacts(ret_npz, ret_pq, retrieval)
    loaded_ret = load_retrieval_npz(ret_npz)
    assert loaded_ret.query_ids == retrieval.query_ids
    assert loaded_ret.doc_ids == retrieval.doc_ids
    np.testing.assert_array_equal(loaded_ret.scores, retrieval.scores)
    np.testing.assert_array_equal(loaded_ret.doc_indices, retrieval.doc_indices)

    long_df = pd.read_parquet(ret_pq)
    assert len(long_df) == n_q * 55
    assert list(long_df.columns) == ["query_id", "rank", "doc_id", "score"]
    assert long_df.iloc[0]["rank"] == 1
    assert long_df.iloc[54]["rank"] == 55

    feats = build_feature_table(retrieval, d_emb, q_lens, d_lens, "toy", "e5", k=50)
    feat_pq = tmp_path / "feats.parquet"
    save_features_parquet(feat_pq, feats)
    loaded_feats = load_features_parquet(feat_pq)
    pd.testing.assert_frame_equal(loaded_feats, feats)

    # Construct qrels:
    # q00: relevant at rank 1 -> error_y = 0, ndcg = 1.0, best_rank = 1
    # q01: relevant at rank 12 -> error_y = 1, ndcg = 0.0, best_rank = 12
    # q02: relevant outside top-55 -> error_y = 1, ndcg = 0.0, best_rank = -1
    # q03: only score = 0 -> excluded from eval_df (n_excluded_empty_rq == 1)
    outside_doc = next(d for d in d_ids if d not in set(retrieval.doc_ids[2]))
    corpus = {did: DocumentRecord(did, "", "text") for did in d_ids}
    queries = {qid: "query" for qid in q_ids}
    qrels = {
        "q00": {retrieval.doc_ids[0][0]: 1.0},
        "q01": {retrieval.doc_ids[1][11]: 1.0},
        "q02": {outside_doc: 1.0},
        "q03": {d_ids[0]: 0.0},
    }
    data = CollectionData(name="toy", corpus=corpus, queries=queries, qrels=qrels)

    eval_pq = tmp_path / "eval.parquet"
    eval_df, n_excluded = build_and_save_eval_labels(eval_pq, retrieval, data, cutoff=10)
    assert n_excluded == 1
    assert eval_df["query_id"].tolist() == ["q00", "q01", "q02"]
    assert eval_df["error_y"].tolist() == [0, 1, 1]
    assert eval_df["best_relevant_rank_top100"].tolist() == [1, 12, -1]
    assert eval_df.loc[0, "ndcg_at_10"] == pytest.approx(1.0)
    assert eval_df.loc[1, "ndcg_at_10"] == pytest.approx(0.0)
    assert eval_df.loc[2, "ndcg_at_10"] == pytest.approx(0.0)
