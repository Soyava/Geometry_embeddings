"""Tests for PDQPP (Datta et al., ACM TOIS 2025) matching the authors' official PDQPP.py."""

from __future__ import annotations

import numpy as np
import pytest

from geo_qpp.encoder import l2_normalize
from geo_qpp.pdqpp import build_pdqpp_grid_table, compute_pdqpp_score, pdqpp_column_name
from geo_qpp.retrieval import exact_cosine_search


def _reference_pdqpp_from_authors_repo(
    qemb: np.ndarray,
    demb: np.ndarray,
    scores: np.ndarray,
    k1: int,
    k2: int,
    k3: int,
) -> float:
    """Literal reference from guglielmof/25-TOIS-PDQPP/code/qpp/dense_predictors/PDQPP.py."""

    def projection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        scale = (np.dot(a, b) / (np.linalg.norm(b) ** 2)).reshape(-1, 1)
        proj = np.multiply(b, scale)
        if len(a.shape) == 1 or a.shape[1] == 1:
            proj = proj[0]
        return proj

    def local_pred(q: np.ndarray, docs: np.ndarray, v: np.ndarray) -> float:
        qproj = projection(q, v)
        dproj = projection(docs, v)
        orig = np.dot(q, docs.T)
        proj_s = np.dot(qproj, dproj.T)
        return float(np.std(orig - proj_s))

    pivots = demb[:k1]
    top_docs = demb[:k3]
    den = float(np.std(scores[:k2], ddof=1))  # pandas Series.std() default ddof=1
    vals = np.array([local_pred(qemb, top_docs, pivot) for pivot in pivots])
    return float(-np.mean(vals) / den)


def test_pdqpp_matches_authors_reference_implementation_exact() -> None:
    rng = np.random.default_rng(2025)
    q = l2_normalize(rng.normal(size=384).astype(np.float64))
    docs = l2_normalize(rng.normal(size=(100, 384)).astype(np.float64))
    scores = q @ docs.T
    order = np.argsort(-scores)
    docs = docs[order]
    scores = scores[order]

    for k1 in (1, 5):
        for k2 in (5, 10, 50, 100):
            for k3 in (5, 10, 50, 100):
                ours = compute_pdqpp_score(q, docs, scores, k1=k1, k2=k2, k3=k3)
                ref = _reference_pdqpp_from_authors_repo(q, docs, scores, k1=k1, k2=k2, k3=k3)
                assert ours == pytest.approx(ref, rel=1e-12, abs=1e-13)


def test_pdqpp_boundary_cases_identical_docs_and_zero_displacement() -> None:
    # Identical retrieved docs -> displacement identical across all docs -> std == 0, score std == 0 -> 0.0.
    q = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    docs = np.tile(l2_normalize(np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float64)), (10, 1))
    scores = q @ docs.T
    assert compute_pdqpp_score(q, docs, scores, k1=5, k2=5, k3=5) == 0.0

    # If pivot equals query q (doc 0 == q), projection displacement along pivot 0 is identically 0.
    docs2 = l2_normalize(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.43588989, 0.0, 0.0],
                [0.8, 0.0, 0.6, 0.0],
                [0.7, 0.0, 0.0, 0.71414284],
                [0.6, 0.8, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    scores2 = q @ docs2.T
    assert compute_pdqpp_score(q, docs2, scores2, k1=1, k2=5, k3=5) == pytest.approx(0.0, abs=1e-14)


def test_build_pdqpp_grid_table_matches_single_scorer() -> None:
    rng = np.random.default_rng(77)
    d_emb = l2_normalize(rng.normal(size=(120, 32)).astype(np.float32))
    q_emb = l2_normalize(rng.normal(size=(4, 32)).astype(np.float32))
    d_ids = [f"d{i:03d}" for i in range(120)]
    q_ids = [f"q{i}" for i in range(4)]

    retrieval = exact_cosine_search(q_emb, q_ids, d_emb, d_ids, top_k=100)
    grid_df = build_pdqpp_grid_table(
        query_ids=q_ids,
        query_embeddings=q_emb,
        retrieval=retrieval,
        doc_embeddings=d_emb,
        collection_name="toy",
        encoder_name="e5",
        k1=5,
        k2_grid=(5, 10, 50, 100),
        k3_grid=(5, 10, 50, 100),
    )

    assert len(grid_df) == 4
    expected_cols = [
        pdqpp_column_name(5, k2, k3)
        for k2 in (5, 10, 50, 100)
        for k3 in (5, 10, 50, 100)
    ]
    for col in expected_cols:
        assert col in grid_df.columns
        assert np.all(np.isfinite(grid_df[col].to_numpy()))

    # Cross-check one query and multiple grid cells against compute_pdqpp_score
    q_idx = 2
    top_docs = d_emb[retrieval.doc_indices[q_idx]]
    top_scores = retrieval.scores[q_idx]
    for k2, k3 in ((5, 10), (50, 100), (100, 5)):
        expected = compute_pdqpp_score(q_emb[q_idx], top_docs, top_scores, k1=5, k2=k2, k3=k3)
        actual = float(grid_df.loc[q_idx, pdqpp_column_name(5, k2, k3)])
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-13)
