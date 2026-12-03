"""Tests for L2 normalization, pooling, pre-truncation token counting, and exact cosine search."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geo_qpp.encoder import count_tokens_pre_truncation, l2_normalize, pool_hidden_states
from geo_qpp.retrieval import exact_cosine_search


class _WhitespaceMockTokenizer:
    def __call__(self, texts: list[str], **kwargs: object) -> dict[str, list[list[int]]]:
        assert kwargs.get("add_special_tokens") is False
        assert kwargs.get("truncation") is False
        return {"input_ids": [[1] * len(t.split()) for t in texts]}


def test_l2_normalize_valid_and_invalid() -> None:
    raw64 = np.array([[3.0, 4.0], [0.0, -5.0]], dtype=np.float64)
    norm64 = l2_normalize(raw64)
    assert norm64.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(norm64, axis=1), [1.0, 1.0], atol=1e-14)
    np.testing.assert_allclose(norm64[0], [0.6, 0.8], atol=1e-14)

    raw32 = np.array([[1.0, 2.0, 2.0]], dtype=np.float32)
    norm32 = l2_normalize(raw32)
    assert norm32.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(norm32, axis=1), [1.0], atol=1e-6)

    with pytest.raises(ValueError, match="zero-norm"):
        l2_normalize(np.array([[0.0, 0.0], [1.0, 0.0]]))

    with pytest.raises(ValueError, match="NaN or Inf"):
        l2_normalize(np.array([[np.nan, 1.0]]))

    # Huge float64 values must not overflow norm calculation.
    huge = l2_normalize(np.array([[1e200, 1e200]], dtype=np.float64))
    np.testing.assert_allclose(np.linalg.norm(huge, axis=1), [1.0], atol=1e-14)
    np.testing.assert_allclose(huge[0], [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], atol=1e-14)


def test_count_tokens_pre_truncation_exceeds_512() -> None:
    tok = _WhitespaceMockTokenizer()
    long_doc = " ".join(["token"] * 750)
    lens = count_tokens_pre_truncation(tok, ["short query", long_doc, ""], batch_size=2)
    assert lens.dtype == np.int32
    assert lens.tolist() == [2, 750, 0]


def test_pool_hidden_states_mean_and_cls() -> None:
    hidden = torch.tensor(
        [
            [[1.0, 10.0], [3.0, 20.0], [100.0, 100.0]],
            [[2.0, 4.0], [4.0, 8.0], [6.0, 12.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long)

    cls_pooled = pool_hidden_states(hidden, mask, "cls")
    torch.testing.assert_close(cls_pooled, torch.tensor([[1.0, 10.0], [2.0, 4.0]]))

    mean_pooled = pool_hidden_states(hidden, mask, "mean")
    torch.testing.assert_close(mean_pooled, torch.tensor([[2.0, 15.0], [4.0, 8.0]]))

    with pytest.raises(ValueError, match="zero active"):
        pool_hidden_states(hidden, torch.zeros_like(mask), "mean")


def test_exact_cosine_search_self_exclusion_and_tie_breaking() -> None:
    # 5 docs in R^3: doc "q1" is identical to query "q1", and docs d_b, d_a, d_c tie exactly.
    doc_ids = ["q1", "d_c", "d_a", "d_b", "d_low"]
    doc_emb = l2_normalize(
        np.array(
            [
                [1.0, 0.0, 0.0],  # q1 (self, cosine 1.0 -> must be excluded!)
                [0.6, 0.8, 0.0],  # d_c (cosine 0.6)
                [0.6, 0.8, 0.0],  # d_a (cosine 0.6, tie)
                [0.6, 0.8, 0.0],  # d_b (cosine 0.6, tie)
                [0.0, 1.0, 0.0],  # d_low (cosine 0.0)
            ],
            dtype=np.float64,
        )
    )
    query_emb = l2_normalize(np.array([[1.0, 0.0, 0.0]], dtype=np.float64))

    res_top2 = exact_cosine_search(
        query_embeddings=query_emb,
        query_ids=["q1"],
        doc_embeddings=doc_emb,
        doc_ids=doc_ids,
        top_k=2,
    )
    # Self "q1" excluded; boundary 3-way tie broken strictly lexicographically: d_a, d_b.
    assert res_top2.doc_ids == [["d_a", "d_b"]]
    np.testing.assert_allclose(res_top2.scores[0], [0.6, 0.6], atol=1e-14)
    assert res_top2.doc_indices.tolist() == [[2, 3]]


def test_exact_cosine_search_matches_bruteforce_and_batch_invariance() -> None:
    rng = np.random.default_rng(123)
    d_emb = l2_normalize(rng.normal(size=(80, 16)).astype(np.float32))
    q_emb = l2_normalize(rng.normal(size=(15, 16)).astype(np.float32))
    d_ids = [f"doc_{i:03d}" for i in range(80)]
    q_ids = [f"doc_{i:03d}" if i < 5 else f"q_{i:03d}" for i in range(15)]

    res_b1 = exact_cosine_search(q_emb, q_ids, d_emb, d_ids, top_k=20, batch_size=1)
    res_b7 = exact_cosine_search(q_emb, q_ids, d_emb, d_ids, top_k=20, batch_size=7)

    assert res_b1.doc_ids == res_b7.doc_ids
    np.testing.assert_array_equal(res_b1.doc_indices, res_b7.doc_indices)
    np.testing.assert_allclose(res_b1.scores, res_b7.scores, atol=1e-6)

    for i, qid in enumerate(q_ids):
        assert qid not in res_b1.doc_ids[i]
        assert len(set(res_b1.doc_ids[i])) == 20
        assert np.all(np.diff(res_b1.scores[i]) <= 1e-7)

        # Compare against direct brute-force sort.
        sims = q_emb[i] @ d_emb.T
        candidates = [(float(sims[j]), d_ids[j]) for j in range(len(d_ids)) if d_ids[j] != qid]
        candidates.sort(key=lambda item: (-item[0], item[1]))
        assert res_b1.doc_ids[i] == [did for _, did in candidates[:20]]


def test_exact_cosine_search_validation_guards() -> None:
    emb = l2_normalize(np.eye(3, dtype=np.float64))
    with pytest.raises(ValueError, match="Duplicate doc_ids"):
        exact_cosine_search(emb[:1], ["q1"], emb, ["d1", "d1", "d2"], top_k=2)

    with pytest.raises(ValueError, match="fewer than top_k"):
        exact_cosine_search(emb[:1], ["d1"], emb, ["d1", "d2", "d3"], top_k=3)

    unnormalized = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="not unit-normalized"):
        exact_cosine_search(emb[:1], ["q1"], unnormalized, ["d1", "d2"], top_k=2)
