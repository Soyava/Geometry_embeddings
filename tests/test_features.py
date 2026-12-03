"""Tests for retrieval score features and local embedding geometry (Section 5.3)."""

from __future__ import annotations

import numpy as np
import pytest

from geo_qpp.encoder import l2_normalize
from geo_qpp.features import (
    FEATURE_GROUPS,
    build_feature_table,
    compute_local_geometry,
    compute_score_features,
    verify_geometry_identities,
)
from geo_qpp.retrieval import exact_cosine_search


def test_geometry_identical_vectors_zero_covariance_convention() -> None:
    k, m = 50, 384
    base = np.zeros(m, dtype=np.float64)
    base[0] = 1.0
    z = np.tile(base, (k, 1))

    geom = compute_local_geometry(z, k=k)
    assert geom["coherence"] == pytest.approx(1.0, abs=1e-14)
    assert geom["pairwise_sim_var"] == pytest.approx(0.0, abs=1e-14)
    assert geom["mean_norm_sq"] == pytest.approx(1.0, abs=1e-14)
    assert geom["cov_trace"] == pytest.approx(0.0, abs=1e-14)
    # Section 5.3 p. 28 explicit convention for zero covariance:
    assert geom["erank"] == 0.0
    assert geom["erank_norm"] == 0.0
    assert geom["pc1_share"] == 0.0
    assert verify_geometry_identities(geom, k=k, atol=1e-12)


def test_geometry_two_antipodal_directions_closed_form() -> None:
    k, m = 50, 384
    z = np.zeros((k, m), dtype=np.float64)
    z[: k // 2, 0] = 1.0
    z[k // 2 :, 0] = -1.0

    geom = compute_local_geometry(z, k=k)
    expected_c = -1.0 / (k - 1)
    expected_v = 1.0 - expected_c**2
    expected_tr = k / (k - 1)

    assert geom["coherence"] == pytest.approx(expected_c, abs=1e-14)
    assert geom["pairwise_sim_var"] == pytest.approx(expected_v, abs=1e-14)
    assert geom["mean_norm_sq"] == pytest.approx(0.0, abs=1e-14)
    assert geom["cov_trace"] == pytest.approx(expected_tr, abs=1e-14)
    assert geom["pc1_share"] == pytest.approx(1.0, abs=1e-14)
    assert geom["erank"] == pytest.approx(1.0, abs=1e-14)
    assert geom["erank_norm"] == pytest.approx(1.0 / min(m, k - 1), abs=1e-14)
    assert verify_geometry_identities(geom, k=k, atol=1e-12)


def test_geometry_two_equal_orthogonal_axes() -> None:
    # 48 vectors: 12 copies each of +e1, -e1, +e2, -e2 in R^384 -> exactly 2 equal eigenvalues.
    k, m = 48, 384
    z = np.zeros((k, m), dtype=np.float64)
    z[0:12, 0] = 1.0
    z[12:24, 0] = -1.0
    z[24:36, 1] = 1.0
    z[36:48, 1] = -1.0

    geom = compute_local_geometry(z, k=k)
    assert geom["pc1_share"] == pytest.approx(0.5, abs=1e-14)
    assert geom["erank"] == pytest.approx(2.0, abs=1e-13)
    assert geom["erank_norm"] == pytest.approx(2.0 / min(m, k - 1), abs=1e-14)
    assert verify_geometry_identities(geom, k=k, atol=1e-12)


def test_geometry_orthonormal_vectors_full_effective_rank() -> None:
    k, m = 50, 384
    z = np.eye(k, m, dtype=np.float64)

    geom = compute_local_geometry(z, k=k)
    assert geom["coherence"] == pytest.approx(0.0, abs=1e-14)
    assert geom["pairwise_sim_var"] == pytest.approx(0.0, abs=1e-14)
    assert geom["cov_trace"] == pytest.approx(1.0, abs=1e-14)
    assert geom["pc1_share"] == pytest.approx(1.0 / (k - 1), abs=1e-14)
    assert geom["erank"] == pytest.approx(float(k - 1), abs=1e-12)
    assert geom["erank_norm"] == pytest.approx(1.0, abs=1e-12)
    assert verify_geometry_identities(geom, k=k, atol=1e-12)


def test_geometry_normalization_denominator_when_m_less_than_k_minus_1() -> None:
    # m = 4 < K - 1 = 49: denominator must be min(m, K - 1) = 4.
    rng = np.random.default_rng(7)
    z = l2_normalize(rng.normal(size=(50, 4)).astype(np.float64))
    geom = compute_local_geometry(z, k=50)
    assert geom["erank"] <= 4.0 + 1e-12
    assert geom["erank_norm"] == pytest.approx(geom["erank"] / 4.0, abs=1e-14)
    assert 0.0 < geom["erank_norm"] <= 1.0 + 1e-12
    assert verify_geometry_identities(geom, k=50, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_geometry_identities_bounds_and_rotation_invariance(dtype: type) -> None:
    rng = np.random.default_rng(2026)
    k, m = 50, 384
    atol = 1e-12 if dtype is np.float64 else 1e-5

    # Generate a random orthogonal matrix Q via QR decomposition on a smaller subspace for speed.
    for scale in (0.01, 0.2, 1.0, 5.0):
        center = rng.normal(size=(1, m))
        raw = center + scale * rng.normal(size=(k, m))
        z = l2_normalize(raw.astype(dtype))
        geom = compute_local_geometry(z, k=k)

        assert verify_geometry_identities(geom, k=k, atol=atol)
        assert -1.0 / (k - 1) - 1e-6 <= geom["coherence"] <= 1.0 + 1e-6
        assert geom["pairwise_sim_var"] >= -1e-14
        assert 1.0 / min(m, k - 1) - 1e-6 <= geom["pc1_share"] <= 1.0 + 1e-6
        assert 1.0 / min(m, k - 1) - 1e-6 <= geom["erank_norm"] <= 1.0 + 1e-6
        # Mathematical invariant: erank(S) * u_1 >= 1 for any non-zero spectrum.
        assert geom["erank"] * geom["pc1_share"] >= 1.0 - 1e-10

    # Check exact orthogonal rotation invariance in float64.
    if dtype is np.float64:
        q_mat, _ = np.linalg.qr(rng.normal(size=(32, 32)))
        z_small = l2_normalize(rng.normal(size=(50, 32)))
        g1 = compute_local_geometry(z_small, k=50)
        g2 = compute_local_geometry(z_small @ q_mat, k=50)
        for key in ("coherence", "pairwise_sim_var", "erank", "erank_norm", "pc1_share"):
            assert g1[key] == pytest.approx(g2[key], abs=1e-12)


def test_score_features_hand_calculated_and_validation() -> None:
    # Linear decreasing sequence s_i = 0.9 - 0.01 * (i - 1) for i = 1..50.
    ranks = np.arange(1, 51, dtype=np.float64)
    scores = 0.9 - 0.01 * (ranks - 1.0)
    feats = compute_score_features(scores, k=50)

    assert feats["s1"] == pytest.approx(0.9, abs=1e-14)
    assert feats["gap_1_2"] == pytest.approx(0.01, abs=1e-14)
    assert feats["gap_1_10"] == pytest.approx(0.09, abs=1e-14)
    assert feats["mean_top10"] == pytest.approx(np.mean(scores[:10]), abs=1e-14)
    assert feats["std_top10"] == pytest.approx(np.std(scores[:10], ddof=1), abs=1e-14)
    assert feats["slope_top50"] == pytest.approx(-0.01, abs=1e-14)
    expected_p90_p10 = np.percentile(scores, 90, method="linear") - np.percentile(scores, 10, method="linear")
    assert feats["p90_minus_p10_top50"] == pytest.approx(expected_p90_p10, abs=1e-14)

    with pytest.raises(ValueError, match="non-increasing"):
        compute_score_features(np.flip(scores), k=50)


def test_build_feature_table_integration() -> None:
    rng = np.random.default_rng(99)
    d_emb = l2_normalize(rng.normal(size=(70, 64)).astype(np.float32))
    q_emb = l2_normalize(rng.normal(size=(5, 64)).astype(np.float32))
    d_ids = [f"d{i}" for i in range(70)]
    q_ids = [f"q{i}" for i in range(5)]

    retrieval = exact_cosine_search(q_emb, q_ids, d_emb, d_ids, top_k=60)
    q_lens = np.array([10, 12, 8, 25, 14], dtype=np.int32)
    d_lens = rng.integers(50, 400, size=70, dtype=np.int32)

    df = build_feature_table(
        retrieval=retrieval,
        doc_embeddings=d_emb,
        query_token_lens=q_lens,
        doc_token_lens=d_lens,
        collection_name="scifact",
        encoder_name="e5_small_v2",
        k=50,
    )
    assert len(df) == 5
    for col in FEATURE_GROUPS["B4"]:
        assert col in df.columns
        assert np.all(np.isfinite(df[col].to_numpy()))

    for _, row in df.iterrows():
        assert verify_geometry_identities(row.to_dict(), k=50, atol=1e-5)


def test_geometry_strict_bounds_and_near_collinear_float32_stability() -> None:
    # WARN 3 regression: full-rank orthonormal matrices never exceed erank_norm == 1.0.
    for k in (2, 14, 25, 50):
        geom = compute_local_geometry(np.eye(k, 384, dtype=np.float64), k=k)
        assert 0.0 <= geom["erank_norm"] <= 1.0
        assert 0.0 <= geom["pc1_share"] <= 1.0

    # Near-collinear float32 stress test (scales down to 1e-8) remains finite and valid.
    rng = np.random.default_rng(11)
    base = np.zeros((1, 384), dtype=np.float64)
    base[0, 0] = 1.0
    for scale in (1e-6, 1e-7, 1e-8):
        z = l2_normalize((base + scale * rng.normal(size=(50, 384))).astype(np.float32))
        geom = compute_local_geometry(z, k=50)
        assert all(np.isfinite(val) for val in geom.values())
        assert 0.0 <= geom["erank_norm"] <= 1.0
        assert 0.0 <= geom["pc1_share"] <= 1.0

