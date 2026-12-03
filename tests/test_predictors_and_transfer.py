"""Tests for predictors (B0-B4, GEOM_ONLY, PDQPP), weight balance, anti-leakage, and transfer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geo_qpp.config import load_passport
from geo_qpp.features import FEATURE_GROUPS
from geo_qpp.metrics import compute_qpp_summary, paired_bootstrap_diff, paired_bootstrap_suite
from geo_qpp.pdqpp import pdqpp_column_name
from geo_qpp.predictors import (
    ConstantB0Predictor,
    PDQPPTransferPredictor,
    RegularizedLogisticPredictor,
    WeightedStandardizer,
    compute_equal_collection_weights,
)
from geo_qpp.transfer import (
    PREDICTOR_ORDER,
    build_transfer_folds,
    evaluate_frozen_predictions,
    run_transfer_prediction_fold,
)

PASSPORT_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_passport.yaml"


def _make_synthetic_collections(seed: int = 42) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
]:
    rng = np.random.default_rng(seed)
    passport = load_passport(PASSPORT_PATH)
    sizes = {
        "scifact": 60,
        "nfcorpus": 70,
        "fiqa": 90,
        "arguana": 110,
        "scidocs": 80,
        "cqadupstack_android": 75,
    }
    b4_cols = list(FEATURE_GROUPS["B4"])
    k2_grid = (5, 10, 50, 100)
    k3_grid = (5, 10, 50, 100)

    features_by_coll: dict[str, pd.DataFrame] = {}
    pdqpp_by_coll: dict[str, pd.DataFrame] = {}
    labels_by_coll: dict[str, pd.DataFrame] = {}

    for coll_name in passport.collections:
        n = sizes[coll_name]
        qids = [f"{coll_name}_q{i:03d}" for i in range(n)]
        # Latent risk signal driven by s1 (neg), coherence (neg), and erank_norm (pos)
        s1 = rng.normal(0.85, 0.04, size=n)
        coherence = rng.normal(0.80, 0.03, size=n)
        erank_norm = np.clip(rng.normal(0.70, 0.08, size=n), 0.1, 0.99)
        logit = -25.0 * (s1 - 0.85) - 10.0 * (coherence - 0.80) + 12.0 * (erank_norm - 0.70)
        probs = 1.0 / (1.0 + np.exp(-logit))
        y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.int64)
        ndcg = np.where(y == 1, 0.0, np.clip(0.3 + 0.6 * (1.0 - probs) + rng.normal(0, 0.05, size=n), 0.05, 1.0))

        feat_data: dict[str, object] = {
            "collection": [coll_name] * n,
            "encoder": ["e5_small_v2"] * n,
            "query_id": qids,
        }
        for col in b4_cols:
            if col == "s1":
                feat_data[col] = s1
            elif col == "coherence":
                feat_data[col] = coherence
            elif col == "erank_norm":
                feat_data[col] = erank_norm
            else:
                feat_data[col] = rng.normal(0.0, 1.0, size=n)
        features_by_coll[coll_name] = pd.DataFrame(feat_data)

        pdqpp_data: dict[str, object] = {
            "collection": [coll_name] * n,
            "encoder": ["e5_small_v2"] * n,
            "query_id": qids,
        }
        for k2 in k2_grid:
            for k3 in k3_grid:
                # Higher PDQPP quality score => lower error risk (original Datta et al. direction)
                noise = 0.25 if (k2 == 50 and k3 == 50) else 0.9
                pdqpp_data[pdqpp_column_name(5, k2, k3)] = -logit + rng.normal(0.0, noise, size=n)
        pdqpp_by_coll[coll_name] = pd.DataFrame(pdqpp_data)

        labels_by_coll[coll_name] = pd.DataFrame(
            {
                "query_id": qids,
                "error_y": y,
                "ndcg_at_10": ndcg,
                "n_relevant_in_corpus": np.ones(n, dtype=np.int64),
                "best_relevant_rank_top100": np.where(y == 0, 1, -1),
            }
        )

    return features_by_coll, pdqpp_by_coll, labels_by_coll


def test_equal_collection_weights_and_weighted_standardizer() -> None:
    labels = ["small"] * 10 + ["large"] * 90
    w = compute_equal_collection_weights(labels)

    assert len(w) == 100
    assert float(np.sum(w)) == pytest.approx(100.0, abs=1e-12)
    assert float(np.sum(w[:10])) == pytest.approx(50.0, abs=1e-12)
    assert float(np.sum(w[10:])) == pytest.approx(50.0, abs=1e-12)
    assert np.allclose(w[:10], 5.0)
    assert np.allclose(w[10:], 50.0 / 90.0)

    x = np.column_stack([np.concatenate([np.zeros(10), np.full(90, 10.0)]), np.ones(100)])
    std = WeightedStandardizer().fit(x, sample_weight=w)
    # Weighted mean of column 0 is 0.5*0 + 0.5*10 = 5.0; constant column 1 gets std = 1.0.
    assert std.mean_[0] == pytest.approx(5.0, abs=1e-12)
    assert std.std_[0] == pytest.approx(5.0, abs=1e-12)
    assert std.std_[1] == pytest.approx(1.0, abs=1e-12)
    z = std.transform(x)
    assert float(np.sum(w * z[:, 0]) / np.sum(w)) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(z[:, 1], 0.0)


def test_b0_logistic_and_pdqpp_predictors_fit_cleanly() -> None:
    features_by_coll, pdqpp_by_coll, labels_by_coll = _make_synthetic_collections(seed=7)
    sources = ["scifact", "nfcorpus", "fiqa", "arguana", "scidocs"]
    target = "cqadupstack_android"

    source_frames = []
    for c in sources:
        f = features_by_coll[c]
        p = pdqpp_by_coll[c]
        l = labels_by_coll[c]
        p_cols = [col for col in p.columns if col.startswith("pdqpp_")]
        source_frames.append(f.merge(p[["query_id", *p_cols]], on="query_id").merge(l[["query_id", "error_y"]], on="query_id"))
    source_df = pd.concat(source_frames, ignore_index=True)

    p_cols = [col for col in pdqpp_by_coll[target].columns if col.startswith("pdqpp_")]
    target_df = features_by_coll[target].merge(pdqpp_by_coll[target][["query_id", *p_cols]], on="query_id")

    b0 = ConstantB0Predictor().fit(source_df)
    out_b0 = b0.predict(target_df)
    expected_b0 = np.mean([labels_by_coll[c]["error_y"].mean() for c in sources])
    assert np.allclose(out_b0.probs, expected_b0)

    b4 = RegularizedLogisticPredictor(feature_cols=FEATURE_GROUPS["B4"]).fit(source_df)
    out_b4 = b4.predict(target_df)
    assert out_b4.probs.shape == (len(target_df),)
    assert np.all((out_b4.probs > 0.0) & (out_b4.probs < 1.0))

    pdqpp = PDQPPTransferPredictor().fit(source_df)
    out_pdqpp = pdqpp.predict(target_df)
    # PDQPP must detect sign = -1.0 (higher PDQPP quality = lower error risk) and pick best noise-free (50, 50)
    assert pdqpp.risk_sign_ == -1.0
    assert (pdqpp.best_k2_, pdqpp.best_k3_) == (50, 50)
    assert np.all(np.isfinite(out_pdqpp.risk_scores))
    assert np.all((out_pdqpp.probs > 0.0) & (out_pdqpp.probs < 1.0))


def test_unbounded_risk_scores_in_metrics_and_bootstrap_suite() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    qids = [f"q{i}" for i in range(6)]
    ndcg = np.array([1.0, 0.8, 0.6, 0.0, 0.0, 0.0])
    # Unbounded raw PDQPP risk scores outside [0, 1], plus calibrated probs in [0, 1].
    risk_a = np.array([-3.2, -2.5, -1.1, 1.4, 2.8, 4.5])
    prob_a = 1.0 / (1.0 + np.exp(-risk_a))
    risk_b = np.array([-1.0, 0.5, -0.2, 0.3, 1.0, 2.0])
    prob_b = 1.0 / (1.0 + np.exp(-risk_b))

    summary = compute_qpp_summary(y, prob_a, qids, ndcg_at_10=ndcg, risk_scores=risk_a)
    assert summary["auroc"] == pytest.approx(1.0)
    assert summary["ap"] == pytest.approx(1.0)
    assert summary["spearman_neg_ndcg10"] > 0.8

    diff_single = paired_bootstrap_diff(
        y, prob_a, prob_b, qids, metric="auroc", n_boot=200, seed=42, risk_scores_a=risk_a, risk_scores_b=risk_b
    )
    suite = paired_bootstrap_suite(
        y_true=y,
        predictions_by_model={"A": (risk_a, prob_a), "B": (risk_b, prob_b)},
        query_ids=qids,
        pairs=[("A", "B")],
        metrics=("auroc", "brier", "risk_at_coverage", "spearman_neg_ndcg10"),
        n_boot=200,
        seed=42,
        ndcg_at_10=ndcg,
    )
    row_auc = suite.loc[suite["metric"] == "auroc"].iloc[0]
    assert float(row_auc["point_diff"]) == pytest.approx(float(diff_single["point_diff"]), abs=1e-12)
    assert float(row_auc["ci_low"]) == pytest.approx(float(diff_single["ci_low"]), abs=1e-12)
    assert float(row_auc["ci_high"]) == pytest.approx(float(diff_single["ci_high"]), abs=1e-12)


def test_transfer_anti_leakage_guard_and_end_to_end_modes() -> None:
    passport = load_passport(PASSPORT_PATH)
    features_by_coll, pdqpp_by_coll, labels_by_coll = _make_synthetic_collections(seed=19)

    loco_folds = build_transfer_folds(passport, "loco")
    assert len(loco_folds) == 6
    holdout_folds = build_transfer_folds(passport, "sci_med_holdout")
    assert [t for t, _ in holdout_folds] == ["scifact", "nfcorpus", "scidocs"]
    for _, sources in holdout_folds:
        assert set(sources) == {"fiqa", "arguana", "cqadupstack_android"}

    # Anti-leakage guard: passing target collection inside source_labels_by_collection MUST raise!
    with pytest.raises(ValueError, match="Target-label isolation violation"):
        run_transfer_prediction_fold(
            mode="loco",
            encoder_name="e5_small_v2",
            target_collection="scifact",
            source_collections=["nfcorpus", "fiqa", "arguana", "scidocs", "cqadupstack_android"],
            features_by_collection=features_by_coll,
            pdqpp_by_collection=pdqpp_by_coll,
            source_labels_by_collection=labels_by_coll,  # contains 'scifact'!
            passport=passport,
        )

    # Anti-leakage guard: forbidden label column inside feature table MUST raise!
    leaked_features = dict(features_by_coll)
    leaked_features["scifact"] = features_by_coll["scifact"].assign(error_y=0)
    with pytest.raises(ValueError, match="forbidden columns"):
        run_transfer_prediction_fold(
            mode="loco",
            encoder_name="e5_small_v2",
            target_collection="scifact",
            source_collections=["nfcorpus", "fiqa", "arguana", "scidocs", "cqadupstack_android"],
            features_by_collection=leaked_features,
            pdqpp_by_collection=pdqpp_by_coll,
            source_labels_by_collection={k: v for k, v in labels_by_coll.items() if k != "scifact"},
            passport=passport,
        )

    # End-to-end Phase 1 -> Phase 2 for sci_med_holdout
    preds_by_target: dict[str, pd.DataFrame] = {}
    for target, sources in holdout_folds:
        src_labels = {c: labels_by_coll[c] for c in sources}
        pred_df, meta = run_transfer_prediction_fold(
            mode="sci_med_holdout",
            encoder_name="e5_small_v2",
            target_collection=target,
            source_collections=sources,
            features_by_collection=features_by_coll,
            pdqpp_by_collection=pdqpp_by_coll,
            source_labels_by_collection=src_labels,
            passport=passport,
        )
        assert set(pred_df["predictor"].unique()) == set(PREDICTOR_ORDER)
        assert meta["source_collections"] == sources
        preds_by_target[target] = pred_df

    eval_out = evaluate_frozen_predictions(
        mode="sci_med_holdout",
        encoder_name="e5_small_v2",
        predictions_by_target=preds_by_target,
        eval_labels_by_target={t: labels_by_coll[t] for t, _ in holdout_folds},
        n_boot=200,
        seed=42,
    )
    assert len(eval_out["metrics_by_collection"]) == 3 * len(PREDICTOR_ORDER)
    assert len(eval_out["metrics_macro_average"]) == len(PREDICTOR_ORDER)
    # On this synthetic data where erank_norm has strong weight (+12), B4 should beat B3 on AUROC.
    b4_auc = float(eval_out["metrics_macro_average"].set_index("predictor").loc["B4", "auroc"])
    b3_auc = float(eval_out["metrics_macro_average"].set_index("predictor").loc["B3", "auroc"])
    assert b4_auc > b3_auc + 0.05
