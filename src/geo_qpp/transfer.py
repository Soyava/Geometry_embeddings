"""Two-phase target-isolated cross-collection transfer protocol (Section 5.5 & Figure 5.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from geo_qpp.config import PassportConfig
from geo_qpp.features import FEATURE_GROUPS
from geo_qpp.metrics import (
    compute_qpp_summary,
    compute_reliability_bins,
    compute_risk_coverage_curve,
    paired_bootstrap_suite,
)
from geo_qpp.predictors import (
    ConstantB0Predictor,
    PDQPPTransferPredictor,
    RegularizedLogisticPredictor,
)

PREDICTOR_ORDER: tuple[str, ...] = (
    "B0",
    "B1_max_score",
    "B1_gap_1_2",
    "B2",
    "B3",
    "B4",
    "GEOM_ONLY",
    "PDQPP",
)

DEFAULT_BOOTSTRAP_PAIRS: tuple[tuple[str, str], ...] = (
    ("B4", "B3"),
    ("B3", "B2"),
    ("B4", "B2"),
    ("B4", "PDQPP"),
)

FORBIDDEN_FEATURE_COLUMNS = frozenset({"error_y", "ndcg_at_10", "n_relevant_in_corpus", "best_relevant_rank_top100"})


def build_transfer_folds(passport: PassportConfig, mode: str) -> list[tuple[str, list[str]]]:
    """Return list of (target_collection, source_collections) pairs for 'loco' or 'sci_med_holdout'."""
    all_colls = list(passport.collections.keys())
    if mode == "loco":
        return [(target, [c for c in all_colls if c != target]) for target in all_colls]
    if mode == "sci_med_holdout":
        holdout = list(passport.training_and_evaluation["scientific_medical_holdout"])
        holdout_set = set(holdout)
        sources = [c for c in all_colls if c not in holdout_set]
        if len(sources) < 2:
            raise ValueError(f"Need at least 2 non-holdout source collections; got {sources}")
        return [(target, sources) for target in holdout]
    raise ValueError(f"Unsupported transfer mode {mode!r}; expected 'loco' or 'sci_med_holdout'")


def _assert_no_label_columns(df: pd.DataFrame, context: str) -> None:
    leaked = FORBIDDEN_FEATURE_COLUMNS.intersection(df.columns)
    if leaked:
        raise ValueError(f"Target-label isolation violation in {context}: found forbidden columns {sorted(leaked)}")


def run_transfer_prediction_fold(
    mode: str,
    encoder_name: str,
    target_collection: str,
    source_collections: Sequence[str],
    features_by_collection: Mapping[str, pd.DataFrame],
    pdqpp_by_collection: Mapping[str, pd.DataFrame],
    source_labels_by_collection: Mapping[str, pd.DataFrame],
    passport: PassportConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Phase 1 (Figure 5.1): Fit all 8 predictors strictly on source collections and predict target.

    Hard anti-leakage guard: rejects any invocation where `target_collection` appears in
    `source_labels_by_collection` or where feature/PDQPP tables contain label columns.
    """
    if target_collection in source_labels_by_collection:
        raise ValueError(
            f"Target-label isolation violation: target_collection {target_collection!r} "
            "must NOT be present in source_labels_by_collection"
        )
    if target_collection in source_collections:
        raise ValueError(f"target_collection {target_collection!r} must not be in source_collections")

    source_list = list(source_collections)
    if len(source_list) < 2:
        raise ValueError(f"Need at least 2 source collections; got {source_list}")

    # Validate target feature tables contain zero label columns
    target_feat = features_by_collection[target_collection]
    target_pdqpp = pdqpp_by_collection[target_collection]
    _assert_no_label_columns(target_feat, f"target features ({target_collection})")
    _assert_no_label_columns(target_pdqpp, f"target pdqpp ({target_collection})")

    pdqpp_value_cols = [c for c in target_pdqpp.columns if c.startswith("pdqpp_")]
    target_merged = target_feat.merge(
        target_pdqpp[["query_id", *pdqpp_value_cols]],
        on="query_id",
        how="inner",
        validate="one_to_one",
    )
    if len(target_merged) != len(target_feat):
        raise ValueError(f"Query ID mismatch between features and pdqpp on target {target_collection!r}")

    # Assemble source training frame exclusively from source_collections
    source_frames: list[pd.DataFrame] = []
    for coll in source_list:
        if coll not in source_labels_by_collection:
            raise ValueError(f"Missing source labels for collection {coll!r}")
        feat_df = features_by_collection[coll]
        pdqpp_df = pdqpp_by_collection[coll]
        _assert_no_label_columns(feat_df, f"source features ({coll})")
        _assert_no_label_columns(pdqpp_df, f"source pdqpp ({coll})")

        lbl_df = source_labels_by_collection[coll]
        merged = feat_df.merge(
            pdqpp_df[["query_id", *pdqpp_value_cols]],
            on="query_id",
            how="inner",
            validate="one_to_one",
        ).merge(
            lbl_df[["query_id", "error_y"]],
            on="query_id",
            how="inner",
            validate="one_to_one",
        )
        if merged.empty:
            raise ValueError(f"Empty merged source DataFrame for collection {coll!r}")
        source_frames.append(merged)

    source_df = pd.concat(source_frames, ignore_index=True)

    lr_cfg = passport.training_and_evaluation["logistic_regression"]
    c_grid = [float(v) for v in lr_cfg["c_grid"]]
    max_iter = int(lr_cfg["max_iter"])

    pdqpp_cfg = passport.training_and_evaluation["pdqpp"]
    k1_pivots = int(pdqpp_cfg["k1_pivots"])
    k2_grid = [int(v) for v in pdqpp_cfg["k2_score_std_grid"]]
    k3_grid = [int(v) for v in pdqpp_cfg["k3_top_docs_grid"]]
    cal_c_grid = [float(v) for v in pdqpp_cfg["calibration_c_grid"]]

    prediction_frames: list[pd.DataFrame] = []
    model_metadata: dict[str, Any] = {}
    target_qids = target_merged["query_id"].astype(str).to_numpy()

    for pred_name in PREDICTOR_ORDER:
        if pred_name == "B0":
            model = ConstantB0Predictor().fit(source_df)
            out = model.predict(target_merged)
        elif pred_name == "PDQPP":
            model = PDQPPTransferPredictor(
                k1=k1_pivots,
                k2_grid=k2_grid,
                k3_grid=k3_grid,
                calibration_c_grid=cal_c_grid,
                max_iter=max_iter,
            ).fit(source_df)
            out = model.predict(target_merged)
        else:
            feature_cols = FEATURE_GROUPS[pred_name]
            model = RegularizedLogisticPredictor(
                feature_cols=feature_cols,
                c_grid=c_grid,
                max_iter=max_iter,
            ).fit(source_df)
            out = model.predict(target_merged)

        model_metadata[pred_name] = out.metadata
        prediction_frames.append(
            pd.DataFrame(
                {
                    "mode": mode,
                    "encoder": encoder_name,
                    "target_collection": target_collection,
                    "predictor": pred_name,
                    "query_id": target_qids,
                    "risk_score": out.risk_scores.astype(np.float64),
                    "prob": out.probs.astype(np.float64),
                }
            )
        )

    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    fold_meta = {
        "mode": mode,
        "encoder": encoder_name,
        "target_collection": target_collection,
        "source_collections": source_list,
        "n_source_queries": int(len(source_df)),
        "n_target_queries_predicted": int(len(target_merged)),
        "models": model_metadata,
    }
    return predictions_df, fold_meta


def evaluate_frozen_predictions(
    mode: str,
    encoder_name: str,
    predictions_by_target: Mapping[str, pd.DataFrame],
    eval_labels_by_target: Mapping[str, pd.DataFrame],
    excluded_empty_rq_by_target: Mapping[str, int] | None = None,
    target_coverage: float = 0.9,
    n_calibration_bins: int = 10,
    bootstrap_pairs: Sequence[tuple[str, str]] = DEFAULT_BOOTSTRAP_PAIRS,
    n_boot: int = 10000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, pd.DataFrame]:
    """Phase 2 (Figure 5.1): Evaluate frozen target predictions against target eval_labels."""
    metric_rows: list[dict[str, object]] = []
    reliability_frames: list[pd.DataFrame] = []
    rc_curve_frames: list[pd.DataFrame] = []
    bootstrap_frames: list[pd.DataFrame] = []

    excluded_map = excluded_empty_rq_by_target or {}

    for target_coll, pred_df in predictions_by_target.items():
        lbl_df = eval_labels_by_target[target_coll].sort_values("query_id").reset_index(drop=True)
        eval_qids = lbl_df["query_id"].astype(str).tolist()
        y_true = lbl_df["error_y"].to_numpy(dtype=np.int64)
        ndcg10 = lbl_df["ndcg_at_10"].to_numpy(dtype=np.float64)
        mean_ndcg = float(np.mean(ndcg10))
        n_excl = int(excluded_map.get(target_coll, 0))

        preds_for_boot: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for pred_name in PREDICTOR_ORDER:
            sub = pred_df.loc[pred_df["predictor"] == pred_name, ["query_id", "risk_score", "prob"]].copy()
            sub["query_id"] = sub["query_id"].astype(str)
            joined = lbl_df[["query_id"]].merge(sub, on="query_id", how="inner", validate="one_to_one")
            if len(joined) != len(lbl_df):
                raise ValueError(
                    f"Missing frozen predictions for {target_coll}/{pred_name}: "
                    f"got {len(joined)} vs {len(lbl_df)} evaluatable queries"
                )

            risk_arr = joined["risk_score"].to_numpy(dtype=np.float64)
            prob_arr = joined["prob"].to_numpy(dtype=np.float64)
            preds_for_boot[pred_name] = (risk_arr, prob_arr)

            summary = compute_qpp_summary(
                y_true=y_true,
                p_pred=prob_arr,
                query_ids=eval_qids,
                ndcg_at_10=ndcg10,
                target_coverage=target_coverage,
                risk_scores=risk_arr,
            )
            metric_rows.append(
                {
                    "mode": mode,
                    "encoder": encoder_name,
                    "target_collection": target_coll,
                    "predictor": pred_name,
                    "n_excluded_empty_rq": n_excl,
                    "mean_ndcg_at_10": mean_ndcg,
                    **summary,
                }
            )

            rel_df = compute_reliability_bins(y_true, prob_arr, n_bins=n_calibration_bins)
            rel_df.insert(0, "predictor", pred_name)
            rel_df.insert(0, "target_collection", target_coll)
            rel_df.insert(0, "encoder", encoder_name)
            rel_df.insert(0, "mode", mode)
            reliability_frames.append(rel_df)

            rc_df = compute_risk_coverage_curve(y_true, risk_arr, eval_qids)
            rc_df.insert(0, "predictor", pred_name)
            rc_df.insert(0, "target_collection", target_coll)
            rc_df.insert(0, "encoder", encoder_name)
            rc_df.insert(0, "mode", mode)
            rc_curve_frames.append(rc_df)

        boot_df = paired_bootstrap_suite(
            y_true=y_true,
            predictions_by_model=preds_for_boot,
            query_ids=eval_qids,
            pairs=bootstrap_pairs,
            n_boot=n_boot,
            seed=seed,
            ci=ci,
            target_coverage=target_coverage,
            ndcg_at_10=ndcg10,
        )
        boot_df.insert(0, "target_collection", target_coll)
        boot_df.insert(0, "encoder", encoder_name)
        boot_df.insert(0, "mode", mode)
        bootstrap_frames.append(boot_df)

    metrics_by_collection = pd.DataFrame(metric_rows)

    # Equal-weight macro average across target collections (Section 5.7).
    macro_cols = [
        "error_rate",
        "mean_ndcg_at_10",
        "auroc",
        "ap",
        "brier",
        "risk_at_coverage",
        "actual_coverage",
        "spearman_neg_ndcg10",
    ]
    macro_rows: list[dict[str, object]] = []
    for pred_name in PREDICTOR_ORDER:
        grp = metrics_by_collection.loc[metrics_by_collection["predictor"] == pred_name]
        row: dict[str, object] = {
            "mode": mode,
            "encoder": encoder_name,
            "predictor": pred_name,
            "n_collections": int(len(grp)),
            "total_queries": int(grp["n_queries"].sum()),
            "total_errors": int(grp["n_errors"].sum()),
        }
        for col in macro_cols:
            vals = grp[col].to_numpy(dtype=np.float64)
            # Average over finite per-collection values; keep NaN if all collections are undefined (e.g., B0 Spearman).
            finite = vals[np.isfinite(vals)]
            row[col] = float(np.mean(finite)) if finite.size > 0 else float("nan")
            row[f"{col}_n_defined"] = int(finite.size)
        macro_rows.append(row)

    metrics_macro_average = pd.DataFrame(macro_rows)

    return {
        "metrics_by_collection": metrics_by_collection,
        "metrics_macro_average": metrics_macro_average,
        "bootstrap_comparisons": pd.concat(bootstrap_frames, ignore_index=True),
        "reliability_bins": pd.concat(reliability_frames, ignore_index=True),
        "risk_coverage_curves": pd.concat(rc_curve_frames, ignore_index=True),
    }
