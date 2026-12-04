"""End-to-end transfer reproducibility and protected artifact integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geo_qpp.artifacts import load_features_parquet
from geo_qpp.config import load_passport
from geo_qpp.metrics import paired_bootstrap_suite
from geo_qpp.transfer import (
    DEFAULT_BOOTSTRAP_PAIRS,
    build_transfer_folds,
    evaluate_frozen_predictions,
    run_transfer_prediction_fold,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PASSPORT_PATH = PROJECT_ROOT / "configs" / "experiment_passport.yaml"
COLLECTIONS_DIR = PROJECT_ROOT / "outputs" / "collections"
TRANSFER_DIR = PROJECT_ROOT / "outputs" / "transfer"

PROTECTED_ROOT_SHA256 = {
    "Курсовая_геометрия_эмбеддингов.docx": "1056233ebfdef1f70b0094d87030c875d0dfcef407c2f09f7253f8f70a245f4f",
    "Курсовая_геометрия_эмбеддингов.pdf": "326ecbca6338eaf531028c25dec7168a63a8d8c9534048dbd2b30a7490710e02",
    "План_дальнейшей_работы.docx": "f9b5f7c951b59e19ebd66c98de39c56d63c237d082c8332569065d8b1ecd67ab",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_frames_close(got_df: pd.DataFrame, frozen_df: pd.DataFrame, atol: float = 1e-12) -> None:
    assert list(got_df.columns) == list(frozen_df.columns)
    assert len(got_df) == len(frozen_df)
    for col in got_df.columns:
        if pd.api.types.is_numeric_dtype(got_df[col]):
            np.testing.assert_allclose(
                got_df[col].to_numpy(dtype=np.float64),
                frozen_df[col].to_numpy(dtype=np.float64),
                rtol=0.0,
                atol=atol,
                equal_nan=True,
            )
        else:
            assert (got_df[col].astype(str).to_numpy() == frozen_df[col].astype(str).to_numpy()).all()


def test_original_coursework_files_have_unchanged_sha256() -> None:
    for filename, expected_sha in PROTECTED_ROOT_SHA256.items():
        fpath = PROJECT_ROOT / filename
        assert fpath.is_file(), f"Missing protected file: {fpath}"
        assert _sha256(fpath) == expected_sha, f"Modified protected file: {filename}"


def test_transfer_predictions_and_deterministic_eval_reproduce_frozen_outputs() -> None:
    passport = load_passport(PASSPORT_PATH)
    eval_cfg = passport.training_and_evaluation

    for enc_name in ("e5_small_v2", "bge_small_en_v1_5"):
        features_by_coll = {
            coll: load_features_parquet(COLLECTIONS_DIR / enc_name / coll / "features_top50.parquet")
            for coll in passport.collections
        }
        pdqpp_by_coll = {
            coll: load_features_parquet(COLLECTIONS_DIR / enc_name / coll / "pdqpp_grid.parquet")
            for coll in passport.collections
        }
        labels_by_coll = {
            coll: pd.read_parquet(COLLECTIONS_DIR / enc_name / coll / "eval_labels.parquet")
            for coll in passport.collections
        }
        excluded_by_coll = {
            coll: int(
                json.loads(
                    (COLLECTIONS_DIR / enc_name / coll / "collection_manifest.json").read_text("utf-8")
                )["n_excluded_empty_rq"]
            )
            for coll in passport.collections
        }

        for mode in ("loco", "sci_med_holdout"):
            folds = build_transfer_folds(passport, mode)
            repro_preds: dict[str, pd.DataFrame] = {}

            for target_coll, source_colls in folds:
                src_labels = {src: labels_by_coll[src] for src in source_colls}
                pred_df, _meta = run_transfer_prediction_fold(
                    mode=mode,
                    encoder_name=enc_name,
                    target_collection=target_coll,
                    source_collections=source_colls,
                    features_by_collection=features_by_coll,
                    pdqpp_by_collection=pdqpp_by_coll,
                    source_labels_by_collection=src_labels,
                    passport=passport,
                )
                frozen_pred = pd.read_parquet(
                    TRANSFER_DIR / mode / enc_name / "predictions" / f"{target_coll}.parquet"
                )
                _assert_frames_close(pred_df, frozen_pred)
                repro_preds[target_coll] = pred_df

            target_labels = {t: labels_by_coll[t] for t, _ in folds}
            repro_eval = evaluate_frozen_predictions(
                mode=mode,
                encoder_name=enc_name,
                predictions_by_target=repro_preds,
                eval_labels_by_target=target_labels,
                excluded_empty_rq_by_target=excluded_by_coll,
                target_coverage=float(eval_cfg["target_coverage"]),
                n_calibration_bins=int(eval_cfg["calibration_bins"]),
                bootstrap_pairs=DEFAULT_BOOTSTRAP_PAIRS,
                n_boot=2,
                seed=passport.seed,
                ci=float(eval_cfg["bootstrap_ci"]),
            )

            eval_dir = TRANSFER_DIR / mode / enc_name / "evaluation"
            for name in (
                "metrics_by_collection",
                "metrics_macro_average",
                "reliability_bins",
                "risk_coverage_curves",
            ):
                frozen_df = pd.read_parquet(eval_dir / f"{name}.parquet")
                _assert_frames_close(repro_eval[name], frozen_df)

            frozen_boot = pd.read_parquet(eval_dir / "bootstrap_comparisons.parquet")
            got_boot = repro_eval["bootstrap_comparisons"]
            for col in ("mode", "encoder", "target_collection", "comparison", "model_a", "model_b", "metric"):
                assert (got_boot[col].astype(str).to_numpy() == frozen_boot[col].astype(str).to_numpy()).all()
            np.testing.assert_allclose(
                got_boot["point_diff"].to_numpy(dtype=np.float64),
                frozen_boot["point_diff"].to_numpy(dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )


def test_paired_bootstrap_10000_exact_reproduction_scifact() -> None:
    passport = load_passport(PASSPORT_PATH)
    eval_cfg = passport.training_and_evaluation
    target_coll = "scifact"

    for enc_name in ("e5_small_v2", "bge_small_en_v1_5"):
        lbl_df = pd.read_parquet(COLLECTIONS_DIR / enc_name / target_coll / "eval_labels.parquet").copy()
        lbl_df["query_id"] = lbl_df["query_id"].astype(str)
        pred_df = pd.read_parquet(
            TRANSFER_DIR / "loco" / enc_name / "predictions" / f"{target_coll}.parquet"
        )
        preds_for_boot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for pred_name in ("B4", "B3"):
            sub = pred_df.loc[pred_df["predictor"] == pred_name, ["query_id", "risk_score", "prob"]].copy()
            sub["query_id"] = sub["query_id"].astype(str)
            joined = lbl_df[["query_id"]].merge(sub, on="query_id", how="inner", validate="one_to_one")
            preds_for_boot[pred_name] = (
                joined["risk_score"].to_numpy(dtype=np.float64),
                joined["prob"].to_numpy(dtype=np.float64),
            )

        got = paired_bootstrap_suite(
            y_true=lbl_df["error_y"].to_numpy(dtype=np.int64),
            predictions_by_model=preds_for_boot,
            query_ids=lbl_df["query_id"].tolist(),
            pairs=[("B4", "B3")],
            n_boot=int(eval_cfg["bootstrap_samples"]),
            seed=passport.seed,
            ci=float(eval_cfg["bootstrap_ci"]),
            target_coverage=float(eval_cfg["target_coverage"]),
            ndcg_at_10=lbl_df["ndcg_at_10"].to_numpy(dtype=np.float64),
        )
        frozen_all = pd.read_parquet(
            TRANSFER_DIR / "loco" / enc_name / "evaluation" / "bootstrap_comparisons.parquet"
        )
        frozen = (
            frozen_all.loc[
                (frozen_all["target_collection"] == target_coll)
                & (frozen_all["comparison"] == "B4 - B3")
            ]
            .drop(columns=["mode", "encoder", "target_collection"])
            .reset_index(drop=True)
        )
        _assert_frames_close(got, frozen)
