#!/usr/bin/env python3
"""Stage 4 (Phase 1 — Figure 5.1): Fit predictors on source collections & freeze target predictions.

STRICT TARGET-LABEL ISOLATION:
For every target collection `target`, this script NEVER opens or reads
`outputs/collections/<encoder>/<target>/eval_labels.parquet`. Target labels are opened ONLY in
the separate evaluation script `scripts/evaluate_transfer.py` after predictions are saved to disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from geo_qpp.artifacts import load_features_parquet
from geo_qpp.config import load_passport
from geo_qpp.transfer import build_transfer_folds, run_transfer_prediction_fold

REPO_ROOT = Path(__file__).resolve().parents[1]
PASSPORT_PATH = REPO_ROOT / "configs" / "experiment_passport.yaml"
COLLECTIONS_DIR = REPO_ROOT / "outputs" / "collections"
TRANSFER_DIR = REPO_ROOT / "outputs" / "transfer"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate target-isolated transfer predictions.")
    parser.add_argument("--mode", default="all", choices=["all", "loco", "sci_med_holdout"])
    parser.add_argument("--encoder", default="all", help="Encoder name or 'all'")
    args = parser.parse_args()

    passport = load_passport(PASSPORT_PATH)
    modes = ["loco", "sci_med_holdout"] if args.mode == "all" else [args.mode]
    encoders = list(passport.encoders.keys()) if args.encoder == "all" else [args.encoder]

    for enc_name in encoders:
        if enc_name not in passport.encoders:
            raise ValueError(f"Unknown encoder {enc_name!r}")

        # Load non-label feature tables for all collections
        features_by_coll: dict[str, pd.DataFrame] = {}
        pdqpp_by_coll: dict[str, pd.DataFrame] = {}
        for coll_name in passport.collections:
            cdir = COLLECTIONS_DIR / enc_name / coll_name
            features_by_coll[coll_name] = load_features_parquet(cdir / "features_top50.parquet")
            pdqpp_by_coll[coll_name] = load_features_parquet(cdir / "pdqpp_grid.parquet")

        for mode in modes:
            folds = build_transfer_folds(passport, mode)
            pred_dir = TRANSFER_DIR / mode / enc_name / "predictions"
            model_dir = TRANSFER_DIR / mode / enc_name / "models"
            pred_dir.mkdir(parents=True, exist_ok=True)
            model_dir.mkdir(parents=True, exist_ok=True)

            print(f"=== Phase 1 Predictions: mode={mode} | encoder={enc_name} ({len(folds)} folds) ===")
            for target_coll, source_colls in folds:
                # Strictly load eval_labels ONLY for source collections (NEVER target_coll!)
                assert target_coll not in source_colls
                source_labels = {
                    src: pd.read_parquet(COLLECTIONS_DIR / enc_name / src / "eval_labels.parquet")
                    for src in source_colls
                }
                pred_df, fold_meta = run_transfer_prediction_fold(
                    mode=mode,
                    encoder_name=enc_name,
                    target_collection=target_coll,
                    source_collections=source_colls,
                    features_by_collection=features_by_coll,
                    pdqpp_by_collection=pdqpp_by_coll,
                    source_labels_by_collection=source_labels,
                    passport=passport,
                )
                out_pred_path = pred_dir / f"{target_coll}.parquet"
                out_meta_path = model_dir / f"{target_coll}.json"
                pred_df.to_parquet(out_pred_path, index=False)
                out_meta_path.write_text(json.dumps(fold_meta, ensure_ascii=False, indent=2), encoding="utf-8")

                b3_c = fold_meta["models"]["B3"]["best_c"]
                b4_c = fold_meta["models"]["B4"]["best_c"]
                pdq = fold_meta["models"]["PDQPP"]
                print(
                    f"  [target={target_coll}] frozen {len(pred_df)} prediction rows | "
                    f"B3 C={b3_c}, B4 C={b4_c}, PDQPP=(k2={pdq['best_k2']}, k3={pdq['best_k3']}, sign={pdq['risk_sign']})"
                )


if __name__ == "__main__":
    main()
