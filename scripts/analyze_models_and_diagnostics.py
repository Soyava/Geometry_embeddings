"""Analyze fitted predictor parameters, within-collection correlations, and post-hoc C selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from geo_qpp.config import load_passport
from geo_qpp.features import FEATURE_GROUPS
from geo_qpp.metrics import compute_qpp_summary, compute_reliability_bins
from geo_qpp.predictors import WeightedStandardizer, compute_equal_collection_weights
from geo_qpp.transfer import build_transfer_folds


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PASSPORT_PATH = PROJECT_ROOT / "configs" / "experiment_passport.yaml"
DEFAULT_COLLECTIONS_DIR = PROJECT_ROOT / "outputs" / "collections"
DEFAULT_TRANSFER_DIR = PROJECT_ROOT / "outputs" / "transfer"
DEFAULT_ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
DEFAULT_DIAGNOSTICS_DIR = PROJECT_ROOT / "outputs" / "diagnostics"

ENCODERS = ("e5_small_v2", "bge_small_en_v1_5")
MODES = ("loco", "sci_med_holdout")
LOGISTIC_PREDICTORS = (
    "B1_max_score",
    "B1_gap_1_2",
    "B2",
    "B3",
    "B4",
    "GEOM_ONLY",
)
DIAGNOSTIC_PREDICTORS = ("B2", "B3", "B4", "GEOM_ONLY")
PDQPP_SELECTED_COLS = ("pdqpp_k1_5_k2_10_k3_5", "pdqpp_k1_5_k2_10_k3_10")


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation, returning NaN for constant inputs."""
    if np.nanstd(x) <= 0.0 or np.nanstd(y) <= 0.0:
        return float("nan")
    res = spearmanr(x, y)
    return float(res.statistic)


def extract_model_coefficients(transfer_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract standardized weights, intercepts, selected C_reg, and PDQPP settings."""
    rows: list[dict[str, Any]] = []
    b234_fold_c: list[dict[str, Any]] = []

    for mode in MODES:
        for encoder in ENCODERS:
            models_dir = transfer_dir / mode / encoder / "models"
            for model_file in sorted(models_dir.glob("*.json")):
                payload = json.loads(model_file.read_text(encoding="utf-8"))
                target_col = str(payload["target_collection"])
                source_key = ",".join(sorted(str(c) for c in payload["source_collections"]))
                models = payload["models"]

                for pred_name in LOGISTIC_PREDICTORS:
                    m = models[pred_name]
                    best_c = float(m["best_c"])
                    intercept = float(m["intercept"])
                    if pred_name in ("B2", "B3", "B4"):
                        b234_fold_c.append(
                            {
                                "mode": mode,
                                "encoder": encoder,
                                "target_collection": target_col,
                                "source_key": source_key,
                                "predictor": pred_name,
                                "best_c": best_c,
                            }
                        )
                    for feat, coef in m["standardized_coefs"].items():
                        rows.append(
                            {
                                "mode": mode,
                                "encoder": encoder,
                                "target_collection": target_col,
                                "source_key": source_key,
                                "predictor": pred_name,
                                "feature": str(feat),
                                "standardized_coef": float(coef),
                                "intercept": intercept,
                                "best_c": best_c,
                                "pdqpp_best_col": "",
                                "pdqpp_k2": np.nan,
                                "pdqpp_k3": np.nan,
                                "pdqpp_risk_sign": np.nan,
                            }
                        )

                pm = models["PDQPP"]
                cal = pm["calibrator"]
                cal_coef = float(next(iter(cal["standardized_coefs"].values())))
                rows.append(
                    {
                        "mode": mode,
                        "encoder": encoder,
                        "target_collection": target_col,
                        "source_key": source_key,
                        "predictor": "PDQPP",
                        "feature": "pdqpp_risk_raw",
                        "standardized_coef": cal_coef,
                        "intercept": float(cal["intercept"]),
                        "best_c": float(cal["best_c"]),
                        "pdqpp_best_col": str(pm["best_col"]),
                        "pdqpp_k2": int(pm["best_k2"]),
                        "pdqpp_k3": int(pm["best_k3"]),
                        "pdqpp_risk_sign": float(pm["risk_sign"]),
                    }
                )

    coef_df = pd.DataFrame(rows)

    c_df = pd.DataFrame(b234_fold_c)
    unique_fits = c_df.drop_duplicates(subset=["mode", "encoder", "source_key", "predictor"])
    b3_c = c_df[c_df["predictor"] == "B3"].set_index(
        ["mode", "encoder", "target_collection"]
    )["best_c"]
    b4_c = c_df[c_df["predictor"] == "B4"].set_index(
        ["mode", "encoder", "target_collection"]
    )["best_c"]
    c_switches = []
    for idx in b3_c.index:
        if float(b3_c.loc[idx]) != float(b4_c.loc[idx]):
            c_switches.append(
                {
                    "mode": idx[0],
                    "encoder": idx[1],
                    "target_collection": idx[2],
                    "b3_c": float(b3_c.loc[idx]),
                    "b4_c": float(b4_c.loc[idx]),
                }
            )

    stats = {
        "b234_total_fold_evals": int(len(c_df)),
        "b234_fold_evals_c_1e4": int((c_df["best_c"] == 1e-4).sum()),
        "b234_unique_fits": int(len(unique_fits)),
        "b234_unique_fits_c_1e4": int((unique_fits["best_c"] == 1e-4).sum()),
        "b234_loco_unique_fits": int((unique_fits["mode"] == "loco").sum()),
        "b234_loco_unique_fits_c_1e4": int(
            ((unique_fits["mode"] == "loco") & (unique_fits["best_c"] == 1e-4)).sum()
        ),
        "b234_holdout_unique_fits": int((unique_fits["mode"] == "sci_med_holdout").sum()),
        "b234_holdout_unique_fits_c_1e4": int(
            (
                (unique_fits["mode"] == "sci_med_holdout")
                & (unique_fits["best_c"] == 1e-4)
            ).sum()
        ),
        "b3_vs_b4_c_switches": c_switches,
    }
    return coef_df, stats


def compute_feature_correlations(
    collections_dir: Path,
    transfer_dir: Path,
    collection_order: list[str],
) -> pd.DataFrame:
    """Compute within-collection Spearman correlations of B4 features and -PDQPP."""
    b4_features = list(FEATURE_GROUPS["B4"])
    rows: list[dict[str, Any]] = []

    for encoder in ENCODERS:
        for coll in collection_order:
            cdir = collections_dir / encoder / coll
            feat_df = pd.read_parquet(cdir / "features_top50.parquet")
            pdqpp_df = pd.read_parquet(cdir / "pdqpp_grid.parquet")
            lbl_df = pd.read_parquet(cdir / "eval_labels.parquet")

            model_path = transfer_dir / "loco" / encoder / "models" / f"{coll}.json"
            loco_meta = json.loads(model_path.read_text(encoding="utf-8"))
            selected_pdqpp_col = str(loco_meta["models"]["PDQPP"]["best_col"])
            selected_pdqpp_sign = float(loco_meta["models"]["PDQPP"]["risk_sign"])

            merged = (
                lbl_df[["query_id", "error_y", "ndcg_at_10"]]
                .merge(feat_df[["query_id", *b4_features]], on="query_id", how="inner", validate="one_to_one")
                .merge(
                    pdqpp_df[["query_id", *PDQPP_SELECTED_COLS]],
                    on="query_id",
                    how="inner",
                    validate="one_to_one",
                )
            )

            y_err = merged["error_y"].to_numpy(dtype=np.float64)
            neg_ndcg = -merged["ndcg_at_10"].to_numpy(dtype=np.float64)
            s1_vals = merged["s1"].to_numpy(dtype=np.float64)
            n_eval = int(len(merged))

            for feat in b4_features:
                vals = merged[feat].to_numpy(dtype=np.float64)
                rows.append(
                    {
                        "encoder": encoder,
                        "collection": coll,
                        "n_eval_queries": n_eval,
                        "feature": feat,
                        "risk_orientation": "raw",
                        "is_loco_selected_pdqpp": False,
                        "loco_selected_pdqpp_col": selected_pdqpp_col,
                        "spearman_error_y": _safe_spearman(vals, y_err),
                        "spearman_neg_ndcg10": _safe_spearman(vals, neg_ndcg),
                        "spearman_s1": _safe_spearman(vals, s1_vals),
                    }
                )

            for pdqpp_col in PDQPP_SELECTED_COLS:
                risk_vals = selected_pdqpp_sign * merged[pdqpp_col].to_numpy(dtype=np.float64)
                rows.append(
                    {
                        "encoder": encoder,
                        "collection": coll,
                        "n_eval_queries": n_eval,
                        "feature": f"neg_{pdqpp_col}",
                        "risk_orientation": "negated_for_risk",
                        "is_loco_selected_pdqpp": (pdqpp_col == selected_pdqpp_col),
                        "loco_selected_pdqpp_col": selected_pdqpp_col,
                        "spearman_error_y": _safe_spearman(risk_vals, y_err),
                        "spearman_neg_ndcg10": _safe_spearman(risk_vals, neg_ndcg),
                        "spearman_s1": _safe_spearman(risk_vals, s1_vals),
                    }
                )

    return pd.DataFrame(rows)


def run_posthoc_brier_c_diagnostic(
    collections_dir: Path,
    transfer_dir: Path,
) -> pd.DataFrame:
    """Isolated post-hoc check: select C_reg by minimum mean_inner_brier instead of AUROC."""
    passport = load_passport(DEFAULT_PASSPORT_PATH)
    max_iter = int(passport.training_and_evaluation["logistic_regression"]["max_iter"])
    target_cov = float(passport.training_and_evaluation["target_coverage"])
    n_bins = int(passport.training_and_evaluation["calibration_bins"])

    rows: list[dict[str, Any]] = []

    for encoder in ENCODERS:
        feat_by_coll: dict[str, pd.DataFrame] = {}
        lbl_by_coll: dict[str, pd.DataFrame] = {}
        for coll in passport.collections:
            cdir = collections_dir / encoder / coll
            feat_by_coll[coll] = pd.read_parquet(cdir / "features_top50.parquet")
            lbl_by_coll[coll] = pd.read_parquet(cdir / "eval_labels.parquet")

        for mode in MODES:
            primary_metrics = pd.read_parquet(
                transfer_dir / mode / encoder / "evaluation" / "metrics_by_collection.parquet"
            )
            primary_bins = pd.read_parquet(
                transfer_dir / mode / encoder / "evaluation" / "reliability_bins.parquet"
            )
            folds = build_transfer_folds(passport, mode=mode)

            for target_coll, source_colls in folds:
                model_meta = json.loads(
                    (transfer_dir / mode / encoder / "models" / f"{target_coll}.json").read_text(
                        encoding="utf-8"
                    )
                )

                source_frames = []
                for sc in source_colls:
                    m_df = feat_by_coll[sc].merge(
                        lbl_by_coll[sc][["query_id", "error_y"]],
                        on="query_id",
                        how="inner",
                        validate="one_to_one",
                    )
                    source_frames.append(m_df)
                source_df = pd.concat(source_frames, ignore_index=True)

                target_lbl = lbl_by_coll[target_coll].sort_values("query_id").reset_index(drop=True)
                target_df = target_lbl[["query_id", "error_y", "ndcg_at_10"]].merge(
                    feat_by_coll[target_coll],
                    on="query_id",
                    how="inner",
                    validate="one_to_one",
                )
                y_true = target_df["error_y"].to_numpy(dtype=np.int64)
                ndcg10 = target_df["ndcg_at_10"].to_numpy(dtype=np.float64)
                qids = target_df["query_id"].astype(str).tolist()

                w_all = compute_equal_collection_weights(
                    source_df["collection"].astype(str).tolist()
                )
                y_all = source_df["error_y"].to_numpy(dtype=np.int64)

                for pred_name in DIAGNOSTIC_PREDICTORS:
                    fcols = list(FEATURE_GROUPS[pred_name])
                    inner_cv = model_meta["models"][pred_name]["inner_cv"]
                    primary_c = float(model_meta["models"][pred_name]["best_c"])

                    best_brier_rec = min(
                        inner_cv, key=lambda rec: (float(rec["mean_inner_brier"]), float(rec["C"]))
                    )
                    brier_c = float(best_brier_rec["C"])

                    x_all = source_df[fcols].to_numpy(dtype=np.float64)
                    std = WeightedStandardizer().fit(x_all, sample_weight=w_all)
                    clf = LogisticRegression(C=brier_c, solver="lbfgs", max_iter=max_iter)
                    clf.fit(std.transform(x_all), y_all, sample_weight=w_all)

                    x_tgt = target_df[fcols].to_numpy(dtype=np.float64)
                    p_brier = clf.predict_proba(std.transform(x_tgt))[:, 1].astype(np.float64)

                    post_summary = compute_qpp_summary(
                        y_true=y_true,
                        p_pred=p_brier,
                        query_ids=qids,
                        ndcg_at_10=ndcg10,
                        target_coverage=target_cov,
                    )
                    post_bins = compute_reliability_bins(y_true, p_brier, n_bins=n_bins)
                    post_nonempty_bins = int((post_bins["count"] > 0).sum())

                    prim_row = primary_metrics[
                        (primary_metrics["target_collection"] == target_coll)
                        & (primary_metrics["predictor"] == pred_name)
                    ].iloc[0]
                    prim_nonempty_bins = int(
                        (
                            (primary_bins["target_collection"] == target_coll)
                            & (primary_bins["predictor"] == pred_name)
                            & (primary_bins["count"] > 0)
                        ).sum()
                    )

                    rows.append(
                        {
                            "mode": mode,
                            "encoder": encoder,
                            "target_collection": target_coll,
                            "predictor": pred_name,
                            "n_queries": int(len(y_true)),
                            "n_errors": int(np.sum(y_true)),
                            "error_rate": float(np.mean(y_true)),
                            "primary_c": primary_c,
                            "brier_selected_c": brier_c,
                            "primary_auroc": float(prim_row["auroc"]),
                            "posthoc_auroc": float(post_summary["auroc"]),
                            "delta_auroc": float(post_summary["auroc"] - prim_row["auroc"]),
                            "primary_brier": float(prim_row["brier"]),
                            "posthoc_brier": float(post_summary["brier"]),
                            "delta_brier": float(post_summary["brier"] - prim_row["brier"]),
                            "primary_risk_at_09": float(prim_row["risk_at_coverage"]),
                            "posthoc_risk_at_09": float(post_summary["risk_at_coverage"]),
                            "delta_risk_at_09": float(
                                post_summary["risk_at_coverage"] - prim_row["risk_at_coverage"]
                            ),
                            "actual_coverage": float(prim_row["actual_coverage"]),
                            "primary_nonempty_bins": prim_nonempty_bins,
                            "posthoc_nonempty_bins": post_nonempty_bins,
                        }
                    )

    return pd.DataFrame(rows)


def render_coefficients_markdown(coef_df: pd.DataFrame, stats: dict[str, Any]) -> str:
    """Format concise Russian summary of fitted model weights and C_reg selections."""
    lines = [
        "# Сводка параметров обученных моделей (основной протокол)",
        "",
        "## Выбор силы регуляризации C_reg для многомерных групп B2–B4",
        "",
        f"- Всего фолд-оценок (`B2–B4`, `loco` + `sci_med_holdout`, оба энкодера): **{stats['b234_total_fold_evals']}**, из них `C_reg = 10^-4` выбрано в **{stats['b234_fold_evals_c_1e4']}** случаях.",
        f"- Уникальных обучений (с учётом того, что три целевые коллекции `sci_med_holdout` делят одну обученную модель): **{stats['b234_unique_fits']}**, из них `C_reg = 10^-4` выбрано в **{stats['b234_unique_fits_c_1e4']}** случаях (`{stats['b234_loco_unique_fits_c_1e4']}/{stats['b234_loco_unique_fits']}` в `loco` и `{stats['b234_holdout_unique_fits_c_1e4']}/{stats['b234_holdout_unique_fits']}` в `sci_med_holdout`).",
        f"- Переключения `C_reg` между `B3` и `B4` зафиксированы ровно в **{len(stats['b3_vs_b4_c_switches'])}** фолдах:",
    ]
    for sw in stats["b3_vs_b4_c_switches"]:
        lines.append(
            f"  - `{sw['mode']}` / `{sw['encoder']}` / `{sw['target_collection']}`: "
            f"`B3 C_reg = {sw['b3_c']:g}`, `B4 C_reg = {sw['b4_c']:g}`."
        )

    lines.extend(
        [
            "",
            "## Устойчивость знаков стандартизованных коэффициентов в B4 (режим LOCO, 6 фолдов на энкодер)",
            "",
            "| Энкодер | Признак | Средний вес | Мин. | Макс. | Положит. знаков (из 6) | Отрицат. знаков (из 6) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    b4_loco = coef_df[(coef_df["mode"] == "loco") & (coef_df["predictor"] == "B4")]
    for encoder in ENCODERS:
        sub_enc = b4_loco[b4_loco["encoder"] == encoder]
        for feat in FEATURE_GROUPS["B4"]:
            vals = sub_enc[sub_enc["feature"] == feat]["standardized_coef"].to_numpy()
            n_pos = int(np.sum(vals > 0))
            n_neg = int(np.sum(vals < 0))
            lines.append(
                f"| `{encoder}` | `{feat}` | {vals.mean():+.5f} | {vals.min():+.5f} | "
                f"{vals.max():+.5f} | {n_pos} | {n_neg} |"
            )

    lines.extend(
        [
            "",
            "## Параметры PDQPP по фолдам LOCO",
            "",
            "| Энкодер | Целевая коллекция | `best_col` | `k2` | `k3` | `risk_sign` | Калибратор `C_reg` | Вес калибратора |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    pdqpp_loco = coef_df[(coef_df["mode"] == "loco") & (coef_df["predictor"] == "PDQPP")]
    for _, row in pdqpp_loco.iterrows():
        lines.append(
            f"| `{row['encoder']}` | `{row['target_collection']}` | `{row['pdqpp_best_col']}` | "
            f"{int(row['pdqpp_k2'])} | {int(row['pdqpp_k3'])} | {row['pdqpp_risk_sign']:+.1f} | "
            f"{row['best_c']:g} | {row['standardized_coef']:+.4f} |"
        )

    return "\n".join(lines) + "\n"


def render_correlations_markdown(corr_df: pd.DataFrame) -> str:
    """Format within-collection Spearman correlation summary for key features."""
    lines = [
        "# Внутриколлекционные ранговые корреляции признаков (Спирмен)",
        "",
        "Для `PDQPP` приведены обращённые по знаку оценки риска (`-pdqpp`), чтобы положительная корреляция "
        "соответствовала росту вероятности ошибки `Y(q) = 1` и росту `-nDCG@10`.",
        "",
    ]
    focus_features = [
        "s1",
        "gap_1_2",
        "gap_1_10",
        "std_top10",
        "coherence",
        "pairwise_sim_var",
        "erank_norm",
        "pc1_share",
        "neg_pdqpp_k1_5_k2_10_k3_5",
        "neg_pdqpp_k1_5_k2_10_k3_10",
    ]
    for encoder in ENCODERS:
        lines.append(f"## Энкодер `{encoder}`: Spearman(признак, Y(q))")
        lines.append("")
        sub = corr_df[corr_df["encoder"] == encoder]
        colls = sub["collection"].unique().tolist()
        header = "| Признак | " + " | ".join(f"`{c}`" for c in colls) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in colls) + " |"
        lines.extend([header, sep])
        for feat in focus_features:
            fsub = sub[sub["feature"] == feat].set_index("collection")
            vals = [f"{float(fsub.loc[c, 'spearman_error_y']):+.4f}" for c in colls]
            lines.append(f"| `{feat}` | " + " | ".join(vals) + " |")
        lines.append("")
    return "\n".join(lines)


def render_diagnostic_markdown(diag_df: pd.DataFrame) -> str:
    """Format isolated post-hoc C_reg selection sensitivity report."""
    lines = [
        "# Дополнительная (post-hoc) диагностика выбора C_reg по внутреннему Brier Score",
        "",
        "Данная проверка выполнена строго вне основного протокола (без изменения `outputs/transfer/`) "
        "для количественной оценки эффекта сжатия вероятностей при отборе `C_reg` по внутреннему `AUROC`.",
        "",
        "## Макро-средние с равными весами коллекций",
        "",
        "| Режим | Энкодер | Предиктор | `AUROC` (осн.) | `AUROC` (Brier-CV) | `ΔAUROC` | `BS` (осн.) | `BS` (Brier-CV) | `ΔBS` | `Risk@0,9` (осн.) | `Risk@0,9` (Brier-CV) | Непуст. корз. (осн. → Brier-CV) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    grouped = (
        diag_df.groupby(["mode", "encoder", "predictor"], sort=False)[
            [
                "primary_auroc",
                "posthoc_auroc",
                "delta_auroc",
                "primary_brier",
                "posthoc_brier",
                "delta_brier",
                "primary_risk_at_09",
                "posthoc_risk_at_09",
                "primary_nonempty_bins",
                "posthoc_nonempty_bins",
            ]
        ]
        .mean()
        .reset_index()
    )
    for _, r in grouped.iterrows():
        lines.append(
            f"| `{r['mode']}` | `{r['encoder']}` | `{r['predictor']}` | "
            f"{r['primary_auroc']:.4f} | {r['posthoc_auroc']:.4f} | {r['delta_auroc']:+.4f} | "
            f"{r['primary_brier']:.4f} | {r['posthoc_brier']:.4f} | {r['delta_brier']:+.4f} | "
            f"{r['primary_risk_at_09']:.4f} | {r['posthoc_risk_at_09']:.4f} | "
            f"{r['primary_nonempty_bins']:.1f} → {r['posthoc_nonempty_bins']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Сравнение `B4 − B3` на целевых коллекциях при отборе `C_reg` по внутреннему Brier Score (LOCO)",
            "",
            "| Энкодер | Коллекция | `B3 C` (Brier-CV) | `B4 C` (Brier-CV) | `ΔAUROC (B4−B3)` | `ΔBS (B4−B3)` | `ΔRisk@0,9 (B4−B3)` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    loco_d = diag_df[diag_df["mode"] == "loco"]
    for encoder in ENCODERS:
        e_sub = loco_d[loco_d["encoder"] == encoder]
        for coll in e_sub["target_collection"].unique():
            r3 = e_sub[(e_sub["target_collection"] == coll) & (e_sub["predictor"] == "B3")].iloc[0]
            r4 = e_sub[(e_sub["target_collection"] == coll) & (e_sub["predictor"] == "B4")].iloc[0]
            lines.append(
                f"| `{encoder}` | `{coll}` | {r3['brier_selected_c']:g} | {r4['brier_selected_c']:g} | "
                f"{r4['posthoc_auroc'] - r3['posthoc_auroc']:+.4f} | "
                f"{r4['posthoc_brier'] - r3['posthoc_brier']:+.4f} | "
                f"{r4['posthoc_risk_at_09'] - r3['posthoc_risk_at_09']:+.4f} |"
            )
    return "\n".join(lines) + "\n"


def run_all_analyses(
    collections_dir: Path = DEFAULT_COLLECTIONS_DIR,
    transfer_dir: Path = DEFAULT_TRANSFER_DIR,
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    diagnostics_dir: Path = DEFAULT_DIAGNOSTICS_DIR,
) -> dict[str, Any]:
    """Execute model weight summary, feature correlations, and post-hoc C_reg diagnostic."""
    passport = load_passport(DEFAULT_PASSPORT_PATH)
    collection_order = list(passport.collections.keys())

    analysis_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    coef_df, c_stats = extract_model_coefficients(transfer_dir)
    coef_df.to_csv(analysis_dir / "model_coefficients_summary.csv", index=False)
    coef_df.to_parquet(analysis_dir / "model_coefficients_summary.parquet", index=False)
    (analysis_dir / "model_coefficients_summary.md").write_text(
        render_coefficients_markdown(coef_df, c_stats), encoding="utf-8"
    )

    corr_df = compute_feature_correlations(collections_dir, transfer_dir, collection_order)
    corr_df.to_csv(analysis_dir / "feature_correlations_by_collection.csv", index=False)
    corr_df.to_parquet(analysis_dir / "feature_correlations_by_collection.parquet", index=False)
    (analysis_dir / "feature_correlations_by_collection.md").write_text(
        render_correlations_markdown(corr_df), encoding="utf-8"
    )

    diag_df = run_posthoc_brier_c_diagnostic(collections_dir, transfer_dir)
    diag_df.to_csv(diagnostics_dir / "calibration_c_selection_sensitivity.csv", index=False)
    diag_df.to_parquet(diagnostics_dir / "calibration_c_selection_sensitivity.parquet", index=False)
    (diagnostics_dir / "calibration_c_selection_sensitivity.md").write_text(
        render_diagnostic_markdown(diag_df), encoding="utf-8"
    )

    return {
        "n_coef_rows": int(len(coef_df)),
        "n_corr_rows": int(len(corr_df)),
        "n_diag_rows": int(len(diag_df)),
        "c_stats": c_stats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze fitted transfer models, within-collection correlations, and post-hoc C selection."
    )
    parser.add_argument("--collections-dir", type=Path, default=DEFAULT_COLLECTIONS_DIR)
    parser.add_argument("--transfer-dir", type=Path, default=DEFAULT_TRANSFER_DIR)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_DIAGNOSTICS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_all_analyses(
        collections_dir=args.collections_dir,
        transfer_dir=args.transfer_dir,
        analysis_dir=args.analysis_dir,
        diagnostics_dir=args.diagnostics_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
