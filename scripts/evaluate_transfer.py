#!/usr/bin/env python3
"""Stage 4 (Phase 2 — Figure 5.1): Evaluate frozen transfer predictions against target labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from geo_qpp.config import PassportConfig, load_passport
from geo_qpp.transfer import (
    DEFAULT_BOOTSTRAP_PAIRS,
    PREDICTOR_ORDER,
    build_transfer_folds,
    evaluate_frozen_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PASSPORT_PATH = REPO_ROOT / "configs" / "experiment_passport.yaml"
COLLECTIONS_DIR = REPO_ROOT / "outputs" / "collections"
TRANSFER_DIR = REPO_ROOT / "outputs" / "transfer"


def _fmt(val: float, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_signed(val: float, digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{float(val):+.{digits}f}"


def render_transfer_report(
    passport: PassportConfig,
    results_index: dict[tuple[str, str], dict[str, pd.DataFrame]],
) -> str:
    lines: list[str] = [
        "# Сводный отчёт по проверке переноса между коллекциями (Этап 4)",
        "",
        f"- Число парных бутстреп-выборок: **{passport.training_and_evaluation['bootstrap_samples']}**, "
        f"ДИ: **{int(round(100 * passport.training_and_evaluation['bootstrap_ci']))}%**, `seed={passport.seed}`",
        f"- Целевое покрытие для селективного риска: **{passport.training_and_evaluation['target_coverage']}** ($\\lceil 0.9 N \\rceil$)",
        "- Все макро-средние рассчитаны с **одинаковыми весами коллекций** (п. 5.7).",
        "",
    ]

    mode_titles = {
        "loco": "Основной эксперимент: Leave-One-Collection-Out (6 целевых коллекций)",
        "sci_med_holdout": "Расширение (п. 5.5): одновременное исключение научных и медицинских коллекций (`scifact`, `nfcorpus`, `scidocs`)",
    }

    for mode in ("loco", "sci_med_holdout"):
        if not any(m == mode for m, _ in results_index):
            continue
        lines.extend([f"## {mode_titles[mode]}", ""])

        for enc_name in passport.encoders:
            key = (mode, enc_name)
            if key not in results_index:
                continue
            res = results_index[key]
            macro_df = res["metrics_macro_average"]
            by_coll_df = res["metrics_by_collection"]
            boot_df = res["bootstrap_comparisons"]

            lines.extend(
                [
                    f"### Энкодер `{enc_name}` (`{passport.encoders[enc_name].hf_name}`)",
                    "",
                    "#### Макро-средние по коллекциям (равные веса коллекций)",
                    "",
                    "| Предиктор | `AUROC` ↑ | `AP` ↑ | `Brier` ↓ | `Risk@0.9` ↓ | `Spearman(p, -nDCG@10)` ↑ |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for _, row in macro_df.iterrows():
                lines.append(
                    f"| `{row['predictor']}` | {_fmt(row['auroc'])} | {_fmt(row['ap'])} | "
                    f"{_fmt(row['brier'])} | {_fmt(row['risk_at_coverage'])} | "
                    f"{_fmt(row['spearman_neg_ndcg10'])} |"
                )

            lines.extend(
                [
                    "",
                    "#### По коллекциям: `B3` vs `B4` и парный бутстреп `B4 − B3` (95% ДИ)",
                    "",
                    "| Коллекция | $N$ | Доля ошибок | `B2 AUROC` | `B3 AUROC` | `B4 AUROC` | `ΔAUROC (B4−B3)` [95% ДИ] | `ΔBrier (B4−B3)` [95% ДИ] | `ΔRisk@0.9 (B4−B3)` [95% ДИ] |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            targets = list(by_coll_df["target_collection"].unique())
            for target in targets:
                sub = by_coll_df.loc[by_coll_df["target_collection"] == target].set_index("predictor")
                b_sub = boot_df.loc[
                    (boot_df["target_collection"] == target) & (boot_df["comparison"] == "B4 - B3")
                ].set_index("metric")

                auc_b = b_sub.loc["auroc"]
                br_b = b_sub.loc["brier"]
                rc_b = b_sub.loc["risk_at_coverage"]

                lines.append(
                    f"| `{target}` | {int(sub.loc['B4', 'n_queries'])} | {_fmt(sub.loc['B4', 'error_rate'])} | "
                    f"{_fmt(sub.loc['B2', 'auroc'])} | {_fmt(sub.loc['B3', 'auroc'])} | {_fmt(sub.loc['B4', 'auroc'])} | "
                    f"{_fmt_signed(auc_b['point_diff'])} [{_fmt_signed(auc_b['ci_low'])}, {_fmt_signed(auc_b['ci_high'])}] | "
                    f"{_fmt_signed(br_b['point_diff'])} [{_fmt_signed(br_b['ci_low'])}, {_fmt_signed(br_b['ci_high'])}] | "
                    f"{_fmt_signed(rc_b['point_diff'])} [{_fmt_signed(rc_b['ci_low'])}, {_fmt_signed(rc_b['ci_high'])}] |"
                )

            lines.extend(
                [
                    "",
                    "#### Детальные `AUROC` всех 8 предикторов по коллекциям",
                    "",
                    "| Коллекция | " + " | ".join(f"`{p}`" for p in PREDICTOR_ORDER) + " |",
                    "| :--- | " + " | ".join([":---:"] * len(PREDICTOR_ORDER)) + " |",
                ]
            )
            for target in targets:
                sub = by_coll_df.loc[by_coll_df["target_collection"] == target].set_index("predictor")
                vals = " | ".join(_fmt(sub.loc[p, "auroc"]) for p in PREDICTOR_ORDER)
                lines.append(f"| `{target}` | {vals} |")

            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen transfer predictions (Phase 2).")
    parser.add_argument("--mode", default="all", choices=["all", "loco", "sci_med_holdout"])
    parser.add_argument("--encoder", default="all", help="Encoder name or 'all'")
    parser.add_argument("--n-boot", type=int, default=None, help="Override bootstrap samples")
    args = parser.parse_args()

    passport = load_passport(PASSPORT_PATH)
    modes = ["loco", "sci_med_holdout"] if args.mode == "all" else [args.mode]
    encoders = list(passport.encoders.keys()) if args.encoder == "all" else [args.encoder]

    te_cfg = passport.training_and_evaluation
    n_boot = int(args.n_boot) if args.n_boot is not None else int(te_cfg["bootstrap_samples"])
    ci = float(te_cfg["bootstrap_ci"])
    target_coverage = float(te_cfg["target_coverage"])
    n_bins = int(te_cfg["calibration_bins"])

    results_index: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}

    for mode in modes:
        folds = build_transfer_folds(passport, mode)
        targets = [t for t, _ in folds]
        for enc_name in encoders:
            pred_dir = TRANSFER_DIR / mode / enc_name / "predictions"
            eval_dir = TRANSFER_DIR / mode / enc_name / "evaluation"
            eval_dir.mkdir(parents=True, exist_ok=True)

            predictions_by_target: dict[str, pd.DataFrame] = {}
            eval_labels_by_target: dict[str, pd.DataFrame] = {}
            excluded_by_target: dict[str, int] = {}

            for target in targets:
                predictions_by_target[target] = pd.read_parquet(pred_dir / f"{target}.parquet")
                cdir = COLLECTIONS_DIR / enc_name / target
                eval_labels_by_target[target] = pd.read_parquet(cdir / "eval_labels.parquet")
                manifest = json.loads((cdir / "collection_manifest.json").read_text(encoding="utf-8"))
                excluded_by_target[target] = int(manifest["n_excluded_empty_rq"])

            print(f"=== Phase 2 Evaluation: mode={mode} | encoder={enc_name} (n_boot={n_boot}) ===")
            eval_tables = evaluate_frozen_predictions(
                mode=mode,
                encoder_name=enc_name,
                predictions_by_target=predictions_by_target,
                eval_labels_by_target=eval_labels_by_target,
                excluded_empty_rq_by_target=excluded_by_target,
                target_coverage=target_coverage,
                n_calibration_bins=n_bins,
                bootstrap_pairs=DEFAULT_BOOTSTRAP_PAIRS,
                n_boot=n_boot,
                seed=passport.seed,
                ci=ci,
            )

            for table_name, df in eval_tables.items():
                df.to_parquet(eval_dir / f"{table_name}.parquet", index=False)
                if table_name in ("metrics_by_collection", "metrics_macro_average", "bootstrap_comparisons"):
                    df.to_csv(eval_dir / f"{table_name}.csv", index=False)

            macro = eval_tables["metrics_macro_average"].set_index("predictor")
            print(
                f"  Macro AUROC: B2={macro.loc['B2', 'auroc']:.4f}, B3={macro.loc['B3', 'auroc']:.4f}, "
                f"B4={macro.loc['B4', 'auroc']:.4f}, GEOM={macro.loc['GEOM_ONLY', 'auroc']:.4f}, "
                f"PDQPP={macro.loc['PDQPP', 'auroc']:.4f}"
            )
            results_index[(mode, enc_name)] = eval_tables

    report_path = TRANSFER_DIR / "transfer_summary_report.md"
    report_path.write_text(render_transfer_report(passport, results_index), encoding="utf-8")
    print(f"Saved combined transfer report to {report_path}")


if __name__ == "__main__":
    main()
