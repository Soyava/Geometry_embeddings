"""Verify every table cell and key quantitative claim in docs/chapters/*.md against outputs/."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from geo_qpp.config import load_passport


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAPTERS_DIR = PROJECT_ROOT / "docs" / "chapters"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_PASSPORT_PATH = PROJECT_ROOT / "configs" / "experiment_passport.yaml"

ENC_ALIAS = {
    "E5": "e5_small_v2",
    "E5-small-v2": "e5_small_v2",
    "BGE": "bge_small_en_v1_5",
    "BGE-small-en-v1.5": "bge_small_en_v1_5",
}

COLL_ALIAS = {
    "SciFact": "scifact",
    "NFCorpus": "nfcorpus",
    "FiQA": "fiqa",
    "FiQA-2018": "fiqa",
    "ArguAna": "arguana",
    "SCIDOCS": "scidocs",
    "CQADupStack": "cqadupstack_android",
    "CQADupStack Android": "cqadupstack_android",
}

PRED_ALIAS = {
    "B0": "B0",
    "B1 ($s_1$)": "B1_max_score",
    "B1 ($s_1 - s_2$)": "B1_gap_1_2",
    "B2": "B2",
    "B3": "B3",
    "B4": "B4",
    "`GEOM_ONLY`": "GEOM_ONLY",
    "GEOM_ONLY": "GEOM_ONLY",
    "`GEOM`": "GEOM_ONLY",
    "PDQPP": "PDQPP",
}

FEAT_ALIAS = {
    "$s_1$": "s1",
    "$\\sigma_{10}$": "std_top10",
    "$C(q)$": "coherence",
    "$V(q)$": "pairwise_sim_var",
    "$e_r(q)$": "erank_norm",
    "$h(q)$": "pc1_share",
}


def parse_ru_number(raw: str) -> float:
    """Parse a Russian-formatted number (decimal comma, typographic minus, space separators)."""
    cleaned = (
        raw.strip()
        .strip("`")
        .replace("\u2212", "-")
        .replace("\u2013", "-")
        .replace("\u2009", "")
        .replace("\u00a0", "")
        .replace(" ", "")
        .replace(",", ".")
    )
    return float(cleaned)


def parse_ci_cell(raw: str) -> tuple[float, float, float]:
    """Parse 'point [low; high]' cell into three floats."""
    m = re.match(
        r"^\s*([+\-\u2212]?\d+[,.]\d+)\s*\[\s*([+\-\u2212]?\d+[,.]\d+)\s*;\s*([+\-\u2212]?\d+[,.]\d+)\s*\]\s*$",
        raw.strip(),
    )
    if not m:
        raise ValueError(f"Cannot parse CI cell: {raw!r}")
    return (
        parse_ru_number(m.group(1)),
        parse_ru_number(m.group(2)),
        parse_ru_number(m.group(3)),
    )


def extract_markdown_tables(md_text: str) -> dict[str, list[dict[str, str]]]:
    """Parse all captioned Markdown tables keyed by table number (e.g. '7.1')."""
    tables: dict[str, list[dict[str, str]]] = {}
    lines = md_text.splitlines()
    idx = 0
    cap_re = re.compile(r"^\*\*Таблица\s+(\d+\.\d+):\*\*")
    while idx < len(lines):
        m = cap_re.match(lines[idx].strip())
        if not m:
            idx += 1
            continue
        table_id = m.group(1)
        idx += 1
        while idx < len(lines) and not lines[idx].strip().startswith("|"):
            idx += 1
        if idx + 1 >= len(lines):
            break
        headers = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
        idx += 2  # skip header and separator row
        rows: list[dict[str, str]] = []
        while idx < len(lines) and lines[idx].strip().startswith("|"):
            cells = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
            if len(cells) != len(headers):
                raise ValueError(
                    f"Table {table_id} row column mismatch: {len(cells)} vs {len(headers)}"
                )
            rows.append(dict(zip(headers, cells, strict=True)))
            idx += 1
        tables[table_id] = rows
    return tables


def _assert_close(
    errors: list[str],
    context: str,
    observed: float,
    expected: float,
    tol: float,
) -> None:
    if not (math.isfinite(observed) and math.isfinite(expected)):
        errors.append(f"{context}: non-finite comparison observed={observed}, expected={expected}")
        return
    if abs(observed - expected) > tol:
        errors.append(
            f"{context}: observed={observed:.6f}, expected={expected:.6f}, "
            f"diff={abs(observed - expected):.6e} > tol={tol:.6e}"
        )


def verify_all_chapters(
    chapters_dir: Path = DEFAULT_CHAPTERS_DIR,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    passport_path: Path = DEFAULT_PASSPORT_PATH,
) -> dict[str, Any]:
    """Run exhaustive numeric consistency checks on Chapters 6, 7, Conclusion, and Abstract."""
    ch6_text = (chapters_dir / "06_implementation.md").read_text(encoding="utf-8")
    ch7_text = (chapters_dir / "07_results.md").read_text(encoding="utf-8")
    ch8_text = (chapters_dir / "08_conclusion_and_abstract.md").read_text(encoding="utf-8")

    t6 = extract_markdown_tables(ch6_text)
    t7 = extract_markdown_tables(ch7_text)

    errors: list[str] = []
    checks = 0

    passport = load_passport(passport_path)
    overview = pd.read_parquet(outputs_dir / "collections" / "retrieval_overview.parquet")
    coef_df = pd.read_parquet(outputs_dir / "analysis" / "model_coefficients_summary.parquet")
    corr_df = pd.read_parquet(outputs_dir / "analysis" / "feature_correlations_by_collection.parquet")
    diag_df = pd.read_parquet(outputs_dir / "diagnostics" / "calibration_c_selection_sensitivity.parquet")
    case_df = pd.read_parquet(outputs_dir / "analysis" / "case_studies_queries.parquet")

    eval_tables: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}
    for mode in ("loco", "sci_med_holdout"):
        for enc in ("e5_small_v2", "bge_small_en_v1_5"):
            ev_dir = outputs_dir / "transfer" / mode / enc / "evaluation"
            eval_tables[(mode, enc)] = {
                "by_col": pd.read_parquet(ev_dir / "metrics_by_collection.parquet"),
                "macro": pd.read_parquet(ev_dir / "metrics_macro_average.parquet"),
                "boot": pd.read_parquet(ev_dir / "bootstrap_comparisons.parquet"),
            }

    # --- Table 6.2: pinned SHA prefixes ---
    assert "6.2" in t6, "Missing Table 6.2"
    sha_expected = {
        "SciFact": (
            passport.collections["scifact"].dataset_revision[:12],
            passport.collections["scifact"].qrels_revision[:12],
        ),
        "NFCorpus": (
            passport.collections["nfcorpus"].dataset_revision[:12],
            passport.collections["nfcorpus"].qrels_revision[:12],
        ),
        "FiQA-2018": (
            passport.collections["fiqa"].dataset_revision[:12],
            passport.collections["fiqa"].qrels_revision[:12],
        ),
        "ArguAna": (
            passport.collections["arguana"].dataset_revision[:12],
            passport.collections["arguana"].qrels_revision[:12],
        ),
        "SCIDOCS": (
            passport.collections["scidocs"].dataset_revision[:12],
            passport.collections["scidocs"].qrels_revision[:12],
        ),
        "CQADupStack Android": (
            passport.collections["cqadupstack_android"].dataset_revision[:12],
            passport.collections["cqadupstack_android"].qrels_revision[:12],
        ),
        "E5-small-v2": (passport.encoders["e5_small_v2"].revision[:12],),
        "BGE-small-en-v1.5": (passport.encoders["bge_small_en_v1_5"].revision[:12],),
    }
    for row in t6["6.2"]:
        res_name = row["Ресурс"]
        rev_cell = row["Ревизия (первые 12 символов SHA)"]
        for key, shas in sha_expected.items():
            if res_name.startswith(key):
                for sha_pref in shas:
                    checks += 1
                    if sha_pref not in rev_cell:
                        errors.append(f"Table 6.2 {res_name}: missing SHA prefix {sha_pref}")

    # --- Table 7.1: retrieval overview ---
    assert "7.1" in t7 and len(t7["7.1"]) == 12, "Table 7.1 must have 12 rows"
    for row in t7["7.1"]:
        enc = ENC_ALIAS[row["Энкодер"]]
        coll = COLL_ALIAS[row["Коллекция"]]
        ref = overview[(overview["encoder"] == enc) & (overview["collection"] == coll)].iloc[0]
        for md_col, ref_col, tol in [
            ("Документов", "n_documents", 0.0),
            ("Тест. запросов", "n_test_queries", 0.0),
            ("Искл. $R(q)=\\varnothing$", "n_excluded_empty_rq", 0.0),
            ("Оценено $N$", "n_eval_queries", 0.0),
            ("Ошибок", "n_errors", 0.0),
            ("Доля ошибок", "error_rate", 0.5001e-4),
            ("$\\mathrm{nDCG@10}$", "mean_ndcg_at_10", 0.5001e-4),
        ]:
            checks += 1
            _assert_close(
                errors,
                f"Table 7.1 {enc}/{coll}/{md_col}",
                parse_ru_number(row[md_col]),
                float(ref[ref_col]),
                tol,
            )

    # --- Table 7.2: LOCO macro ranking metrics ---
    assert "7.2" in t7 and len(t7["7.2"]) == 8, "Table 7.2 must have 8 rows"
    for row in t7["7.2"]:
        pred = PRED_ALIAS[row["Предиктор"]]
        for enc_label, enc_key in [("E5", "e5_small_v2"), ("BGE", "bge_small_en_v1_5")]:
            ma = eval_tables[("loco", enc_key)]["macro"]
            ref = ma[ma["predictor"] == pred].iloc[0]
            for md_suffix, ref_col in [("`AUROC`", "auroc"), ("`AP`", "ap")]:
                checks += 1
                _assert_close(
                    errors,
                    f"Table 7.2 {enc_key}/{pred}/{ref_col}",
                    parse_ru_number(row[f"{enc_label} {md_suffix}"]),
                    float(ref[ref_col]),
                    0.5001e-4,
                )
            sp_cell = row[f"{enc_label} Спирмен"]
            checks += 1
            if pred == "B0":
                if sp_cell != "—" or not pd.isna(ref["spearman_neg_ndcg10"]):
                    errors.append(f"Table 7.2 {enc_key}/B0 Spearman must be '—' for NaN")
            else:
                _assert_close(
                    errors,
                    f"Table 7.2 {enc_key}/{pred}/spearman",
                    parse_ru_number(sp_cell),
                    float(ref["spearman_neg_ndcg10"]),
                    0.5001e-4,
                )

    # --- Table 7.3: LOCO per-collection AUROC + bootstrap CI ---
    assert "7.3" in t7 and len(t7["7.3"]) == 12, "Table 7.3 must have 12 rows"
    for row in t7["7.3"]:
        enc = ENC_ALIAS[row["Энкодер"]]
        coll = COLL_ALIAS[row["Коллекция"]]
        by_col = eval_tables[("loco", enc)]["by_col"]
        boot = eval_tables[("loco", enc)]["boot"]
        ref_b4 = by_col[(by_col["target_collection"] == coll) & (by_col["predictor"] == "B4")].iloc[0]
        for md_col, ref_col, tol in [
            ("$N$", "n_queries", 0.0),
            ("Ошибок", "n_errors", 0.0),
            ("Доля ош.", "error_rate", 0.5001e-4),
        ]:
            checks += 1
            _assert_close(errors, f"Table 7.3 {enc}/{coll}/{md_col}", parse_ru_number(row[md_col]), float(ref_b4[ref_col]), tol)
        for md_col, pred_key in [
            ("B1 ($s_1$)", "B1_max_score"),
            ("B2", "B2"),
            ("B3", "B3"),
            ("B4", "B4"),
            ("`GEOM`", "GEOM_ONLY"),
            ("PDQPP", "PDQPP"),
        ]:
            ref_p = by_col[(by_col["target_collection"] == coll) & (by_col["predictor"] == pred_key)].iloc[0]
            checks += 1
            _assert_close(errors, f"Table 7.3 {enc}/{coll}/{pred_key}", parse_ru_number(row[md_col]), float(ref_p["auroc"]), 0.5001e-4)
        pt, lo, hi = parse_ci_cell(row["$\\Delta\\mathrm{AUROC}$ (B4 − B3) [95% ДИ]"])
        ref_b = boot[(boot["target_collection"] == coll) & (boot["comparison"] == "B4 - B3") & (boot["metric"] == "auroc")].iloc[0]
        for tag, obs, exp in [("pt", pt, ref_b["point_diff"]), ("lo", lo, ref_b["ci_low"]), ("hi", hi, ref_b["ci_high"])]:
            checks += 1
            _assert_close(errors, f"Table 7.3 {enc}/{coll}/boot_{tag}", obs, float(exp), 0.5001e-4)

    # --- Table 7.4: sci_med_holdout ranking ---
    assert "7.4" in t7 and len(t7["7.4"]) == 18, "Table 7.4 must have 18 rows"
    for row in t7["7.4"]:
        enc = ENC_ALIAS[row["Энкодер"]]
        slice_lbl = row["Срез / Предиктор"]
        ma = eval_tables[("sci_med_holdout", enc)]["macro"]
        by_col = eval_tables[("sci_med_holdout", enc)]["by_col"]
        boot = eval_tables[("sci_med_holdout", enc)]["boot"]
        if slice_lbl.startswith("Макро"):
            pred = PRED_ALIAS[slice_lbl.split(":", 1)[1].strip()]
            ref = ma[ma["predictor"] == pred].iloc[0]
            for md_col, ref_col, tol in [
                ("$N$", "total_queries", 0.0),
                ("Ошибок", "total_errors", 0.0),
                ("Доля ош.", "error_rate", 0.5001e-4),
                ("`AUROC`", "auroc", 0.5001e-4),
                ("`AP`", "ap", 0.5001e-4),
            ]:
                checks += 1
                _assert_close(errors, f"Table 7.4 macro {enc}/{pred}/{ref_col}", parse_ru_number(row[md_col]), float(ref[ref_col]), tol)
            checks += 1
            if pred == "B0":
                if row["Спирмен"] != "—" or not pd.isna(ref["spearman_neg_ndcg10"]):
                    errors.append(f"Table 7.4 {enc}/B0 Spearman must be '—'")
            else:
                _assert_close(errors, f"Table 7.4 macro {enc}/{pred}/spearman", parse_ru_number(row["Спирмен"]), float(ref["spearman_neg_ndcg10"]), 0.5001e-4)
        else:
            coll_name = slice_lbl.split("(")[0].strip()
            coll = COLL_ALIAS[coll_name]
            ref_b3 = by_col[(by_col["target_collection"] == coll) & (by_col["predictor"] == "B3")].iloc[0]
            ref_b4 = by_col[(by_col["target_collection"] == coll) & (by_col["predictor"] == "B4")].iloc[0]
            a3_s, a4_s = [x.strip() for x in row["`AUROC`"].split("/")]
            checks += 2
            _assert_close(errors, f"Table 7.4 {enc}/{coll}/B3", parse_ru_number(a3_s), float(ref_b3["auroc"]), 0.5001e-4)
            _assert_close(errors, f"Table 7.4 {enc}/{coll}/B4", parse_ru_number(a4_s), float(ref_b4["auroc"]), 0.5001e-4)
            pt, lo, hi = parse_ci_cell(row["$\\Delta\\mathrm{AUROC}$ (B4 − B3) [95% ДИ]"])
            ref_b = boot[(boot["target_collection"] == coll) & (boot["comparison"] == "B4 - B3") & (boot["metric"] == "auroc")].iloc[0]
            for tag, obs, exp in [("pt", pt, ref_b["point_diff"]), ("lo", lo, ref_b["ci_low"]), ("hi", hi, ref_b["ci_high"])]:
                checks += 1
                _assert_close(errors, f"Table 7.4 {enc}/{coll}/boot_{tag}", obs, float(exp), 0.5001e-4)

    # --- Tables 7.5 (Brier) & 7.6 (Risk@0.9 + actual_coverage) ---
    for table_id, metric_col, ci_col_name in [
        ("7.5", "brier", "$\\Delta BS$ (B4 − B3) [95% ДИ]"),
        ("7.6", "risk_at_coverage", "$\\Delta\\mathrm{Risk@0{,}9}$ (B4 − B3) [95% ДИ]"),
    ]:
        assert table_id in t7 and len(t7[table_id]) == 16, f"Table {table_id} must have 16 rows"
        for row in t7[table_id]:
            enc = ENC_ALIAS[row["Энкодер"]]
            scope = row["Коллекция / Режим"]
            if scope.startswith("Макро LOCO"):
                mode = "loco"
                ma = eval_tables[(mode, enc)]["macro"]
                ref_b4 = ma[ma["predictor"] == "B4"].iloc[0]
                ref_b3 = ma[ma["predictor"] == "B3"].iloc[0]
                for md_col, ref_col, tol in [
                    ("$N$", "total_queries", 0.0),
                    ("Ошибок", "total_errors", 0.0),
                    ("Доля ош.", "error_rate", 0.5001e-4),
                ]:
                    checks += 1
                    _assert_close(errors, f"Table {table_id} macro loco {enc}/{md_col}", parse_ru_number(row[md_col]), float(ref_b4[ref_col]), tol)
                if table_id == "7.6":
                    checks += 1
                    _assert_close(errors, f"Table 7.6 macro loco {enc}/actual_coverage", parse_ru_number(row["Факт. покрытие"]), float(ref_b4["actual_coverage"]), 0.5001e-4)
                for md_col, pkey in [("B0", "B0"), ("B2", "B2"), ("B3", "B3"), ("B4", "B4"), ("`GEOM`", "GEOM_ONLY"), ("PDQPP", "PDQPP")]:
                    checks += 1
                    _assert_close(errors, f"Table {table_id} macro loco {enc}/{pkey}", parse_ru_number(row[md_col]), float(ma[ma["predictor"] == pkey][metric_col].iloc[0]), 0.5001e-4)
                checks += 1
                _assert_close(errors, f"Table {table_id} macro loco {enc}/diff", parse_ru_number(row[ci_col_name]), float(ref_b4[metric_col] - ref_b3[metric_col]), 0.5001e-4)
            elif scope.startswith("Макро `sci_med`"):
                mode = "sci_med_holdout"
                ma = eval_tables[(mode, enc)]["macro"]
                ref_b4 = ma[ma["predictor"] == "B4"].iloc[0]
                ref_b3 = ma[ma["predictor"] == "B3"].iloc[0]
                for md_col, ref_col, tol in [
                    ("$N$", "total_queries", 0.0),
                    ("Ошибок", "total_errors", 0.0),
                    ("Доля ош.", "error_rate", 0.5001e-4),
                ]:
                    checks += 1
                    _assert_close(errors, f"Table {table_id} macro holdout {enc}/{md_col}", parse_ru_number(row[md_col]), float(ref_b4[ref_col]), tol)
                if table_id == "7.6":
                    checks += 1
                    _assert_close(errors, f"Table 7.6 macro holdout {enc}/actual_coverage", parse_ru_number(row["Факт. покрытие"]), float(ref_b4["actual_coverage"]), 0.5001e-4)
                for md_col, pkey in [("B0", "B0"), ("B2", "B2"), ("B3", "B3"), ("B4", "B4"), ("`GEOM`", "GEOM_ONLY"), ("PDQPP", "PDQPP")]:
                    checks += 1
                    _assert_close(errors, f"Table {table_id} macro holdout {enc}/{pkey}", parse_ru_number(row[md_col]), float(ma[ma["predictor"] == pkey][metric_col].iloc[0]), 0.5001e-4)
                checks += 1
                _assert_close(errors, f"Table {table_id} macro holdout {enc}/diff", parse_ru_number(row[ci_col_name]), float(ref_b4[metric_col] - ref_b3[metric_col]), 0.5001e-4)
            else:
                coll = COLL_ALIAS[scope.replace("(LOCO)", "").strip()]
                by_col = eval_tables[("loco", enc)]["by_col"]
                boot = eval_tables[("loco", enc)]["boot"]
                ref_b4 = by_col[(by_col["target_collection"] == coll) & (by_col["predictor"] == "B4")].iloc[0]
                for md_col, ref_col, tol in [
                    ("$N$", "n_queries", 0.0),
                    ("Ошибок", "n_errors", 0.0),
                    ("Доля ош.", "error_rate", 0.5001e-4),
                ]:
                    checks += 1
                    _assert_close(errors, f"Table {table_id} {enc}/{coll}/{md_col}", parse_ru_number(row[md_col]), float(ref_b4[ref_col]), tol)
                if table_id == "7.6":
                    checks += 1
                    _assert_close(errors, f"Table 7.6 {enc}/{coll}/actual_coverage", parse_ru_number(row["Факт. покрытие"]), float(ref_b4["actual_coverage"]), 0.5001e-4)
                for md_col, pkey in [("B0", "B0"), ("B2", "B2"), ("B3", "B3"), ("B4", "B4"), ("`GEOM`", "GEOM_ONLY"), ("PDQPP", "PDQPP")]:
                    ref_p = by_col[(by_col["target_collection"] == coll) & (by_col["predictor"] == pkey)].iloc[0]
                    checks += 1
                    _assert_close(errors, f"Table {table_id} {enc}/{coll}/{pkey}", parse_ru_number(row[md_col]), float(ref_p[metric_col]), 0.5001e-4)
                pt, lo, hi = parse_ci_cell(row[ci_col_name])
                ref_b = boot[(boot["target_collection"] == coll) & (boot["comparison"] == "B4 - B3") & (boot["metric"] == metric_col)].iloc[0]
                for tag, obs, exp in [("pt", pt, ref_b["point_diff"]), ("lo", lo, ref_b["ci_low"]), ("hi", hi, ref_b["ci_high"])]:
                    checks += 1
                    _assert_close(errors, f"Table {table_id} {enc}/{coll}/boot_{tag}", obs, float(exp), 0.5001e-4)

    # --- Table 7.7: post-hoc Brier-CV diagnostic ---
    assert "7.7" in t7 and len(t7["7.7"]) == 8, "Table 7.7 must have 8 rows"
    diag_loco_mean = (
        diag_df[diag_df["mode"] == "loco"]
        .groupby(["encoder", "predictor"])[
            [
                "primary_auroc",
                "posthoc_auroc",
                "primary_brier",
                "posthoc_brier",
                "primary_risk_at_09",
                "posthoc_risk_at_09",
                "primary_nonempty_bins",
                "posthoc_nonempty_bins",
            ]
        ]
        .mean()
    )
    for row in t7["7.7"]:
        enc = ENC_ALIAS[row["Энкодер"]]
        pred = PRED_ALIAS[row["Предиктор"]]
        ref = diag_loco_mean.loc[(enc, pred)]
        for md_col, ref_col in [
            ("`AUROC` (осн.)", "primary_auroc"),
            ("`AUROC` (Brier-CV)", "posthoc_auroc"),
            ("`BS` (осн.)", "primary_brier"),
            ("`BS` (Brier-CV)", "posthoc_brier"),
            ("`Risk@0,9` (осн.)", "primary_risk_at_09"),
            ("`Risk@0,9` (Brier-CV)", "posthoc_risk_at_09"),
        ]:
            checks += 1
            _assert_close(errors, f"Table 7.7 {enc}/{pred}/{ref_col}", parse_ru_number(row[md_col]), float(ref[ref_col]), 0.5001e-4)
        b_prim, b_post = [parse_ru_number(x) for x in row["Непуст. корзин (осн. → Brier-CV)"].split("→")]
        checks += 2
        _assert_close(errors, f"Table 7.7 {enc}/{pred}/bins_prim", b_prim, float(ref["primary_nonempty_bins"]), 0.0501)
        _assert_close(errors, f"Table 7.7 {enc}/{pred}/bins_post", b_post, float(ref["posthoc_nonempty_bins"]), 0.0501)

    # --- Table 7.8: coefficients and within-collection correlations ---
    assert "7.8" in t7 and len(t7["7.8"]) == 14, "Table 7.8 must have 14 rows"
    for row in t7["7.8"]:
        enc = ENC_ALIAS[row["Энкодер"]]
        feat_lbl = row["Признак"]
        w_str = row["Средн. вес B4 (знаков $+$/$-$)"]
        w_val = parse_ru_number(w_str.split("(")[0])
        if feat_lbl.startswith("$-\\mathrm{PDQPP}$"):
            pdq_sub = coef_df[(coef_df["mode"] == "loco") & (coef_df["encoder"] == enc) & (coef_df["predictor"] == "PDQPP")]
            checks += 1
            _assert_close(errors, f"Table 7.8 {enc}/PDQPP_w", w_val, float(pdq_sub["standardized_coef"].mean()), 0.5001e-4)
            corr_feat = "neg_pdqpp_k1_5_k2_10_k3_10" if "k_3=10" in feat_lbl else "neg_pdqpp_k1_5_k2_10_k3_5"
        else:
            fkey = FEAT_ALIAS[feat_lbl]
            b4_sub = coef_df[(coef_df["mode"] == "loco") & (coef_df["encoder"] == enc) & (coef_df["predictor"] == "B4") & (coef_df["feature"] == fkey)]
            checks += 1
            _assert_close(errors, f"Table 7.8 {enc}/{fkey}_w", w_val, float(b4_sub["standardized_coef"].mean()), 0.5001e-4)
            corr_feat = fkey
        for md_coll, ckey in [
            ("SciFact", "scifact"),
            ("NFCorpus", "nfcorpus"),
            ("FiQA", "fiqa"),
            ("ArguAna", "arguana"),
            ("SCIDOCS", "scidocs"),
            ("CQADupStack", "cqadupstack_android"),
        ]:
            cref = corr_df[(corr_df["encoder"] == enc) & (corr_df["collection"] == ckey) & (corr_df["feature"] == corr_feat)].iloc[0]
            checks += 1
            _assert_close(errors, f"Table 7.8 {enc}/{corr_feat}/{ckey}", parse_ru_number(row[md_coll]), float(cref["spearman_error_y"]), 0.5001e-4)

    # --- Table 7.9: case studies ---
    assert "7.9" in t7 and len(t7["7.9"]) == 10, "Table 7.9 must have 10 rows"
    case_idx = case_df.set_index("case_id")
    for row in t7["7.9"]:
        cid = row["Код"]
        cref = case_idx.loc[cid]
        for md_col, ref_col, tol in [
            ("$s_1$", "s1", 0.5001e-4),
            ("$V(q)$", "pairwise_sim_var", 0.5001e-5),
            ("$e_r(q)$", "erank_norm", 0.5001e-4),
            ("$h(q)$", "pc1_share", 0.5001e-4),
            ("Перц. B3", "rank_pct_B3", 0.5001e-3),
            ("Перц. B4", "rank_pct_B4", 0.5001e-3),
            ("Перц. `GEOM`", "rank_pct_GEOM_ONLY", 0.5001e-3),
            ("Перц. PDQPP", "rank_pct_PDQPP", 0.5001e-3),
        ]:
            checks += 1
            _assert_close(errors, f"Table 7.9 {cid}/{ref_col}", parse_ru_number(row[md_col]), float(cref[ref_col]), tol)
        y_s, rank_s = [x.strip() for x in row["$Y(q)$ / ранг"].split("/")]
        checks += 2
        if int(y_s) != int(cref["error_y"]):
            errors.append(f"Table 7.9 {cid}/error_y: {y_s} vs {cref['error_y']}")
        if rank_s != str(cref["best_relevant_rank_display"]):
            errors.append(f"Table 7.9 {cid}/rank: {rank_s} vs {cref['best_relevant_rank_display']}")

    # --- Key prose numbers in Conclusion & Abstract (Chapter 8) ---
    required_literals_ch8 = [
        "123 783",
        "4 371",
        "0,7267",
        "0,7276",
        "0,7409",
        "0,7457",
        "0,0216",
        "0,0315",
        "0,6044",
        "0,6289",
        "0,5568",
        "0,5855",
        "0,1973",
        "0,1727",
        "0,9000",
        "0,9013",
    ]
    for lit in required_literals_ch8:
        checks += 1
        if lit not in ch8_text:
            errors.append(f"08_conclusion_and_abstract.md missing verified figure {lit!r}")

    # --- Sequential figure numbering and existing PNG targets in Chapters 6 & 7 ---
    for md_name, md_text, expected_figs in [
        ("06_implementation.md", ch6_text, ["6.1", "6.2"]),
        (
            "07_results.md",
            ch7_text,
            ["7.1", "7.2", "7.3", "7.4", "7.5", "7.6", "7.7", "7.8", "7.9", "7.10", "7.11"],
        ),
    ]:
        found_figs = re.findall(r"^\*\*Рис\.\s+(\d+\.\d+):\*\*", md_text, flags=re.M)
        checks += 1
        if found_figs != expected_figs:
            errors.append(f"{md_name}: figure numbering {found_figs} != expected {expected_figs}")
        img_paths = re.findall(r"^!\[[^\]]*\]\(([^)]+)\)$", md_text, flags=re.M)
        checks += 1
        if len(img_paths) != len(expected_figs):
            errors.append(f"{md_name}: {len(img_paths)} image embeds != {len(expected_figs)} captions")
        for rel_img in img_paths:
            checks += 1
            resolved = (chapters_dir / rel_img).resolve()
            if not resolved.is_file():
                errors.append(f"{md_name}: missing embedded figure file {rel_img}")

    return {
        "status": "passed" if not errors else "failed",
        "total_checks": checks,
        "n_errors": len(errors),
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify numerical tables and claims in docs/chapters/*.md against outputs/."
    )
    parser.add_argument("--chapters-dir", type=Path, default=DEFAULT_CHAPTERS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--passport", type=Path, default=DEFAULT_PASSPORT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify_all_chapters(
        chapters_dir=args.chapters_dir,
        outputs_dir=args.outputs_dir,
        passport_path=args.passport,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
