"""Tests for transfer, calibration, and risk-coverage figure generation."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.font_manager as fm
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_extended_diagnostics as ped  # noqa: E402
import plot_transfer_results as ptr  # noqa: E402


EXPECTED_STEMS = [
    "fig_delta_auroc_forest",
    "fig_predictors_auroc",
    "fig_predictors_risk09",
    "fig_reliability_diagrams",
    "fig_risk_coverage_curves",
]

EXPECTED_EXTENDED_STEMS = [
    "fig_corpus_scale_and_timing",
    "fig_algebraic_identities_and_geometry_space",
    "fig_retrieval_baseline_profile",
    "fig_feature_shift_distributions",
    "fig_loco_vs_scimed_transfer",
    "fig_creg_calibration_sensitivity",
    "fig_weights_and_feature_correlations",
    "fig_case_studies_profiles",
]


def test_serif_font_registration_and_bold_weight() -> None:
    primary = ptr.configure_serif_typography()
    assert primary in {"CMU Serif", "STIX Two Text", "DejaVu Serif"}
    if ptr.TEX_CMU_DIR.is_dir():
        assert primary == "CMU Serif"
        regular = fm.findfont(
            fm.FontProperties(family="CMU Serif", weight=400, style="normal")
        )
        bold = fm.findfont(
            fm.FontProperties(family="CMU Serif", weight=700, style="normal")
        )
        assert regular.endswith("cmunrm.otf")
        assert bold.endswith("cmunbx.otf")


def test_russian_number_formatting() -> None:
    assert ptr.format_ru_float(0.7267, 4) == "0,7267"
    assert ptr.format_ru_float(-0.0216, 4, signed=True) == "\u22120,0216"
    assert ptr.format_ru_float(0.0021, 4, signed=True) == "+0,0021"
    assert ptr.format_ru_int(1401) == "1\u2009401"


def test_generate_all_figures_without_warnings(tmp_path: Path) -> None:
    transfer_dir = Path(__file__).resolve().parents[1] / "outputs" / "transfer"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manifest = ptr.generate_all_figures(
            transfer_dir=transfer_dir, output_dir=tmp_path
        )

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert manifest["n_figures"] == 5
    assert manifest["pdf_fonttype"] == 3

    manifest_disk = json.loads((tmp_path / "figures_manifest.json").read_text("utf-8"))
    stems = [item["stem"] for item in manifest_disk["figures"]]
    assert stems == EXPECTED_STEMS

    for stem in EXPECTED_STEMS:
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000
        assert png_path.is_file() and png_path.stat().st_size > 20_000

    risk_meta = next(
        item for item in manifest_disk["figures"] if item["stem"] == "fig_predictors_risk09"
    )
    ref_df = pd.read_parquet(
        transfer_dir / "loco" / "e5_small_v2" / "evaluation" / "metrics_by_collection.parquet"
    )
    for col in ptr.COLLECTION_ORDER:
        expected_cov = float(
            ref_df[(ref_df["target_collection"] == col) & (ref_df["predictor"] == "B4")][
                "actual_coverage"
            ].iloc[0]
        )
        assert abs(risk_meta["actual_coverage"][col] - expected_cov) < 1e-12


def test_generate_extended_figures_without_warnings(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = ped.generate_extended_figures(
            collections_dir=root / "outputs" / "collections",
            transfer_dir=root / "outputs" / "transfer",
            analysis_dir=root / "outputs" / "analysis",
            diagnostics_dir=root / "outputs" / "diagnostics",
            output_dir=tmp_path,
        )

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert summary["n_extended_generated"] == 8
    for stem in EXPECTED_EXTENDED_STEMS:
        pdf_path = tmp_path / f"{stem}.pdf"
        png_path = tmp_path / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000
        assert png_path.is_file() and png_path.stat().st_size > 20_000
