"""Generate publication-ready transfer, calibration, and risk-coverage figures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRANSFER_DIR = PROJECT_ROOT / "outputs" / "transfer"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"
TEX_CMU_DIR = Path("/Library/TeX/Root/texmf-dist/fonts/opentype/public/cm-unicode")

COLLECTION_ORDER = [
    "scifact",
    "nfcorpus",
    "fiqa",
    "arguana",
    "scidocs",
    "cqadupstack_android",
]

SCI_MED_ORDER = ["scifact", "nfcorpus", "scidocs"]

COLLECTION_LABELS = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "fiqa": "FiQA-2018",
    "arguana": "ArguAna",
    "scidocs": "SCIDOCS",
    "cqadupstack_android": "CQADupStack\nAndroid",
}

COLLECTION_LABELS_INLINE = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "fiqa": "FiQA-2018",
    "arguana": "ArguAna",
    "scidocs": "SCIDOCS",
    "cqadupstack_android": "CQADupStack Android",
}

ENCODER_ORDER = ["e5_small_v2", "bge_small_en_v1_5"]

ENCODER_LABELS = {
    "e5_small_v2": "intfloat/e5-small-v2",
    "bge_small_en_v1_5": "BAAI/bge-small-en-v1.5",
}

PREDICTOR_ORDER = [
    "B0",
    "B1_max_score",
    "B1_gap_1_2",
    "B2",
    "B3",
    "B4",
    "GEOM_ONLY",
    "PDQPP",
]

PREDICTOR_LABELS = {
    "B0": "B0",
    "B1_max_score": r"B1 ($s_1$)",
    "B1_gap_1_2": r"B1 ($s_1 - s_2$)",
    "B2": "B2",
    "B3": "B3",
    "B4": "B4",
    "GEOM_ONLY": "GEOM_ONLY",
    "PDQPP": "PDQPP",
}

PREDICTOR_COLORS = {
    "B0": "#8C8C8C",
    "B1_max_score": "#A6CEE3",
    "B1_gap_1_2": "#B2DF8A",
    "B2": "#1F78B4",
    "B3": "#33A02C",
    "B4": "#D95F02",
    "GEOM_ONLY": "#7570B3",
    "PDQPP": "#C51B7D",
}

PREDICTOR_HATCHES = {
    "B0": "",
    "B1_max_score": "//",
    "B1_gap_1_2": "\\\\",
    "B2": "",
    "B3": "..",
    "B4": "",
    "GEOM_ONLY": "xx",
    "PDQPP": "--",
}


def format_ru_float(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Format a float using Russian decimal comma and typographic minus."""
    if not np.isfinite(value):
        return "—"
    if abs(value) < 0.5 * (10 ** (-decimals)):
        value = 0.0
    if signed:
        if value > 0:
            raw = f"+{value:.{decimals}f}"
        elif value < 0:
            raw = f"\u2212{abs(value):.{decimals}f}"
        else:
            raw = f"+{0.0:.{decimals}f}"
    else:
        if value < 0:
            raw = f"\u2212{abs(value):.{decimals}f}"
        else:
            raw = f"{value:.{decimals}f}"
    return raw.replace(".", ",")


def format_ru_int(value: int) -> str:
    """Format an integer with thin space thousands grouping."""
    return f"{int(value):,}".replace(",", "\u2009")


def ru_tick_formatter(decimals: int = 2) -> FuncFormatter:
    """Build a matplotlib tick formatter with Russian decimal commas."""
    return FuncFormatter(lambda x, _pos: format_ru_float(float(x), decimals=decimals))


def configure_serif_typography(cmu_dir: Path = TEX_CMU_DIR) -> str:
    """Register CMU Serif weights with normal stretch and configure matplotlib rcParams."""
    font_specs = [
        ("cmunrm.otf", "normal", 400),
        ("cmunbx.otf", "normal", 700),
        ("cmunti.otf", "italic", 400),
        ("cmunbi.otf", "italic", 700),
    ]
    existing_keys = {
        (entry.fname, entry.name, entry.style, entry.weight, entry.stretch)
        for entry in fm.fontManager.ttflist
    }
    registered = 0
    for filename, style, weight in font_specs:
        fpath = cmu_dir / filename
        if fpath.is_file():
            key = (str(fpath), "CMU Serif", style, weight, "normal")
            if key not in existing_keys:
                fm.fontManager.ttflist.append(
                    fm.FontEntry(
                        fname=str(fpath),
                        name="CMU Serif",
                        style=style,
                        variant="normal",
                        weight=weight,
                        stretch="normal",
                        size="scalable",
                    )
                )
                existing_keys.add(key)
            registered += 1

    if registered == len(font_specs):
        primary_font = "CMU Serif"
        serif_chain = ["CMU Serif", "STIX Two Text", "DejaVu Serif"]
    else:
        available = {entry.name for entry in fm.fontManager.ttflist}
        if "STIX Two Text" in available:
            primary_font = "STIX Two Text"
            serif_chain = ["STIX Two Text", "DejaVu Serif"]
        else:
            primary_font = "DejaVu Serif"
            serif_chain = ["DejaVu Serif"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif_chain,
            "mathtext.fontset": "cm",
            "pdf.fonttype": 3,
            "ps.fonttype": 3,
            "axes.unicode_minus": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.5,
        }
    )
    return primary_font


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_figure_pair(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    dpi: int = 300,
) -> dict[str, Any]:
    """Save figure as both vector PDF and 300-dpi PNG and return metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{stem}.pdf"
    png_path = output_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(
        png_path,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        pil_kwargs={"optimize": True},
    )
    plt.close(fig)
    return {
        "stem": stem,
        "pdf": {
            "path": str(pdf_path.relative_to(PROJECT_ROOT))
            if pdf_path.is_relative_to(PROJECT_ROOT)
            else str(pdf_path),
            "bytes": pdf_path.stat().st_size,
            "sha256": sha256_file(pdf_path),
        },
        "png": {
            "path": str(png_path.relative_to(PROJECT_ROOT))
            if png_path.is_relative_to(PROJECT_ROOT)
            else str(png_path),
            "bytes": png_path.stat().st_size,
            "sha256": sha256_file(png_path),
            "dpi": dpi,
        },
    }


def load_evaluation_tables(transfer_dir: Path) -> dict[str, pd.DataFrame]:
    """Load frozen transfer evaluation parquet files across both modes and encoders."""
    tables: dict[str, list[pd.DataFrame]] = {
        "metrics_by_collection": [],
        "metrics_macro_average": [],
        "bootstrap_comparisons": [],
        "reliability_bins": [],
        "risk_coverage_curves": [],
    }
    for mode in ("loco", "sci_med_holdout"):
        for encoder in ENCODER_ORDER:
            eval_dir = transfer_dir / mode / encoder / "evaluation"
            for name in tables:
                tables[name].append(pd.read_parquet(eval_dir / f"{name}.parquet"))
    return {name: pd.concat(dfs, ignore_index=True) for name, dfs in tables.items()}


def plot_delta_auroc_forest(
    boot_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.1: forest plot of paired bootstrap delta AUROC (B4 - B3)."""
    rows_spec = (
        [("loco", col) for col in COLLECTION_ORDER]
        + [("sci_med_holdout", col) for col in SCI_MED_ORDER]
    )
    y_positions = [9.5, 8.5, 7.5, 6.5, 5.5, 4.5, 2.5, 1.5, 0.5]

    fig, axes = plt.subplots(
        1, 2, figsize=(13.4, 6.0), sharey=True, gridspec_kw={"wspace": 0.66}
    )

    sub_boot = boot_df[
        (boot_df["comparison"] == "B4 - B3") & (boot_df["metric"] == "auroc")
    ].copy()
    sub_meta = metrics_df[metrics_df["predictor"] == "B4"].copy()

    x_min = float(sub_boot["ci_low"].min()) - 0.008
    x_max = float(sub_boot["ci_high"].max()) + 0.010

    for ax, encoder in zip(axes, ENCODER_ORDER):
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
        ax.axhline(3.5, color="#888888", linestyle=":", linewidth=0.9, zorder=1)

        enc_boot = sub_boot[sub_boot["encoder"] == encoder]
        enc_meta = sub_meta[sub_meta["encoder"] == encoder]

        for y_pos, (mode, col) in zip(y_positions, rows_spec):
            row_b = enc_boot[
                (enc_boot["mode"] == mode) & (enc_boot["target_collection"] == col)
            ].iloc[0]
            row_m = enc_meta[
                (enc_meta["mode"] == mode) & (enc_meta["target_collection"] == col)
            ].iloc[0]

            pt = float(row_b["point_diff"])
            lo = float(row_b["ci_low"])
            hi = float(row_b["ci_high"])
            excludes_zero = (lo > 0.0) or (hi < 0.0)
            color = "#B2182B" if (excludes_zero and pt < 0.0) else (
                "#1B7837" if excludes_zero else "#2166AC"
            )
            marker = "D" if mode == "sci_med_holdout" else "o"
            mfc = color if excludes_zero else "white"

            ax.errorbar(
                pt,
                y_pos,
                xerr=[[pt - lo], [hi - pt]],
                fmt=marker,
                color=color,
                markerfacecolor=mfc,
                markeredgecolor=color,
                markeredgewidth=1.4,
                markersize=5.8,
                elinewidth=1.5,
                capsize=3.2,
                zorder=3,
            )

            label_txt = (
                f"{format_ru_float(pt, 4, signed=True)} "
                f"[{format_ru_float(lo, 4, signed=True)}; "
                f"{format_ru_float(hi, 4, signed=True)}]"
            )
            ax.text(
                x_max + 0.002,
                y_pos,
                label_txt,
                va="center",
                ha="left",
                fontsize=7.6,
                color="#222222",
                clip_on=False,
            )

            err_pct = 100.0 * float(row_m["error_rate"])
            ax.text(
                x_min + 0.001,
                y_pos + 0.28,
                f"ош. {format_ru_float(err_pct, 1)}%",
                va="bottom",
                ha="left",
                fontsize=6.9,
                color="#555555",
            )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.2, 10.5)
        ax.set_title(ENCODER_LABELS[encoder], fontweight="bold", pad=10)
        ax.set_xlabel(r"$\Delta\mathrm{AUROC}\ (\mathrm{B4} - \mathrm{B3})$, парный 95% ДИ")
        ax.xaxis.set_major_formatter(ru_tick_formatter(2))
        ax.grid(axis="y", visible=False)
        ax.text(
            x_min + 0.001,
            10.12,
            "Основной режим (LOCO)",
            fontsize=8.3,
            fontweight="bold",
            color="#333333",
            va="bottom",
        )
        ax.text(
            x_min + 0.001,
            3.08,
            "Исключение научн.-мед. группы",
            fontsize=8.3,
            fontweight="bold",
            color="#333333",
            va="bottom",
        )

    y_labels = []
    meta_e5 = sub_meta[sub_meta["encoder"] == "e5_small_v2"]
    for mode, col in rows_spec:
        n_q = int(
            meta_e5[(meta_e5["mode"] == mode) & (meta_e5["target_collection"] == col)][
                "n_queries"
            ].iloc[0]
        )
        y_labels.append(f"{COLLECTION_LABELS_INLINE[col]} (N = {format_ru_int(n_q)})")
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(y_labels)

    fig.text(
        0.5,
        0.015,
        "Закрашенные маркеры обозначают интервалы, не содержащие 0 (красный — снижение, зелёный — рост); "
        "круги — режим LOCO, ромбы — исключение научных и медицинских коллекций.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#444444",
    )
    fig.subplots_adjust(left=0.18, right=0.84, top=0.90, bottom=0.16)
    meta = save_figure_pair(fig, output_dir, "fig_delta_auroc_forest")
    meta["metric"] = "delta_auroc_b4_minus_b3"
    meta["panels"] = ENCODER_ORDER
    return meta


def plot_predictors_auroc(
    metrics_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.2: grouped bar chart of AUROC for all 8 predictors across LOCO collections."""
    fig, axes = plt.subplots(
        2, 1, figsize=(11.4, 7.6), sharex=True, gridspec_kw={"hspace": 0.24}
    )

    loco_m = metrics_df[metrics_df["mode"] == "loco"]
    loco_macro = macro_df[macro_df["mode"] == "loco"]
    x_groups = COLLECTION_ORDER + ["__macro__"]
    x_centers = np.arange(len(x_groups), dtype=float)
    x_centers[-1] += 0.35

    n_pred = len(PREDICTOR_ORDER)
    bar_width = 0.095
    offsets = (np.arange(n_pred) - (n_pred - 1) / 2.0) * bar_width

    for ax, encoder in zip(axes, ENCODER_ORDER):
        enc_m = loco_m[loco_m["encoder"] == encoder]
        enc_macro = loco_macro[loco_macro["encoder"] == encoder]

        ax.axhline(0.50, color="#666666", linestyle=":", linewidth=0.9, zorder=1)
        ax.axvline(5.68, color="#888888", linestyle="--", linewidth=0.9, zorder=1)

        for idx, pred in enumerate(PREDICTOR_ORDER):
            vals = []
            for grp in x_groups:
                if grp == "__macro__":
                    val = float(enc_macro[enc_macro["predictor"] == pred]["auroc"].iloc[0])
                else:
                    val = float(
                        enc_m[
                            (enc_m["target_collection"] == grp)
                            & (enc_m["predictor"] == pred)
                        ]["auroc"].iloc[0]
                    )
                vals.append(val)

            bars = ax.bar(
                x_centers + offsets[idx],
                vals,
                width=bar_width * 0.92,
                color=PREDICTOR_COLORS[pred],
                edgecolor="#222222",
                linewidth=0.45,
                hatch=PREDICTOR_HATCHES[pred],
                label=PREDICTOR_LABELS[pred],
                zorder=3,
            )
            macro_val = vals[-1]
            if pred in ("B2", "B3", "B4", "PDQPP"):
                ax.text(
                    bars[-1].get_x() + bars[-1].get_width() / 2.0,
                    macro_val + 0.008,
                    format_ru_float(macro_val, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90,
                    color="#111111",
                )

        ax.set_ylim(0.42, 0.94)
        ax.set_ylabel("AUROC")
        ax.yaxis.set_major_formatter(ru_tick_formatter(2))
        ax.set_title(
            f"LOCO: обнаружение ошибок (AUROC) — {ENCODER_LABELS[encoder]}",
            fontweight="bold",
            pad=8,
        )
        ax.grid(axis="x", visible=False)

    tick_labels = [COLLECTION_LABELS[c] for c in COLLECTION_ORDER] + [
        "Макро-среднее\n(равные веса)"
    ]
    axes[1].set_xticks(x_centers)
    axes[1].set_xticklabels(tick_labels)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=8,
        frameon=True,
        edgecolor="#CCCCCC",
        columnspacing=0.9,
        handletextpad=0.4,
    )
    fig.subplots_adjust(top=0.89, bottom=0.10, left=0.08, right=0.98)
    meta = save_figure_pair(fig, output_dir, "fig_predictors_auroc")
    meta["metric"] = "auroc"
    meta["panels"] = ENCODER_ORDER
    return meta


def plot_predictors_risk09(
    metrics_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.4: grouped bar chart of selective Risk@0.9 with actual_coverage annotations."""
    fig, axes = plt.subplots(
        2, 1, figsize=(11.4, 7.9), sharex=True, gridspec_kw={"hspace": 0.24}
    )

    loco_m = metrics_df[metrics_df["mode"] == "loco"]
    loco_macro = macro_df[macro_df["mode"] == "loco"]
    x_groups = COLLECTION_ORDER + ["__macro__"]
    x_centers = np.arange(len(x_groups), dtype=float)
    x_centers[-1] += 0.35

    n_pred = len(PREDICTOR_ORDER)
    bar_width = 0.095
    offsets = (np.arange(n_pred) - (n_pred - 1) / 2.0) * bar_width

    actual_cov_map: dict[str, float] = {}
    ref_e5 = loco_m[(loco_m["encoder"] == "e5_small_v2") & (loco_m["predictor"] == "B4")]
    for col in COLLECTION_ORDER:
        actual_cov_map[col] = float(
            ref_e5[ref_e5["target_collection"] == col]["actual_coverage"].iloc[0]
        )
    actual_cov_map["__macro__"] = float(
        loco_macro[
            (loco_macro["encoder"] == "e5_small_v2")
            & (loco_macro["predictor"] == "B4")
        ]["actual_coverage"].iloc[0]
    )

    for ax, encoder in zip(axes, ENCODER_ORDER):
        enc_m = loco_m[loco_m["encoder"] == encoder]
        enc_macro = loco_macro[loco_macro["encoder"] == encoder]

        ax.axvline(5.68, color="#888888", linestyle="--", linewidth=0.9, zorder=1)

        for idx, pred in enumerate(PREDICTOR_ORDER):
            vals = []
            for grp in x_groups:
                if grp == "__macro__":
                    val = float(
                        enc_macro[enc_macro["predictor"] == pred][
                            "risk_at_coverage"
                        ].iloc[0]
                    )
                else:
                    val = float(
                        enc_m[
                            (enc_m["target_collection"] == grp)
                            & (enc_m["predictor"] == pred)
                        ]["risk_at_coverage"].iloc[0]
                    )
                vals.append(val)

            bars = ax.bar(
                x_centers + offsets[idx],
                vals,
                width=bar_width * 0.92,
                color=PREDICTOR_COLORS[pred],
                edgecolor="#222222",
                linewidth=0.45,
                hatch=PREDICTOR_HATCHES[pred],
                label=PREDICTOR_LABELS[pred],
                zorder=3,
            )
            macro_val = vals[-1]
            if pred in ("B0", "B2", "B3", "B4", "PDQPP"):
                ax.text(
                    bars[-1].get_x() + bars[-1].get_width() / 2.0,
                    macro_val + 0.008,
                    format_ru_float(macro_val, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90,
                    color="#111111",
                )

        ax.set_ylim(0.0, 0.52)
        ax.set_ylabel("Risk@0,9 (ниже — лучше)")
        ax.yaxis.set_major_formatter(ru_tick_formatter(2))
        ax.set_title(
            f"LOCO: селективный риск при покрытии $\\lceil 0{{,}}9N \\rceil / N$ — {ENCODER_LABELS[encoder]}",
            fontweight="bold",
            pad=8,
        )
        ax.grid(axis="x", visible=False)

    tick_labels = [
        f"{COLLECTION_LABELS[c]}\n(покр. {format_ru_float(actual_cov_map[c], 4)})"
        for c in COLLECTION_ORDER
    ] + [
        f"Макро-среднее\n(покр. {format_ru_float(actual_cov_map['__macro__'], 4)})"
    ]
    axes[1].set_xticks(x_centers)
    axes[1].set_xticklabels(tick_labels, fontsize=8.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=8,
        frameon=True,
        edgecolor="#CCCCCC",
        columnspacing=0.9,
        handletextpad=0.4,
    )
    fig.text(
        0.5,
        0.015,
        r"Примечание: фактическое покрытие $\lceil 0{,}9N \rceil / N$ отражает долю оставленных запросов, а не долю правильных выдач; "
        "отбор без целевой разметки не гарантирует заданный уровень риска при смене коллекции.",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#444444",
    )
    fig.subplots_adjust(top=0.89, bottom=0.14, left=0.08, right=0.98)
    meta = save_figure_pair(fig, output_dir, "fig_predictors_risk09")
    meta["metric"] = "risk_at_coverage_0_9"
    meta["actual_coverage"] = actual_cov_map
    meta["panels"] = ENCODER_ORDER
    return meta


def plot_reliability_diagrams(
    rel_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.3: per-collection reliability diagrams with non-overlapping bin counts."""
    fig, axes = plt.subplots(
        len(COLLECTION_ORDER),
        len(ENCODER_ORDER),
        figsize=(10.4, 13.6),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.28, "wspace": 0.16},
    )

    loco_rel = rel_df[(rel_df["mode"] == "loco") & (rel_df["count"] > 0)].copy()
    loco_m = metrics_df[(metrics_df["mode"] == "loco") & (metrics_df["predictor"] == "B4")]

    series_styles = [
        ("B2", "#1F78B4", "s", "-", 4.8, 0.85, "none"),
        ("B3", "#33A02C", "^", "--", 4.8, 0.85, "none"),
        ("B4", "#D95F02", "o", "-", 5.2, 0.95, "#D95F02"),
        ("PDQPP", "#C51B7D", "D", "-", 4.6, 0.95, "#C51B7D"),
    ]

    for row_idx, col in enumerate(COLLECTION_ORDER):
        for col_idx, encoder in enumerate(ENCODER_ORDER):
            ax = axes[row_idx, col_idx]
            ax.plot([0.0, 1.0], [0.0, 1.0], color="#666666", linestyle=":", linewidth=0.9)

            panel_df = loco_rel[
                (loco_rel["target_collection"] == col) & (loco_rel["encoder"] == encoder)
            ]
            meta_row = loco_m[
                (loco_m["target_collection"] == col) & (loco_m["encoder"] == encoder)
            ].iloc[0]
            n_q = int(meta_row["n_queries"])
            err_rate = float(meta_row["error_rate"])

            for pred, color, marker, ls, msize, alpha, mfc in series_styles:
                sub = panel_df[panel_df["predictor"] == pred].sort_values("bin_index")
                if sub.empty:
                    continue
                ax.plot(
                    sub["mean_pred_prob"],
                    sub["observed_error_rate"],
                    color=color,
                    linestyle=ls,
                    linewidth=1.3 if pred in ("B4", "PDQPP") else 1.0,
                    marker=marker,
                    markersize=msize,
                    markerfacecolor=mfc,
                    markeredgecolor=color,
                    markeredgewidth=1.1,
                    alpha=alpha,
                    label=PREDICTOR_LABELS[pred],
                    zorder=4 if pred == "B4" else (3 if pred == "PDQPP" else 2),
                )

            pdqpp_sub = panel_df[panel_df["predictor"] == "PDQPP"].sort_values("bin_index")
            b4_sub = panel_df[panel_df["predictor"] == "B4"].sort_values("bin_index")
            occupied: list[tuple[float, float]] = [
                (float(r["mean_pred_prob"]), float(r["observed_error_rate"]))
                for _, r in b4_sub.iterrows()
            ]
            occupied.extend(
                (float(r["mean_pred_prob"]), float(r["observed_error_rate"]))
                for _, r in pdqpp_sub.iterrows()
            )
            placed: list[tuple[float, float]] = []
            for idx_pt, (_, pt_row) in enumerate(pdqpp_sub.iterrows()):
                px = float(pt_row["mean_pred_prob"])
                py = float(pt_row["observed_error_rate"])
                cnt = int(pt_row["count"])
                candidates = (
                    [(0.0, 0.11), (0.0, -0.12), (0.06, 0.11), (-0.06, -0.12), (0.0, 0.19), (0.0, -0.19)]
                    if idx_pt % 2 == 0
                    else [(0.0, -0.12), (0.0, 0.11), (-0.06, -0.12), (0.06, 0.11), (0.0, -0.19), (0.0, 0.19)]
                )
                best_pos = (px, min(0.98, max(0.04, py + candidates[0][1])))
                best_score = -1.0
                for dx, dy in candidates:
                    cx = min(0.97, max(0.03, px + dx))
                    cy = min(0.98, max(0.03, py + dy))
                    min_dist_pts = min(
                        ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 for ox, oy in occupied
                    )
                    min_dist_lbl = (
                        min(((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5 for lx, ly in placed)
                        if placed
                        else 1.0
                    )
                    score = min(min_dist_pts, min_dist_lbl)
                    if score > best_score:
                        best_score = score
                        best_pos = (cx, cy)
                tx, ty = best_pos
                placed.append((tx, ty))
                ax.annotate(
                    str(cnt),
                    xy=(px, py),
                    xytext=(tx, ty),
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="#7A0145",
                    bbox={
                        "boxstyle": "round,pad=0.10",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.85,
                    },
                    arrowprops={"arrowstyle": "-", "color": "#C51B7D", "lw": 0.45},
                    zorder=6,
                )

            b4_counts = ", ".join(
                f"[{format_ru_float(float(r['bin_lower']), 1)};"
                f"{format_ru_float(float(r['bin_upper']), 1)}]: {int(r['count'])}"
                for _, r in b4_sub.iterrows()
            )
            ax.text(
                0.015,
                0.985,
                f"B4 (корз.): {b4_counts}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=6.2,
                color="#7F3B08",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "#E0C0A8",
                    "alpha": 0.94,
                },
                zorder=7,
            )

            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.04, 1.22)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.xaxis.set_major_formatter(ru_tick_formatter(1))
            ax.yaxis.set_major_formatter(ru_tick_formatter(1))
            title_prefix = f"{COLLECTION_LABELS_INLINE[col]} (N={format_ru_int(n_q)}, ош. {format_ru_float(100*err_rate, 1)}%)"
            if row_idx == 0:
                ax.set_title(
                    f"{ENCODER_LABELS[encoder]}\n{title_prefix}",
                    fontsize=9.0,
                    fontweight="bold",
                    pad=5,
                )
            else:
                ax.set_title(title_prefix, fontsize=8.8, pad=4)

            if col_idx == 0:
                ax.set_ylabel("Наблюдаемая доля ошибок", fontsize=8.4)
            if row_idx == len(COLLECTION_ORDER) - 1:
                ax.set_xlabel("Средняя предсказанная вероятность ошибки", fontsize=8.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.996),
        ncol=4,
        frameon=True,
        edgecolor="#CCCCCC",
    )
    fig.text(
        0.5,
        0.008,
        "Числа у ромбов — число запросов в непустых интервалах калиброванного PDQPP; "
        r"в рамке приведено число запросов по непустым интервалам B4 (сжатие при $C_{\mathrm{reg}} = 10^{-4}$).",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#444444",
    )
    fig.subplots_adjust(top=0.945, bottom=0.055, left=0.09, right=0.98)
    meta = save_figure_pair(fig, output_dir, "fig_reliability_diagrams")
    meta["metric"] = "reliability_diagram"
    meta["collections"] = COLLECTION_ORDER
    meta["panels"] = ENCODER_ORDER
    return meta


def plot_risk_coverage_curves(
    rc_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.5: risk-coverage curves for all 6 collections and both encoders."""
    fig, axes = plt.subplots(
        len(COLLECTION_ORDER),
        len(ENCODER_ORDER),
        figsize=(10.4, 13.4),
        sharex=True,
        gridspec_kw={"hspace": 0.28, "wspace": 0.18},
    )

    loco_rc = rc_df[(rc_df["mode"] == "loco") & (rc_df["coverage"] >= 0.10)].copy()
    loco_m = metrics_df[(metrics_df["mode"] == "loco") & (metrics_df["predictor"] == "B4")]

    curve_styles = [
        ("B1_max_score", "#4E79A7", ":", 1.15),
        ("B2", "#1F78B4", "--", 1.25),
        ("B3", "#33A02C", "-.", 1.30),
        ("B4", "#D95F02", "-", 1.65),
        ("GEOM_ONLY", "#7570B3", ":", 1.20),
        ("PDQPP", "#C51B7D", "-", 1.35),
    ]

    for row_idx, col in enumerate(COLLECTION_ORDER):
        for col_idx, encoder in enumerate(ENCODER_ORDER):
            ax = axes[row_idx, col_idx]
            panel_rc = loco_rc[
                (loco_rc["target_collection"] == col) & (loco_rc["encoder"] == encoder)
            ]
            meta_row = loco_m[
                (loco_m["target_collection"] == col) & (loco_m["encoder"] == encoder)
            ].iloc[0]
            n_q = int(meta_row["n_queries"])
            err_rate = float(meta_row["error_rate"])
            actual_cov = float(meta_row["actual_coverage"])

            ax.axhline(
                err_rate,
                color="#888888",
                linestyle="--",
                linewidth=0.85,
                label="Базовый уровень (B0)",
                zorder=1,
            )
            ax.axvline(
                actual_cov,
                color="#333333",
                linestyle=":",
                linewidth=0.95,
                zorder=1,
            )

            y_vals: list[float] = [err_rate]
            for pred, color, ls, lw in curve_styles:
                sub = panel_rc[panel_rc["predictor"] == pred].sort_values("n_selected")
                if sub.empty:
                    continue
                ax.plot(
                    sub["coverage"],
                    sub["risk"],
                    color=color,
                    linestyle=ls,
                    linewidth=lw,
                    label=PREDICTOR_LABELS[pred],
                    zorder=4 if pred == "B4" else 3,
                )
                y_vals.extend([float(sub["risk"].min()), float(sub["risk"].max())])

            y_lo = max(0.0, min(y_vals) - 0.03)
            y_hi = min(1.0, max(y_vals) + 0.04)
            ax.set_ylim(y_lo, y_hi)
            ax.set_xlim(0.10, 1.02)
            ax.xaxis.set_major_formatter(ru_tick_formatter(1))
            ax.yaxis.set_major_formatter(ru_tick_formatter(2))

            ax.text(
                actual_cov - 0.015,
                y_lo + 0.04 * (y_hi - y_lo),
                f"покр. {format_ru_float(actual_cov, 4)}",
                ha="right",
                va="bottom",
                fontsize=6.8,
                color="#333333",
            )

            title_prefix = f"{COLLECTION_LABELS_INLINE[col]} (N={format_ru_int(n_q)}, ош. {format_ru_float(100*err_rate, 1)}%)"
            if row_idx == 0:
                ax.set_title(
                    f"{ENCODER_LABELS[encoder]}\n{title_prefix}",
                    fontsize=9.0,
                    fontweight="bold",
                    pad=5,
                )
            else:
                ax.set_title(title_prefix, fontsize=8.8, pad=4)

            if col_idx == 0:
                ax.set_ylabel("Селективный риск", fontsize=8.6)
            if row_idx == len(COLLECTION_ORDER) - 1:
                ax.set_xlabel("Покрытие (доля оставленных запросов)", fontsize=8.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.996),
        ncol=7,
        frameon=True,
        edgecolor="#CCCCCC",
        columnspacing=0.9,
        handletextpad=0.4,
    )
    fig.subplots_adjust(top=0.945, bottom=0.055, left=0.09, right=0.98)
    meta = save_figure_pair(fig, output_dir, "fig_risk_coverage_curves")
    meta["metric"] = "risk_coverage_curves"
    meta["collections"] = COLLECTION_ORDER
    meta["panels"] = ENCODER_ORDER
    return meta


def generate_all_figures(
    transfer_dir: Path = DEFAULT_TRANSFER_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Generate all five thesis figure pairs and write figures_manifest.json."""
    primary_font = configure_serif_typography()
    tables = load_evaluation_tables(transfer_dir)

    figures_meta = [
        plot_delta_auroc_forest(
            tables["bootstrap_comparisons"], tables["metrics_by_collection"], output_dir
        ),
        plot_predictors_auroc(
            tables["metrics_by_collection"], tables["metrics_macro_average"], output_dir
        ),
        plot_predictors_risk09(
            tables["metrics_by_collection"], tables["metrics_macro_average"], output_dir
        ),
        plot_reliability_diagrams(
            tables["reliability_bins"], tables["metrics_by_collection"], output_dir
        ),
        plot_risk_coverage_curves(
            tables["risk_coverage_curves"], tables["metrics_by_collection"], output_dir
        ),
    ]

    manifest = {
        "primary_font": primary_font,
        "pdf_fonttype": int(plt.rcParams["pdf.fonttype"]),
        "n_figures": len(figures_meta),
        "figures": figures_meta,
    }
    manifest_path = output_dir / "figures_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build transfer, calibration, and risk-coverage figures from frozen evaluation tables."
    )
    parser.add_argument(
        "--transfer-dir",
        type=Path,
        default=DEFAULT_TRANSFER_DIR,
        help="Path to frozen outputs/transfer directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for PDF/PNG figures and manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_all_figures(
        transfer_dir=args.transfer_dir, output_dir=args.output_dir
    )
    print(
        f"Generated {manifest['n_figures']} figure pairs using {manifest['primary_font']} "
        f"in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
