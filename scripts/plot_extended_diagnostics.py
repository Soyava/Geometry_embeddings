"""Generate extended diagnostic, domain-shift, weight, and case-study figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_transfer_results import (  # noqa: E402
    COLLECTION_LABELS,
    COLLECTION_LABELS_INLINE,
    COLLECTION_ORDER,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TRANSFER_DIR,
    ENCODER_LABELS,
    ENCODER_ORDER,
    PREDICTOR_COLORS,
    PROJECT_ROOT,
    SCI_MED_ORDER,
    configure_serif_typography,
    format_ru_float,
    format_ru_int,
    save_figure_pair,
)


DEFAULT_COLLECTIONS_DIR = PROJECT_ROOT / "outputs" / "collections"
DEFAULT_ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
DEFAULT_DIAGNOSTICS_DIR = PROJECT_ROOT / "outputs" / "diagnostics"

ENC_COLORS = {
    "e5_small_v2": "#1F78B4",
    "bge_small_en_v1_5": "#D95F02",
}

ENC_SHORT = {
    "e5_small_v2": "E5-small-v2",
    "bge_small_en_v1_5": "BGE-small-en-v1.5",
}

SHORT_COLL_LABELS = {
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "fiqa": "FiQA",
    "arguana": "ArguAna",
    "scidocs": "SCIDOCS",
    "cqadupstack_android": "CQA",
}

FEATURE_MATH_LABELS = {
    "s1": r"$s_1$",
    "gap_1_2": r"$s_1 - s_2$",
    "gap_1_10": r"$s_1 - s_{10}$",
    "mean_top10": r"$\bar{s}_{10}$",
    "std_top10": r"$\sigma_{10}$",
    "slope_top50": r"$\beta_{50}$",
    "p90_minus_p10_top50": r"$q_{0,9} - q_{0,1}$",
    "query_token_len": r"$L_q$",
    "mean_doc_token_len_top50": r"$\bar{L}_{d,50}$",
    "coherence": r"$C(q)$",
    "pairwise_sim_var": r"$V(q)$",
    "erank_norm": r"$e_r(q)$",
    "pc1_share": r"$h(q)$",
}


def _load_all_features_and_labels(collections_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for enc in ENCODER_ORDER:
        for coll in COLLECTION_ORDER:
            cdir = collections_dir / enc / coll
            fdf = pd.read_parquet(cdir / "features_top50.parquet")
            ldf = pd.read_parquet(cdir / "eval_labels.parquet")
            fdf["query_id"] = fdf["query_id"].astype(str)
            ldf["query_id"] = ldf["query_id"].astype(str)
            merged = fdf.merge(
                ldf[["query_id", "error_y", "ndcg_at_10", "best_relevant_rank_top100"]],
                on="query_id",
                how="left",
            )
            frames.append(merged)
    return pd.concat(frames, ignore_index=True)


def plot_corpus_scale_and_timing(
    overview_df: pd.DataFrame,
    all_feat_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 6.1: corpus scale vs encoding wall time and query/doc token lengths."""
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel A: corpus size vs encoding time on log-log axes
    offsets = {
        "nfcorpus": (10, -14),
        "scifact": (-42, 18),
        "arguana": (10, -12),
        "cqadupstack_android": (-108, 12),
        "scidocs": (-86, -18),
        "fiqa": (-96, -18),
    }
    for enc, marker in [("e5_small_v2", "o"), ("bge_small_en_v1_5", "D")]:
        sub = overview_df[overview_df["encoder"] == enc].set_index("collection").loc[COLLECTION_ORDER]
        x = sub["n_documents"].to_numpy(dtype=np.float64)
        y = sub["encode_corpus_sec"].to_numpy(dtype=np.float64)
        ax_l.scatter(
            x,
            y,
            s=58,
            marker=marker,
            color=ENC_COLORS[enc],
            edgecolor="#222222",
            linewidth=0.6,
            label=ENCODER_LABELS[enc],
            zorder=4,
        )
        # Power-law trend in log10 space
        order = np.argsort(x)
        coef = np.polyfit(np.log10(x), np.log10(y), 1)
        x_line = np.geomspace(x.min() * 0.88, x.max() * 1.12, 100)
        y_line = 10.0 ** (coef[1] + coef[0] * np.log10(x_line))
        ax_l.plot(
            x_line,
            y_line,
            linestyle="--" if enc == "e5_small_v2" else ":",
            color=ENC_COLORS[enc],
            linewidth=1.1,
            alpha=0.75,
            zorder=2,
        )

    e5_sub = overview_df[overview_df["encoder"] == "e5_small_v2"].set_index("collection")
    for coll in COLLECTION_ORDER:
        row = e5_sub.loc[coll]
        dx, dy = offsets[coll]
        lbl = f"{SHORT_COLL_LABELS[coll]} (N={format_ru_int(int(row['n_eval_queries']))})"
        ax_l.annotate(
            lbl,
            xy=(float(row["n_documents"]), float(row["encode_corpus_sec"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
            zorder=5,
        )

    ax_l.set_xscale("log")
    ax_l.set_yscale("log")
    ax_l.set_xlim(2500, 85000)
    ax_l.set_ylim(16, 400)
    ax_l.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_int(int(round(v)))))
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_int(int(round(v)))))
    ax_l.set_xlabel("Объём корпуса (число документов, лог. шкала)")
    ax_l.set_ylabel("Время кодирования корпуса, с (лог. шкала)")
    ax_l.set_title("А. Масштабирование кодирования корпусов (MPS)", fontweight="bold")
    ax_l.legend(loc="upper left", frameon=True, edgecolor="#CCCCCC")

    # Panel B: mean query vs top-50 document token length across collections (E5 tokenizer)
    e5_feat = all_feat_df[all_feat_df["encoder"] == "e5_small_v2"]
    means = (
        e5_feat.groupby("collection")[["query_token_len", "mean_doc_token_len_top50"]]
        .mean()
        .loc[COLLECTION_ORDER]
    )
    y_pos = np.arange(len(COLLECTION_ORDER))[::-1]
    bar_h = 0.36
    q_vals = means["query_token_len"].to_numpy(dtype=np.float64)
    d_vals = means["mean_doc_token_len_top50"].to_numpy(dtype=np.float64)

    ax_r.barh(
        y_pos + bar_h / 2.0,
        q_vals,
        height=bar_h,
        color="#1F78B4",
        edgecolor="#222222",
        linewidth=0.5,
        label=r"Запрос ($L_q$)",
        zorder=3,
    )
    ax_r.barh(
        y_pos - bar_h / 2.0,
        d_vals,
        height=bar_h,
        color="#A6CEE3",
        edgecolor="#222222",
        linewidth=0.5,
        hatch="///",
        label=r"Документы топ-50 ($\bar{L}_{d,50}$)",
        zorder=3,
    )

    for yi, qv, dv in zip(y_pos, q_vals, d_vals, strict=True):
        ax_r.text(qv + 5.0, yi + bar_h / 2.0, format_ru_float(qv, 1), va="center", ha="left", fontsize=8.0)
        ax_r.text(dv + 5.0, yi - bar_h / 2.0, format_ru_float(dv, 1), va="center", ha="left", fontsize=8.0)

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels([COLLECTION_LABELS_INLINE[c] for c in COLLECTION_ORDER], fontsize=8.8)
    ax_r.set_xlim(0, 390)
    ax_r.set_xlabel("Средняя длина текста до обрезки, токенов (WordPiece)")
    ax_r.set_title("Б. Длины запросов и документов топ-50", fontweight="bold")
    ax_r.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

    fig.tight_layout(w_pad=2.2)
    meta = save_figure_pair(fig, output_dir, "fig_corpus_scale_and_timing")
    meta["metric"] = "corpus_scale_and_timing"
    meta["collections"] = COLLECTION_ORDER
    return meta


def plot_algebraic_identities_and_geometry_space(
    all_feat_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 6.2: numerical accuracy of identities (5.7) and empirical (h(q), e_r(q)) manifold."""
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    k_val = 50.0
    coh = all_feat_df["coherence"].to_numpy(dtype=np.float64)
    mnorm_sq = all_feat_df["mean_norm_sq"].to_numpy(dtype=np.float64)
    cov_tr = all_feat_df["cov_trace"].to_numpy(dtype=np.float64)
    # Exact Equation (5.7) checks matching src/geo_qpp/features.py::verify_geometry_identities
    err_coh = np.abs(coh - (k_val * mnorm_sq - 1.0) / (k_val - 1.0))
    err_tr = np.abs(cov_tr - (1.0 - coh))
    floor_val = 1e-14
    df_err = pd.DataFrame(
        {
            "collection": all_feat_df["collection"].to_numpy(),
            "log_coh": np.log10(np.maximum(err_coh, floor_val)),
            "log_tr": np.log10(np.maximum(err_tr, floor_val)),
        }
    )

    y_pos = np.arange(len(COLLECTION_ORDER))[::-1]
    coh_data = [df_err.loc[df_err["collection"] == c, "log_coh"].to_numpy() for c in COLLECTION_ORDER]
    tr_data = [df_err.loc[df_err["collection"] == c, "log_tr"].to_numpy() for c in COLLECTION_ORDER]

    ax_l.boxplot(
        coh_data,
        positions=y_pos + 0.16,
        orientation="horizontal",
        widths=0.26,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        boxprops={"facecolor": "#1F78B4", "alpha": 0.78, "linewidth": 0.8},
        medianprops={"color": "#111111", "linewidth": 1.3},
        whiskerprops={"color": "#444444", "linewidth": 0.8},
        capprops={"color": "#444444", "linewidth": 0.8},
    )
    ax_l.boxplot(
        tr_data,
        positions=y_pos - 0.16,
        orientation="horizontal",
        widths=0.26,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        boxprops={"facecolor": "#D95F02", "alpha": 0.78, "linewidth": 0.8},
        medianprops={"color": "#111111", "linewidth": 1.3},
        whiskerprops={"color": "#444444", "linewidth": 0.8},
        capprops={"color": "#444444", "linewidth": 0.8},
    )
    ax_l.axvline(-6.0, color="#B2182B", linestyle="--", linewidth=1.2, zorder=4)
    ax_l.text(
        -6.15,
        len(COLLECTION_ORDER) - 0.45,
        r"Допуск $10^{-6}$",
        color="#B2182B",
        fontsize=8.3,
        ha="right",
        va="top",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#B2182B", "lw": 0.6},
    )
    max_coh_val = float(np.max(err_coh))
    max_tr_val = float(np.max(err_tr))

    def _fmt_sci(v: float) -> str:
        e10 = int(np.floor(np.log10(v)))
        m_ru = format_ru_float(v / (10.0 ** e10), 2).replace(",", "{,}")
        return rf"${m_ru} \cdot 10^{{{e10}}}$"

    ax_l.text(
        -8.45,
        2.55,
        "Макс. по 8 752 парам:\n"
        + r"$C(q)$: " + _fmt_sci(max_coh_val) + "\n"
        + r"$\mathrm{tr}(S)$: " + _fmt_sci(max_tr_val),
        fontsize=7.8,
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8F8F8", "edgecolor": "#CCCCCC"},
    )
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([COLLECTION_LABELS_INLINE[c] for c in COLLECTION_ORDER], fontsize=8.7)
    ax_l.set_ylim(-1.25, len(COLLECTION_ORDER) - 0.35)
    ax_l.set_xlim(-14.3, -5.5)
    ax_l.set_xticks([-14, -13, -12, -11, -10, -9, -8, -7, -6])
    ax_l.set_xticklabels(
        [
            r"$\leq 10^{-14}$",
            r"$10^{-13}$",
            r"$10^{-12}$",
            r"$10^{-11}$",
            r"$10^{-10}$",
            r"$10^{-9}$",
            r"$10^{-8}$",
            r"$10^{-7}$",
            r"$10^{-6}$",
        ],
        fontsize=7.8,
    )
    ax_l.set_xlabel("Абсолютная невязка тождества (5.7), float32→float64")
    ax_l.set_title("А. Точность алгебраических тождеств (5.7)", fontweight="bold")
    ax_l.legend(
        handles=[
            mpatches.Patch(facecolor="#1F78B4", alpha=0.78, edgecolor="#222222", label=r"$|C(q) - (K\|\mu\|^2 - 1)/(K - 1)|$"),
            mpatches.Patch(facecolor="#D95F02", alpha=0.78, edgecolor="#222222", label=r"$|\mathrm{tr}(S) - (1 - C(q))|$"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=7.6,
    )

    # Panel B: 2D joint density of h(q) vs e_r(q) + collection centroids
    h_vals = all_feat_df["pc1_share"].to_numpy(dtype=np.float64)
    e_vals = all_feat_df["erank_norm"].to_numpy(dtype=np.float64)
    hb = ax_r.hexbin(
        h_vals,
        e_vals,
        gridsize=36,
        cmap="Blues",
        mincnt=1,
        bins="log",
        linewidths=0.15,
        edgecolors="none",
        zorder=2,
    )
    cbar = fig.colorbar(hb, ax=ax_r, pad=0.02, aspect=24)
    cbar.set_label(r"$\log_{10}(\text{число пар «запрос — энкодер»})$", fontsize=8.5)
    cbar.ax.tick_params(labelsize=8.0)

    # Overlay per-collection medians on BGE and E5
    centroid_offsets = {
        "scifact": (22, 22),
        "cqadupstack_android": (-54, 16),
        "fiqa": (-56, -4),
        "scidocs": (26, 4),
        "nfcorpus": (24, -14),
        "arguana": (-62, -16),
    }
    med_by_coll = all_feat_df.groupby("collection")[["pc1_share", "erank_norm"]].median().loc[COLLECTION_ORDER]
    for coll in COLLECTION_ORDER:
        cx = float(med_by_coll.loc[coll, "pc1_share"])
        cy = float(med_by_coll.loc[coll, "erank_norm"])
        ax_r.scatter(
            [cx],
            [cy],
            s=46,
            color="#D95F02",
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
        )
        dx, dy = centroid_offsets[coll]
        ax_r.annotate(
            SHORT_COLL_LABELS[coll],
            xy=(cx, cy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.1,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "#D95F02", "lw": 0.6, "alpha": 0.9},
            arrowprops={"arrowstyle": "-", "color": "#D95F02", "lw": 0.7},
            zorder=6,
        )

    ax_r.set_xlim(0.03, 0.36)
    ax_r.set_ylim(0.32, 0.90)
    ax_r.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_r.set_xlabel(r"Доля первой главной компоненты $h(q)$")
    ax_r.set_ylabel(r"Нормированный эффективный ранг $e_r(q)$")
    ax_r.set_title(r"Б. Эмпирическая область $(h(q), e_r(q))$ (8 752 пары)", fontweight="bold")

    fig.tight_layout(w_pad=2.0)
    meta = save_figure_pair(fig, output_dir, "fig_algebraic_identities_and_geometry_space")
    meta["metric"] = "algebraic_identities_and_geometry_space"
    meta["collections"] = COLLECTION_ORDER
    return meta


def plot_retrieval_baseline_profile(
    overview_df: pd.DataFrame,
    all_feat_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.1: nDCG@10 and error-rate dumbbells + best relevant rank buckets."""
    fig, axes = plt.subplots(
        1, 3, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0, 1.55]}, sharey=True
    )
    ax_ndcg, ax_err, ax_rank = axes
    y_pos = np.arange(len(COLLECTION_ORDER))[::-1]

    e5_ov = overview_df[overview_df["encoder"] == "e5_small_v2"].set_index("collection").loc[COLLECTION_ORDER]
    bge_ov = overview_df[overview_df["encoder"] == "bge_small_en_v1_5"].set_index("collection").loc[COLLECTION_ORDER]

    # Subpanel A: nDCG@10 dumbbell
    for yi, coll in zip(y_pos, COLLECTION_ORDER, strict=True):
        v_e5 = float(e5_ov.loc[coll, "mean_ndcg_at_10"])
        v_bge = float(bge_ov.loc[coll, "mean_ndcg_at_10"])
        ax_ndcg.plot([v_e5, v_bge], [yi, yi], color="#777777", linewidth=1.6, zorder=2)
    ax_ndcg.scatter(
        e5_ov["mean_ndcg_at_10"],
        y_pos,
        s=58,
        marker="o",
        color=ENC_COLORS["e5_small_v2"],
        edgecolor="#222222",
        linewidth=0.6,
        label="E5-small-v2",
        zorder=4,
    )
    ax_ndcg.scatter(
        bge_ov["mean_ndcg_at_10"],
        y_pos,
        s=58,
        marker="D",
        color=ENC_COLORS["bge_small_en_v1_5"],
        edgecolor="#222222",
        linewidth=0.6,
        label="BGE-small-en-v1.5",
        zorder=4,
    )
    # Highlight ArguAna jump dynamically from data
    y_arg = y_pos[COLLECTION_ORDER.index("arguana")]
    arg_ndcg_e5 = float(e5_ov.loc["arguana", "mean_ndcg_at_10"])
    arg_ndcg_bge = float(bge_ov.loc["arguana", "mean_ndcg_at_10"])
    ax_ndcg.annotate(
        format_ru_float(arg_ndcg_bge - arg_ndcg_e5, 3, signed=True),
        xy=((arg_ndcg_e5 + arg_ndcg_bge) / 2.0, y_arg),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#B2182B",
    )
    ax_ndcg.set_xlim(0.12, 0.78)
    ax_ndcg.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_ndcg.set_xlabel(r"Средний $\mathrm{nDCG@10}$ (выше — лучше)")
    ax_ndcg.set_title(r"А. Качество выдачи $\mathrm{nDCG@10}$", fontweight="bold", fontsize=10.2)
    ax_ndcg.set_yticks(y_pos)
    ax_ndcg.set_yticklabels([COLLECTION_LABELS_INLINE[c] for c in COLLECTION_ORDER], fontsize=8.8)

    # Subpanel B: binary error rate dumbbell
    for yi, coll in zip(y_pos, COLLECTION_ORDER, strict=True):
        v_e5 = float(e5_ov.loc[coll, "error_rate"])
        v_bge = float(bge_ov.loc[coll, "error_rate"])
        ax_err.plot([v_e5, v_bge], [yi, yi], color="#777777", linewidth=1.6, zorder=2)
    ax_err.scatter(
        e5_ov["error_rate"],
        y_pos,
        s=58,
        marker="o",
        color=ENC_COLORS["e5_small_v2"],
        edgecolor="#222222",
        linewidth=0.6,
        zorder=4,
    )
    ax_err.scatter(
        bge_ov["error_rate"],
        y_pos,
        s=58,
        marker="D",
        color=ENC_COLORS["bge_small_en_v1_5"],
        edgecolor="#222222",
        linewidth=0.6,
        zorder=4,
    )
    arg_err_e5 = float(e5_ov.loc["arguana", "error_rate"])
    arg_err_bge = float(bge_ov.loc["arguana", "error_rate"])
    ax_err.annotate(
        f"{format_ru_float(100.0 * (arg_err_bge - arg_err_e5), 1, signed=True)} п.п.",
        xy=((arg_err_e5 + arg_err_bge) / 2.0, y_arg),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#B2182B",
    )
    ax_err.set_xlim(0.08, 0.50)
    ax_err.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_err.set_xlabel(r"Доля ошибок $Y(q)=1$ (ниже — лучше)")
    ax_err.set_title("Б. Частота бинарных ошибок", fontweight="bold", fontsize=10.2)

    # Subpanel C: stacked bars of best relevant rank buckets (E5 upper bar, BGE lower bar per collection)
    eval_df = all_feat_df.dropna(subset=["error_y"]).copy()
    buckets = [
        ("r1", "Ранг 1", "#1B7837"),
        ("r2_10", "Ранги 2–10", "#A6DBA0"),
        ("r11_50", "Ранги 11–50 (окно K=50)", "#FDB863"),
        ("r51_100", "Ранги 51–100", "#E66101"),
        ("gt100", "Вне топ-100", "#762A83"),
    ]

    def bucket_shares(sub_df: pd.DataFrame) -> list[float]:
        r = sub_df["best_relevant_rank_top100"].to_numpy(dtype=np.int64)
        n = float(len(r))
        return [
            float(np.sum(r == 1)) / n,
            float(np.sum((r >= 2) & (r <= 10))) / n,
            float(np.sum((r >= 11) & (r <= 50))) / n,
            float(np.sum((r >= 51) & (r <= 100))) / n,
            float(np.sum(r < 0)) / n,
        ]

    bar_h = 0.34
    for enc_idx, (enc, dy, short_tag) in enumerate(
        [("e5_small_v2", +0.19, "E5"), ("bge_small_en_v1_5", -0.19, "BGE")]
    ):
        for yi, coll in zip(y_pos, COLLECTION_ORDER, strict=True):
            sub = eval_df[(eval_df["encoder"] == enc) & (eval_df["collection"] == coll)]
            shares = bucket_shares(sub)
            left = 0.0
            for b_idx, ((_bk, b_lbl, b_col), sh) in enumerate(zip(buckets, shares, strict=True)):
                ax_rank.barh(
                    yi + dy,
                    100.0 * sh,
                    left=100.0 * left,
                    height=bar_h,
                    color=b_col,
                    edgecolor="white",
                    linewidth=0.5,
                    label=b_lbl if (enc_idx == 0 and yi == y_pos[0]) else None,
                    zorder=3,
                )
                left += sh
            ax_rank.text(
                101.2,
                yi + dy,
                short_tag,
                va="center",
                ha="left",
                fontsize=7.3,
                color=ENC_COLORS[enc],
                fontweight="bold",
            )

    ax_rank.set_xlim(0, 111)
    ax_rank.set_xticks([0, 25, 50, 75, 100])
    ax_rank.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_rank.set_xlabel("Доля оцениваемых запросов по рангу лучшего релевантного документа")
    ax_rank.set_title("В. Структура успехов и промахов по рангам", fontweight="bold", fontsize=10.2)

    h_enc, l_enc = ax_ndcg.get_legend_handles_labels()
    h_bkt, l_bkt = ax_rank.get_legend_handles_labels()
    fig.legend(
        h_enc + h_bkt,
        l_enc + l_bkt,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=7,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=8.2,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=1.2)
    meta = save_figure_pair(fig, output_dir, "fig_retrieval_baseline_profile")
    meta["metric"] = "retrieval_baseline_profile"
    meta["collections"] = COLLECTION_ORDER
    return meta


def plot_feature_shift_distributions(
    all_feat_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.2: cross-collection shift vs within-collection Y=0/Y=1 separation."""
    eval_bge = all_feat_df[
        (all_feat_df["encoder"] == "bge_small_en_v1_5") & (all_feat_df["error_y"].notna())
    ].copy()

    specs = [
        ("s1", r"А. Максимальное сходство $s_1$"),
        ("gap_1_10", r"Б. Разрыв поисковых оценок $s_1 - s_{10}$"),
        ("coherence", r"В. Согласованность выдачи $C(q)$"),
        ("erank_norm", r"Г. Нормированный эффективный ранг $e_r(q)$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), sharex=True)
    x_pos = np.arange(len(COLLECTION_ORDER))

    for ax, (col_name, title) in zip(axes.flat, specs, strict=True):
        ok_groups = [
            eval_bge.loc[(eval_bge["collection"] == c) & (eval_bge["error_y"] == 0), col_name].to_numpy(dtype=np.float64)
            for c in COLLECTION_ORDER
        ]
        err_groups = [
            eval_bge.loc[(eval_bge["collection"] == c) & (eval_bge["error_y"] == 1), col_name].to_numpy(dtype=np.float64)
            for c in COLLECTION_ORDER
        ]
        ax.boxplot(
            ok_groups,
            positions=x_pos - 0.17,
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            boxprops={"facecolor": "#1B9E77", "alpha": 0.78, "linewidth": 0.8},
            medianprops={"color": "#111111", "linewidth": 1.3},
            whiskerprops={"color": "#444444", "linewidth": 0.8},
            capprops={"color": "#444444", "linewidth": 0.8},
        )
        ax.boxplot(
            err_groups,
            positions=x_pos + 0.17,
            widths=0.28,
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            boxprops={"facecolor": "#D95F02", "alpha": 0.82, "linewidth": 0.8},
            medianprops={"color": "#111111", "linewidth": 1.3},
            whiskerprops={"color": "#444444", "linewidth": 0.8},
            capprops={"color": "#444444", "linewidth": 0.8},
        )
        # Equal-collection-weight reference median
        coll_meds = [float(np.median(eval_bge.loc[eval_bge["collection"] == c, col_name])) for c in COLLECTION_ORDER]
        ax.axhline(float(np.mean(coll_meds)), color="#555555", linestyle=":", linewidth=1.0, zorder=1)
        ax.set_title(title, fontweight="bold", fontsize=10.4)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
        ax.set_xticks(x_pos)
        ax.set_xticklabels([COLLECTION_LABELS[c] for c in COLLECTION_ORDER], fontsize=8.6)

    fig.legend(
        handles=[
            mpatches.Patch(facecolor="#1B9E77", alpha=0.78, edgecolor="#222222", label="Успешный поиск (Y(q) = 0)"),
            mpatches.Patch(facecolor="#D95F02", alpha=0.82, edgecolor="#222222", label="Ошибка поиска (Y(q) = 1)"),
            plt.Line2D([0], [0], color="#555555", linestyle=":", linewidth=1.2, label="Средняя медиана по 6 коллекциям"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=9.0,
    )
    fig.suptitle(
        "Межколлекционный сдвиг распределений и разделение классов (BAAI/bge-small-en-v1.5; усы — 5–95%)",
        y=1.03,
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945), h_pad=1.5, w_pad=1.5)
    meta = save_figure_pair(fig, output_dir, "fig_feature_shift_distributions")
    meta["metric"] = "feature_shift_distributions"
    meta["collections"] = COLLECTION_ORDER
    return meta


def plot_loco_vs_scimed_transfer(
    transfer_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.5: paired slopegraph comparing LOCO vs sci_med_holdout AUROC."""
    frames = []
    for mode in ("loco", "sci_med_holdout"):
        for enc in ENCODER_ORDER:
            frames.append(
                pd.read_parquet(transfer_dir / mode / enc / "evaluation" / "metrics_by_collection.parquet")
            )
    df = pd.concat(frames, ignore_index=True)

    preds = ["B2", "B3", "B4", "GEOM_ONLY", "PDQPP"]
    markers = {"B2": "o", "B3": "s", "B4": "^", "GEOM_ONLY": "v", "PDQPP": "D"}

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4), sharex=True, sharey=False)

    for r_idx, enc in enumerate(ENCODER_ORDER):
        for c_idx, coll in enumerate(SCI_MED_ORDER):
            ax = axes[r_idx, c_idx]
            sub = df[(df["encoder"] == enc) & (df["target_collection"] == coll)]
            right_pts: list[tuple[float, str, str]] = []
            left_pts: list[tuple[float, str, str]] = []

            for p in preds:
                v_loco = float(sub[(sub["mode"] == "loco") & (sub["predictor"] == p)]["auroc"].iloc[0])
                v_hold = float(sub[(sub["mode"] == "sci_med_holdout") & (sub["predictor"] == p)]["auroc"].iloc[0])
                ax.plot(
                    [0.0, 1.0],
                    [v_loco, v_hold],
                    color=PREDICTOR_COLORS[p],
                    marker=markers[p],
                    markersize=5.8,
                    linewidth=1.9 if p in ("B3", "B4", "PDQPP") else 1.4,
                    linestyle="-" if p != "GEOM_ONLY" else "--",
                    label=p if (r_idx == 0 and c_idx == 0) else None,
                    zorder=4 if p == "B4" else 3,
                )
                left_pts.append((v_loco, p, PREDICTOR_COLORS[p]))
                right_pts.append((v_hold, p, PREDICTOR_COLORS[p]))

            all_v = [v for v, _, _ in left_pts + right_pts]
            ymin = min(all_v) - 0.082
            ymax = max(all_v) + 0.055
            ax.set_ylim(ymin, ymax)
            min_gap = (ymax - ymin) * 0.082

            def place_labels(pts: list[tuple[float, str, str]], x_coord: float, ha: str, side: str) -> None:
                pts_sorted = sorted(pts, key=lambda t: t[0])
                placed_y: list[float] = []
                for val, pname, col in pts_sorted:
                    ty = val
                    if placed_y and ty - placed_y[-1] < min_gap:
                        ty = placed_y[-1] + min_gap
                    placed_y.append(ty)
                # Shift back down if top exceeded ymax
                if placed_y and placed_y[-1] > ymax - min_gap * 0.45:
                    shift = placed_y[-1] - (ymax - min_gap * 0.45)
                    placed_y = [py - shift for py in placed_y]
                for (val, pname, col), py in zip(pts_sorted, placed_y, strict=True):
                    txt = format_ru_float(val, 4) if side == "right" else format_ru_float(val, 3)
                    ax.annotate(
                        txt,
                        xy=(x_coord, val),
                        xytext=(x_coord + (0.08 if side == "right" else -0.08), py),
                        ha=ha,
                        va="center",
                        fontsize=7.6,
                        fontweight="bold" if pname in ("B3", "B4") else "normal",
                        color=col,
                        arrowprops={"arrowstyle": "-", "color": col, "lw": 0.45, "alpha": 0.6}
                        if abs(py - val) > min_gap * 0.3
                        else None,
                    )

            place_labels(left_pts, 0.0, "right", "left")
            place_labels(right_pts, 1.0, "left", "right")

            d_loco = float(
                sub[(sub["mode"] == "loco") & (sub["predictor"] == "B4")]["auroc"].iloc[0]
                - sub[(sub["mode"] == "loco") & (sub["predictor"] == "B3")]["auroc"].iloc[0]
            )
            d_hold = float(
                sub[(sub["mode"] == "sci_med_holdout") & (sub["predictor"] == "B4")]["auroc"].iloc[0]
                - sub[(sub["mode"] == "sci_med_holdout") & (sub["predictor"] == "B3")]["auroc"].iloc[0]
            )
            ax.text(
                0.50,
                0.04,
                f"B4−B3: {format_ru_float(d_loco, 4, signed=True)} → {format_ru_float(d_hold, 4, signed=True)}",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.6,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC"},
            )
            ax.set_xlim(-0.34, 1.40)
            ax.set_xticks([0.0, 1.0])
            ax.set_xticklabels(["LOCO\n(5 исх.)", "sci_med\n(3 исх.)"], fontsize=8.4)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
            if r_idx == 0:
                ax.set_title(f"{COLLECTION_LABELS_INLINE[coll]}", fontweight="bold", fontsize=10.5)
            if c_idx == 0:
                ax.set_ylabel(f"{ENC_SHORT[enc]}\nAUROC", fontsize=9.2, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=8.8,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935), h_pad=1.4, w_pad=1.2)
    meta = save_figure_pair(fig, output_dir, "fig_loco_vs_scimed_transfer")
    meta["metric"] = "loco_vs_scimed_transfer"
    meta["collections"] = SCI_MED_ORDER
    return meta


def plot_creg_calibration_sensitivity(
    transfer_dir: Path,
    diagnostics_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.9: inner-CV AUROC vs Brier trajectories over C_reg and post-hoc ΔBS stabilization."""
    # Load inner_cv curves from all 6 LOCO folds on BGE-small-en-v1.5
    rows_cv: list[dict[str, Any]] = []
    for coll in COLLECTION_ORDER:
        mpath = transfer_dir / "loco" / "bge_small_en_v1_5" / "models" / f"{coll}.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        for pred in ("B3", "B4"):
            for entry in mdata["models"][pred]["inner_cv"]:
                rows_cv.append(
                    {
                        "collection": coll,
                        "predictor": pred,
                        "C": float(entry["C"]),
                        "inner_auroc": float(entry["mean_inner_auroc"]),
                        "inner_brier": float(entry["mean_inner_brier"]),
                    }
                )
    cv_df = pd.DataFrame(rows_cv)
    cv_mean = cv_df.groupby(["predictor", "C"])[["inner_auroc", "inner_brier"]].mean().reset_index()

    diag_df = pd.read_parquet(diagnostics_dir / "calibration_c_selection_sensitivity.parquet")
    bge_diag = diag_df[(diag_df["mode"] == "loco") & (diag_df["encoder"] == "bge_small_en_v1_5")]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.8, 5.1), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel A: dual-axis inner CV trajectories
    ax_l2 = ax_l.twinx()
    ax_l2.spines["top"].set_visible(False)
    ax_l2.grid(False)

    ax_l.axvspan(0.6e-4, 1.6e-3, color="#FEE8C8", alpha=0.55, zorder=0, label="Зона выбора по AUROC")
    for pred, col, mk in [("B3", PREDICTOR_COLORS["B3"], "s"), ("B4", PREDICTOR_COLORS["B4"], "o")]:
        sub = cv_mean[cv_mean["predictor"] == pred].sort_values("C")
        ax_l.plot(
            sub["C"],
            sub["inner_auroc"],
            color=col,
            marker=mk,
            markersize=5.5,
            linewidth=2.0,
            linestyle="-",
            label=f"{pred}: внутр. AUROC (лев.)",
            zorder=4,
        )
        ax_l2.plot(
            sub["C"],
            sub["inner_brier"],
            color=col,
            marker=mk,
            markersize=5.2,
            linewidth=1.8,
            linestyle="--",
            markerfacecolor="white",
            label=f"{pred}: внутр. BS (прав.)",
            zorder=3,
        )

    ax_l.set_xscale("log")
    ax_l.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    ax_l.set_xticklabels(
        [r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1", "10", "100"], fontsize=8.6
    )
    ax_l.set_ylim(0.715, 0.752)
    ax_l2.set_ylim(0.166, 0.214)
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 3)))
    ax_l2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 3)))
    ax_l.set_xlabel(r"Параметр $L_2$-регуляризации $C_{\mathrm{reg}}$ (лог. шкала)")
    ax_l.set_ylabel("Средний внутренний AUROC (сплошная)")
    ax_l2.set_ylabel("Средняя внутренняя BS (пунктир)")
    ax_l.set_title("А. Траектории внутренней валидации (BGE, LOCO)", fontweight="bold", fontsize=10.3)

    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_l2.get_legend_handles_labels()
    ax_l.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=7.6,
    )

    # Panel B: ΔBS (B4 − B3) primary vs post-hoc Brier-CV across 6 collections + macro on BGE
    b3_d = bge_diag[bge_diag["predictor"] == "B3"].set_index("target_collection").loc[COLLECTION_ORDER]
    b4_d = bge_diag[bge_diag["predictor"] == "B4"].set_index("target_collection").loc[COLLECTION_ORDER]

    prim_diff = (b4_d["primary_brier"] - b3_d["primary_brier"]).to_numpy(dtype=np.float64)
    post_diff = (b4_d["posthoc_brier"] - b3_d["posthoc_brier"]).to_numpy(dtype=np.float64)
    prim_all = np.append(prim_diff, float(np.mean(prim_diff)))
    post_all = np.append(post_diff, float(np.mean(post_diff)))
    labels_x = [SHORT_COLL_LABELS[c] for c in COLLECTION_ORDER] + ["Макро"]
    x = np.arange(len(labels_x))
    w = 0.36

    ax_r.bar(
        x - w / 2.0,
        prim_all,
        width=w,
        color="#D95F02",
        edgecolor="#222222",
        linewidth=0.6,
        label="Основной протокол (AUROC-CV)",
        zorder=3,
    )
    ax_r.bar(
        x + w / 2.0,
        post_all,
        width=w,
        color="#1F78B4",
        edgecolor="#222222",
        linewidth=0.6,
        hatch="//",
        label="Post-hoc диагностика (Brier-CV)",
        zorder=3,
    )
    ax_r.axhline(0.0, color="#222222", linewidth=0.9, zorder=4)
    ax_r.axvline(5.5, color="#888888", linestyle=":", linewidth=0.9)

    for xi, pv, qv in zip(x, prim_all, post_all, strict=True):
        if abs(pv) >= 0.015:
            va = "bottom" if pv >= 0 else "top"
            dy = 0.0012 if pv >= 0 else -0.0012
            ax_r.text(
                xi - w / 2.0,
                pv + dy,
                format_ru_float(pv, 4, signed=True),
                ha="center",
                va=va,
                fontsize=7.3,
                fontweight="bold",
                color="#A63603",
            )
        if xi in (0, 1, 4):
            va2 = "bottom" if qv >= 0 else "top"
            dy2 = 0.0014 if qv >= 0 else -0.0014
            ax_r.text(
                xi + w / 2.0 + 0.06,
                qv + dy2,
                format_ru_float(qv, 4, signed=True),
                ha="center",
                va=va2,
                fontsize=7.1,
                color="#08519C",
                bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
            )

    ax_r.set_ylim(-0.036, 0.030)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels_x, fontsize=8.6)
    ax_r.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 3, signed=(v != 0))))
    ax_r.set_ylabel(r"$\Delta \mathrm{BS}$ (B4 − B3), ниже — в пользу B4")
    ax_r.set_title(r"Б. Исчезновение скачков $\Delta\mathrm{BS}$ при Brier-CV (BGE)", fontweight="bold", fontsize=10.3)
    ax_r.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC", fontsize=8.0)

    fig.tight_layout(w_pad=2.4)
    meta = save_figure_pair(fig, output_dir, "fig_creg_calibration_sensitivity")
    meta["metric"] = "creg_calibration_sensitivity"
    meta["collections"] = COLLECTION_ORDER
    return meta


def plot_weights_and_feature_correlations(
    analysis_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.10: standardized B4 fold weights and within-collection Spearman correlation heatmap."""
    coef_df = pd.read_parquet(analysis_dir / "model_coefficients_summary.parquet")
    corr_df = pd.read_parquet(analysis_dir / "feature_correlations_by_collection.parquet")

    b4_loco = coef_df[(coef_df["mode"] == "loco") & (coef_df["predictor"] == "B4")]
    feat_order = [
        "s1",
        "gap_1_2",
        "gap_1_10",
        "mean_top10",
        "std_top10",
        "slope_top50",
        "p90_minus_p10_top50",
        "query_token_len",
        "mean_doc_token_len_top50",
        "coherence",
        "pairwise_sim_var",
        "erank_norm",
        "pc1_share",
    ]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.6, 6.2), gridspec_kw={"width_ratios": [0.95, 1.45]}
    )

    # Panel A: standardized B4 weights (mean + min-max across 6 LOCO folds)
    y_pos = np.arange(len(feat_order))[::-1]
    # Background shading by feature family
    ax_l.axhspan(3.5, 12.5, color="#F0F5FA", alpha=0.7, zorder=0)
    ax_l.axhspan(2.5, 3.5, color="#EDF8E9", alpha=0.8, zorder=0)
    ax_l.axhspan(-0.5, 2.5, color="#FFF2E6", alpha=0.85, zorder=0)
    ax_l.axvline(0.0, color="#333333", linewidth=0.9, zorder=2)

    for enc, dy, mk in [("e5_small_v2", +0.16, "o"), ("bge_small_en_v1_5", -0.16, "D")]:
        sub = b4_loco[b4_loco["encoder"] == enc]
        stats = sub.groupby("feature")["standardized_coef"].agg(["mean", "min", "max"]).loc[feat_order]
        means = stats["mean"].to_numpy(dtype=np.float64)
        mins = stats["min"].to_numpy(dtype=np.float64)
        maxs = stats["max"].to_numpy(dtype=np.float64)
        ax_l.hlines(
            y_pos + dy,
            mins,
            maxs,
            color=ENC_COLORS[enc],
            linewidth=2.0,
            alpha=0.8,
            zorder=3,
        )
        ax_l.scatter(
            means,
            y_pos + dy,
            s=36,
            marker=mk,
            color=ENC_COLORS[enc],
            edgecolor="#222222",
            linewidth=0.5,
            label=ENC_SHORT[enc],
            zorder=4,
        )

    ax_l.text(0.165, 12.2, "B2: оценки\nи длины", fontsize=7.6, color="#08519C", ha="right", va="top")
    ax_l.text(0.165, 3.35, "B3: C(q)", fontsize=7.6, color="#238B45", ha="right", va="top")
    ax_l.text(0.165, 2.30, "B4: спектр\nи V(q)", fontsize=7.6, color="#A63603", ha="right", va="top")

    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([FEATURE_MATH_LABELS[f] for f in feat_order], fontsize=9.2)
    ax_l.set_xlim(-0.21, 0.18)
    ax_l.set_ylim(-0.6, 12.6)
    ax_l.xaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_l.set_xlabel("Стандартизованный вес (среднее и размах по 6 фолдам)")
    ax_l.set_title("А. Стандартизованные веса модели B4 (LOCO)", fontweight="bold", fontsize=10.3)
    ax_l.legend(loc="lower left", frameon=True, edgecolor="#CCCCCC", fontsize=8.2)

    # Panel B: diverging heatmap of Spearman(feature, Y(q)) across 6 collections x 2 encoders
    hm_rows = [
        ("s1", r"$s_1$"),
        ("gap_1_10", r"$s_1 - s_{10}$"),
        ("std_top10", r"$\sigma_{10}$"),
        ("slope_top50", r"$\beta_{50}$"),
        ("coherence", r"$C(q)$"),
        ("pairwise_sim_var", r"$V(q)$"),
        ("erank_norm", r"$e_r(q)$"),
        ("pc1_share", r"$h(q)$"),
        ("PDQPP_SEL", r"$-\mathrm{PDQPP}$"),
    ]
    mat = np.zeros((len(hm_rows), 12), dtype=np.float64)
    col_labels: list[str] = []
    for e_idx, enc in enumerate(ENCODER_ORDER):
        pdqpp_feat = "neg_pdqpp_k1_5_k2_10_k3_10" if enc == "e5_small_v2" else "neg_pdqpp_k1_5_k2_10_k3_5"
        for c_idx, coll in enumerate(COLLECTION_ORDER):
            j = e_idx * 6 + c_idx
            col_labels.append(SHORT_COLL_LABELS[coll])
            sub = corr_df[(corr_df["encoder"] == enc) & (corr_df["collection"] == coll)].set_index("feature")
            for r_i, (fkey, _flbl) in enumerate(hm_rows):
                actual_k = pdqpp_feat if fkey == "PDQPP_SEL" else fkey
                mat[r_i, j] = float(sub.loc[actual_k, "spearman_error_y"])

    im = ax_r.imshow(mat, cmap="RdBu_r", vmin=-0.45, vmax=0.45, aspect="auto")
    ax_r.grid(False)
    for r_i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[r_i, j]
            txt_col = "white" if abs(val) >= 0.28 else "#111111"
            ax_r.text(
                j,
                r_i,
                format_ru_float(val, 2, signed=True),
                ha="center",
                va="center",
                fontsize=7.0,
                color=txt_col,
            )

    # Vertical separator between E5 and BGE blocks + horizontal separators by feature group
    ax_r.axvline(5.5, color="#111111", linewidth=1.8)
    ax_r.axhline(3.5, color="#333333", linewidth=1.0, linestyle="--")
    ax_r.axhline(4.5, color="#333333", linewidth=1.0, linestyle="--")
    ax_r.axhline(7.5, color="#333333", linewidth=1.0, linestyle="--")

    # Highlight SCIDOCS (BGE) geometric collapse and ArguAna columns
    ax_r.add_patch(
        mpatches.Rectangle((9.5, 4.5), 1.0, 3.0, fill=False, edgecolor="#111111", linewidth=1.7, linestyle="-")
    )
    ax_r.add_patch(
        mpatches.Rectangle((2.5, -0.5), 1.0, 9.0, fill=False, edgecolor="#7570B3", linewidth=1.4, linestyle=":")
    )
    ax_r.add_patch(
        mpatches.Rectangle((8.5, -0.5), 1.0, 9.0, fill=False, edgecolor="#7570B3", linewidth=1.4, linestyle=":")
    )

    ax_r.set_xticks(np.arange(12))
    ax_r.set_xticklabels(col_labels, rotation=32, ha="right", fontsize=8.1)
    ax_r.set_yticks(np.arange(len(hm_rows)))
    ax_r.set_yticklabels([lbl for _, lbl in hm_rows], fontsize=9.0)
    ax_r.text(
        0.25,
        1.015,
        "E5-small-v2",
        transform=ax_r.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=ENC_COLORS["e5_small_v2"],
    )
    ax_r.text(
        0.75,
        1.015,
        "BGE-small-en-v1.5",
        transform=ax_r.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=ENC_COLORS["bge_small_en_v1_5"],
    )
    ax_r.set_title("Б. Корреляция Спирмена признаков с ошибкой Y(q)", fontweight="bold", fontsize=10.3, pad=28)

    cbar = fig.colorbar(im, ax=ax_r, pad=0.02, aspect=26)
    cbar.set_label(r"Спирмен $\rho(\text{признак}, Y(q))$", fontsize=8.6)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    cbar.ax.tick_params(labelsize=8.0)

    fig.tight_layout(w_pad=1.6)
    meta = save_figure_pair(fig, output_dir, "fig_weights_and_feature_correlations")
    meta["metric"] = "weights_and_feature_correlations"
    meta["collections"] = COLLECTION_ORDER
    return meta


def plot_case_studies_profiles(
    analysis_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Figure 7.11: top-50 score profiles and covariance eigenspectra on 4 contrasting cases."""
    q_df = pd.read_parquet(analysis_dir / "case_studies_queries.parquet").set_index("case_id")
    p_df = pd.read_parquet(analysis_dir / "case_studies_profiles.parquet")

    case_specs = [
        ("C04", "C04: SCIDOCS (BGE), ранг 31 — сбой B4", "#D95F02", "-", "o"),
        ("C07", "C07: ArguAna (E5), >100 — успех PDQPP", "#C51B7D", "--", "D"),
        ("C11", "C11: SCIDOCS (BGE), ранг 13 — неполн. qrels", "#1F78B4", "-.", "s"),
        ("C12", "C12: SciFact (E5), >100 — полный промах", "#33A02C", ":", "^"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.2))
    ax_raw, ax_norm, ax_eig, ax_cum = axes.flat

    ranks = np.arange(1, 51)
    eig_idx = np.arange(1, 16)
    cum_idx = np.arange(1, 26)

    for cid, label, color, ls, mk in case_specs:
        sub = p_df[p_df["case_id"] == cid].sort_values("rank")
        scores = sub["score"].to_numpy(dtype=np.float64)
        eigs = sub["cov_eigval_norm"].to_numpy(dtype=np.float64)
        rel_mask = sub["is_relevant"].to_numpy(dtype=bool)

        # Panel A: raw cosine scores s_k
        ax_raw.plot(ranks, scores, color=color, linestyle=ls, linewidth=1.9, label=label, zorder=3)
        if np.any(rel_mask):
            ax_raw.scatter(
                ranks[rel_mask],
                scores[rel_mask],
                s=75,
                marker="*",
                color=color,
                edgecolor="#111111",
                linewidth=0.6,
                zorder=5,
            )

        # Panel B: normalized score decay (s_k - s_50)/(s_1 - s_50)
        denom = max(float(scores[0] - scores[-1]), 1e-12)
        s_norm = (scores - scores[-1]) / denom
        ax_norm.plot(ranks, s_norm, color=color, linestyle=ls, linewidth=1.9, zorder=3)
        if np.any(rel_mask):
            ax_norm.scatter(
                ranks[rel_mask],
                s_norm[rel_mask],
                s=75,
                marker="*",
                color=color,
                edgecolor="#111111",
                linewidth=0.6,
                zorder=5,
            )

        # Panel C: top-15 normalized covariance eigenvalues
        ax_eig.plot(
            eig_idx,
            eigs[:15],
            color=color,
            linestyle=ls,
            marker=mk,
            markersize=4.5,
            linewidth=1.8,
            zorder=3,
        )

        # Panel D: cumulative explained variance over first 25 components
        cum_var = np.cumsum(eigs)[:25]
        ax_cum.plot(
            cum_idx,
            cum_var,
            color=color,
            linestyle=ls,
            marker=mk,
            markevery=3,
            markersize=4.6,
            linewidth=1.9,
            zorder=3,
        )

    # Panel A polish
    ax_raw.axvline(10, color="#555555", linestyle="--", linewidth=1.0)
    ax_raw.text(10.8, 0.908, "Топ-10", fontsize=8.0, color="#444444", va="top")
    ax_raw.set_xlim(1, 50)
    ax_raw.set_ylim(0.68, 0.92)
    ax_raw.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_raw.set_xlabel("Ранг документа k в выдаче топ-50")
    ax_raw.set_ylabel(r"Косинусное сходство $s_k$")
    ax_raw.set_title("А. Исходные профили поисковых оценок топ-50", fontweight="bold", fontsize=10.2)

    # Panel B polish
    ax_norm.axvline(10, color="#555555", linestyle="--", linewidth=1.0)
    ax_norm.text(10.8, 0.96, "Граница топ-10\n(" + r"$\star$" + " — релев. док.)", fontsize=8.0, color="#444444", va="top")
    ax_norm.set_xlim(1, 50)
    ax_norm.set_ylim(-0.04, 1.05)
    ax_norm.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_norm.set_xlabel("Ранг документа k в выдаче топ-50")
    ax_norm.set_ylabel(r"Нормированный спад $(s_k - s_{50})/(s_1 - s_{50})$")
    ax_norm.set_title("Б. Форма спада оценок (без сдвига уровня)", fontweight="bold", fontsize=10.2)

    # Panel C polish
    ax_eig.set_xlim(1, 15)
    ax_eig.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax_eig.set_ylim(0.0, 0.31)
    ax_eig.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_eig.set_xlabel("Номер главной компоненты j ковариации S")
    ax_eig.set_ylabel(r"Нормированное собств. значение $\lambda_j / \mathrm{tr}(S)$")
    ax_eig.set_title(r"В. Спектр ковариационной матрицы топ-50 ($j=1\ldots 15$)", fontweight="bold", fontsize=10.2)
    ax_eig.annotate(
        r"C04: $h(q) = 0{,}277$",
        xy=(1, float(q_df.loc["C04", "pc1_share"])),
        xytext=(3.2, 0.275),
        fontsize=8.0,
        fontweight="bold",
        color="#D95F02",
        arrowprops={"arrowstyle": "->", "color": "#D95F02", "lw": 0.9},
    )
    ax_eig.annotate(
        r"C12: $h(q) = 0{,}063$",
        xy=(1, float(q_df.loc["C12", "pc1_share"])),
        xytext=(3.8, 0.145),
        fontsize=8.0,
        fontweight="bold",
        color="#33A02C",
        arrowprops={"arrowstyle": "->", "color": "#33A02C", "lw": 0.9},
    )

    # Panel D polish
    ax_cum.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0)
    ax_cum.text(24.5, 0.515, "50% дисперсии", ha="right", va="bottom", fontsize=7.8, color="#555555")
    ax_cum.set_xlim(1, 25)
    ax_cum.set_xticks([1, 5, 10, 15, 20, 25])
    ax_cum.set_ylim(0.0, 1.02)
    ax_cum.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_ru_float(v, 2)))
    ax_cum.set_xlabel("Число главных компонент m")
    ax_cum.set_ylabel(r"Накопленная доля дисперсии $\sum_{j=1}^m \lambda_j / \mathrm{tr}(S)$")
    ax_cum.set_title("Г. Концентрация спектра (накопленная дисперсия)", fontweight="bold", fontsize=10.2)

    summary_lines = [
        f"{cid}: "
        + r"$e_r$=" + format_ru_float(float(q_df.loc[cid, "erank_norm"]), 3)
        + ", "
        + r"$h$=" + format_ru_float(float(q_df.loc[cid, "pc1_share"]), 3)
        for cid, _, _, _, _ in case_specs
    ]
    ax_cum.text(
        0.97,
        0.05,
        "\n".join(summary_lines),
        transform=ax_cum.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94},
    )

    handles, labels = ax_raw.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=8.6,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.915), h_pad=1.6, w_pad=1.5)
    meta = save_figure_pair(fig, output_dir, "fig_case_studies_profiles")
    meta["metric"] = "case_studies_profiles"
    meta["cases"] = [c for c, _, _, _, _ in case_specs]
    return meta


def generate_extended_figures(
    collections_dir: Path = DEFAULT_COLLECTIONS_DIR,
    transfer_dir: Path = DEFAULT_TRANSFER_DIR,
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    diagnostics_dir: Path = DEFAULT_DIAGNOSTICS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Generate all 8 extended diagnostic figures and merge metadata into figures_manifest.json."""
    primary_font = configure_serif_typography()
    overview_df = pd.read_parquet(collections_dir / "retrieval_overview.parquet")
    all_feat_df = _load_all_features_and_labels(collections_dir)

    ext_meta = [
        plot_corpus_scale_and_timing(overview_df, all_feat_df, output_dir),
        plot_algebraic_identities_and_geometry_space(all_feat_df, output_dir),
        plot_retrieval_baseline_profile(overview_df, all_feat_df, output_dir),
        plot_feature_shift_distributions(all_feat_df, output_dir),
        plot_loco_vs_scimed_transfer(transfer_dir, output_dir),
        plot_creg_calibration_sensitivity(transfer_dir, diagnostics_dir, output_dir),
        plot_weights_and_feature_correlations(analysis_dir, output_dir),
        plot_case_studies_profiles(analysis_dir, output_dir),
    ]

    manifest_path = output_dir / "figures_manifest.json"
    existing_by_stem: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in old.get("figures", []):
            existing_by_stem[entry["stem"]] = entry
    for entry in ext_meta:
        existing_by_stem[entry["stem"]] = entry

    ordered_stems = [
        "fig_corpus_scale_and_timing",
        "fig_algebraic_identities_and_geometry_space",
        "fig_retrieval_baseline_profile",
        "fig_feature_shift_distributions",
        "fig_delta_auroc_forest",
        "fig_predictors_auroc",
        "fig_loco_vs_scimed_transfer",
        "fig_reliability_diagrams",
        "fig_predictors_risk09",
        "fig_risk_coverage_curves",
        "fig_creg_calibration_sensitivity",
        "fig_weights_and_feature_correlations",
        "fig_case_studies_profiles",
    ]
    merged_figures = [existing_by_stem[s] for s in ordered_stems if s in existing_by_stem]
    for s, entry in existing_by_stem.items():
        if s not in ordered_stems:
            merged_figures.append(entry)

    manifest = {
        "primary_font": primary_font,
        "pdf_fonttype": int(plt.rcParams["pdf.fonttype"]),
        "n_figures": len(merged_figures),
        "figures": merged_figures,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "primary_font": primary_font,
        "n_extended_generated": len(ext_meta),
        "n_total_manifest": len(merged_figures),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build extended diagnostic, domain-shift, weight, and case-study figures."
    )
    parser.add_argument("--collections-dir", type=Path, default=DEFAULT_COLLECTIONS_DIR)
    parser.add_argument("--transfer-dir", type=Path, default=DEFAULT_TRANSFER_DIR)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_DIAGNOSTICS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_extended_figures(
        collections_dir=args.collections_dir,
        transfer_dir=args.transfer_dir,
        analysis_dir=args.analysis_dir,
        diagnostics_dir=args.diagnostics_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
