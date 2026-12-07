"""Generate publication-grade Figure 5.1 (transfer protocol isolation schema) in docs/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "docs" / "figures"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    fc: str,
    ec: str,
    title_color: str = "#111827",
    lw: float = 1.4,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.8,
        color="#374151",
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#374151",
    ls: str = "-",
    lw: float = 1.4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=color,
        linestyle=ls,
        linewidth=lw,
        zorder=5,
    )
    ax.add_patch(arr)


def generate_protocol_schema(out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background contour zones
    src_zone = FancyBboxPatch(
        (0.015, 0.34),
        0.46,
        0.62,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#F2F7FC",
        edgecolor="#1F78B4",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    tgt_zone = FancyBboxPatch(
        (0.515, 0.34),
        0.47,
        0.62,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#FFF8F1",
        edgecolor="#D95F02",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    eval_zone = FancyBboxPatch(
        (0.015, 0.02),
        0.97,
        0.23,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#F4F6F8",
        edgecolor="#4B5563",
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(src_zone)
    ax.add_patch(tgt_zone)
    ax.add_patch(eval_zone)

    ax.text(
        0.245,
        0.935,
        "Контур обучения и настройки (исходные коллекции)",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#14537E",
        zorder=4,
    )
    ax.text(
        0.750,
        0.935,
        "Контур инференса (новая целевая коллекция)",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#9A3412",
        zorder=4,
    )

    # Source contour boxes
    _draw_box(
        ax,
        0.04,
        0.74,
        0.41,
        0.145,
        "Исходные коллекции (LOCO: 5 / Holdout: 3)",
        r"Корпуса, запросы и эталонная разметка qrels $\rightarrow Y(q)$",
        fc="#FFFFFF",
        ec="#1F78B4",
    )
    _draw_box(
        ax,
        0.04,
        0.555,
        0.41,
        0.135,
        "Внутренняя проверка по коллекциям",
        r"Стандартизация (равные веса), подбор $C_{\mathrm{reg}}$ и $(k_2, k_3)$",
        fc="#FFFFFF",
        ec="#1F78B4",
    )
    _draw_box(
        ax,
        0.04,
        0.37,
        0.41,
        0.135,
        "Зафиксированный предиктор",
        r"Замороженные веса $(w, b)$, масштаб признаков и калибратор",
        fc="#E6F1FA",
        ec="#14537E",
        lw=1.6,
    )

    # Target contour boxes
    _draw_box(
        ax,
        0.54,
        0.74,
        0.42,
        0.145,
        "Целевая коллекция (отложенная)",
        "Полный корпус и тестовые запросы без целевой разметки",
        fc="#FFFFFF",
        ec="#D95F02",
    )
    _draw_box(
        ax,
        0.54,
        0.555,
        0.42,
        0.135,
        "Поиск топ-100 и признаки топ-50",
        r"Оценки $s_i$, длины, $C(q)$, $V(q)$, $e_r(q)$, $h(q)$ и PDQPP",
        fc="#FFFFFF",
        ec="#D95F02",
    )
    _draw_box(
        ax,
        0.54,
        0.37,
        0.42,
        0.135,
        r"Замороженные прогнозы риска $p(q)$",
        "Сохраняются на диске до любого чтения целевых qrels",
        fc="#FDECE0",
        ec="#9A3412",
        lw=1.6,
    )

    # Leakage control barrier
    ax.plot([0.01, 0.99], [0.295, 0.295], color="#B91C1C", linestyle=(0, (5, 3)), linewidth=1.6, zorder=4)
    ax.text(
        0.50,
        0.295,
        "  Граница контроля утечки: целевая разметка недоступна при обучении, настройке и прогнозе  ",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#991B1B",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "#FCA5A5", "boxstyle": "round,pad=0.22", "lw": 0.9},
        zorder=6,
    )

    # Evaluation contour boxes
    _draw_box(
        ax,
        0.04,
        0.055,
        0.38,
        0.155,
        "Разметка целевой коллекции (qrels)",
        r"Фильтр $R(q) \neq \varnothing$; метки ошибки $Y(q)$ и $\mathrm{nDCG@10}$",
        fc="#FFFFFF",
        ec="#4B5563",
    )
    _draw_box(
        ax,
        0.49,
        0.055,
        0.47,
        0.155,
        "Итоговая оценка переноса (evaluate_transfer.py)",
        "AUROC, AP, Спирмен, BS, калибровка, Risk@0,9, 95% бутстреп (10 000)",
        fc="#E5E7EB",
        ec="#1F2937",
        lw=1.6,
    )

    # Arrows
    _draw_arrow(ax, (0.245, 0.74), (0.245, 0.692), color="#1F78B4")
    _draw_arrow(ax, (0.245, 0.555), (0.245, 0.507), color="#1F78B4")
    _draw_arrow(ax, (0.750, 0.74), (0.750, 0.692), color="#D95F02")
    _draw_arrow(ax, (0.750, 0.555), (0.750, 0.507), color="#D95F02")
    # Predictor transfer arrow (source -> target frozen predictions)
    _draw_arrow(ax, (0.452, 0.437), (0.538, 0.437), color="#1F2937", lw=1.6)
    # Evaluation arrows
    _draw_arrow(ax, (0.750, 0.37), (0.750, 0.212), color="#9A3412", lw=1.5)
    _draw_arrow(ax, (0.422, 0.132), (0.488, 0.132), color="#374151", lw=1.5)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    png_path = out_dir / "fig_transfer_protocol_schema.png"
    pdf_path = out_dir / "fig_transfer_protocol_schema.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return png_path, pdf_path


if __name__ == "__main__":
    p_png, p_pdf = generate_protocol_schema()
    print(f"Generated {p_png} and {p_pdf}")
