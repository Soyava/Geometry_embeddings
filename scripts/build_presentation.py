"""Build HSE FCS PMI defense presentation in both vector Beamer PDF and editable PPTX."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LATEX_DIR = PROJECT_ROOT / "latex"
OUT_THESIS_DIR = PROJECT_ROOT / "outputs" / "thesis"
ROOT_PDF = PROJECT_ROOT / "Презентация_геометрия_эмбеддингов.pdf"
ROOT_PPTX = PROJECT_ROOT / "Презентация_геометрия_эмбеддингов.pptx"


BEAMER_TEX = r"""\documentclass[aspectratio=169,10pt]{beamer}
\usepackage{cmap}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[english,russian]{babel}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{colortbl}

\definecolor{hseNavy}{HTML}{002D6E}
\definecolor{hseBlue}{HTML}{1F78B4}
\definecolor{hseSlate}{HTML}{334155}
\definecolor{hseGray}{HTML}{64748B}
\definecolor{hseAccentBg}{HTML}{EEF4FA}

% Strictly 3 text font sizes across the entire presentation: 14pt, 10pt, 8pt
\newcommand{\szTitle}{\fontsize{14pt}{17pt}\selectfont}
\newcommand{\szBody}{\fontsize{10pt}{12.5pt}\selectfont}
\newcommand{\szSmall}{\fontsize{8pt}{10pt}\selectfont}

\usetheme{default}
\usecolortheme{default}
\setbeamertemplate{navigation symbols}{}
\setbeamersize{text margin left=5.5mm,text margin right=5.5mm}

\setbeamercolor{frametitle}{fg=hseNavy,bg=white}
\setbeamercolor{title}{fg=hseNavy}
\setbeamercolor{structure}{fg=hseNavy}
\setbeamercolor{normal text}{fg=hseSlate,bg=white}
\setbeamercolor{itemize item}{fg=hseNavy}
\setbeamercolor{enumerate item}{fg=hseNavy}

\setbeamerfont{frametitle}{series=\bfseries,size=\szTitle}
\setbeamerfont{normal text}{size=\szBody}
\setbeamerfont{itemize/enumerate body}{size=\szBody}
\setbeamerfont{itemize/enumerate subbody}{size=\szBody}
\setbeamerfont{author in head/foot}{size=\szSmall}
\setbeamerfont{date in head/foot}{size=\szSmall}

\setbeamertemplate{frametitle}{%
  \vspace{1.6mm}%
  {\szTitle\bfseries\color{hseNavy}\insertframetitle\par}%
  \vspace{0.8mm}%
  {\color{hseNavy!30}\hrule height 0.6pt}%
  \vspace{-1.0mm}%
}

\setbeamertemplate{footline}{%
  \leavevmode%
  \hbox{%
    \begin{beamercolorbox}[wd=.82\paperwidth,ht=2.4ex,dp=1.0ex,leftskip=5.5mm]{author in head/foot}%
      \szSmall\color{hseGray} Елисеев П.А., БПМИ 2411 \quad|\quad ФКН НИУ ВШЭ
    \end{beamercolorbox}%
    \begin{beamercolorbox}[wd=.18\paperwidth,ht=2.4ex,dp=1.0ex,rightskip=5.5mm]{date in head/foot}%
      \hfill\szSmall\color{hseNavy}\insertframenumber{} / \inserttotalframenumber
    \end{beamercolorbox}%
  }%
}

\begin{document}

% ==================== SLIDE 1: TITLE ====================
{
\setbeamertemplate{footline}{}
\begin{frame}[plain]
  \vspace{0.35cm}
  \noindent{\szSmall\color{hseNavy}\bfseries НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ «ВЫСШАЯ ШКОЛА ЭКОНОМИКИ»}\\
  {\szSmall\color{hseSlate} Факультет компьютерных наук \quad|\quad ОП «Прикладная математика и информатика»}
  \par\vspace{0.18cm}
  {\color{hseNavy}\hrule height 1.2pt}
  \vspace{1.10cm}

  {\szTitle\bfseries\color{hseNavy} Локальная геометрия эмбеддингов для прогнозирования ошибок семантического поиска на новых коллекциях\par}
  \vspace{0.28cm}
  {\szBody\color{hseBlue} Курсовая работа, 3 курс ПМИ\par}

  \vspace{1.15cm}
  {\szBody\color{hseSlate}\raggedright
  Автор: Елисеев Павел Алексеевич, группа БПМИ 2411\\[6pt]
  Научный руководитель: Андреева Дарья Александровна, преподаватель ФКН НИУ ВШЭ\par}

  \vfill
  \noindent{\szSmall\color{hseGray} УДК 004.89:004.912 \hfill Москва, 2026}
  \vspace{0.20cm}
\end{frame}
}

% ==================== SLIDE 2: PROBLEM ====================
\begin{frame}[t]{Ошибки плотного поиска на новых коллекциях}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.70cm,height=5.86cm,keepaspectratio]{../outputs/figures/fig_retrieval_baseline_profile.pdf}
  \par\vspace{0.16cm}
  \begin{minipage}{\textwidth}
    \szBody\raggedright
    Ошибка: $Y(q) = \mathbb{I}[R(q) \cap T_{10}(q) = \varnothing]$ (промах топ-10 на 14,3-44,0\% запросов).\\[3pt]
    Цель: оценить риск $p(q)$ по топ-50 без \texttt{qrels} (6 корпусов BEIR, 123\,783 док., 4\,371 запрос).
  \end{minipage}
\end{frame}

% ==================== SLIDE 3: GEOMETRY & PREDICTORS ====================
\begin{frame}[t]{Локальная геометрия выдачи топ-50 и предикторы}
  \vspace{0.08cm}
  \noindent\szBody\raggedright
  Исследовательский вопрос: повышают ли $V(q)$, $e_r(q)$ и $h(q)$ в окне $K = 50$ точность прогноза ошибки сверх профиля оценок \texttt{B2} и $C(q)$ (\texttt{B3}) при переносе?\par
  \vspace{0.22cm}
  \begin{columns}[T,onlytextwidth]
    \begin{column}{0.49\textwidth}
      \szBody
      \setlength{\abovedisplayskip}{2pt}
      \setlength{\belowdisplayskip}{4pt}
      \begin{align*}
        C(q) &= \tfrac{2}{K(K-1)}\textstyle\sum_{i<j} z_i^\top z_j\\
        V(q) &= \tfrac{2}{K(K-1)}\textstyle\sum_{i<j} (a_{ij}-C(q))^2\\
        S &= \tfrac{1}{K-1}\textstyle\sum_{i=1}^{K}(z_i-\mu)(z_i-\mu)^\top\\
        h(q) &= u_1, \quad u_j = \tfrac{\lambda_j}{\sum_l \lambda_l}\\
        e_r(q) &= \frac{\exp(-\sum_j u_j \ln u_j)}{\min(m, K-1)}
      \end{align*}
      \vspace{0.08cm}
      \noindent{\szSmall\raggedright
      Утверждение 5.1: $C(q) = \frac{K\|\mu\|_2^2 - 1}{K-1}$ и $\operatorname{tr}(S) = 1 - C(q)$; норма $\mu$ и след $S$ линейно выражаются через $C(q)$.\par}
    \end{column}
    \begin{column}{0.49\textwidth}
      \szSmall
      \setlength{\tabcolsep}{3pt}
      \renewcommand{\arraystretch}{1.20}
      \begin{tabular}{@{}lcl@{}}
        \toprule
        \textbf{Код} & $d$ & \textbf{Состав признаков} \\
        \midrule
        \texttt{B0} & 0 & Константа (средняя доля ошибок) \\
        \texttt{B1a} & 1 & Максимум оценки $s_1$ \\
        \texttt{B1b} & 1 & Отрыв первого ранга $s_1 - s_2$ \\
        \texttt{B2} & 9 & Профиль оценок и $L_q, \bar{L}_{d,50}$ \\
        \texttt{B3} & 10 & \texttt{B2} + согласованность $C(q)$ \\
        \rowcolor{hseAccentBg}\texttt{B4} & 13 & \texttt{B3} + $V(q), e_r(q), h(q)$ \\
        \texttt{GEOM} & 4 & Только $C(q), V(q), e_r(q), h(q)$ \\
        \texttt{PDQPP} & $4{\times}4$ & Проекц. смещение [9] + калибр. \\
        \bottomrule
      \end{tabular}
    \end{column}
  \end{columns}
\end{frame}

% ==================== SLIDE 4: PROTOCOL ====================
\begin{frame}[t]{Протокол оценки переноса без утечки разметки}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.80cm,height=6.42cm,keepaspectratio]{../docs/figures/fig_transfer_protocol_schema.pdf}
  \par\vspace{0.14cm}
  \begin{minipage}{\textwidth}
    \szBody\centering
    $L_2$-регрессия с равными весами коллекций; режимы \texttt{LOCO} ($5 \to 1$) и holdout ($3 \to 3$).
  \end{minipage}
\end{frame}

% ==================== SLIDE 5: FEATURE SHIFT ====================
\begin{frame}[c]{Сдвиг распределений признаков между коллекциями}
  \begin{columns}[c,onlytextwidth]
    \begin{column}{0.74\textwidth}
      \centering
      \includegraphics[width=10.95cm,height=6.90cm,keepaspectratio]{../outputs/figures/fig_feature_shift_distributions.pdf}
    \end{column}
    \begin{column}{0.24\textwidth}
      \szBody\raggedright
      \begin{itemize}\setlength\itemsep{10pt}
        \item Сдвиг медиан $s_1$ и $C(q)$ между коллекциями больше разрыва классов внутри одной коллекции.
        \item Спад $s_1 - s_{10}$ разделяет классы на 5 коллекциях, но теряет контраст на \texttt{ArguAna}.
      \end{itemize}
    \end{column}
  \end{columns}
\end{frame}

% ==================== SLIDE 6: MAIN RESULT DELTA AUROC ====================
\begin{frame}[t]{Сравнение B4 и B3 при переносе на новую коллекцию}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.80cm,height=6.32cm,keepaspectratio]{../outputs/figures/fig_delta_auroc_forest.pdf}
  \par\vspace{0.14cm}
  \begin{minipage}{\textwidth}
    \szBody\centering
    Макро-AUROC \texttt{B4}/\texttt{B3}: $0{,}7267$/$0{,}7276$ (E5), $0{,}7409$/$0{,}7457$ (BGE); \texttt{SCIDOCS} (BGE): $-0{,}0216$.
  \end{minipage}
\end{frame}

% ==================== SLIDE 7: ALL PREDICTORS & ARGUANA ====================
\begin{frame}[c]{Качество предикторов по коллекциям в режиме LOCO}
  \begin{columns}[c,onlytextwidth]
    \begin{column}{0.72\textwidth}
      \centering
      \includegraphics[width=10.65cm,height=7.10cm,keepaspectratio]{../outputs/figures/fig_predictors_auroc.pdf}
    \end{column}
    \begin{column}{0.26\textwidth}
      \szBody\raggedright
      \begin{itemize}\setlength\itemsep{8pt}
        \item Переход от $s_1$ к профилю \texttt{B2} даёт $+0{,}058\dots+0{,}062$ макро-AUROC.
        \item На контраргументах \texttt{ArguAna} лидирует \texttt{PDQPP}: $0{,}6044$ (E5) и $0{,}6289$ (BGE).
        \item Выигрыш \texttt{PDQPP} у \texttt{B4} на \texttt{ArguAna} значим: $+0{,}0606$ и $+0{,}0535$.
      \end{itemize}
    \end{column}
  \end{columns}
\end{frame}

% ==================== SLIDE 8: SCI_MED HOLDOUT ====================
\begin{frame}[t]{Исключение научно-медицинской группы коллекций}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.80cm,height=6.32cm,keepaspectratio]{../outputs/figures/fig_loco_vs_scimed_transfer.pdf}
  \par\vspace{0.14cm}
  \begin{minipage}{\textwidth}
    \szBody\centering
    Без \texttt{SciFact}, \texttt{NFCorpus} и \texttt{SCIDOCS} модели \texttt{B2}-\texttt{B3} стабильны; падение \texttt{B4} на \texttt{SCIDOCS} до $-0{,}0315$.
  \end{minipage}
\end{frame}

% ==================== SLIDE 9: CALIBRATION & RISK@0.9 ====================
\begin{frame}[t]{Селективный риск и калибровка вероятностей ошибки}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.65cm,height=5.75cm,keepaspectratio]{../outputs/figures/fig_creg_calibration_sensitivity.pdf}
  \par\vspace{0.16cm}
  \begin{minipage}{\textwidth}
    \szBody\raggedright
    Модели \texttt{B2}-\texttt{B4} снижают \texttt{Risk@0,9} на 3,6-3,9 п.п. к \texttt{B0} (\texttt{B4} и \texttt{B3} равны в 18 из 18 проверок).\\[3pt]
    Отбор $C_{\text{reg}}$ по AUROC выбирает $10^{-4}$ (44/54) и сжимает прогнозы; Brier-CV убирает сжатие.
  \end{minipage}
\end{frame}

% ==================== SLIDE 10: WEIGHTS & CORRELATIONS ====================
\begin{frame}[t]{Веса модели B4 и корреляции признаков с ошибкой}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.80cm,height=6.32cm,keepaspectratio]{../outputs/figures/fig_weights_and_feature_correlations.pdf}
  \par\vspace{0.14cm}
  \begin{minipage}{\textwidth}
    \szBody\centering
    Веса геометрии в 3-6 раз слабее весов оценок; на \texttt{SCIDOCS} (BGE) их корреляция близка к нулю.
  \end{minipage}
\end{frame}

% ==================== SLIDE 11: CASE STUDIES ====================
\begin{frame}[t]{Разбор показательных поисковых выдач}
  \vspace{0.04cm}
  \centering
  \includegraphics[width=14.80cm,height=6.48cm,keepaspectratio]{../outputs/figures/fig_case_studies_profiles.pdf}
  \par\vspace{0.12cm}
  \begin{minipage}{\textwidth}
    \szBody\centering
    \texttt{C04}: кластер сбивает \texttt{B4}; \texttt{C07}: \texttt{PDQPP} ловит ложную близость; \texttt{C11}: неполные \texttt{qrels}.
  \end{minipage}
\end{frame}

% ==================== SLIDE 12: CONCLUSIONS (STAYS FOR Q&A) ====================
\begin{frame}[t]{Основные результаты и рекомендации}
  \vspace{0.12cm}
  \begin{columns}[T,onlytextwidth]
    \begin{column}{0.53\textwidth}
      \szBody\raggedright
      {\bfseries\color{hseNavy} Основные результаты}\\[5pt]
      \begin{enumerate}\setlength\itemsep{5pt}
        \item Добавление $V(q)$, $e_r(q)$ и $h(q)$ в \texttt{B4} не повышает AUROC к \texttt{B3} ($0{,}7267$ против $0{,}7276$ на E5; $0{,}7409$ против $0{,}7457$ на BGE).
        \item Профиль \texttt{B2} снижает \texttt{Risk@0,9} на 3,6-3,9 п.п. и устойчив без научно-мед. коллекций в обучении.
        \item На \texttt{ArguAna} метод \texttt{PDQPP} значимо обходит \texttt{B2}-\texttt{B4} (AUROC $0{,}6044$ и $0{,}6289$).
        \item Выбор $C_{\text{reg}}$ по оценке Брайера убирает сжатие вероятностей, возникающее при отборе по AUROC.
      \end{enumerate}
    \end{column}
    \begin{column}{0.43\textwidth}
      \szBody\raggedright
      {\bfseries\color{hseNavy} Рекомендации для практики}\\[5pt]
      \begin{itemize}\setlength\itemsep{5pt}
        \item Асимметричный поиск и RAG: использовать \texttt{B2} или \texttt{PDQPP} без ковариации топ-50.
        \item Поиск контраргументов: использовать \texttt{PDQPP}.
        \item Для откалиброванных вероятностей выбирать $C_{\text{reg}}$ по оценке Брайера.
      \end{itemize}
      \vspace{0.30cm}
      {\bfseries\color{hseNavy} Код и воспроизводимость}\\[4pt]
      {\szSmall\texttt{github.com/Soyava/Geometry\_embeddings}\\
      Релиз \texttt{v1.0.0}: 36 модулей Python, 54 автотеста \texttt{pytest}.}
    \end{column}
  \end{columns}
\end{frame}

% ==================== BACKUP SLIDES ====================
\appendix
\begin{frame}[t]{Резерв 1. Точность тождеств (5.7) и спектр выдачи}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.70cm,height=5.86cm,keepaspectratio]{../outputs/figures/fig_algebraic_identities_and_geometry_space.pdf}
  \par\vspace{0.18cm}
  \begin{minipage}{\textwidth}
    \szBody\centering
    Невязки Утверждения 5.1 ниже $5{,}5 \cdot 10^{-9}$ на 8\,752 парах (допуск $10^{-6}$); 0,54 мс/запрос.
  \end{minipage}
\end{frame}

\begin{frame}[c]{Резерв 2. Селективный риск Risk@0,9 по коллекциям}
  \begin{columns}[c,onlytextwidth]
    \begin{column}{0.70\textwidth}
      \centering
      \includegraphics[width=10.35cm,height=7.22cm,keepaspectratio]{../outputs/figures/fig_predictors_risk09.pdf}
    \end{column}
    \begin{column}{0.28\textwidth}
      \szSmall\raggedright
      {\bfseries\color{hseNavy} Оценка Брайера (макро-LOCO)}\\[5pt]
      \setlength{\tabcolsep}{4pt}
      \renewcommand{\arraystretch}{1.18}
      \begin{tabular}{@{}lcc@{}}
        \toprule
        \textbf{Модель} & \textbf{E5} & \textbf{BGE} \\
        \midrule
        \texttt{B0} & 0,2258 & 0,2013 \\
        \texttt{B2} & 0,2190 & 0,1808 \\
        \texttt{B3} & 0,2312 & 0,1854 \\
        \texttt{B4} & 0,2318 & 0,1805 \\
        \texttt{GEOM} & 0,2277 & 0,2009 \\
        \rowcolor{hseAccentBg}\texttt{PDQPP} & \textbf{0,1973} & \textbf{0,1727} \\
        \bottomrule
      \end{tabular}
      \par\vspace{0.25cm}
      В основном протоколе калибратор \texttt{PDQPP} даёт лучшую оценку Брайера на 10 из 12 пар.
    \end{column}
  \end{columns}
\end{frame}

\begin{frame}[t]{Резерв 3. Время расчётов и список литературы}
  \vspace{0.05cm}
  \centering
  \includegraphics[width=14.60cm,height=5.70cm,keepaspectratio]{../outputs/figures/fig_corpus_scale_and_timing.pdf}
  \par\vspace{0.14cm}
  \begin{minipage}{\textwidth}
    \szSmall\raggedright
    Apple M1 Pro (MPS): 123\,783 док. за 10,8 мин (E5) и 10,3 мин (BGE); геометрия топ-50 - 0,54 мс/запрос.\\[3pt]
    {[4]} Thakur et al. BEIR, 2021. \enspace {[8]} Vlachou, Macdonald, 2024. \enspace {[9]} Datta et al. PDQPP, 2025.\\[1pt]
    {[10]} Rottach et al., 2026. \enspace {[11]} Vesely et al., 2026. \enspace {[12]} Chifu et al., 2025. \enspace {[14]} Roy, Vetterli, 2007.
  \end{minipage}
\end{frame}

\end{document}
"""


def compile_beamer_pdf() -> dict[str, Any]:
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_THESIS_DIR.mkdir(parents=True, exist_ok=True)
    tex_path = LATEX_DIR / "presentation.tex"
    tex_path.write_text(BEAMER_TEX, encoding="utf-8")

    pdflatex_bin = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    if not Path(pdflatex_bin).is_file():
        raise FileNotFoundError(f"pdflatex not found: {pdflatex_bin}")

    overfull_warnings: list[str] = []
    for pass_num in (1, 2):
        proc = subprocess.run(
            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "presentation.tex"],
            cwd=str(LATEX_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-35:])
            raise RuntimeError(f"Beamer pdflatex pass {pass_num} failed:\n{tail}\n{proc.stderr}")
        if pass_num == 2:
            overfull_warnings = [
                line.strip()
                for line in proc.stdout.splitlines()
                if "Overfull \\vbox" in line or "Overfull \\hbox" in line
            ]

    built_pdf = LATEX_DIR / "presentation.pdf"
    shutil.copy2(built_pdf, ROOT_PDF)
    shutil.copy2(built_pdf, OUT_THESIS_DIR / ROOT_PDF.name)
    for ext in (".aux", ".log", ".out", ".toc", ".nav", ".snm", ".pdf"):
        (LATEX_DIR / f"presentation{ext}").unlink(missing_ok=True)

    from pypdf import PdfReader

    n_slides = len(PdfReader(str(ROOT_PDF)).pages)
    font_sizes = sorted(set(re.findall(r"\\fontsize\{([^}]+)\}", BEAMER_TEX)))
    return {
        "tex_path": str(tex_path),
        "pdf_path": str(ROOT_PDF),
        "slides": n_slides,
        "pdf_bytes": ROOT_PDF.stat().st_size,
        "font_sizes": font_sizes,
        "overfull_warnings": overfull_warnings,
    }


def build_pptx() -> dict[str, Any]:
    """Build editable native 16:9 PowerPoint presentation matching the Beamer deck."""
    from PIL import Image
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    FONT_NAME = "Arial"

    # Strictly 3 font sizes across the entire PowerPoint presentation
    SZ_TITLE = Pt(24)
    SZ_BODY = Pt(15)
    SZ_SMALL = Pt(11)

    NAVY = RGBColor(0x00, 0x2D, 0x6E)
    BLUE = RGBColor(0x1F, 0x78, 0xB4)
    SLATE = RGBColor(0x33, 0x41, 0x55)
    GRAY = RGBColor(0x64, 0x74, 0x8B)
    RULE = RGBColor(0xB3, 0xC2, 0xD6)
    ACCENT_BG = RGBColor(0xEE, 0xF4, 0xFA)
    HDR_BG = RGBColor(0xE2, 0xEB, 0xF5)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)

    SLIDE_W = 13.333
    SLIDE_H = 7.5
    SLIDE_AREA = SLIDE_W * SLIDE_H
    TOTAL_SLIDES = 15

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank_layout = prs.slide_layouts[6]

    pic_area_ratios: dict[int, float] = {}

    def add_run(p, text: str, size, color: RGBColor = SLATE, bold: bool = False) -> None:
        r = p.add_run()
        r.text = text
        r.font.name = FONT_NAME
        r.font.size = size
        r.font.bold = bold
        r.font.color.rgb = color

    def add_chrome(slide, title: str, num: int) -> None:
        tb = slide.shapes.add_textbox(Inches(0.47), Inches(0.16), Inches(12.40), Inches(0.48))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        p = tf.paragraphs[0]
        add_run(p, title, SZ_TITLE, NAVY, bold=True)

        rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.47), Inches(0.68), Inches(12.40), Inches(0.02))
        rule.fill.solid()
        rule.fill.fore_color.rgb = RULE
        rule.line.fill.background()

        ft = slide.shapes.add_textbox(Inches(0.47), Inches(7.16), Inches(10.5), Inches(0.26))
        ft.text_frame.margin_left = ft.text_frame.margin_right = ft.text_frame.margin_top = ft.text_frame.margin_bottom = Inches(0)
        fp = ft.text_frame.paragraphs[0]
        add_run(fp, "Елисеев П.А., БПМИ 2411  |  ФКН НИУ ВШЭ", SZ_SMALL, GRAY)

        fn = slide.shapes.add_textbox(Inches(11.35), Inches(7.16), Inches(1.52), Inches(0.26))
        fn.text_frame.margin_left = fn.text_frame.margin_right = fn.text_frame.margin_top = fn.text_frame.margin_bottom = Inches(0)
        fnp = fn.text_frame.paragraphs[0]
        fnp.alignment = PP_ALIGN.RIGHT
        add_run(fnp, f"{num} / {TOTAL_SLIDES}", SZ_SMALL, NAVY)

    def add_lines(
        slide,
        left: float,
        top: float,
        w: float,
        h: float,
        lines: list[str],
        size=SZ_BODY,
        align=PP_ALIGN.LEFT,
        space_after: int = 5,
        color: RGBColor = SLATE,
    ) -> None:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space_after)
            add_run(p, line, size, color)

    def add_bullets(
        slide,
        left: float,
        top: float,
        w: float,
        h: float,
        items: list[str],
        size=SZ_BODY,
        prefix: str = "• ",
        space_after: int = 10,
    ) -> None:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after)
            marker = f"{i + 1}. " if prefix == "1. " else prefix
            add_run(p, f"{marker}{item}", size, SLATE)

    def add_picture_fit(slide, slide_num: int, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
        with Image.open(img_path) as im:
            iw, ih = im.size
        ratio = iw / float(ih)
        w = max_w
        h = w / ratio
        if h > max_h:
            h = max_h
            w = h * ratio
        cx = left + (max_w - w) / 2.0
        cy = top + (max_h - h) / 2.0
        slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))
        pic_area_ratios[slide_num] = round((w * h) / SLIDE_AREA, 4)

    def add_styled_table(
        slide,
        left: float,
        top: float,
        w: float,
        h: float,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float],
        highlight_row: int | None = None,
        bold_cells: set[tuple[int, int]] | None = None,
        align_cols: list[PP_ALIGN] | None = None,
    ) -> None:
        n_rows = len(rows) + 1
        n_cols = len(headers)
        tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(w), Inches(h))
        tbl = tbl_shape.table
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)

        for j, hdr_text in enumerate(headers):
            cell = tbl.cell(0, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = HDR_BG
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = align_cols[j] if align_cols else PP_ALIGN.LEFT
            add_run(p, hdr_text, SZ_SMALL, NAVY, bold=True)

        for i, row_vals in enumerate(rows):
            for j, val in enumerate(row_vals):
                cell = tbl.cell(i + 1, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = ACCENT_BG if highlight_row == i else WHITE
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                p = cell.text_frame.paragraphs[0]
                p.alignment = align_cols[j] if align_cols else PP_ALIGN.LEFT
                is_bold = bool(bold_cells and (i, j) in bold_cells)
                add_run(p, val, SZ_SMALL, NAVY if is_bold else SLATE, bold=is_bold)

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank_layout)
    hdr = s1.shapes.add_textbox(Inches(0.55), Inches(0.45), Inches(12.23), Inches(0.62))
    hdr.text_frame.margin_left = hdr.text_frame.margin_top = Inches(0)
    hp1 = hdr.text_frame.paragraphs[0]
    add_run(hp1, "НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ «ВЫСШАЯ ШКОЛА ЭКОНОМИКИ»", SZ_SMALL, NAVY, bold=True)
    hp2 = hdr.text_frame.add_paragraph()
    hp2.space_before = Pt(3)
    add_run(hp2, "Факультет компьютерных наук  |  ОП «Прикладная математика и информатика»", SZ_SMALL, SLATE)

    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.16), Inches(12.23), Inches(0.035))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tt = s1.shapes.add_textbox(Inches(0.55), Inches(2.05), Inches(12.23), Inches(1.85))
    tt.text_frame.word_wrap = True
    tt.text_frame.margin_left = tt.text_frame.margin_top = Inches(0)
    tp1 = tt.text_frame.paragraphs[0]
    add_run(
        tp1,
        "Локальная геометрия эмбеддингов для прогнозирования ошибок семантического поиска на новых коллекциях",
        SZ_TITLE,
        NAVY,
        bold=True,
    )
    tp2 = tt.text_frame.add_paragraph()
    tp2.space_before = Pt(14)
    add_run(tp2, "Курсовая работа, 3 курс ПМИ", SZ_BODY, BLUE)

    add_lines(
        s1,
        0.55,
        4.55,
        12.23,
        1.20,
        [
            "Автор: Елисеев Павел Алексеевич, группа БПМИ 2411",
            "Научный руководитель: Андреева Дарья Александровна, преподаватель ФКН НИУ ВШЭ",
        ],
        size=SZ_BODY,
        space_after=8,
    )

    bot_l = s1.shapes.add_textbox(Inches(0.55), Inches(6.95), Inches(6.0), Inches(0.32))
    bot_l.text_frame.margin_left = bot_l.text_frame.margin_top = Inches(0)
    add_run(bot_l.text_frame.paragraphs[0], "УДК 004.89:004.912", SZ_SMALL, GRAY)
    bot_r = s1.shapes.add_textbox(Inches(6.78), Inches(6.95), Inches(6.0), Inches(0.32))
    bot_r.text_frame.margin_right = bot_r.text_frame.margin_top = Inches(0)
    brp = bot_r.text_frame.paragraphs[0]
    brp.alignment = PP_ALIGN.RIGHT
    add_run(brp, "Москва, 2026", SZ_SMALL, GRAY)

    # Slide 2: Problem & baseline error rates
    s2 = prs.slides.add_slide(blank_layout)
    add_chrome(s2, "Ошибки плотного поиска на новых коллекциях", 2)
    add_picture_fit(s2, 2, PROJECT_ROOT / "outputs/figures/fig_retrieval_baseline_profile.png", 0.47, 0.80, 12.40, 5.00)
    add_lines(
        s2,
        0.47,
        5.88,
        12.40,
        1.10,
        [
            "Ошибка: Y(q) = I[R(q) ∩ T₁₀(q) = ∅] (промах топ-10 на 14,3-44,0% запросов).",
            "Цель: оценить риск p(q) по топ-50 без qrels (6 корпусов BEIR, 123 783 док., 4 371 запрос).",
        ],
        size=SZ_BODY,
        space_after=6,
    )

    # Slide 3: Geometry & Predictors
    s3 = prs.slides.add_slide(blank_layout)
    add_chrome(s3, "Локальная геометрия выдачи топ-50 и предикторы", 3)
    add_lines(
        s3,
        0.47,
        0.86,
        12.40,
        0.65,
        [
            "Исследовательский вопрос: повышают ли V(q), e_r(q) и h(q) в окне K = 50 точность прогноза ошибки сверх профиля оценок B2 и C(q) (B3) при переносе?",
        ],
        size=SZ_BODY,
        space_after=0,
    )
    add_lines(
        s3,
        0.47,
        1.78,
        6.10,
        3.40,
        [
            "C(q) = 2 / (K(K − 1)) · Σ_{i<j} z_iᵀ z_j",
            "V(q) = 2 / (K(K − 1)) · Σ_{i<j} (a_ij − C(q))²",
            "S = 1 / (K − 1) · Σ_{i=1..K} (z_i − μ)(z_i − μ)ᵀ",
            "h(q) = u₁,   u_j = λ_j / Σ_l λ_l",
            "e_r(q) = exp(−Σ_j u_j ln u_j) / min(m, K − 1)",
        ],
        size=SZ_BODY,
        space_after=10,
    )
    add_lines(
        s3,
        0.47,
        5.35,
        6.10,
        1.10,
        [
            "Утверждение 5.1: C(q) = (K‖μ‖₂² − 1) / (K − 1) и tr(S) = 1 − C(q); норма μ и след S линейно выражаются через C(q).",
        ],
        size=SZ_SMALL,
        space_after=0,
    )
    add_styled_table(
        s3,
        6.80,
        1.72,
        6.07,
        4.40,
        headers=["Код", "d", "Состав признаков"],
        rows=[
            ["B0", "0", "Константа (средняя доля ошибок)"],
            ["B1a", "1", "Максимум оценки s₁"],
            ["B1b", "1", "Отрыв первого ранга s₁ − s₂"],
            ["B2", "9", "Профиль оценок и L_q, L̄_d,50"],
            ["B3", "10", "B2 + согласованность C(q)"],
            ["B4", "13", "B3 + V(q), e_r(q), h(q)"],
            ["GEOM", "4", "Только C(q), V(q), e_r(q), h(q)"],
            ["PDQPP", "4×4", "Проекц. смещение [9] + калибр."],
        ],
        col_widths=[1.05, 0.72, 4.30],
        highlight_row=5,
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT],
    )

    # Slide 4: Transfer protocol
    s4 = prs.slides.add_slide(blank_layout)
    add_chrome(s4, "Протокол оценки переноса без утечки разметки", 4)
    add_picture_fit(s4, 4, PROJECT_ROOT / "docs/figures/fig_transfer_protocol_schema.png", 0.47, 0.78, 12.40, 5.55)
    add_lines(
        s4,
        0.47,
        6.46,
        12.40,
        0.55,
        [
            "L₂-регрессия с равными весами коллекций; режимы LOCO (5 → 1) и holdout (3 → 3).",
        ],
        size=SZ_BODY,
        align=PP_ALIGN.CENTER,
    )

    # Slide 5: Feature shift
    s5 = prs.slides.add_slide(blank_layout)
    add_chrome(s5, "Сдвиг распределений признаков между коллекциями", 5)
    add_picture_fit(s5, 5, PROJECT_ROOT / "outputs/figures/fig_feature_shift_distributions.png", 0.45, 0.80, 9.35, 6.15)
    add_bullets(
        s5,
        9.95,
        1.85,
        2.93,
        4.30,
        [
            "Сдвиг медиан s₁ и C(q) между коллекциями больше разрыва классов внутри одной коллекции.",
            "Спад s₁ − s₁₀ разделяет классы на 5 коллекциях, но теряет контраст на ArguAna.",
        ],
        size=SZ_BODY,
        space_after=16,
    )

    # Slide 6: Main result delta AUROC
    s6 = prs.slides.add_slide(blank_layout)
    add_chrome(s6, "Сравнение B4 и B3 при переносе на новую коллекцию", 6)
    add_picture_fit(s6, 6, PROJECT_ROOT / "outputs/figures/fig_delta_auroc_forest.png", 0.47, 0.78, 12.40, 5.45)
    add_lines(
        s6,
        0.47,
        6.40,
        12.40,
        0.60,
        [
            "Макро-AUROC B4/B3: 0,7267/0,7276 (E5), 0,7409/0,7457 (BGE); SCIDOCS (BGE): −0,0216.",
        ],
        size=SZ_BODY,
        align=PP_ALIGN.CENTER,
    )

    # Slide 7: All predictors & ArguAna
    s7 = prs.slides.add_slide(blank_layout)
    add_chrome(s7, "Качество предикторов по коллекциям в режиме LOCO", 7)
    add_picture_fit(s7, 7, PROJECT_ROOT / "outputs/figures/fig_predictors_auroc.png", 0.45, 0.80, 9.05, 6.15)
    add_bullets(
        s7,
        9.65,
        1.55,
        3.23,
        4.80,
        [
            "Переход от s₁ к профилю B2 даёт +0,058…+0,062 макро-AUROC.",
            "На контраргументах ArguAna лидирует PDQPP: 0,6044 (E5) и 0,6289 (BGE).",
            "Выигрыш PDQPP у B4 на ArguAna значим: +0,0606 и +0,0535.",
        ],
        size=SZ_BODY,
        space_after=14,
    )

    # Slide 8: sci_med holdout
    s8 = prs.slides.add_slide(blank_layout)
    add_chrome(s8, "Исключение научно-медицинской группы коллекций", 8)
    add_picture_fit(s8, 8, PROJECT_ROOT / "outputs/figures/fig_loco_vs_scimed_transfer.png", 0.47, 0.78, 12.40, 5.50)
    add_lines(
        s8,
        0.47,
        6.42,
        12.40,
        0.60,
        [
            "Без SciFact, NFCorpus и SCIDOCS модели B2-B3 стабильны; падение B4 на SCIDOCS до −0,0315.",
        ],
        size=SZ_BODY,
        align=PP_ALIGN.CENTER,
    )

    # Slide 9: Risk@0.9 & calibration
    s9 = prs.slides.add_slide(blank_layout)
    add_chrome(s9, "Селективный риск и калибровка вероятностей ошибки", 9)
    add_picture_fit(s9, 9, PROJECT_ROOT / "outputs/figures/fig_creg_calibration_sensitivity.png", 0.47, 0.80, 12.40, 5.00)
    add_lines(
        s9,
        0.47,
        5.88,
        12.40,
        1.10,
        [
            "Модели B2-B4 снижают Risk@0,9 на 3,6-3,9 п.п. к B0 (B4 и B3 равны в 18 из 18 проверок).",
            "Отбор C_reg по AUROC выбирает 10⁻⁴ (44/54) и сжимает прогнозы; Brier-CV убирает сжатие.",
        ],
        size=SZ_BODY,
        space_after=6,
    )

    # Slide 10: Weights & feature correlations
    s10 = prs.slides.add_slide(blank_layout)
    add_chrome(s10, "Веса модели B4 и корреляции признаков с ошибкой", 10)
    add_picture_fit(s10, 10, PROJECT_ROOT / "outputs/figures/fig_weights_and_feature_correlations.png", 0.47, 0.78, 12.40, 5.45)
    add_lines(
        s10,
        0.47,
        6.40,
        12.40,
        0.60,
        [
            "Веса геометрии в 3-6 раз слабее весов оценок; на SCIDOCS (BGE) их корреляция близка к нулю.",
        ],
        size=SZ_BODY,
        align=PP_ALIGN.CENTER,
    )

    # Slide 11: Case studies
    s11 = prs.slides.add_slide(blank_layout)
    add_chrome(s11, "Разбор показательных поисковых выдач", 11)
    add_picture_fit(s11, 11, PROJECT_ROOT / "outputs/figures/fig_case_studies_profiles.png", 0.47, 0.78, 12.40, 5.55)
    add_lines(
        s11,
        0.47,
        6.46,
        12.40,
        0.55,
        [
            "C04: кластер сбивает B4; C07: PDQPP ловит ложную близость; C11: неполные qrels.",
        ],
        size=SZ_BODY,
        align=PP_ALIGN.CENTER,
    )

    # Slide 12: Conclusions & recommendations (stays for Q&A)
    s12 = prs.slides.add_slide(blank_layout)
    add_chrome(s12, "Основные результаты и рекомендации", 12)
    h12_l = s12.shapes.add_textbox(Inches(0.47), Inches(0.96), Inches(6.65), Inches(0.36))
    h12_l.text_frame.margin_left = h12_l.text_frame.margin_top = Inches(0)
    add_run(h12_l.text_frame.paragraphs[0], "Основные результаты", SZ_BODY, NAVY, bold=True)
    add_bullets(
        s12,
        0.47,
        1.40,
        6.65,
        5.30,
        [
            "Добавление V(q), e_r(q) и h(q) в B4 не повышает AUROC к B3 (0,7267 против 0,7276 на E5; 0,7409 против 0,7457 на BGE).",
            "Профиль B2 снижает Risk@0,9 на 3,6-3,9 п.п. и устойчив без научно-мед. коллекций в обучении.",
            "На ArguAna метод PDQPP значимо обходит B2-B4 (AUROC 0,6044 и 0,6289).",
            "Выбор C_reg по оценке Брайера убирает сжатие вероятностей, возникающее при отборе по AUROC.",
        ],
        size=SZ_BODY,
        prefix="1. ",
        space_after=12,
    )

    h12_r = s12.shapes.add_textbox(Inches(7.45), Inches(0.96), Inches(5.42), Inches(0.36))
    h12_r.text_frame.margin_left = h12_r.text_frame.margin_top = Inches(0)
    add_run(h12_r.text_frame.paragraphs[0], "Рекомендации для практики", SZ_BODY, NAVY, bold=True)
    add_bullets(
        s12,
        7.45,
        1.40,
        5.42,
        3.20,
        [
            "Асимметричный поиск и RAG: использовать B2 или PDQPP без ковариации топ-50.",
            "Поиск контраргументов: использовать PDQPP.",
            "Для откалиброванных вероятностей выбирать C_reg по оценке Брайера.",
        ],
        size=SZ_BODY,
        space_after=12,
    )

    h12_c = s12.shapes.add_textbox(Inches(7.45), Inches(4.90), Inches(5.42), Inches(0.36))
    h12_c.text_frame.margin_left = h12_c.text_frame.margin_top = Inches(0)
    add_run(h12_c.text_frame.paragraphs[0], "Код и воспроизводимость", SZ_BODY, NAVY, bold=True)
    add_lines(
        s12,
        7.45,
        5.32,
        5.42,
        1.10,
        [
            "github.com/Soyava/Geometry_embeddings",
            "Релиз v1.0.0: 36 модулей Python, 54 автотеста pytest.",
        ],
        size=SZ_SMALL,
        space_after=4,
    )

    # Backup 13: Algebraic identities & spectrum domain
    s13 = prs.slides.add_slide(blank_layout)
    add_chrome(s13, "Резерв 1. Точность тождеств (5.7) и спектр выдачи", 13)
    add_picture_fit(s13, 13, PROJECT_ROOT / "outputs/figures/fig_algebraic_identities_and_geometry_space.png", 0.47, 0.80, 12.40, 5.00)
    add_lines(
        s13,
        0.47,
        5.96,
        12.40,
        0.80,
        [
            "Невязки Утверждения 5.1 ниже 5,5·10⁻⁹ на 8 752 парах (допуск 10⁻⁶); 0,54 мс/запрос.",
        ],
        size=SZ_BODY,
        align=PP_ALIGN.CENTER,
    )

    # Backup 14: Risk@0.9 + Brier summary table
    s14 = prs.slides.add_slide(blank_layout)
    add_chrome(s14, "Резерв 2. Селективный риск Risk@0,9 по коллекциям", 14)
    add_picture_fit(s14, 14, PROJECT_ROOT / "outputs/figures/fig_predictors_risk09.png", 0.45, 0.80, 8.70, 6.22)
    h14_r = s14.shapes.add_textbox(Inches(9.35), Inches(1.20), Inches(3.52), Inches(0.32))
    h14_r.text_frame.margin_left = h14_r.text_frame.margin_top = Inches(0)
    add_run(h14_r.text_frame.paragraphs[0], "Оценка Брайера (макро-LOCO)", SZ_SMALL, NAVY, bold=True)
    add_styled_table(
        s14,
        9.35,
        1.58,
        3.52,
        2.75,
        headers=["Модель", "E5", "BGE"],
        rows=[
            ["B0", "0,2258", "0,2013"],
            ["B2", "0,2190", "0,1808"],
            ["B3", "0,2312", "0,1854"],
            ["B4", "0,2318", "0,1805"],
            ["GEOM", "0,2277", "0,2009"],
            ["PDQPP", "0,1973", "0,1727"],
        ],
        col_widths=[1.22, 1.15, 1.15],
        highlight_row=5,
        bold_cells={(5, 1), (5, 2)},
        align_cols=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
    )
    add_lines(
        s14,
        9.35,
        4.60,
        3.52,
        1.40,
        [
            "В основном протоколе калибратор PDQPP даёт лучшую оценку Брайера на 10 из 12 пар.",
        ],
        size=SZ_SMALL,
        space_after=0,
    )

    # Backup 15: Scaling & references
    s15 = prs.slides.add_slide(blank_layout)
    add_chrome(s15, "Резерв 3. Время расчётов и список литературы", 15)
    add_picture_fit(s15, 15, PROJECT_ROOT / "outputs/figures/fig_corpus_scale_and_timing.png", 0.47, 0.78, 12.40, 5.00)
    add_lines(
        s15,
        0.47,
        5.76,
        12.40,
        1.30,
        [
            "Apple M1 Pro (MPS): 123 783 док. за 10,8 мин (E5) и 10,3 мин (BGE); геометрия топ-50 - 0,54 мс/запрос.",
            "[4] Thakur et al. BEIR, 2021.  [8] Vlachou, Macdonald, 2024.  [9] Datta et al. PDQPP, 2025.",
            "[10] Rottach et al., 2026.  [11] Vesely et al., 2026.  [12] Chifu et al., 2025.  [14] Roy, Vetterli, 2007.",
        ],
        size=SZ_SMALL,
        space_after=3,
    )

    prs.save(str(ROOT_PPTX))
    shutil.copy2(ROOT_PPTX, OUT_THESIS_DIR / ROOT_PPTX.name)
    return {
        "pptx_path": str(ROOT_PPTX),
        "slides": len(prs.slides),
        "pptx_bytes": ROOT_PPTX.stat().st_size,
        "font_sizes_pt": [24, 15, 11],
        "pic_area_ratios": pic_area_ratios,
        "min_pic_area_ratio": min(pic_area_ratios.values()),
    }


def main() -> None:
    res = {"beamer": compile_beamer_pdf(), "pptx": build_pptx()}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
