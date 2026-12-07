"""Build 10/10 HSE FCS PMI defense presentation in both vector Beamer PDF and editable PPTX."""

from __future__ import annotations

import json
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
\definecolor{hseOrange}{HTML}{D95F02}
\definecolor{hseSlate}{HTML}{334155}
\definecolor{hseLight}{HTML}{F1F5F9}
\definecolor{hseAccentBg}{HTML}{EBF3FA}
\definecolor{hseWarnBg}{HTML}{FFF4EC}
\definecolor{hseRed}{HTML}{B91C1C}
\definecolor{hseGreen}{HTML}{15803D}

\usetheme{default}
\usecolortheme{default}
\setbeamertemplate{navigation symbols}{}
\setbeamercolor{frametitle}{fg=hseNavy,bg=white}
\setbeamercolor{title}{fg=hseNavy}
\setbeamercolor{structure}{fg=hseNavy}
\setbeamercolor{normal text}{fg=hseSlate,bg=white}
\setbeamerfont{frametitle}{series=\bfseries,size=\large}
\setbeamerfont{title}{series=\bfseries,size=\Large}

\setbeamertemplate{frametitle}{
  \vspace{0.10cm}
  \insertframetitle
  \par\vspace{0.06cm}
  {\color{hseNavy}\hrule height 1.2pt}
  \vspace{0.04cm}
}

\setbeamertemplate{footline}{
  \leavevmode%
  \hbox{%
    \begin{beamercolorbox}[wd=.86\paperwidth,ht=2.4ex,dp=1ex,leftskip=0.35cm]{author in head/foot}%
      \tiny\color{gray} Елисеев П.А. (ФКН НИУ ВШЭ, ПМИ, БПМИ 2411) \quad|\quad Локальная геометрия эмбеддингов в прогнозировании ошибок поиска
    \end{beamercolorbox}%
    \begin{beamercolorbox}[wd=.14\paperwidth,ht=2.4ex,dp=1ex,rightskip=0.35cm]{date in head/foot}%
      \hfill\tiny\color{hseNavy}\bfseries \insertframenumber{} / \inserttotalframenumber
    \end{beamercolorbox}%
  }%
}

\newcommand{\kpicard}[3]{%
  \fcolorbox{#3!40}{#3!8}{%
    \begin{minipage}[t]{0.94\linewidth}
      \centering\vspace{1pt}
      {\large\bfseries\color{#3} #1}\\[1pt]
      {\scriptsize\color{hseSlate} #2}
      \vspace{1pt}
    \end{minipage}%
  }%
}

\newcommand{\takeaway}[1]{%
  \vfill
  \noindent\fcolorbox{hseNavy!35}{hseAccentBg}{%
    \begin{minipage}{0.975\textwidth}
      \scriptsize\color{hseNavy}\textbf{Вывод:} \color{hseSlate}#1
    \end{minipage}%
  }%
  \vspace{2pt}
}

\begin{document}

% ==================== SLIDE 1: TITLE ====================
{
\setbeamertemplate{footline}{}
\begin{frame}[plain]
  \vspace{0.20cm}
  \noindent{\small\color{hseNavy}\bfseries НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ «ВЫСШАЯ ШКОЛА ЭКОНОМИКИ»}\\
  {\footnotesize\color{hseSlate} Факультет компьютерных наук \quad|\quad ОП «Прикладная математика и информатика»}
  \par\vspace{0.14cm}
  {\color{hseNavy}\hrule height 2pt}
  \vspace{0.48cm}

  {\LARGE\bfseries\color{hseNavy} Локальная геометрия эмбеддингов для прогнозирования ошибок семантического поиска на новых коллекциях\par}
  \vspace{0.20cm}
  {\normalsize\color{hseBlue}\bfseries Курсовая работа (исследовательский проект), 3 курс ПМИ}

  \vspace{0.50cm}
  \begin{columns}[T]
    \begin{column}{0.52\textwidth}
      \small\raggedright
      \textbf{Выполнил:} Елисеев Павел Алексеевич, гр. БПМИ 2411\\[6pt]
      \textbf{Руководитель:} Андреева Дарья Александровна, преподаватель ФКН НИУ ВШЭ
    \end{column}
    \begin{column}{0.46\textwidth}
      \fcolorbox{hseNavy!25}{hseLight}{%
        \begin{minipage}{0.94\linewidth}
          \footnotesize\raggedright
          \textbf{Масштаб эксперимента:}\\[2pt]
          $\bullet$ 6 коллекций BEIR (123\,783 док., 4\,371 запрос)\\[1pt]
          $\bullet$ 2 энкодера: \texttt{e5-small-v2}, \texttt{bge-small-en-v1.5}\\[1pt]
          $\bullet$ 8 предикторов, режимы \texttt{LOCO} и \texttt{sci\_med\_holdout}\\[1pt]
          $\bullet$ 10\,000 парных бутстреп-выборок, 54 автотеста
        \end{minipage}
      }
    \end{column}
  \end{columns}
  \vfill
  \noindent{\footnotesize\color{gray} УДК 004.89:004.912 \hfill Москва, 2026}
  \vspace{0.15cm}
\end{frame}
}

% ==================== SLIDE 2: MOTIVATION ====================
\begin{frame}{1. Плотный поиск ошибается на 14-44\% запросов на новых коллекциях}
  \begin{columns}[T]
    \begin{column}{0.55\textwidth}
      \small
      \textbf{Практическая проблема (QPP в плотном поиске и RAG):}
      \begin{itemize}\setlength\itemsep{3pt}
        \item Готовые би-энкодеры (\texttt{E5}, \texttt{BGE}) при переносе на новую коллекцию допускают до \textbf{44\% полных промахов} (ни одного релевантного документа в топ-10).
        \item Разметка релевантности (\texttt{qrels}) на новой коллекции \textbf{недоступна} при обучении и настройке предиктора.
        \item Нужен надёжный сигнал риска $p(q)$ для маршрутизации запросов (переранжирование, резервный поиск, отказ).
      \end{itemize}
      \vspace{0.12cm}
      \textbf{Целевое событие ошибки:}\\[-4pt]
      \[
        Y(q) = \mathbb{I}\!\left[R(q) \cap T_{10}(q) = \varnothing\right] \in \{0, 1\}
      \]
    \end{column}
    \begin{column}{0.43\textwidth}
      \kpicard{123\,783}{документов в 6 полных корпусах BEIR}{hseNavy}\\[5pt]
      \kpicard{4\,371}{оцениваемый запрос $\times$ 2 энкодера}{hseBlue}\\[5pt]
      \kpicard{14,3\%-44,0\%}{разброс доли ошибок $Y(q)=1$ по коллекциям}{hseOrange}
    \end{column}
  \end{columns}
  \takeaway{Оцениваем переносимость предиктора строго без доступа к целевым \texttt{qrels} одновременно по дискриминации (\texttt{AUROC}, \texttt{AP}, Спирмен), калибровке (\texttt{BS}) и селективному риску (\texttt{Risk@0,9}).}
\end{frame}

% ==================== SLIDE 3: RQ & GEOMETRY ====================
\begin{frame}{2. Исследовательский вопрос и алгебра локальной геометрии топ-50}
  \begin{columns}[T]
    \begin{column}{0.49\textwidth}
      \footnotesize
      \textbf{Исследовательский вопрос:} повышают ли $V(q)$, $e_r(q)$ и $h(q)$ в окрестности $K=50$ качество прогноза ошибок сверх профиля оценок \texttt{B2} и согласованности $C(q)$ (\texttt{B3}) при переносе?
      \vspace{-2pt}
      \scriptsize
      \setlength{\abovedisplayskip}{3pt}
      \setlength{\belowdisplayskip}{3pt}
      \begin{align*}
        C(q) &= \tfrac{2}{K(K-1)}\!\sum_{i<j} z_i^\top z_j, \quad
        V(q) = \tfrac{2}{K(K-1)}\!\sum_{i<j} (a_{ij}-C(q))^2\\
        S &= \tfrac{1}{K-1}\!\sum_{i=1}^{K}(z_i-\mu)(z_i-\mu)^\top, \quad
        u_j = \tfrac{\lambda_j}{\sum_l \lambda_l}\\
        h(q) &= u_1, \qquad
        e_r(q) = \frac{\exp\!\left(-\sum_j u_j \ln u_j\right)}{\min(m, K-1)}
      \end{align*}
      \vspace{2pt}
      \fcolorbox{hseBlue!40}{hseAccentBg}{\begin{minipage}{0.95\linewidth}\scriptsize
        \textbf{Утверждение 5.1:} $C(q) = \frac{K\|\mu\|_2^2 - 1}{K-1}$ и $\operatorname{tr}(S) = 1 - C(q)$.\\
        Норма среднего и след ковариации избыточны при наличии $C(q)$ $\Rightarrow$ проверяем чистую форму спектра $(V, e_r, h)$.
      \end{minipage}}
    \end{column}
    \begin{column}{0.50\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.56\textheight,keepaspectratio]{../outputs/figures/fig_algebraic_identities_and_geometry_space.pdf}\\
      {\scriptsize\color{gray} Невязки тождеств (5.7) $< 5{,}5 \cdot 10^{-9}$ на всех 8\,752 парах (допуск $10^{-6}$).}
    \end{column}
  \end{columns}
  \takeaway{Тождества (5.7) доказывают избыточность $\|\mu\|_2$ и $\operatorname{tr}(S)$ при известном $C(q)$; признаки $(V, e_r, h)$ проверены с запасом $10^3\times$ ($<0{,}6$ мс/запрос).}
\end{frame}

% ==================== SLIDE 4: PROTOCOL & PREDICTORS ====================
\begin{frame}{3. Контролируемая абляция (8 предикторов) и изоляция целевых меток}
  \begin{columns}[T]
    \begin{column}{0.51\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.58\textheight,keepaspectratio]{../docs/figures/fig_transfer_protocol_schema.pdf}
    \end{column}
    \begin{column}{0.48\textwidth}
      \scriptsize
      \setlength{\tabcolsep}{3pt}
      \resizebox{\linewidth}{!}{%
      \begin{tabular}{@{}lcl@{}}
        \toprule
        \textbf{Код} & $d$ & \textbf{Признаки / роль} \\
        \midrule
        \texttt{B0} & 0 & Константа (средняя доля ошибок) \\
        \texttt{B1} & 1 & $s_1$ и $s_1-s_2$ (одномерные) \\
        \texttt{B2} & 9 & Профиль оценок + длины $L_q, \bar{L}_{d,50}$ \\
        \texttt{B3} & 10 & \texttt{B2} + согласованность $C(q)$ \\
        \rowcolor{hseAccentBg}\textbf{\texttt{B4}} & \textbf{13} & \textbf{\texttt{B3} + $V(q), e_r(q), h(q)$ (основной)} \\
        \texttt{GEOM} & 4 & Только $C(q), V(q), e_r(q), h(q)$ \\
        \texttt{PDQPP} & $4{\times}4$ & Проекционное смещение [9] + 1D-калибр. \\
        \bottomrule
      \end{tabular}}
      \vspace{0.15cm}
      \begin{itemize}\setlength\itemsep{2pt}
        \item Единый класс: $L_2$-лог. регрессия, равный суммарный вес исходных коллекций.
        \item Два режима переноса: \texttt{LOCO} (5 $\to$ 1) и \texttt{sci\_med\_holdout} (исключены SciFact, NFCorpus, SCIDOCS).
      \end{itemize}
    \end{column}
  \end{columns}
  \takeaway{Физическое разделение сценариев обучения и оценки гарантирует нулевую утечку целевой разметки \texttt{qrels}.}
\end{frame}

% ==================== SLIDE 5: FEATURE SHIFT ====================
\begin{frame}{4. Межколлекционный сдвиг масштаба превышает разделение классов}
  \begin{columns}[T]
    \begin{column}{0.65\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.58\textheight,keepaspectratio]{../outputs/figures/fig_feature_shift_distributions.pdf}
    \end{column}
    \begin{column}{0.34\textwidth}
      \scriptsize
      \textbf{Наблюдения по распределениям:}
      \begin{itemize}\setlength\itemsep{4pt}
        \item Сдвиг медиан $s_1$ и $C(q)$ между коллекциями \textbf{превышает} разрыв между $Y=0$ и $Y=1$ внутри одной коллекции.
        \item Относительный спад $s_1 - s_{10}$ стабильно разделяет классы на 5 асимметричных коллекциях, но теряет контраст на симметричной \texttt{ArguAna}.
        \item У $e_r(q)$ межквартильные диапазоны классов перекрываются существенно сильнее, а на \texttt{SCIDOCS} медианы совпадают.
      \end{itemize}
    \end{column}
  \end{columns}
  \takeaway{Сильный доменный сдвиг делает невозможными фиксированные абсолютные пороги и требует поколлекционного расчёта метрик с равными весами.}
\end{frame}

% ==================== SLIDE 6: MAIN RESULT DELTA AUROC ====================
\begin{frame}{5. Главный результат: B4 не превосходит B3 по AUROC при переносе}
  \begin{columns}[T]
    \begin{column}{0.64\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.56\textheight,keepaspectratio]{../outputs/figures/fig_delta_auroc_forest.pdf}
    \end{column}
    \begin{column}{0.35\textwidth}
      \kpicard{0,7267 vs 0,7276}{Макро-AUROC B4 vs B3 на E5 ($\Delta = -0{,}0009$)}{hseBlue}\\[4pt]
      \kpicard{0,7409 vs 0,7457}{Макро-AUROC B4 vs B3 на BGE ($\Delta = -0{,}0048$)}{hseOrange}\\[4pt]
      \kpicard{$-$0,0216 / $-$0,0315}{Значимое падение B4 на SCIDOCS (BGE) в LOCO / holdout}{hseRed}
    \end{column}
  \end{columns}
  \takeaway{В 10 из 12 пар LOCO значимого эффекта не выявлено (верхние границы 95\% ДИ $\le +0{,}0139$); падение \texttt{B4} на \texttt{SCIDOCS} (\texttt{BGE}) сохраняет значимость после поправки Бонферрони ($m=12$).}
\end{frame}

% ==================== SLIDE 7: ABLATION & HOLDOUT ====================
\begin{frame}{6. Профиль оценок B2 даёт основной вклад и устойчив к доменному разрыву}
  \begin{columns}[T]
    \begin{column}{0.44\textwidth}
      \scriptsize
      \textbf{Макро-средние в режиме LOCO (6 коллекций):}\\[3pt]
      \resizebox{\linewidth}{!}{%
      \begin{tabular}{@{}lcccc@{}}
        \toprule
        \textbf{Предиктор} & \textbf{E5 AUC} & \textbf{E5 $\rho$} & \textbf{BGE AUC} & \textbf{BGE $\rho$} \\
        \midrule
        B0 & 0,5000 & - & 0,5000 & - \\
        B1 ($s_1$) & 0,6716 & 0,2933 & 0,6802 & 0,3048 \\
        B2 & 0,7296 & 0,4343 & 0,7425 & 0,4244 \\
        B3 & 0,7276 & 0,4326 & \textbf{0,7457} & \textbf{0,4308} \\
        B4 & 0,7267 & 0,4295 & 0,7409 & 0,4214 \\
        \texttt{GEOM\_ONLY} & 0,5324 & 0,0450 & 0,5595 & 0,1005 \\
        PDQPP & \textbf{0,7306} & \textbf{0,4482} & 0,7396 & 0,4227 \\
        \bottomrule
      \end{tabular}}
      \vspace{0.15cm}
      \begin{itemize}\setlength\itemsep{2pt}
        \item Переход \texttt{B1} $\to$ \texttt{B2} даёт $+0{,}058\dots+0{,}062$ \texttt{AUROC}.
        \item Исключение всей научно-мед. группы не ослабляет \texttt{B2}/\texttt{B3}, но усиливает падение \texttt{B4} на \texttt{SCIDOCS} до $-0{,}0315$.
      \end{itemize}
    \end{column}
    \begin{column}{0.55\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.58\textheight,keepaspectratio]{../outputs/figures/fig_loco_vs_scimed_transfer.pdf}
    \end{column}
  \end{columns}
  \takeaway{Более жёсткий доменный разрыв \texttt{sci\_med\_holdout} подтверждает вывод LOCO: спектральные веса \texttt{B4} хуже переносятся на цитатный поиск.}
\end{frame}

% ==================== SLIDE 8: ARGUANA DOMAIN EFFECT ====================
\begin{frame}{7. Где геометрия работает: значимый выигрыш PDQPP на ArguAna}
  \begin{columns}[T]
    \begin{column}{0.58\textwidth}
      \scriptsize
      \textbf{Контраст поиска контраргументов (\texttt{ArguAna}, $N=1\,401$) и асимметричных задач:}\\[4pt]
      \setlength{\tabcolsep}{3.5pt}
      \resizebox{\linewidth}{!}{%
      \begin{tabular}{@{}lcccc@{}}
        \toprule
        \textbf{Предиктор} & \textbf{E5 ArguAna} & \textbf{BGE ArguAna} & \textbf{E5 SciFact} & \textbf{BGE SCIDOCS} \\
        \midrule
        B1 ($s_1$) & 0,5339 & 0,5526 & 0,7491 & 0,6361 \\
        B2 & 0,5509 & 0,5722 & \textbf{0,8038} & \textbf{0,7169} \\
        B3 & 0,5421 & 0,5732 & \textbf{0,8038} & \textbf{0,7169} \\
        B4 & 0,5438 & 0,5754 & 0,7961 & 0,6952 \\
        \rowcolor{hseAccentBg}\texttt{GEOM\_ONLY} & 0,5568 & 0,5855 & 0,5127 & 0,5141 \\
        \rowcolor{hseAccentBg}\textbf{PDQPP} & \textbf{0,6044} & \textbf{0,6289} & 0,7856 & 0,7042 \\
        \bottomrule
      \end{tabular}}
      \vspace{0.08cm}
      \begin{itemize}\setlength\itemsep{1.5pt}
        \item Разница \texttt{B4 $-$ PDQPP} на \texttt{ArguAna}: \textbf{$-0{,}0606$} ($[-0{,}0884; -0{,}0333]$) на E5 и \textbf{$-0{,}0535$} ($[-0{,}0911; -0{,}0156]$) на BGE (значимо и с поправкой Бонферрони).
        \item Разница \texttt{GEOM\_ONLY $-$ B4}: $+0{,}0130$ ($[-0{,}0240; +0{,}0499]$) на E5 и $+0{,}0100$ ($[-0{,}0410; +0{,}0611]$) на BGE (статистический паритет с \texttt{B2-B4}).
        \item Причина: аргументы той же стороны спора дают высокое $s_1$, но не отвечают на запрос; проекционное смещение лучше улавливает ложную близость.
      \end{itemize}
    \end{column}
    \begin{column}{0.40\textwidth}
      \kpicard{0,6044 / 0,6289}{AUROC метода PDQPP на ArguAna (E5 / BGE), значимый лидер}{hseGreen}\\[4pt]
      \kpicard{0,5568 / 0,5855}{AUROC GEOM\_ONLY (95\% ДИ разности с B2-B4 накрывают 0)}{hseBlue}\\[4pt]
      \kpicard{0,3386 / 0,1190}{Минимальный Risk@0,9 на ArguAna также у PDQPP}{hseNavy}
    \end{column}
  \end{columns}
  \takeaway{На задаче поиска контраргументов \texttt{ArguAna} профиль оценок $s_i$ теряет контраст, а проекционный метод \texttt{PDQPP} статистически значимо обходит \texttt{B2-B4}.}
\end{frame}

% ==================== SLIDE 9: CALIBRATION & RISK@0.9 ====================
\begin{frame}{8. Риск@0,9 снижается на 3,6-3,9 п.п., но отбор $C_{\text{reg}}$ по AUROC ломает калибровку}
  \begin{columns}[T]
    \begin{column}{0.61\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.56\textheight,keepaspectratio]{../outputs/figures/fig_creg_calibration_sensitivity.pdf}
    \end{column}
    \begin{column}{0.38\textwidth}
      \scriptsize
      \kpicard{$-$3,9 / $-$3,6 п.п.}{Снижение Risk@0,9 (B2-B4 vs B0); B4$-$B3 незначим в 18/18 проверках}{hseGreen}\\[4pt]
      \begin{itemize}\setlength\itemsep{2pt}
        \item Внутренний \texttt{AUROC} инвариантен к масштабу $\|w\|_2$ и выбирает $C_{\text{reg}}=10^{-4}$ в \textbf{44/54} оценках $\Rightarrow$ вероятности сжаты в 2-3 интервала.
        \item Лидер по оценке Брайера в основном протоколе: калибратор \texttt{PDQPP} (\textbf{0,1973} E5; \textbf{0,1727} BGE).
        \item Post-hoc отбор по \texttt{BS} (Brier-CV) улучшает \texttt{BS} на BGE (\texttt{B2-B4}: $0{,}1678\text{-}0{,}1702$) и устраняет скачки $\Delta BS$, сохраняя паритет \texttt{B4} и \texttt{B3}.
      \end{itemize}
    \end{column}
  \end{columns}
  \takeaway{Для систем с пороговой калибровкой гиперпараметр $C_{\text{reg}}$ необходимо выбирать по вероятностной метрике (\texttt{BS}), а не по \texttt{AUROC}.}
\end{frame}

% ==================== SLIDE 10: WEIGHTS & CORRELATIONS ====================
\begin{frame}{9. Механизм: веса геометрии в 3-6 раз слабее оценок и обнуляются на SCIDOCS}
  \centering
  \includegraphics[width=0.95\textwidth,height=0.60\textheight,keepaspectratio]{../outputs/figures/fig_weights_and_feature_correlations.pdf}
  \takeaway{Знаки весов $V(q)<0$, $e_r(q)>0$, $h(q)<0$ стабильны (6/6 разбиений), но на \texttt{SCIDOCS} (\texttt{BGE}) их корреляция с ошибкой падает почти до нуля ($-0{,}033$ / $+0{,}032$ / $-0{,}011$), поэтому перенос вносит шум.}
\end{frame}

% ==================== SLIDE 11: CASE STUDIES ====================
\begin{frame}{10. Разбор показательных выдач объясняет сбои B4 и силу PDQPP}
  \begin{columns}[T]
    \begin{column}{0.61\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.58\textheight,keepaspectratio]{../outputs/figures/fig_case_studies_profiles.pdf}
    \end{column}
    \begin{column}{0.38\textwidth}
      \scriptsize
      \begin{itemize}\setlength\itemsep{3pt}
        \item \textbf{C04 (BGE/SCIDOCS, $Y=1$, ранг 31):} узкий кластер BCI ($h=0{,}277$, $e_r=0{,}473$) обманывает \texttt{B4} (перц. $0{,}753 \to 0{,}175$), хотя нужной статьи нет в топ-10.
        \item \textbf{C07 (E5/ArguAna, $Y=1$, $>100$):} аргументы той же стороны дают $s_1=0{,}908$ (\texttt{B3/B4} $0{,}15$), но рассеянный спектр выявляют \texttt{PDQPP} ($0{,}912$) и \texttt{GEOM} ($0{,}779$).
        \item \textbf{C11 (BGE/SCIDOCS, $Y=1$, ранг 13):} неполнота \texttt{qrels}: верхние 3 статьи релевантны по смыслу, все модели дают риск $<0{,}12$.
        \item \textbf{C12 (E5/SciFact, $Y=1$, $>100$):} плоский профиль + изотропный спектр ($e_r=0{,}843$) $\Rightarrow$ консенсус риска $0{,}98\text{-}1{,}00$.
      \end{itemize}
    \end{column}
  \end{columns}
  \takeaway{Качественный анализ (Приложение А) разделяет ошибки самого предиктора (\texttt{C04}, \texttt{C07}) и неустранимую границу неполноты разметки \texttt{qrels} (\texttt{C11}).}
\end{frame}

% ==================== SLIDE 12: CONCLUSIONS (STAYS FOR Q&A) ====================
\begin{frame}{11. Выводы, практические рекомендации и вклад работы}
  \begin{columns}[T]
    \begin{column}{0.52\textwidth}
      \footnotesize
      \textbf{Основные научные результаты:}
      \begin{enumerate}\setlength\itemsep{4pt}
        \item \textbf{Ответ на ИВ:} добавление $(V, e_r, h)$ в линейную модель \texttt{B4} сверх \texttt{B3} \textbf{не улучшает} межколлекционный перенос (\texttt{AUROC}: $0{,}7267$ vs $0{,}7276$ на E5; $0{,}7409$ vs $0{,}7457$ на BGE; падение $-0{,}0216 / -0{,}0315$ на SCIDOCS; \texttt{Risk@0,9} без значимых отличий).
        \item \textbf{Асимметричный поиск:} многомерный профиль оценок \texttt{B2} устойчиво переносится и снижает \texttt{Risk@0,9} на \textbf{3,6-3,9 п.п.}
        \item \textbf{Поиск контраргументов ArguAna:} \texttt{PDQPP} ($0{,}604/0{,}629$) статистически значимо обходит \texttt{B2-B4}, тогда как \texttt{GEOM\_ONLY} остаётся с ними в статистическом паритете.
        \item \textbf{Калибровка:} в основном протоколе отбор $C_{\text{reg}}$ по \texttt{AUROC} сжимает вероятности (лучший \texttt{BS} у \texttt{PDQPP}: $0{,}197/0{,}173$); при \texttt{Brier-CV} сжатие уходит (\texttt{BS} \texttt{B2-B4} на BGE: $0{,}168\text{-}0{,}170$).
      \end{enumerate}
    \end{column}
    \begin{column}{0.46\textwidth}
      \fcolorbox{hseNavy!35}{hseAccentBg}{\begin{minipage}{0.94\linewidth}\footnotesize\raggedright
        \textbf{Практические рекомендации:}\\[2pt]
        $\bullet$ Асимметричные системы / RAG $\to$ \textbf{\texttt{B2}} или \textbf{\texttt{PDQPP}} (без ковариации топ-50).\\[1pt]
        $\bullet$ Поиск контраргументов (тип ArguAna) $\to$ \textbf{\texttt{PDQPP}}.\\[1pt]
        $\bullet$ Нужны вероятности ошибки $\to$ подбор $C_{\text{reg}}$ по \textbf{оценке Брайера}.
      \end{minipage}}\\[6pt]
      \fcolorbox{hseOrange!40}{hseWarnBg}{\begin{minipage}{0.94\linewidth}\footnotesize\raggedright
        \textbf{Воспроизводимость и дальнейшая работа:}\\[2pt]
        $\bullet$ \texttt{github.com/Soyava/Geometry\_embeddings} (\texttt{v1.0.0}): 36 модулей Python, SHA-ревизии BEIR и моделей, 54 автотеста \texttt{pytest}.\\[1pt]
        $\bullet$ Далее: нелинейные мета-модели, гибрид \texttt{B2 + PDQPP}, адаптивная калибровка без целевых меток.
      \end{minipage}}
    \end{column}
  \end{columns}
\end{frame}

% ==================== BACKUP SLIDES ====================
\appendix
\begin{frame}{Резерв Р1. Поколлекционные диаграммы надёжности (LOCO)}
  \begin{columns}[T]
    \begin{column}{0.54\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{../outputs/figures/fig_reliability_diagrams.pdf}
    \end{column}
    \begin{column}{0.44\textwidth}
      \footnotesize
      \textbf{Сводка оценки Брайера в основном протоколе (макро-LOCO):}\\[4pt]
      \begin{tabular}{@{}lcc@{}}
        \toprule
        \textbf{Предиктор} & \textbf{E5 BS} & \textbf{BGE BS} \\
        \midrule
        B0 & 0,2258 & 0,2013 \\
        B2 & 0,2190 & 0,1808 \\
        B3 & 0,2312 & 0,1854 \\
        B4 & 0,2318 & 0,1805 \\
        \texttt{GEOM\_ONLY} & 0,2277 & 0,2009 \\
        \textbf{PDQPP (калибр.)} & \textbf{0,1973} & \textbf{0,1727} \\
        \bottomrule
      \end{tabular}
      \vspace{0.2cm}
      \begin{itemize}\setlength\itemsep{3pt}
        \item \texttt{B2-B4} концентрируются в 2-3 интервалах около средней частоты ошибок.
        \item В основном протоколе калибратор \texttt{PDQPP} заполняет 8-9 интервалов и лидирует на 10 из 12 пар «коллекция-энкодер».
      \end{itemize}
    \end{column}
  \end{columns}
\end{frame}

\begin{frame}{Резерв Р2. Селективный риск Risk@0,9 по коллекциям (LOCO)}
  \centering
  \includegraphics[width=0.92\textwidth,height=0.72\textheight,keepaspectratio]{../outputs/figures/fig_predictors_risk09.pdf}
\end{frame}

\begin{frame}{Резерв Р3. Вычислительные затраты, воспроизводимость и источники}
  \begin{columns}[T]
    \begin{column}{0.58\textwidth}
      \centering
      \includegraphics[width=\linewidth,height=0.58\textheight,keepaspectratio]{../outputs/figures/fig_corpus_scale_and_timing.pdf}\\
      {\scriptsize Apple M1 Pro (16 ГБ, MPS): кодирование 123\,783 док. заняло 10,8 мин (E5) и 10,3 мин (BGE); расчёт геометрии топ-50 - 0,54 мс/запрос.}
    \end{column}
    \begin{column}{0.40\textwidth}
      \scriptsize
      \textbf{Основные источники:}\\
      {[4]} Thakur et al. BEIR (NeurIPS 2021).\\
      {[5-7]} Wang et al. (E5); BGE-small-en-v1.5.\\
      {[8]} Vlachou, Macdonald. Coherence QPP (ICTIR 2024).\\
      {[9]} Datta et al. PDQPP (ACM TOIS 2025).\\
      {[10]} Rottach et al. Unified Topological Signatures (2026).\\
      {[11]} Veselý et al. GeneralQPP (2026).\\
      {[12]} Chifu et al. Limitations of QPP (2025).\\
      {[14]} Roy, Vetterli. Effective Rank (EUSIPCO 2007).\\
      {[16-18, 23]} Brier (1950); Guo et al. (2017); Efron (1979); Geifman, El-Yaniv (2017).
    \end{column}
  \end{columns}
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

    built_pdf = LATEX_DIR / "presentation.pdf"
    shutil.copy2(built_pdf, ROOT_PDF)
    shutil.copy2(built_pdf, OUT_THESIS_DIR / ROOT_PDF.name)
    for ext in (".aux", ".log", ".out", ".toc", ".nav", ".snm", ".pdf"):
        (LATEX_DIR / f"presentation{ext}").unlink(missing_ok=True)

    from pypdf import PdfReader
    n_slides = len(PdfReader(str(ROOT_PDF)).pages)
    return {"tex_path": str(tex_path), "pdf_path": str(ROOT_PDF), "slides": n_slides, "pdf_bytes": ROOT_PDF.stat().st_size}


def build_pptx() -> dict[str, Any]:
    """Build editable native 16:9 PowerPoint presentation matching the Beamer deck."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    NAVY = RGBColor(0x00, 0x2D, 0x6E)
    BLUE = RGBColor(0x1F, 0x78, 0xB4)
    ORANGE = RGBColor(0xD9, 0x5F, 0x02)
    SLATE = RGBColor(0x33, 0x41, 0x55)
    GRAY = RGBColor(0x64, 0x74, 0x8B)
    RED = RGBColor(0xB9, 0x1C, 0x1C)
    GREEN = RGBColor(0x15, 0x80, 0x3D)
    BG_LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
    BG_ACCENT = RGBColor(0xEB, 0xF3, 0xFA)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    TOTAL_SLIDES = 15

    def add_chrome(slide, title: str, num: int, takeaway: str | None = None) -> None:
        # Title bar
        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.25), Inches(12.2), Inches(0.6))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Times New Roman"
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = NAVY

        # Navy underline
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.88), Inches(12.23), Inches(0.035))
        line.fill.solid()
        line.fill.fore_color.rgb = NAVY
        line.line.fill.background()

        if takeaway:
            box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(6.48), Inches(12.23), Inches(0.56))
            box.fill.solid()
            box.fill.fore_color.rgb = BG_ACCENT
            box.line.color.rgb = BLUE
            tf_t = box.text_frame
            tf_t.word_wrap = True
            pt = tf_t.paragraphs[0]
            r1 = pt.add_run()
            r1.text = "Вывод: "
            r1.font.name = "Times New Roman"
            r1.font.size = Pt(13)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = pt.add_run()
            r2.text = takeaway
            r2.font.name = "Times New Roman"
            r2.font.size = Pt(13)
            r2.font.color.rgb = SLATE

        # Footer
        ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.5), Inches(0.3))
        fp = ft.text_frame.paragraphs[0]
        fp.text = "Елисеев П.А. (ФКН НИУ ВШЭ, ПМИ, БПМИ 2411)  |  Локальная геометрия эмбеддингов для прогнозирования ошибок поиска"
        fp.font.name = "Times New Roman"
        fp.font.size = Pt(10)
        fp.font.color.rgb = GRAY

        fn = slide.shapes.add_textbox(Inches(11.3), Inches(7.12), Inches(1.48), Inches(0.3))
        fnp = fn.text_frame.paragraphs[0]
        fnp.alignment = PP_ALIGN.RIGHT
        fnp.text = f"{num} / {TOTAL_SLIDES}"
        fnp.font.name = "Times New Roman"
        fnp.font.size = Pt(10)
        fnp.font.bold = True
        fnp.font.color.rgb = NAVY

    def add_kpi(slide, left: float, top: float, w: float, h: float, val: str, desc: str, color: RGBColor) -> None:
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
        shp.fill.solid()
        shp.fill.fore_color.rgb = BG_LIGHT
        shp.line.color.rgb = color
        tf = shp.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        p1.text = val
        p1.font.name = "Times New Roman"
        p1.font.size = Pt(24)
        p1.font.bold = True
        p1.font.color.rgb = color
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.text = desc
        p2.font.name = "Times New Roman"
        p2.font.size = Pt(12)
        p2.font.color.rgb = SLATE

    def add_bullets(slide, left: float, top: float, w: float, h: float, items: list[str], sz: int = 15) -> None:
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(8)
            p.text = f"• {item}"
            p.font.name = "Times New Roman"
            p.font.size = Pt(sz)
            p.font.color.rgb = SLATE

    def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
        from PIL import Image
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

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank_layout)
    hdr = s1.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.8))
    p = hdr.text_frame.paragraphs[0]
    p.text = "НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ «ВЫСШАЯ ШКОЛА ЭКОНОМИКИ»"
    p.font.name = "Times New Roman"; p.font.size = Pt(15); p.font.bold = True; p.font.color.rgb = NAVY
    p2 = hdr.text_frame.add_paragraph()
    p2.text = "Факультет компьютерных наук  |  ОП «Прикладная математика и информатика»"
    p2.font.name = "Times New Roman"; p2.font.size = Pt(13); p2.font.color.rgb = SLATE

    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.22), Inches(12.13), Inches(0.06))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()

    tt = s1.shapes.add_textbox(Inches(0.6), Inches(1.7), Inches(12.1), Inches(1.9))
    tt.text_frame.word_wrap = True
    tp = tt.text_frame.paragraphs[0]
    tp.text = "Локальная геометрия эмбеддингов для прогнозирования ошибок семантического поиска на новых коллекциях"
    tp.font.name = "Times New Roman"; tp.font.size = Pt(31); tp.font.bold = True; tp.font.color.rgb = NAVY
    ts = tt.text_frame.add_paragraph()
    ts.space_before = Pt(12)
    ts.text = "Курсовая работа (исследовательский проект), 3 курс ПМИ"
    ts.font.name = "Times New Roman"; ts.font.size = Pt(18); ts.font.bold = True; ts.font.color.rgb = BLUE

    auth = s1.shapes.add_textbox(Inches(0.6), Inches(4.2), Inches(6.6), Inches(1.8))
    auth.text_frame.word_wrap = True
    ap = auth.text_frame.paragraphs[0]
    ap.text = "Выполнил: Елисеев Павел Алексеевич, гр. БПМИ 2411\nРуководитель: Андреева Дарья Александровна, преподаватель ФКН НИУ ВШЭ"
    ap.font.name = "Times New Roman"; ap.font.size = Pt(16); ap.font.color.rgb = SLATE

    meta = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.5), Inches(4.05), Inches(5.23), Inches(2.1))
    meta.fill.solid(); meta.fill.fore_color.rgb = BG_LIGHT; meta.line.color.rgb = BLUE
    mtf = meta.text_frame; mtf.word_wrap = True
    mp = mtf.paragraphs[0]
    mp.text = "Масштаб эксперимента:\n• 6 коллекций BEIR (123 783 док., 4 371 запрос)\n• 2 энкодера: e5-small-v2, bge-small-en-v1.5\n• 8 предикторов, режимы LOCO и sci_med_holdout\n• 10 000 парных бутстреп-выборок, 54 автотеста"
    mp.font.name = "Times New Roman"; mp.font.size = Pt(13.5); mp.font.color.rgb = SLATE

    bot = s1.shapes.add_textbox(Inches(0.6), Inches(6.85), Inches(12.1), Inches(0.4))
    bp = bot.text_frame.paragraphs[0]
    bp.text = "УДК 004.89:004.912                                                                                                                          Москва, 2026"
    bp.font.name = "Times New Roman"; bp.font.size = Pt(12); bp.font.color.rgb = GRAY

    # Slide 2: Motivation
    s2 = prs.slides.add_slide(blank_layout)
    add_chrome(s2, "1. Плотный поиск ошибается на 14-44% запросов на новых коллекциях", 2,
               "Оцениваем переносимость предиктора строго без целевых qrels по дискриминации (AUROC), калибровке (BS) и риску (Risk@0,9).")
    add_bullets(s2, 0.55, 1.15, 7.2, 4.9, [
        "Готовые би-энкодеры (E5-small-v2, BGE-small-en-v1.5) при переносе на новую коллекцию допускают от 14,3% до 44,0% полных промахов (ни одного релевантного документа в топ-10).",
        "Эталонная разметка релевантности (qrels) на новой коллекции недоступна на этапе обучения и настройки предиктора.",
        "Целевое событие ошибки: Y(q) = 𝕀[R(q) ∩ T₁₀(q) = ∅] ∈ {0, 1}.",
        "Надёжная оценка риска p(q) используется для маршрутизации запроса на резервный поиск, кросс-энкодерное переранжирование или отказ от ответа.",
    ], sz=16)
    add_kpi(s2, 8.1, 1.25, 4.65, 1.4, "123 783", "документов в 6 полных корпусах BEIR", NAVY)
    add_kpi(s2, 8.1, 2.9, 4.65, 1.4, "4 371", "оцениваемый запрос × 2 энкодера", BLUE)
    add_kpi(s2, 8.1, 4.55, 4.65, 1.4, "14,3%-44,0%", "диапазон доли ошибок Y(q) = 1 по коллекциям", ORANGE)

    # Slide 3: RQ & Geometry
    s3 = prs.slides.add_slide(blank_layout)
    add_chrome(s3, "2. Исследовательский вопрос и алгебра локальной геометрии топ-50", 3,
               "Тождества (5.7) доказывают избыточность ‖μ‖₂ и tr(S) при известном C(q); расчёт (V, e_r, h) занимает <0,6 мс/запрос.")
    add_bullets(s3, 0.55, 1.1, 5.7, 5.1, [
        "Исследовательский вопрос: улучшают ли V(q), e_r(q) и h(q) окрестности K = 50 обнаружение ошибок сверх оценок B2 и согласованности C(q) (B3) при переносе?",
        "C(q) - среднее попарное косинусное сходство топ-50 (без диагонали); V(q) - дисперсия попарных сходств.",
        "S - выборочная ковариация 50 нормированных векторов; h(q) = u₁ - доля первой главной компоненты; e_r(q) - нормированный эффективный ранг спектра S.",
        "Утверждение 5.1: C(q) = (K‖μ‖² − 1)/(K − 1) и tr(S) = 1 − C(q). Норма среднего и след S алгебраически избыточны при наличии C(q).",
    ], sz=14)
    add_picture_fit(s3, PROJECT_ROOT / "outputs/figures/fig_algebraic_identities_and_geometry_space.png", 6.4, 1.15, 6.4, 5.1)

    # Slide 4: Protocol & Predictors
    s4 = prs.slides.add_slide(blank_layout)
    add_chrome(s4, "3. Контролируемая абляция (8 предикторов) и изоляция целевых меток", 4,
               "Физическое разделение контуров обучения и оценки гарантирует нулевую утечку целевой разметки qrels.")
    add_picture_fit(s4, PROJECT_ROOT / "docs/figures/fig_transfer_protocol_schema.png", 0.55, 1.15, 7.2, 5.1)
    add_bullets(s4, 7.95, 1.15, 4.85, 5.1, [
        "B0 (0 призн.): константа (средняя доля ошибок).",
        "B1 (1 призн.): одномерные s₁ и s₁ − s₂.",
        "B2 (9 призн.): полный профиль оценок + длины L_q, L̄_d,50.",
        "B3 (10 призн.): B2 + согласованность C(q).",
        "B4 (13 призн.): B3 + V(q), e_r(q), h(q) (основной тест).",
        "GEOM_ONLY (4 призн.): только локальная геометрия.",
        "PDQPP [9]: проекционное смещение + 1D-калибратор.",
        "Режимы: LOCO (5 → 1) и sci_med_holdout (3 → 3).",
    ], sz=13.5)

    # Slide 5: Feature Shift
    s5 = prs.slides.add_slide(blank_layout)
    add_chrome(s5, "4. Межколлекционный сдвиг масштаба превышает разделение классов", 5,
               "Доменный сдвиг делает невозможными фиксированные абсолютные пороги и требует поколлекционной оценки.")
    add_picture_fit(s5, PROJECT_ROOT / "outputs/figures/fig_feature_shift_distributions.png", 0.55, 1.1, 8.3, 5.2)
    add_bullets(s5, 9.0, 1.25, 3.8, 4.8, [
        "Сдвиг медиан s₁ и C(q) между коллекциями превышает разрыв между Y = 0 и Y = 1 внутри одной коллекции.",
        "Относительный спад s₁ − s₁₀ стабильно разделяет классы на 5 асимметричных коллекциях, но теряет контраст на ArguAna.",
        "У e_r(q) межквартильные диапазоны сильно перекрываются, а на SCIDOCS медианы совпадают.",
    ], sz=14)

    # Slide 6: Main Result
    s6 = prs.slides.add_slide(blank_layout)
    add_chrome(s6, "5. Главный результат: B4 не превосходит B3 по AUROC при переносе", 6,
               "В 10 из 12 пар LOCO значимого прироста нет (верхние границы 95% ДИ ≤ +0,0139); падение B4 на SCIDOCS (BGE) значимо с поправкой Бонферрони.")
    add_picture_fit(s6, PROJECT_ROOT / "outputs/figures/fig_delta_auroc_forest.png", 0.55, 1.15, 8.1, 5.1)
    add_kpi(s6, 8.85, 1.25, 3.9, 1.45, "0,7267 vs 0,7276", "Макро-AUROC B4 vs B3 на E5 (Δ = −0,0009)", BLUE)
    add_kpi(s6, 8.85, 2.95, 3.9, 1.45, "0,7409 vs 0,7457", "Макро-AUROC B4 vs B3 на BGE (Δ = −0,0048)", ORANGE)
    add_kpi(s6, 8.85, 4.65, 3.9, 1.45, "−0,0216 / −0,0315", "Значимое падение B4 на SCIDOCS (BGE) в LOCO / holdout", RED)

    # Slide 7: Ablation & Holdout
    s7 = prs.slides.add_slide(blank_layout)
    add_chrome(s7, "6. Профиль оценок B2 даёт основной вклад и устойчив к доменному разрыву", 7,
               "Групповое исключение sci_med_holdout подтверждает LOCO: спектральные веса B4 хуже переносятся на цитатный поиск.")
    add_bullets(s7, 0.55, 1.15, 5.3, 5.1, [
        "Макро-AUROC (LOCO, E5 / BGE):",
        "B0: 0,5000 / 0,5000  |  B1(s₁): 0,6716 / 0,6802",
        "B2: 0,7296 / 0,7425 (+0,058…+0,062 к B1)",
        "B3: 0,7276 / 0,7457 (лучший на BGE)",
        "B4: 0,7267 / 0,7409 (нет выигрыша над B3)",
        "GEOM_ONLY: 0,5324 / 0,5595",
        "PDQPP: 0,7306 (лучший на E5) / 0,7396",
        "В sci_med_holdout падение B4 на SCIDOCS (BGE) усиливается с −0,0216 до −0,0315.",
    ], sz=14)
    add_picture_fit(s7, PROJECT_ROOT / "outputs/figures/fig_loco_vs_scimed_transfer.png", 6.0, 1.15, 6.8, 5.1)

    # Slide 8: ArguAna
    s8 = prs.slides.add_slide(blank_layout)
    add_chrome(s8, "7. Где геометрия работает: значимый выигрыш PDQPP на ArguAna", 8,
               "На задаче поиска контраргументов ArguAna профиль оценок теряет контраст, а проекционный метод PDQPP статистически значимо обходит B2-B4.")
    add_bullets(s8, 0.55, 1.2, 7.2, 4.9, [
        "На коллекции поиска контраргументов ArguAna (N = 1 401) аргументы той же стороны спора тематически близки к запросу, поэтому оценки B2-B4 теряют информативность (AUROC 0,5421-0,5754).",
        "Чистая геометрия GEOM_ONLY (0,5568 на E5 и 0,5855 на BGE) статистически неотличима от B2-B4: Δ(GEOM_ONLY − B4) равна +0,0130 [−0,0240; +0,0499] и +0,0100 [−0,0410; +0,0611].",
        "Проекционный метод PDQPP выходит вперёд: AUROC = 0,6044 (E5) и 0,6289 (BGE).",
        "Парная разность B4 − PDQPP статистически значима (включая поправку Бонферрони): −0,0606 [−0,0884; −0,0333] (E5) и −0,0535 [−0,0911; −0,0156] (BGE).",
        "На асимметричных NFCorpus и SCIDOCS многомерная регрессия B2-B3 обходит PDQPP.",
    ], sz=14)
    add_kpi(s8, 8.1, 1.25, 4.65, 1.4, "0,6044 / 0,6289", "AUROC метода PDQPP на ArguAna (E5 / BGE), значимый лидер", GREEN)
    add_kpi(s8, 8.1, 2.9, 4.65, 1.4, "0,5568 / 0,5855", "AUROC GEOM_ONLY (95% ДИ разности с B2-B4 накрывают 0)", BLUE)
    add_kpi(s8, 8.1, 4.55, 4.65, 1.4, "0,3386 / 0,1190", "Минимальный Risk@0,9 на ArguAna также у PDQPP", NAVY)

    # Slide 9: Calibration & Risk@0.9
    s9 = prs.slides.add_slide(blank_layout)
    add_chrome(s9, "8. Risk@0,9 падает на 3,6-3,9 п.п., но отбор C_reg по AUROC ломает калибровку", 9,
               "Если системе нужны откалиброванные вероятности, C_reg следует выбирать по оценке Брайера, а не по AUROC.")
    add_picture_fit(s9, PROJECT_ROOT / "outputs/figures/fig_creg_calibration_sensitivity.png", 0.55, 1.15, 7.8, 5.1)
    add_kpi(s9, 8.55, 1.2, 4.2, 1.35, "−3,9 / −3,6 п.п.", "Снижение Risk@0,9 (B2-B4 vs B0); B4−B3 незначим (18/18)", GREEN)
    add_bullets(s9, 8.55, 2.75, 4.25, 3.5, [
        "Отбор по AUROC выбирает C_reg = 10⁻⁴ в 44/54 оценках → вероятности сжаты в 2-3 интервала.",
        "Лидер по оценке Брайера в основном протоколе: калибратор PDQPP (0,1973 на E5; 0,1727 на BGE).",
        "Post-hoc отбор по BS (Brier-CV) снижает BS на BGE (B2-B4: 0,1678-0,1702) и убирает скачки ΔBS без изменения вывода B4 vs B3.",
    ], sz=13)

    # Slide 10: Weights & Correlations
    s10 = prs.slides.add_slide(blank_layout)
    add_chrome(s10, "9. Механизм: веса геометрии в 3-6 раз слабее оценок и обнуляются на SCIDOCS", 10,
               "Знаки весов (V < 0, e_r > 0, h < 0) стабильны (6/6), но на SCIDOCS (BGE) их корреляция с ошибкой почти нулевая.")
    add_picture_fit(s10, PROJECT_ROOT / "outputs/figures/fig_weights_and_feature_correlations.png", 0.55, 1.1, 12.2, 5.25)

    # Slide 11: Case Studies
    s11 = prs.slides.add_slide(blank_layout)
    add_chrome(s11, "10. Разбор показательных выдач объясняет сбои B4 и силу PDQPP", 11,
               "Качественный разбор разделяет ошибки модели (C04, C07) и неустранимую границу неполноты qrels (C11).")
    add_picture_fit(s11, PROJECT_ROOT / "outputs/figures/fig_case_studies_profiles.png", 0.55, 1.1, 7.9, 5.2)
    add_bullets(s11, 8.6, 1.15, 4.2, 5.1, [
        "C04 (BGE/SCIDOCS, Y=1, ранг 31): узкий кластер BCI (h=0,277, e_r=0,473) обманывает B4 (перц. 0,753 → 0,175).",
        "C07 (E5/ArguAna, Y=1, >100): аргументы той же стороны дают s₁=0,908 (B3/B4 0,15), но PDQPP (0,912) и GEOM (0,779) видят ошибку.",
        "C11 (BGE/SCIDOCS, Y=1, ранг 13): неполнота qrels, топ-3 релевантны по смыслу, риск < 0,12.",
        "C12 (E5/SciFact, Y=1, >100): плоский профиль + изотропный спектр (e_r=0,843) → риск 0,98-1,00.",
    ], sz=13)

    # Slide 12: Conclusions (Q&A)
    s12 = prs.slides.add_slide(blank_layout)
    add_chrome(s12, "11. Выводы, практические рекомендации и вклад работы", 12)
    add_bullets(s12, 0.55, 1.15, 6.7, 5.6, [
        "Ответ на ИВ: линейное добавление (V, e_r, h) в B4 сверх B3 не улучшает перенос (AUROC 0,7267 vs 0,7276 на E5; 0,7409 vs 0,7457 на BGE; −0,0216/−0,0315 на SCIDOCS; Risk@0,9 без значимых отличий).",
        "Асимметричный поиск: профиль оценок B2 устойчиво переносится и снижает селективный риск Risk@0,9 на 3,6-3,9 п.п.",
        "Поиск контраргументов ArguAna: PDQPP (0,604/0,629) статистически значимо обходит B2-B4, тогда как GEOM_ONLY остаётся с ними в статистическом паритете.",
        "Калибровка: в основном протоколе отбор C_reg по AUROC сжимает вероятности (лучший BS у PDQPP: 0,197/0,173); при Brier-CV сжатие уходит (BS B2-B4 на BGE: 0,168-0,170).",
    ], sz=14)
    add_kpi(s12, 7.55, 1.25, 5.2, 2.35, "Рекомендации",
            "Асимметричный поиск / RAG → B2 или PDQPP\nПоиск контраргументов (тип ArguAna) → PDQPP\nКалибровка → выбор C_reg по BS", NAVY)
    add_kpi(s12, 7.55, 3.9, 5.2, 2.35, "Воспроизводимость",
            "github.com/Soyava/Geometry_embeddings (v1.0.0)\n36 модулей Python, SHA-ревизии BEIR и моделей\n54 автотеста pytest, свыше 1 350 сверок", BLUE)

    # Backup 13: Reliability
    s13 = prs.slides.add_slide(blank_layout)
    add_chrome(s13, "Резерв Р1. Поколлекционные диаграммы надёжности (LOCO)", 13)
    add_picture_fit(s13, PROJECT_ROOT / "outputs/figures/fig_reliability_diagrams.png", 0.55, 1.1, 7.0, 5.8)
    add_bullets(s13, 7.8, 1.35, 5.0, 5.2, [
        "Макро-BS (E5 / BGE): B0 = 0,2258 / 0,2013; B2 = 0,2190 / 0,1808; B3 = 0,2312 / 0,1854; B4 = 0,2318 / 0,1805.",
        "Лучший вероятностный прогноз в основном протоколе даёт калибратор PDQPP: 0,1973 (E5) и 0,1727 (BGE).",
        "Многомерные модели B2-B4 при отборе по AUROC сжимаются в 2-3 интервала, тогда как PDQPP заполняет 8-9 интервалов.",
    ], sz=15)

    # Backup 14: Risk@0.9
    s14 = prs.slides.add_slide(blank_layout)
    add_chrome(s14, "Резерв Р2. Селективный риск Risk@0,9 по коллекциям (LOCO)", 14)
    add_picture_fit(s14, PROJECT_ROOT / "outputs/figures/fig_predictors_risk09.png", 0.55, 1.1, 12.2, 5.85)

    # Backup 15: Scaling & References
    s15 = prs.slides.add_slide(blank_layout)
    add_chrome(s15, "Резерв Р3. Вычислительные затраты, воспроизводимость и источники", 15)
    add_picture_fit(s15, PROJECT_ROOT / "outputs/figures/fig_corpus_scale_and_timing.png", 0.55, 1.15, 7.4, 5.4)
    add_bullets(s15, 8.1, 1.15, 4.7, 5.6, [
        "Apple M1 Pro (16 ГБ, MPS): 10,8 мин (E5) и 10,3 мин (BGE) на 123 783 док.; расчёт признаков топ-50 - 0,54 мс/запрос.",
        "[4] Thakur et al. BEIR (NeurIPS 2021).",
        "[8] Vlachou, Macdonald. Coherence QPP (ICTIR 2024).",
        "[9] Datta et al. PDQPP (ACM TOIS 2025).",
        "[10] Rottach et al. Unified Topological Signatures (2026).",
        "[11] Veselý et al. GeneralQPP (2026).",
        "[12] Chifu et al. Limitations of QPP (2025).",
        "[14] Roy, Vetterli. Effective Rank (EUSIPCO 2007).",
    ], sz=12.5)

    prs.save(str(ROOT_PPTX))
    shutil.copy2(ROOT_PPTX, OUT_THESIS_DIR / ROOT_PPTX.name)
    return {"pptx_path": str(ROOT_PPTX), "slides": len(prs.slides), "pptx_bytes": ROOT_PPTX.stat().st_size}


def main() -> None:
    res = {"beamer": compile_beamer_pdf(), "pptx": build_pptx()}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
