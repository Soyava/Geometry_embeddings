"""Generate native HSE FCS PMI LaTeX source (latex/main.tex) and compile vector PDF."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHAPTERS_DIR = PROJECT_ROOT / "docs" / "chapters"
LATEX_DIR = PROJECT_ROOT / "latex"
OUT_PDF = PROJECT_ROOT / "outputs" / "thesis" / "Курсовая_геометрия_эмбеддингов_LaTeX.pdf"

ORDERED_CHAPTERS = [
    "01_terms.md",
    "02_introduction.md",
    "03_data.md",
    "04_related_work.md",
    "05_methodology.md",
    "06_implementation.md",
    "07_results.md",
]

INLINE_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$|\[(?:\d+(?:(?:\s*[,;–\-]\s*)\d+)*)\]|https?://[^\s)]+)"
)


def _escape_plain_tex(text: str) -> str:
    rep = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("→", r"$\to$"),
        ("↔", r"$\leftrightarrow$"),
        ("−", r"$-$"),
        ("±", r"$\pm$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("≠", r"$\neq$"),
        ("∅", r"$\varnothing$"),
        ("⌈", r"$\lceil$"),
        ("⌉", r"$\rceil$"),
        ("Δ", r"$\Delta$"),
        ("σ", r"$\sigma$"),
        ("β", r"$\beta$"),
        ("μ", r"$\mu$"),
        ("λ", r"$\lambda$"),
        ("—", " - "),
        ("–", "-"),
        ("\u00a0", "~"),
        ("\u2009", r"\,"),
    ]
    out = text
    for src, dst in rep:
        out = out.replace(src, dst)
    # Protect Russian thousand spaces with non-breaking thin space
    out = re.sub(r"(?<=\d) (?=\d{3}\b)", r"\\,", out)
    return out


def _clean_math_tex(expr: str) -> str:
    s = expr.strip()
    s = s.replace("−", "-").replace("–", "-").replace("≤", r"\le ").replace("≥", r"\ge ")
    s = s.replace("∅", r"\varnothing ").replace("→", r"\to ").replace("↔", r"\leftrightarrow ")
    s = s.replace("±", r"\pm ").replace("·", r"\cdot ").replace("Δ", r"\Delta ")
    s = s.replace("σ", r"\sigma ").replace("β", r"\beta ").replace("μ", r"\mu ")
    return s


def _cite_to_tex(body: str) -> str:
    nums: list[int] = []
    for part in re.split(r"[,;]", body):
        part = part.strip()
        rng = re.match(r"^(\d+)\s*[–\-]\s*(\d+)$", part)
        if rng:
            nums.extend(range(int(rng.group(1)), int(rng.group(2)) + 1))
        elif part.isdigit():
            nums.append(int(part))
    if not nums:
        return f"[{_escape_plain_tex(body)}]"
    keys = ",".join(f"ref{n}" for n in nums)
    return rf"\cite{{{keys}}}"


def md_inline_to_tex(text: str) -> str:
    parts: list[str] = []
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            parts.append(_escape_plain_tex(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            parts.append(rf"\textbf{{{md_inline_to_tex(tok[2:-2])}}}")
        elif tok.startswith("*") and tok.endswith("*"):
            parts.append(rf"\textit{{{md_inline_to_tex(tok[1:-1])}}}")
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            is_code = (
                "_" in inner
                or "." in inner
                or "/" in inner
                or "=" in inner
                or inner in ("uv", "pytest", "qrels", "lbfgs", "float32", "float64", "MPS", "trec_eval")
                or inner.startswith(("BeIR", "intfloat", "BAAI", "uv ", "git "))
                or re.fullmatch(r"v\d+\.\d+\.\d+|[0-9a-f]{7,40}", inner) is not None
            )
            esc = _escape_plain_tex(inner).replace("--", "{-}{-}")
            parts.append(rf"\texttt{{\small {esc}}}" if is_code else esc)
        elif tok.startswith("$") and tok.endswith("$"):
            parts.append(f"${_clean_math_tex(tok[1:-1])}$")
        elif tok.startswith("[") and tok.endswith("]"):
            parts.append(_cite_to_tex(tok[1:-1]))
        elif tok.startswith(("http://", "https://")):
            clean_url = tok.rstrip(".,;:")
            trailing = tok[len(clean_url) :]
            parts.append(rf"\url{{{clean_url}}}{_escape_plain_tex(trailing)}")
        else:
            parts.append(_escape_plain_tex(tok))
        pos = m.end()
    if pos < len(text):
        parts.append(_escape_plain_tex(text[pos:]))
    return "".join(parts)


def _table_to_tex(
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    aligns: list[str],
) -> str:
    n_cols = len(headers)
    # Build column alignment spec
    col_spec = []
    for c_idx in range(n_cols):
        a = aligns[c_idx] if c_idx < len(aligns) else "left"
        col_spec.append("c" if a == "center" else ("r" if a == "right" else "l"))
    spec_str = "".join(col_spec)

    # Use crisp booktabs; resize wide tables cleanly to \textwidth so nothing overflows margins
    size_cmd = r"\small" if n_cols <= 6 else (r"\footnotesize" if n_cols <= 9 else r"\scriptsize")
    need_resize = n_cols >= 6 or any(len(" ".join(r)) > 110 for r in rows)

    # For text-heavy narrow-column tables (<= 7 cols with long prose), use p{...} wrapping instead of shrinking
    max_cell_len = max((len(c) for r in rows for c in r), default=0)
    use_tabularx = n_cols <= 7 and max_cell_len > 45

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\captionsetup{{justification=raggedright,singlelinecheck=false}}",
        rf"\caption{{{md_inline_to_tex(caption)}}}",
        size_cmd,
        r"\setlength{\tabcolsep}{4pt}",
    ]

    if use_tabularx:
        # Make text-heavy columns X and short centered columns c
        x_spec = []
        for c_idx in range(n_cols):
            col_max = max([len(headers[c_idx])] + [len(r[c_idx]) for r in rows])
            a = aligns[c_idx] if c_idx < len(aligns) else "left"
            if col_max > 28 and a == "left":
                x_spec.append(r">{\raggedright\arraybackslash}X")
            elif a == "center":
                x_spec.append("c")
            else:
                x_spec.append("l")
        if "X" not in "".join(x_spec):
            x_spec[-1] = r">{\raggedright\arraybackslash}X"
        lines.append(rf"\begin{{tabularx}}{{\textwidth}}{{{''.join(x_spec)}}}")
    else:
        if need_resize:
            lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(rf"\begin{{tabular}}{{{spec_str}}}")

    lines.append(r"\toprule")
    lines.append(" & ".join(rf"\textbf{{{md_inline_to_tex(h)}}}" for h in headers) + r" \\")
    lines.append(r"\midrule")
    for r in rows:
        lines.append(" & ".join(md_inline_to_tex(c) for c in r) + r" \\")
    lines.append(r"\bottomrule")

    if use_tabularx:
        lines.append(r"\end{tabularx}")
    else:
        lines.append(r"\end{tabular}")
        if need_resize:
            lines.append("}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def _figure_to_tex(img_rel: str, caption: str, md_dir: Path) -> str:
    png_path = (md_dir / img_rel).resolve()
    pdf_candidate = png_path.with_suffix(".pdf")
    chosen = pdf_candidate if pdf_candidate.is_file() else png_path
    rel_from_latex = Path("..") / chosen.relative_to(PROJECT_ROOT)
    is_tall = png_path.stem in {"fig_reliability_diagrams", "fig_risk_coverage_curves"}
    inc_opts = (
        r"width=\textwidth,height=0.86\textheight,keepaspectratio"
        if is_tall
        else r"width=\textwidth,height=0.45\textheight,keepaspectratio"
    )
    placement = "[p]" if is_tall else "[htbp]"
    return "\n".join(
        [
            rf"\begin{{figure}}{placement}",
            r"\centering",
            rf"\includegraphics[{inc_opts}]{{{rel_from_latex.as_posix()}}}",
            rf"\caption{{{md_inline_to_tex(caption)}}}",
            r"\end{figure}",
        ]
    )


def convert_chapter_md_to_tex(md_text: str, md_dir: Path, unnumbered_h1: bool = False) -> str:
    """Convert a chapter Markdown document into clean LaTeX body code."""
    out: list[str] = []
    lines = md_text.splitlines()
    idx = 0
    pending_table_cap: str | None = None
    pending_img_rel: str | None = None
    in_enum = False
    in_item = False

    def close_lists() -> None:
        nonlocal in_enum, in_item
        if in_enum:
            out.append(r"\end{enumerate}")
            in_enum = False
        if in_item:
            out.append(r"\end{itemize}")
            in_item = False

    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw or raw == "---":
            idx += 1
            continue

        if raw.startswith("# "):
            close_lists()
            title = raw[2:].strip().rstrip(".")
            # Strip leading chapter number if numbered so LaTeX section numbering matches exact 1..7
            m_num = re.match(r"^(\d+)\s+(.*)$", title)
            out.append(r"\clearpage")
            if m_num and not unnumbered_h1:
                out.append(rf"\section{{{md_inline_to_tex(m_num.group(2))}}}")
            else:
                out.append(rf"\section*{{{md_inline_to_tex(title)}}}")
                out.append(rf"\addcontentsline{{toc}}{{section}}{{{md_inline_to_tex(title)}}}")
                # Sync table numbering prefix for appendices A and B
                if title.startswith("Приложение А"):
                    out.append(r"\setcounter{table}{0}\renewcommand{\thetable}{А.\arabic{table}}")
                elif title.startswith("Приложение Б"):
                    out.append(r"\setcounter{table}{0}\renewcommand{\thetable}{Б.\arabic{table}}")
            idx += 1
            continue

        if raw.startswith("## "):
            close_lists()
            title = raw[3:].strip().rstrip(".")
            m_sub = re.match(r"^(\d+\.\d+)\s+(.*)$", title)
            if m_sub and not unnumbered_h1:
                out.append(rf"\subsection{{{md_inline_to_tex(m_sub.group(2))}}}")
            else:
                out.append(rf"\subsection*{{{md_inline_to_tex(title)}}}")
                out.append(rf"\addcontentsline{{toc}}{{subsection}}{{{md_inline_to_tex(title)}}}")
            idx += 1
            continue

        if raw.startswith("$$"):
            close_lists()
            eq_lines = []
            if raw == "$$":
                idx += 1
                while idx < len(lines) and lines[idx].strip() != "$$":
                    eq_lines.append(lines[idx].strip())
                    idx += 1
                idx += 1
            else:
                eq_lines.append(raw.strip("$").strip())
                idx += 1
            eq_body = _clean_math_tex(" ".join(eq_lines))
            # Split long (5.6) onto two clean lines in gather/aligned if needed
            if r"\tag{5.6}" in eq_body:
                out.append(
                    "\\begin{equation*}\n"
                    "\\begin{gathered}\n"
                    "u_j = \\frac{\\lambda_j}{\\sum_{l=1}^{m} \\lambda_l}, \\qquad h(q) = u_1, \\\\\n"
                    "\\operatorname{erank}(S) = \\exp\\!\\left(-\\sum_{j=1}^{m} u_j \\ln u_j\\right), \\qquad "
                    "e_r(q) = \\frac{\\operatorname{erank}(S)}{\\min(m, K - 1)}.\n"
                    "\\end{gathered}\\tag{5.6}\n"
                    "\\end{equation*}"
                )
            else:
                out.append(f"\\begin{{equation*}}\n{eq_body}\n\\end{{equation*}}")
            continue

        m_tcap = re.match(r"^\*\*Таблица\s+([0-9А-ЯA-Z]+\.\d+)\s*[:–—-]\*\*\s*(.*)$", raw)
        if m_tcap:
            close_lists()
            pending_table_cap = m_tcap.group(2).strip().rstrip(".")
            idx += 1
            continue

        if raw.startswith("!["):
            close_lists()
            m_img = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", raw)
            if m_img:
                pending_img_rel = m_img.group(1)
            idx += 1
            continue

        m_fcap = re.match(r"^\*\*(?:Рисунок|Рис\.)\s+(\d+\.\d+)\s*[:–—-]\*\*\s*(.*)$", raw)
        if m_fcap:
            close_lists()
            cap = m_fcap.group(2).strip().rstrip(".")
            if pending_img_rel:
                out.append(_figure_to_tex(pending_img_rel, cap, md_dir))
                pending_img_rel = None
            idx += 1
            continue

        if raw.startswith("|"):
            close_lists()
            headers = [c.strip() for c in raw.strip("|").split("|")]
            sep_cells = [c.strip() for c in lines[idx + 1].strip().strip("|").split("|")]
            aligns = [
                "center" if (sc.startswith(":") and sc.endswith(":")) else ("right" if sc.endswith(":") else "left")
                for sc in sep_cells
            ]
            idx += 2
            rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                rows.append([c.strip() for c in lines[idx].strip().strip("|").split("|")])
                idx += 1
            out.append(_table_to_tex(pending_table_cap or "Таблица", headers, rows, aligns))
            pending_table_cap = None
            continue

        m_ord = re.match(r"^(\d+)\.\s+(.*)$", raw)
        if m_ord:
            if in_item:
                out.append(r"\end{itemize}")
                in_item = False
            start_num = int(m_ord.group(1))
            if not in_enum:
                if start_num > 1:
                    out.append(rf"\begin{{enumerate}}[leftmargin=1.6cm,itemsep=2pt,topsep=4pt,start={start_num}]")
                else:
                    out.append(r"\begin{enumerate}[leftmargin=1.6cm,itemsep=2pt,topsep=4pt]")
                in_enum = True
            out.append(rf"\item {md_inline_to_tex(m_ord.group(2))}")
            idx += 1
            continue

        if raw.startswith("- "):
            if in_enum:
                out.append(r"\end{enumerate}")
                in_enum = False
            if not in_item:
                out.append(r"\begin{itemize}[leftmargin=1.4cm,itemsep=2pt,topsep=4pt]")
                in_item = True
            out.append(rf"\item {md_inline_to_tex(raw[2:].strip())}")
            idx += 1
            continue

        close_lists()
        para_lines = [raw]
        idx += 1
        while idx < len(lines):
            nxt = lines[idx].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("$$")
                or nxt.startswith("|")
                or nxt.startswith("![")
                or nxt.startswith("**Таблица ")
                or nxt.startswith("**Рисунок ")
                or nxt.startswith("**Рис. ")
                or nxt.startswith("- ")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            idx += 1
        out.append(md_inline_to_tex(" ".join(para_lines)) + "\n")

    close_lists()
    return "\n".join(out)


def convert_references_to_tex(refs_md: str) -> str:
    lines = [
        r"\clearpage",
        r"\renewcommand{\refname}{Список литературы}",
        r"\addcontentsline{toc}{section}{Список литературы}",
        r"\begin{thebibliography}{24}",
    ]
    for raw in refs_md.splitlines():
        m = re.match(r"^(\d+)\.\s+(.*)$", raw.strip())
        if m:
            lines.append(rf"\bibitem{{ref{m.group(1)}}} {md_inline_to_tex(m.group(2))}")
    lines.append(r"\end{thebibliography}")
    return "\n".join(lines)


def build_latex_thesis(
    chapters_dir: Path = CHAPTERS_DIR,
    latex_dir: Path = LATEX_DIR,
    out_pdf: Path = OUT_PDF,
) -> dict[str, Any]:
    latex_dir.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    ch8_md = (chapters_dir / "08_conclusion_and_abstract.md").read_text(encoding="utf-8")
    conc_md, abs_md = ch8_md.split("# Аннотация", 1)
    conc_md = conc_md.rstrip().removesuffix("---").rstrip()
    abs_md = abs_md.strip()
    refs_md = (chapters_dir / "09_references.md").read_text(encoding="utf-8")
    app_md = (chapters_dir / "10_appendices.md").read_text(encoding="utf-8")

    body_parts = [
        r"\clearpage",
        r"\section*{Аннотация}",
        r"\addcontentsline{toc}{section}{Аннотация}",
        convert_chapter_md_to_tex(abs_md, chapters_dir, unnumbered_h1=True),
    ]
    for fname in ORDERED_CHAPTERS:
        body_parts.append(convert_chapter_md_to_tex((chapters_dir / fname).read_text(encoding="utf-8"), chapters_dir))
    body_parts.append(convert_chapter_md_to_tex(conc_md, chapters_dir, unnumbered_h1=True))
    body_parts.append(convert_references_to_tex(refs_md))
    body_parts.append(convert_chapter_md_to_tex(app_md, chapters_dir, unnumbered_h1=True))

    tex_doc = r"""\documentclass[12pt,a4paper]{article}
\usepackage{cmap}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[english,russian]{babel}
\usepackage[left=25mm,right=10mm,top=20mm,bottom=20mm]{geometry}
\usepackage{setspace}
\onehalfspacing
\usepackage{indentfirst}
\setlength{\parindent}{1.25cm}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{microtype}
\setlength{\emergencystretch}{2em}
\usepackage[colorlinks=true,linkcolor=blue!45!black,citecolor=blue!45!black,urlcolor=blue!45!black]{hyperref}

\DeclareCaptionLabelSeparator{hyphen}{ - }
\captionsetup{labelsep=hyphen,font=small}
\captionsetup[figure]{justification=centering}
\captionsetup[table]{justification=raggedright,singlelinecheck=false}
\numberwithin{figure}{section}
\numberwithin{table}{section}
\renewcommand{\figurename}{Рисунок}
\renewcommand{\tablename}{Таблица}

\begin{document}

\begin{titlepage}
\begin{singlespace}
\begin{flushright}
УДК 004.89:004.912
\end{flushright}
\vspace{0.6cm}
\begin{center}
ПРАВИТЕЛЬСТВО РОССИЙСКОЙ ФЕДЕРАЦИИ\\
Федеральное государственное автономное образовательное\\
учреждение высшего образования\\
\textbf{Национальный исследовательский университет}\\
\textbf{«Высшая школа экономики»}\\[0.5cm]
Факультет компьютерных наук\\
Образовательная программа\\
«Прикладная математика и информатика»
\end{center}
\vspace{2.4cm}
\begin{center}
{\Large\textbf{КУРСОВАЯ РАБОТА}}\\[0.35cm]
{\large\textbf{Исследовательский проект на тему}}\\[0.35cm]
{\Large\textbf{«Локальная геометрия эмбеддингов}}\\
{\Large\textbf{для прогнозирования ошибок семантического}}\\
{\Large\textbf{поиска на новых коллекциях»}}
\end{center}
\vspace{2.4cm}
\begin{flushright}
Выполнил студент 3 курса\\
группы БПМИ 2411\\
Елисеев Павел Алексеевич\\[0.6cm]
Руководитель:\\
преподаватель ФКН НИУ ВШЭ\\
Андреева Дарья Александровна
\end{flushright}
\vfill
\begin{center}
Учебный год 2026/27\\[0.5cm]
Москва, 2026
\end{center}
\end{singlespace}
\end{titlepage}

\setcounter{page}{2}
\tableofcontents

""" + "\n\n".join(body_parts) + "\n\n\\end{document}\n"

    tex_path = latex_dir / "main.tex"
    tex_path.write_text(tex_doc, encoding="utf-8")

    pdflatex_bin = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    if not Path(pdflatex_bin).is_file():
        raise FileNotFoundError(f"pdflatex not found at {pdflatex_bin}")

    for pass_num in (1, 2, 3):
        proc = subprocess.run(
            [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=str(latex_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-35:])
            raise RuntimeError(f"pdflatex pass {pass_num} failed:\n{tail}\n{proc.stderr}")

    built_pdf = latex_dir / "main.pdf"
    shutil.copy2(built_pdf, out_pdf)
    for ext in (".aux", ".log", ".out", ".toc", ".pdf"):
        (latex_dir / f"main{ext}").unlink(missing_ok=True)

    from pypdf import PdfReader
    n_pages = len(PdfReader(str(out_pdf)).pages)
    return {
        "tex_path": str(tex_path),
        "pdf_path": str(out_pdf),
        "pages": n_pages,
        "pdf_bytes": out_pdf.stat().st_size,
    }


def main() -> None:
    res = build_latex_thesis()
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
