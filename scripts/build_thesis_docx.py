"""Assemble the complete coursework DOCX and PDF from the read-only template and Markdown chapters."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Emu
from PIL import Image
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DOCX = PROJECT_ROOT / "templates" / "Курсовая_шаблон_главы_1_5.docx"
DEFAULT_CHAPTERS_DIR = PROJECT_ROOT / "docs" / "chapters"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "thesis"
OUTPUT_BASENAME = "Курсовая_геометрия_эмбеддингов_полная"
ROOT_BASENAME = "Курсовая_геометрия_эмбеддингов"

PROTECTED_ROOT_SHA256 = {
    "templates/Курсовая_шаблон_главы_1_5.docx": "1056233ebfdef1f70b0094d87030c875d0dfcef407c2f09f7253f8f70a245f4f",
    "План_дальнейшей_работы.docx": "f9b5f7c951b59e19ebd66c98de39c56d63c237d082c8332569065d8b1ecd67ab",
}

TITLE_UDC = "УДК 004.89:004.912"
TITLE_PROGRAM_HEADER = "Образовательная программа"
TITLE_PROGRAM = "«Прикладная математика и информатика»"
TITLE_STUDENT_LINES = (
    "Выполнил студент 3 курса",
    "группы БПМИ 2411",
    "Елисеев Павел Алексеевич",
)
TITLE_SUPERVISOR_LINES = (
    "Руководитель:",
    "преподаватель ФКН НИУ ВШЭ",
    "Андреева Дарья Александровна",
)
TITLE_ACADEMIC_YEAR = "Учебный год 2026/27"
TITLE_CITY_YEAR = "Москва, 2026"

TEXT_WIDTH_DXA = 9355
MAX_FIG_WIDTH_EMU = 5940000
MAX_FIG_HEIGHT_EMU = 7350000

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

CITATION_RE = re.compile(r"\[(\d+(?:(?:\s*[;–\-]\s*)\d+)*)\]")
INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$|\[(?:\d+(?:(?:\s*[;–\-]\s*)\d+)*)\])"
)

LATEX_SYMBOLS = [
    (r"\operatorname{tr}", "tr"),
    (r"\mathrm{nDCG@10}", "nDCG@10"),
    (r"\mathrm{AUROC}", "AUROC"),
    (r"\mathrm{PDQPP}", "PDQPP"),
    (r"\mathrm{Risk@0{,}9}", "Risk@0,9"),
    (r"\mathrm{B4}", "B4"),
    (r"\mathrm{B3}", "B3"),
    (r"\mathbb{I}", "I"),
    (r"\text{общ}", "общ"),
    (r"\text{reg}", "reg"),
    (r"\bar{s}", "s\u0304"),
    (r"\bar{L}", "L\u0304"),
    (r"\Delta", "Δ"),
    (r"\sigma", "σ"),
    (r"\beta", "β"),
    (r"\mu", "μ"),
    (r"\varnothing", "∅"),
    (r"\cap", "∩"),
    (r"\in", "∈"),
    (r"\cdot", "·"),
    (r"\pm", "±"),
    (r"\lceil", "⌈"),
    (r"\rceil", "⌉"),
    (r"\ldots", "…"),
    (r"\{", "\ue001"),
    (r"\}", "\ue002"),
    (r"\|", "‖"),
    (r"\,", "\u2009"),
    (r"{,}", ","),
]


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_root_files(project_root: Path = PROJECT_ROOT) -> None:
    """Assert that the three original coursework files in project root are untouched."""
    for filename, expected_sha in PROTECTED_ROOT_SHA256.items():
        path = project_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"Protected coursework file missing: {path}")
        actual = sha256_file(path)
        if actual != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for protected file {filename}: got {actual}, expected {expected_sha}"
            )


def _make_rpr(
    size_half_pt: int | None = None,
    bold: bool = False,
    italic: bool = False,
    color: str = "000000",
    vert_align: str | None = None,
) -> OxmlElement:
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), "CMU Serif")
    rpr.append(rfonts)
    if bold:
        rpr.append(OxmlElement("w:b"))
    if italic:
        rpr.append(OxmlElement("w:i"))
    col = OxmlElement("w:color")
    col.set(qn("w:val"), color)
    rpr.append(col)
    if size_half_pt is not None:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(size_half_pt))
        rpr.append(sz)
    if vert_align is not None:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), vert_align)
        rpr.append(va)
    return rpr


def _make_run(
    text: str,
    size_half_pt: int | None = None,
    bold: bool = False,
    italic: bool = False,
    color: str = "000000",
    vert_align: str | None = None,
) -> OxmlElement:
    run = OxmlElement("w:r")
    run.append(_make_rpr(size_half_pt, bold, italic, color, vert_align))
    t = OxmlElement("w:t")
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    run.append(t)
    return run


def _append_math_runs(
    parent: OxmlElement,
    expr: str,
    size_half_pt: int | None = None,
    bold: bool = False,
) -> None:
    """Convert a lightweight inline LaTeX expression into styled CMU Serif runs with sub/superscripts."""
    text = expr.strip()
    for src, dst in LATEX_SYMBOLS:
        text = text.replace(src, dst)
    text = re.sub(r"⌈\s+", "⌈", text)
    text = re.sub(r"\s+⌉", "⌉", text)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = text.replace("-", "−")

    i = 0
    buf: list[str] = []

    def restore_braces(s: str) -> str:
        return s.replace("\ue001", "{").replace("\ue002", "}")

    def flush_buf() -> None:
        if buf:
            parent.append(
                _make_run(restore_braces("".join(buf)), size_half_pt=size_half_pt, bold=bold)
            )
            buf.clear()

    while i < len(text):
        ch = text[i]
        if ch in ("_", "^") and i + 1 < len(text):
            flush_buf()
            align = "subscript" if ch == "_" else "superscript"
            if text[i + 1] == "{":
                end = text.find("}", i + 2)
                if end == -1:
                    sub_txt = text[i + 2 :]
                    i = len(text)
                else:
                    sub_txt = text[i + 2 : end]
                    i = end + 1
            else:
                sub_txt = text[i + 1]
                i += 2
            parent.append(
                _make_run(
                    restore_braces(sub_txt),
                    size_half_pt=size_half_pt,
                    bold=bold,
                    vert_align=align,
                )
            )
        elif ch in ("{", "}"):
            i += 1
        else:
            buf.append(ch)
            i += 1
    flush_buf()


def _append_citation_runs(
    parent: OxmlElement,
    cite_body: str,
    size_half_pt: int | None = None,
    bold: bool = False,
) -> None:
    """Render citation bracket like '[8; 9]' or '[8–10]' with clickable internal hyperlinks."""
    parent.append(_make_run("[", size_half_pt=size_half_pt, bold=bold))
    parts = re.split(r"(\d+)", cite_body)
    for part in parts:
        if not part:
            continue
        if part.isdigit():
            ref_num = int(part)
            if not (1 <= ref_num <= 24):
                raise ValueError(f"Citation number out of range [1..24]: [{cite_body}]")
            hlink = OxmlElement("w:hyperlink")
            hlink.set(qn("w:anchor"), f"ref{ref_num}")
            hlink.set(qn("w:history"), "1")
            hlink.append(_make_run(part, size_half_pt=size_half_pt, bold=bold, color="0000CC"))
            parent.append(hlink)
        else:
            parent.append(_make_run(part, size_half_pt=size_half_pt, bold=bold))
    parent.append(_make_run("]", size_half_pt=size_half_pt, bold=bold))


def append_rich_runs(
    p_el: OxmlElement,
    text: str,
    size_half_pt: int | None = None,
    base_bold: bool = False,
) -> None:
    """Parse bold, italic, code spans, inline math, and citations into OpenXML runs."""
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            p_el.append(_make_run(text[pos : m.start()], size_half_pt=size_half_pt, bold=base_bold))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            append_rich_runs(p_el, tok[2:-2], size_half_pt=size_half_pt, base_bold=True)
        elif tok.startswith("*") and tok.endswith("*"):
            p_el.append(
                _make_run(tok[1:-1], size_half_pt=size_half_pt, bold=base_bold, italic=True)
            )
        elif tok.startswith("`") and tok.endswith("`"):
            code_txt = re.sub(r"(?<=\d) (?=\d)", "\u00a0", tok[1:-1])
            p_el.append(_make_run(code_txt, size_half_pt=size_half_pt, bold=base_bold))
        elif tok.startswith("$") and tok.endswith("$"):
            _append_math_runs(p_el, tok[1:-1], size_half_pt=size_half_pt, bold=base_bold)
        elif tok.startswith("[") and tok.endswith("]"):
            _append_citation_runs(p_el, tok[1:-1], size_half_pt=size_half_pt, bold=base_bold)
        pos = m.end()
    if pos < len(text):
        p_el.append(_make_run(text[pos:], size_half_pt=size_half_pt, bold=base_bold))


def make_heading_p(
    text: str,
    level: int,
    bookmark_id: int,
    bookmark_name: str,
) -> OxmlElement:
    """Create a Heading1 (with pageBreakBefore) or Heading2 paragraph with bookmark."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    pstyle = OxmlElement("w:pStyle")
    pstyle.set(qn("w:val"), "Heading1" if level == 1 else "Heading2")
    ppr.append(pstyle)
    if level == 1:
        ppr.append(OxmlElement("w:pageBreakBefore"))
    p.append(ppr)

    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), str(bookmark_id))
    bm_start.set(qn("w:name"), bookmark_name)
    p.append(bm_start)

    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    r.append(t)
    p.append(r)

    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), str(bookmark_id))
    p.append(bm_end)
    return p


def make_body_p(text: str) -> OxmlElement:
    """Create a Normal body paragraph inheriting document style (CMU Serif 14 pt, line=508)."""
    p = OxmlElement("w:p")
    append_rich_runs(p, text)
    return p


def make_list_p(prefix: str, text: str, ordered: bool) -> OxmlElement:
    """Create a numbered or bulleted list paragraph matching Chapter 1 spacing."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ppr.append(OxmlElement("w:keepLines"))
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:after"), "100")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    if ordered:
        ind.set(qn("w:left"), "340")
        ind.set(qn("w:hanging"), "340")
    else:
        ind.set(qn("w:left"), "340")
        ind.set(qn("w:hanging"), "220")
    ppr.append(ind)
    p.append(ppr)
    p.append(_make_run(prefix))
    append_rich_runs(p, text)
    return p


def make_caption_p(text: str, keep_next: bool, after_dxa: int | None = None) -> OxmlElement:
    """Create a Caption paragraph (above tables with keepNext, below figures without keepNext)."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    pstyle = OxmlElement("w:pStyle")
    pstyle.set(qn("w:val"), "Caption")
    ppr.append(pstyle)
    kn = OxmlElement("w:keepNext")
    kn.set(qn("w:val"), "1" if keep_next else "0")
    ppr.append(kn)
    if after_dxa is not None:
        sp = OxmlElement("w:spacing")
        sp.set(qn("w:after"), str(after_dxa))
        ppr.append(sp)
    p.append(ppr)
    append_rich_runs(p, text, size_half_pt=24)
    return p


def _strip_md_for_width(cell: str) -> str:
    txt = re.sub(r"\$[^$]+\$", lambda m: m.group(0)[1:-1], cell)
    txt = txt.replace("**", "").replace("`", "").replace("\\mathrm", "").replace("\\Delta", "Δ")
    return txt.strip()


def _compute_col_widths(
    headers: list[str],
    rows: list[list[str]],
    font_sz: int,
    cell_lr: int,
) -> list[int]:
    """Allocate fixed column widths summing to TEXT_WIDTH_DXA without mid-number wrapping."""
    n_cols = len(headers)
    # Approximate dxa per glyph in CMU Serif at size = font_sz / 2 pt
    char_dxa = 10.6 * (font_sz / 2.0)
    min_widths: list[int] = []
    pref_widths: list[float] = []

    for c_idx in range(n_cols):
        h_clean = _strip_md_for_width(headers[c_idx])
        body_clean = [_strip_md_for_width(r[c_idx]) for r in rows]
        all_cells = [h_clean, *body_clean]

        header_longest = max((len(tok) for tok in h_clean.split()), default=3)
        body_longest = max(
            (len(tok) for cell in body_clean for tok in cell.split()),
            default=3,
        )
        max_body = max((len(c) for c in body_clean), default=3)
        is_numeric_col = all(
            bool(re.match(r"^[+\-\u2212]?\d[\d\s,.]*$", c)) or c in ("—", ">100")
            for c in body_clean
            if c
        )
        body_min_chars = max(max_body, min(body_longest, 10)) if is_numeric_col else min(body_longest, 12)
        header_min_w = int(round(min(header_longest, 12) * 1.24 * char_dxa + 2 * cell_lr + 70))
        body_min_w = int(round(body_min_chars * char_dxa + 2 * cell_lr + 60))
        min_w = max(360, header_min_w, body_min_w)
        min_widths.append(min_w)

        p90_len = sorted(len(c) for c in all_cells)[int(0.90 * (len(all_cells) - 1))]
        pref_chars = max(body_min_chars, min(p90_len, 24))
        pref_widths.append(float(max(min_w, pref_chars * char_dxa + 2 * cell_lr + 60)))

    if sum(min_widths) >= TEXT_WIDTH_DXA:
        scale = TEXT_WIDTH_DXA / float(sum(min_widths))
        widths = [max(320, int(round(w * scale))) for w in min_widths]
    else:
        extra = TEXT_WIDTH_DXA - sum(min_widths)
        gaps = [max(0.0, pw - mw) for pw, mw in zip(pref_widths, min_widths)]
        gap_sum = sum(gaps)
        if gap_sum > 0:
            widths = [
                mw + int(round(extra * g / gap_sum)) for mw, g in zip(min_widths, gaps)
            ]
        else:
            widths = [mw + extra // n_cols for mw in min_widths]

    diff = TEXT_WIDTH_DXA - sum(widths)
    if diff != 0:
        widest = max(range(n_cols), key=lambda k: widths[k])
        widths[widest] += diff
    return widths


def make_table_el(
    headers: list[str],
    rows: list[list[str]],
    alignments: list[str],
) -> OxmlElement:
    """Build a styled w:tbl matching tables 3.1-5.1 of the template DOCX."""
    n_cols = len(headers)
    if n_cols <= 6:
        font_sz = 21
        cell_lr = 75
    elif n_cols <= 8:
        font_sz = 19
        cell_lr = 55
    elif n_cols <= 10:
        font_sz = 17
        cell_lr = 40
    elif n_cols <= 12:
        font_sz = 15
        cell_lr = 32
    else:
        font_sz = 14
        cell_lr = 26

    col_widths = _compute_col_widths(headers, rows, font_sz=font_sz, cell_lr=cell_lr)

    tbl = OxmlElement("w:tbl")
    tbl_pr = parse_xml(
        f"<w:tblPr {nsdecls('w')}>"
        f'<w:tblW w:w="{TEXT_WIDTH_DXA}" w:type="dxa"/>'
        '<w:jc w:val="center"/>'
        '<w:tblLayout w:type="fixed"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="65" w:type="dxa"/>'
        f'<w:left w:w="{cell_lr}" w:type="dxa"/>'
        '<w:bottom w:w="65" w:type="dxa"/>'
        f'<w:right w:w="{cell_lr}" w:type="dxa"/>'
        "</w:tblCellMar>"
        "</w:tblPr>"
    )
    tbl.append(tbl_pr)

    grid = OxmlElement("w:tblGrid")
    for w in col_widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        grid.append(gc)
    tbl.append(grid)

    def add_row(cells: list[str], is_header: bool) -> None:
        tr = OxmlElement("w:tr")
        tr_pr = OxmlElement("w:trPr")
        tr_pr.append(OxmlElement("w:cantSplit"))
        if is_header:
            tr_pr.append(OxmlElement("w:tblHeader"))
        tr.append(tr_pr)
        for c_idx, cell_text in enumerate(cells):
            tc = OxmlElement("w:tc")
            tc_pr = OxmlElement("w:tcPr")
            tc_w = OxmlElement("w:tcW")
            tc_w.set(qn("w:w"), str(col_widths[c_idx]))
            tc_w.set(qn("w:type"), "dxa")
            tc_pr.append(tc_w)
            va = OxmlElement("w:vAlign")
            va.set(qn("w:val"), "center")
            tc_pr.append(va)
            if is_header:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:fill"), "F2F2F2")
                tc_pr.append(shd)
            tc.append(tc_pr)

            p = OxmlElement("w:p")
            ppr = OxmlElement("w:pPr")
            if is_header:
                ppr.append(OxmlElement("w:keepNext"))
            ppr.append(OxmlElement("w:widowControl"))
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:before"), "0")
            sp.set(qn("w:after"), "0")
            sp.set(qn("w:line"), "240")
            sp.set(qn("w:lineRule"), "auto")
            ppr.append(sp)
            ind = OxmlElement("w:ind")
            ind.set(qn("w:firstLine"), "0")
            ppr.append(ind)
            jc = OxmlElement("w:jc")
            jc.set(qn("w:val"), alignments[c_idx] if c_idx < len(alignments) else "left")
            ppr.append(jc)
            p.append(ppr)

            append_rich_runs(p, cell_text, size_half_pt=font_sz, base_bold=is_header)
            tc.append(p)
            tr.append(tc)
        tbl.append(tr)

    add_row(headers, is_header=True)
    for r in rows:
        add_row(r, is_header=False)
    return tbl


def make_figure_p(doc: Document, img_path: Path) -> OxmlElement:
    """Add a 300-dpi PNG image to the document package and return its centered w:p element."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    cx = MAX_FIG_WIDTH_EMU
    cy = int(round(cx * aspect))
    if cy > MAX_FIG_HEIGHT_EMU:
        cy = MAX_FIG_HEIGHT_EMU
        cx = int(round(cy / aspect))

    next_id = getattr(doc, "_next_drawing_id", None)
    if next_id is None:
        existing_ids = [
            int(v)
            for el in doc.element.iter()
            if el.tag.endswith("}docPr") and (v := el.get("id", "")).isdigit()
        ]
        next_id = max(existing_ids, default=1) + 1
    setattr(doc, "_next_drawing_id", next_id + 1)

    tmp_p = doc.add_paragraph()
    run = tmp_p.add_run()
    run.add_picture(str(img_path), width=Emu(cx), height=Emu(cy))
    p_el = tmp_p._p
    p_el.getparent().remove(p_el)

    for el in p_el.iter():
        if el.tag.endswith("}docPr") or el.tag.endswith("}cNvPr"):
            el.set("id", str(next_id))
            if el.tag.endswith("}docPr"):
                el.set("name", f"Picture {next_id}")

    ppr = OxmlElement("w:pPr")
    ppr.append(OxmlElement("w:keepNext"))
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:line"), "240")
    sp.set(qn("w:lineRule"), "auto")
    sp.set(qn("w:before"), "160")
    sp.set(qn("w:after"), "0")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:firstLine"), "0")
    ppr.append(ind)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    ppr.append(jc)
    p_el.insert(0, ppr)
    return p_el


def _heading_bookmark_name(text: str) -> str:
    if text == "Заключение":
        return "conclusion"
    m = re.match(r"^(\d+)(?:\.(\d+))?\s+", text)
    if m:
        return f"sec_{m.group(1)}_{m.group(2)}" if m.group(2) else f"sec_{m.group(1)}"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return f"sec_{slug[:24]}"


def parse_markdown_to_elements(
    doc: Document,
    md_text: str,
    md_dir: Path,
    bm_counter: list[int],
) -> tuple[list[OxmlElement], list[tuple[int, str, str]]]:
    """Convert a chapter Markdown file into OpenXML elements and TOC metadata list."""
    elements: list[OxmlElement] = []
    headings: list[tuple[int, str, str]] = []
    lines = md_text.splitlines()
    idx = 0

    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw or raw == "---":
            idx += 1
            continue

        if raw.startswith("# "):
            title = raw[2:].strip()
            bm_name = _heading_bookmark_name(title)
            bm_id = bm_counter[0]
            bm_counter[0] += 1
            elements.append(make_heading_p(title, level=1, bookmark_id=bm_id, bookmark_name=bm_name))
            headings.append((1, title, bm_name))
            idx += 1
            continue

        if raw.startswith("## "):
            title = raw[3:].strip()
            bm_name = _heading_bookmark_name(title)
            bm_id = bm_counter[0]
            bm_counter[0] += 1
            elements.append(make_heading_p(title, level=2, bookmark_id=bm_id, bookmark_name=bm_name))
            headings.append((2, title, bm_name))
            idx += 1
            continue

        if raw.startswith("**Таблица ") and ":**" in raw:
            cap_text = raw.replace("**Таблица ", "Таблица ").replace(":**", ":").rstrip(".")
            elements.append(make_caption_p(cap_text, keep_next=True))
            idx += 1
            continue

        if raw.startswith("!["):
            m_img = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", raw)
            if not m_img:
                raise ValueError(f"Malformed image directive: {raw}")
            img_path = (md_dir / m_img.group(1)).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(f"Figure not found: {img_path}")
            elements.append(make_figure_p(doc, img_path))
            idx += 1
            continue

        if raw.startswith("**Рис. ") and ":**" in raw:
            cap_text = raw.replace("**Рис. ", "Рис. ").replace(":**", ":").rstrip(".")
            elements.append(make_caption_p(cap_text, keep_next=False, after_dxa=240))
            idx += 1
            continue

        if raw.startswith("|"):
            headers = [c.strip() for c in raw.strip("|").split("|")]
            sep_cells = [c.strip() for c in lines[idx + 1].strip().strip("|").split("|")]
            aligns = []
            for sc in sep_cells:
                if sc.startswith(":") and sc.endswith(":"):
                    aligns.append("center")
                elif sc.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            idx += 2
            rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                cells = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
                rows.append(cells)
                idx += 1
            elements.append(make_table_el(headers, rows, aligns))
            spacer = OxmlElement("w:p")
            sp_ppr = OxmlElement("w:pPr")
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:before"), "0")
            sp.set(qn("w:after"), "120")
            sp.set(qn("w:line"), "120")
            sp.set(qn("w:lineRule"), "exact")
            sp_ppr.append(sp)
            spacer.append(sp_ppr)
            elements.append(spacer)
            continue

        m_ord = re.match(r"^(\d+\.)\s+(.*)$", raw)
        if m_ord:
            elements.append(make_list_p(f"{m_ord.group(1)} ", m_ord.group(2), ordered=True))
            idx += 1
            continue

        if raw.startswith("- "):
            elements.append(make_list_p("• ", raw[2:].strip(), ordered=False))
            idx += 1
            continue

        para_lines = [raw]
        idx += 1
        while idx < len(lines):
            nxt = lines[idx].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("![")
                or nxt.startswith("**Таблица ")
                or nxt.startswith("**Рис. ")
                or nxt.startswith("- ")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            idx += 1
        elements.append(make_body_p(" ".join(para_lines)))

    return elements, headings


def _make_title_lines_p(
    segments: list[tuple[str, int, bool]],
    jc: str,
    line_dxa: int,
    after_dxa: int,
    before_dxa: int = 0,
) -> OxmlElement:
    """Create a clean Title Page paragraph (no underlines, explicit alignment and line breaks)."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    sp = OxmlElement("w:spacing")
    if before_dxa > 0:
        sp.set(qn("w:before"), str(before_dxa))
    sp.set(qn("w:after"), str(after_dxa))
    sp.set(qn("w:line"), str(line_dxa))
    sp.set(qn("w:lineRule"), "exact")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:firstLine"), "0")
    ind.set(qn("w:left"), "0")
    ppr.append(ind)
    jc_el = OxmlElement("w:jc")
    jc_el.set(qn("w:val"), jc)
    ppr.append(jc_el)
    p.append(ppr)

    for idx, (text, sz_half_pt, bold) in enumerate(segments):
        r = _make_run(text, size_half_pt=sz_half_pt, bold=bold)
        if idx < len(segments) - 1:
            r.append(OxmlElement("w:br"))
        p.append(r)
    return p


def _update_title_page(body: OxmlElement) -> None:
    """Rebuild the Title Page matching the student's example coursework with UDC and zero underlines."""
    children = list(body)
    sect_idx = None
    for idx, el in enumerate(children):
        if el.find(f".//{{{W_NS}}}sectPr") is not None:
            sect_idx = idx
            break
    if sect_idx is None:
        raise RuntimeError("Could not locate Title Page section break (w:sectPr) in template DOCX")

    for old_el in children[:sect_idx]:
        body.remove(old_el)

    title_paras = [
        _make_title_lines_p([(TITLE_UDC, 24, False)], jc="right", line_dxa=320, after_dxa=140),
        _make_title_lines_p(
            [
                ("Федеральное государственное автономное образовательное", 24, False),
                ("учреждение высшего образования", 24, False),
                ("Национальный исследовательский университет", 26, True),
                ("«Высшая школа экономики»", 26, True),
            ],
            jc="center",
            line_dxa=340,
            after_dxa=200,
        ),
        _make_title_lines_p(
            [
                ("Факультет компьютерных наук", 26, False),
                (TITLE_PROGRAM_HEADER, 26, False),
                (TITLE_PROGRAM, 26, False),
            ],
            jc="center",
            line_dxa=340,
            after_dxa=1360,
        ),
        _make_title_lines_p([("КУРСОВАЯ РАБОТА", 30, True)], jc="center", line_dxa=440, after_dxa=100),
        _make_title_lines_p(
            [("Исследовательский проект на тему", 28, True)], jc="center", line_dxa=420, after_dxa=80
        ),
        _make_title_lines_p(
            [
                ("«Локальная геометрия эмбеддингов", 32, True),
                ("для прогнозирования ошибок семантического", 32, True),
                ("поиска на новых коллекциях»", 32, True),
            ],
            jc="center",
            line_dxa=460,
            after_dxa=1040,
        ),
        _make_title_lines_p(
            [(line, 26, False) for line in TITLE_STUDENT_LINES],
            jc="right",
            line_dxa=340,
            after_dxa=260,
        ),
        _make_title_lines_p(
            [(line, 26, False) for line in TITLE_SUPERVISOR_LINES],
            jc="right",
            line_dxa=340,
            after_dxa=1160,
        ),
        _make_title_lines_p([(TITLE_ACADEMIC_YEAR, 26, False)], jc="center", line_dxa=340, after_dxa=640),
        _make_title_lines_p([(TITLE_CITY_YEAR, 26, False)], jc="center", line_dxa=340, after_dxa=0),
    ]
    for offset, para in enumerate(title_paras):
        body.insert(offset, para)


def _update_abstract(body: OxmlElement, abstract_md: str) -> None:
    """Replace template Abstract paragraphs (child[12]..child[15]) with updated text."""
    children = list(body)
    title_idx = None
    toc_idx = None
    for idx, el in enumerate(children):
        txt = "".join(t.text or "" for t in el.findall(f".//{{{W_NS}}}t")).strip()
        if txt == "Аннотация" and title_idx is None:
            title_idx = idx
        elif txt == "Содержание" and toc_idx is None:
            toc_idx = idx
            break
    if title_idx is None or toc_idx is None:
        raise RuntimeError("Could not locate Аннотация / Содержание boundaries in template DOCX")

    old_paras = children[title_idx + 1 : toc_idx]
    for p in old_paras:
        body.remove(p)

    raw_blocks = [b.strip() for b in abstract_md.strip().split("\n\n") if b.strip()]
    insert_pos = title_idx + 1
    for block in raw_blocks:
        clean_line = " ".join(line.strip() for line in block.splitlines())
        p = make_body_p(clean_line)
        if clean_line.startswith("**Ключевые слова:**"):
            ppr = OxmlElement("w:pPr")
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:before"), "120")
            ppr.append(sp)
            p.insert(0, ppr)
        body.insert(insert_pos, p)
        insert_pos += 1


def _make_toc_entry_p(
    level: int,
    title: str,
    anchor: str,
    page_num: int,
    is_last: bool = False,
) -> OxmlElement:
    """Build a TOC line matching template child[17]/child[19]/child[46]."""
    p = OxmlElement("w:p")
    ppr = parse_xml(
        f"<w:pPr {nsdecls('w')}>"
        "<w:keepLines/>"
        '<w:widowControl w:val="0"/>'
        '<w:tabs><w:tab w:pos="9326" w:val="right" w:leader="dot"/></w:tabs>'
        '<w:spacing w:line="384" w:lineRule="exact" w:after="0" w:before="0"/>'
        f'<w:ind w:firstLine="0" w:left="{0 if level == 1 else 369}"/>'
        "</w:pPr>"
    )
    p.append(ppr)

    is_bold = level == 1
    hlink = OxmlElement("w:hyperlink")
    hlink.set(qn("w:anchor"), anchor)
    hlink.set(qn("w:history"), "1")
    hlink.append(_make_run(title, size_half_pt=26, bold=is_bold))
    p.append(hlink)

    page_run = OxmlElement("w:r")
    page_run.append(_make_rpr(size_half_pt=26, bold=is_bold))
    page_run.append(OxmlElement("w:tab"))
    t = OxmlElement("w:t")
    t.text = str(page_num)
    page_run.append(t)
    p.append(page_run)

    if is_last:
        end_run = OxmlElement("w:r")
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), "end")
        end_run.append(fc)
        p.append(end_run)

    return p


def _update_toc_entries(
    body: OxmlElement,
    new_headings: list[tuple[int, str, str]],
    page_map: dict[str, int] | None = None,
) -> list[str]:
    """Insert new TOC entries before Список литературы and optionally update all page numbers."""
    children = list(body)
    toc_start = None
    toc_end = None
    for idx, el in enumerate(children):
        s_xml = el.xml if hasattr(el, "xml") else ""
        if 'fldCharType="begin"' in s_xml and "TOC" in s_xml:
            toc_start = idx
        if toc_start is not None and 'fldCharType="end"' in s_xml:
            toc_end = idx
            break
    if toc_start is None or toc_end is None:
        raise RuntimeError("Could not locate TOC field range in template DOCX")

    existing_titles: list[str] = []
    toc_paragraphs = children[toc_start : toc_end + 1]

    # Check whether new headings are already inserted (pass 2) or need insertion (pass 1)
    ref_p = toc_paragraphs[-1]
    existing_anchors = {
        h.get(qn("w:anchor"))
        for p in toc_paragraphs
        for h in p.findall(f".//{{{W_NS}}}hyperlink")
    }
    if new_headings and new_headings[0][2] not in existing_anchors:
        # Remove fldChar end from current last entry only if needed — ref_p stays last, so keep fldChar end on ref_p
        ref_idx = list(body).index(ref_p)
        for offset, (lvl, title, anchor) in enumerate(new_headings):
            p_num = page_map.get(title, 99) if page_map else 99
            entry = _make_toc_entry_p(lvl, title, anchor, p_num, is_last=False)
            body.insert(ref_idx + offset, entry)

    # Re-scan TOC paragraphs and update every page number when page_map is supplied
    children_now = list(body)
    toc_now = children_now[toc_start : children_now.index(ref_p) + 1]
    for p in toc_now:
        hl = p.find(f".//{{{W_NS}}}hyperlink")
        if hl is None:
            continue
        title_txt = "".join(t.text or "" for t in hl.findall(f".//{{{W_NS}}}t")).strip()
        existing_titles.append(title_txt)
        if page_map is not None and title_txt in page_map:
            for r in p.findall(f"./{{{W_NS}}}r"):
                if r.find(f"./{{{W_NS}}}tab") is not None:
                    t_el = r.find(f"./{{{W_NS}}}t")
                    if t_el is not None:
                        t_el.text = str(page_map[title_txt])
    return existing_titles


def convert_docx_to_pdf(docx_path: Path, pdf_path: Path) -> str:
    """Convert DOCX to PDF using LibreOffice headless (or Microsoft Word fallback)."""
    soffice_candidates = [
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    soffice_bin = next((c for c in soffice_candidates if c and Path(c).is_file()), None)
    if soffice_bin is not None:
        with tempfile.TemporaryDirectory() as tmp_profile:
            cmd = [
                soffice_bin,
                f"-env:UserInstallation=file://{tmp_profile}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(pdf_path.parent),
                str(docx_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"soffice PDF export failed: {proc.stderr}\n{proc.stdout}")
        expected_pdf = pdf_path.parent / f"{docx_path.stem}.pdf"
        if expected_pdf != pdf_path:
            expected_pdf.replace(pdf_path)
        if not pdf_path.is_file():
            raise RuntimeError(f"Expected PDF not produced by soffice: {pdf_path}")
        return f"soffice ({soffice_bin})"

    # Fallback: Microsoft Word AppleScript export
    word_app = Path("/Applications/Microsoft Word.app")
    if word_app.is_dir():
        script = f"""
        tell application "Microsoft Word"
            open POSIX file "{docx_path.resolve()}"
            set activeDoc to active document
            save as activeDoc file name POSIX file "{pdf_path.resolve()}" file format format PDF
            close activeDoc saving no
        end tell
        """
        proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and pdf_path.is_file():
            return "Microsoft Word (osascript)"
        raise RuntimeError(f"Microsoft Word export failed: {proc.stderr}")

    raise RuntimeError("Neither LibreOffice (soffice) nor Microsoft Word is available for PDF conversion")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_heading_pages_from_pdf(
    pdf_path: Path,
    toc_titles: list[str],
) -> tuple[dict[str, int], dict[str, Any]]:
    """Read PDF pages via pypdf and compute printed page numbers (physical_page - 1)."""
    reader = PdfReader(str(pdf_path))
    pages_text = [_normalize_ws(page.extract_text() or "") for page in reader.pages]

    page1 = pages_text[0] if len(pages_text) >= 1 else ""
    page2 = pages_text[1] if len(pages_text) >= 2 else ""
    page3 = pages_text[2] if len(pages_text) >= 3 else ""

    checks = {
        "total_pdf_pages": len(pages_text),
        "title_page_has_udc": TITLE_UDC in page1,
        "title_page_has_program": TITLE_PROGRAM_HEADER in page1 and TITLE_PROGRAM in page1,
        "title_page_has_student": all(s in page1 for s in TITLE_STUDENT_LINES),
        "title_page_has_supervisor": all(s in page1 for s in TITLE_SUPERVISOR_LINES),
        "title_page_has_academic_year": TITLE_ACADEMIC_YEAR in page1,
        "title_page_has_moscow": TITLE_CITY_YEAR in page1,
        "title_page_no_underscores": "_" not in page1,
        "abstract_on_page_2": "Аннотация" in page2 and "Ключевые слова:" in page2,
        "toc_starts_on_page_3": "Содержание" in page3,
    }

    # Find first physical page where main body Chapter 1 starts (strictly after TOC pages)
    body_start_phys = None
    for phys_idx in range(2, len(pages_text)):
        if (
            "1 Основные термины и определения" in pages_text[phys_idx]
            and "1. Семантический поиск" in pages_text[phys_idx]
        ):
            body_start_phys = phys_idx + 1
            break
    if body_start_phys is None:
        raise RuntimeError("Could not locate body Chapter 1 start in rendered PDF")

    checks["body_starts_on_pdf_page"] = body_start_phys
    checks["body_starts_on_printed_page"] = body_start_phys - 1

    page_map: dict[str, int] = {}
    search_cursor = body_start_phys - 1  # 0-based index
    for title in toc_titles:
        norm_title = _normalize_ws(title)
        found_phys: int | None = None
        for idx in range(search_cursor, len(pages_text)):
            if norm_title in pages_text[idx]:
                found_phys = idx + 1
                search_cursor = idx
                break
        if found_phys is None:
            for idx in range(body_start_phys - 1, len(pages_text)):
                if norm_title in pages_text[idx]:
                    found_phys = idx + 1
                    break
        if found_phys is None:
            raise RuntimeError(f"Heading not found in rendered PDF: {title!r}")
        page_map[title] = found_phys - 1  # printed page = physical page - 1

    return page_map, checks


def split_conclusion_and_abstract(ch8_text: str) -> tuple[str, str]:
    """Split docs/chapters/08_conclusion_and_abstract.md into Conclusion and Abstract."""
    marker = "# Аннотация"
    if marker not in ch8_text:
        raise ValueError("Missing '# Аннотация' heading in 08_conclusion_and_abstract.md")
    conc_part, abs_part = ch8_text.split(marker, 1)
    conc_clean = conc_part.rstrip().removesuffix("---").rstrip()
    return conc_clean, abs_part.strip()


def build_complete_thesis(
    template_path: Path = TEMPLATE_DOCX,
    chapters_dir: Path = DEFAULT_CHAPTERS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    export_pdf: bool = True,
    sync_root: bool | None = None,
) -> dict[str, Any]:
    """Assemble full thesis DOCX (and optionally two-pass PDF with verified TOC)."""
    verify_protected_root_files()

    ch6_md = (chapters_dir / "06_implementation.md").read_text(encoding="utf-8")
    ch7_md = (chapters_dir / "07_results.md").read_text(encoding="utf-8")
    ch8_md = (chapters_dir / "08_conclusion_and_abstract.md").read_text(encoding="utf-8")
    conclusion_md, abstract_md = split_conclusion_and_abstract(ch8_md)

    doc = Document(io.BytesIO(template_path.read_bytes()))
    body = doc.element.body

    _update_title_page(body)
    _update_abstract(body, abstract_md)

    # Locate Список литературы heading
    refs_heading_el = None
    for el in list(body):
        txt = "".join(t.text or "" for t in el.findall(f".//{{{W_NS}}}t")).strip()
        if txt == "Список литературы":
            pstyle = el.find(f".//{{{W_NS}}}pStyle")
            if pstyle is not None and pstyle.get(qn("w:val")) == "Heading1":
                refs_heading_el = el
                break
    if refs_heading_el is None:
        raise RuntimeError("Could not locate 'Список литературы' Heading1 in template DOCX")

    bm_counter = [201]
    all_new_elements: list[OxmlElement] = []
    all_new_headings: list[tuple[int, str, str]] = []
    for md_chunk in (ch6_md, ch7_md, conclusion_md):
        els, hds = parse_markdown_to_elements(doc, md_chunk, chapters_dir, bm_counter)
        all_new_elements.extend(els)
        all_new_headings.extend(hds)

    refs_idx = list(body).index(refs_heading_el)
    for offset, el in enumerate(all_new_elements):
        body.insert(refs_idx + offset, el)

    toc_titles = _update_toc_entries(body, all_new_headings, page_map=None)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_docx = output_dir / f"{OUTPUT_BASENAME}.docx"
    out_pdf = output_dir / f"{OUTPUT_BASENAME}.pdf"

    doc.save(str(out_docx))

    report: dict[str, Any] = {
        "docx_path": str(out_docx),
        "pdf_path": str(out_pdf) if export_pdf else None,
        "new_headings_count": len(all_new_headings),
        "toc_entries_count": len(toc_titles),
    }

    if export_pdf:
        converter = convert_docx_to_pdf(out_docx, out_pdf)
        page_map_pass1, checks_pass1 = extract_heading_pages_from_pdf(out_pdf, toc_titles)

        _update_toc_entries(body, all_new_headings, page_map=page_map_pass1)
        doc.save(str(out_docx))
        convert_docx_to_pdf(out_docx, out_pdf)
        page_map_pass2, checks_pass2 = extract_heading_pages_from_pdf(out_pdf, toc_titles)

        if page_map_pass2 != page_map_pass1:
            _update_toc_entries(body, all_new_headings, page_map=page_map_pass2)
            doc.save(str(out_docx))
            convert_docx_to_pdf(out_docx, out_pdf)
            page_map_pass3, checks_pass2 = extract_heading_pages_from_pdf(out_pdf, toc_titles)
            if page_map_pass3 != page_map_pass2:
                raise RuntimeError("TOC page numbers did not stabilize after pass 3")
            page_map_pass2 = page_map_pass3

        required_true = (
            "title_page_has_udc",
            "title_page_has_program",
            "title_page_has_student",
            "title_page_has_supervisor",
            "title_page_has_academic_year",
            "title_page_has_moscow",
            "title_page_no_underscores",
            "abstract_on_page_2",
            "toc_starts_on_page_3",
        )
        failed_checks = [k for k in required_true if not checks_pass2.get(k)]
        if failed_checks:
            raise RuntimeError(f"Layout invariant failed: {failed_checks} ({checks_pass2})")

        report["converter"] = converter
        report["layout_checks"] = checks_pass2
        report["toc_page_map"] = page_map_pass2
        report["docx_bytes"] = out_docx.stat().st_size
        report["pdf_bytes"] = out_pdf.stat().st_size

    should_sync_root = (
        output_dir.resolve() == DEFAULT_OUTPUT_DIR.resolve() if sync_root is None else sync_root
    )
    if should_sync_root:
        root_docx = PROJECT_ROOT / f"{ROOT_BASENAME}.docx"
        shutil.copy2(out_docx, root_docx)
        report["root_docx_path"] = str(root_docx)
        if export_pdf:
            root_pdf = PROJECT_ROOT / f"{ROOT_BASENAME}.pdf"
            shutil.copy2(out_pdf, root_pdf)
            report["root_pdf_path"] = str(root_pdf)

    verify_protected_root_files()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build complete thesis DOCX and PDF from template and Markdown chapters."
    )
    parser.add_argument("--template", type=Path, default=TEMPLATE_DOCX)
    parser.add_argument("--chapters-dir", type=Path, default=DEFAULT_CHAPTERS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-pdf", action="store_true", help="Skip PDF export and TOC page sync.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_complete_thesis(
        template_path=args.template,
        chapters_dir=args.chapters_dir,
        output_dir=args.output_dir,
        export_pdf=not args.no_pdf,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
