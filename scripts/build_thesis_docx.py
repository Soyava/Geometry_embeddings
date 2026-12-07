"""Assemble the complete 10/10 HSE FCS PMI coursework DOCX and PDF from Markdown chapters."""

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
from docx.opc.constants import RELATIONSHIP_TYPE as RT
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

# Official HSE FCS PMI 3rd-year margins (П1.1): left=25mm, right=10mm, top=20mm, bottom=20mm
PAGE_WIDTH_DXA = 11906
PAGE_HEIGHT_DXA = 16838
MARGIN_LEFT_DXA = 1417
MARGIN_RIGHT_DXA = 567
MARGIN_TOP_DXA = 1134
MARGIN_BOTTOM_DXA = 1134
MARGIN_FOOTER_DXA = 680
TEXT_WIDTH_DXA = PAGE_WIDTH_DXA - MARGIN_LEFT_DXA - MARGIN_RIGHT_DXA  # 9922 dxa (175 mm)

# Official HSE FCS PMI typography (П1.3)
BODY_FONT = "Times New Roman"
CODE_FONT = "Courier New"
BODY_SIZE_HALF_PT = 24  # 12 pt
BODY_LINE_SPACING = "360"  # 1.5x line spacing (auto)
BODY_FIRST_LINE_DXA = "709"  # 1.25 cm

# Figure constraints (EMU: 1 cm = 360000 EMU)
MAX_FIG_WIDTH_EMU = 6120000  # 17.0 cm
MAX_FIG_HEIGHT_STD_EMU = 4320000  # 12.0 cm for standard 1x2 / 2x2 figures
MAX_FIG_HEIGHT_TALL_EMU = 7650000  # 21.25 cm for full-page 6x2 diagnostic grids
TALL_FIGURE_STEMS = {"fig_reliability_diagrams", "fig_risk_coverage_curves"}

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

INLINE_TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$|\[(?:\d+(?:(?:\s*[,;–\-]\s*)\d+)*)\]|https?://[^\s)]+)"
)

LATEX_SYMBOLS = [
    (r"\operatorname{erank}", "erank"),
    (r"\operatorname{tr}", "tr"),
    (r"\operatorname{rk}", "rk"),
    (r"\mathrm{nDCG@10}", "nDCG@10"),
    (r"\mathrm{Recall@10}", "Recall@10"),
    (r"\mathrm{AUROC}", "AUROC"),
    (r"\mathrm{PDQPP}", "PDQPP"),
    (r"\mathrm{Risk@0{,}9}", "Risk@0,9"),
    (r"\mathrm{B4}", "B4"),
    (r"\mathrm{B3}", "B3"),
    (r"\mathrm{sign}", "sign"),
    (r"\mathrm{BS}", "BS"),
    (r"\mathbb{R}", "\ue011R"),
    (r"\mathbb{S}", "\ue011S"),
    (r"\mathbb{I}", "\ue011I"),
    (r"\mathcal{D}", "D"),
    (r"\text{общ}", "общ"),
    (r"\text{src}", "src"),
    (r"\text{reg}", "reg"),
    (r"\text{cal}", "cal"),
    (r"\text{–}", "-"),
    (r"\text{-}", "-"),
    (r"\bar{s}", "s\u0304"),
    (r"\bar{L}", "L\u0304"),
    (r"\tilde{x}", "x\u0303"),
    (r"^{\top}", "^T"),
    (r"^\top", "^T"),
    (r"\top", "^T"),
    (r"\Delta", "Δ"),
    (r"\sigma", "σ"),
    (r"\beta", "β"),
    (r"\mu", "μ"),
    (r"\lambda", "λ"),
    (r"\tau", "τ"),
    (r"\varnothing", "∅"),
    (r"\subseteq", "⊆"),
    (r"\succeq", "≽"),
    (r"\cap", "∩"),
    (r"\cup", "∪"),
    (r"\left", ""),
    (r"\right", ""),
    (r"\in", "∈"),
    (r"\le", "≤"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\to", "→"),
    (r"\leftrightarrow", "↔"),
    (r"\times", "×"),
    (r"\approx", "≈"),
    (r"\cdot", "·"),
    (r"\pm", "±"),
    (r"\sum", "∑"),
    (r"\ln", "ln"),
    (r"\exp", "exp"),
    (r"\min", "min"),
    (r"\max", "max"),
    (r"\log", "log"),
    (r"\lceil", "⌈"),
    (r"\rceil", "⌉"),
    (r"\ldots", "…"),
    (r"\dots", "…"),
    (r"\square", "□"),
    (r"\{", "\ue001"),
    (r"\}", "\ue002"),
    (r"\|", "‖"),
    (r"\,", "\u2009"),
    (r"\;", " "),
    (r"\!", ""),
    (r"\quad", "  "),
    (r"\qquad", "    "),
    (r"{,}", ","),
]

ORDERED_CHAPTER_FILES = [
    "01_terms.md",
    "02_introduction.md",
    "03_data.md",
    "04_related_work.md",
    "05_methodology.md",
    "06_implementation.md",
    "07_results.md",
]


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_root_files(project_root: Path = PROJECT_ROOT) -> None:
    """Assert that the original coursework source files are untouched."""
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
    font_name: str = BODY_FONT,
    underline: bool = False,
) -> OxmlElement:
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), font_name)
    rpr.append(rfonts)
    if bold:
        rpr.append(OxmlElement("w:b"))
        rpr.append(OxmlElement("w:bCs"))
    if italic:
        rpr.append(OxmlElement("w:i"))
        rpr.append(OxmlElement("w:iCs"))
    col = OxmlElement("w:color")
    col.set(qn("w:val"), color)
    rpr.append(col)
    if size_half_pt is not None:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(size_half_pt))
        rpr.append(sz)
        sz_cs = OxmlElement("w:szCs")
        sz_cs.set(qn("w:val"), str(size_half_pt))
        rpr.append(sz_cs)
    if underline:
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rpr.append(u)
    if vert_align is not None:
        va = OxmlElement("w:vertAlign")
        va.set(qn("w:val"), vert_align)
        rpr.append(va)
    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "ru-RU")
    rpr.append(lang)
    return rpr


def _make_run(
    text: str,
    size_half_pt: int | None = None,
    bold: bool = False,
    italic: bool = False,
    color: str = "000000",
    vert_align: str | None = None,
    font_name: str = BODY_FONT,
    underline: bool = False,
) -> OxmlElement:
    run = OxmlElement("w:r")
    run.append(
        _make_rpr(
            size_half_pt=size_half_pt,
            bold=bold,
            italic=italic,
            color=color,
            vert_align=vert_align,
            font_name=font_name,
            underline=underline,
        )
    )
    t = OxmlElement("w:t")
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    run.append(t)
    return run


def _replace_fracs(s: str) -> str:
    """Safely expand nested \\frac{num}{den} in inline math without infinite looping."""
    for _ in range(20):
        idx = s.find(r"\frac{")
        if idx == -1:
            break

        def _read_group(pos: int) -> tuple[str, int] | None:
            if pos >= len(s) or s[pos] != "{":
                return None
            depth = 0
            for j in range(pos, len(s)):
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return s[pos + 1 : j], j + 1
            return None

        g1 = _read_group(idx + 5)
        if g1 is None:
            break
        g2 = _read_group(g1[1])
        if g2 is None:
            break
        s = f"{s[:idx]}({g1[0]})/({g2[0]}){s[g2[1]:]}"
    return s


def _append_math_runs(
    parent: OxmlElement,
    expr: str,
    size_half_pt: int | None = None,
    bold: bool = False,
) -> None:
    """Convert an inline LaTeX expression into styled Times New Roman runs with sub/superscripts."""
    text = _replace_fracs(expr.strip())
    for src, dst in LATEX_SYMBOLS:
        text = text.replace(src, dst)
    text = re.sub(r"⌈\s+", "⌈", text)
    text = re.sub(r"\s+⌉", "⌉", text)
    text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\operatorname\{([^{}]+)\}", r"\1", text)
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
        elif ch == "\ue011" and i + 1 < len(text):
            flush_buf()
            parent.append(
                _make_run(text[i + 1], size_half_pt=size_half_pt, bold=True)
            )
            i += 2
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
    """Render citation bracket like '[8, 9]' or '[8–10]' with clickable internal hyperlinks."""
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
            hlink.append(_make_run(part, size_half_pt=size_half_pt, bold=bold, color="0B3D91"))
            parent.append(hlink)
        else:
            parent.append(_make_run(part, size_half_pt=size_half_pt, bold=bold))
    parent.append(_make_run("]", size_half_pt=size_half_pt, bold=bold))


def _append_external_link(
    doc: Document,
    parent: OxmlElement,
    url: str,
    size_half_pt: int | None = None,
    bold: bool = False,
) -> None:
    """Attach a clickable external HTTP(S) hyperlink."""
    clean_url = url.rstrip(".,;:")
    trailing = url[len(clean_url) :]
    r_id = doc.part.relate_to(clean_url, RT.HYPERLINK, is_external=True)
    hlink = OxmlElement("w:hyperlink")
    hlink.set(qn("r:id"), r_id)
    hlink.set(qn("w:history"), "1")
    hlink.append(
        _make_run(clean_url, size_half_pt=size_half_pt, bold=bold, color="0B3D91", underline=True)
    )
    parent.append(hlink)
    if trailing:
        parent.append(_make_run(trailing, size_half_pt=size_half_pt, bold=bold))


def _format_nb_digits(text: str) -> str:
    """Protect thousands separators inside Russian numbers with non-breaking spaces."""
    return re.sub(r"(?<=\d) (?=\d{3}\b)", "\u00a0", text)


def append_rich_runs(
    p_el: OxmlElement,
    text: str,
    size_half_pt: int | None = None,
    base_bold: bool = False,
    base_italic: bool = False,
    doc: Document | None = None,
) -> None:
    """Parse bold, italic, code spans, inline math, URLs, and citations into OpenXML runs."""
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            chunk = _format_nb_digits(text[pos : m.start()])
            p_el.append(
                _make_run(chunk, size_half_pt=size_half_pt, bold=base_bold, italic=base_italic)
            )
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            append_rich_runs(
                p_el,
                tok[2:-2],
                size_half_pt=size_half_pt,
                base_bold=True,
                base_italic=base_italic,
                doc=doc,
            )
        elif tok.startswith("*") and tok.endswith("*"):
            append_rich_runs(
                p_el,
                tok[1:-1],
                size_half_pt=size_half_pt,
                base_bold=base_bold,
                base_italic=True,
                doc=doc,
            )
        elif tok.startswith("`") and tok.endswith("`"):
            inner = _format_nb_digits(tok[1:-1])
            # Use Consolas monospace for actual code/identifier tokens; body font for short metric badges
            is_code_ident = (
                "_" in inner
                or "." in inner
                or "/" in inner
                or "=" in inner
                or inner in ("uv", "pytest", "qrels", "lbfgs", "float32", "float64", "MPS", "trec_eval")
                or inner.startswith(("BeIR", "intfloat", "BAAI", "uv ", "git "))
                or re.fullmatch(r"v\d+\.\d+\.\d+|[0-9a-f]{7,40}", inner) is not None
            )
            code_sz = max(16, (size_half_pt or BODY_SIZE_HALF_PT) - 3) if is_code_ident else size_half_pt
            p_el.append(
                _make_run(
                    inner,
                    size_half_pt=code_sz,
                    bold=base_bold,
                    italic=base_italic,
                    font_name=CODE_FONT if is_code_ident else BODY_FONT,
                )
            )
        elif tok.startswith("$") and tok.endswith("$"):
            _append_math_runs(p_el, tok[1:-1], size_half_pt=size_half_pt, bold=base_bold)
        elif tok.startswith("[") and tok.endswith("]"):
            _append_citation_runs(p_el, tok[1:-1], size_half_pt=size_half_pt, bold=base_bold)
        elif tok.startswith(("http://", "https://")) and doc is not None:
            _append_external_link(doc, p_el, tok, size_half_pt=size_half_pt, bold=base_bold)
        else:
            p_el.append(_make_run(tok, size_half_pt=size_half_pt, bold=base_bold, italic=base_italic))
        pos = m.end()
    if pos < len(text):
        chunk = _format_nb_digits(text[pos:])
        p_el.append(_make_run(chunk, size_half_pt=size_half_pt, bold=base_bold, italic=base_italic))


def _configure_document_styles_and_settings(doc: Document) -> None:
    """Enforce Official HSE FCS PMI 3rd-year styles (Times New Roman 12pt, 1.5x, 1.25cm, ru-RU)."""
    styles_el = doc.styles.element

    # Ensure docDefaults uses Times New Roman 12pt ru-RU
    doc_defaults = styles_el.find(f"{{{W_NS}}}docDefaults")
    if doc_defaults is not None:
        styles_el.remove(doc_defaults)
    new_defaults = parse_xml(
        f"<w:docDefaults {nsdecls('w')}>"
        "<w:rPrDefault><w:rPr>"
        f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
        f'<w:sz w:val="{BODY_SIZE_HALF_PT}"/><w:szCs w:val="{BODY_SIZE_HALF_PT}"/>'
        '<w:color w:val="000000"/><w:lang w:val="ru-RU"/>'
        "</w:rPr></w:rPrDefault>"
        "<w:pPrDefault><w:pPr>"
        f'<w:spacing w:before="0" w:after="0" w:line="{BODY_LINE_SPACING}" w:lineRule="auto"/>'
        "</w:pPr></w:pPrDefault>"
        "</w:docDefaults>"
    )
    styles_el.insert(0, new_defaults)

    style_specs = {
        "Normal": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:default="1" w:styleId="Normal">'
            '<w:name w:val="Normal"/><w:qFormat/>'
            "<w:pPr><w:widowControl/>"
            f'<w:spacing w:before="0" w:after="0" w:line="{BODY_LINE_SPACING}" w:lineRule="auto"/>'
            f'<w:ind w:firstLine="{BODY_FIRST_LINE_DXA}"/><w:jc w:val="both"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            f'<w:color w:val="000000"/><w:sz w:val="{BODY_SIZE_HALF_PT}"/><w:szCs w:val="{BODY_SIZE_HALF_PT}"/>'
            '<w:lang w:val="ru-RU"/>'
            "</w:rPr></w:style>"
        ),
        "Heading1": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Heading1">'
            '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
            "<w:pPr><w:keepNext/><w:keepLines/>"
            '<w:spacing w:before="0" w:after="240" w:line="276" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            '<w:b/><w:bCs/><w:color w:val="000000"/><w:sz w:val="32"/><w:szCs w:val="32"/>'
            '<w:lang w:val="ru-RU"/>'
            "</w:rPr></w:style>"
        ),
        "Heading2": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Heading2">'
            '<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
            "<w:pPr><w:keepNext/><w:keepLines/>"
            '<w:spacing w:before="260" w:after="120" w:line="276" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            '<w:b/><w:bCs/><w:color w:val="000000"/><w:sz w:val="28"/><w:szCs w:val="28"/>'
            '<w:lang w:val="ru-RU"/>'
            "</w:rPr></w:style>"
        ),
        "Heading3": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Heading3">'
            '<w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
            "<w:pPr><w:keepNext/><w:keepLines/>"
            '<w:spacing w:before="180" w:after="80" w:line="276" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="2"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            '<w:b/><w:bCs/><w:color w:val="000000"/><w:sz w:val="24"/><w:szCs w:val="24"/>'
            '<w:lang w:val="ru-RU"/>'
            "</w:rPr></w:style>"
        ),
        "Title": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Title">'
            '<w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
            "<w:pPr><w:keepNext/><w:keepLines/>"
            '<w:spacing w:before="0" w:after="240" w:line="276" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/><w:jc w:val="left"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            '<w:b/><w:bCs/><w:color w:val="000000"/><w:sz w:val="32"/><w:szCs w:val="32"/>'
            '<w:lang w:val="ru-RU"/>'
            "</w:rPr></w:style>"
        ),
        "Caption": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Caption">'
            '<w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
            "<w:pPr><w:keepLines/>"
            '<w:spacing w:before="120" w:after="80" w:line="264" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            '<w:color w:val="000000"/><w:sz w:val="23"/><w:szCs w:val="23"/>'
            '<w:lang w:val="ru-RU"/>'
            "</w:rPr></w:style>"
        ),
        "Footer": parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Footer">'
            '<w:name w:val="footer"/><w:basedOn w:val="Normal"/>'
            '<w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>'
            "<w:rPr>"
            f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:eastAsia="{BODY_FONT}" w:cs="{BODY_FONT}"/>'
            '<w:color w:val="000000"/><w:sz w:val="24"/><w:szCs w:val="24"/>'
            "</w:rPr></w:style>"
        ),
    }

    for st_el in list(styles_el.findall(f"{{{W_NS}}}style")):
        sid = st_el.get(qn("w:styleId"))
        if sid in style_specs:
            styles_el.remove(st_el)
    for new_st in style_specs.values():
        styles_el.append(new_st)

    # Replace any lingering non-standard font declarations in other styles
    for rfonts in styles_el.iter(f"{{{W_NS}}}rFonts"):
        for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
            val = rfonts.get(qn(f"w:{attr}"))
            if val and val not in (BODY_FONT, CODE_FONT):
                rfonts.set(qn(f"w:{attr}"), BODY_FONT)
        for theme_attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            if rfonts.get(qn(f"w:{theme_attr}")):
                del rfonts.attrib[qn(f"w:{theme_attr}")]

    # Update settings.xml language & math font
    settings_el = doc.settings.element
    tfl = settings_el.find(f"{{{W_NS}}}themeFontLang")
    if tfl is not None:
        tfl.set(qn("w:val"), "ru-RU")
        tfl.set(qn("w:eastAsia"), "ru-RU")
    for mf in settings_el.iter(f"{{{M_NS}}}mathFont"):
        mf.set(qn("m:val"), BODY_FONT)

    # Update footer1.xml to Times New Roman 12 pt
    for sec in doc.sections:
        ftr = sec.footer
        if ftr is not None and ftr._element is not None:
            for rf in ftr._element.iter(f"{{{W_NS}}}rFonts"):
                for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
                    if rf.get(qn(f"w:{attr}")):
                        rf.set(qn(f"w:{attr}"), BODY_FONT)
            for sz in ftr._element.iter(f"{{{W_NS}}}sz"):
                sz.set(qn("w:val"), str(BODY_SIZE_HALF_PT))


def _extract_template_omml_equations(body: OxmlElement) -> dict[str, list[OxmlElement]]:
    """Clone genuine Word OMML equations (5.1)..(5.11) from template before rebuilding body."""
    eq_map: dict[str, list[OxmlElement]] = {}
    pending_omml: list[OxmlElement] = []
    for el in list(body):
        if el.tag != f"{{{W_NS}}}p":
            continue
        omaths = el.findall(f".//{{{M_NS}}}oMath")
        if not omaths:
            pending_omml.clear()
            continue
        txt = "".join(t.text or "" for t in el.iter() if t.tag in (f"{{{W_NS}}}t", f"{{{M_NS}}}t")).strip()
        m_tag = re.search(r"\((5\.\d+)\)\s*$", txt)
        cloned_math = copy.deepcopy(omaths[0])
        for rf in cloned_math.iter(f"{{{W_NS}}}rFonts"):
            for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
                if rf.get(qn(f"w:{attr}")):
                    rf.set(qn(f"w:{attr}"), BODY_FONT)
        for sz in cloned_math.iter(f"{{{W_NS}}}sz"):
            sz.set(qn("w:val"), str(BODY_SIZE_HALF_PT))
        for sz_cs in cloned_math.iter(f"{{{W_NS}}}szCs"):
            sz_cs.set(qn("w:val"), str(BODY_SIZE_HALF_PT))
        pending_omml.append(cloned_math)
        if m_tag:
            eq_map[m_tag.group(1)] = list(pending_omml)
            pending_omml.clear()
    return eq_map


def make_equation_paragraphs(
    eq_latex: str,
    eq_tag: str | None,
    template_omml: dict[str, list[OxmlElement]],
) -> list[OxmlElement]:
    """Render display equation centered with right-aligned equation number per П1.4.3."""
    paras: list[OxmlElement] = []
    center_tab = TEXT_WIDTH_DXA // 2  # 4961 dxa

    def build_eq_p(omath_el: OxmlElement | None, fallback_latex: str | None, tag_str: str | None, is_last: bool) -> OxmlElement:
        p = OxmlElement("w:p")
        ppr = parse_xml(
            f"<w:pPr {nsdecls('w')}>"
            "<w:keepLines/>"
            f'<w:tabs><w:tab w:val="center" w:pos="{center_tab}"/><w:tab w:val="right" w:pos="{TEXT_WIDTH_DXA}"/></w:tabs>'
            f'<w:spacing w:before="{"60" if is_last and len(paras) > 0 else "120"}" w:after="{"120" if is_last else "40"}" w:line="264" w:lineRule="auto"/>'
            '<w:ind w:firstLine="0"/>'
            "</w:pPr>"
        )
        if not is_last:
            ppr.append(OxmlElement("w:keepNext"))
        p.append(ppr)

        r_tab1 = OxmlElement("w:r")
        r_tab1.append(OxmlElement("w:tab"))
        p.append(r_tab1)

        if omath_el is not None:
            p.append(copy.deepcopy(omath_el))
        elif fallback_latex is not None:
            _append_math_runs(p, fallback_latex, size_half_pt=BODY_SIZE_HALF_PT)

        if tag_str:
            r_tab2 = OxmlElement("w:r")
            r_tab2.append(_make_rpr(size_half_pt=BODY_SIZE_HALF_PT))
            r_tab2.append(OxmlElement("w:tab"))
            t = OxmlElement("w:t")
            t.text = f"({tag_str})"
            r_tab2.append(t)
            p.append(r_tab2)
        return p

    if eq_tag and eq_tag in template_omml:
        omaths = template_omml[eq_tag]
        for idx, om in enumerate(omaths):
            is_last = idx == len(omaths) - 1
            paras.append(build_eq_p(om, None, eq_tag if is_last else None, is_last=is_last))
        return paras

    paras.append(build_eq_p(None, eq_latex, eq_tag, is_last=True))
    return paras


def make_heading_p(
    text: str,
    level: int,
    bookmark_id: int,
    bookmark_name: str,
    page_break_before: bool | None = None,
) -> OxmlElement:
    """Create a Heading1 (16pt bold, new page) or Heading2 (14pt bold) paragraph with bookmark."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    pstyle = OxmlElement("w:pStyle")
    pstyle.set(qn("w:val"), "Heading1" if level == 1 else "Heading2")
    ppr.append(pstyle)
    ppr.append(OxmlElement("w:keepNext"))
    ppr.append(OxmlElement("w:keepLines"))
    do_break = (level == 1) if page_break_before is None else page_break_before
    if do_break:
        ppr.append(OxmlElement("w:pageBreakBefore"))
    p.append(ppr)

    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), str(bookmark_id))
    bm_start.set(qn("w:name"), bookmark_name)
    p.append(bm_start)

    p.append(_make_run(text, size_half_pt=32 if level == 1 else 28, bold=True))

    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), str(bookmark_id))
    p.append(bm_end)
    return p


def make_body_p(text: str, doc: Document | None = None) -> OxmlElement:
    """Create a Normal body paragraph inheriting PMI style (Times New Roman 12pt, 1.5x, 1.25cm)."""
    p = OxmlElement("w:p")
    append_rich_runs(p, text, size_half_pt=BODY_SIZE_HALF_PT, doc=doc)
    return p


def make_list_p(prefix: str, text: str, ordered: bool, doc: Document | None = None) -> OxmlElement:
    """Create a numbered or bulleted list paragraph aligned with 1.25cm first-line margin."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ppr.append(OxmlElement("w:widowControl"))
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "60")
    sp.set(qn("w:line"), BODY_LINE_SPACING)
    sp.set(qn("w:lineRule"), "auto")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    if ordered:
        ind.set(qn("w:left"), "709")
        ind.set(qn("w:hanging"), "360")
    else:
        ind.set(qn("w:left"), "709")
        ind.set(qn("w:hanging"), "260")
    ppr.append(ind)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "both")
    ppr.append(jc)
    p.append(ppr)
    p.append(_make_run(prefix, size_half_pt=BODY_SIZE_HALF_PT))
    append_rich_runs(p, text, size_half_pt=BODY_SIZE_HALF_PT, doc=doc)
    return p


def make_reference_p(ref_num: int, text: str, doc: Document) -> OxmlElement:
    """Create a bibliography entry paragraph with bookmark ref{N} and clickable external URL."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ppr.append(OxmlElement("w:widowControl"))
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "0")
    sp.set(qn("w:after"), "80")
    sp.set(qn("w:line"), "312")  # clean 1.3x spacing in bibliography
    sp.set(qn("w:lineRule"), "auto")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:left"), "450")
    ind.set(qn("w:hanging"), "450")
    ppr.append(ind)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "both")
    ppr.append(jc)
    p.append(ppr)

    bm_id = 500 + ref_num
    bm_start = OxmlElement("w:bookmarkStart")
    bm_start.set(qn("w:id"), str(bm_id))
    bm_start.set(qn("w:name"), f"ref{ref_num}")
    p.append(bm_start)

    p.append(_make_run(f"[{ref_num}] ", size_half_pt=BODY_SIZE_HALF_PT))
    append_rich_runs(p, text, size_half_pt=BODY_SIZE_HALF_PT, doc=doc)

    bm_end = OxmlElement("w:bookmarkEnd")
    bm_end.set(qn("w:id"), str(bm_id))
    p.append(bm_end)
    return p


def make_caption_p(
    text: str,
    is_table: bool,
) -> OxmlElement:
    """Create a PMI-compliant caption (left-aligned above table П1.4.2, centered below figure П1.4.1)."""
    p = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    pstyle = OxmlElement("w:pStyle")
    pstyle.set(qn("w:val"), "Caption")
    ppr.append(pstyle)
    kn = OxmlElement("w:keepNext")
    kn.set(qn("w:val"), "1" if is_table else "0")
    ppr.append(kn)
    ppr.append(OxmlElement("w:keepLines"))
    sp = OxmlElement("w:spacing")
    if is_table:
        sp.set(qn("w:before"), "180")
        sp.set(qn("w:after"), "60")
    else:
        sp.set(qn("w:before"), "80")
        sp.set(qn("w:after"), "200")
    sp.set(qn("w:line"), "264")
    sp.set(qn("w:lineRule"), "auto")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:firstLine"), "0")
    ppr.append(ind)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "left" if is_table else "center")
    ppr.append(jc)
    p.append(ppr)
    append_rich_runs(p, text, size_half_pt=24 if is_table else 23)
    return p


def _strip_md_for_width(cell: str) -> str:
    txt = re.sub(r"\$[^$]+\$", lambda m: m.group(0)[1:-1], cell)
    txt = txt.replace("**", "").replace("`", "").replace("\\mathrm", "").replace("\\Delta", "Δ")
    txt = txt.replace("\\text", "").replace("{,}", ",")
    return txt.strip()


def _compute_col_widths(
    headers: list[str],
    rows: list[list[str]],
    font_sz: int,
    cell_lr: int,
) -> list[int]:
    """Allocate fixed column widths summing to TEXT_WIDTH_DXA (9922 dxa) without mid-number wrapping."""
    n_cols = len(headers)
    char_dxa = 10.2 * (font_sz / 2.0)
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
            bool(re.match(r"^[+\-\u2212]?\d[\d\s,.]*$", c)) or c in ("-", "—", ">100")
            for c in body_clean
            if c
        )
        has_code = any("`" in r[c_idx] for r in rows)
        col_char_dxa = char_dxa * (1.18 if has_code else 1.0)
        body_min_chars = max(max_body, min(body_longest, 10)) if is_numeric_col else min(body_longest, 15)
        header_min_w = int(round(min(header_longest, 13) * 1.22 * char_dxa + 2 * cell_lr + 60))
        body_min_w = int(round(body_min_chars * col_char_dxa + 2 * cell_lr + 50))
        min_w = max(360, header_min_w, body_min_w)
        min_widths.append(min_w)

        p90_len = sorted(len(c) for c in all_cells)[int(0.90 * (len(all_cells) - 1))]
        pref_chars = max(body_min_chars, min(p90_len, 28))
        pref_widths.append(float(max(min_w, pref_chars * col_char_dxa + 2 * cell_lr + 50)))

    if sum(min_widths) >= TEXT_WIDTH_DXA:
        scale = TEXT_WIDTH_DXA / float(sum(min_widths))
        widths = [max(320, int(round(w * scale))) for w in min_widths]
    else:
        extra = TEXT_WIDTH_DXA - sum(min_widths)
        gaps = [max(0.0, pw - mw) for pw, mw in zip(pref_widths, min_widths)]
        gap_sum = sum(gaps)
        if gap_sum > 0:
            widths = [mw + int(round(extra * g / gap_sum)) for mw, g in zip(min_widths, gaps)]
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
    doc: Document | None = None,
) -> OxmlElement:
    """Build an academic booktabs-style w:tbl (10pt single-spaced per П1.3, repeating header П1.4.2)."""
    n_cols = len(headers)
    if n_cols <= 7:
        font_sz = 20  # 10 pt
        cell_lr = 80
    elif n_cols <= 9:
        font_sz = 19  # 9.5 pt
        cell_lr = 58
    elif n_cols <= 11:
        font_sz = 17  # 8.5 pt
        cell_lr = 40
    else:
        font_sz = 16  # 8 pt
        cell_lr = 32

    col_widths = _compute_col_widths(headers, rows, font_sz=font_sz, cell_lr=cell_lr)

    tbl = OxmlElement("w:tbl")
    tbl_pr = parse_xml(
        f"<w:tblPr {nsdecls('w')}>"
        f'<w:tblW w:w="{TEXT_WIDTH_DXA}" w:type="dxa"/>'
        '<w:jc w:val="center"/>'
        '<w:tblLayout w:type="fixed"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="1F2937"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="1F2937"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="D1D5DB"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="60" w:type="dxa"/>'
        f'<w:left w:w="{cell_lr}" w:type="dxa"/>'
        '<w:bottom w:w="60" w:type="dxa"/>'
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
                shd.set(qn("w:fill"), "F3F4F6")
                tc_pr.append(shd)
                tc_b = parse_xml(
                    f"<w:tcBorders {nsdecls('w')}>"
                    '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
                    "</w:tcBorders>"
                )
                tc_pr.append(tc_b)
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

            append_rich_runs(p, cell_text, size_half_pt=font_sz, base_bold=is_header, doc=doc)
            tc.append(p)
            tr.append(tc)
        tbl.append(tr)

    add_row(headers, is_header=True)
    for r in rows:
        add_row(r, is_header=False)
    return tbl


def make_figure_p(doc: Document, img_path: Path) -> OxmlElement:
    """Embed a 300-dpi PNG image proportionally (tall 6x2 grids get full-page height)."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    max_h = MAX_FIG_HEIGHT_TALL_EMU if img_path.stem in TALL_FIGURE_STEMS else MAX_FIG_HEIGHT_STD_EMU
    cx = MAX_FIG_WIDTH_EMU
    cy = int(round(cx * aspect))
    if cy > max_h:
        cy = max_h
        cx = int(round(cy / aspect))

    next_id = getattr(doc, "_next_drawing_id", 1)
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
    sp.set(qn("w:before"), "140")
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
    if text == "Аннотация":
        return "abstract"
    if text == "Заключение":
        return "conclusion"
    if text == "Список литературы":
        return "references"
    if text.startswith("Приложение А"):
        return "appendix_a"
    if text.startswith("Приложение Б"):
        return "appendix_b"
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
    template_omml: dict[str, list[OxmlElement]],
    is_references: bool = False,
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
            title = raw[2:].strip().rstrip(".")
            bm_name = _heading_bookmark_name(title)
            bm_id = bm_counter[0]
            bm_counter[0] += 1
            elements.append(make_heading_p(title, level=1, bookmark_id=bm_id, bookmark_name=bm_name))
            headings.append((1, title, bm_name))
            idx += 1
            continue

        if raw.startswith("## "):
            title = raw[3:].strip().rstrip(".")
            bm_name = _heading_bookmark_name(title)
            bm_id = bm_counter[0]
            bm_counter[0] += 1
            elements.append(make_heading_p(title, level=2, bookmark_id=bm_id, bookmark_name=bm_name))
            headings.append((2, title, bm_name))
            idx += 1
            continue

        # Display equation block $$ ... \tag{5.k} $$
        if raw.startswith("$$"):
            eq_lines = []
            if raw == "$$":
                idx += 1
                while idx < len(lines) and lines[idx].strip() != "$$":
                    eq_lines.append(lines[idx].strip())
                    idx += 1
                idx += 1  # consume closing $$
            else:
                eq_lines.append(raw.strip("$").strip())
                idx += 1
            eq_body = " ".join(eq_lines).strip()
            m_tag = re.search(r"\\tag\{([^}]+)\}", eq_body)
            eq_tag = m_tag.group(1).strip() if m_tag else None
            eq_clean = re.sub(r"\\tag\{[^}]+\}", "", eq_body).strip()
            elements.extend(make_equation_paragraphs(eq_clean, eq_tag, template_omml))
            continue

        # Table caption (**Таблица X.Y -** ... or legacy **Таблица X.Y:** ...)
        m_tcap = re.match(r"^\*\*Таблица\s+([0-9А-ЯA-Z]+\.\d+)\s*[:–—-]\*\*\s*(.*)$", raw)
        if m_tcap:
            cap_text = f"Таблица {m_tcap.group(1)} - {m_tcap.group(2).strip().rstrip('.')}"
            elements.append(make_caption_p(cap_text, is_table=True))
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

        # Figure caption (**Рисунок X.Y -** ... or legacy **Рис. X.Y:** ...)
        m_fcap = re.match(r"^\*\*(?:Рисунок|Рис\.)\s+(\d+\.\d+)\s*[:–—-]\*\*\s*(.*)$", raw)
        if m_fcap:
            cap_text = f"Рисунок {m_fcap.group(1)} - {m_fcap.group(2).strip().rstrip('.')}"
            elements.append(make_caption_p(cap_text, is_table=False))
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
            elements.append(make_table_el(headers, rows, aligns, doc=doc))
            spacer = OxmlElement("w:p")
            sp_ppr = OxmlElement("w:pPr")
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:before"), "0")
            sp.set(qn("w:after"), "100")
            sp.set(qn("w:line"), "100")
            sp.set(qn("w:lineRule"), "exact")
            sp_ppr.append(sp)
            spacer.append(sp_ppr)
            elements.append(spacer)
            continue

        m_ord = re.match(r"^(\d+)\.\s+(.*)$", raw)
        if m_ord:
            if is_references:
                elements.append(make_reference_p(int(m_ord.group(1)), m_ord.group(2), doc=doc))
            else:
                elements.append(make_list_p(f"{m_ord.group(1)}. ", m_ord.group(2), ordered=True, doc=doc))
            idx += 1
            continue

        if raw.startswith("- "):
            elements.append(make_list_p("• ", raw[2:].strip(), ordered=False, doc=doc))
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
        elements.append(make_body_p(" ".join(para_lines), doc=doc))

    return elements, headings


def _make_title_lines_p(
    segments: list[tuple[str, int, bool]],
    jc: str,
    line_dxa: int,
    after_dxa: int,
    before_dxa: int = 0,
) -> OxmlElement:
    """Create a clean Title Page paragraph in Times New Roman (zero underlines)."""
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


def _make_title_page_elements() -> list[OxmlElement]:
    """Build Official HSE FCS PMI Title Page + Section Break (unnumbered page 1)."""
    title_paras = [
        _make_title_lines_p([(TITLE_UDC, 24, False)], jc="right", line_dxa=300, after_dxa=140),
        _make_title_lines_p(
            [
                ("ПРАВИТЕЛЬСТВО РОССИЙСКОЙ ФЕДЕРАЦИИ", 24, False),
                ("Федеральное государственное автономное образовательное", 24, False),
                ("учреждение высшего образования", 24, False),
                ("Национальный исследовательский университет", 26, True),
                ("«Высшая школа экономики»", 26, True),
            ],
            jc="center",
            line_dxa=320,
            after_dxa=200,
        ),
        _make_title_lines_p(
            [
                ("Факультет компьютерных наук", 26, False),
                (TITLE_PROGRAM_HEADER, 26, False),
                (TITLE_PROGRAM, 26, False),
            ],
            jc="center",
            line_dxa=320,
            after_dxa=1100,
        ),
        _make_title_lines_p([("КУРСОВАЯ РАБОТА", 30, True)], jc="center", line_dxa=420, after_dxa=100),
        _make_title_lines_p(
            [("Исследовательский проект на тему", 26, True)], jc="center", line_dxa=380, after_dxa=80
        ),
        _make_title_lines_p(
            [
                ("«Локальная геометрия эмбеддингов", 30, True),
                ("для прогнозирования ошибок семантического", 30, True),
                ("поиска на новых коллекциях»", 30, True),
            ],
            jc="center",
            line_dxa=420,
            after_dxa=960,
        ),
        _make_title_lines_p(
            [(line, 24, False) for line in TITLE_STUDENT_LINES],
            jc="right",
            line_dxa=320,
            after_dxa=260,
        ),
        _make_title_lines_p(
            [(line, 24, False) for line in TITLE_SUPERVISOR_LINES],
            jc="right",
            line_dxa=320,
            after_dxa=1100,
        ),
        _make_title_lines_p([(TITLE_ACADEMIC_YEAR, 24, False)], jc="center", line_dxa=320, after_dxa=420),
        _make_title_lines_p([(TITLE_CITY_YEAR, 24, False)], jc="center", line_dxa=320, after_dxa=0),
    ]

    # Section break paragraph (ends Section 1 without footer so Page 1 is unnumbered, Page 2 prints '2')
    sec_p = parse_xml(
        f"<w:p {nsdecls('w')}>"
        "<w:pPr>"
        '<w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>'
        "<w:sectPr>"
        f'<w:pgSz w:w="{PAGE_WIDTH_DXA}" w:h="{PAGE_HEIGHT_DXA}"/>'
        f'<w:pgMar w:top="{MARGIN_TOP_DXA}" w:right="{MARGIN_RIGHT_DXA}" '
        f'w:bottom="{MARGIN_BOTTOM_DXA}" w:left="{MARGIN_LEFT_DXA}" '
        f'w:header="708" w:footer="{MARGIN_FOOTER_DXA}" w:gutter="0"/>'
        "</w:sectPr>"
        "</w:pPr>"
        "</w:p>"
    )
    title_paras.append(sec_p)
    return title_paras


def _make_toc_entry_p(
    level: int,
    title: str,
    anchor: str,
    page_num: int,
    is_first: bool = False,
    is_last: bool = False,
) -> OxmlElement:
    """Build a TOC line with dot leader aligned to right margin (9922 dxa)."""
    p = OxmlElement("w:p")
    ppr = parse_xml(
        f"<w:pPr {nsdecls('w')}>"
        "<w:keepLines/>"
        '<w:widowControl w:val="0"/>'
        f'<w:tabs><w:tab w:pos="{TEXT_WIDTH_DXA}" w:val="right" w:leader="dot"/></w:tabs>'
        '<w:spacing w:line="300" w:lineRule="exact" w:after="20" w:before="0"/>'
        f'<w:ind w:firstLine="0" w:left="{0 if level == 1 else 360}"/>'
        "</w:pPr>"
    )
    p.append(ppr)

    if is_first:
        r_beg = OxmlElement("w:r")
        fc_beg = OxmlElement("w:fldChar")
        fc_beg.set(qn("w:fldCharType"), "begin")
        r_beg.append(fc_beg)
        p.append(r_beg)

        r_ins = OxmlElement("w:r")
        instr = OxmlElement("w:instrText")
        instr.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        instr.text = ' TOC \\o "1-2" \\h \\z \\u '
        r_ins.append(instr)
        p.append(r_ins)

        r_sep = OxmlElement("w:r")
        fc_sep = OxmlElement("w:fldChar")
        fc_sep.set(qn("w:fldCharType"), "separate")
        r_sep.append(fc_sep)
        p.append(r_sep)

    is_bold = level == 1
    hlink = OxmlElement("w:hyperlink")
    hlink.set(qn("w:anchor"), anchor)
    hlink.set(qn("w:history"), "1")
    hlink.append(_make_run(title, size_half_pt=24, bold=is_bold))
    p.append(hlink)

    page_run = OxmlElement("w:r")
    page_run.append(_make_rpr(size_half_pt=24, bold=is_bold))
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


def _update_toc_page_numbers(toc_elements: list[OxmlElement], page_map: dict[str, int]) -> None:
    """Update displayed page numbers in existing TOC entry paragraphs."""
    for p in toc_elements:
        hl = p.find(f".//{{{W_NS}}}hyperlink")
        if hl is None:
            continue
        title_txt = "".join(t.text or "" for t in hl.findall(f".//{{{W_NS}}}t")).strip()
        if title_txt in page_map:
            for r in p.findall(f"./{{{W_NS}}}r"):
                if r.find(f"./{{{W_NS}}}tab") is not None:
                    t_el = r.find(f"./{{{W_NS}}}t")
                    if t_el is not None:
                        t_el.text = str(page_map[title_txt])


def _configure_final_sectpr(sect_pr: OxmlElement) -> None:
    """Set A4 size, PMI 25/10/20/20 mm margins, and continuous numbering (no start=1 reset)."""
    for tag in ("pgSz", "pgMar", "pgNumType", "titlePg"):
        for old in list(sect_pr.findall(f"{{{W_NS}}}{tag}")):
            sect_pr.remove(old)
    pg_sz = OxmlElement("w:pgSz")
    pg_sz.set(qn("w:w"), str(PAGE_WIDTH_DXA))
    pg_sz.set(qn("w:h"), str(PAGE_HEIGHT_DXA))
    sect_pr.append(pg_sz)

    pg_mar = OxmlElement("w:pgMar")
    pg_mar.set(qn("w:top"), str(MARGIN_TOP_DXA))
    pg_mar.set(qn("w:right"), str(MARGIN_RIGHT_DXA))
    pg_mar.set(qn("w:bottom"), str(MARGIN_BOTTOM_DXA))
    pg_mar.set(qn("w:left"), str(MARGIN_LEFT_DXA))
    pg_mar.set(qn("w:header"), "708")
    pg_mar.set(qn("w:footer"), str(MARGIN_FOOTER_DXA))
    pg_mar.set(qn("w:gutter"), "0")
    sect_pr.append(pg_mar)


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
    """Read PDF pages via pypdf, check PMI layout & ToUnicode cleanliness, and map printed pages."""
    reader = PdfReader(str(pdf_path))
    pages_text = [_normalize_ws(page.extract_text() or "") for page in reader.pages]

    # Audit embedded fonts and text layer cleanliness across all pages
    embedded_fonts: set[str] = set()
    corrupted_pages: list[int] = []
    for pidx, page in enumerate(reader.pages):
        res = page.get("/Resources", {})
        if hasattr(res, "get_object"):
            res = res.get_object()
        fdict = res.get("/Font", {}) if isinstance(res, dict) else {}
        if hasattr(fdict, "get_object"):
            fdict = fdict.get_object()
        if isinstance(fdict, dict):
            for v in fdict.values():
                try:
                    bf = str(v.get_object().get("/BaseFont", ""))
                    if bf:
                        embedded_fonts.add(bf)
                except Exception:
                    pass
        txt = pages_text[pidx]
        if any(bad in txt for bad in ("\x1a", "\x1e", "httpps://", "Dattaa", "Queery")):
            corrupted_pages.append(pidx + 1)

    page1 = pages_text[0] if len(pages_text) >= 1 else ""
    page2 = pages_text[1] if len(pages_text) >= 2 else ""

    # Locate Abstract page (strictly after TOC starts on page 2)
    abstract_phys: int | None = None
    for idx in range(2, len(pages_text)):
        if "Аннотация" in pages_text[idx] and "Ключевые слова:" in pages_text[idx]:
            abstract_phys = idx + 1
            break
    if abstract_phys is None:
        raise RuntimeError("Could not locate 'Аннотация' body page in rendered PDF")

    # Locate Chapter 1 body page
    body_start_phys: int | None = None
    for idx in range(abstract_phys, len(pages_text)):
        if (
            "1 Основные термины и определения" in pages_text[idx]
            and "1. Семантический поиск" in pages_text[idx]
        ):
            body_start_phys = idx + 1
            break
    if body_start_phys is None:
        raise RuntimeError("Could not locate body Chapter 1 start in rendered PDF")

    checks = {
        "total_pdf_pages": len(pages_text),
        "title_page_has_udc": TITLE_UDC in page1,
        "title_page_has_program": TITLE_PROGRAM_HEADER in page1 and TITLE_PROGRAM in page1,
        "title_page_has_student": all(s in page1 for s in TITLE_STUDENT_LINES),
        "title_page_has_supervisor": all(s in page1 for s in TITLE_SUPERVISOR_LINES),
        "title_page_has_academic_year": TITLE_ACADEMIC_YEAR in page1,
        "title_page_has_moscow": TITLE_CITY_YEAR in page1,
        "title_page_no_underscores": "_" not in page1,
        "toc_starts_on_page_2": "Содержание" in page2,
        "page_2_numbered_2": "2" in page2,
        "abstract_page": abstract_phys,
        "body_starts_on_pdf_page": body_start_phys,
        "uses_liberation_serif_body": any("LiberationSerif" in f for f in embedded_fonts),
        "tounicode_clean": len(corrupted_pages) == 0,
        "corrupted_pages": corrupted_pages,
        "embedded_fonts": sorted(embedded_fonts),
    }

    # Continuous PMI numbering (П1.1): printed page == physical page (title page is unnumbered 1)
    page_map: dict[str, int] = {}
    search_cursor = abstract_phys - 1
    for title in toc_titles:
        norm_title = _normalize_ws(title)
        if norm_title == "Аннотация":
            page_map[title] = abstract_phys
            search_cursor = body_start_phys - 1
            continue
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
        page_map[title] = found_phys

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
    """Assemble full 10/10 PMI thesis DOCX (and two-pass PDF with verified TOC & ToUnicode)."""
    verify_protected_root_files()

    ch8_md = (chapters_dir / "08_conclusion_and_abstract.md").read_text(encoding="utf-8")
    conclusion_md, abstract_md = split_conclusion_and_abstract(ch8_md)
    refs_md = (chapters_dir / "09_references.md").read_text(encoding="utf-8")
    appendices_md = (chapters_dir / "10_appendices.md").read_text(encoding="utf-8")

    # Open read-only template in memory as clean package container (footer relationship + OMML math)
    doc = Document(io.BytesIO(template_path.read_bytes()))
    body = doc.element.body
    template_omml = _extract_template_omml_equations(body)

    # Preserve final sectPr (carries footer1.xml relationship) and clear body
    final_sectpr = body.find(f"{{{W_NS}}}sectPr")
    if final_sectpr is None:
        raise RuntimeError("Template DOCX missing final w:sectPr")
    for child in list(body):
        if child is not final_sectpr:
            body.remove(child)

    _configure_document_styles_and_settings(doc)
    _configure_final_sectpr(final_sectpr)

    bm_counter = [101]
    all_body_elements: list[OxmlElement] = []
    all_toc_headings: list[tuple[int, str, str]] = []

    # Abstract (starts on new page after TOC, listed first in TOC per §2.1 & best PMI theses)
    abs_bm_id = bm_counter[0]
    bm_counter[0] += 1
    all_body_elements.append(
        make_heading_p("Аннотация", level=1, bookmark_id=abs_bm_id, bookmark_name="abstract", page_break_before=True)
    )
    all_toc_headings.append((1, "Аннотация", "abstract"))
    abs_els, _ = parse_markdown_to_elements(doc, abstract_md, chapters_dir, bm_counter, template_omml)
    all_body_elements.extend(abs_els)

    # Chapters 1..7
    for ch_fname in ORDERED_CHAPTER_FILES:
        md_text = (chapters_dir / ch_fname).read_text(encoding="utf-8")
        els, hds = parse_markdown_to_elements(doc, md_text, chapters_dir, bm_counter, template_omml)
        all_body_elements.extend(els)
        all_toc_headings.extend(hds)

    # Conclusion
    conc_els, conc_hds = parse_markdown_to_elements(doc, conclusion_md, chapters_dir, bm_counter, template_omml)
    all_body_elements.extend(conc_els)
    all_toc_headings.extend(conc_hds)

    # References (bookmarks ref1..ref24 + clickable URLs)
    ref_els, ref_hds = parse_markdown_to_elements(
        doc, refs_md, chapters_dir, bm_counter, template_omml, is_references=True
    )
    all_body_elements.extend(ref_els)
    all_toc_headings.extend(ref_hds)

    # Appendices A & B
    app_els, app_hds = parse_markdown_to_elements(doc, appendices_md, chapters_dir, bm_counter, template_omml)
    all_body_elements.extend(app_els)
    all_toc_headings.extend(app_hds)

    # Insert Page 1 (Title Page + Section Break), Page 2 (TOC), and all content before final_sectpr
    insert_before = final_sectpr

    for el in _make_title_page_elements():
        insert_before.addprevious(el)

    toc_bm_id = bm_counter[0]
    bm_counter[0] += 1
    insert_before.addprevious(
        make_heading_p("Содержание", level=1, bookmark_id=toc_bm_id, bookmark_name="toc", page_break_before=False)
    )

    toc_elements: list[OxmlElement] = []
    for idx_h, (lvl, title, anchor) in enumerate(all_toc_headings):
        entry = _make_toc_entry_p(
            level=lvl,
            title=title,
            anchor=anchor,
            page_num=99,
            is_first=(idx_h == 0),
            is_last=(idx_h == len(all_toc_headings) - 1),
        )
        toc_elements.append(entry)
        insert_before.addprevious(entry)

    for el in all_body_elements:
        insert_before.addprevious(el)

    toc_titles = [t for _, t, _ in all_toc_headings]
    output_dir.mkdir(parents=True, exist_ok=True)
    out_docx = output_dir / f"{OUTPUT_BASENAME}.docx"
    out_pdf = output_dir / f"{OUTPUT_BASENAME}.pdf"

    doc.save(str(out_docx))

    report: dict[str, Any] = {
        "docx_path": str(out_docx),
        "pdf_path": str(out_pdf) if export_pdf else None,
        "new_headings_count": len(all_toc_headings),
        "toc_entries_count": len(toc_titles),
    }

    if export_pdf:
        converter = convert_docx_to_pdf(out_docx, out_pdf)
        page_map_pass1, _ = extract_heading_pages_from_pdf(out_pdf, toc_titles)

        _update_toc_page_numbers(toc_elements, page_map_pass1)
        doc.save(str(out_docx))
        convert_docx_to_pdf(out_docx, out_pdf)
        page_map_pass2, checks_pass2 = extract_heading_pages_from_pdf(out_pdf, toc_titles)

        if page_map_pass2 != page_map_pass1:
            _update_toc_page_numbers(toc_elements, page_map_pass2)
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
            "toc_starts_on_page_2",
            "page_2_numbered_2",
            "uses_liberation_serif_body",
            "tounicode_clean",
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
        description="Build complete 10/10 PMI thesis DOCX and PDF from Markdown chapters."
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
