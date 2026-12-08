"""Tests for reproducible 10/10 HSE FCS PMI coursework DOCX/PDF/LaTeX/Presentation invariants."""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

from pypdf import PdfReader

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_thesis_docx as btd  # noqa: E402


W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def test_build_thesis_docx_preserves_root_files_and_pmi_markup(tmp_path: Path) -> None:
    report = btd.build_complete_thesis(output_dir=tmp_path, export_pdf=False)
    out_docx = Path(report["docx_path"])
    assert out_docx.is_file() and out_docx.stat().st_size > 500_000
    assert report["toc_entries_count"] >= 45

    with zipfile.ZipFile(out_docx) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
        styles_root = ET.fromstring(zf.read("word/styles.xml"))
        full_text = "".join(t.text or "" for t in root.findall(f".//{W_NS}t"))
        anchors = {
            h.attrib.get(f"{W_NS}anchor")
            for h in root.findall(f".//{W_NS}hyperlink")
            if h.attrib.get(f"{W_NS}anchor")
        }
        bookmarks = {
            b.attrib.get(f"{W_NS}name")
            for b in root.findall(f".//{W_NS}bookmarkStart")
            if b.attrib.get(f"{W_NS}name")
        }
        docpr_ids = [
            el.attrib.get("id")
            for el in root.iter()
            if el.tag.endswith("}docPr")
        ]
        omml_count = len(root.findall(f".//{M_NS}oMath"))

        # Verify PMI margins (25/10/20/20 mm) on all sections
        pg_mars = root.findall(f".//{W_NS}pgMar")
        assert len(pg_mars) >= 2
        for pm in pg_mars:
            assert pm.attrib.get(f"{W_NS}left") == "1417"
            assert pm.attrib.get(f"{W_NS}right") == "567"
            assert pm.attrib.get(f"{W_NS}top") == "1134"
            assert pm.attrib.get(f"{W_NS}bottom") == "1134"

        # Verify Normal style uses Times New Roman 12pt, 1.5x line spacing, 1.25cm indent
        normal_st = next(
            s for s in styles_root.findall(f"{W_NS}style") if s.attrib.get(f"{W_NS}styleId") == "Normal"
        )
        normal_rfonts = normal_st.find(f".//{W_NS}rFonts")
        normal_sz = normal_st.find(f".//{W_NS}sz")
        normal_sp = normal_st.find(f".//{W_NS}spacing")
        normal_ind = normal_st.find(f".//{W_NS}ind")
        assert normal_rfonts is not None and normal_rfonts.attrib.get(f"{W_NS}ascii") == "Times New Roman"
        assert normal_sz is not None and normal_sz.attrib.get(f"{W_NS}val") == "24"
        assert normal_sp is not None and normal_sp.attrib.get(f"{W_NS}line") == "360"
        assert normal_ind is not None and normal_ind.attrib.get(f"{W_NS}firstLine") == "709"

        body = root.find(f"{W_NS}body")
        assert body is not None
        title_els = []
        for el in list(body):
            if el.find(f".//{W_NS}sectPr") is not None:
                break
            title_els.append(el)
        title_text = "".join(t.text or "" for el in title_els for t in el.findall(f".//{W_NS}t"))
        title_underlines = [u for el in title_els for u in el.findall(f".//{W_NS}u")]
        right_aligned_texts = [
            "".join(t.text or "" for t in el.findall(f".//{W_NS}t"))
            for el in title_els
            if (jc := el.find(f".//{W_NS}jc")) is not None and jc.attrib.get(f"{W_NS}val") == "right"
        ]

    assert "_" not in title_text, "Title page must not contain underscore lines"
    assert len(title_underlines) == 0, "Title page must not contain underline elements"
    assert btd.TITLE_UDC == "УДК 004.85:004.912" and btd.TITLE_UDC in title_text
    assert btd.TITLE_PROGRAM_HEADER in title_text and btd.TITLE_PROGRAM in title_text
    for line in btd.TITLE_STUDENT_LINES:
        assert line in title_text
    for line in btd.TITLE_SUPERVISOR_LINES:
        assert line in title_text
    assert btd.TITLE_ACADEMIC_YEAR in title_text
    assert btd.TITLE_CITY_YEAR in title_text
    assert any("Елисеев Павел Алексеевич" in txt for txt in right_aligned_texts)
    assert any("Андреева Дарья Александровна" in txt for txt in right_aligned_texts)

    # Verify upgraded PMI sections & content
    for expected_heading in (
        "Содержание",
        "Аннотация",
        "1 Основные термины и определения",
        "2.9 Основные результаты, новизна, практическая значимость и структура работы",
        "Утверждение 5.1",
        "6 Программная реализация эксперимента",
        "7 Результаты экспериментов и их обсуждение",
        "Заключение",
        "Список литературы",
        "Приложение А.",
        "Приложение Б.",
    ):
        assert expected_heading in full_text, f"Missing expected section/element: {expected_heading}"

    assert "$" not in full_text, "Unconverted LaTeX dollar sign found in DOCX"
    assert "\\mathrm" not in full_text and "\\Delta" not in full_text and "\\frac" not in full_text
    assert "10^{-" not in full_text and "^{" not in full_text and "_{" not in full_text
    assert "\ue001" not in full_text and "\ue002" not in full_text and "≤ft" not in full_text
    assert not re.search(r"\bРис\.", full_text), "Abbreviated 'Рис.' found instead of full 'Рисунок'"
    assert "\u2014" not in full_text and "\u2013" not in full_text, "DOCX contains em-dash or en-dash"
    assert "4\u00a0371" in full_text
    assert "123\u00a0783" in full_text
    assert "⌈0,9N⌉" in full_text
    assert "https://github.com/Soyava/Geometry_embeddings" in full_text
    assert "v1.0.0" in full_text
    assert omml_count == 13, f"Expected 13 native OMML display equations, got {omml_count}"
    assert len(docpr_ids) == 14 and len(docpr_ids) == len(set(docpr_ids))
    assert {
        "abstract",
        "sec_1",
        "sec_2",
        "sec_3",
        "sec_4",
        "sec_5",
        "sec_6",
        "sec_7",
        "conclusion",
        "references",
        "appendix_a",
        "appendix_b",
    }.issubset(bookmarks)
    assert all(f"ref{i}" in bookmarks for i in range(1, 25))
    assert anchors.issubset(bookmarks), f"Broken internal anchors: {anchors - bookmarks}"

    btd.verify_protected_root_files()


def test_rendered_pdfs_and_defense_presentation_integrity() -> None:
    root = Path(__file__).resolve().parents[1]
    root_pdf = root / "Курсовая_геометрия_эмбеддингов.pdf"
    latex_pdf = root / "outputs" / "thesis" / "Курсовая_геометрия_эмбеддингов_LaTeX.pdf"
    pres_pdf = root / "Презентация_геометрия_эмбеддингов.pdf"
    pres_pptx = root / "Презентация_геометрия_эмбеддингов.pptx"

    assert root_pdf.is_file() and root_pdf.stat().st_size > 1_000_000
    assert latex_pdf.is_file() and latex_pdf.stat().st_size > 500_000
    assert pres_pdf.is_file() and pres_pdf.stat().st_size > 300_000
    assert pres_pptx.is_file() and pres_pptx.stat().st_size > 500_000

    reader = PdfReader(str(root_pdf))
    assert 35 <= len(reader.pages) <= 72
    page2_txt = reader.pages[1].extract_text() or ""
    assert "Содержание" in page2_txt
    assert "2" in page2_txt
    for pidx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        for bad in ("\x1a", "\x1e", "httpps://", "Dattaa", "Queery"):
            assert bad not in txt, f"Corrupted ToUnicode token {bad!r} on page {pidx + 1}"

    assert len(PdfReader(str(pres_pdf)).pages) == 15
    assert (root / "LICENSE").is_file(), "LICENSE file must exist at repository root"
    readme_txt = (root / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in readme_txt and "\u2013" not in readme_txt, "README.md contains em/en-dash"
    assert "https://github.com/Soyava/Geometry_embeddings" in readme_txt
    for tex_rel in ("latex/main.tex", "latex/presentation.tex"):
        tex_txt = (root / tex_rel).read_text(encoding="utf-8")
        assert "\u2014" not in tex_txt and "\u2013" not in tex_txt, f"{tex_rel} contains em/en-dash"
        non_comment = "\n".join(line for line in tex_txt.splitlines() if not line.lstrip().startswith("%"))
        assert "---" not in non_comment and "--" not in non_comment, f"{tex_rel} contains TeX dash ligature"

    pres_tex = (root / "latex/presentation.tex").read_text(encoding="utf-8")
    forbidden_tex = re.findall(
        r"\\(tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge|resizebox|kpicard|takeaway)(?![A-Za-z])",
        pres_tex,
    )
    assert not forbidden_tex, f"Forbidden size/slop macros in presentation.tex: {forbidden_tex}"
    tex_font_sizes = set(re.findall(r"\\fontsize\{([^}]+)\}", pres_tex))
    assert 1 <= len(tex_font_sizes) <= 3, f"Expected <= 3 Beamer font sizes, got {sorted(tex_font_sizes)}"

    p_ns = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    a_ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    with zipfile.ZipFile(pres_pptx) as zf:
        pres_xml = ET.fromstring(zf.read("ppt/presentation.xml"))
        sld_sz = pres_xml.find(f".//{p_ns}sldSz")
        assert sld_sz is not None
        slide_area = int(sld_sz.attrib["cx"]) * int(sld_sz.attrib["cy"])

        slide_files = sorted(
            name for name in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
        )
        assert len(slide_files) == 15

        pptx_font_sizes: set[str] = set()
        pic_count = 0
        for sfile in slide_files:
            sroot = ET.fromstring(zf.read(sfile))
            stext = "".join(t.text or "" for t in sroot.findall(f".//{a_ns}t"))
            assert "\u2014" not in stext and "\u2013" not in stext, f"{sfile} contains em/en-dash"
            assert "Вывод:" not in stext, f"{sfile} contains repetitive takeaway banner"

            for run in sroot.findall(f".//{a_ns}r"):
                rpr = run.find(f"{a_ns}rPr")
                assert rpr is not None and "sz" in rpr.attrib, f"{sfile} has run without explicit font size"
                pptx_font_sizes.add(rpr.attrib["sz"])

            for pic in sroot.findall(f".//{p_ns}pic"):
                ext = pic.find(f".//{p_ns}spPr/{a_ns}xfrm/{a_ns}ext")
                assert ext is not None
                pic_area = int(ext.attrib["cx"]) * int(ext.attrib["cy"])
                ratio = pic_area / slide_area
                assert ratio >= 0.50, f"{sfile} picture covers {ratio:.1%} (< 50%) of slide"
                pic_count += 1

        assert pic_count == 12
        assert 1 <= len(pptx_font_sizes) <= 3, f"Expected <= 3 PPTX font sizes, got {sorted(pptx_font_sizes)}"
