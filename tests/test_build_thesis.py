"""Tests for reproducible coursework DOCX assembly and layout invariants."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_thesis_docx as btd  # noqa: E402


W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def test_build_thesis_docx_preserves_root_files_and_clean_markup(tmp_path: Path) -> None:
    report = btd.build_complete_thesis(output_dir=tmp_path, export_pdf=False)
    out_docx = Path(report["docx_path"])
    assert out_docx.is_file() and out_docx.stat().st_size > 500_000
    assert report["new_headings_count"] == 11
    assert report["toc_entries_count"] == 41

    with zipfile.ZipFile(out_docx) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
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
    assert btd.TITLE_UDC in title_text
    assert btd.TITLE_PROGRAM_HEADER in title_text and btd.TITLE_PROGRAM in title_text
    for line in btd.TITLE_STUDENT_LINES:
        assert line in title_text
    for line in btd.TITLE_SUPERVISOR_LINES:
        assert line in title_text
    assert btd.TITLE_ACADEMIC_YEAR in title_text
    assert btd.TITLE_CITY_YEAR in title_text
    assert any("Елисеев Павел Алексеевич" in txt for txt in right_aligned_texts)
    assert any("Андреева Дарья Александровна" in txt for txt in right_aligned_texts)
    assert "6 Программная реализация эксперимента" in full_text
    assert "7 Результаты экспериментов и их обсуждение" in full_text
    assert "Заключение" in full_text
    assert "$" not in full_text, "Unconverted LaTeX dollar sign found in DOCX"
    assert "\\mathrm" not in full_text and "\\Delta" not in full_text
    assert "10^{-" not in full_text and "^{" not in full_text and "_{" not in full_text
    assert "\ue001" not in full_text and "\ue002" not in full_text
    assert "{−1; +1}" in full_text
    assert "{5; 10; 50; 100}" in full_text
    assert "{0,01; 0,1; 1; 100}" in full_text
    assert "4\u00a0371" in full_text
    assert "⌈0,9N⌉" in full_text
    assert len(docpr_ids) == 14 and len(docpr_ids) == len(set(docpr_ids))
    assert {"sec_6", "sec_7", "conclusion", "references"}.issubset(bookmarks)
    assert anchors.issubset(bookmarks), f"Broken internal anchors: {anchors - bookmarks}"

    btd.verify_protected_root_files()
