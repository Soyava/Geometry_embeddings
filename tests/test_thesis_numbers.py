"""Automated numerical consistency tests for thesis chapters 6-8."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_thesis_numbers as vtn  # noqa: E402


def test_parse_ru_number_and_ci() -> None:
    assert vtn.parse_ru_number("1 401") == 1401.0
    assert abs(vtn.parse_ru_number("−0,0216") - (-0.0216)) < 1e-12
    pt, lo, hi = vtn.parse_ci_cell("−0,0216 [−0,0340; −0,0097]")
    assert abs(pt - (-0.0216)) < 1e-12
    assert abs(lo - (-0.0340)) < 1e-12
    assert abs(hi - (-0.0097)) < 1e-12


def test_all_thesis_chapter_numbers_match_frozen_outputs() -> None:
    result = vtn.verify_all_chapters()
    assert result["total_checks"] >= 600
    assert result["n_errors"] == 0, f"Numerical mismatches: {result['errors'][:10]}"
    assert result["status"] == "passed"
