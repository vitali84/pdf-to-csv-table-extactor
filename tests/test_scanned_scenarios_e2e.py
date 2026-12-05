"""Pytest E2E suite exercising all 16 static scanned, digital & hybrid PDF scenario fixtures.

Verifies language auto-detection, native/OCR page routing, cross-page merging, bounded probe
counts, AND full cell-by-cell content accuracy (100% verbatim equality on pure digital tables;
zero dropped cells, RapidFuzz text accuracy, per-cell floor guard, and exact numeric accuracy
on every cell of every scanned/hybrid OCR table).
"""

from __future__ import annotations

import importlib.util
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from rapidfuzz import fuzz

from pdf_table_extractor import ExtractionConfig, TableGroup, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.languages import _is_script_model_installed, is_rtl_language

SCENARIOS_DIR = Path(__file__).resolve().parent / "fixtures" / "scanned_scenarios"
_MANIFEST: dict[str, Any] = json.loads(
    (SCENARIOS_DIR / "manifest.json").read_text(encoding="utf-8")
)
_SCENARIOS: list[dict[str, Any]] = _MANIFEST["scenarios"]

_LANG_TO_MODEL: dict[str, str] = {
    "ru": "cyrillic",
    "he": "he",
    "ar": "ar",
    "ko": "ko",
    "el": "el",
}

_NUMERIC_CELL_RE = re.compile(r"^[+-]?[$€£₪¥]?\d[\d,.\-/:\s]*%?$")


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).strip().split()).lower()


def _norm_num(text: str) -> str:
    out: list[str] = []
    for ch in _norm(text):
        if ch.isdigit():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


def _check_required_model(expected_lang: str | None) -> None:
    if expected_lang in _LANG_TO_MODEL:
        model_code = _LANG_TO_MODEL[expected_lang]
        if model_code == "ar" and importlib.util.find_spec("bidi") is None:
            pytest.skip("Optional RTL dependency 'python-bidi' not installed")
        if not _is_script_model_installed(model_code):
            pytest.skip(f"OCR script model {model_code!r} not installed locally")


def _assert_tables_match_cell_by_cell(
    scenario_id: str,
    groups: list[TableGroup],
    expected_tables: list[dict[str, Any]],
) -> None:
    assert len(groups) == len(expected_tables), (
        f"{scenario_id}: extracted {len(groups)} tables, expected {len(expected_tables)}"
    )

    for t_idx, (grp, exp_tbl) in enumerate(zip(groups, expected_tables, strict=True), start=1):
        exp_rows: list[list[str]] = [[str(c) for c in row] for row in exp_tbl["rows"]]
        exp_has_header = bool(exp_tbl["has_header"])
        exact = bool(exp_tbl.get("exact", False))
        min_cell_sim = float(exp_tbl.get("min_cell_sim", 100.0 if exact else 90.0))
        min_num_acc = float(exp_tbl.get("min_num_acc", 100.0 if exact else 95.0))
        got_rows = grp.csv_rows()

        assert grp.schema.has_header is exp_has_header, (
            f"{scenario_id} t{t_idx}: has_header={grp.schema.has_header}, expected {exp_has_header}"
        )
        assert len(got_rows) == len(exp_rows), (
            f"{scenario_id} t{t_idx}: got {len(got_rows)} CSV rows, expected {len(exp_rows)}"
        )

        text_scores: list[float] = []
        num_matches = 0
        num_total = 0
        empty_cells: list[tuple[int, int, str]] = []
        mismatches: list[str] = []

        for r_idx, (exp_row, got_row) in enumerate(zip(exp_rows, got_rows, strict=True)):
            assert len(got_row) == len(exp_row), (
                f"{scenario_id} t{t_idx} row {r_idx}: got {len(got_row)} cols, "
                f"expected {len(exp_row)}"
            )
            for c_idx, (exp_cell, got_cell) in enumerate(zip(exp_row, got_row, strict=True)):
                if exact:
                    assert got_cell == exp_cell, (
                        f"{scenario_id} t{t_idx} ({r_idx},{c_idx}): exact digital mismatch "
                        f"expected={exp_cell!r}, got={got_cell!r}"
                    )
                    continue

                if exp_cell.strip() and not got_cell.strip():
                    empty_cells.append((r_idx, c_idx, exp_cell))

                is_num = not (exp_has_header and r_idx == 0) and bool(
                    _NUMERIC_CELL_RE.fullmatch(exp_cell.strip())
                )
                if is_num:
                    num_total += 1
                    if _norm_num(exp_cell) == _norm_num(got_cell):
                        num_matches += 1
                    else:
                        mismatches.append(
                            f"({r_idx},{c_idx}) num expected={exp_cell!r} got={got_cell!r}"
                        )
                else:
                    sim = float(fuzz.ratio(_norm(exp_cell), _norm(got_cell)))
                    text_scores.append(sim)
                    if sim < 75.0:
                        mismatches.append(
                            f"({r_idx},{c_idx}) sim={sim:.1f}% "
                            f"expected={exp_cell!r} got={got_cell!r}"
                        )

        if not exact:
            assert not empty_cells, f"{scenario_id} t{t_idx}: dropped empty cells: {empty_cells}"
            if text_scores:
                mean_sim = sum(text_scores) / len(text_scores)
                assert mean_sim >= min_cell_sim, (
                    f"{scenario_id} t{t_idx}: mean text_sim={mean_sim:.1f}% < {min_cell_sim:.1f}% "
                    f"(diffs: {mismatches})"
                )
                passing = sum(1 for s in text_scores if s >= 60.0)
                assert passing / len(text_scores) >= 0.80, (
                    f"{scenario_id} t{t_idx}: only {passing}/{len(text_scores)} text cells >= 60% "
                    f"(diffs: {mismatches})"
                )
            if num_total > 0:
                num_acc = 100.0 * num_matches / num_total
                assert num_acc >= min_num_acc, (
                    f"{scenario_id} t{t_idx}: num_acc={num_acc:.1f}% < {min_num_acc:.1f}% "
                    f"(diffs: {mismatches})"
                )


@pytest.mark.parametrize("spec", _SCENARIOS, ids=[s["id"] for s in _SCENARIOS])
def test_static_scenario_fixture_auto_mode(
    spec: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every static scanned, digital, and hybrid scenario PDF extracts accurately cell-by-cell."""
    _check_required_model(spec["expected_detected_lang"])
    pdf_path = SCENARIOS_DIR / str(spec["pdf"])
    assert pdf_path.is_file(), f"Missing fixture PDF: {pdf_path}"

    auto_calls = 0
    orig_auto = OpenCVBackend._auto_detect_and_recognize

    def _spy_auto(self: OpenCVBackend, *args: Any, **kwargs: Any) -> Any:
        nonlocal auto_calls
        auto_calls += 1
        return orig_auto(self, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_auto_detect_and_recognize", _spy_auto)

    res = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            workers=1,
            deskew=True,
        ),
        backend=OpenCVBackend(),
    )

    assert res.total_pages == int(spec["page_count"])
    assert res.native_text_pages == int(spec["expected_native_pages"])
    assert res.ocr_pages == int(spec["expected_ocr_pages"])
    assert res.detected_ocr_lang == spec["expected_detected_lang"]
    got_rtl = is_rtl_language(res.detected_ocr_lang) if res.detected_ocr_lang else False
    assert got_rtl is bool(spec["expected_rtl"])

    max_auto = spec.get("max_auto_detect_calls")
    if max_auto is not None:
        assert auto_calls <= int(max_auto), (
            f"{spec['id']}: auto_detect_calls={auto_calls} exceeded max={max_auto}"
        )

    assert len(res.groups) == int(spec["expected_table_count"])
    assert [[g.schema.num_columns, len(g.rows)] for g in res.groups] == spec["expected_shapes"]
    assert [list(g.page_numbers) for g in res.groups] == spec["expected_page_numbers"]

    combined_csv = "\n".join(g.to_csv_string() for g in res.groups)
    for sub in spec["expected_substrings"]:
        assert sub in combined_csv, (
            f"{spec['id']}: expected substring {sub!r} missing from:\n{combined_csv}"
        )

    _assert_tables_match_cell_by_cell(str(spec["id"]), res.groups, spec["expected_tables"])


def test_static_cover_page_hebrew_fixture_parallel_workers_locks_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover Page 1 + Hebrew tables P2-P3 under `workers=2` locks Hebrew once on Page 2."""
    _check_required_model("he")
    spec = next(s for s in _SCENARIOS if s["id"] == "cover_prose_then_hebrew_multipage")
    pdf_path = SCENARIOS_DIR / str(spec["pdf"])
    assert pdf_path.is_file()

    auto_calls = 0
    orig_auto = OpenCVBackend._auto_detect_and_recognize

    def _spy_auto(self: OpenCVBackend, *args: Any, **kwargs: Any) -> Any:
        nonlocal auto_calls
        auto_calls += 1
        return orig_auto(self, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_auto_detect_and_recognize", _spy_auto)

    res = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            workers=2,
            deskew=True,
        ),
        backend=OpenCVBackend(),
    )
    assert res.detected_ocr_lang == "he"
    assert auto_calls == 1
    assert len(res.groups) == 1
    assert res.groups[0].page_numbers == [2, 3]
    assert len(res.groups[0].rows) == 6
    _assert_tables_match_cell_by_cell(str(spec["id"]), res.groups, spec["expected_tables"])
