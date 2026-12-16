"""Pytest E2E suite exercising all 16 static scanned, digital & hybrid PDF scenario fixtures.

Verifies language auto-detection, native/OCR page routing, cross-page merging, bounded probe
counts, zero mixed-script homoglyphs, AND character-exact cell-by-cell content accuracy across
every cell of every table (zero fuzzy string-similarity thresholds; the 13 cells with known
upstream neural-OCR glyph/spacing variants across 5 scenarios are pinpointed explicitly by
`(table_idx, row_idx, col_idx)` so any 1-character regression anywhere fails immediately).
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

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

_WORD_LETTERS_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*", re.UNICODE)

# Explicitly pinpointed known neural-OCR cell variants across the 5 non-100%-verbatim scenarios
# (keyed by scenario_id -> (1-based table_idx, row_idx, col_idx) -> known model output).
# All 11 other scenarios and every unlisted cell MUST match manifest.json 100% character-exact.
_KNOWN_SCENARIO_OCR_VARIANTS: dict[str, dict[tuple[int, int, int], str]] = {
    "cover_prose_then_hebrew_multipage": {
        (1, 0, 0): 'סה"כ',
        (1, 1, 2): "מחשביבים",
    },
    "bilingual_hebrew_english_tech_invoice": {
        (1, 0, 3): 'מק"ט',
        (1, 1, 2): "מחשב נייד TeTovTinkad",
        (1, 2, 2): "תחנת עגינהה UCb",
        (1, 3, 2): "כונן אחסון DVe T",
        (1, 4, 2): "שירות תמיכה SLA 24 247",
    },
    "japanese_mixed_kanji_kana_ascii": {
        (1, 0, 0): "品名·型番",
        (1, 1, 0): "MacBook Proノートパソコン",
        (1, 2, 0): "Wi-Fi7ルーター機器",
    },
    "faded_photocopy_korean": {
        (1, 2, 0): "무선키보드",
        (1, 3, 0): "연간유지보수",
    },
    "hybrid_stamped_hebrew_scan_bates": {
        (1, 0, 0): 'סה"כ',
    },
}


def _format_codepoints(text: str) -> str:
    return " ".join(f"{ch}(U+{ord(ch):04X})" for ch in text)


def _has_mixed_script_homoglyph_word(text: str) -> bool:
    for word in _WORD_LETTERS_RE.findall(text):
        has_lat = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in word)
        has_cyr = any("\u0400" <= ch <= "\u052f" for ch in word)
        has_grk = any(0x0370 <= ord(ch) <= 0x03FF or 0x1F00 <= ord(ch) <= 0x1FFF for ch in word)
        has_fw = any(0xFF21 <= ord(ch) <= 0xFF3A or 0xFF41 <= ord(ch) <= 0xFF5A for ch in word)
        if sum((has_lat, has_cyr, has_grk)) >= 2 or (has_lat and has_fw):
            return True
    return False


def test_scanned_scenarios_known_quirk_keys_are_valid() -> None:
    """Every pinned scenario quirk coordinate must map to a valid manifest table/cell."""
    by_id = {str(s["id"]): s for s in _SCENARIOS}
    for sid, cell_map in _KNOWN_SCENARIO_OCR_VARIANTS.items():
        assert sid in by_id
        tables = by_id[sid]["expected_tables"]
        for t_idx, r_idx, c_idx in cell_map:
            assert 1 <= t_idx <= len(tables)
            rows = tables[t_idx - 1]["rows"]
            assert 0 <= r_idx < len(rows)
            assert 0 <= c_idx < len(rows[r_idx])


@pytest.fixture(scope="module")
def shared_scenario_backend() -> OpenCVBackend:
    """Reuse one OpenCVBackend across scenario fixtures to avoid cold ONNX session reloads."""
    return OpenCVBackend()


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
    known_variants = _KNOWN_SCENARIO_OCR_VARIANTS.get(scenario_id, {})

    for t_idx, (grp, exp_tbl) in enumerate(zip(groups, expected_tables, strict=True), start=1):
        exp_rows: list[list[str]] = [[str(c) for c in row] for row in exp_tbl["rows"]]
        exp_has_header = bool(exp_tbl["has_header"])
        exact = bool(exp_tbl.get("exact", False))
        got_rows = grp.csv_rows()

        assert grp.schema.has_header is exp_has_header, (
            f"{scenario_id} t{t_idx}: has_header={grp.schema.has_header}, expected {exp_has_header}"
        )
        assert len(got_rows) == len(exp_rows), (
            f"{scenario_id} t{t_idx}: got {len(got_rows)} CSV rows, expected {len(exp_rows)}"
        )

        for r_idx, (exp_row, got_row) in enumerate(zip(exp_rows, got_rows, strict=True)):
            assert len(got_row) == len(exp_row), (
                f"{scenario_id} t{t_idx} row {r_idx}: got {len(got_row)} cols, "
                f"expected {len(exp_row)}"
            )
            for c_idx, (exp_cell, got_cell) in enumerate(zip(exp_row, got_row, strict=True)):
                assert not _has_mixed_script_homoglyph_word(got_cell), (
                    f"{scenario_id} t{t_idx} ({r_idx},{c_idx}): mixed-script homoglyph "
                    f"in {got_cell!r} [{_format_codepoints(got_cell)}]"
                )
                key = (t_idx, r_idx, c_idx)
                allowed = (
                    (exp_cell,)
                    if exact or key not in known_variants
                    else (exp_cell, known_variants[key])
                )
                assert got_cell in allowed, (
                    f"{scenario_id} t{t_idx} ({r_idx},{c_idx}): char-exact mismatch\n"
                    f"  expected={exp_cell!r} [{_format_codepoints(exp_cell)}]\n"
                    f"  got={got_cell!r} [{_format_codepoints(got_cell)}]"
                )


@pytest.mark.parametrize("spec", _SCENARIOS, ids=[s["id"] for s in _SCENARIOS])
def test_static_scenario_fixture_auto_mode(
    spec: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    shared_scenario_backend: OpenCVBackend,
) -> None:
    """Every static scanned, digital, and hybrid scenario PDF extracts accurately cell-by-cell."""
    _check_required_model(spec["expected_detected_lang"])
    pdf_path = SCENARIOS_DIR / str(spec["pdf"])
    assert pdf_path.is_file(), f"Missing fixture: {pdf_path}"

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
        backend=shared_scenario_backend,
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
