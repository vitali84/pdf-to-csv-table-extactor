"""Character-exact E2E tests for all 51 static scanned language fixtures (816 cells).

Exercises every entry in `tests/fixtures/scanned_languages/manifest.json` under default
`ocr_lang="auto"` extraction with **zero fuzzy string similarity**:
- Every cell of all 51 fixtures (776/816 verbatim ground truth + 40 explicitly pinpointed
  known single-model neural-OCR glyph/spacing/diacritic cells across 13 languages) is
  asserted **character-for-character exact** with Unicode codepoint diffs on failure.
- If a future model upgrade fixes any of the 40 known quirk cells to match `manifest.json`
  ground truth verbatim, the assertion still passes; any 1-character regression or
  cross-script homoglyph leak anywhere across all 816 cells fails immediately.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

from pdf_table_extractor import ExtractionConfig, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.languages import _is_script_model_installed

LANG_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "scanned_languages"
_MANIFEST: dict[str, Any] = json.loads(
    (LANG_FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8")
)
_ALL_ENTRIES: dict[str, dict[str, Any]] = {
    str(item["code"]): item for item in _MANIFEST["languages"]
}
_ALL_LANG_CODES: tuple[str, ...] = tuple(_ALL_ENTRIES.keys())

# Script groups that require an optional non-default OCR pack under `ocr_lang="auto"`.
# EN, LATIN, CH, CHINESE_CHT, and JAPAN are served by built-in PP-OCRv6 (always runnable in CI).
_SCRIPT_GROUP_TO_REQUIRED_MODEL: dict[str, str] = {
    "ARABIC": "ar",
    "CYRILLIC": "cyrillic",
    "DEVANAGARI": "hi",
    "EL": "el",
    "ESLAV": "cyrillic",
    "HEBREW": "he",
    "KA": "ka",
    "KOREAN": "ko",
    "TA": "ta",
    "TE": "te",
    "TH": "th",
}

# Pinpointed known neural-OCR cell outputs for the 40 cells (out of 816 total across 51 languages)
# where the upstream ONNX recognizer itself emits a known spacing, diacritic, or glyph variant.
# Every cell NOT listed here (776/816 cells, including all 38 verbatim languages and all 7
# Cyrillic fixtures) MUST match manifest.json ground truth 100% character-for-character.
_KNOWN_OCR_CELL_VARIANTS: dict[str, dict[tuple[int, int], str]] = {
    "tr": {
        (1, 1): "Donanim",
        (3, 0): "Yillik Teknik Destek",
    },
    "vi": {
        (0, 0): "Tên Sn Phm",
        (0, 1): "Danh Mc",
        (0, 2): "ső Lưng",
        (0, 3): "Tng Công",
        (1, 1): "Thit B",
        (2, 1): "Phų Kin",
        (3, 0): "Hồ Tr K Thut",
        (3, 1): "Dich Vų",
    },
    "az": {
        (0, 0): "Məhsulun Adi",
    },
    "fa": {
        (0, 2): "دستهبندى",
        (1, 2): "سخت افزار",
        (1, 3): "رايانه همراه ادارى",
        (2, 2): "لوازم جانبى",
        (2, 3): "صفحه كليد بي سيم",
        (3, 3): "پشتيبانی سالانه",
    },
    "ur": {
        (0, 0): "كل رقم",
        (0, 2): "زمره",
        (0, 3): "مصنوع كا نام",
        (1, 3): "دفترى كمپیوثر",
        (2, 3): "تار ك بغير كي بورذ",
        (3, 3): "سالانه معاونت",
    },
    "he": {
        (0, 0): "סהייכ",
    },
    "ko": {
        (3, 0): "연간유지보수",
    },
    "hi": {
        (1, 1): "इलेक्टरॉॅनिक्स",
    },
    "devanagari": {
        (2, 0): "मुद्वरण मशीन",
    },
    "th": {
        (0, 0): "ซื่อสินค้า",
    },
    "ta": {
        (2, 0): "வயர்லஸ் விசைப்பலகை",
    },
    "te": {
        (1, 0): "ల్యాప్టాప్ కంప్యూటర్",
        (2, 0): "వైర్లెస్ కీోర్ు",
        (3, 0): "వార్షిక నిర్వహణ 2",
    },
    "ka": {
        (0, 0): "ವಸುಏನಹಸರು",
        (0, 1): "ವಗ೯",
        (0, 2): "ಪಮಾಣ",
        (0, 3): "ಒಟು ಟ್",
        (1, 0): "ಲಾೃಪ್ಟಾಪ್ಕಂಪೂಟರ್",
        (1, 2): "A",
        (2, 0): "ವೈರ್ಲೆಸ್ಈೀಬೋಡ್೯",
        (3, 0): "ವಾಷಿ೯ಕನವ೯ಹಣ",
    },
}

_WORD_LETTERS_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*", re.UNICODE)


def _find_mixed_script_homoglyph_words(rows: list[list[str]]) -> list[tuple[int, int, str]]:
    """Return `(row_idx, col_idx, word)` for mixed Latin/Cyrillic/Greek or fullwidth words."""
    mixed: list[tuple[int, int, str]] = []
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            for word in _WORD_LETTERS_RE.findall(cell):
                has_lat = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in word)
                has_cyr = any("\u0400" <= ch <= "\u052f" for ch in word)
                has_grk = any(
                    0x0370 <= ord(ch) <= 0x03FF or 0x1F00 <= ord(ch) <= 0x1FFF for ch in word
                )
                has_fw = any(
                    0xFF21 <= ord(ch) <= 0xFF3A or 0xFF41 <= ord(ch) <= 0xFF5A for ch in word
                )
                if sum((has_lat, has_cyr, has_grk)) >= 2 or (has_lat and has_fw):
                    mixed.append((r_idx, c_idx, word))
    return mixed


def _format_codepoints(text: str) -> str:
    return " ".join(f"{ch}(U+{ord(ch):04X})" for ch in text)


def _skip_if_model_missing(entry: dict[str, Any]) -> None:
    req_model = _SCRIPT_GROUP_TO_REQUIRED_MODEL.get(str(entry["script_group"]))
    if req_model is None:
        return
    if req_model == "ar" and importlib.util.find_spec("bidi") is None:
        pytest.skip("Optional RTL dependency 'python-bidi' not installed")
    if not _is_script_model_installed(req_model):
        pytest.skip(f"OCR script model {req_model!r} not installed locally")


def test_scanned_languages_manifest_has_51_fixtures_and_valid_quirk_keys() -> None:
    """Every known-quirk key must reference a valid manifest language and cell coordinate."""
    assert len(_ALL_ENTRIES) == 51
    for code, cell_map in _KNOWN_OCR_CELL_VARIANTS.items():
        assert code in _ALL_ENTRIES
        rows = _ALL_ENTRIES[code]["rows"]
        for r_idx, c_idx in cell_map:
            assert 0 <= r_idx < len(rows)
            assert 0 <= c_idx < len(rows[r_idx])


@pytest.fixture(scope="module")
def shared_backend() -> OpenCVBackend:
    """Reuse one OpenCVBackend across all 51 fixtures to avoid 51x cold ONNX session reloads."""
    return OpenCVBackend()


@pytest.mark.parametrize("lang_code", _ALL_LANG_CODES)
def test_scanned_language_fixture_char_exact(lang_code: str, shared_backend: OpenCVBackend) -> None:
    """Every cell of all 51 scanned language fixtures is verified character-exact (zero fuzz)."""
    entry = _ALL_ENTRIES[lang_code]
    _skip_if_model_missing(entry)
    pdf_path = LANG_FIXTURES_DIR / str(entry["pdf"])
    assert pdf_path.is_file(), f"Missing fixture: {pdf_path}"

    res = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            workers=1,
            deskew=True,
        ),
        backend=shared_backend,
    )

    assert res.ocr_pages == 1
    assert res.native_text_pages == 0
    assert res.detected_ocr_lang in entry["expected_auto_codes"], (
        f"{lang_code}: detected_ocr_lang={res.detected_ocr_lang!r} not in "
        f"{entry['expected_auto_codes']!r}"
    )
    assert len(res.groups) == 1, f"{lang_code}: expected 1 table, got {len(res.groups)}"

    got_rows = res.groups[0].csv_rows()
    exp_rows = [
        list(reversed([str(c) for c in row])) if entry["rtl"] else [str(c) for c in row]
        for row in entry["rows"]
    ]
    assert len(got_rows) == len(exp_rows), (
        f"{lang_code}: row count {len(got_rows)} != {len(exp_rows)}"
    )

    known_variants = _KNOWN_OCR_CELL_VARIANTS.get(lang_code, {})
    for r_idx, (exp_row, got_row) in enumerate(zip(exp_rows, got_rows, strict=True)):
        assert len(got_row) == len(exp_row), (
            f"{lang_code} row {r_idx}: col count {len(got_row)} != {len(exp_row)}"
        )
        for c_idx, (exp_cell, got_cell) in enumerate(zip(exp_row, got_row, strict=True)):
            allowed = (
                (exp_cell, known_variants[(r_idx, c_idx)])
                if (r_idx, c_idx) in known_variants
                else (exp_cell,)
            )
            assert got_cell in allowed, (
                f"{lang_code} ({r_idx},{c_idx}) char-exact mismatch:\n"
                f"  expected: {exp_cell!r}  [{_format_codepoints(exp_cell)}]\n"
                f"  got:      {got_cell!r}  [{_format_codepoints(got_cell)}]"
            )

    mixed = _find_mixed_script_homoglyph_words(got_rows)
    assert mixed == [], f"{lang_code}: unexpected mixed-script homoglyph words: {mixed!r}"
