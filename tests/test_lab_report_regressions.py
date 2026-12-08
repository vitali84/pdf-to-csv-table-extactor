"""End-to-end regression tests on a synthetic hybrid materials lab report fixture.

Models a realistic multi-page technical report mixing:
- Native PDF headers/prose alongside high-contrast embedded equipment & site photos (0 tables)
- Embedded raster lab tables with solid dark-green/dark-red status columns and 2-col merged titles
- Dense gridded wheel-tracking charts (0 tables)
- Native vector-ruled tables with partial-width super-headers and machine-translated text
  overflowing across vertical column borders
"""

from __future__ import annotations

from pathlib import Path

from pdf_table_extractor import ExtractionConfig, extract_tables

LAB_REPORT_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "feature_e2e"
    / "lab_report_photos_charts_tables.pdf"
)


def test_lab_report_fixture_extracts_only_real_tables_cleanly() -> None:
    """Photos and gridded charts must yield 0 false positives while all 3 real tables stay exact."""
    assert LAB_REPORT_FIXTURE.is_file(), f"Missing fixture: {LAB_REPORT_FIXTURE}"

    res = extract_tables(
        LAB_REPORT_FIXTURE,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="en",
            workers=1,
            deskew=True,
            borderless_tables=True,
        ),
    )

    assert res.total_pages == 4
    # Only Page 2 has raster tables requiring OCR; Pages 1 (photos), 3 (chart+photos),
    # and 4 (chart + native vector table) must NOT trigger OCR fallback.
    assert res.native_text_pages == 3
    assert res.ocr_pages == 1
    assert len(res.raw_tables) == 3
    assert len(res.groups) == 3

    # Table 1 (Page 2 top): AGGREGATE sieve table with green OK / red NC last column.
    agg = res.groups[0]
    assert agg.page_numbers == [2]
    assert agg.title == "AGGREGATE"
    assert agg.schema.num_columns == 7
    assert len(agg.rows) == 9
    assert agg.rows[0][0] == "1250"
    assert agg.rows[1][0] == "Sieve"
    # Every OK and NC status value must stay in Col 6 (never merged into Col 5 as "10 NC" / "2 NC").
    assert [row[6] for row in agg.rows[2:]] == ["OK", "OK", "OK", "OK", "OK", "NC", "NC"]
    assert [row[5] for row in agg.rows[3:]] == ["90", "70", "42", "29", "10", "2"]

    # Table 2 (Page 2 middle): 2-col Binder Content key-value table with full-width merged title.
    binder = res.groups[1]
    assert binder.page_numbers == [2]
    assert binder.title == "Binder Content"
    assert binder.schema.has_header is False
    assert binder.schema.num_columns == 2
    assert binder.rows == [
        ["Initial Mass", "1040"],
        ["Final Mass", "984.6"],
        ["Difference", "55.4"],
        ["AC Aggregate", "5.6"],
        ["AC Mixture", "5.3"],
    ]

    # Table 3 (Page 4): Native vector table with partial-width super-header "WTT" (cols 2..4)
    # and machine-translated text overflowing across vertical dividers.
    wtt = res.groups[2]
    assert wtt.page_numbers == [4]
    assert wtt.title is None
    assert wtt.schema.has_header is True
    assert wtt.schema.headers == ("TSR", "Sample", "WTT - Passes", "WTT - Rut Depth")
    assert wtt.rows == [
        ["1.40%", "72%", "3800", "10 mm"],
        ["1.60%", "64%", "6100", "10 mm"],
        ["1.80%", "61%", "6100", "8 mm"],
    ]
    assert res.warnings == []


def test_lab_report_fixture_parallel_strict_and_forced_ocr_zero_false_positives() -> None:
    """Parallel auto+strict passes cleanly; forced OCR yields 0 photo/chart false positives."""
    res_strict = extract_tables(
        LAB_REPORT_FIXTURE,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="en",
            workers=2,
            strict_verification=True,
        ),
    )
    assert len(res_strict.groups) == 3
    assert (res_strict.native_text_pages, res_strict.ocr_pages) == (3, 1)
    assert res_strict.warnings == []

    res_ocr = extract_tables(
        LAB_REPORT_FIXTURE,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="en",
            workers=1,
        ),
    )
    assert (res_ocr.native_text_pages, res_ocr.ocr_pages) == (0, 4)
    assert len(res_ocr.groups) == 3
    assert [row[6] for row in res_ocr.groups[0].rows[2:]] == [
        "OK",
        "OK",
        "OK",
        "OK",
        "OK",
        "NC",
        "NC",
    ]
    assert res_ocr.groups[1].title == "Binder Content"
    assert res_ocr.groups[2].title is None
