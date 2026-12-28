"""End-to-end layout regression suite on static hard cases, digital fast path, and rotated scans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from pdf_table_extractor import ExtractionConfig, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from tests.conftest import SAMPLES_DIR

TESTS_DIR = Path(__file__).resolve().parent
LAYOUT_E2E_DIR = TESTS_DIR / "fixtures" / "layout_e2e"
LAYOUT_MANIFEST_PATH = LAYOUT_E2E_DIR / "manifest.json"
FEATURE_E2E_DIR = TESTS_DIR / "fixtures" / "feature_e2e"
FEATURE_MANIFEST_PATH = FEATURE_E2E_DIR / "manifest.json"


@pytest.fixture(scope="module")
def shared_backend() -> OpenCVBackend:
    """Reuse one OpenCVBackend (RapidOCR + ORT layout/ori sessions) across E2E tests."""
    return OpenCVBackend()


def _load_layout_manifest() -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], json.loads(LAYOUT_MANIFEST_PATH.read_text(encoding="utf-8")))


def _load_feature_manifest() -> dict[str, dict[str, Any]]:
    raw = cast(dict[str, Any], json.loads(FEATURE_MANIFEST_PATH.read_text(encoding="utf-8")))
    return cast(dict[str, dict[str, Any]], raw["fixtures"])


def test_layout_e2e_manifest_assets_present() -> None:
    """Every hard-case fixture declared in layout_e2e/manifest.json exists on disk."""
    entries = _load_layout_manifest()
    assert len(entries) == 7
    for entry in entries:
        assert (LAYOUT_E2E_DIR / str(entry["file"])).is_file()


@pytest.mark.parametrize(
    "fixture_name",
    [
        "hard_01_two_col_prose.png",
        "hard_02_gridded_bar_chart.png",
        "hard_07_flowchart_diagram.png",
    ],
)
def test_non_table_hard_cases_yield_zero_tables(
    fixture_name: str, shared_backend: OpenCVBackend
) -> None:
    """Two-column prose, gridded charts, and flowcharts run layout and yield 0 false positives."""
    res = extract_tables(
        LAYOUT_E2E_DIR / fixture_name,
        ExtractionConfig(device="cpu", layout="auto", ocr_lang="en"),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert res.raw_tables == []
    assert res.groups == []
    assert res.warnings == []


def test_hard_03_booktabs_financial_extracts_header_and_all_rows(
    shared_backend: OpenCVBackend,
) -> None:
    """Horizontal-rule-only booktabs table must extract all 13 CSV rows including subheaders."""
    res = extract_tables(
        LAYOUT_E2E_DIR / "hard_03_booktabs_financial.png",
        ExtractionConfig(device="cpu", layout="auto", ocr_lang="en"),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert len(res.raw_tables) == 1
    assert len(res.groups) == 1
    assert res.warnings == []

    tbl = res.groups[0]
    assert tbl.schema.has_header is True
    assert tbl.schema.headers == ("Line Item", "FY 2026", "FY 2025", "FY 2024")
    assert len(tbl.csv_rows()) == 13
    first_col = [row[0] for row in tbl.rows]
    assert "Cloud Subscriptions" in first_col
    assert "Operating Income" in first_col


def test_hard_04_zebra_invoice_extracts_6_rows_without_bleed(
    shared_backend: OpenCVBackend,
) -> None:
    """Zebra-shaded borderless invoice must extract 6 data rows with zero Bill To/Subtotal bleed."""
    res = extract_tables(
        LAYOUT_E2E_DIR / "hard_04_zebra_invoice.png",
        ExtractionConfig(device="cpu", layout="auto", ocr_lang="en"),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert len(res.raw_tables) == 1
    assert len(res.groups) == 1
    assert res.warnings == []

    tbl = res.groups[0]
    assert tbl.schema.has_header is True
    assert tbl.schema.headers == ("Service Description", "SKU", "Qty", "Unit Price", "Line Total")
    assert len(tbl.rows) == 6
    assert tbl.rows[0][0] == "Managed Kubernetes Cluster (EU-Central)"
    assert tbl.rows[-1][0] == "Automated Compliance Audit Logging"

    serialized_lower = f"{tbl.title or ''}\n{tbl.to_csv_string()}".lower()
    assert "bill to" not in serialized_lower
    assert "subtotal" not in serialized_lower


def test_hard_05_boxed_page_frame_extracts_4_grade_rows(shared_backend: OpenCVBackend) -> None:
    """Outer decorative page frame enclosing prose and a bordered table extracts only the 4 rows."""
    res = extract_tables(
        LAYOUT_E2E_DIR / "hard_05_boxed_page_frame.png",
        ExtractionConfig(device="cpu", layout="auto", ocr_lang="en"),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert len(res.raw_tables) == 1
    assert len(res.groups) == 1
    assert res.warnings == []

    tbl = res.groups[0]
    assert tbl.schema.has_header is True
    assert tbl.schema.headers == (
        "Grade",
        "Min Tensile (MPa)",
        "Yield Strength (MPa)",
        "Elongation (%)",
    )
    assert len(tbl.rows) == 4
    assert [row[0] for row in tbl.rows] == ["8.8", "9.8", "10.9", "12.9"]


def test_hard_06_photo_and_small_kv_table_rejects_photo(shared_backend: OpenCVBackend) -> None:
    """Industrial photo + compact 2-col KV table yields 0 photo FPs and all 5 KV data rows."""
    res = extract_tables(
        LAYOUT_E2E_DIR / "hard_06_photo_and_small_kv_table.png",
        ExtractionConfig(device="cpu", layout="auto", ocr_lang="en"),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert len(res.raw_tables) == 1
    assert len(res.groups) == 1
    assert res.warnings == []

    tbl = res.groups[0]
    assert tbl.schema.has_header is True
    assert tbl.schema.headers == ("Specimen Property", "Measured Value")
    assert len(tbl.rows) == 5
    assert [row[0] for row in tbl.rows] == [
        "Housing Diameter",
        "Wall Thickness",
        "Surface Roughness (Ra)",
        "Ultrasonic Weld Check",
        "Operating Pressure",
    ]


def test_warn_report_pure_digital_fast_path_skips_layout(shared_backend: OpenCVBackend) -> None:
    """16-page pure-digital warn_report.pdf skips layout completely (layout_pages == 0)."""
    res = extract_tables(
        SAMPLES_DIR / "warn_report.pdf",
        ExtractionConfig(device="cpu", layout="auto", text_source="auto"),
        backend=shared_backend,
    )
    assert res.total_pages == 16
    assert res.native_text_pages == 16
    assert res.ocr_pages == 0
    assert res.layout_pages == 0
    assert len(res.groups) == 2
    assert sum(len(g.rows) for g in res.groups) == 643
    assert res.warnings == []


def test_lab_report_layout_auto_extracts_3_exact_tables(shared_backend: OpenCVBackend) -> None:
    """Hybrid lab report extracts exact 3 tables with 0 photo/chart FPs and 0 warnings."""
    res = extract_tables(
        FEATURE_E2E_DIR / "lab_report_photos_charts_tables.pdf",
        ExtractionConfig(
            device="cpu",
            layout="auto",
            text_source="auto",
            ocr_lang="en",
            workers=1,
            deskew=True,
            borderless_tables=True,
        ),
        backend=shared_backend,
    )

    assert res.total_pages == 4
    assert res.native_text_pages == 3
    assert res.ocr_pages == 1
    assert len(res.raw_tables) == 3
    assert len(res.groups) == 3
    assert res.warnings == []

    agg = res.groups[0]
    assert agg.page_numbers == [2]
    assert agg.title == "AGGREGATE"
    assert agg.schema.num_columns == 7
    assert len(agg.rows) == 9
    assert agg.rows[0][0] == "1250"
    assert agg.rows[1][0] == "Sieve"
    assert [row[6] for row in agg.rows[2:]] == ["OK", "OK", "OK", "OK", "OK", "NC", "NC"]
    assert [row[5] for row in agg.rows[3:]] == ["90", "70", "42", "29", "10", "2"]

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


@pytest.mark.parametrize(
    ("fixture_name", "expected_deg"),
    [
        ("rotated_90_cw_scan.pdf", 270),
        ("rotated_180_upside_down_scan.pdf", 180),
        ("rotated_270_ccw_scan.pdf", 90),
    ],
)
def test_rotated_scans_layout_auto_exact_rotation_and_rows(
    fixture_name: str,
    expected_deg: int,
    shared_backend: OpenCVBackend,
) -> None:
    """Rotated scans auto-orient cleanly via layout='auto' and yield all 4 exact data rows."""
    spec = _load_feature_manifest()[fixture_name]
    res = extract_tables(
        FEATURE_E2E_DIR / fixture_name,
        ExtractionConfig(device="cpu", layout="auto", ocr_lang="auto", auto_rotate=True),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert res.rotated_pages == {1: expected_deg}
    assert len(res.warnings) == 1
    assert f"Page 1: auto-rotated {expected_deg}°" in res.warnings[0]
    assert len(res.groups) == 1
    tbl = res.groups[0]
    assert len(tbl.rows) == 4
    assert list(tbl.schema.headers) == spec["headers"]
    assert tbl.rows == spec["rows"]


def test_tall_scrolling_screenshot_e2e_merges_into_single_table(
    shared_backend: OpenCVBackend,
) -> None:
    """A tall scrolling PNG table (1100x4600, aspect 4.2:1) slices cleanly at row gutters and
    merges back into one continuous TableGroup with all 40 data rows intact.
    """
    import io

    from PIL import Image, ImageDraw, ImageFont

    font_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    )
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont = ImageFont.load_default()
    for candidate in font_candidates:
        try:
            font = ImageFont.truetype(candidate, 28)
            break
        except OSError:
            continue

    w, h = 1100, 4600
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    col_xs = [60, 320, 620, 840, 1040]
    row_h = 100
    top = 120
    n_data_rows = 40
    total_rows = n_data_rows + 1

    # Draw grid lines + header + 40 data rows.
    bottom = top + total_rows * row_h
    for r in range(total_rows + 1):
        y = top + r * row_h
        draw.line([(col_xs[0], y), (col_xs[-1], y)], fill=(40, 40, 40), width=2)
    for x in col_xs:
        draw.line([(x, top), (x, bottom)], fill=(40, 40, 40), width=2)

    headers = ["Item", "Region", "Units", "Total"]
    for c, text in enumerate(headers):
        draw.text((col_xs[c] + 16, top + 32), text, fill=(0, 0, 0), font=font)

    regions = ["North", "South", "East", "West"]
    for i in range(1, n_data_rows + 1):
        ry = top + i * row_h + 32
        vals = [f"Item {i:02d}", regions[i % 4], str(100 + i * 3), f"${200 + i * 7}.00"]
        for c, text in enumerate(vals):
            draw.text((col_xs[c] + 16, ry), text, fill=(0, 0, 0), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = extract_tables(
        buf.getvalue(),
        ExtractionConfig(
            device="cpu",
            layout="auto",
            ocr_lang="en",
            merge="schema",
            max_image_dimension=3200,
        ),
        backend=shared_backend,
    )

    assert res.total_pages == 1
    assert res.ocr_pages == 1
    assert len(res.raw_tables) >= 2
    assert len(res.groups) == 1
    tbl = res.groups[0]
    assert list(tbl.schema.headers) == headers
    assert len(tbl.rows) == n_data_rows
    assert tbl.rows[0][0] == "Item 01"
    assert tbl.rows[-1][0] == "Item 40"
