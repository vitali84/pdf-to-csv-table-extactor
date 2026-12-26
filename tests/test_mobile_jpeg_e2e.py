"""End-to-end regression suite for mobile/web JPEG table extraction and non-table negatives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from pdf_table_extractor import ExtractionConfig, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

TESTS_DIR = Path(__file__).resolve().parent
MOBILE_JPEG_DIR = TESTS_DIR / "fixtures" / "mobile_jpeg_e2e"
MANIFEST_PATH = MOBILE_JPEG_DIR / "manifest.json"


@pytest.fixture(scope="module")
def shared_backend() -> OpenCVBackend:
    """Reuse one OpenCVBackend (RapidOCR + ORT layout/ori sessions) across JPEG E2E tests."""
    return OpenCVBackend()


def _load_manifest() -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))


def test_mobile_jpeg_manifest_assets_present() -> None:
    """Every mobile JPEG fixture declared in manifest.json exists on disk."""
    entries = _load_manifest()
    assert len(entries) == 7
    for entry in entries:
        assert (MOBILE_JPEG_DIR / str(entry["file"])).is_file()


@pytest.mark.parametrize(
    "fixture_name",
    [
        "thermal_receipt_photo.jpg",
        "invoice_2col_borderless.jpg",
        "tight_crop_borderless_2col.jpg",
        "mobile_app_expense_cards.jpg",
        "desk_photo_borderless_3col.jpg",
    ],
)
def test_mobile_jpeg_positive_fixtures_extract_expected_tables(
    fixture_name: str, shared_backend: OpenCVBackend
) -> None:
    """Real-world mobile/web JPEG tables (receipts, 2-col invoices, crops, app cards, desk photos)
    must not silently drop to 0 tables when layout emits text/document_index/picture regions.
    """
    entries = {str(e["file"]): e for e in _load_manifest()}
    spec = entries[fixture_name]

    res = extract_tables(
        MOBILE_JPEG_DIR / fixture_name,
        ExtractionConfig(
            device="cpu",
            layout="auto",
            ocr_lang="auto",
            borderless_tables=True,
            auto_rotate=True,
        ),
        backend=shared_backend,
    )

    assert res.layout_pages == 1
    assert len(res.groups) == int(spec["expected_tables"])
    assert res.ocr_invoked_pages == 1
    assert res.layout_label_counts

    tbl = res.groups[0]
    assert tbl.schema.num_columns == int(spec["expected_cols"])
    all_rows = tbl.csv_rows()
    assert len(all_rows) >= int(spec["min_rows"])

    if "expected_headers" in spec:
        assert list(tbl.schema.headers) == spec["expected_headers"]

    flat_rows = [[c.strip() for c in row] for row in all_rows]
    for expected_left, expected_right in spec.get("must_contain_pairs", []):
        assert any(expected_left in row[0] and expected_right in row[-1] for row in flat_rows), (
            f"Expected pair ({expected_left!r}, {expected_right!r}) not found in {flat_rows}"
        )


def test_mobile_jpeg_two_col_article_negative_yields_zero_tables(
    shared_backend: OpenCVBackend,
) -> None:
    """Two-column wrapped prose article JPEG must still yield 0 false-positive tables."""
    res = extract_tables(
        MOBILE_JPEG_DIR / "non_table_two_col_article.jpg",
        ExtractionConfig(
            device="cpu",
            layout="auto",
            ocr_lang="auto",
            borderless_tables=True,
            auto_rotate=True,
        ),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert res.ocr_invoked_pages == 0
    assert res.layout_label_counts.get("text", 0) >= 2
    assert res.raw_tables == []
    assert res.groups == []


def test_mobile_jpeg_noisy_prose_note_photo_negative_yields_zero_tables(
    shared_backend: OpenCVBackend,
) -> None:
    """Handheld noisy/shadowed photo of a printed prose memo on a desk must yield 0 tables."""
    res = extract_tables(
        MOBILE_JPEG_DIR / "non_table_prose_note_photo.jpg",
        ExtractionConfig(
            device="cpu",
            layout="auto",
            ocr_lang="auto",
            borderless_tables=True,
            auto_rotate=True,
        ),
        backend=shared_backend,
    )
    assert res.layout_pages == 1
    assert res.raw_tables == []
    assert res.groups == []
