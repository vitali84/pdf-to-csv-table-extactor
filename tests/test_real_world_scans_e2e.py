"""End-to-end regression suite using real-world public internet scans, photos, and scanned PDFs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from PIL import Image

from pdf_table_extractor import ExtractionConfig, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.languages import _is_script_model_installed

TESTS_DIR = Path(__file__).resolve().parent
REAL_SCANS_DIR = TESTS_DIR / "fixtures" / "real_world_scans"
MANIFEST_PATH = REAL_SCANS_DIR / "manifest.json"


def _is_expected_lang_available(expected_lang: str | None) -> bool:
    if expected_lang in (None, "en"):
        return True
    return _is_script_model_installed(expected_lang)


@pytest.fixture(scope="module")
def shared_backend() -> OpenCVBackend:
    """Reuse one OpenCVBackend (RapidOCR + ORT layout/ori sessions) across scan E2E tests."""
    return OpenCVBackend()


def _load_manifest() -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))


def test_real_world_scans_manifest_assets_present() -> None:
    """Every real-world internet fixture declared in manifest.json exists on disk."""
    entries = _load_manifest()
    assert len(entries) == 12
    assert (REAL_SCANS_DIR / "SOURCES.md").is_file()
    for entry in entries:
        assert (REAL_SCANS_DIR / str(entry["file"])).is_file()


@pytest.mark.parametrize(
    "fixture_name",
    [
        "inet_korean_receipt_scan.jpg",
        "inet_cam_swiss_receipt.jpg",
        "inet_german_invoice_1948.jpg",
        "inet_wikimedia_invoice_receipt.png",
        "inet_proforma_invoice_scan.jpg",
        "inet_airline_timetable_scan.jpg",
        "inet_wikimedia_parcelforce_invoice_scan.pdf",
    ],
)
def test_real_world_positive_scans_extract_expected_tables(
    fixture_name: str, shared_backend: OpenCVBackend
) -> None:
    """Real internet receipts, invoices, timetables, and camera-photo scanned PDFs must extract
    meaningful tables under default layout='auto' + ocr_lang='auto' + borderless_tables=True.
    """
    entries = {str(e["file"]): e for e in _load_manifest()}
    spec = entries[fixture_name]
    expected_lang = spec.get("expected_lang")
    if isinstance(expected_lang, str) and not _is_expected_lang_available(expected_lang):
        pytest.skip(f"OCR script model {expected_lang!r} not installed locally")

    res = extract_tables(
        REAL_SCANS_DIR / fixture_name,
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
    assert res.ocr_invoked_pages == 1
    assert res.ocr_token_count >= 4
    if fixture_name in (
        "inet_korean_receipt_scan.jpg",
        "inet_cam_swiss_receipt.jpg",
        "inet_german_invoice_1948.jpg",
    ):
        assert res.zero_table_fallback_pages == 1
    assert len(res.groups) >= int(spec.get("min_groups", spec["min_tables"]))
    assert len(res.raw_tables) >= int(spec["min_tables"])
    assert sum(len(g.sources) for g in res.groups) >= int(spec["min_tables"])
    if "expected_lang" in spec:
        assert res.detected_ocr_lang == spec["expected_lang"]

    max_rows = max((len(g.csv_rows()) for g in res.groups), default=0)
    max_cols = max((g.schema.num_columns for g in res.groups), default=0)
    assert max_rows >= int(spec["min_rows"]), f"max_rows={max_rows} < {spec['min_rows']}"
    assert max_cols >= int(spec["min_cols"]), f"max_cols={max_cols} < {spec['min_cols']}"

    all_text = "\n".join(" | ".join(row) for g in res.groups for row in g.csv_rows())
    for expected in spec.get("must_contain_substrings", []):
        assert expected in all_text, (
            f"Expected substring {expected!r} not found in extracted tables for {fixture_name}:\n"
            f"{all_text}"
        )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "inet_archive_von_neumann_letter_scan.pdf",
        "inet_archive_war_dept_memo_scan.pdf",
        "inet_usda_water_quality_p3.pdf",
        "inet_belarus_letter_1992.webp",
        "inet_stouffers_menu_scan.jpg",
    ],
)
def test_real_world_negative_scans_yield_zero_tables(
    fixture_name: str, shared_backend: OpenCVBackend
) -> None:
    """Real scanned archival letters, 2-column newsletters, and non-table covers must yield
    0 false-positive tables and skip unnecessary OCR.
    """
    entries = {str(e["file"]): e for e in _load_manifest()}
    spec = entries[fixture_name]
    expected_lang = spec.get("expected_lang")
    if isinstance(expected_lang, str) and not _is_expected_lang_available(expected_lang):
        pytest.skip(f"OCR script model {expected_lang!r} not installed locally")

    res = extract_tables(
        REAL_SCANS_DIR / fixture_name,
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
    if spec.get("expect_ocr_zero"):
        assert res.ocr_invoked_pages == 0


@pytest.mark.parametrize(
    "fixture_name",
    [
        "inet_korean_receipt_scan.jpg",
        "inet_cam_swiss_receipt.jpg",
        "inet_german_invoice_1948.jpg",
    ],
)
def test_real_world_jpeg_and_scanned_pdf_use_same_flow_parity(
    fixture_name: str, tmp_path: Path, shared_backend: OpenCVBackend
) -> None:
    """Wrapping a real camera-photo / scanned JPEG inside a 1-page image-only scanned PDF must
    follow the exact same extraction flow and satisfy the same table/language quality contract.
    """
    entries = {str(e["file"]): e for e in _load_manifest()}
    spec = entries[fixture_name]
    expected_lang = spec.get("expected_lang")
    if isinstance(expected_lang, str) and not _is_expected_lang_available(expected_lang):
        pytest.skip(f"OCR script model {expected_lang!r} not installed locally")

    src_jpg = REAL_SCANS_DIR / fixture_name
    wrapped_pdf = tmp_path / f"{src_jpg.stem}_scan.pdf"
    cfg = ExtractionConfig(
        device="cpu",
        layout="auto",
        ocr_lang="auto",
        borderless_tables=True,
        auto_rotate=True,
    )
    with Image.open(src_jpg) as im:
        im.convert("RGB").save(wrapped_pdf, format="PDF", resolution=float(cfg.dpi))

    res_jpg = extract_tables(src_jpg, cfg, backend=shared_backend)
    res_pdf = extract_tables(wrapped_pdf, cfg, backend=shared_backend)

    assert res_pdf.layout_pages == res_jpg.layout_pages == 1
    assert res_pdf.ocr_invoked_pages == res_jpg.ocr_invoked_pages == 1
    assert res_pdf.zero_table_fallback_pages == res_jpg.zero_table_fallback_pages == 1
    assert res_pdf.detected_ocr_lang == res_jpg.detected_ocr_lang == spec["expected_lang"]
    assert len(res_pdf.groups) >= int(spec["min_tables"])

    max_rows = max((len(g.csv_rows()) for g in res_pdf.groups), default=0)
    max_cols = max((g.schema.num_columns for g in res_pdf.groups), default=0)
    assert max_rows >= int(spec["min_rows"])
    assert max_cols >= int(spec["min_cols"])

    pdf_text = "\n".join(" | ".join(row) for g in res_pdf.groups for row in g.csv_rows())
    for expected in spec.get("must_contain_substrings", []):
        assert expected in pdf_text, (
            f"Expected substring {expected!r} missing from wrapped scanned PDF {fixture_name}:\n"
            f"{pdf_text}"
        )
