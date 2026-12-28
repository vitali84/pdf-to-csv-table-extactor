"""Targeted edge-case tests across schema merging, concurrency, OCR auto-detect, and I/O."""

from __future__ import annotations

import csv
import io
import shutil
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from pdf_table_extractor import (
    ExtractedTable,
    ExtractionConfig,
    PageImage,
    extract_tables,
)
from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
from pdf_table_extractor.hardware import ResolvedAccelerator
from pdf_table_extractor.languages import (
    _find_cached_rapidocr_model,
    _is_script_model_installed,
    canonical_detected_lang_code,
    ensure_external_builtin_model,
    install_language,
    resolve_rapidocr_config,
)
from pdf_table_extractor.layout import get_layout_dir
from pdf_table_extractor.pdf_loader import OpenedInputPages
from pdf_table_extractor.schema import group_tables
from tests.conftest import render_table_page_image, save_images_as_pdf

FIXTURES_LANG_DIR = Path(__file__).resolve().parent / "fixtures" / "scanned_languages"
FIXTURES_SCEN_DIR = Path(__file__).resolve().parent / "fixtures" / "scanned_scenarios"


def test_schema_single_row_spillover_orphan_header_and_gap_page_behavior() -> None:
    """Single-row continuation, 0-row orphan repeated header, and gap-page rules work cleanly."""
    spans = [(0.05, 0.35), (0.35, 0.60), (0.60, 0.78), (0.78, 0.95)]
    tables = [
        # Page 1: initial table with header + 2 data rows.
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[
                ["Item", "Category", "Qty", "Price"],
                ["Laptop", "Hardware", "4", "$4,800"],
                ["Monitor", "Hardware", "6", "$2,400"],
            ],
            column_x_spans=spans,
        ),
        # Page 2: 1-row headerless spillover continuation.
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            rows=[["Keyboard", "Accessories", "10", "$800"]],
            column_x_spans=spans,
        ),
        # Page 3: orphan repeated header with ZERO data rows (classic report print overflow).
        ExtractedTable(
            page_number=3,
            table_index_on_page=1,
            rows=[["Item", "Category", "Qty", "Price"]],
            column_x_spans=spans,
        ),
        # Page 4 intentionally omitted (prose/blank divider page).
        # Page 5: repeated header after gap page -> MUST merge onto Group 1.
        ExtractedTable(
            page_number=5,
            table_index_on_page=1,
            rows=[
                ["Item", "Category", "Qty", "Price"],
                ["Dock", "Accessories", "5", "$1,250"],
            ],
            column_x_spans=spans,
        ),
        # Page 6 intentionally omitted.
        # Page 7: headerless table after a gap page -> MUST NOT blindly attach to Group 1.
        ExtractedTable(
            page_number=7,
            table_index_on_page=1,
            rows=[
                ["Audit", "Internal", "2", "$900"],
                ["Review", "External", "1", "$600"],
            ],
            column_x_spans=spans,
        ),
    ]

    groups, _ = group_tables(tables, ExtractionConfig(merge="schema"))
    assert len(groups) == 2

    g1, g2 = groups
    assert g1.page_numbers == [1, 2, 3, 5]
    assert [s.matched_as for s in g1.sources] == [
        "initial",
        "continuation",
        "header_match",
        "header_match",
    ]
    assert g1.rows == [
        ["Laptop", "Hardware", "4", "$4,800"],
        ["Monitor", "Hardware", "6", "$2,400"],
        ["Keyboard", "Accessories", "10", "$800"],
        ["Dock", "Accessories", "5", "$1,250"],
    ]

    assert g2.page_numbers == [7]
    assert g2.schema.has_header is False
    assert g2.rows == [
        ["Audit", "Internal", "2", "$900"],
        ["Review", "External", "1", "$600"],
    ]


def test_schema_two_same_width_tables_on_p1_continuation_and_same_page_images() -> None:
    """Headerless P2 attaches to the LAST (bottom) table on P1; multi-image pages sort strictly."""
    spans = [(0.05, 0.35), (0.35, 0.60), (0.60, 0.78), (0.78, 0.95)]

    # Part A: Page 1 has two 4-col tables with identical x-spans; P2 continues Table 2 (bottom).
    tables_a = [
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[["Product", "Region", "Units", "Revenue"], ["Alpha", "North", "10", "$1,000"]],
            column_x_spans=spans,
        ),
        ExtractedTable(
            page_number=1,
            table_index_on_page=2,
            rows=[["Vendor", "City", "Orders", "Cost"], ["Acme", "Austin", "4", "$500"]],
            column_x_spans=spans,
        ),
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            rows=[["Globex", "Berlin", "7", "$900"]],
            column_x_spans=spans,
        ),
    ]
    groups_a, _ = group_tables(tables_a, ExtractionConfig(merge="schema"))
    assert len(groups_a) == 2
    assert groups_a[0].page_numbers == [1]
    assert groups_a[0].rows == [["Alpha", "North", "10", "$1,000"]]
    assert groups_a[1].page_numbers == [1, 2]
    assert groups_a[1].rows == [
        ["Acme", "Austin", "4", "$500"],
        ["Globex", "Berlin", "7", "$900"],
    ]

    # Part B: Two embedded images on the SAME PDF page (`page_number=1`, `image_index=0` & `1`),
    # passed in scrambled order to `group_tables`.
    tables_b = [
        ExtractedTable(
            page_number=1,
            image_index=1,
            table_index_on_page=1,
            rows=[["Row B", "200"]],
            column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        ),
        ExtractedTable(
            page_number=1,
            image_index=0,
            table_index_on_page=1,
            rows=[["Item", "Amount"], ["Row A", "100"]],
            column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        ),
    ]
    groups_b, _ = group_tables(tables_b, ExtractionConfig(merge="schema"))
    assert len(groups_b) == 1
    assert groups_b[0].rows == [["Row A", "100"], ["Row B", "200"]]


def test_schema_unicode_header_fuzzy_dedup_duplicate_cols_and_rfc4180_csv() -> None:
    """Unicode RTL/Cyrillic OCR typos deduplicate headers; tricky CSV cells round-trip cleanly."""
    # 1. Hebrew gershayim vs ASCII quote + 1-char OCR typo on Page 2 still deduplicates.
    he_tables = [
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[
                ["סה״כ", "כמות", "קטגוריה", "שם המוצר"],
                ["12800", "4", "מחשבים", "מחשב נייד"],
            ],
        ),
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            rows=[
                ['סה"כ', "כמוח", "קטגוריה", "שם המוצר"],  # ASCII " + 1-char typo כמוח
                ["1800", "10", "אביזרים", "מקלדת"],
            ],
        ),
    ]
    he_groups, _ = group_tables(he_tables, ExtractionConfig(merge="schema"))
    assert len(he_groups) == 1
    assert he_groups[0].rows == [
        ["12800", "4", "מחשבים", "מחשב נייד"],
        ["1800", "10", "אביזרים", "מקלדת"],
    ]

    # 2. Duplicate/blank headers + quotes/commas/newlines + non_numeric formula guard.
    tricky = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[
            ["Item", "Amount", "Amount", "Amount_2", ""],
            ['Widget "Pro", 10"', "-4,250", "+3.8%", "=SUM(A1:A5)", "Line 1\nLine 2"],
            ["Tab Attack", "-42.50", "-$4,250", "\t=1+1", "-$A$1"],
        ],
    )
    groups, _ = group_tables([tricky], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    grp = groups[0]
    assert len(set(grp.column_names)) == 5
    assert grp.column_names[0] == "Item"
    assert grp.column_names[-1] == "col_5"

    csv_text = grp.to_csv_string(formula_guard="non_numeric")
    parsed = list(csv.reader(io.StringIO(csv_text)))
    assert len(parsed) == 3
    assert parsed[1][0] == 'Widget "Pro", 10"'
    assert parsed[1][1] == "-4,250"  # plain signed integer preserved in non_numeric mode
    assert parsed[1][2] == "+3.8%"  # plain signed percentage preserved in non_numeric mode
    assert parsed[1][3] == "'=SUM(A1:A5)"  # formula escaped
    assert parsed[1][4] == "Line 1\nLine 2"  # embedded newline preserved via RFC 4180 quoting
    assert parsed[2][1] == "-42.50"  # negative decimal preserved
    assert parsed[2][2] == "-$4,250"  # negative currency literal preserved in non_numeric mode
    assert parsed[2][3] == "'=1+1"  # leading tab stripped by normalize_table_grid, then escaped
    assert parsed[2][4] == "'-$A$1"  # cell-reference formula after '-$' safely escaped


def test_concurrent_hybrid_ocr_fallback_locks_auto_lang_once_under_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `ocr_candidate_count == 0` launches workers immediately and 2 Russian pages hit real
    `_run_selective_page_ocr` concurrently, `AutoLangState.lock` runs auto-detect once AND BOTH
    workers extract full Cyrillic text (never falling back to English PP-OCRv6 on the waiting
    worker).
    """
    ru_scan = FIXTURES_LANG_DIR / "scan_ru.pdf"
    if not ru_scan.is_file() or not _is_script_model_installed("cyrillic"):
        pytest.skip("Static scan_ru.pdf fixture or Cyrillic model not installed locally")

    import pypdfium2 as pdfium

    # Build a 2-page Russian scanned PDF by duplicating scan_ru.pdf.
    two_page_ru = tmp_path / "two_page_ru_race.pdf"
    merged = pdfium.PdfDocument.new()
    src_a = pdfium.PdfDocument(str(ru_scan))
    src_b = pdfium.PdfDocument(str(ru_scan))
    try:
        merged.import_pages(src_a)
        merged.import_pages(src_b)
        merged.save(str(two_page_ru))
    finally:
        merged.close()
        src_a.close()
        src_b.close()

    # Force `ocr_candidate_count == 0` so pipeline skips sequential prefetch and dispatches both
    # pages directly onto 2 parallel worker threads with an unlocked AutoLangState.
    monkeypatch.setattr("pdf_table_extractor.pdf_loader._estimate_pdf_ocr_pages", lambda *a, **k: 0)

    barrier = threading.Barrier(2, timeout=15.0)
    auto_calls = 0
    orig_selective = OpenCVBackend._run_selective_page_ocr
    orig_auto = OpenCVBackend._auto_detect_and_recognize

    def _barrier_selective(self: OpenCVBackend, *args: Any, **kwargs: Any) -> Any:
        # Synchronize both workers right before entering the real auto_state lock in
        # `_run_selective_page_ocr` so one thread detects and the other waits on `auto_state.lock`.
        barrier.wait()
        return orig_selective(self, *args, **kwargs)

    def _spy_auto(self: OpenCVBackend, *args: Any, **kwargs: Any) -> Any:
        nonlocal auto_calls
        auto_calls += 1
        return orig_auto(self, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _barrier_selective)
    monkeypatch.setattr(OpenCVBackend, "_auto_detect_and_recognize", _spy_auto)

    res = extract_tables(
        two_page_ru,
        ExtractionConfig(device="cpu", text_source="auto", ocr_lang="auto", workers=2, deskew=True),
        backend=OpenCVBackend(),
    )
    assert auto_calls == 1
    assert res.detected_ocr_lang == "ru"
    assert res.ocr_pages == 2
    assert len(res.groups) == 1
    assert res.groups[0].page_numbers == [1, 2]
    assert len(res.groups[0].rows) == 6
    # Prove BOTH page 1 and page 2 extracted real Cyrillic text (neither wiped out by English v6).
    for row in res.groups[0].rows:
        assert any("\u0400" <= ch <= "\u04ff" for ch in row[0]), f"Missing Cyrillic in row: {row}"


def test_auto_detect_empty_lang_dir_never_downloads_and_falls_back_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ONLY base PP-OCRv6 cached in `lang_dir` (zero non-v6 scripts), `ocr_lang='auto'`
    makes zero network calls (blocking `requests.get`, `DownloadFile.run`, and `urlopen`).
    """
    ru_scan = FIXTURES_LANG_DIR / "scan_ru.pdf"
    if not ru_scan.is_file():
        pytest.skip("Static scan_ru.pdf fixture not present")

    # Seed isolated lang_dir with ONLY the base PP-OCRv6 det + rec + dict files (no Cyrillic).
    base_files = (
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
        "ppocrv6_dict.txt",
        "ch_PP-OCRv4_det_infer.onnx",
        "en_PP-OCRv4_rec_infer.onnx",
    )
    isolated_lang_dir = tmp_path / "isolated_base_only"
    rapid_dir = isolated_lang_dir / "rapidocr"
    rapid_dir.mkdir(parents=True)
    copied = 0
    for fname in base_files:
        found = _find_cached_rapidocr_model(fname)
        if found is not None:
            shutil.copy2(found, rapid_dir / fname)
            copied += 1
    if not (rapid_dir / "PP-OCRv6_det_small.onnx").is_file() or copied < 2:
        pytest.skip("Base PP-OCRv6 models not cached locally")

    layout_src_dir = get_layout_dir()
    layout_dst_dir = isolated_lang_dir / "layout"
    layout_dst_dir.mkdir(parents=True)
    for layout_fname in ("pp_lcnet_doc_ori.onnx", "docling_layout_egret_medium.onnx"):
        src_model = layout_src_dir / layout_fname
        if not src_model.is_file():
            pytest.skip("Base layout ONNX models not cached locally")
        shutil.copy2(src_model, layout_dst_dir / layout_fname)

    import requests

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unexpected network call during auto-detect: {args} {kwargs}")

    # Hide RapidOCR's default package cache dir so only `isolated_lang_dir` is visible, and block
    # all outbound HTTP (requests.get, requests.Session.request, urllib) to prove 100% offline run.
    monkeypatch.setattr(
        "pdf_table_extractor.languages._rapidocr_default_models_dir",
        lambda: tmp_path / "nonexistent_default_models",
    )
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    monkeypatch.setattr(requests, "get", _forbid_network)
    monkeypatch.setattr(requests.Session, "request", _forbid_network)
    monkeypatch.setattr("pdf_table_extractor.languages.install_language", _forbid_network)

    res = extract_tables(
        ru_scan,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            lang_dir=isolated_lang_dir,
            workers=1,
            deskew=True,
        ),
        backend=OpenCVBackend(),
    )
    assert res.ocr_pages == 1
    assert res.detected_ocr_lang == "en"  # clean fallback to PP-OCRv6 default
    assert len(res.groups) == 1
    assert len(res.groups[0].rows) == 3
    fallback_csv = res.groups[0].to_csv_string()
    assert "3200" in fallback_csv
    assert "1800" in fallback_csv
    assert "2500" in fallback_csv


def test_auto_detect_ignores_wrong_hint_on_english_and_hebrew_scans() -> None:
    """A mismatched `ocr_lang_hint` (e.g. Russian browser uploading English/Hebrew) must not
    hijack script detection.
    """
    if not _is_script_model_installed("cyrillic") or not _is_script_model_installed("he"):
        pytest.skip("Cyrillic or Hebrew OCR model not installed locally")

    en_scan = FIXTURES_LANG_DIR / "scan_en.pdf"
    he_scan = FIXTURES_LANG_DIR / "scan_he.pdf"
    if not en_scan.is_file() or not he_scan.is_file():
        pytest.skip("Static scan_en.pdf / scan_he.pdf fixture missing")

    # 1. English scan with wrong hint="ru" -> stays on "en" fast path with 100% clean text.
    res_en = extract_tables(
        en_scan,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            ocr_lang_hint="ru",
            workers=1,
            deskew=True,
        ),
        backend=OpenCVBackend(),
    )
    assert res_en.detected_ocr_lang == "en"
    assert len(res_en.groups) == 1
    en_csv = res_en.groups[0].to_csv_string()
    assert "Office Laptop" in en_csv
    assert "Wireless Keyboard" in en_csv

    # 2. Hebrew RTL scan with wrong hint="ru" -> still rejects Cyrillic and picks Hebrew "he"!
    res_he = extract_tables(
        he_scan,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            ocr_lang_hint="ru",
            workers=1,
            deskew=True,
        ),
        backend=OpenCVBackend(),
    )
    assert res_he.detected_ocr_lang == "he"
    assert len(res_he.groups) == 1
    he_csv = res_he.groups[0].to_csv_string()
    assert "מחשב נייד" in he_csv
    assert "מקלדת" in he_csv


def test_legacy_hebrew_iw_and_mixed_lang_specs_resolve_cleanly() -> None:
    """Legacy ISO 639-1 'iw', case variants, and '+' specs resolve without error."""
    for spec in ("iw", "IW", "heb", "Hebrew", "he+en"):
        resolved = resolve_rapidocr_config(spec)
        assert resolved.pack is not None
        assert resolved.pack.code == "he"
        assert resolved.pack.rtl is True
        assert resolved.rec_pad_mode == "white"

    ru_mixed = resolve_rapidocr_config("ru+en")
    assert ru_mixed.pack is not None
    assert ru_mixed.pack.code == "ru"
    assert ru_mixed.pack.rtl is False


def test_exif_rotated_jpeg_and_multiframe_tiff_streaming_workers(tmp_path: Path) -> None:
    """EXIF Orientation=6 smartphone photo auto-transposes upright; multi-frame TIFF merges
    header + headerless continuation across both `workers=1` and `workers=2`.
    """
    # Part A: EXIF Orientation=6 (stored 90 deg CCW, tagged to rotate 90 deg CW on display).
    upright = render_table_page_image(
        [
            {
                "y_start": 180,
                "col_widths": [360, 260, 180, 220],
                "rows": [
                    ["Product", "Category", "Qty", "Total"],
                    ["Standing Desk", "Furniture", "2", "1400"],
                    ["Task Chair", "Furniture", "5", "2250"],
                    ["Monitor Arm", "Hardware", "4", "480"],
                ],
            }
        ],
        title="EXIF Orientation Test",
    )
    # Rotate pixels 90 deg CCW so raw pixels are sideways, then stamp EXIF Orientation=6 (270 CCW).
    sideways = upright.rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation = Rotate 90 CW
    exif_jpg = tmp_path / "exif_rotated.jpg"
    sideways.save(exif_jpg, format="JPEG", quality=92, exif=exif)

    res_exif = extract_tables(
        exif_jpg,
        ExtractionConfig(device="cpu", ocr_lang="en", workers=1, deskew=False),
        backend=OpenCVBackend(),
    )
    assert len(res_exif.groups) == 1
    assert res_exif.groups[0].schema.num_columns == 4
    assert len(res_exif.groups[0].rows) == 3
    exif_csv = res_exif.groups[0].to_csv_string()
    assert "Standing Desk" in exif_csv
    assert "Monitor Arm" in exif_csv
    assert "2250" in exif_csv

    # Part B: 3-frame TIFF (Frame 1 header table, Frame 2 headerless continuation, Frame 3 blank).
    frame1 = render_table_page_image(
        [
            {
                "y_start": 180,
                "col_widths": [360, 260, 180, 220],
                "rows": [
                    ["Product", "Category", "Qty", "Total"],
                    ["Router X1", "Network", "3", "900"],
                    ["Switch S8", "Network", "6", "1200"],
                ],
            }
        ],
        title="TIFF Batch",
    )
    frame2 = render_table_page_image(
        [
            {
                "y_start": 180,
                "col_widths": [360, 260, 180, 220],
                "rows": [
                    ["Cable Cat6", "Network", "20", "300"],
                    ["Patch Panel", "Network", "2", "450"],
                ],
                "has_header": False,
            }
        ],
        title="",
    )
    frame3 = Image.new("RGB", frame1.size, (255, 255, 255))
    tiff_path = tmp_path / "three_frame_batch.tiff"
    frame1.save(tiff_path, format="TIFF", save_all=True, append_images=[frame2, frame3])

    for workers in (1, 2):
        res_tiff = extract_tables(
            tiff_path,
            ExtractionConfig(device="cpu", ocr_lang="en", workers=workers, deskew=False),
            backend=OpenCVBackend(),
        )
        assert res_tiff.total_pages == 3
        assert len(res_tiff.groups) == 1
        assert res_tiff.groups[0].page_numbers == [1, 2]
        assert len(res_tiff.groups[0].rows) == 4
        assert [r[0] for r in res_tiff.groups[0].rows] == [
            "Router X1",
            "Switch S8",
            "Cable Cat6",
            "Patch Panel",
        ]


def test_corrupt_encrypted_empty_inputs_and_page_selection_edge_cases(tmp_path: Path) -> None:
    """Corrupt, empty, fake, and encrypted PDFs raise clean errors; page ranges normalize."""
    # 1. Empty / truncated / fake bytes raise ValueError (not raw PdfiumError).
    with pytest.raises(ValueError):
        extract_tables(b"")
    with pytest.raises(ValueError):
        extract_tables(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog")

    fake_pdf = tmp_path / "not_really_a_pdf.pdf"
    fake_pdf.write_bytes(b"definitely not a pdf file")
    with pytest.raises(ValueError):
        extract_tables(fake_pdf)

    # 2. Password-encrypted PDF (standard /Encrypt trailer) raises clean ValueError.
    encrypted_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"3 0 obj\n<< /Filter /Standard /V 1 /R 2 /O (12345678901234567890123456789012) "
        b"/U (12345678901234567890123456789012) /P -4 >>\nendobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000107 00000 n \n"
        b"trailer\n<< /Size 4 /Root 1 0 R /Encrypt 3 0 R /ID [(abc)(abc)] >>\n"
        b"startxref\n245\n%%EOF\n"
    )
    with pytest.raises(ValueError, match="Could not open PDF"):
        extract_tables(encrypted_pdf)

    # 3. Missing file raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        extract_tables(tmp_path / "does_not_exist.pdf")

    # 4. Out-of-range & unsorted `--pages` specs on real digital multi-page PDF.
    dig_pdf = FIXTURES_SCEN_DIR / "digital_cover_then_multipage_tables.pdf"
    assert dig_pdf.is_file()

    res_empty = extract_tables(
        dig_pdf, ExtractionConfig(device="cpu", text_source="auto", pages="99")
    )
    assert res_empty.total_pages == 3
    assert res_empty.processed_pages == []
    assert len(res_empty.groups) == 0
    assert any("matched 0 pages" in w for w in res_empty.warnings)

    res_unsorted = extract_tables(
        dig_pdf, ExtractionConfig(device="cpu", text_source="auto", pages="3,2")
    )
    assert res_unsorted.processed_pages == [2, 3]
    assert len(res_unsorted.groups) == 1
    assert res_unsorted.groups[0].page_numbers == [2, 3]
    assert len(res_unsorted.groups[0].rows) == 7
    assert res_unsorted.groups[0].rows[0][0] == "Enterprise Suite"
    assert res_unsorted.groups[0].rows[-1][0] == "Audit Archive"


def test_external_builtin_model_sha256_mismatch_rejects_and_leaves_no_poisoned_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tampered/corrupt Hebrew download fails SHA-256 verification with zero files left cached."""
    from rapidocr.utils.download_file import DownloadFile

    def _write_tampered(inp: Any) -> None:
        Path(inp.save_path).write_bytes(b"corrupted-or-tampered-onnx-payload")

    monkeypatch.setattr(DownloadFile, "run", staticmethod(_write_tampered))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_external_builtin_model("he", lang_dir=tmp_path)

    rapid_dir = tmp_path / "rapidocr"
    leftover = list(rapid_dir.glob("*")) if rapid_dir.exists() else []
    assert leftover == [], f"Poisoned or temporary files left behind: {leftover}"


def test_auto_detect_empty_v6_and_disqualified_candidate_shadowing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty PP-OCRv6 results never raise IndexError, and disqualified candidates never shadow
    a qualifying winner.
    """
    from pdf_table_extractor.hardware import resolve_accelerator

    backend = OpenCVBackend()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    acc = resolve_accelerator("cpu")
    en_resolved = resolve_rapidocr_config("en")
    ru_resolved = resolve_rapidocr_config("ru")
    he_resolved = resolve_rapidocr_config("he")
    crops = [np.full((48, 120, 3), 255, dtype=np.uint8) for _ in range(3)]

    # 1. PP-OCRv6 returns ([], []) (RapidOCRError empty result) -> zero IndexError, picks winner.
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.list_installed_auto_probe_candidates",
        lambda **_kw: (["cyrillic"], []),
    )
    monkeypatch.setattr(backend, "_recognize_crops_with_lang", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.94,
            12,
            ru_resolved,
            "Наименование товара",
            ["Наименование", "Товар", "Сумма"],
            [0.94, 0.93, 0.95],
            None,
            [0, 1, 2],
        ),
    )
    state1 = AutoLangState()
    txts1, _scores1 = backend._auto_detect_and_recognize(crops, cfg, acc, en_resolved, None, state1)
    assert state1.locked is True
    assert state1.detected_code == "ru"
    assert txts1 == ["Наименование", "Товар", "Сумма"]

    # 2. Candidate 1 scores 0.85 against v6 baseline 0.86 (margin -0.01, disqualified);
    #    Candidate 2 scores 0.84 against v6 baseline 0.25 (margin +0.59, qualifies) -> Cand 2 wins!
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.list_installed_auto_probe_candidates",
        lambda **_kw: (["cyrillic", "he"], []),
    )
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["X", "Y", "ABCD"], [0.25, 0.25, 0.86]),
    )

    def _fake_probe(
        _crops: Any, cand_code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        if cand_code == "cyrillic":
            # High raw score only on crop index 2 (where v6 already scored 0.86 -> fails margin).
            return (
                0.85,
                8,
                ru_resolved,
                "АБВГДЕЖЗ",
                ["", "", "АБВГДЕЖЗ"],
                [0.1, 0.1, 0.85],
                None,
                [2],
            )
        # Slightly lower raw score 0.84 on crops 0,1 (where v6 scored 0.25 -> +0.59 margin!).
        return (
            0.84,
            10,
            he_resolved,
            "מחשב נייד משרדי",
            ["מחשב נייד", "משרדי", "ABCD"],
            [0.84, 0.84, 0.90],
            None,
            [0, 1],
        )

    monkeypatch.setattr(backend, "_probe_candidate_rec", _fake_probe)
    state2 = AutoLangState()
    backend._auto_detect_and_recognize(crops, cfg, acc, en_resolved, None, state2)
    assert state2.locked is True
    assert state2.detected_code == "he"


def test_embedded_pdf_mode_multi_image_prefetch_preserves_remaining_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In `pdf_mode='embedded'` with `ocr_lang='auto'` and `workers=2`, a Page 1 with 2 embedded
    images must NEVER cause Page 2 to be dropped after prefetch locks `auto_state`.
    """
    blank = Image.new("RGB", (200, 150), (255, 255, 255))
    # 2-page PDF (`selected_count == 2`), but Page 1 yields 2 embedded images (total 3 PageImages).
    fake_pages = [
        PageImage(
            page_number=1, image_index=0, image=blank, width=200, height=150, source_mode="embedded"
        ),
        PageImage(
            page_number=1, image_index=1, image=blank, width=200, height=150, source_mode="embedded"
        ),
        PageImage(
            page_number=2, image_index=0, image=blank, width=200, height=150, source_mode="embedded"
        ),
    ]
    opened = OpenedInputPages(
        total_pages=2,
        selected_count=2,
        estimated_ocr_pages=2,
        source_path=tmp_path / "embedded_2p.pdf",
        warnings=[],
        pages=iter(fake_pages),
    )
    monkeypatch.setattr("pdf_table_extractor.pipeline.open_input_pages", lambda *_a, **_kw: opened)
    ru_resolved = resolve_rapidocr_config("ru")

    class _EmbeddedMultiImgBackend(OpenCVBackend):
        def _checkout_worker_backends(self, count: int) -> list[OpenCVBackend]:
            return [_EmbeddedMultiImgBackend() for _ in range(count)]

        def extract_with_metadata(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: AutoLangState | None = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl)
            if page.page_number == 1 and page.image_index == 1 and auto_state is not None:
                auto_state.resolved = ru_resolved
                auto_state.detected_code = "ru"
                auto_state.locked = True
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        image_index=page.image_index,
                        table_index_on_page=1,
                        rows=[["Col", "Val"], [f"P{page.page_number}I{page.image_index}", "1"]],
                        backend="opencv",
                    )
                ],
                False,
            )

    res = extract_tables(
        tmp_path / "embedded_2p.pdf",
        ExtractionConfig(
            device="cpu",
            pdf_mode="embedded",
            text_source="ocr",
            ocr_lang="auto",
            workers=2,
            deskew=False,
        ),
        backend=_EmbeddedMultiImgBackend(),
    )
    assert res.processed_pages == [1, 2]
    assert res.ocr_pages == 2
    assert len(res.raw_tables) == 3
    assert res.detected_ocr_lang == "ru"
    assert len(res.groups) == 1
    assert res.groups[0].rows == [["P1I0", "1"], ["P1I1", "1"], ["P2I0", "1"]]


def test_detected_lang_none_without_ocr_tables_install_auto_error_and_legacy_subclass(
    tmp_path: Path,
) -> None:
    """Verify `ocr_tables_count` gating, `install_language('auto')` error, canonical lang edge
    cases, and backwards compatibility for v1.0.4 `OpenCVBackend` subclasses under `auto`.
    """
    # 1. `install_language("auto")` must raise a helpful ValueError (never silently install EN).
    with pytest.raises(ValueError, match="Cannot install 'auto'"):
        install_language("auto", lang_dir=tmp_path)

    # 2. Kanji-only Japanese hint & multi-token hint precedence.
    assert canonical_detected_lang_code("en", hint="ja", sample_text="請求書 合計 数量") == "ja"
    assert canonical_detected_lang_code("cyrillic", hint="en+uk") == "uk"

    # 3. Digital table on Page 1 + blank scanned Page 2 (0 OCR tables) -> detected_ocr_lang is None.
    #    Also exercises a legacy OpenCVBackend subclass WITHOUT an `auto_state` parameter!
    two_page_pdf = save_images_as_pdf(
        [Image.new("RGB", (200, 150), (255, 255, 255)) for _ in range(2)],
        tmp_path / "digital_plus_blank_ocr.pdf",
    )

    class _LegacySubclassBackend(OpenCVBackend):
        def _checkout_worker_backends(self, count: int) -> list[OpenCVBackend]:
            return [_LegacySubclassBackend() for _ in range(count)]

        def extract_with_metadata(  # type: ignore[override]
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl)
            if page.page_number == 1:
                return (
                    [
                        ExtractedTable(
                            page_number=1,
                            table_index_on_page=1,
                            rows=[["Item", "Qty"], ["Widget", "5"]],
                            backend="opencv",
                        )
                    ],
                    True,  # native digital table
                )
            return [], False  # scanned blank page with 0 OCR tables

    for workers in (1, 2):
        res = extract_tables(
            two_page_pdf,
            ExtractionConfig(device="cpu", text_source="auto", ocr_lang="auto", workers=workers),
            backend=_LegacySubclassBackend(),
        )
        assert res.native_text_pages == 1
        assert res.ocr_pages == 1
        assert len(res.groups) == 1
        assert res.detected_ocr_lang is None
