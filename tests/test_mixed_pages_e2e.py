"""Comprehensive E2E tests covering all mixed PDF page types and multi-CSV schema merging."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw

from pdf_table_extractor import ExtractionConfig, extract_pdf_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from tests.conftest import (
    SAMPLES_DIR,
    _load_font,
    pdf_to_scanned_pdf,
    render_table_page_image,
    save_images_as_pdf,
    simulate_scan_image,
)


@pytest.fixture(scope="module")
def shared_backend() -> OpenCVBackend:
    """Reuse one RapidOCR session across mixed-page E2E tests."""
    return OpenCVBackend()


def _render_prose_cover_page() -> Image.Image:
    """Page with title, headings, bullet points, and narrative paragraphs — zero tables."""
    img = Image.new("RGB", (1650, 2200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    h1 = _load_font(44)
    h2 = _load_font(32)
    body = _load_font(26)

    draw.text((120, 140), "Quarterly Financial & Operations Report", fill=(10, 10, 10), font=h1)
    draw.text((120, 230), "Executive Summary", fill=(30, 30, 30), font=h2)

    lines = [
        "This report consolidates transaction records, account summaries, inventory",
        "counts, and staff directory updates collected across regional offices during",
        "the first quarter of the fiscal year. All figures are unaudited estimates.",
        "",
        "Key highlights from the quarter include:",
        "- Revenue expanded steadily across all operating regions compared to Q4.",
        "- Supply chain lead times improved following warehouse consolidation.",
        "- Detailed schedules appear in the tables on the following pages.",
    ]
    y = 310
    for line in lines:
        if line:
            draw.text((120, y), line, fill=(20, 20, 20), font=body)
        y += 48
    return img


def _render_divider_page() -> Image.Image:
    """Sparse section divider page — zero tables."""
    img = Image.new("RGB", (1650, 2200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((420, 950), "Section II - Scanned Appendix", fill=(30, 30, 30), font=_load_font(42))
    return img


def _render_borderless_table_page() -> Image.Image:
    """Page with a prose intro followed by a whitespace-aligned borderless 3-column table."""
    img = Image.new("RGB", (1650, 2200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(28)
    title_font = _load_font(34)

    draw.text((120, 100), "Appendix B: Regional Contacts", fill=(15, 15, 15), font=title_font)
    draw.text(
        (120, 170),
        "Please reach out to the department leads listed below for audit inquiries.",
        fill=(30, 30, 30),
        font=font,
    )

    rows = [
        ["Employee", "Department", "Extension"],
        ["Alice Cohen", "Finance", "4102"],
        ["David Miller", "Operations", "4218"],
        ["Sarah Patel", "Logistics", "4390"],
    ]
    col_xs = [120, 620, 1140]
    y = 320
    for row in rows:
        for x, text in zip(col_xs, row, strict=True):
            draw.text((x, y), text, fill=(0, 0, 0), font=font)
        y += 68
    return img


def test_mixed_6page_document_all_page_types(tmp_path: Path, shared_backend: OpenCVBackend) -> None:
    """End-to-end 6-page PDF mixing cover prose, decorative box, multiple bordered tables,
    headerless continuation, blank divider, tilted noisy scanned page with repeated headers,
    and a borderless table — verifying exact separation into 4 distinct schema-matched CSVs.
    """
    tx_cols = [260, 400, 320, 260]
    sum_cols = [460, 320]
    inv_cols = [260, 500, 220]

    # Page 1: Prose cover page (0 tables)
    p1 = _render_prose_cover_page()

    # Page 2: Decorative box graphic + Schema A (Transactions) + Schema B (Summary)
    p2 = render_table_page_image(
        [
            {
                "y_start": 420,
                "col_widths": tx_cols,
                "rows": [
                    ["Date", "Merchant", "Category", "Amount"],
                    ["2026-01-02", "Coffee House", "Dining", "$6.50"],
                    ["2026-01-03", "Metro Transit", "Travel", "$18.00"],
                    ["2026-01-04", "Cloud Host", "Software", "$49.00"],
                ],
            },
            {
                "y_start": 960,
                "col_widths": sum_cols,
                "rows": [
                    ["Metric", "Value"],
                    ["Subtotal", "$73.50"],
                    ["Tax", "$7.35"],
                ],
            },
        ],
        title="Page 2: Q1 Activity & Summary",
    )
    # Draw a decorative banner/diagram box (single 1x1 box — must NOT be detected as a table)
    draw_p2 = ImageDraw.Draw(p2)
    draw_p2.rectangle([(120, 160), (1360, 320)], outline=(40, 40, 40), width=3)
    draw_p2.text(
        (160, 220),
        "Chart Placeholder: Quarterly Trend Overview",
        fill=(40, 40, 40),
        font=_load_font(28),
    )

    # Page 3: Schema A headerless continuation (same 4 cols & x-spans) + NEW Schema C (Inventory)
    p3 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["2026-01-05", "Office Mart", "Supplies", "$32.25"],
                    ["2026-01-06", "City Parking", "Travel", "$14.00"],
                ],
            },
            {
                "y_start": 680,
                "col_widths": inv_cols,
                "rows": [
                    ["SKU", "Product", "Qty"],
                    ["KB-100", "Mechanical Keyboard", "15"],
                    ["MS-200", "Wireless Mouse", "42"],
                ],
            },
        ],
        title="Page 3: Continued Activity & Inventory",
    )

    # Page 4: Section divider page (0 tables)
    p4 = _render_divider_page()

    # Page 5: Realistic tilted/noisy SCANNED page repeating Schema A & Schema B headers
    p5_clean = render_table_page_image(
        [
            {
                "y_start": 220,
                "col_widths": tx_cols,
                "rows": [
                    ["Date", "Merchant", "Category", "Amount"],
                    ["2026-01-08", "Book Depot", "Training", "$54.00"],
                    ["2026-01-09", "Express Mail", "Shipping", "$11.75"],
                ],
            },
            {
                "y_start": 740,
                "col_widths": sum_cols,
                "rows": [
                    ["Metric", "Value"],
                    ["Shipping", "$11.75"],
                    ["Grand Total", "$193.25"],
                ],
            },
        ],
        title="Page 5: Scanned Appendix Tables",
    )
    p5_scanned = simulate_scan_image(p5_clean, seed=55, angle=2.0, jpeg_quality=65)

    # Page 6: Borderless whitespace-aligned Schema D (Contacts)
    p6 = _render_borderless_table_page()

    mixed_pdf = save_images_as_pdf([p1, p2, p3, p4, p5_scanned, p6], tmp_path / "mixed_6pages.pdf")
    out_dir = tmp_path / "out"
    debug_dir = tmp_path / "debug"

    res = extract_pdf_tables(
        mixed_pdf,
        ExtractionConfig(
            pdf_mode="embedded",
            deskew=True,
            borderless_tables=True,
            merge="schema",
            device="cpu",
            debug_dir=debug_dir,
        ),
        backend=shared_backend,
    )

    assert res.total_pages == 6
    assert len(res.debug_images) == 6
    # Pages 1 and 4 must have ZERO false-positive detections.
    detected_pages = {t.page_number for t in res.raw_tables}
    assert 1 not in detected_pages
    assert 4 not in detected_pages

    # Exactly 4 distinct logical tables -> 4 separate CSV files!
    assert len(res.groups) == 4
    exported = res.export_csvs(out_dir, write_manifest=True)
    assert len(exported["csv_files"]) == 4
    manifest = json.loads(exported["manifest_path"].read_text(encoding="utf-8"))
    assert manifest["logical_table_count"] == 4

    # Schema A (Transactions, 4 cols): merged across p2 (initial), p3 (cont), p5 (header_match)
    tx_group = next(g for g in res.groups if g.schema.num_columns == 4)
    assert tx_group.schema.has_header is True
    assert tx_group.page_numbers == [2, 3, 5]
    assert len(tx_group.rows) == 7  # 3 + 2 + 2
    assert [s.matched_as for s in tx_group.sources] == ["initial", "continuation", "header_match"]
    assert tx_group.sources[2].header_deduplicated is True

    # Schema B (Summary, 2 cols): merged across pages 2 and 5 (skipping non-table page 4!)
    sum_group = next(g for g in res.groups if g.schema.num_columns == 2)
    assert sum_group.schema.has_header is True
    assert sum_group.page_numbers == [2, 5]
    assert len(sum_group.rows) == 4  # 2 + 2
    assert [s.matched_as for s in sum_group.sources] == ["initial", "header_match"]

    # Schema C (Inventory, 3 cols, bordered) and Schema D (Contacts, 3 cols, borderless)
    # must stay in TWO SEPARATE 3-column CSVs because their column headers differ!
    three_col_groups = [g for g in res.groups if g.schema.num_columns == 3]
    assert len(three_col_groups) == 2

    inv_group = next(g for g in three_col_groups if g.page_numbers == [3])
    assert len(inv_group.rows) == 2
    assert any("Keyboard" in c for r in inv_group.rows for c in r)

    contact_group = next(g for g in three_col_groups if g.page_numbers == [6])
    assert len(contact_group.rows) == 3
    assert any("Alice" in c for r in contact_group.rows for c in r)
    assert any("4390" in c for r in contact_group.rows for c in r)


def _build_hybrid_real_pdf(dst_path: Path, tmp_path: Path) -> Path:
    """Build a 5-page hybrid PDF mixing real native vector pages AND real scanned image pages,
    plus mixed Portrait and Landscape orientations:
      - Page 1: Native vector Portrait  (samples/foo.pdf, 7 cols - Fuel Savings)
      - Page 2: Native vector Landscape (samples/warn_report.pdf p1, 7 cols - WARN Report)
      - Page 3: Scanned JPEG Landscape  (warn_report.pdf p2 degraded, 7 cols - continuation!)
      - Page 4: Scanned JPEG Portrait   (multiple_tables.pdf degraded, 4 cols & 3 cols)
      - Page 5: Native vector Landscape (samples/twotables_1.pdf, 10 cols & 9 cols + banner)
    """
    warn_p2_scan = tmp_path / "warn_p2_scan.pdf"
    # Render ONLY page 2 of warn_report.pdf as a tilted/noisy scanned JPEG PDF.
    src_warn = pdfium.PdfDocument(str(SAMPLES_DIR / "warn_report.pdf"))
    try:
        bmp = src_warn[1].render(scale=200 / 72.0)
        p2_img = simulate_scan_image(bmp.to_pil().convert("RGB"), seed=77, angle=-1.5)
        bmp.close()
    finally:
        src_warn.close()
    save_images_as_pdf([p2_img], warn_p2_scan)

    multi_scan = pdf_to_scanned_pdf(
        SAMPLES_DIR / "multiple_tables.pdf", tmp_path / "multi_scan.pdf", max_pages=1
    )

    hybrid = pdfium.PdfDocument.new()
    sources = [
        (SAMPLES_DIR / "foo.pdf", [0]),
        (SAMPLES_DIR / "warn_report.pdf", [0]),
        (warn_p2_scan, [0]),
        (multi_scan, [0]),
        (SAMPLES_DIR / "twotables_1.pdf", [0]),
    ]
    opened: list[pdfium.PdfDocument] = []
    try:
        for src_path, page_indices in sources:
            sdoc = pdfium.PdfDocument(str(src_path))
            opened.append(sdoc)
            hybrid.import_pages(sdoc, pages=page_indices)
        hybrid.save(str(dst_path))
    finally:
        hybrid.close()
        for sdoc in opened:
            sdoc.close()
    return dst_path


@pytest.mark.parametrize(
    ("pdf_mode", "text_source"),
    [
        ("render", "auto"),
        ("embedded", "auto"),
        ("render", "ocr"),
    ],
)
def test_hybrid_native_and_scanned_real_pdfs_merged_into_separate_csvs(
    tmp_path: Path, pdf_mode: str, text_source: str, shared_backend: OpenCVBackend
) -> None:
    """Real-world hybrid PDF mixing native vector + scanned pages and portrait + landscape pages.

    Crucially tests that:
    - In `text_source="auto"`, native vector pages (1, 2, 5) use fast native PDF text extraction
      while scanned pages (3, 4) automatically run RapidOCR — AND in `text_source="ocr"`, all
      5 pages run through RapidOCR with identical grouping results.
    - Two DIFFERENT 7-column tables (foo.pdf vs warn_report.pdf) stay in SEPARATE CSVs.
    - Native warn_report page 2 + SCANNED warn_report page 3 merge into ONE 79-row CSV.
    - `--pdf-mode embedded` automatically falls back to rendering on native vector pages
      while extracting raw embedded images on scanned pages in the same PDF.
    """
    hybrid_pdf = _build_hybrid_real_pdf(tmp_path / f"hybrid_{pdf_mode}_{text_source}.pdf", tmp_path)
    out_dir = tmp_path / f"out_{pdf_mode}_{text_source}"

    res = extract_pdf_tables(
        hybrid_pdf,
        ExtractionConfig(
            pdf_mode=pdf_mode,  # type: ignore[arg-type]
            fallback_render=True,
            text_source=text_source,  # type: ignore[arg-type]
            deskew=True,
            borderless_tables=False,
            merge="schema",
            device="cpu",
        ),
        backend=shared_backend,
    )

    assert res.total_pages == 5
    if text_source == "ocr":
        assert (res.native_text_pages, res.ocr_pages) == (0, 5)
    else:
        # Native vector pages (1, 2, 5) use PDFium text layer; scanned pages (3, 4) use RapidOCR.
        assert (res.native_text_pages, res.ocr_pages) == (3, 2)
    if pdf_mode == "embedded":
        # Native vector pages (1, 2, 5) should trigger fallback_render warnings cleanly.
        assert any("falling back" in w.lower() for w in res.warnings)

    # 6 distinct logical schemas across the 5 pages:
    #   1. foo.pdf (7 cols, p1)
    #   2. warn_report (7 cols, merged across native p2 + scanned p3 -> 36 + 43 = 79 rows!)
    #   3. multiple_tables #1 (4 cols, scanned p4)
    #   4. multiple_tables #2 (3 cols, scanned p4)
    #   5. twotables_1 #1 (10 cols, p5)
    #   6. twotables_1 #2 (9 cols + banner title, p5)
    assert len(res.groups) == 6
    exported = res.export_csvs(out_dir, write_manifest=True)
    assert len(exported["csv_files"]) == 6

    seven_col_groups = [g for g in res.groups if g.schema.num_columns == 7]
    assert len(seven_col_groups) == 2

    foo_group = next(g for g in seven_col_groups if g.page_numbers == [1])
    assert len(foo_group.rows) == 5
    assert foo_group.schema.headers[0] == "Cycle Name"

    warn_group = next(g for g in seven_col_groups if g.page_numbers == [2, 3])
    assert len(warn_group.rows) == 79  # 36 rows on native p2 + 43 rows on scanned p3
    assert [s.matched_as for s in warn_group.sources] == ["initial", "continuation"]

    # Verify other schemas stayed strictly separate.
    col_counts = sorted(g.schema.num_columns for g in res.groups)
    assert col_counts == [3, 4, 7, 7, 9, 10]


def test_same_column_count_different_headers_stay_separate_csvs(
    tmp_path: Path, shared_backend: OpenCVBackend
) -> None:
    """Two different 3-column tables with identical pixel column widths must merge only with
    their own matching headers, producing 2 separate CSV files (never conflated by column count).
    """
    same_widths = [360, 460, 320]

    p1 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": same_widths,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-01-01", "Server Hosting", "$120.00"],
                    ["2026-01-02", "Domain Renewal", "$15.00"],
                ],
            },
            {
                "y_start": 740,
                "col_widths": same_widths,
                "rows": [
                    ["Employee", "Department", "Salary"],
                    ["Maya Lin", "Engineering", "$145,000"],
                    ["Tom Brooks", "Design", "$125,000"],
                ],
            },
        ],
        title="Same-Width Different-Schema Tables - Page 1",
    )

    p2 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": same_widths,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-01-03", "CDN Bandwidth", "$42.50"],
                ],
            },
            {
                "y_start": 740,
                "col_widths": same_widths,
                "rows": [
                    ["Employee", "Department", "Salary"],
                    ["Elena Gomez", "Product", "$138,000"],
                ],
            },
        ],
        title="Same-Width Different-Schema Tables - Page 2",
    )

    pdf_path = save_images_as_pdf([p1, p2], tmp_path / "same_width_two_schemas.pdf")
    res = extract_pdf_tables(
        pdf_path,
        ExtractionConfig(merge="schema", device="cpu"),
        backend=shared_backend,
    )

    assert len(res.groups) == 2
    exported = res.export_csvs(tmp_path / "out")
    assert len(exported["csv_files"]) == 2

    expenses = next(g for g in res.groups if "date" in g.schema.normalized_headers)
    payroll = next(g for g in res.groups if "employee" in g.schema.normalized_headers)

    assert expenses.page_numbers == [1, 2]
    assert len(expenses.rows) == 3
    assert payroll.page_numbers == [1, 2]
    assert len(payroll.rows) == 3

    # Verify serialized CSV contents directly on disk.
    exp_csv = next(p for p in exported["csv_files"] if expenses.slug in p.name)
    with exp_csv.open(encoding="utf-8", newline="") as fh:
        exp_rows = list(csv.reader(fh))
    assert len(exp_rows) == 4  # 1 header + 3 data rows
    assert exp_rows[0] == ["Date", "Description", "Amount"]
