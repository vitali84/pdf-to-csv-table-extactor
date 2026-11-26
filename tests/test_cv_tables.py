"""Unit tests for the native OpenCV bordered & borderless table detector."""

from __future__ import annotations

from PIL import Image, ImageDraw

from pdf_table_extractor.cv_tables import (
    OcrToken,
    detect_bordered_tables,
    detect_borderless_tables,
    map_tokens_to_table,
)
from pdf_table_extractor.models import PageImage
from tests.conftest import render_table_page_image


def test_detect_multiple_bordered_tables_and_ignore_page_frame() -> None:
    img = render_table_page_image(
        [
            {
                "y_start": 220,
                "col_widths": [300, 500, 300],
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-01-01", "Coffee", "$4.50"],
                    ["2026-01-02", "Lunch", "$14.00"],
                ],
            },
            {
                "y_start": 780,
                "col_widths": [420, 360],
                "rows": [
                    ["Metric", "Total"],
                    ["Subtotal", "$18.50"],
                ],
            },
        ],
        title="Two Tables Inside Decorative Page Frame",
    )
    # Add an outer decorative page border box around the entire page.
    draw = ImageDraw.Draw(img)
    draw.rectangle([(25, 25), (img.width - 25, img.height - 25)], outline=(0, 0, 0), width=4)

    page = PageImage(
        page_number=1,
        image_index=0,
        image=img,
        width=img.width,
        height=img.height,
        source_mode="render",
    )
    grids = detect_bordered_tables(page)
    assert len(grids) == 2
    assert (grids[0].num_rows, grids[0].num_cols) == (3, 3)
    assert (grids[1].num_rows, grids[1].num_cols) == (2, 2)


def test_detect_borderless_table_from_aligned_tokens() -> None:
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (1200, 1000), (255, 255, 255)),
        width=1200,
        height=1000,
        source_mode="render",
    )
    tokens = [
        # Row 0 (header)
        OcrToken("Item", 100, 200, 170, 224, 0.99),
        OcrToken("Qty", 500, 200, 550, 224, 0.99),
        OcrToken("Price", 800, 200, 880, 224, 0.99),
        # Row 1
        OcrToken("Mouse", 100, 260, 190, 284, 0.99),
        OcrToken("2", 500, 260, 520, 284, 0.99),
        OcrToken("$25.00", 800, 260, 895, 284, 0.99),
        # Row 2
        OcrToken("Keyboard", 100, 320, 230, 344, 0.99),
        OcrToken("1", 500, 320, 520, 344, 0.99),
        OcrToken("$75.00", 800, 320, 895, 344, 0.99),
    ]
    grids = detect_borderless_tables(page, tokens, existing_grids=[])
    assert len(grids) == 1
    assert grids[0].is_borderless is True
    assert (grids[0].num_rows, grids[0].num_cols) == (3, 3)

    tbl = map_tokens_to_table(grids[0], tokens, page, table_index=1, backend_name="opencv")
    assert tbl is not None
    assert tbl.rows == [
        ["Item", "Qty", "Price"],
        ["Mouse", "2", "$25.00"],
        ["Keyboard", "1", "$75.00"],
    ]


def test_implicit_subrow_splitting_splits_data_band_but_keeps_wrapped_prose() -> None:
    from pdf_table_extractor.cv_tables import DetectedGrid

    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (1000, 800), (255, 255, 255)),
        width=1000,
        height=800,
        source_mode="render",
    )
    # 1 tall bordered band holding 3 aligned numeric records (like 5-state NICS bands)
    # + 1 bordered row holding a multi-line wrapped comment paragraph.
    grid = DetectedGrid(
        x1=50,
        y1=50,
        x2=950,
        y2=550,
        row_bounds=(50, 260, 550),
        col_bounds=(50, 300, 500, 950),
    )
    tokens = [
        # Row band 0: 3 stacked data records across all 3 columns
        OcrToken("Alabama", 70, 70, 180, 92, 0.99),
        OcrToken("18,870", 320, 70, 410, 92, 0.99),
        OcrToken("71,137", 520, 70, 610, 92, 0.99),
        OcrToken("Alaska", 70, 125, 160, 147, 0.99),
        OcrToken("209", 320, 125, 380, 147, 0.99),
        OcrToken("7,095", 520, 125, 600, 147, 0.99),
        OcrToken("Arizona", 70, 180, 170, 202, 0.99),
        OcrToken("2,303", 320, 180, 400, 202, 0.99),
        OcrToken("27,087", 520, 180, 610, 202, 0.99),
        # Row band 1: single record with 3-line wrapped prose only in col 2
        OcrToken("Bankura", 70, 320, 170, 342, 0.99),
        OcrToken("46", 320, 320, 360, 342, 0.99),
        OcrToken("Cases reported from village", 520, 300, 880, 322, 0.99),
        OcrToken("District team investigated", 520, 340, 870, 362, 0.99),
        OcrToken("Chlorination completed", 520, 380, 840, 402, 0.99),
    ]
    tbl = map_tokens_to_table(
        grid, tokens, page, table_index=1, backend_name="opencv", implicit_rows=True
    )
    assert tbl is not None
    # 3 split sub-rows from band 0 + 1 intact wrapped-paragraph row from band 1 = 4 rows
    assert len(tbl.rows) == 4
    assert tbl.rows[0] == ["Alabama", "18,870", "71,137"]
    assert tbl.rows[1] == ["Alaska", "209", "7,095"]
    assert tbl.rows[2] == ["Arizona", "2,303", "27,087"]
    assert tbl.rows[3][0] == "Bankura"
    assert tbl.rows[3][1] == "46"
    assert "Chlorination completed" in tbl.rows[3][2]

    # When implicit_rows=False, the 3 stacked records stay merged in row 0 (2 rows total).
    tbl_no_split = map_tokens_to_table(
        grid, tokens, page, table_index=1, backend_name="opencv", implicit_rows=False
    )
    assert tbl_no_split is not None
    assert len(tbl_no_split.rows) == 2


def test_cv_tables_blank_tiny_and_prose_rejection() -> None:
    tiny = PageImage(1, 0, Image.new("RGB", (40, 40), (255, 255, 255)), 40, 40, "render")
    assert detect_bordered_tables(tiny) == []

    blank = PageImage(1, 0, Image.new("RGB", (800, 1000), (255, 255, 255)), 800, 1000, "render")
    assert detect_bordered_tables(blank) == []

    # Normal single-spaced prose lines should NOT be misclassified as a borderless table.
    prose_tokens = [
        OcrToken("This", 80, 100, 130, 120, 0.99),
        OcrToken("is", 140, 100, 160, 120, 0.99),
        OcrToken("normal", 170, 100, 240, 120, 0.99),
        OcrToken("paragraph", 250, 100, 350, 120, 0.99),
        OcrToken("text", 360, 100, 405, 120, 0.99),
        OcrToken("flowing", 80, 130, 155, 150, 0.99),
        OcrToken("across", 165, 130, 230, 150, 0.99),
        OcrToken("multiple", 240, 130, 320, 150, 0.99),
        OcrToken("lines", 330, 130, 380, 150, 0.99),
        OcrToken("without", 80, 160, 155, 180, 0.99),
        OcrToken("columns", 165, 160, 245, 180, 0.99),
    ]
    assert detect_borderless_tables(blank, prose_tokens, existing_grids=[]) == []


def test_detect_horizontal_merges_and_prose_rejection() -> None:
    # Draw a 3x3 bordered table where Row 0 merges cols 1..2 (no vertical line between col 1 & 2).
    img = Image.new("RGB", (900, 600), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    x_cols = [100, 300, 550, 800]
    y_rows = [100, 180, 260, 340]
    for y in y_rows:
        draw.line([(x_cols[0], y), (x_cols[-1], y)], fill=(0, 0, 0), width=3)
    # Full vertical borders at col 0, 1, 3; col 2 divider starts ONLY at row 1 (merged in row 0).
    for x in (x_cols[0], x_cols[1], x_cols[3]):
        draw.line([(x, y_rows[0]), (x, y_rows[-1])], fill=(0, 0, 0), width=3)
    draw.line([(x_cols[2], y_rows[1]), (x_cols[2], y_rows[-1])], fill=(0, 0, 0), width=3)

    page = PageImage(
        page_number=1,
        image_index=0,
        image=img,
        width=img.width,
        height=img.height,
        source_mode="render",
    )
    grids = detect_bordered_tables(page)
    assert len(grids) == 1
    assert (0, 1, 3) in grids[0].horizontal_merges

    # Normal single-spaced prose lines must NOT trigger borderless table detection.
    prose_tokens = [
        OcrToken("This", 80, 100, 130, 120, 0.99),
        OcrToken("is", 140, 100, 160, 120, 0.99),
        OcrToken("prose", 170, 100, 240, 120, 0.99),
        OcrToken("Another", 80, 140, 170, 160, 0.99),
        OcrToken("normal", 180, 140, 260, 160, 0.99),
        OcrToken("sentence", 270, 140, 370, 160, 0.99),
        OcrToken("Third", 80, 180, 145, 200, 0.99),
        OcrToken("paragraph", 155, 180, 275, 200, 0.99),
        OcrToken("line", 285, 180, 330, 200, 0.99),
    ]
    assert detect_borderless_tables(page, prose_tokens, existing_grids=[]) == []

    # Tiny image guard returns empty cleanly
    tiny = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (30, 30), (255, 255, 255)),
        width=30,
        height=30,
        source_mode="render",
    )
    assert detect_bordered_tables(tiny) == []


def test_light_gray_borders_thin_cell_filter_and_monotonic_borderless_bounds() -> None:
    from pdf_table_extractor.cv_tables import _filter_close_coords

    # 1. Thin-cell filter compares against last kept coordinate and preserves outer edge.
    assert _filter_close_coords([0, 5, 10, 15, 20, 100], min_gap=10) == [0, 10, 20, 100]
    assert _filter_close_coords([0, 50, 96, 100], min_gap=10) == [0, 50, 100]

    # 2. Light-gray table borders (#D9D9D9 / #E0E0E0) are detected as bordered grids.
    img = Image.new("RGB", (900, 600), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    xs = [100, 350, 600, 800]
    ys = [100, 170, 240, 310]
    gray_border = (217, 217, 217)  # #D9D9D9 (Excel / Google Sheets default)
    for y in ys:
        draw.line([(xs[0], y), (xs[-1], y)], fill=gray_border, width=2)
    for x in xs:
        draw.line([(x, ys[0]), (x, ys[-1])], fill=gray_border, width=2)

    page = PageImage(1, 0, img, img.width, img.height, "render")
    grids = detect_bordered_tables(page)
    assert len(grids) == 1
    assert (grids[0].num_rows, grids[0].num_cols) == (3, 3)

    # 3. Slightly overlapping vertical text boxes still produce strictly monotonic row_bounds.
    blank = PageImage(1, 0, Image.new("RGB", (1000, 800), (255, 255, 255)), 1000, 800, "render")
    overlapping_tokens = [
        OcrToken("A1", 100, 100, 160, 130, 0.99),
        OcrToken("B1", 500, 100, 560, 130, 0.99),
        OcrToken("A2", 100, 128, 160, 158, 0.99),
        OcrToken("B2", 500, 128, 560, 158, 0.99),
        OcrToken("A3", 100, 156, 160, 186, 0.99),
        OcrToken("B3", 500, 156, 560, 186, 0.99),
    ]
    b_grids = detect_borderless_tables(blank, overlapping_tokens, existing_grids=[])
    assert len(b_grids) == 1
    rb = b_grids[0].row_bounds
    assert all(rb[i] < rb[i + 1] for i in range(len(rb) - 1))
