"""Unit tests for the native OpenCV bordered & borderless table detector."""

from __future__ import annotations

from PIL import Image, ImageDraw

from pdf_table_extractor.cv_tables import (
    DetectedGrid,
    OcrToken,
    build_roi_scoped_table_grid,
    detect_bordered_tables,
    detect_borderless_tables,
    filter_bordered_grids_by_layout,
    has_suspicious_digital_bordered_grid,
    is_valid_roi_bordered_grid,
    map_tokens_to_table,
)
from pdf_table_extractor.layout import LayoutRegion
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


def test_detect_bordered_tables_gray_passthrough_bisect_and_subrow_shortcuts() -> None:
    """Verify page.gray/explicit gray passthrough, bisect boundary tie-breaks, and RTL/ASCII
    token joining shortcuts preserve exact grid and cell outputs.
    """
    import numpy as np

    from pdf_table_extractor.cv_tables import (
        _find_cell_index,
        _join_cell_tokens,
        _try_split_implicit_subrows,
    )

    # 1. detect_bordered_tables matches identically across RGB, page.gray, and explicit gray=.
    img = render_table_page_image(
        [
            {
                "y_start": 180,
                "col_widths": [300, 260, 260],
                "rows": [
                    ["Item", "Qty", "Price"],
                    ["Widget", "10", "$100"],
                    ["Gadget", "5", "$250"],
                ],
            }
        ],
        title="Grayscale Passthrough",
    )
    gray_arr = np.asarray(img.convert("L"), dtype=np.uint8)
    page_rgb = PageImage(
        page_number=1,
        image_index=0,
        image=img,
        width=img.width,
        height=img.height,
        source_mode="render",
    )
    page_gray = PageImage(
        page_number=1,
        image_index=0,
        image=Image.fromarray(gray_arr, mode="L"),
        width=img.width,
        height=img.height,
        source_mode="render",
        gray=gray_arr,
        render_dpi=200,
    )
    g_rgb = detect_bordered_tables(page_rgb)
    g_auto = detect_bordered_tables(page_gray)
    g_explicit = detect_bordered_tables(page_rgb, gray=gray_arr)
    assert len(g_rgb) == 1
    assert g_auto == g_rgb
    assert g_explicit == g_rgb

    # 2. _find_cell_index bisect preserves lower-cell tie-break and None out-of-bounds behavior.
    bounds = (10, 50, 100, 200)
    assert _find_cell_index(5.0, bounds) is None
    assert _find_cell_index(10.0, bounds) == 0
    assert _find_cell_index(50.0, bounds) == 0  # interior tie -> lower cell
    assert _find_cell_index(50.1, bounds) == 1
    assert _find_cell_index(100.0, bounds) == 1  # interior tie -> lower cell
    assert _find_cell_index(200.0, bounds) == 2
    assert _find_cell_index(250.0, bounds) is None

    # 3. _try_split_implicit_subrows single-line early exit leaves single-line rows untouched.
    single_line_cells = [
        [OcrToken("2026-01-01", 10, 10, 90, 24, 0.99)],
        [OcrToken("$100.00", 120, 10, 190, 24, 0.99)],
    ]
    assert _try_split_implicit_subrows(single_line_cells, 10, 30, (0, 100, 200), 200, 100) is None

    # 4. _join_cell_tokens ASCII fast path vs mixed RTL+ASCII bidi preservation.
    ascii_tokens = [
        OcrToken("Hello", 10, 10, 60, 24, 0.99),
        OcrToken("World", 70, 10, 120, 24, 0.99),
    ]
    assert _join_cell_tokens(ascii_tokens, rtl=False) == "Hello World"
    assert _join_cell_tokens(ascii_tokens, rtl=True) == "Hello World"

    mixed_rtl_tokens = [
        OcrToken("100", 10, 10, 40, 24, 0.99),
        OcrToken("שלום", 80, 10, 140, 24, 0.99),
    ]
    # Majority RTL characters -> right-to-left token ordering ("שלום 100").
    assert _join_cell_tokens(mixed_rtl_tokens, rtl=True) == "שלום 100"

    # 5. Slightly skewed (~0.40 deg) wide bordered table detects all horizontal rules cleanly.
    wide_img = render_table_page_image(
        [
            {
                "y_start": 180,
                "col_widths": [420, 420, 420, 360],
                "rows": [
                    ["Product", "Category", "Qty", "Total"],
                    ["Laptop", "Electronics", "4", "3200"],
                    ["Keyboard", "Peripherals", "10", "1800"],
                    ["Support", "Services", "1", "2500"],
                ],
            }
        ],
        width=1850,
        height=900,
    )
    tilted = wide_img.rotate(0.40, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    tilted_page = PageImage(
        page_number=1,
        image_index=0,
        image=tilted,
        width=tilted.width,
        height=tilted.height,
        source_mode="render",
    )
    tilted_grids = detect_bordered_tables(tilted_page)
    assert len(tilted_grids) == 1
    assert len(tilted_grids[0].row_bounds) - 1 == 4
    assert len(tilted_grids[0].col_bounds) - 1 == 4


def test_detect_bordered_tables_cv16u_overflow_falls_back_to_cv32s(
    monkeypatch: object,
) -> None:
    """When cv2.getNumThreads() <= 2 and grid_mask has > 65,535 connected components,
    CV_16U raises cv2.error; detect_bordered_tables must fall back cleanly to CV_32S.
    """
    import cv2
    import numpy as np
    import pytest

    from pdf_table_extractor import cv_tables

    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # Build a synthetic line mask with 260x260 = 67,600 disconnected 3x3 components (after
    # _KERNEL_3X3 dilation) plus a clean 3x3 bordered table on the right side.
    h, w = 1060, 1340
    h_mask = np.zeros((h, w), dtype=np.uint8)
    v_mask = np.zeros((h, w), dtype=np.uint8)
    h_mask[1:1041:4, 1:1041:4] = 255

    # Draw a 3x3 grid in x=[1080..1300], y=[100..310]
    ys = (100, 170, 240, 310)
    xs = (1080, 1150, 1220, 1300)
    for y in ys:
        h_mask[y : y + 2, xs[0] : xs[-1] + 1] = 255
    for x in xs:
        v_mask[ys[0] : ys[-1] + 1, x : x + 2] = 255

    # Sanity-check that CV_16U actually overflows on this mask on OpenCV 4.x/5.x.
    k3 = np.ones((3, 3), dtype=np.uint8)
    grid_mask = cv2.bitwise_or(cv2.dilate(h_mask, k3), cv2.dilate(v_mask, k3))
    with pytest.raises(cv2.error):
        cv2.connectedComponentsWithStats(grid_mask, connectivity=8, ltype=cv2.CV_16U)

    monkeypatch.setattr(cv_tables, "_build_line_masks", lambda _gray: (h_mask, v_mask))
    blank_gray = np.full((h, w), 255, dtype=np.uint8)
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.fromarray(blank_gray, mode="L"),
        width=w,
        height=h,
        source_mode="render",
        gray=blank_gray,
    )

    orig_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        grids = detect_bordered_tables(page)
    finally:
        cv2.setNumThreads(orig_threads)

    assert len(grids) == 1
    assert len(grids[0].row_bounds) - 1 == 3
    assert len(grids[0].col_bounds) - 1 == 3


def test_colored_status_column_preserves_exact_column_boundary() -> None:
    """Solid dark green/red filled cells must not shift column dividers into the cell center."""
    w, h = 1600, 2000
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    xs = [460, 560, 700, 820, 920, 1020, 1120, 1220]
    ys = [300 + i * 40 for i in range(11)]
    draw.rectangle([xs[0], ys[0], xs[-1], ys[1]], fill=(189, 215, 238))
    for r in range(3, 8):
        draw.rectangle([xs[6], ys[r], xs[7], ys[r + 1]], fill=(0, 155, 58))
    for r in range(8, 10):
        draw.rectangle([xs[6], ys[r], xs[7], ys[r + 1]], fill=(215, 0, 0))
    for y in ys:
        draw.line([(xs[0], y), (xs[-1], y)], fill=(120, 120, 120), width=2)
    for x in xs:
        draw.line([(x, ys[0]), (x, ys[-1])], fill=(120, 120, 120), width=2)

    page = PageImage(1, 0, img, w, h, "render")
    grids = detect_bordered_tables(page)
    assert len(grids) == 1
    g = grids[0]
    assert g.num_cols == 7
    assert g.num_rows == 10
    # Divider between Col 5 and Col 6 must stay at the real border (~1120), not center (~1171).
    assert abs(g.col_bounds[6] - xs[6]) <= 8
    assert (0, 5, 7) not in g.horizontal_merges


def test_rejects_photo_and_dense_chart_false_positive_grids() -> None:
    """High-contrast photos and dense graph-paper plots must not be detected as bordered tables."""
    import numpy as np

    # 1. Equipment-style photo with dark chassis bars and bright interior panels.
    page_arr = np.full((2200, 1700, 3), 255, dtype=np.uint8)
    px, py, pw, ph = 300, 900, 500, 500
    photo = np.full((ph, pw, 3), 50, dtype=np.uint8)
    for r0, r1 in ((28, 150), (180, 320), (350, 472)):
        for c0, c1 in ((28, 150), (180, 320), (350, 472)):
            photo[r0:r1, c0:c1] = 225
    page_arr[py : py + ph, px : px + pw] = photo
    photo_page = PageImage(1, 0, Image.fromarray(page_arr), 1700, 2200, "render")
    assert detect_bordered_tables(photo_page) == []

    # 2. Dense 20x50 gridded chart plot (e.g. Hamburg Wheel-Tracking curve).
    chart_img = Image.new("RGB", (1700, 2200), (255, 255, 255))
    cd = ImageDraw.Draw(chart_img)
    gx1, gy1, gx2, gy2 = 250, 500, 1450, 820
    for x in range(gx1, gx2 + 1, 24):
        cd.line([(x, gy1), (x, gy2)], fill=(200, 200, 200), width=1)
    for y in range(gy1, gy2 + 1, 16):
        cd.line([(gx1, y), (gx2, y)], fill=(200, 200, 200), width=1)
    cd.rectangle([gx1, gy1, gx2, gy2], outline=(40, 40, 40), width=2)
    chart_page = PageImage(2, 0, chart_img, 1700, 2200, "render")
    assert detect_bordered_tables(chart_page) == []


def test_map_tokens_rejects_single_cell_and_sparse_noise_grids() -> None:
    """Degenerate 1-cell and ultra-sparse low-confidence noise grids return None."""
    from pdf_table_extractor.cv_tables import DetectedGrid

    blank = PageImage(1, 0, Image.new("RGB", (1200, 1000), (255, 255, 255)), 1200, 1000, "render")
    grid_5x5 = DetectedGrid(
        x1=100,
        y1=100,
        x2=600,
        y2=400,
        row_bounds=(100, 160, 220, 280, 340, 400),
        col_bounds=(100, 200, 300, 400, 500, 600),
    )

    # Single stray OCR token in a 5x5 grid -> rejected as false positive.
    assert (
        map_tokens_to_table(
            grid_5x5,
            [OcrToken("ARIS", 120, 120, 180, 145, 0.62)],
            blank,
            table_index=1,
            backend_name="opencv",
        )
        is None
    )

    # 2 low-confidence noise tokens in a 25-cell coarse chart grid (8% fill, conf < 0.75) -> None.
    assert (
        map_tokens_to_table(
            grid_5x5,
            [
                OcrToken("883", 120, 120, 160, 142, 0.55),
                OcrToken("O", 520, 355, 540, 378, 0.52),
            ],
            blank,
            table_index=1,
            backend_name="opencv",
        )
        is None
    )

    # Legitimate 1-row multi-column spillover continuation (2+ populated cells) -> preserved.
    grid_1x3 = DetectedGrid(
        x1=100,
        y1=100,
        x2=700,
        y2=160,
        row_bounds=(100, 160),
        col_bounds=(100, 300, 500, 700),
    )
    tbl = map_tokens_to_table(
        grid_1x3,
        [
            OcrToken("2026-01-06", 120, 118, 250, 142, 0.98),
            OcrToken("Pharmacy", 320, 118, 450, 142, 0.97),
            OcrToken("$12.75", 520, 118, 620, 142, 0.99),
        ],
        blank,
        table_index=1,
        backend_name="opencv",
    )
    assert tbl is not None
    assert tbl.rows == [["2026-01-06", "Pharmacy", "$12.75"]]


def test_map_tokens_rebalances_border_straddling_overflow_tokens() -> None:
    """Tokens physically crossing a vertical divider into an empty active cell rebalance cleanly."""
    from pdf_table_extractor.cv_tables import DetectedGrid

    blank = PageImage(1, 0, Image.new("RGB", (1000, 800), (255, 255, 255)), 1000, 800, "render")
    grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=700,
        y2=400,
        row_bounds=(100, 160, 220, 280, 340, 400),
        col_bounds=(100, 220, 340, 500, 700),
        horizontal_merges=((0, 2, 4),),
    )
    tokens = [
        # Row 0: merged super-header "RCH" spanning cols 2..4
        OcrToken("RCH", 480, 118, 540, 142, 1.0),
        # Row 1: "TSR Sample" overflows Col 0->1 ("Sample" crosses x=220 by 35% with cx=210 < 220)
        OcrToken("TSR", 110, 178, 160, 202, 1.0),
        OcrToken("Sample", 168, 178, 252, 202, 1.0),
        OcrToken("Past", 355, 178, 415, 202, 1.0),
        OcrToken("Deformation", 520, 178, 660, 202, 1.0),
        # Rows 2-4: "75% 3800" overflows Col 1->2 ("3800" crosses x=340 by 38% with cx=330 < 340)
        OcrToken("1.40%", 120, 238, 195, 262, 1.0),
        OcrToken("75%", 228, 238, 278, 262, 1.0),
        OcrToken("3800", 290, 238, 370, 262, 1.0),
        OcrToken("10 mm", 540, 238, 620, 262, 1.0),
        OcrToken("1.60%", 120, 298, 195, 322, 1.0),
        OcrToken("66%", 228, 298, 278, 322, 1.0),
        OcrToken("6100", 290, 298, 370, 322, 1.0),
        OcrToken("10 mm", 540, 298, 620, 322, 1.0),
        OcrToken("1.80%", 120, 358, 195, 382, 1.0),
        OcrToken("65%", 228, 358, 278, 382, 1.0),
        OcrToken("6100", 290, 358, 370, 382, 1.0),
        OcrToken("8 mm", 545, 358, 615, 382, 1.0),
    ]
    tbl = map_tokens_to_table(grid, tokens, blank, table_index=1, backend_name="opencv")
    assert tbl is not None
    assert tbl.rows == [
        ["", "", "RCH", ""],
        ["TSR", "Sample", "Past", "Deformation"],
        ["1.40%", "75%", "3800", "10 mm"],
        ["1.60%", "66%", "6100", "10 mm"],
        ["1.80%", "65%", "6100", "8 mm"],
    ]

    # Guardrail: slight 3px border touch or wrapped multi-line prose cell must NOT spill!
    guard_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=600,
        y2=280,
        row_bounds=(100, 160, 280),
        col_bounds=(100, 350, 600),
    )
    guard_tokens = [
        OcrToken("Item", 115, 118, 175, 140, 1.0),
        OcrToken("Notes", 370, 118, 440, 140, 1.0),
        # Row 1: two wrapped lines where line 1 slightly touches border (+3px) and col 1 is empty
        OcrToken("Widget", 115, 178, 220, 200, 1.0),
        OcrToken("ProMax", 230, 178, 353, 200, 1.0),
        OcrToken("Details", 115, 220, 210, 242, 1.0),
    ]
    guard_tbl = map_tokens_to_table(
        guard_grid, guard_tokens, blank, table_index=1, backend_name="opencv"
    )
    assert guard_tbl is not None
    assert guard_tbl.rows[1] == ["Widget ProMax Details", ""]


def test_build_roi_scoped_table_grid_preserves_booktabs_header_across_single_col_subheader() -> (
    None
):
    """Booktabs-style table with 1-col subheaders keeps header row and all 8 rows inside ROI."""
    page = PageImage(1, 0, Image.new("RGB", (1200, 1000), (255, 255, 255)), 1200, 1000, "render")
    col_x = [(100, 260), (400, 500), (620, 720), (840, 950)]
    y_rows = [120, 160, 200, 240, 280, 320, 360, 400]
    row_h = 22

    tokens: list[OcrToken] = [
        # Row 0: 4-col header
        OcrToken("Account", col_x[0][0], y_rows[0], col_x[0][1], y_rows[0] + row_h, 1.0),
        OcrToken("Q1", col_x[1][0], y_rows[0], col_x[1][1], y_rows[0] + row_h, 1.0),
        OcrToken("Q2", col_x[2][0], y_rows[0], col_x[2][1], y_rows[0] + row_h, 1.0),
        OcrToken("Total", col_x[3][0], y_rows[0], col_x[3][1], y_rows[0] + row_h, 1.0),
        # Row 1: 1-col subheader
        OcrToken("Revenues", col_x[0][0], y_rows[1], col_x[0][1], y_rows[1] + row_h, 1.0),
        # Rows 2..4: 3 data rows (4 cols)
        OcrToken("Sales", col_x[0][0], y_rows[2], col_x[0][1], y_rows[2] + row_h, 1.0),
        OcrToken("100", col_x[1][0], y_rows[2], col_x[1][1], y_rows[2] + row_h, 1.0),
        OcrToken("120", col_x[2][0], y_rows[2], col_x[2][1], y_rows[2] + row_h, 1.0),
        OcrToken("220", col_x[3][0], y_rows[2], col_x[3][1], y_rows[2] + row_h, 1.0),
        OcrToken("Services", col_x[0][0], y_rows[3], col_x[0][1], y_rows[3] + row_h, 1.0),
        OcrToken("40", col_x[1][0], y_rows[3], col_x[1][1], y_rows[3] + row_h, 1.0),
        OcrToken("50", col_x[2][0], y_rows[3], col_x[2][1], y_rows[3] + row_h, 1.0),
        OcrToken("90", col_x[3][0], y_rows[3], col_x[3][1], y_rows[3] + row_h, 1.0),
        OcrToken("Other", col_x[0][0], y_rows[4], col_x[0][1], y_rows[4] + row_h, 1.0),
        OcrToken("10", col_x[1][0], y_rows[4], col_x[1][1], y_rows[4] + row_h, 1.0),
        OcrToken("15", col_x[2][0], y_rows[4], col_x[2][1], y_rows[4] + row_h, 1.0),
        OcrToken("25", col_x[3][0], y_rows[4], col_x[3][1], y_rows[4] + row_h, 1.0),
        # Row 5: 1-col subheader
        OcrToken("Expenses", col_x[0][0], y_rows[5], col_x[0][1], y_rows[5] + row_h, 1.0),
        # Rows 6..7: 2 data rows (4 cols)
        OcrToken("Payroll", col_x[0][0], y_rows[6], col_x[0][1], y_rows[6] + row_h, 1.0),
        OcrToken("60", col_x[1][0], y_rows[6], col_x[1][1], y_rows[6] + row_h, 1.0),
        OcrToken("65", col_x[2][0], y_rows[6], col_x[2][1], y_rows[6] + row_h, 1.0),
        OcrToken("125", col_x[3][0], y_rows[6], col_x[3][1], y_rows[6] + row_h, 1.0),
        OcrToken("Rent", col_x[0][0], y_rows[7], col_x[0][1], y_rows[7] + row_h, 1.0),
        OcrToken("20", col_x[1][0], y_rows[7], col_x[1][1], y_rows[7] + row_h, 1.0),
        OcrToken("20", col_x[2][0], y_rows[7], col_x[2][1], y_rows[7] + row_h, 1.0),
        OcrToken("40", col_x[3][0], y_rows[7], col_x[3][1], y_rows[7] + row_h, 1.0),
    ]

    # Global detect_borderless_tables drops the header row (and trailing 2-row block).
    global_grids = detect_borderless_tables(page, tokens, existing_grids=[])
    assert len(global_grids) == 1
    assert global_grids[0].num_rows == 3

    rx1, ry1, rx2, ry2 = 90, 110, 970, 440
    roi_grid = build_roi_scoped_table_grid(tokens, rx1, ry1, rx2, ry2)
    assert roi_grid is not None
    assert roi_grid.is_borderless is True
    assert roi_grid.num_cols == 4
    assert roi_grid.num_rows == 8
    assert roi_grid.row_bounds[0] <= y_rows[0]
    assert roi_grid.row_bounds[1] >= y_rows[0] + row_h
    assert roi_grid.col_bounds[0] >= rx1
    assert roi_grid.col_bounds[-1] <= rx2
    assert roi_grid.row_bounds[0] >= ry1
    assert roi_grid.row_bounds[-1] <= ry2
    assert all(a < b for a, b in zip(roi_grid.col_bounds, roi_grid.col_bounds[1:], strict=False))
    assert all(a < b for a, b in zip(roi_grid.row_bounds, roi_grid.row_bounds[1:], strict=False))

    tbl = map_tokens_to_table(roi_grid, tokens, page, table_index=1, backend_name="opencv")
    assert tbl is not None
    assert tbl.rows[0] == ["Account", "Q1", "Q2", "Total"]
    assert tbl.rows[1] == ["Revenues", "", "", ""]
    assert tbl.rows[5] == ["Expenses", "", "", ""]
    assert tbl.rows[7] == ["Rent", "20", "20", "40"]


def test_build_roi_scoped_table_grid_rejects_single_column_prose() -> None:
    """Single-column prose lines inside an ROI return None instead of a degenerate grid."""
    prose_tokens = [
        OcrToken("First", 100, 100, 150, 120, 1.0),
        OcrToken("line", 158, 100, 198, 120, 1.0),
        OcrToken("of", 206, 100, 226, 120, 1.0),
        OcrToken("prose", 234, 100, 290, 120, 1.0),
        OcrToken("Second", 100, 130, 170, 150, 1.0),
        OcrToken("line", 178, 130, 218, 150, 1.0),
        OcrToken("here", 226, 130, 270, 150, 1.0),
        OcrToken("Third", 100, 160, 155, 180, 1.0),
        OcrToken("sentence", 163, 160, 245, 180, 1.0),
        OcrToken("Fourth", 100, 190, 165, 210, 1.0),
        OcrToken("paragraph", 173, 190, 270, 210, 1.0),
        OcrToken("Fifth", 100, 220, 148, 240, 1.0),
        OcrToken("line", 156, 220, 196, 240, 1.0),
    ]
    assert build_roi_scoped_table_grid(prose_tokens, 90, 90, 600, 300) is None
    assert build_roi_scoped_table_grid([], 90, 90, 600, 300) is None
    assert build_roi_scoped_table_grid(prose_tokens, 600, 90, 600, 300) is None


def test_filter_bordered_grids_by_layout_asymmetric_veto() -> None:
    """Picture overlap vetoes false bordered grids unless corroborated by a table region."""
    # Grid 0: 200x200 box (area 40,000), overlapped 85% by picture (score=0.90), no table overlap.
    grid_chart = DetectedGrid(
        x1=100,
        y1=100,
        x2=300,
        y2=300,
        row_bounds=(100, 200, 300),
        col_bounds=(100, 200, 300),
    )
    # Grid 1: 200x200 box, overlapped 60% by picture and 70% by table -> corroborated, kept.
    grid_both = DetectedGrid(
        x1=400,
        y1=100,
        x2=600,
        y2=300,
        row_bounds=(100, 200, 300),
        col_bounds=(400, 500, 600),
    )
    # Grid 2: small 2-col grid with zero table detection and zero picture detection -> kept.
    grid_unmatched = DetectedGrid(
        x1=100,
        y1=400,
        x2=300,
        y2=500,
        row_bounds=(400, 450, 500),
        col_bounds=(100, 200, 300),
    )

    pictures = [
        # 170x200 = 34,000 / 40,000 = 0.85 overlap on grid_chart
        LayoutRegion(label="picture", score=0.90, x1=100.0, y1=100.0, x2=270.0, y2=300.0),
        # 120x200 = 24,000 / 40,000 = 0.60 overlap on grid_both
        LayoutRegion(label="picture", score=0.80, x1=400.0, y1=100.0, x2=520.0, y2=300.0),
    ]
    tables = [
        # 140x200 = 28,000 / 40,000 = 0.70 overlap on grid_both
        LayoutRegion(label="table", score=0.88, x1=400.0, y1=100.0, x2=540.0, y2=300.0),
    ]

    kept = filter_bordered_grids_by_layout(
        [grid_chart, grid_both, grid_unmatched],
        table_regions=tables,
        picture_regions=pictures,
    )
    assert kept == [grid_both, grid_unmatched]


def test_is_valid_roi_bordered_grid_rejects_shaded_header_banner() -> None:
    """ROI bordered grid guard rejects 1-row / low-height shaded header banners."""
    banner_grid = DetectedGrid(
        x1=50,
        y1=100,
        x2=850,
        y2=164,
        row_bounds=(100, 164),
        col_bounds=(50, 300, 600, 850),
    )
    assert is_valid_roi_bordered_grid(banner_grid, roi_height=472) is False

    full_grid = DetectedGrid(
        x1=50,
        y1=100,
        x2=850,
        y2=460,
        row_bounds=(100, 172, 244, 316, 388, 460),
        col_bounds=(50, 300, 600, 850),
    )
    assert is_valid_roi_bordered_grid(full_grid, roi_height=472) is True


def test_has_suspicious_digital_bordered_grid() -> None:
    """Digital bordered gate flags 1-row header bars and ultra-sparse gridded charts."""
    # 1. 1-row shaded header bar -> True
    banner_grid = DetectedGrid(
        x1=50,
        y1=100,
        x2=850,
        y2=160,
        row_bounds=(100, 160),
        col_bounds=(50, 300, 600, 850),
    )
    banner_tokens = [
        OcrToken("ColA", 70, 115, 130, 140, 1.0),
        OcrToken("ColB", 320, 115, 380, 140, 1.0),
        OcrToken("ColC", 620, 115, 680, 140, 1.0),
    ]
    assert has_suspicious_digital_bordered_grid([banner_grid], banner_tokens) is True

    # 2. 5x6 gridded chart with only 3 populated cells (fill = 3/30 = 0.10 < 0.25) -> True
    chart_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=700,
        y2=600,
        row_bounds=(100, 200, 300, 400, 500, 600),
        col_bounds=(100, 200, 300, 400, 500, 600, 700),
    )
    chart_tokens = [
        OcrToken("10", 120, 130, 150, 155, 1.0),
        OcrToken("20", 320, 230, 350, 255, 1.0),
        OcrToken("30", 520, 430, 550, 455, 1.0),
    ]
    assert has_suspicious_digital_bordered_grid([chart_grid], chart_tokens) is True

    # 3. Clean 7x4 digital table with 24/28 populated cells (fill = 24/28 = 0.857) -> False
    clean_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=500,
        y2=450,
        row_bounds=(100, 150, 200, 250, 300, 350, 400, 450),
        col_bounds=(100, 200, 300, 400, 500),
    )
    clean_tokens: list[OcrToken] = []
    for r in range(7):
        for c in range(4):
            if r == 6 and c < 4:
                continue  # leave last row empty -> 6 * 4 = 24 populated out of 28
            x1 = 100 + c * 100 + 15
            y1 = 100 + r * 50 + 12
            clean_tokens.append(OcrToken(f"v{r}{c}", x1, y1, x1 + 40, y1 + 20, 1.0))
    assert has_suspicious_digital_bordered_grid([clean_grid], clean_tokens) is False


def test_borderless_prose_filter_rejects_newsletters_and_preserves_real_tables() -> None:
    """Borderless wrapped-prose filter rejects 2-3 col newsletters/articles/sidebars while
    preserving wide >=4-col spec/bitfield tables, 2-3 col numeric/invoice blocks, bordered
    tables, and layout-backed Table ROIs (filter_borderless_prose=False).
    """
    from PIL import Image

    from pdf_table_extractor.models import PageImage

    page_w, page_h = 1000, 1200
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (page_w, page_h), (255, 255, 255)),
        width=page_w,
        height=page_h,
        source_mode="image",
    )

    def _tokens_for_grid(
        grid: DetectedGrid, matrix: list[list[str]], *, pad: float = 8.0
    ) -> list[OcrToken]:
        toks: list[OcrToken] = []
        for r, row in enumerate(matrix):
            y1 = float(grid.row_bounds[r] + 10)
            y2 = y1 + 18.0
            for c, txt in enumerate(row):
                if not txt:
                    continue
                x1 = float(grid.col_bounds[c] + pad)
                x2 = float(grid.col_bounds[c + 1] - pad)
                toks.append(OcrToken(txt, x1, y1, x2, y2, 0.99))
        return toks

    # 1. Wide 2-col wrapped-prose article (w_norm = 0.80 >= 0.60) -> REJECTED.
    article_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=900,
        y2=400,
        row_bounds=tuple(100 + i * 50 for i in range(7)),
        col_bounds=(100, 480, 900),
        is_borderless=True,
    )
    article_rows = [
        ["The quarterly report discusses how", "Recent studies continue to demonstrate"],
        ["market volatility affected regional", "that careful liquidity management helps"],
        ["operating margins across several", "protect portfolios from unexpected"],
        ["industrial sectors during the", "macroeconomic downturns throughout the"],
        ["second half of the fiscal year.", "entire business cycle and beyond."],
        ["Management expects steady growth.", "Analysts remain broadly optimistic."],
    ]
    article_toks = _tokens_for_grid(article_grid, article_rows, pad=25.0)
    assert (
        map_tokens_to_table(article_grid, article_toks, page, table_index=1, backend_name="opencv")
        is None
    )
    # Same candidate via detect_borderless_tables() -> map_tokens_to_table() is also rejected.
    detected_article = detect_borderless_tables(page, article_toks, [])
    assert detected_article, "Expected detect_borderless_tables to see the 2-col alignment"
    for g in detected_article:
        assert (
            map_tokens_to_table(g, article_toks, page, table_index=1, backend_name="opencv") is None
        )

    # 2. Narrower 5x3 newsletter + sidebar (w_norm = 0.49, 0.42 <= w_norm < 0.60) -> REJECTED.
    news_grid = DetectedGrid(
        x1=440,
        y1=400,
        x2=930,
        y2=650,
        row_bounds=tuple(400 + i * 50 for i in range(6)),
        col_bounds=(440, 620, 740, 930),
        is_borderless=True,
    )
    news_rows = [
        ["Transfer Research", "", "SPOTLIGHT"],
        ["(STTR) program", "", "3 New Resource"],
        ["supports the work", "", "Enhances Tools"],
        ["development and", "", "4 NIAAA Expands"],
        ["commercialization of", "", "Factsheet News"],
    ]
    news_toks = _tokens_for_grid(news_grid, news_rows)
    assert (
        map_tokens_to_table(news_grid, news_toks, page, table_index=1, backend_name="opencv")
        is None
    )

    # 3. Exemption A: 6-col borderless RFC bit-field table (5 compact cols + wrapped Description
    #    column with lowercase continuations, w_norm = 0.75) -> PRESERVED.
    rfc_grid = DetectedGrid(
        x1=110,
        y1=400,
        x2=860,
        y2=880,
        row_bounds=tuple(400 + i * 60 for i in range(9)),
        col_bounds=(110, 180, 250, 320, 390, 460, 860),
        is_borderless=True,
    )
    rfc_rows = [
        ["0", "0", "1", "0", "0", "Unused."],
        ["0", "0", "1", "0", "1", "The Gregorian time-based UUID specified in"],
        ["0", "0", "1", "0", "2", "this document for timestamp ordering."],
        ["0", "0", "1", "0", "3", "Reserved for DCE Security version, with"],
        ["0", "0", "1", "0", "4", "embedded POSIX UUIDs specified here."],
        ["0", "0", "1", "0", "5", "The name-based version specified in this"],
        ["0", "0", "1", "0", "6", "document that uses MD5 hashing rules."],
        ["0", "0", "1", "0", "7", "Reserved for future UUID definition."],
    ]
    rfc_tbl = map_tokens_to_table(
        rfc_grid, _tokens_for_grid(rfc_grid, rfc_rows), page, table_index=1, backend_name="opencv"
    )
    assert rfc_tbl is not None
    assert len(rfc_tbl.rows) == 8
    assert rfc_tbl.num_columns == 6

    # 4. Exemption B: 5x2 financial/invoice subtotal block (w_norm = 0.49 < 0.60) with wrapped
    #    lowercase labels + numeric/currency column -> PRESERVED.
    inv_grid = DetectedGrid(
        x1=420,
        y1=700,
        x2=910,
        y2=950,
        row_bounds=tuple(700 + i * 50 for i in range(6)),
        col_bounds=(420, 740, 910),
        is_borderless=True,
    )
    inv_rows = [
        ["auf Betrag von frs.", "207.30"],
        ["netto rabatt abzug", "3393.40"],
        ["warenumsatz steuer", "136.--"],
        ["spesen verpackung", "45.--"],
        ["restbetrag netto", "3074.40"],
    ]
    inv_tbl = map_tokens_to_table(
        inv_grid, _tokens_for_grid(inv_grid, inv_rows), page, table_index=1, backend_name="opencv"
    )
    assert inv_tbl is not None
    assert len(inv_tbl.rows) == 5
    assert inv_tbl.num_columns == 2

    # 5. Bordered tables (is_borderless=False) and layout-backed Table ROIs
    #    (filter_borderless_prose=False) are never dropped by the borderless prose filter.
    bordered_article = DetectedGrid(
        x1=article_grid.x1,
        y1=article_grid.y1,
        x2=article_grid.x2,
        y2=article_grid.y2,
        row_bounds=article_grid.row_bounds,
        col_bounds=article_grid.col_bounds,
        is_borderless=False,
    )
    assert (
        map_tokens_to_table(
            bordered_article, article_toks, page, table_index=1, backend_name="opencv"
        )
        is not None
    )
    assert (
        map_tokens_to_table(
            article_grid,
            article_toks,
            page,
            table_index=1,
            backend_name="opencv",
            filter_borderless_prose=False,
        )
        is not None
    )


def test_build_roi_scoped_table_grid_compensates_inflated_native_loose_heights() -> None:
    """Compact digital borderless tables with tall PDFium loose=True EM boxes still split cleanly
    when `tight_native_gaps=True`, while single-column prose stays rejected.
    """
    page = PageImage(1, 0, Image.new("RGB", (1200, 1000), (255, 255, 255)), 1200, 1000, "render")
    # Simulate 1.8x inflated loose=True font boxes (height=42px) in a 700px ROI:
    # standard gap_thr = max(42 * 1.6, 700 * 0.03) = 67.2px swallows 52px column gaps,
    # whereas tight_native_gaps compensates for EM height (~max(42 * 0.95, 700 * 0.025) = 39.9px).
    row_h = 42
    y_rows = [120, 175, 230, 285]
    # Col 0: [120..260] (10px word space), 52px gap -> Col 1: [312..440], 52px -> Col 2: [492..610]
    tokens: list[OcrToken] = []
    data = [
        ("Item", "Name", "Qty", "Price"),
        ("Blue", "Widget", "12", "19,50"),
        ("Red", "Gadget", "8", "42,00"),
        ("Green", "Sensor", "3", "105,25"),
    ]
    for y, (w1, w2, c1, c2) in zip(y_rows, data, strict=True):
        tokens.extend(
            [
                OcrToken(w1, 120, y, 185, y + row_h, 1.0),
                OcrToken(w2, 195, y, 260, y + row_h, 1.0),
                OcrToken(c1, 312, y, 440, y + row_h, 1.0),
                OcrToken(c2, 492, y, 610, y + row_h, 1.0),
            ]
        )

    rx1, ry1, rx2, ry2 = 100, 100, 800, 350
    assert build_roi_scoped_table_grid(tokens, rx1, ry1, rx2, ry2) is None

    grid = build_roi_scoped_table_grid(tokens, rx1, ry1, rx2, ry2, tight_native_gaps=True)
    assert grid is not None
    assert grid.num_cols == 3
    assert grid.num_rows == 4
    tbl = map_tokens_to_table(grid, tokens, page, table_index=1, backend_name="opencv")
    assert tbl is not None
    assert tbl.rows == [
        ["Item Name", "Qty", "Price"],
        ["Blue Widget", "12", "19,50"],
        ["Red Gadget", "8", "42,00"],
        ["Green Sensor", "3", "105,25"],
    ]

    # Guardrail: single-column prose with normal inter-word spaces (10px) is still rejected.
    prose_tokens = [
        OcrToken("First", 120, 120, 180, 162, 1.0),
        OcrToken("line", 190, 120, 240, 162, 1.0),
        OcrToken("of", 250, 120, 275, 162, 1.0),
        OcrToken("prose", 285, 120, 355, 162, 1.0),
        OcrToken("Second", 120, 175, 200, 217, 1.0),
        OcrToken("line", 210, 175, 260, 217, 1.0),
        OcrToken("continues", 270, 175, 375, 217, 1.0),
    ]
    assert (
        build_roi_scoped_table_grid(prose_tokens, rx1, ry1, rx2, ry2, tight_native_gaps=True)
        is None
    )


def test_detect_borderless_tables_recovers_columns_when_summary_row_bridges_gutter() -> None:
    """A single spanning subtotal/tax row bridging columns 1–2 must not collapse `_merge_x_bands`
    and drop the entire borderless table (real-world Korean receipt regression).
    """
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (1096, 1500), "white"),
        width=1096,
        height=1500,
        source_mode="image",
    )
    # 5 item rows (4 columns) + 1 total row + 1 spanning VAT row that crosses x=386..527.
    tokens = [
        # Row 0..4: 4 clean columns ([84..342], [527..677], [754..789], [886..1045])
        OcrToken("ItemA", 84, 620, 342, 678, 0.99),
        OcrToken("29,000", 527, 620, 677, 678, 0.99),
        OcrToken("1", 755, 620, 786, 678, 0.99),
        OcrToken("29,000", 886, 620, 1045, 678, 0.99),
        OcrToken("ItemB", 86, 670, 386, 728, 0.99),
        OcrToken("14,000", 532, 670, 676, 728, 0.99),
        OcrToken("1", 755, 670, 786, 728, 0.99),
        OcrToken("14,000", 892, 670, 1045, 728, 0.99),
        OcrToken("ItemC", 87, 720, 339, 778, 0.99),
        OcrToken("13,000", 532, 720, 676, 778, 0.99),
        OcrToken("1", 754, 720, 789, 778, 0.99),
        OcrToken("13,000", 893, 720, 1045, 778, 0.99),
        OcrToken("ItemD", 83, 770, 342, 828, 0.99),
        OcrToken("14,000", 534, 770, 676, 828, 0.99),
        OcrToken("1", 754, 770, 789, 828, 0.99),
        OcrToken("14,000", 894, 770, 1045, 828, 0.99),
        OcrToken("Cola", 86, 820, 184, 878, 0.99),
        OcrToken("2,000", 549, 820, 676, 878, 0.99),
        OcrToken("3", 752, 820, 788, 878, 0.99),
        OcrToken("6,000", 909, 820, 1045, 878, 0.99),
        # Total row
        OcrToken("Total", 83, 920, 208, 978, 0.99),
        OcrToken("76,000", 890, 920, 1055, 978, 0.99),
        # Spanning VAT row bridging x=290..721 across Col 1..Col 2
        OcrToken("VAT", 290, 1020, 449, 1078, 0.99),
        OcrToken("TaxableBase", 443, 1020, 721, 1078, 0.99),
        OcrToken("69,094", 886, 1020, 1044, 1078, 0.99),
    ]

    grids = detect_borderless_tables(page, tokens, [])
    assert len(grids) == 1
    assert grids[0].num_cols >= 3
    tbl = map_tokens_to_table(
        grids[0], tokens, page, table_index=1, backend_name="opencv", filter_borderless_prose=True
    )
    assert tbl is not None
    assert len(tbl.rows) == 7
    assert tbl.rows[0][0] == "ItemA"
    assert tbl.rows[0][-1] == "29,000"
    assert tbl.rows[5][-1] == "76,000"


def test_detect_borderless_tables_tight_gutter_closeup_photo_and_prose_guard() -> None:
    """Close-up large-font receipt photos (med_h ~ 46px where 1.8 * med_h > actual column gaps)
    must still detect cleanly aligned multi-column rows while rejecting single-column prose.
    """
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (1200, 1600), "white"),
        width=1200,
        height=1600,
        source_mode="image",
    )
    # 4 receipt item rows modeled on inet_cam_swiss_receipt.jpg (med_h=46, max gap on row 2 = 43px)
    receipt_tokens = [
        OcrToken("2xLatte Macchiato", 197, 592, 504, 638, 0.99),
        OcrToken("à", 544, 592, 574, 638, 0.99),
        OcrToken("4.50", 611, 592, 699, 638, 0.99),
        OcrToken("CHF", 710, 592, 778, 638, 0.99),
        OcrToken("9.00", 836, 592, 918, 638, 0.99),
        OcrToken("1xGloki", 201, 640, 326, 686, 0.99),
        OcrToken("à", 546, 640, 575, 686, 0.99),
        OcrToken("5.00", 610, 640, 697, 686, 0.99),
        OcrToken("CHF", 715, 640, 778, 686, 0.99),
        OcrToken("5.00", 836, 640, 919, 686, 0.99),
        OcrToken("1xSchweinschnitzel", 200, 688, 522, 734, 0.99),
        OcrToken("à", 544, 688, 574, 734, 0.99),
        OcrToken("22.00", 594, 688, 699, 734, 0.99),
        OcrToken("CHF", 717, 688, 779, 734, 0.99),
        OcrToken("22.00", 822, 688, 919, 734, 0.99),
        OcrToken("1xChässpätzli", 201, 736, 432, 782, 0.99),
        OcrToken("à", 549, 736, 576, 782, 0.99),
        OcrToken("18.50", 600, 736, 697, 782, 0.99),
        OcrToken("CHF", 717, 736, 781, 782, 0.99),
        OcrToken("18.50", 826, 736, 921, 782, 0.99),
    ]

    grids = detect_borderless_tables(page, receipt_tokens, [])
    assert len(grids) == 1
    assert grids[0].num_cols >= 3
    tbl = map_tokens_to_table(
        grids[0],
        receipt_tokens,
        page,
        table_index=1,
        backend_name="opencv",
        filter_borderless_prose=True,
    )
    assert tbl is not None
    assert len(tbl.rows) == 4
    assert tbl.rows[0][0] == "2xLatte Macchiato"
    assert tbl.rows[0][-1] == "9.00"
    assert tbl.rows[2][0] == "1xSchweinschnitzel"
    assert tbl.rows[2][-1] == "22.00"

    # Guardrail: large-font running prose with staggered normal word gaps must still yield 0 grids.
    prose_tokens = [
        OcrToken("This", 180, 200, 290, 246, 0.99),
        OcrToken("document", 310, 200, 520, 246, 0.99),
        OcrToken("contains", 540, 200, 740, 246, 0.99),
        OcrToken("ordinary", 760, 200, 940, 246, 0.99),
        OcrToken("paragraphs", 180, 255, 420, 301, 0.99),
        OcrToken("that", 440, 255, 535, 301, 0.99),
        OcrToken("never", 555, 255, 690, 301, 0.99),
        OcrToken("form", 710, 255, 830, 301, 0.99),
        OcrToken("columns", 180, 310, 360, 356, 0.99),
        OcrToken("even", 380, 310, 490, 356, 0.99),
        OcrToken("when", 510, 310, 640, 356, 0.99),
        OcrToken("photographed", 660, 310, 950, 356, 0.99),
        OcrToken("closely", 180, 365, 340, 411, 0.99),
        OcrToken("by", 360, 365, 420, 411, 0.99),
        OcrToken("a", 440, 365, 470, 411, 0.99),
        OcrToken("smartphone", 490, 365, 760, 411, 0.99),
    ]
    assert detect_borderless_tables(page, prose_tokens, []) == []


def test_consensus_column_bands_preserves_wide_primary_gutter_over_optional_prefix() -> None:
    """Descending-width split pruning must keep a wide primary gutter even when a minority of
    rows carry an optional currency/unit prefix separated by a narrower zero-crossing gutter.
    """
    from pdf_table_extractor.cv_tables import _find_consensus_column_bands

    # 6 rows: left description [100..250], wide 180px primary gutter [250..430], optional "USD"
    # on only 2 of 6 rows [430..470], narrower 35px gutter [470..505], right amount [505..590].
    lines = [
        [
            OcrToken("Item 1", 100, 100, 250, 128, 0.99),
            OcrToken("USD", 430, 100, 470, 128, 0.99),
            OcrToken("10.00", 505, 100, 590, 128, 0.99),
        ],
        [
            OcrToken("Item 2", 100, 140, 250, 168, 0.99),
            OcrToken("20.00", 505, 140, 590, 168, 0.99),
        ],
        [
            OcrToken("Item 3", 100, 180, 250, 208, 0.99),
            OcrToken("USD", 430, 180, 470, 208, 0.99),
            OcrToken("30.00", 505, 180, 590, 208, 0.99),
        ],
        [
            OcrToken("Item 4", 100, 220, 250, 248, 0.99),
            OcrToken("40.00", 505, 220, 590, 248, 0.99),
        ],
        [
            OcrToken("Item 5", 100, 260, 250, 288, 0.99),
            OcrToken("50.00", 505, 260, 590, 288, 0.99),
        ],
        [
            OcrToken("Item 6", 100, 300, 250, 328, 0.99),
            OcrToken("60.00", 505, 300, 590, 328, 0.99),
        ],
    ]
    bands = _find_consensus_column_bands(
        lines,
        primary_gutter_w=30.0,
        secondary_gutter_w=20.0,
        max_cross_ratio=0.20,
        min_side_ratio=0.50,
    )
    assert len(bands) == 2
    # Split must occur in the wide primary gutter (x=250..430), keeping "USD" with the price side.
    assert bands[0][1] <= 260.0
    assert bands[1][0] >= 420.0


def test_detect_bordered_tables_preserves_dense_60plus_row_and_col_grids() -> None:
    """High #7: Capped row_tol/col_tol and centroid clustering must preserve dense 60+ row
    and 60+ column bordered tables instead of single-linkage collapsing to 2 rows/cols.
    """
    import numpy as np

    from pdf_table_extractor.cv_tables import _cluster_1d_positions

    # 1. Unit check on _cluster_1d_positions: periodic 7px-wide peak bands spaced 18px apart
    #    must stay separate even with tolerance=12 (edge gap is 11px <= 12, centroid gap is 18px).
    peaks = np.concatenate([np.arange(k * 18, k * 18 + 7) for k in range(20)])
    clustered = _cluster_1d_positions(peaks, tolerance=12)
    assert len(clustered) == 20

    # 2. Crisp 300-DPI A4 page with a 60-row x 5-col bordered table (row_h=48px, th=2880px).
    w, h = 2480, 3508
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    xs = [200 + i * 400 for i in range(6)]
    ys = [200 + i * 48 for i in range(61)]
    for y in ys:
        draw.line([(xs[0], y), (xs[-1], y)], fill=(0, 0, 0), width=2)
    for x in xs:
        draw.line([(x, ys[0]), (x, ys[-1])], fill=(0, 0, 0), width=2)
    page = PageImage(1, 0, img, w, h, "render")
    grids = detect_bordered_tables(page)
    assert len(grids) == 1
    assert (grids[0].num_rows, grids[0].num_cols) == (60, 5)

    # 3. Dense 4-row x 60-col wide bordered table (col_w=45px, tw=2700px) must not collapse cols.
    w2, h2 = 3000, 600
    img2 = Image.new("RGB", (w2, h2), (255, 255, 255))
    draw2 = ImageDraw.Draw(img2)
    xs2 = [150 + i * 45 for i in range(61)]
    ys2 = [100 + i * 90 for i in range(5)]
    for y in ys2:
        draw2.line([(xs2[0], y), (xs2[-1], y)], fill=(0, 0, 0), width=2)
    for x in xs2:
        draw2.line([(x, ys2[0]), (x, ys2[-1])], fill=(0, 0, 0), width=2)
    page2 = PageImage(2, 0, img2, w2, h2, "render")
    grids2 = detect_bordered_tables(page2)
    assert len(grids2) == 1
    assert (grids2[0].num_rows, grids2[0].num_cols) == (4, 60)


def test_detect_bordered_tables_sub_deskew_tilt_recovers_vlines_without_false_merges() -> None:
    """High #8: Tall bordered tables with sub-deskew ~0.35-0.40 deg tilt must still detect all
    vertical dividers and must not emit false horizontal merges at top/bottom rows, while
    preserving genuine horizontal merges.
    """
    import numpy as np

    from pdf_table_extractor.preprocess import estimate_skew_angle

    # 1. Crisp 15-row x 4-col tall bordered table (1800x2000 on 2400x3000) tilted 0.35 deg.
    w, h = 2400, 3000
    base = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(base)
    xs = [300, 750, 1200, 1650, 2100]
    ys = [500 + round(i * (2000 / 15)) for i in range(16)]
    for y in ys:
        draw.line([(xs[0], y), (xs[-1], y)], fill=(0, 0, 0), width=3)
    for x in xs:
        draw.line([(x, ys[0]), (x, ys[-1])], fill=(0, 0, 0), width=3)

    for tilt_deg in (0.35, 0.40):
        tilted = base.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
        if tilt_deg == 0.35:
            # Verify tilt sits below or right around deskew threshold.
            assert abs(estimate_skew_angle(np.asarray(tilted.convert("L")))) < 0.5
        page = PageImage(1, 0, tilted, w, h, "render")
        grids = detect_bordered_tables(page)
        assert len(grids) == 1
        assert (grids[0].num_rows, grids[0].num_cols) == (15, 4)
        assert grids[0].horizontal_merges == ()

    # 2. Same tilted tall table WITH a real horizontal merge on row 0 across cols 1..3.
    merged_base = Image.new("RGB", (w, h), (255, 255, 255))
    draw_m = ImageDraw.Draw(merged_base)
    for y in ys:
        draw_m.line([(xs[0], y), (xs[-1], y)], fill=(0, 0, 0), width=3)
    for x in (xs[0], xs[1], xs[3], xs[4]):
        draw_m.line([(x, ys[0]), (x, ys[-1])], fill=(0, 0, 0), width=3)
    # Missing divider between col 1 and col 2 on row 0 only.
    draw_m.line([(xs[2], ys[1]), (xs[2], ys[-1])], fill=(0, 0, 0), width=3)

    merged_tilted = merged_base.rotate(
        0.35, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255)
    )
    merged_grids = detect_bordered_tables(PageImage(2, 0, merged_tilted, w, h, "render"))
    assert len(merged_grids) == 1
    assert (merged_grids[0].num_rows, merged_grids[0].num_cols) == (15, 4)
    assert merged_grids[0].horizontal_merges == ((0, 1, 3),)


def test_solid_block_filter_preserves_dark_zebra_tables_and_rejects_dark_photo_panels() -> None:
    """Medium #14: Crisp dark-shaded / zebra-striped bordered tables with regular multi-row,
    multi-column grids must be detected, while dark photo panels remain rejected.
    """
    # 1. Dark-navy (#1E3A5F) zebra-striped 6x4 bordered table (solid_ratio ~0.50, on_solid >0.9).
    w, h = 1400, 1000
    zebra = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(zebra)
    xs = [100, 400, 700, 1000, 1300]
    ys = [100 + i * 70 for i in range(7)]
    for r in range(6):
        if r % 2 == 0:
            draw.rectangle([xs[0], ys[r], xs[-1], ys[r + 1]], fill=(30, 58, 95))
    for y in ys:
        draw.line([(xs[0], y), (xs[-1], y)], fill=(0, 0, 0), width=2)
    for x in xs:
        draw.line([(x, ys[0]), (x, ys[-1])], fill=(0, 0, 0), width=2)
    for r in range(6):
        for c in range(4):
            fg = (255, 255, 255) if r % 2 == 0 else (0, 0, 0)
            draw.text((xs[c] + 15, ys[r] + 20), f"Row{r}Col{c}", fill=fg)

    zebra_grids = detect_bordered_tables(PageImage(1, 0, zebra, w, h, "render"))
    assert len(zebra_grids) == 1
    assert (zebra_grids[0].num_rows, zebra_grids[0].num_cols) == (6, 4)

    # 2. All-dark inverted-theme 6x4 table with crisp light borders.
    dark_tbl = Image.new("RGB", (w, h), (255, 255, 255))
    draw_d = ImageDraw.Draw(dark_tbl)
    draw_d.rectangle([xs[0], ys[0], xs[-1], ys[-1]], fill=(30, 58, 95))
    for y in ys:
        draw_d.line([(xs[0], y), (xs[-1], y)], fill=(230, 230, 230), width=2)
    for x in xs:
        draw_d.line([(x, ys[0]), (x, ys[-1])], fill=(230, 230, 230), width=2)
    dark_grids = detect_bordered_tables(PageImage(2, 0, dark_tbl, w, h, "render"))
    assert len(dark_grids) == 1
    assert (dark_grids[0].num_rows, dark_grids[0].num_cols) == (6, 4)

    # 3. High-contrast dark graphic panel with irregular heights & missing intersections -> [].
    photo_panel = Image.new("RGB", (w, h), (255, 255, 255))
    draw_p = ImageDraw.Draw(photo_panel)
    draw_p.rectangle([200, 150, 700, 650], fill=(35, 35, 35))
    # Irregular bright windows inside dark photo (creates incomplete joints + 4x row height skew)
    draw_p.rectangle([210, 160, 440, 210], fill=(235, 235, 235))
    draw_p.rectangle([460, 160, 690, 210], fill=(235, 235, 235))
    draw_p.rectangle([210, 240, 440, 640], fill=(70, 70, 70))
    draw_p.rectangle([460, 240, 690, 640], fill=(80, 80, 80))
    assert detect_bordered_tables(PageImage(3, 0, photo_panel, w, h, "render")) == []


def test_consensus_fallback_in_roi_scoped_and_3band_borderless_tables() -> None:
    """Medium #15: build_roi_scoped_table_grid must recover columns via consensus gutters when
    spanning rows collapse `_merge_x_bands` to 1-2 bands, and detect_borderless_tables must
    refine 3-band collapses on 4+ column tables.
    """
    page = PageImage(1, 0, Image.new("RGB", (1200, 1000), "white"), 1200, 1000, "render")
    # 4 clean columns: [100..260], [360..500], [600..740], [840..980]
    row_h = 22
    base_rows = [
        (120, [("ItemA", 100, 250), ("10", 370, 460), ("5.00", 610, 720), ("50.00", 850, 960)]),
        (165, [("ItemB", 100, 250), ("20", 370, 460), ("4.00", 610, 720), ("80.00", 850, 960)]),
        (210, [("ItemC", 100, 250), ("15", 370, 460), ("6.00", 610, 720), ("90.00", 850, 960)]),
        (255, [("ItemD", 100, 250), ("5", 370, 460), ("8.00", 610, 720), ("40.00", 850, 960)]),
        (300, [("ItemE", 100, 250), ("8", 370, 460), ("3.00", 610, 720), ("24.00", 850, 960)]),
    ]
    base_tokens = [
        OcrToken(txt, x1, y, x2, y + row_h, 1.0) for y, cols in base_rows for txt, x1, x2 in cols
    ]

    # 1. ROI table + 1 spanning subtotal across cols 1-3 + col 4 -> must stay 4 cols (not 2!).
    sub_row = [
        OcrToken("Subtotal across columns 1 to 3", 100, 345, 740, 345 + row_h, 1.0),
        OcrToken("284.00", 850, 345, 960, 345 + row_h, 1.0),
    ]
    g_sub = build_roi_scoped_table_grid(base_tokens + sub_row, 80, 100, 1020, 400)
    assert g_sub is not None
    assert g_sub.num_cols == 4
    assert g_sub.num_rows == 6

    # 2. ROI table + BOTH spanning header across cols 2-4 AND spanning subtotal across cols 1-3
    #    (pure-union collapses to 1 band) -> must still recover all 4 cols (not None!).
    hdr_row = [
        OcrToken("Code", 100, 75, 250, 75 + row_h, 1.0),
        OcrToken("Quantity / Unit Price / Extended Total", 370, 75, 960, 75 + row_h, 1.0),
    ]
    g_both = build_roi_scoped_table_grid(hdr_row + base_tokens + sub_row, 80, 60, 1020, 400)
    assert g_both is not None
    assert g_both.num_cols == 4
    assert g_both.num_rows == 7

    # 3. detect_borderless_tables: 4-col table where 1 spanning row bridges ONLY cols 1-2
    #    (pure-union merges into 3 bands: [col0+col1], [col2], [col3]) -> recovers all 4 cols!
    bridge_12 = [
        OcrToken("Combined Label & Qty", 100, 345, 460, 345 + row_h, 1.0),
        OcrToken("0.00", 610, 345, 720, 345 + row_h, 1.0),
        OcrToken("284.00", 850, 345, 960, 345 + row_h, 1.0),
    ]
    bl_grids = detect_borderless_tables(page, base_tokens + bridge_12, [])
    assert len(bl_grids) == 1
    assert bl_grids[0].num_cols == 4
    assert bl_grids[0].num_rows == 6


def test_borderless_prose_filter_full_width_invoice_and_exemption_boundaries() -> None:
    """Medium #16 & M25: Full-width (w_norm >= 0.60) 2-3 col and 4-col financial/invoice tables
    with a non-margin numeric/currency column (>= 8% width, >= 3 cells, >= 65% numeric/currency)
    are preserved, while narrow line-number margins and prose newsletters/sidebars stay rejected.
    """
    from pdf_table_extractor.cv_tables import _is_false_positive_borderless_prose

    page_w, page_h = 1000, 1200
    page = PageImage(1, 0, Image.new("RGB", (page_w, page_h), "white"), page_w, page_h, "render")

    # 1. Full-width (w_norm = 0.75 >= 0.60) 3-col financial invoice with lowercase descriptions.
    wide_inv3_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=850,
        y2=350,
        row_bounds=(100, 150, 200, 250, 300, 350),
        col_bounds=(100, 560, 680, 850),
        is_borderless=True,
    )
    wide_inv3_rows = [
        ["Description", "Qty", "Amount"],
        ["monthly cloud hosting and storage service", "2", "$120.00"],
        ["annual domain renewal and dns routing", "1", "$45.50"],
        ["priority enterprise support tier addon", "3", "$310.00"],
        ["dedicated backup snapshot retention fee", "4", "$89.99"],
    ]
    assert _is_false_positive_borderless_prose(wide_inv3_grid, wide_inv3_rows, page_w) is False

    # End-to-end through map_tokens_to_table as well.
    toks_inv3: list[OcrToken] = []
    for r, row in enumerate(wide_inv3_rows):
        y1 = float(wide_inv3_grid.row_bounds[r] + 10)
        for c, txt in enumerate(row):
            toks_inv3.append(
                OcrToken(
                    txt,
                    float(wide_inv3_grid.col_bounds[c] + 10),
                    y1,
                    float(wide_inv3_grid.col_bounds[c + 1] - 10),
                    y1 + 18.0,
                    0.99,
                )
            )
    tbl3 = map_tokens_to_table(
        wide_inv3_grid, toks_inv3, page, table_index=1, backend_name="opencv"
    )
    assert tbl3 is not None
    assert tbl3.rows == wide_inv3_rows

    # 2. Full-width (w_norm = 0.75) 2-col borderless invoice table -> EXEMPTED.
    wide_inv2_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=850,
        y2=300,
        row_bounds=(100, 150, 200, 250, 300),
        col_bounds=(100, 680, 850),
        is_borderless=True,
    )
    wide_inv2_rows = [
        ["monthly cloud hosting and storage service", "$120.00"],
        ["annual domain renewal and dns routing", "$45.50"],
        ["priority enterprise support tier addon", "$310.00"],
        ["dedicated backup snapshot retention fee", "$89.99"],
    ]
    assert _is_false_positive_borderless_prose(wide_inv2_grid, wide_inv2_rows, page_w) is False

    # 3. Full-width 4-col financial table where other cols have median len > 12 (fails Exemption 1)
    #    still preserved via numeric/currency column Exemption 2.
    wide_inv4_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=900,
        y2=300,
        row_bounds=(100, 150, 200, 250, 300),
        col_bounds=(100, 420, 580, 740, 900),
        is_borderless=True,
    )
    wide_inv4_rows = [
        [
            "monthly cloud hosting and storage service",
            "ACCT-2026-0001",
            "12,345.67 USD",
            "$12,345.67",
        ],
        ["annual domain renewal and dns routing", "ACCT-2026-0002", "1,250.00 USD", "$1,250.00"],
        ["priority enterprise support tier addon", "ACCT-2026-0003", "3,450.25 USD", "$3,450.25"],
        ["dedicated backup snapshot retention fee", "ACCT-2026-0004", "890.50 USD", "$890.50"],
    ]
    assert _is_false_positive_borderless_prose(wide_inv4_grid, wide_inv4_rows, page_w) is False

    # 4. Wide 2-col prose with a narrow line-number margin (col_w_frac = 0.05 < 0.08) -> REJECTED.
    margin_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=900,
        y2=300,
        row_bounds=(100, 150, 200, 250, 300),
        col_bounds=(100, 140, 900),  # col 0 width = 40 / 800 = 0.05 < 0.08
        is_borderless=True,
    )
    margin_rows = [
        ["1", "the quarterly report discusses how volatility affected"],
        ["2", "operating margins across several industrial sectors"],
        ["3", "during the second half of the fiscal year while"],
        ["4", "management expects steady growth across all regions"],
    ]
    assert _is_false_positive_borderless_prose(margin_grid, margin_rows, page_w) is True

    # 5. Wide 3-col prose newsletter + text/numbered headline sidebar -> REJECTED.
    wide_news_grid = DetectedGrid(
        x1=100,
        y1=100,
        x2=850,
        y2=350,
        row_bounds=(100, 150, 200, 250, 300, 350),
        col_bounds=(100, 420, 620, 850),
        is_borderless=True,
    )
    wide_news_rows = [
        ["The quarterly report discusses how", "Editorial Notes", "SPOTLIGHT"],
        ["market volatility affected regional", "written by staff", "3 New Resource"],
        ["operating margins across several", "for spring issue", "Enhances Tools"],
        ["industrial sectors during the", "published online", "4 NIAAA Expands"],
        ["second half of the fiscal year.", "archived copies", "Factsheet News"],
    ]
    assert _is_false_positive_borderless_prose(wide_news_grid, wide_news_rows, page_w) is True

    # 6. Narrow (< 0.60) invoice block with numeric col -> EXEMPTED; narrow non-numeric -> REJECTED.
    narrow_grid = DetectedGrid(
        x1=420,
        y1=100,
        x2=910,
        y2=300,
        row_bounds=(100, 150, 200, 250, 300),
        col_bounds=(420, 740, 910),
        is_borderless=True,
    )
    assert (
        _is_false_positive_borderless_prose(
            narrow_grid,
            [
                ["netto rabatt abzug", "3393.40"],
                ["warenumsatz steuer", "136.--"],
                ["spesen verpackung", "45.--"],
                ["restbetrag netto", "3074.40"],
            ],
            page_w,
        )
        is False
    )
    assert (
        _is_false_positive_borderless_prose(
            narrow_grid,
            [
                ["supports the work", "Spotlight"],
                ["development and", "Newsletter"],
                ["commercialization of", "Highlights"],
                ["research programs", "Resources"],
            ],
            page_w,
        )
        is True
    )


def test_join_cell_tokens_preserves_embedded_ltr_phrases_in_rtl_lines() -> None:
    """Medium #17: RTL lines must reverse run order and RTL tokens while keeping embedded
    multi-token LTR/numeric phrases left-to-right.
    """
    from pdf_table_extractor.cv_tables import _join_cell_tokens

    def _line(words: list[str]) -> list[OcrToken]:
        # Place tokens left-to-right in visual x order on a single line.
        return [
            OcrToken(w, 10.0 + i * 80.0, 10.0, 70.0 + i * 80.0, 30.0, 0.99)
            for i, w in enumerate(words)
        ]

    # Visual L->R ["New", "York", "إلى", "رحلة"] -> logical "رحلة إلى New York".
    ar_ny = _line(["New", "York", "إلى", "رحلة"])
    assert _join_cell_tokens(ar_ny, rtl=False) == "رحلة إلى New York"
    assert _join_cell_tokens(ar_ny, rtl=True) == "رحلة إلى New York"

    # Visual L->R ["ACME", "Global", "Corp", "شركة"] (rtl=True) -> "شركة ACME Global Corp".
    ar_acme = _line(["ACME", "Global", "Corp", "شركة"])
    assert _join_cell_tokens(ar_acme, rtl=True) == "شركة ACME Global Corp"

    # Numeric + currency run inside RTL line.
    ar_amt = _line(["100", "USD", "المبلغ"])
    assert _join_cell_tokens(ar_amt, rtl=True) == "المبلغ 100 USD"

    # Embedded LTR phrase surrounded by RTL on both sides.
    ar_mid = _line(["غدا", "New", "York", "إلى", "رحلة"])
    assert _join_cell_tokens(ar_mid, rtl=True) == "رحلة إلى New York غدا"

    # Neutral punctuation inside LTR phrase vs between RTL and LTR runs.
    ar_hyphen = _line(["New", "-", "York", "إلى", "رحلة"])
    assert _join_cell_tokens(ar_hyphen, rtl=True) == "رحلة إلى New - York"
    ar_colon = _line(["New", "York", ":", "رحلة"])
    assert _join_cell_tokens(ar_colon, rtl=True) == "رحلة : New York"
    ar_dollar = _line(["$", "100", "المبلغ"])
    assert _join_cell_tokens(ar_dollar, rtl=True) == "المبلغ $ 100"

    # Pure RTL line still reverses completely; pure LTR stays LTR even when rtl=True.
    assert _join_cell_tokens(_line(["الثاني", "الأول"]), rtl=True) == "الأول الثاني"
    assert _join_cell_tokens(_line(["ACME", "Global", "Corp"]), rtl=True) == "ACME Global Corp"


def test_detect_bordered_tables_keeps_nested_tables_inside_coarse_outer_frames() -> None:
    """Medium #18: Coarse 1-row/2-col or single-cell outer border frames must not suppress
    genuine finer nested bordered tables inside them, while a real table still suppresses
    a tiny inner boxed cell.
    """
    # 1. 1400x1400 1-row x 2-col outer form border enclosing an 8-row x 4-col bordered table.
    w, h = 1500, 1500
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Outer 1x2 frame at (50, 50) .. (1450, 1450) with center vertical split at x=750
    draw.rectangle([50, 50, 1450, 1450], outline=(0, 0, 0), width=3)
    draw.line([(750, 50), (750, 1450)], fill=(0, 0, 0), width=3)
    # Inner 8x4 bordered table inside right panel: x=[780..1420], y=[200..1000]
    ixs = [780, 940, 1100, 1260, 1420]
    iys = [200 + i * 100 for i in range(9)]
    for y in iys:
        draw.line([(ixs[0], y), (ixs[-1], y)], fill=(0, 0, 0), width=2)
    for x in ixs:
        draw.line([(x, iys[0]), (x, iys[-1])], fill=(0, 0, 0), width=2)

    grids = detect_bordered_tables(PageImage(1, 0, img, w, h, "render"))
    assert len(grids) == 1
    assert (grids[0].num_rows, grids[0].num_cols) == (8, 4)
    assert grids[0].x1 >= 770

    # 2. 1x2 outer frame enclosing TWO inner bordered tables (one per panel) -> both kept!
    lxs = [80, 280, 480, 680]
    lys = [300 + i * 90 for i in range(6)]
    for y in lys:
        draw.line([(lxs[0], y), (lxs[-1], y)], fill=(0, 0, 0), width=2)
    for x in lxs:
        draw.line([(x, lys[0]), (x, lys[-1])], fill=(0, 0, 0), width=2)

    grids_two = detect_bordered_tables(PageImage(2, 0, img, w, h, "render"))
    assert len(grids_two) == 2
    assert sorted((g.num_rows, g.num_cols) for g in grids_two) == [(5, 3), (8, 4)]

    # 3. Coarse 2x2 outer form frame enclosing a finer 6x4 table cleanly inside one cell.
    img_2x2 = Image.new("RGB", (w, h), (255, 255, 255))
    d2 = ImageDraw.Draw(img_2x2)
    d2.rectangle([50, 50, 1450, 1450], outline=(0, 0, 0), width=3)
    d2.line([(750, 50), (750, 1450)], fill=(0, 0, 0), width=3)
    d2.line([(50, 750), (1450, 750)], fill=(0, 0, 0), width=3)
    nxs = [780, 940, 1100, 1260, 1420]
    nys = [800 + i * 90 for i in range(7)]
    for y in nys:
        d2.line([(nxs[0], y), (nxs[-1], y)], fill=(0, 0, 0), width=2)
    for x in nxs:
        d2.line([(x, nys[0]), (x, nys[-1])], fill=(0, 0, 0), width=2)
    grids_2x2 = detect_bordered_tables(PageImage(3, 0, img_2x2, w, h, "render"))
    assert len(grids_2x2) == 1
    assert (grids_2x2[0].num_rows, grids_2x2[0].num_cols) == (6, 4)

    # 4. Guardrail: genuine 6x4 table enclosing a tiny 2x2 boxed cell still keeps only the 6x4.
    img_guard = Image.new("RGB", (1200, 1000), (255, 255, 255))
    dg = ImageDraw.Draw(img_guard)
    gxs = [100, 350, 600, 850, 1100]
    gys = [100 + i * 130 for i in range(7)]
    for y in gys:
        dg.line([(gxs[0], y), (gxs[-1], y)], fill=(0, 0, 0), width=3)
    for x in gxs:
        dg.line([(x, gys[0]), (x, gys[-1])], fill=(0, 0, 0), width=3)
    # Tiny 2x2 sub-box inside cell (1, 1)
    sxs = [380, 470, 560]
    sys_ = [250, 295, 340]
    for y in sys_:
        dg.line([(sxs[0], y), (sxs[-1], y)], fill=(0, 0, 0), width=2)
    for x in sxs:
        dg.line([(x, sys_[0]), (x, sys_[-1])], fill=(0, 0, 0), width=2)
    grids_guard = detect_bordered_tables(PageImage(4, 0, img_guard, 1200, 1000, "render"))
    assert len(grids_guard) == 1
    assert (grids_guard[0].num_rows, grids_guard[0].num_cols) == (6, 4)


def test_extract_grid_in_roi_outer_vertical_borders_unbiased_centroid() -> None:
    """Horizontal zero-padding around `_KERNEL_V_PROJ_BAND` dilation must keep outer vertical
    border centroids unbiased (no +1px / -1px inward shift near x=0 or x=tw-1).
    """
    import numpy as np

    from pdf_table_extractor.cv_tables import _extract_grid_in_roi

    th, tw = 200, 400
    tx, ty = 100, 50
    h_mask = np.zeros((ty + th + 20, tx + tw + 20), dtype=np.uint8)
    v_mask = np.zeros((ty + th + 20, tx + tw + 20), dtype=np.uint8)
    comp_roi = np.full((th, tw), 255, dtype=np.uint8)

    # 3 horizontal rules (top, middle, bottom) and 3 vertical rules inside [ty:ty+th, tx:tx+tw]:
    # left border at rel x=[1,2,3,4] (true mean=2.5 -> round=2), middle at [199..202] (200),
    # right border at rel x=[395,396,397,398] (true mean=396.5 -> round=396).
    for y in (1, 100, 198):
        h_mask[ty + y : ty + y + 2, tx + 1 : tx + 399] = 255
    for x1, x2 in ((1, 5), (199, 203), (395, 399)):
        v_mask[ty + 1 : ty + 199, tx + x1 : tx + x2] = 255

    joints = np.bitwise_and(h_mask, v_mask)
    grid = _extract_grid_in_roi(h_mask, v_mask, joints, comp_roi, tx, ty, tw, th)
    assert grid is not None
    # Left border centroid must remain 100 + 2 = 102 (not shifted inward to 103).
    assert grid.x1 == 102
    assert grid.col_bounds == (102, 300, 496)
