"""Tests for column detection, fuzzy header matching, continuations, and merge modes."""

from __future__ import annotations

from pdf_table_extractor.models import BoundingBox, ExtractedTable, ExtractionConfig
from pdf_table_extractor.schema import (
    classify_cell,
    column_x_iou,
    detect_header,
    group_tables,
    headers_match,
    normalize_header_text,
    relative_column_x_iou,
)


def test_classify_cell() -> None:
    assert classify_cell("") == "empty"
    assert classify_cell("2026-01-15") == "date"
    assert classify_cell("01/15/2026") == "date"
    assert classify_cell("Jan 15, 2026") == "date"
    assert classify_cell("$1,234.50") == "currency"
    assert classify_cell("-€45.00") == "currency"
    assert classify_cell("44433") == "numeric"
    assert classify_cell("98.5%") == "numeric"
    assert classify_cell("Coffee Shop") == "text"


def test_detect_header_cases() -> None:
    # Clear header row with type contrast
    assert detect_header(
        [
            ["Date", "Description", "Amount"],
            ["2026-01-01", "Coffee", "$4.50"],
            ["2026-01-02", "Lunch", "$12.00"],
        ]
    )

    # Headerless data-only table
    assert not detect_header(
        [
            ["BlaBla", "laborum", "cupidatat", "44433"],
            ["consequat", "ex", "1321232123", "5656656"],
            ["aliqua", "reprehenderit", "non", "officia"],
        ]
    )

    # Headerless continuation rows
    assert not detect_header(
        [
            ["2026-01-06", "Pharmacy", "$12.75"],
            ["2026-01-07", "Bakery", "$8.40"],
        ]
    )

    # Financial table with 4-digit year headers
    assert detect_header(
        [
            ["Metric", "2024", "2025"],
            ["Revenue", "$1,200,000", "$1,450,000"],
            ["Profit", "$240,000", "$310,000"],
        ]
    )

    # All-text table with recognizable header keywords
    assert detect_header(
        [
            ["Product Name", "Category", "Region"],
            ["Widget A", "hardware", "north"],
            ["Widget B", "software", "south"],
        ]
    )

    # Wide table with repeated sub-column labels (e.g., FBI NICS Handgun / *Other)
    assert detect_header(
        [
            ["State / Territory", "Handgun", "*Other", "Handgun", "*Other", "Totals"],
            ["Alabama", "23,022", "859", "2,179", "11", "71,137"],
            ["Alaska", "3,062", "191", "100", "0", "7,095"],
        ]
    )


def test_headers_match_handles_ocr_typos_and_rejects_different_schemas() -> None:
    h1 = tuple(normalize_header_text(x) for x in ("Date", "Description", "Amount"))
    h_typo = tuple(normalize_header_text(x) for x in ("Date", "Descriptlon", "Am0unt"))
    h_diff = tuple(normalize_header_text(x) for x in ("Date", "Merchant", "Balance"))

    assert headers_match(h1, h_typo, mean_threshold=0.85, min_col_threshold=0.65)
    assert not headers_match(h1, h_diff, mean_threshold=0.85, min_col_threshold=0.65)


def test_column_x_iou() -> None:
    a = ((0.1, 0.3), (0.3, 0.7), (0.7, 0.9))
    b = ((0.11, 0.31), (0.31, 0.69), (0.70, 0.89))
    c = ((0.1, 0.5), (0.5, 0.6), (0.6, 0.9))
    assert column_x_iou(a, b) > 0.85
    assert column_x_iou(a, c) < 0.6


def test_group_tables_interleaved_schemas_and_continuations() -> None:
    tx_spans = [(0.1, 0.3), (0.3, 0.7), (0.7, 0.9)]
    sum_spans = [(0.1, 0.5), (0.5, 0.8)]

    tables = [
        # Page 1: Transactions + Summary
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            bbox=BoundingBox(0.1, 0.1, 0.9, 0.3),
            column_x_spans=tx_spans,
            rows=[
                ["Date", "Description", "Amount"],
                ["2026-01-01", "Coffee", "$4.50"],
            ],
        ),
        ExtractedTable(
            page_number=1,
            table_index_on_page=2,
            bbox=BoundingBox(0.1, 0.5, 0.8, 0.7),
            column_x_spans=sum_spans,
            rows=[
                ["Metric", "Total"],
                ["Subtotal", "$4.50"],
            ],
        ),
        # Page 2: Transactions with OCR typo in repeated header + trailing empty ghost column
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            bbox=BoundingBox(0.1, 0.1, 0.9, 0.3),
            column_x_spans=[*tx_spans, (0.9, 0.91)],
            rows=[
                ["Date", "Descriptlon", "Amount", ""],
                ["2026-01-02", "Bookstore", "$24.00", ""],
            ],
        ),
        # Page 3: Transactions headerless continuation + Summary repeated header
        ExtractedTable(
            page_number=3,
            table_index_on_page=1,
            bbox=BoundingBox(0.1, 0.1, 0.9, 0.3),
            column_x_spans=tx_spans,
            rows=[
                ["2026-01-03", "Pharmacy", "$12.75"],
                ["2026-01-04", "Bakery", "$8.40"],
            ],
        ),
        ExtractedTable(
            page_number=3,
            table_index_on_page=2,
            bbox=BoundingBox(0.1, 0.5, 0.8, 0.7),
            column_x_spans=sum_spans,
            rows=[
                ["Metric", "Total"],
                ["Grand Total", "$49.65"],
            ],
        ),
    ]

    groups, mapping = group_tables(tables, ExtractionConfig(merge="schema"))
    assert len(groups) == 2

    tx_group, sum_group = groups
    assert tx_group.schema.has_header is True
    assert tx_group.schema.headers == ("Date", "Description", "Amount")
    assert len(tx_group.rows) == 4  # 1 + 1 + 2 (repeated header deduplicated!)
    assert tx_group.page_numbers == [1, 2, 3]
    assert [s.matched_as for s in tx_group.sources] == ["initial", "header_match", "continuation"]

    assert sum_group.schema.has_header is True
    assert sum_group.schema.headers == ("Metric", "Total")
    assert len(sum_group.rows) == 2
    assert sum_group.page_numbers == [1, 3]
    assert mapping[(3, 0, 1)] == tx_group.group_id
    assert mapping[(3, 0, 2)] == sum_group.group_id


def test_group_tables_none_and_all_modes() -> None:
    tables = [
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[["A", "B"], ["1", "2"]],
        ),
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            rows=[["A", "B"], ["3", "4"]],
        ),
    ]

    groups_none, _ = group_tables(tables, ExtractionConfig(merge="none"))
    assert len(groups_none) == 2

    groups_all, _ = group_tables(tables, ExtractionConfig(merge="all"))
    assert len(groups_all) == 1
    assert len(groups_all[0].rows) == 2


def test_banner_title_and_stacked_spanning_headers() -> None:
    # Banner title row (like twotables_1.pdf Table 2)
    banner_tbl = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        horizontal_merges=[(0, 0, 4)],
        rows=[
            ["DISEASE OUTBREAKS REPORTED LATE", "", "", ""],
            ["District", "Disease", "Cases", "Deaths"],
            ["Madhubani", "Diarrhoea", "69", "0"],
            ["Katihar", "Diarrhoea", "13", "3"],
        ],
    )
    groups, _ = group_tables([banner_tbl], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    assert groups[0].schema.title == "DISEASE OUTBREAKS REPORTED LATE"
    assert groups[0].schema.has_header is True
    assert groups[0].schema.headers == ("District", "Disease", "Cases", "Deaths")
    assert len(groups[0].rows) == 2

    # 2-row stacked header with horizontal merge span (like foo.pdf)
    stacked_tbl = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        horizontal_merges=[(0, 2, 5)],
        rows=[
            ["Cycle", "Distance", "Percent Fuel Savings", "", ""],
            ["Name", "(mi)", "Improved Speed", "Decreased Accel", "Eliminate Stops"],
            ["2012_2", "1.3", "5.9%", "9.5%", "29.2%"],
            ["2145_1", "11.2", "2.4%", "0.1%", "9.5%"],
        ],
    )
    s_groups, _ = group_tables([stacked_tbl], ExtractionConfig(merge="schema"))
    assert len(s_groups) == 1
    assert s_groups[0].schema.has_header is True
    assert s_groups[0].schema.headers == (
        "Cycle Name",
        "Distance (mi)",
        "Percent Fuel Savings - Improved Speed",
        "Percent Fuel Savings - Decreased Accel",
        "Percent Fuel Savings - Eliminate Stops",
    )
    assert len(s_groups[0].rows) == 2


def test_slug_collisions_empty_tables_and_non_adjacent_continuation_rejection() -> None:
    from pdf_table_extractor.schema import make_table_slug

    # Two distinct groups with identical column headers get unique slugs via suffixing.
    t_empty = ExtractedTable(page_number=1, table_index_on_page=1, rows=[[" ", ""]])
    t_p1 = ExtractedTable(
        page_number=1,
        table_index_on_page=2,
        column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        rows=[["2026-01-01", "$10.00"], ["2026-01-02", "$20.00"]],
    )
    # Page 4 is not adjacent to Page 1 (> 1 page gap) -> must NOT merge as headerless continuation!
    t_p4 = ExtractedTable(
        page_number=4,
        table_index_on_page=1,
        column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        rows=[["2026-02-01", "$30.00"], ["2026-02-02", "$40.00"]],
    )
    groups, _ = group_tables([t_empty, t_p1, t_p4], ExtractionConfig(merge="schema"))
    assert len(groups) == 2
    assert groups[0].slug == "table_01_2cols"
    assert groups[1].slug == "table_02_2cols"

    used: set[str] = set()
    s1 = make_table_slug(1, groups[0].schema, used)
    s2 = make_table_slug(1, groups[0].schema, used)
    assert s1 != s2
    assert s2.endswith("_2")


def test_continuation_rejection_and_merge_all_padding() -> None:
    base = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=[(0.05, 0.30), (0.30, 0.65), (0.65, 0.95)],
        rows=[
            ["Date", "Item", "Amount"],
            ["2026-01-01", "Pen", "$2.00"],
        ],
    )
    # 1. Headerless table on page 4 (gap > 1 page) -> NOT merged as continuation
    far_page = ExtractedTable(
        page_number=4,
        table_index_on_page=1,
        column_x_spans=[(0.05, 0.30), (0.30, 0.65), (0.65, 0.95)],
        rows=[["2026-01-09", "Notebook", "$5.00"]],
    )
    # 2. Headerless table on page 2 with shifted column x-spans (low IoU) -> NOT merged
    shifted = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=[(0.05, 0.10), (0.10, 0.20), (0.20, 0.95)],
        rows=[["2026-01-02", "Paper", "$3.00"]],
    )
    groups, _ = group_tables([base, shifted, far_page], ExtractionConfig(merge="schema"))
    assert len(groups) == 3

    # 3. merge="all" pads narrower tables to max width cleanly
    wide = ExtractedTable(
        page_number=1, table_index_on_page=1, rows=[["A", "B", "C"], ["1", "2", "3"]]
    )
    narrow = ExtractedTable(page_number=2, table_index_on_page=1, rows=[["X", "Y"]])
    all_groups, _ = group_tables([wide, narrow], ExtractionConfig(merge="all"))
    assert len(all_groups) == 1
    assert all_groups[0].schema.num_columns == 3
    assert all_groups[0].rows[-1] == ["X", "Y", ""]


def test_intermittent_repeated_and_headerless_continuations() -> None:
    """Single 4-page table mixing repeated headers on some pages and NO headers on others."""
    spans = [(0.08, 0.28), (0.28, 0.72), (0.72, 0.92)]
    tables = [
        # Page 1: initial header + 2 rows
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["Date", "Description", "Amount"],
                ["2026-01-01", "Coffee", "$4.50"],
                ["2026-01-02", "Lunch", "$14.00"],
            ],
        ),
        # Page 2: NO repeated header (continuation)
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["2026-01-03", "Bookstore", "$22.00"],
                ["2026-01-04", "Taxi", "$18.50"],
            ],
        ),
        # Page 3: REPEATED header (with OCR typo) + 1 row
        ExtractedTable(
            page_number=3,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["Date", "Descriptlon", "Amount"],
                ["2026-01-05", "Hardware", "$35.00"],
            ],
        ),
        # Page 4: NO repeated header (single spilled final row)
        ExtractedTable(
            page_number=4,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["2026-01-06", "Parking", "$9.00"],
            ],
        ),
    ]

    groups, _ = group_tables(tables, ExtractionConfig(merge="schema", deduplicate_headers=True))
    assert len(groups) == 1
    g = groups[0]
    assert g.schema.headers == ("Date", "Description", "Amount")
    assert len(g.rows) == 6
    assert g.page_numbers == [1, 2, 3, 4]
    assert [s.matched_as for s in g.sources] == [
        "initial",
        "continuation",
        "header_match",
        "continuation",
    ]
    assert [s.header_deduplicated for s in g.sources] == [False, False, True, False]

    # When `deduplicate_headers=False`, tables still merge into 1 group but repeated header is kept.
    kept_groups, _ = group_tables(
        tables, ExtractionConfig(merge="schema", deduplicate_headers=False)
    )
    assert len(kept_groups) == 1
    assert len(kept_groups[0].rows) == 7
    assert kept_groups[0].rows[4] == ["Date", "Descriptlon", "Amount"]


def test_all_text_headerless_continuation_and_duplex_margin_shift() -> None:
    """All-text continuation with incidental keyword ('State') & margin-shifted duplex page."""
    odd_spans = [(0.14, 0.38), (0.38, 0.72), (0.72, 0.94)]
    # Even page shifted -0.09 left (identical total width 0.80 & identical column proportions!)
    even_spans = [(0.05, 0.29), (0.29, 0.63), (0.63, 0.85)]
    assert relative_column_x_iou(tuple(odd_spans), tuple(even_spans)) > 0.99

    t1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=odd_spans,
        rows=[
            ["City", "Location", "Status"],
            ["Boston", "North Depot", "Active"],
            ["Seattle", "West Pier", "Active"],
        ],
    )
    # Page 2 has NO repeated header, shifted margin, and Row 0 happens to say "State Park"!
    t2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=even_spans,
        rows=[
            ["New York", "State Park", "Open"],
            ["Chicago", "Main Hub", "Closed"],
        ],
    )
    groups, _ = group_tables([t1, t2], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    assert groups[0].schema.headers == ("City", "Location", "Status")
    assert len(groups[0].rows) == 4
    assert groups[0].rows[2] == ["New York", "State Park", "Open"]


def test_repeated_stacked_headers_mid_table_headers_and_headerless_multipage() -> None:
    # 1. Repeated 2-row stacked header on Page 2 (even with just 1 data row) + mid-table repeat!
    p1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        horizontal_merges=[(0, 1, 3)],
        rows=[
            ["Model", "Fuel Savings", ""],
            ["Name", "City", "Highway"],
            ["Sedan", "5.0%", "8.0%"],
            # Mid-table repeated flattened header inside single page
            ["Model Name", "Fuel Savings - City", "Fuel Savings - Highway"],
            ["Coupe", "4.2%", "7.1%"],
        ],
    )
    p2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        horizontal_merges=[(0, 1, 3)],
        rows=[
            ["Model", "Fuel Savings", ""],
            ["Name", "City", "Highway"],
            ["Truck", "2.1%", "3.5%"],
        ],
    )
    # Page 3: orphan repeated 2-row stacked header with 0 data rows
    p3 = ExtractedTable(
        page_number=3,
        table_index_on_page=1,
        horizontal_merges=[(0, 1, 3)],
        rows=[
            ["Model", "Fuel Savings", ""],
            ["Name", "City", "Highway"],
        ],
    )
    groups, _ = group_tables([p1, p2, p3], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    assert groups[0].schema.headers == (
        "Model Name",
        "Fuel Savings - City",
        "Fuel Savings - Highway",
    )
    assert groups[0].rows == [
        ["Sedan", "5.0%", "8.0%"],
        ["Coupe", "4.2%", "7.1%"],
        ["Truck", "2.1%", "3.5%"],
    ]

    # 2. Fully headerless multi-page table (no header on p1 OR p2) merges cleanly.
    h1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        rows=[["2026-01-01", "$10.00"], ["2026-01-02", "$20.00"]],
    )
    h2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        rows=[["2026-01-03", "$30.00"]],
    )
    h_groups, _ = group_tables([h1, h2], ExtractionConfig(merge="schema"))
    assert len(h_groups) == 1
    assert h_groups[0].schema.has_header is False
    assert len(h_groups[0].rows) == 3

    # 3. Orphan repeated banner + header (len == 2) on Page 2 deduplicates cleanly (0 rows added).
    b1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[
            ["REPORT TITLE", "", ""],
            ["Date", "Item", "Amount"],
            ["2026-01-01", "Widget", "$10.00"],
        ],
    )
    b2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[
            ["REPORT TITLE", "", ""],
            ["Date", "Item", "Amount"],
        ],
    )
    b_groups, _ = group_tables([b1, b2], ExtractionConfig(merge="schema"))
    assert len(b_groups) == 1
    assert b_groups[0].rows == [["2026-01-01", "Widget", "$10.00"]]

    # 4. merge="all" with deduplicate_headers=False keeps repeated header row
    m1 = ExtractedTable(page_number=1, table_index_on_page=1, rows=[["A", "B"], ["1", "2"]])
    m2 = ExtractedTable(page_number=2, table_index_on_page=1, rows=[["A", "B"], ["3", "4"]])
    m_groups, _ = group_tables([m1, m2], ExtractionConfig(merge="all", deduplicate_headers=False))
    assert len(m_groups) == 1
    assert m_groups[0].rows == [["1", "2"], ["A", "B"], ["3", "4"]]


def test_schema_symmetric_types_invalid_merge_eu_numbers_and_continuation_section_row() -> None:
    import pytest

    from pdf_table_extractor.schema import _column_types_compatible

    # 1. Symmetric column-type compatibility checks.
    assert _column_types_compatible(("date", "date"), ("currency", "numeric")) is False
    assert _column_types_compatible(("currency", "numeric"), ("date", "date")) is False
    assert _column_types_compatible(("text", "text"), ("date", "currency")) is False
    assert _column_types_compatible(("date", "currency"), ("text", "text")) is False
    assert _column_types_compatible(("numeric", "text"), ("currency", "text")) is True

    # 2. Invalid merge mode raises ValueError instead of silently acting like "none".
    with pytest.raises(ValueError, match="Unsupported merge mode"):
        group_tables([], ExtractionConfig(merge="typo_mode"))  # type: ignore[arg-type]

    # 3. European comma-decimal numbers & currencies + $-45.00.
    assert classify_cell("1.234,56") == "numeric"
    assert classify_cell("12,5%") == "numeric"
    assert classify_cell("149,50 €") == "currency"
    assert classify_cell("€1.234,56") == "currency"
    assert classify_cell("$-45.00") == "currency"
    assert classify_cell("1 200,00 zł") == "currency"

    # 4. Leading 1-cell section divider row on a headerless continuation is preserved (not dropped).
    spans = [(0.1, 0.3), (0.3, 0.7), (0.7, 0.9)]
    p1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=spans,
        rows=[
            ["Date", "Item", "Amount"],
            ["2026-01-01", "Widget", "$10.00"],
        ],
    )
    p2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=spans,
        rows=[
            ["WEST REGION", "", ""],
            ["2026-01-02", "Gadget", "$25.00"],
            ["2026-01-03", "Bolt", "$5.00"],
        ],
    )
    groups, _ = group_tables([p1, p2], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    assert groups[0].rows[1] == ["WEST REGION", "", ""]
    assert len(groups[0].rows) == 4


def test_stacked_header_no_stale_merge_reuse_1col_banner_guard_and_group_all_spans() -> None:
    # 1. After flatten_stacked_headers shrinks rows, pre-flatten merges must NOT re-trigger step 2
    #    and merge flattened header row 0 with data row 1.
    t1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[
            ["Region North", "Q2 - Sales Q2 - Cost - 100", "Q2 - Sales Q2 - Cost - 50"],
            ["Baseline", "1", "2"],
        ],
    )
    t2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[
            ["Region", "Q2", ""],
            ["", "Sales", "Cost"],
            ["North", "100", "50"],
        ],
        horizontal_merges=[(0, 1, 3)],
    )
    groups, _ = group_tables([t1, t2], ExtractionConfig(merge="schema"))
    assert len(groups) == 2
    assert groups[1].schema.headers == ("Region", "Q2 - Sales", "Q2 - Cost")
    assert groups[1].rows == [["North", "100", "50"]]

    # 2. 1-column table must not trigger step 3 orphan banner match and silently swallow row 0.
    one_col_1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[["Notes"], ["Alpha"]],
    )
    one_col_2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[["Intro"], ["Notes"], ["Beta"]],
    )
    one_col_groups, _ = group_tables([one_col_1, one_col_2], ExtractionConfig(merge="schema"))
    assert all(
        "Intro" in [r[0] for r in g.rows] or g.schema.headers == ("Intro",)
        for g in one_col_groups
        if any("Beta" in r for r in g.rows)
    )

    # 3. merge='all' clears column_x_spans when later tables pad max_cols beyond first_schema.
    narrow = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
        rows=[["A", "B"], ["1", "2"]],
    )
    wide = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=[(0.1, 0.4), (0.4, 0.7), (0.7, 0.9)],
        rows=[["A", "B", "C"], ["3", "4", "5"]],
    )
    all_groups, _ = group_tables([narrow, wide], ExtractionConfig(merge="all"))
    assert len(all_groups) == 1
    assert all_groups[0].schema.num_columns == 3
    assert all_groups[0].schema.column_x_spans is None


def test_incremental_grouper_parity_and_header_match_short_circuit() -> None:
    """_IncrementalTableGrouper matches group_tables exactly for merge='schema' and 'none',
    and headers_match short-circuiting preserves exact fuzzy match/reject boundaries.
    """
    from pdf_table_extractor.schema import _IncrementalTableGrouper

    spans = [(0.05, 0.35), (0.35, 0.65), (0.65, 0.95)]
    tables = [
        ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["Region", "Q1", ""],
                ["", "Sales", "Cost"],
                ["North", "$100", "$60"],
            ],
            horizontal_merges=[(0, 1, 3)],
        ),
        ExtractedTable(
            page_number=2,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["South", "$200", "$110"],
                ["Region", "Q1 - Sales", "Q1 - Cost"],
                ["West", "$150", "$80"],
            ],
        ),
        ExtractedTable(
            page_number=2,
            table_index_on_page=2,
            column_x_spans=[(0.1, 0.5), (0.5, 0.9)],
            rows=[["Code", "Status"], ["A1", "OK"]],
        ),
        ExtractedTable(
            page_number=3,
            table_index_on_page=1,
            column_x_spans=spans,
            rows=[
                ["Region", "Q1", ""],
                ["", "Sales", "Cost"],
                ["East", "$300", "$170"],
            ],
            horizontal_merges=[(0, 1, 3)],
        ),
    ]

    from typing import Literal

    merge_modes: tuple[Literal["schema", "none"], ...] = ("schema", "none")
    for merge_mode in merge_modes:
        cfg = ExtractionConfig(merge=merge_mode)
        batch_groups, batch_map = group_tables(tables, cfg)
        inc = _IncrementalTableGrouper(cfg)
        for tbl in tables:
            inc.add_table(tbl)
        assert inc.table_to_group == batch_map
        assert len(inc.groups) == len(batch_groups)
        for g_inc, g_batch in zip(inc.groups, batch_groups, strict=True):
            assert g_inc.group_id == g_batch.group_id
            assert g_inc.schema == g_batch.schema
            assert g_inc.rows == g_batch.rows
            assert g_inc.sources == g_batch.sources

    # Short-circuit boundary checks in headers_match.
    assert (
        headers_match(
            ("date", "item", "amount", "notes"),
            ("date", "item", "amount", "completely_different_header"),
            mean_threshold=0.80,
            min_col_threshold=0.55,
        )
        is False
    )
    assert (
        headers_match(
            ("date", "item", "amount"),
            ("date", "itern", "am0unt"),
            mean_threshold=0.75,
            min_col_threshold=0.55,
        )
        is True
    )


def test_partial_superheader_merged_2col_banner_and_single_cell_drop() -> None:
    """Partial-width super-headers flatten instead of becoming titles; merged 2-col banners
    promote cleanly; single-populated-cell noise tables are dropped during normalization.
    """
    # 1. Partial-width super-header "RCH" spanning cols 2..4 (with cols 0..1 vertically merged)
    #    must NOT be stripped as a full-width title banner; flatten_stacked_headers combines it.
    rch_tbl = ExtractedTable(
        page_number=13,
        table_index_on_page=1,
        horizontal_merges=[(0, 2, 4)],
        rows=[
            ["", "", "RCH", ""],
            ["TSR", "Sample", "Past", "Deformation"],
            ["1.40%", "75%", "3800", "10 mm"],
            ["1.60%", "66%", "6100", "10 mm"],
            ["1.80%", "65%", "6100", "8 mm"],
        ],
    )
    rch_groups, _ = group_tables([rch_tbl], ExtractionConfig(merge="schema"))
    assert len(rch_groups) == 1
    assert rch_groups[0].schema.title is None
    assert rch_groups[0].schema.has_header is True
    assert rch_groups[0].schema.headers == ("TSR", "Sample", "RCH - Past", "RCH - Deformation")
    assert len(rch_groups[0].rows) == 3

    # 2. 2-column table with explicit full-width merge (0, 0, 2) promotes row 0 to schema.title.
    kv_merged = ExtractedTable(
        page_number=3,
        table_index_on_page=2,
        horizontal_merges=[(0, 0, 2)],
        rows=[
            ["Binder Content", ""],
            ["Initial Mass", "1040"],
            ["Final Mass", "984.6"],
            ["Difference", "55.4"],
        ],
    )
    kv_groups, _ = group_tables([kv_merged], ExtractionConfig(merge="schema"))
    assert len(kv_groups) == 1
    assert kv_groups[0].schema.title == "Binder Content"
    assert kv_groups[0].schema.has_header is False
    assert kv_groups[0].rows == [
        ["Initial Mass", "1040"],
        ["Final Mass", "984.6"],
        ["Difference", "55.4"],
    ]

    # 3. Unmerged 2-column table with an empty right cell in row 0 must NOT strip row 0 as title.
    kv_unmerged = ExtractedTable(
        page_number=3,
        table_index_on_page=3,
        rows=[
            ["Metric", ""],
            ["Initial Mass", "1040"],
            ["Final Mass", "984.6"],
        ],
    )
    unmerged_groups, _ = group_tables([kv_unmerged], ExtractionConfig(merge="schema"))
    assert len(unmerged_groups) == 1
    assert unmerged_groups[0].schema.title is None

    # 4. Single-populated-cell garbage tables (e.g. ["ARIS", "", ""] or [["8"]]) are dropped.
    junk_1x1 = ExtractedTable(page_number=1, table_index_on_page=1, rows=[["8"]])
    junk_1x3 = ExtractedTable(page_number=8, table_index_on_page=1, rows=[["ARIS", "", ""]])
    junk_groups, _ = group_tables([junk_1x1, junk_1x3], ExtractionConfig(merge="schema"))
    assert junk_groups == []


def test_symbol_only_headers_never_match_or_delete_dash_rows() -> None:
    """Medium #2: All-empty normalized headers must not match with 1.0 or drop dash rows."""
    from pdf_table_extractor.schema import _raw_row_matches_headers

    assert headers_match(("", "", ""), ("", "", "")) is False
    assert _raw_row_matches_headers(("", "", ""), ["-", "-", "-"]) is False
    assert headers_match(("a", ""), ("", "b"), mean_threshold=0.0, min_col_threshold=0.0) is False
    # Partially blank headers with at least one non-empty match still work.
    assert headers_match(("date", ""), ("date", "")) is True

    sym_t1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[
            ["#", "%", "$"],
            ["1", "50%", "$10"],
            ["-", "-", "-"],
            ["2", "60%", "$20"],
        ],
    )
    sym_t2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[
            ["*", "†", "‡"],
            ["foo", "bar", "baz"],
        ],
    )
    groups, _ = group_tables([sym_t1, sym_t2], ExtractionConfig(merge="schema"))
    assert len(groups) == 2
    assert ["-", "-", "-"] in groups[0].rows
    assert groups[0].rows == [["1", "50%", "$10"], ["-", "-", "-"], ["2", "60%", "$20"]]


def test_normalize_header_text_preserves_unicode_combining_marks() -> None:
    """Medium #3: Combining marks (Mn/Mc) in Hindi/Indic/Thai headers must be preserved."""
    assert normalize_header_text("दिनांक") == "दिनांक"
    hindi_forms = [normalize_header_text(w) for w in ("राम", "रीम", "रूम")]
    assert len(set(hindi_forms)) == 3
    assert normalize_header_text("วันที่") != normalize_header_text("วันที")
    # Punctuation / symbols still normalize to spaces (Hebrew gershayim == ASCII quote).
    assert normalize_header_text("סה״כ") == normalize_header_text('סה"כ')
    assert normalize_header_text("foo_bar / baz") == "foo bar baz"

    # Distinct Hindi headers must NOT falsely merge into one group.
    hi_1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[["राम", "दिनांक"], ["100", "2026-01-01"]],
    )
    hi_2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[["रीम", "दिनांक"], ["200", "2026-01-02"]],
    )
    groups, _ = group_tables([hi_1, hi_2], ExtractionConfig(merge="schema", header_similarity=0.95))
    assert len(groups) == 2


def test_wide_empty_edge_column_preserved_for_headerless_continuation() -> None:
    """Medium #4: Wide empty edge columns (width >= 0.06) survive pruning so continuations merge."""
    spans_4 = [(0.05, 0.30), (0.30, 0.45), (0.45, 0.65), (0.65, 0.95)]
    p1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=spans_4,
        rows=[
            ["Item", "Qty", "Price", "Notes"],
            ["Widget", "2", "$10.00", "Priority"],
            ["Gadget", "5", "$25.00", ""],
        ],
    )
    # Page 2 headerless continuation has completely empty wide "Notes" column (width 0.30).
    p2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=spans_4,
        rows=[
            ["Cable", "10", "$5.00", ""],
            ["Adapter", "3", "$15.00", ""],
        ],
    )
    groups, _ = group_tables([p1, p2], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    assert groups[0].schema.num_columns == 4
    assert groups[0].page_numbers == [1, 2]
    assert len(groups[0].rows) == 4
    assert groups[0].rows[2] == ["Cable", "10", "$5.00", ""]

    # Narrow ghost border edge column (< 0.06) IS still pruned cleanly.
    ghost_tbl = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=[(0.0, 0.02), (0.05, 0.50), (0.50, 0.95), (0.95, 0.99)],
        rows=[["", "Key", "Value", ""], ["", "A", "1", ""]],
    )
    ghost_groups, _ = group_tables([ghost_tbl], ExtractionConfig(merge="schema"))
    assert len(ghost_groups) == 1
    assert ghost_groups[0].schema.num_columns == 2


def test_schema_mixed_confidences_stacked_group_all_and_boundary_helpers() -> None:
    """M25: Mixed None/populated cell_confidences, stacked merge='all', and helper boundaries."""
    from pdf_table_extractor.schema import _column_types_compatible

    spans = [(0.1, 0.5), (0.5, 0.9)]
    # 1. Mixed None -> populated and populated -> None confidences under merge="schema".
    t_native = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        column_x_spans=spans,
        rows=[["Item", "Price"], ["Native1", "$10.00"]],
        cell_confidences=None,
    )
    t_ocr_narrow_conf = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        column_x_spans=spans,
        rows=[["Ocr2", "$20.00"]],
        # Intentionally shorter confidence row to test padding alignment.
        cell_confidences=[[0.92]],
    )
    t_native_tail = ExtractedTable(
        page_number=3,
        table_index_on_page=1,
        column_x_spans=spans,
        rows=[["Native3", "$30.00"]],
        cell_confidences=None,
    )
    g_mixed, _ = group_tables(
        [t_native, t_ocr_narrow_conf, t_native_tail],
        ExtractionConfig(merge="schema"),
    )
    assert len(g_mixed) == 1
    assert len(g_mixed[0].rows) == 3
    assert g_mixed[0].cell_confidences == [
        [None, None],
        [0.92, None],
        [None, None],
    ]

    # 2. merge="all" with stacked headers + mixed confidences aligns lengths cleanly.
    stacked_ocr = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        horizontal_merges=[(0, 1, 3)],
        rows=[
            ["Item", "Q1", ""],
            ["", "Qty", "Total"],
            ["Desk", "2", "$400"],
        ],
        cell_confidences=[
            [0.99, 0.99, None],
            [None, 0.98, 0.97],
            [0.95, 0.91, 0.93],
        ],
    )
    plain_native = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[["Chair", "4"]],
        cell_confidences=None,
    )
    g_all, _ = group_tables([stacked_ocr, plain_native], ExtractionConfig(merge="all"))
    assert len(g_all) == 1
    assert len(g_all[0].rows) == 2
    assert g_all[0].cell_confidences is not None
    assert len(g_all[0].cell_confidences) == len(g_all[0].rows)
    assert g_all[0].cell_confidences[0] == [0.95, 0.91, 0.93]
    assert g_all[0].cell_confidences[1] == [None, None, None]

    # 3. All-empty merge="all" returns ([], {}).
    empty_all, empty_map = group_tables(
        [ExtractedTable(page_number=1, table_index_on_page=1, rows=[[" ", ""]])],
        ExtractionConfig(merge="all"),
    )
    assert empty_all == []
    assert empty_map == {}

    # 4. Single-row headerless table under merge="none" exercises single-row schema typing.
    single_row = ExtractedTable(page_number=1, table_index_on_page=1, rows=[["Alpha", "42"]])
    g_none, _ = group_tables([single_row], ExtractionConfig(merge="none"))
    assert len(g_none) == 1
    assert g_none[0].schema.column_types == ("text", "numeric")

    # 5. relative_column_x_iou width-ratio rejection & degenerate inputs.
    assert relative_column_x_iou((), ()) == 0.0
    assert relative_column_x_iou(((0.1, 0.1),), ((0.1, 0.5),)) == 0.0
    # Width ratio 0.30 / 0.80 = 0.375 < 0.85 -> rejected cleanly (0.0).
    assert relative_column_x_iou(((0.1, 0.5), (0.5, 0.9)), ((0.1, 0.25), (0.25, 0.40))) == 0.0

    # 6. _column_types_compatible boundary cases (mismatched len, empty columns).
    assert _column_types_compatible(("text",), ("text", "numeric")) is False
    assert _column_types_compatible(("empty", "empty"), ("empty", "empty")) is True
    assert _column_types_compatible(("text", "empty"), ("text", "numeric")) is True
