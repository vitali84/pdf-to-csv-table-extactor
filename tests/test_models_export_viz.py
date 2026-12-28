"""Tests for core data models, CSV/manifest/ZIP exporter, and headless debug overlays."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from pdf_table_extractor.debug_viz import render_debug_overlay, save_debug_overlays
from pdf_table_extractor.exporter import (
    build_manifest,
    export_result,
    export_result_zip,
    export_result_zip_bytes,
    render_group_csv_text,
    write_group_csv,
)
from pdf_table_extractor.models import (
    BoundingBox,
    ExtractedTable,
    ExtractionResult,
    PageImage,
    TableGroup,
    TableSchema,
    TableSourceRef,
)


def _sample_group(*, has_header: bool = True, title: str | None = "Monthly Summary") -> TableGroup:
    schema = TableSchema(
        has_header=has_header,
        headers=("Date", "Amount") if has_header else ("col_1", "col_2"),
        normalized_headers=("date", "amount") if has_header else ("col_1", "col_2"),
        num_columns=2,
        column_types=("date", "currency"),
        column_x_spans=((0.1, 0.4), (0.4, 0.9)),
        title=title,
    )
    return TableGroup(
        group_id=1,
        slug="table_01_date_amount",
        schema=schema,
        rows=[["2026-01-01", "$10.00"], ["2026-01-02", "$25.50"]],
        sources=[
            TableSourceRef(
                page_number=1,
                table_index_on_page=1,
                bbox=BoundingBox(0.1, 0.2, 0.9, 0.5),
                row_count=1,
                header_deduplicated=False,
                matched_as="initial",
            ),
            TableSourceRef(
                page_number=2,
                table_index_on_page=1,
                bbox=BoundingBox(0.1, 0.1, 0.9, 0.3),
                row_count=1,
                header_deduplicated=True,
                matched_as="header_match",
            ),
        ],
    )


def test_bounding_box_and_model_helpers() -> None:
    box = BoundingBox.from_pixels(-10, 50, 1200, 500, image_width=1000, image_height=1000)
    assert box.x1 == 0.0
    assert box.y1 == 0.05
    assert box.x2 == 1.0
    assert box.y2 == 0.5
    assert box.width == 1.0
    assert box.height == 0.45
    assert round(box.area, 4) == 0.45
    assert box.to_pixels(1000, 1000) == (0, 50, 1000, 500)
    assert box.to_dict() == {"x1": 0.0, "y1": 0.05, "x2": 1.0, "y2": 0.5}

    empty_tbl = ExtractedTable(page_number=1, table_index_on_page=1, rows=[[" ", ""]])
    assert empty_tbl.is_empty is True
    assert empty_tbl.num_rows == 1
    assert empty_tbl.num_columns == 2

    non_empty_tbl = ExtractedTable(page_number=1, table_index_on_page=1, rows=[["A", "1"]])
    assert non_empty_tbl.is_empty is False


def test_exporter_csv_bom_manifest_and_zip(tmp_path: Path) -> None:
    group = _sample_group(has_header=True)
    assert group.page_numbers == [1, 2]
    assert len(group.csv_rows()) == 3

    plain_csv = render_group_csv_text(group, utf8_bom=False)
    bom_csv = render_group_csv_text(group, utf8_bom=True)
    assert not plain_csv.startswith("\ufeff")
    assert bom_csv.startswith("\ufeffDate,Amount\n")

    bom_file = write_group_csv(group, tmp_path / "bom.csv", utf8_bom=True)
    assert bom_file.read_bytes().startswith(b"\xef\xbb\xbf")

    headerless_group = _sample_group(has_header=False, title=None)
    assert len(headerless_group.csv_rows()) == 2
    assert "title" not in headerless_group.schema.to_dict()

    result = ExtractionResult(
        source_pdf=tmp_path / "report.pdf",
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=2,
        processed_pages=[1, 2],
        raw_tables=[],
        groups=[group],
        warnings=["Sample warning"],
    )

    manifest = build_manifest(result, {1: "report_table_01_date_amount.csv"})
    assert manifest["logical_table_count"] == 1
    assert manifest["tables"][0]["schema"]["title"] == "Monthly Summary"
    assert manifest["tables"][0]["csv_file"] == "report_table_01_date_amount.csv"

    out_no_manifest = export_result(result, tmp_path / "no_man", write_manifest=False)
    assert out_no_manifest["manifest_path"] is None
    assert len(out_no_manifest["csv_files"]) == 1

    out_with_manifest = export_result(result, tmp_path / "with_man", write_manifest=True)
    assert out_with_manifest["manifest_path"].is_file()
    parsed_man = json.loads(out_with_manifest["manifest_path"].read_text(encoding="utf-8"))
    assert parsed_man["warnings"] == ["Sample warning"]

    zip_bytes = export_result_zip_bytes(result, include_manifest=False, utf8_bom=True)
    assert len(zip_bytes) > 0
    zip_path = export_result_zip(result, tmp_path / "out.zip", include_manifest=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "report_table_01_date_amount.csv" in names
        assert "report_manifest.json" in names


def test_exporter_preserves_dotted_directory_stem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C2: Python API export_csvs()/export_zip()/export_result() preserve dotted dir names."""
    from pdf_table_extractor import ExtractionConfig, extract_tables

    dotted_dir = tmp_path / "scans_v1.2"
    dotted_dir.mkdir()
    Image.new("RGB", (40, 40), (255, 255, 255)).save(dotted_dir / "page1.png")

    # End-to-end extraction from dotted directory + export_csvs() / export_zip()
    res = extract_tables(dotted_dir, ExtractionConfig(text_source="native"))
    exported = res.export_csvs(tmp_path / "py_out")
    assert exported["manifest_path"].name == "scans_v1.2_manifest.json"

    zip_file = res.export_zip(tmp_path / "py_zip" / "scans_v1.2_tables.zip")
    with zipfile.ZipFile(zip_file) as zf:
        assert "scans_v1.2_manifest.json" in zf.namelist()

    # Non-empty groups also preserve `.2` in CSV filenames and ZIP entries.
    group = _sample_group(has_header=True)
    dir_result = ExtractionResult(
        source_pdf=dotted_dir,
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[group],
    )
    out = export_result(dir_result, tmp_path / "dir_csvs")
    assert out["manifest_path"].name == "scans_v1.2_manifest.json"
    assert [p.name for p in out["csv_files"]] == ["scans_v1.2_table_01_date_amount.csv"]

    zip_out = dir_result.export_zip(tmp_path / "dir_zip" / "bundle.zip")
    with zipfile.ZipFile(zip_out) as zf:
        assert set(zf.namelist()) == {
            "scans_v1.2_table_01_date_amount.csv",
            "scans_v1.2_manifest.json",
        }

    # Relative "." directory resolves to the actual directory name instead of empty stem.
    monkeypatch.chdir(dotted_dir)
    dot_result = ExtractionResult(
        source_pdf=Path("."),
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[group],
    )
    dot_out = export_result(dot_result, tmp_path / "dot_out")
    assert dot_out["manifest_path"].name == "scans_v1.2_manifest.json"


def test_debug_viz_overlays_cover_headers_continuations_unmatched_and_nobbox(
    tmp_path: Path,
) -> None:
    page = PageImage(
        page_number=2,
        image_index=0,
        image=Image.new("RGB", (800, 600), (255, 255, 255)),
        width=800,
        height=600,
        source_mode="render",
        skew_angle=-1.75,
    )
    group = _sample_group(has_header=True)
    tbl_matched = ExtractedTable(
        page_number=2,
        image_index=0,
        table_index_on_page=1,
        rows=[["Date", "Amount"], ["2026-01-02", "$25.50"]],
        bbox=BoundingBox(0.1, 0.1, 0.9, 0.4),
        cell_bboxes=[
            [BoundingBox(0.1, 0.1, 0.5, 0.25), BoundingBox(0.5, 0.1, 0.9, 0.25)],
            [BoundingBox(0.1, 0.25, 0.5, 0.4), None],
        ],
    )
    tbl_unmatched = ExtractedTable(
        page_number=2,
        image_index=0,
        table_index_on_page=2,
        rows=[["X", "Y"]],
        bbox=BoundingBox(0.1, 0.5, 0.5, 0.7),
    )
    tbl_no_bbox = ExtractedTable(
        page_number=2,
        image_index=0,
        table_index_on_page=3,
        rows=[["No", "Box"]],
        bbox=None,
    )

    table_to_group = {(2, 0, 1): 1}
    annotated = render_debug_overlay(
        page, [tbl_matched, tbl_unmatched, tbl_no_bbox], table_to_group, {1: group}
    )
    assert annotated.size == (800, 600)

    saved = save_debug_overlays(
        tmp_path / "doc.pdf",
        [page],
        [tbl_matched, tbl_unmatched, tbl_no_bbox],
        table_to_group,
        [group],
        tmp_path / "debug",
    )
    assert len(saved) == 1
    assert saved[0].is_file()

    # Headerless continuation on image_index=1 must NOT highlight row 0 in amber.
    cont_page = PageImage(
        page_number=2,
        image_index=1,
        image=Image.new("RGB", (400, 300), (255, 255, 255)),
        width=400,
        height=300,
        source_mode="embedded",
    )
    cont_group = TableGroup(
        group_id=1,
        slug="table_01_date_amount",
        schema=group.schema,
        rows=[["2026-01-03", "$30.00"]],
        sources=[
            TableSourceRef(
                page_number=2,
                image_index=0,
                table_index_on_page=1,
                bbox=BoundingBox(0.1, 0.1, 0.9, 0.4),
                row_count=1,
                matched_as="header_match",
            ),
            TableSourceRef(
                page_number=2,
                image_index=1,
                table_index_on_page=1,
                bbox=BoundingBox(0.1, 0.1, 0.9, 0.4),
                row_count=1,
                matched_as="continuation",
            ),
        ],
    )
    tbl_cont = ExtractedTable(
        page_number=2,
        image_index=1,
        table_index_on_page=1,
        rows=[["2026-01-03", "$30.00"]],
        bbox=BoundingBox(0.1, 0.1, 0.9, 0.4),
        cell_bboxes=[[BoundingBox(0.1, 0.1, 0.5, 0.4), BoundingBox(0.5, 0.1, 0.9, 0.4)]],
    )
    cont_overlay = render_debug_overlay(cont_page, [tbl_cont], {(2, 1, 1): 1}, {1: cont_group})
    # Center of cell (0, 0): blue group tint (B > R), NOT amber header tint (R > B).
    r, g, b = cont_overlay.getpixel((120, 75))  # type: ignore[misc]
    assert b > r, f"Expected blue continuation tint (not amber header highlight), got {(r, g, b)}"


def test_pythonic_table_group_and_result_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    import sys
    import types
    from typing import Any

    # Group with duplicate column names + blank header to verify safe disambiguation.
    dup_schema = TableSchema(
        has_header=True,
        headers=("State", "Handgun", "Handgun", ""),
        normalized_headers=("state", "handgun", "handgun", ""),
        num_columns=4,
        column_types=("text", "numeric", "numeric", "text"),
        title="Sample Report",
    )
    group = TableGroup(
        group_id=1,
        slug="table_01_state_handgun",
        schema=dup_schema,
        rows=[["Alabama", "100", "20", "ok"], ["Alaska", "50", "5", "a|b"]],
        sources=[TableSourceRef(1, 1, None, 2, False, "initial")],
    )

    assert len(group) == 2
    assert group.headers == ("State", "Handgun", "Handgun", "")
    assert group.column_names == ["State", "Handgun", "Handgun_2", "col_4"]
    assert group.title == "Sample Report"

    expected_records = [
        {"State": "Alabama", "Handgun": "100", "Handgun_2": "20", "col_4": "ok"},
        {"State": "Alaska", "Handgun": "50", "Handgun_2": "5", "col_4": "a|b"},
    ]
    assert group.to_records() == expected_records
    assert list(group) == expected_records
    assert group.to_columns() == {
        "State": ["Alabama", "Alaska"],
        "Handgun": ["100", "50"],
        "Handgun_2": ["20", "5"],
        "col_4": ["ok", "a|b"],
    }
    assert group.to_rows(include_header=False) == [
        ["Alabama", "100", "20", "ok"],
        ["Alaska", "50", "5", "a|b"],
    ]
    assert len(group.to_rows(include_header=True)) == 3
    assert group.to_csv_string().startswith("State,Handgun,Handgun,")
    assert json.loads(group.to_json()) == expected_records

    md = group.to_markdown()
    assert "### Sample Report" in md
    assert "| State | Handgun | Handgun |  |" in md
    assert "a\\|b" in md

    # Mocked Pandas & Polars DataFrame conversions (work with or without optional libs installed)
    fake_pandas = types.ModuleType("pandas")
    fake_pandas.DataFrame = lambda data: {"pandas_cols": data}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)
    assert group.to_dataframe()["pandas_cols"]["Handgun_2"] == ["20", "5"]

    fake_polars = types.ModuleType("polars")
    fake_polars.DataFrame = lambda data: {"polars_cols": data}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polars", fake_polars)
    assert group.to_polars()["polars_cols"]["State"] == ["Alabama", "Alaska"]
    monkeypatch.undo()

    # Verify helpful ImportError when optional polars / pandas are missing
    real_import = builtins.__import__

    def _block_df_libs(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("pandas", "polars"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_df_libs)
    with pytest.raises(ImportError, match="pip install pandas"):
        group.to_dataframe()
    with pytest.raises(ImportError, match="pip install polars"):
        group.to_polars()
    monkeypatch.undo()

    # ExtractionResult pythonic protocols: len, iter, indexing by int/slug, dict/json/md/df
    result = ExtractionResult(
        source_pdf=tmp_path / "sample.pdf",
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[group],
    )
    assert len(result) == 1
    assert result.tables == [group]
    assert list(result) == [group]
    assert result[0] is group
    assert result[:1] == [group]
    assert result["table_01_state_handgun"] is group
    with pytest.raises(KeyError):
        _ = result["missing_slug"]
    with pytest.raises(TypeError):
        _ = result[3.14]  # type: ignore[call-overload]

    # Verify LF consistency between disk CSV and in-memory CSV + stem sanitization + \r in markdown.
    csv_disk = write_group_csv(group, tmp_path / "lf_check.csv")
    assert b"\r\n" not in csv_disk.read_bytes()
    assert csv_disk.read_text(encoding="utf-8") == render_group_csv_text(group)

    safe_export = export_result(
        result, tmp_path / "safe_out", stem_override="../../evil/report", write_manifest=True
    )
    assert all(p.parent == tmp_path / "safe_out" for p in safe_export["csv_files"])
    assert safe_export["csv_files"][0].name.startswith("report_")

    cr_group = TableGroup(
        group_id=2,
        slug="table_02_cr",
        schema=TableSchema(True, ("A", "B"), ("a", "b"), 2, ("text", "text")),
        rows=[["hello\r\nworld", "x\ry"]],
    )
    assert "\r" not in cr_group.to_markdown()

    assert result.to_records() == {"table_01_state_handgun": expected_records}
    assert result.source == result.source_pdf
    parsed_full = json.loads(result.to_json())
    assert parsed_full["tables"][0]["records"] == expected_records
    assert "## table_01_state_handgun" in result.to_markdown()
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)
    monkeypatch.setitem(sys.modules, "polars", fake_polars)
    dfs = result.to_dataframes()
    assert list(dfs.keys()) == ["table_01_state_handgun"]
    assert dfs["table_01_state_handgun"]["pandas_cols"]["State"] == ["Alabama", "Alaska"]
    pl_dfs = result.to_polars()
    assert pl_dfs["table_01_state_handgun"]["polars_cols"]["State"] == ["Alabama", "Alaska"]


def test_unique_column_names_suffix_collision() -> None:
    """F9: _unique_column_names prevents duplicate _N suffixes across orderings."""
    from pdf_table_extractor.models import _unique_column_names

    cols_a = _unique_column_names(("A", "A", "A_2"), 3)
    assert len(cols_a) == len(set(cols_a)) == 3
    cols_b = _unique_column_names(("A_2", "A", "A"), 3)
    assert len(cols_b) == len(set(cols_b)) == 3

    grp = TableGroup(
        group_id=1,
        slug="table_01_a",
        schema=TableSchema(True, ("A", "A", "A_2"), ("a", "a", "a_2"), 3, ("text", "text", "text")),
        rows=[["1", "2", "3"]],
    )
    recs = grp.to_records()
    assert len(recs[0]) == 3
    assert set(recs[0].values()) == {"1", "2", "3"}


def test_table_group_csv_rows_and_to_rows_return_defensive_copies() -> None:
    """Low #6: Mutating rows returned by csv_rows()/to_rows() must never mutate group.rows."""
    group = _sample_group(has_header=True)
    orig_snapshot = [list(r) for r in group.rows]

    csv_copy = group.csv_rows()
    csv_copy[0][0] = "MUTATED_HEADER"
    csv_copy[1][0] = "MUTATED_CELL"
    csv_copy.append(["EXTRA", "ROW"])
    assert group.rows == orig_snapshot
    assert group.schema.headers == ("Date", "Amount")

    rows_with_header = group.to_rows(include_header=True)
    rows_with_header[1][1] = "$999.99"
    assert group.rows == orig_snapshot

    rows_no_header = group.to_rows(include_header=False)
    rows_no_header[0][0] = "MUTATED_AGAIN"
    assert group.rows == orig_snapshot


def test_exporter_validation_degenerate_stem_and_utf8_byte_cap(tmp_path: Path) -> None:
    """M25 & Low #3: Exporter validates delimiter/normalize_numbers and bounds UTF-8 stem bytes."""
    from pdf_table_extractor.exporter import _safe_export_stem

    group = _sample_group(has_header=True)
    result = ExtractionResult(
        source_pdf=tmp_path / "doc.pdf",
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[group],
    )

    for bad_delim in (":", ",,", ""):
        with pytest.raises(ValueError, match="Unsupported csv_delimiter"):
            render_group_csv_text(group, delimiter=bad_delim)
        with pytest.raises(ValueError, match="Unsupported csv_delimiter"):
            write_group_csv(group, tmp_path / "bad.csv", delimiter=bad_delim)
        with pytest.raises(ValueError, match="Unsupported csv_delimiter"):
            export_result(result, tmp_path / "out", delimiter=bad_delim)
        with pytest.raises(ValueError, match="Unsupported csv_delimiter"):
            export_result_zip_bytes(result, delimiter=bad_delim)

    with pytest.raises(ValueError, match="Unsupported normalize_numbers"):
        render_group_csv_text(group, normalize_numbers="us")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported normalize_numbers"):
        write_group_csv(group, tmp_path / "bad2.csv", normalize_numbers="us")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported normalize_numbers"):
        export_result(result, tmp_path / "out2", normalize_numbers="us")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported normalize_numbers"):
        export_result_zip_bytes(result, normalize_numbers="us")  # type: ignore[arg-type]

    # Degenerate stems fall back cleanly to "output".
    for raw_stem in ("..", ".", "...", "///", "..\\..", "   "):
        assert _safe_export_stem(raw_stem, Path("fallback.pdf")) == (
            "fallback" if raw_stem == "   " else "output"
        )
    assert _safe_export_stem(None, Path("...")) == "output"

    # Multi-byte UTF-8 stems are capped cleanly at <= 150 bytes without corrupting code points.
    for long_stem in ("a" * 300, "א" * 200, "日" * 100, "a" + "日" * 100, "𐌀" * 80):
        safe = _safe_export_stem(long_stem, Path("doc.pdf"))
        encoded = safe.encode("utf-8")
        assert 0 < len(encoded) <= 150
        exported = export_result(result, tmp_path / "utf8_out", stem_override=long_stem)
        for csv_path in exported["csv_files"]:
            assert len(csv_path.name.encode("utf-8")) <= 255
            assert csv_path.is_file()
        assert len(exported["manifest_path"].name.encode("utf-8")) <= 255
        assert exported["manifest_path"].is_file()
