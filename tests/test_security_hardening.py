"""Security and robustness regression tests (ReDoS, formula injection, PDF/ZIP bombs, bounds)."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import pytest

from pdf_table_extractor.exporter import render_group_csv_text, sanitize_csv_cell
from pdf_table_extractor.languages import (
    MAX_PACK_ZIP_FILES,
    install_language_pack_from_path,
    load_installed_languages,
)
from pdf_table_extractor.models import (
    ExtractedTable,
    ExtractionConfig,
    TableGroup,
    TableSchema,
)
from pdf_table_extractor.pdf_loader import load_pdf_pages
from pdf_table_extractor.preprocess import clean_cell_text
from pdf_table_extractor.schema import classify_cell, normalize_table_grid


def test_classify_cell_no_quadratic_redos() -> None:
    """Adversarial Unicode & ASCII whitespace payloads must complete in linear time (<25ms)."""
    payloads = [
        "$" + "\u00a0" * 10_000 + "x",
        "+" + " " * 10_000 + "x",
        "123" + "\u00a0" * 10_000 + "!",
    ]
    for payload in payloads:
        t0 = time.perf_counter()
        assert classify_cell(payload) == "text"
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 25.0, f"classify_cell took {elapsed_ms:.1f}ms on adversarial payload"

    assert clean_cell_text("foo\u00a0\u00a0\u2009bar") == "foo bar"
    assert classify_cell("$ 1,234.50") == "currency"
    assert classify_cell("-42.5%") == "numeric"
    assert classify_cell("2026-11-28") == "date"


def test_csv_formula_guard_modes() -> None:
    schema = TableSchema(
        has_header=True,
        headers=("=HEADER", "Amount", "Note"),
        normalized_headers=("header", "amount", "note"),
        num_columns=3,
        column_types=("text", "numeric", "text"),
    )
    group = TableGroup(
        group_id=1,
        slug="table_01",
        schema=schema,
        rows=[
            ["=CMD|' /C calc'!A0", "-123.45", "+42%"],
            ["@SUM(1+1)", "-2+3+cmd|' /C calc'!A0", "  =HYPERLINK()"],
            ["normal", "100", "ok"],
        ],
    )

    raw_csv = render_group_csv_text(group, formula_guard="none")
    assert "=CMD|" in raw_csv

    nn_csv = render_group_csv_text(group, formula_guard="non_numeric")
    assert "'=HEADER" in nn_csv
    assert "'=CMD|" in nn_csv
    assert ",-123.45," in nn_csv  # Plain signed numeric value preserved
    assert ",+42%" in nn_csv
    assert "'@SUM(1+1)" in nn_csv
    assert "'-2+3+cmd|" in nn_csv
    assert "'  =HYPERLINK()" in nn_csv

    strict_csv = render_group_csv_text(group, formula_guard="strict")
    assert "'-123.45" in strict_csv
    assert "'+42%" in strict_csv
    assert sanitize_csv_cell("\t=1+1", formula_guard="strict") == "'\t=1+1"


def test_extraction_config_bounds_validation() -> None:
    with pytest.raises(ValueError, match="dpi"):
        ExtractionConfig(dpi=30)
    with pytest.raises(ValueError, match="dpi"):
        ExtractionConfig(dpi=2000)
    with pytest.raises(ValueError, match="max_pages"):
        ExtractionConfig(max_pages=0)
    with pytest.raises(ValueError, match="max_page_pixels"):
        ExtractionConfig(max_page_pixels=0)


def test_pdf_loader_rejects_oversized_mediabox_and_corrupt_bytes() -> None:
    # Minimal valid PDF with gigantic MediaBox [0 0 100000 100000] (~361 GB at 250 DPI).
    huge_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100000 100000] >> endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
        b"0000000058 00000 n \n0000000115 00000 n \n"
        b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n194\n%%EOF\n"
    )
    with pytest.raises(ValueError, match="max_page_pixels"):
        load_pdf_pages(huge_pdf, dpi=250, max_page_pixels=40_000_000)

    # Corrupt PDF bytes must raise clean ValueError (not raw PdfiumError)
    with pytest.raises(ValueError, match="Could not open PDF"):
        load_pdf_pages(b"%PDF-1.4\nnot-actually-valid-pdf")


def test_language_pack_zip_entry_cap_and_strict_reload(tmp_path: Path) -> None:
    # Archive exceeding MAX_PACK_ZIP_FILES rejected before extraction
    many_zip = tmp_path / "many.zip"
    with zipfile.ZipFile(many_zip, "w") as zf:
        for i in range(MAX_PACK_ZIP_FILES + 2):
            zf.writestr(f"f_{i}.txt", "x")
    with pytest.raises(ValueError, match="too many entries"):
        install_language_pack_from_path(many_zip, lang_dir=tmp_path / "langs")

    # Tampered installed pack escaping pack dir via `..` must be skipped at load time
    bad_pack_dir = tmp_path / "langs" / "packs" / "evil"
    bad_pack_dir.mkdir(parents=True)
    (bad_pack_dir / "language.json").write_text(
        json.dumps({"code": "evil", "name": "Evil", "model_path": "../../etc/passwd"}),
        encoding="utf-8",
    )
    loaded = load_installed_languages(tmp_path / "langs")
    assert all(p.code != "evil" for p in loaded)


def test_normalize_table_grid_handles_out_of_bounds_merges() -> None:
    tbl = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[["A", "B"], ["1", "2"]],
        horizontal_merges=[(0, 5, 8), (0, -1, 2)],
    )
    rows, _, merges = normalize_table_grid(tbl)
    assert len(rows) == 2
    assert merges == []
