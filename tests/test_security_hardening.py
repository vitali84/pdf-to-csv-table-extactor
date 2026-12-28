"""Security and robustness regression tests (ReDoS, formula injection, PDF/ZIP bombs, bounds)."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

import pytest

from pdf_table_extractor.exporter import (
    export_result,
    export_result_zip_bytes,
    render_group_csv_text,
    sanitize_csv_cell,
    write_group_csv,
)
from pdf_table_extractor.languages import (
    MAX_PACK_ZIP_FILES,
    install_language_pack_from_path,
    load_installed_languages,
)
from pdf_table_extractor.models import (
    ExtractedTable,
    ExtractionConfig,
    ExtractionResult,
    TableGroup,
    TableSchema,
)
from pdf_table_extractor.pdf_loader import load_pdf_pages
from pdf_table_extractor.preprocess import clean_cell_text
from pdf_table_extractor.schema import classify_cell, normalize_table_grid


def test_classify_cell_no_quadratic_redos() -> None:
    """Adversarial Unicode & ASCII whitespace payloads must complete in linear time."""
    payloads = [
        "$" + "\u00a0" * 25_000 + "x",
        "+" + " " * 25_000 + "x",
        "123" + "\u00a0" * 25_000 + "!",
    ]
    for payload in payloads:
        t0 = time.perf_counter()
        assert classify_cell(payload) == "text"
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 250.0, f"classify_cell took {elapsed_ms:.1f}ms on adversarial payload"

    assert clean_cell_text("foo\u00a0\u00a0\u2009bar") == "foo bar"
    assert classify_cell("$ 1,234.50") == "currency"
    assert classify_cell("-42.5%") == "numeric"
    assert classify_cell("2026-11-28") == "date"


def test_v107_currency_and_european_regexes_linear_time_no_redos() -> None:
    """Adversarial inputs must complete in linear time in exporter & OCR currency repair."""
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import _repair_ocr_currency_tokens
    from pdf_table_extractor.cv_tables import OcrToken
    from pdf_table_extractor.exporter import normalize_european_number

    adv_payloads = [
        "1" + " " * 25_000 + "P",
        "1" + "." * 25_000 + "X",
        "-" + " " * 25_000 + "€",
        "(" + " " * 25_000 + "1.234,56" + " " * 25_000,
        " \ufeff" * 12_500 + "=1+1",
    ]
    dummy_img = Image.new("RGB", (64, 64), (255, 255, 255))
    for payload in adv_payloads:
        t0 = time.perf_counter()
        normalize_european_number(payload)
        sanitize_csv_cell(payload, formula_guard="non_numeric")
        _repair_ocr_currency_tokens(
            [OcrToken(text=payload, x1=0, y1=0, x2=50, y2=20, confidence=0.9)], dummy_img
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 250.0, f"Adversarial regex took {elapsed_ms:.1f}ms"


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
    with pytest.warns(UserWarning, match="Skipping invalid installed language pack"):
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


def test_formula_guard_validation_and_tab_cr_newline_hardening(tmp_path: Path) -> None:
    """F10: Validate formula_guard across entry points & prevent tab/cr/newline bypasses."""
    assert sanitize_csv_cell("\t-42", formula_guard="non_numeric") == "'\t-42"
    assert sanitize_csv_cell("\r-42", formula_guard="non_numeric") == "'\r-42"
    assert sanitize_csv_cell("-42\n", formula_guard="non_numeric") == "'-42\n"
    assert sanitize_csv_cell("+\t100", formula_guard="non_numeric") == "'+\t100"
    assert sanitize_csv_cell("+1\n000", formula_guard="non_numeric") == "'+1\n000"
    assert sanitize_csv_cell("-\t50", formula_guard="non_numeric") == "'-\t50"
    assert sanitize_csv_cell("  -42.5%", formula_guard="non_numeric") == "  -42.5%"
    assert sanitize_csv_cell("-1 200.50", formula_guard="non_numeric") == "-1 200.50"

    with pytest.raises(ValueError, match="Unsupported formula_guard"):
        sanitize_csv_cell("=1+1", formula_guard="bad")  # type: ignore[arg-type]

    empty_group = TableGroup(
        group_id=1,
        slug="empty",
        schema=TableSchema(False, (), (), 0, ()),
        rows=[],
    )
    with pytest.raises(ValueError, match="Unsupported formula_guard"):
        render_group_csv_text(empty_group, formula_guard="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported formula_guard"):
        write_group_csv(empty_group, tmp_path / "x.csv", formula_guard="bad")  # type: ignore[arg-type]

    empty_result = ExtractionResult(
        source_pdf=tmp_path / "empty.pdf",
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=0,
        processed_pages=[],
        raw_tables=[],
        groups=[],
    )
    with pytest.raises(ValueError, match="Unsupported formula_guard"):
        export_result(empty_result, tmp_path / "out", formula_guard="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported formula_guard"):
        export_result_zip_bytes(empty_result, formula_guard="bad")  # type: ignore[arg-type]


def test_extraction_config_full_validation() -> None:
    """F11: ExtractionConfig validates modes, workers, gpu_id, and threshold bounds."""
    with pytest.raises(ValueError, match="workers must be >= 0"):
        ExtractionConfig(workers=-1)
    with pytest.raises(ValueError, match="gpu_id must be >= 0"):
        ExtractionConfig(gpu_id=-1)
    with pytest.raises(ValueError, match="Unsupported pdf_mode"):
        ExtractionConfig(pdf_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported text_source"):
        ExtractionConfig(text_source="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported merge mode"):
        ExtractionConfig(merge="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported device"):
        ExtractionConfig(device="tpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_confidence"):
        ExtractionConfig(min_confidence=101)
    with pytest.raises(ValueError, match="min_confidence"):
        ExtractionConfig(min_confidence=-1)
    with pytest.raises(ValueError, match="header_similarity"):
        ExtractionConfig(header_similarity=1.5)
    with pytest.raises(ValueError, match="min_column_similarity"):
        ExtractionConfig(min_column_similarity=-0.1)
    with pytest.raises(ValueError, match="continuation_x_iou"):
        ExtractionConfig(continuation_x_iou=float("nan"))


def test_extraction_config_rejects_bool_float_and_non_finite() -> None:
    """C1: Reject bool, float-for-int, and non-finite/non-real values in ExtractionConfig."""
    # Integer fields must reject float and bool (even though bool subclasses int in Python).
    bad_int_cases: list[tuple[str, object]] = [
        ("workers", 1.5),
        ("workers", True),
        ("workers", False),
        ("gpu_id", 0.5),
        ("gpu_id", True),
        ("gpu_id", False),
        ("dpi", 250.5),
        ("dpi", True),
        ("dpi", False),
        ("min_confidence", 40.5),
        ("min_confidence", True),
        ("min_confidence", False),
        ("max_pages", 1.5),
        ("max_pages", True),
        ("max_page_pixels", 100.5),
        ("max_page_pixels", True),
        ("max_total_pixels", 100.5),
        ("max_total_pixels", True),
    ]
    for field_name, bad_val in bad_int_cases:
        with pytest.raises(ValueError, match=field_name):
            ExtractionConfig(**{field_name: bad_val})  # type: ignore[arg-type]

    # Float threshold fields must reject bool, non-finite floats, and non-numeric types.
    for field_name in ("header_similarity", "min_column_similarity", "continuation_x_iou"):
        for bad_val in (True, False, float("nan"), float("inf"), float("-inf"), "0.5", None):
            with pytest.raises(ValueError, match=field_name):
                ExtractionConfig(**{field_name: bad_val})  # type: ignore[arg-type]

    # Valid ints (non-bool) remain accepted on float threshold fields.
    cfg_zero = ExtractionConfig(
        header_similarity=0,
        min_column_similarity=1,
        continuation_x_iou=0,
    )
    assert cfg_zero.header_similarity == 0
    assert cfg_zero.min_column_similarity == 1


def test_language_pack_zip_stream_guard_rejects_forged_file_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F15: Streaming ZIP extractor aborts on actual decompressed bytes even with forged header."""
    import io
    import struct

    # 1. Oversized valid ZIP exceeding MAX_PACK_ZIP_UNCOMPRESSED_BYTES is rejected cleanly.
    oversized_zip = tmp_path / "oversized.zip"
    with zipfile.ZipFile(oversized_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack/language.json", json.dumps({"code": "bomb", "rapidocr_lang": "LATIN"}))
        zf.writestr("pack/payload.bin", b"A" * 10_000)

    monkeypatch.setattr("pdf_table_extractor.languages.MAX_PACK_ZIP_UNCOMPRESSED_BYTES", 4096)
    with pytest.raises(ValueError, match="maximum uncompressed size limit"):
        install_language_pack_from_path(oversized_zip, lang_dir=tmp_path / "langs")

    # 2. Forged small central-directory `file_size=10` on disk is rejected by ZipFile / stream.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack/language.json", json.dumps({"code": "bomb", "rapidocr_lang": "LATIN"}))
        zf.writestr("pack/payload.bin", b"A" * 10_000)

    raw = bytearray(buf.getvalue())
    cd_idx = raw.rfind(b"PK\x01\x02")
    assert cd_idx != -1
    struct.pack_into("<I", raw, cd_idx + 24, 10)
    forged_zip = tmp_path / "forged_bomb.zip"
    forged_zip.write_bytes(bytes(raw))

    with pytest.raises((ValueError, zipfile.BadZipFile)):
        install_language_pack_from_path(forged_zip, lang_dir=tmp_path / "langs")

    # 3. Even if a stream yields more bytes than declared `member.file_size == 10`, the chunked
    #    stream reader aborts at MAX_PACK_ZIP_UNCOMPRESSED_BYTES before extracting full payload.
    small_header_zip = tmp_path / "small_header.zip"
    with zipfile.ZipFile(small_header_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack/language.json", json.dumps({"code": "bomb", "rapidocr_lang": "LATIN"}))
        zf.writestr("pack/payload.bin", b"A" * 10)

    real_open = zipfile.ZipFile.open

    def _bomb_open(
        self: zipfile.ZipFile, name: str | zipfile.ZipInfo, *args: object, **kwargs: object
    ) -> object:
        member_name = name.filename if isinstance(name, zipfile.ZipInfo) else name
        if member_name == "pack/payload.bin":
            return io.BytesIO(b"A" * 100_000)
        return real_open(self, name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(zipfile.ZipFile, "open", _bomb_open)
    with pytest.raises(ValueError, match="maximum uncompressed size limit"):
        install_language_pack_from_path(small_header_zip, lang_dir=tmp_path / "langs")


def test_formula_guard_blocks_unicode_whitespace_controls_and_bom() -> None:
    """High #5: Unicode whitespace, \\x0b/\\x0c, and BOM prefixes cannot bypass CWE-1236 guard."""
    bypass_payloads = [
        "\u00a0=1+1",
        " \u00a0=1+1",
        "\u202f=cmd|a!b",
        "\u2009+1+1",
        "\u3000@SUM(A1)",
        "\x0b=1+1",
        "\x0c=1+1",
        "\ufeff=1+1",
        "\ufeff \u00a0=1+1",
        " \ufeff =HYPERLINK()",
    ]
    for payload in bypass_payloads:
        assert sanitize_csv_cell(payload, formula_guard="strict") == "'" + payload
        assert sanitize_csv_cell(payload, formula_guard="non_numeric") == "'" + payload

    # non_numeric exemption applies strictly to ASCII leading '+', '-', or ' ' signed numbers.
    non_ascii_signed = [
        "\u00a0-123.45",
        " \u00a0-123.45",
        "\u202f+42%",
        "\ufeff-123.45",
        "\x0b-42",
        "\x0c+10",
        " \t-42",
        "\n-42",
    ]
    for payload in non_ascii_signed:
        assert sanitize_csv_cell(payload, formula_guard="non_numeric") == "'" + payload
        assert sanitize_csv_cell(payload, formula_guard="strict") == "'" + payload

    # Plain signed numbers and normal Unicode-prefixed non-formulas behave cleanly.
    assert sanitize_csv_cell("-123.45", formula_guard="non_numeric") == "-123.45"
    assert sanitize_csv_cell("  -123.45", formula_guard="non_numeric") == "  -123.45"
    assert sanitize_csv_cell("+42%", formula_guard="non_numeric") == "+42%"
    assert sanitize_csv_cell("\u00a0hello", formula_guard="strict") == "\u00a0hello"
    assert sanitize_csv_cell("\ufeffhello", formula_guard="strict") == "\ufeffhello"


def test_export_sanitizes_group_slug_prevents_traversal_and_zip_slip(tmp_path: Path) -> None:
    """Medium #5: Malicious TableGroup.slug and backslash stems stay inside output_dir and ZIP."""
    from pdf_table_extractor.exporter import _safe_export_stem

    schema = TableSchema(True, ("A", "B"), ("a", "b"), 2, ("text", "text"))
    groups = [
        TableGroup(group_id=1, slug="/../../escaped", schema=schema, rows=[["1", "2"]]),
        TableGroup(group_id=2, slug="..\\..\\escaped", schema=schema, rows=[["3", "4"]]),
        TableGroup(group_id=3, slug="..", schema=schema, rows=[["5", "6"]]),
    ]
    result = ExtractionResult(
        source_pdf=tmp_path / "doc.pdf",
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=groups,
    )

    assert _safe_export_stem("..\\..\\evil.onnx", Path("doc.pdf")) == "evil.onnx"

    out_dir = tmp_path / "nested" / "out"
    exported = export_result(result, out_dir, stem_override="..\\..\\doc")
    resolved_out = out_dir.resolve()
    assert len(exported["csv_files"]) == 3
    names = [p.name for p in exported["csv_files"]]
    assert len(set(n.casefold() for n in names)) == 3
    for csv_path in exported["csv_files"]:
        assert csv_path.resolve().is_relative_to(resolved_out)
        assert csv_path.parent == out_dir
        assert csv_path.is_file()
    assert not (tmp_path / "escaped.csv").exists()
    assert not (tmp_path / "nested" / "escaped.csv").exists()

    # ZIP entries must all be flat leaf names with no path separators or '..' components.
    import io

    zip_bytes = export_result_zip_bytes(result, stem_override="..\\..\\doc")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        member_names = zf.namelist()
    assert len(member_names) == 4  # 3 CSVs + manifest
    assert len(set(member_names)) == 4
    for member in member_names:
        assert "/" not in member
        assert "\\" not in member
        assert ".." not in member


def test_writers_refuse_symlink_targets(tmp_path: Path) -> None:
    """Medium #5: CSV, manifest, ZIP, and debug overlay writers refuse to follow symlinks."""
    import os

    from PIL import Image

    from pdf_table_extractor.debug_viz import save_debug_overlays
    from pdf_table_extractor.exporter import export_result_zip
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pipeline import _write_debug_overlay_page

    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    probe_link = tmp_path / "probe_link"
    try:
        os.symlink(victim, probe_link)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this environment")
    probe_link.unlink()

    schema = TableSchema(True, ("A", "B"), ("a", "b"), 2, ("text", "text"))
    group = TableGroup(group_id=1, slug="table_01", schema=schema, rows=[["1", "2"]])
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

    # 1. Direct CSV symlink target
    csv_link = tmp_path / "evil.csv"
    os.symlink(victim, csv_link)
    with pytest.raises(ValueError, match="symlink"):
        write_group_csv(group, csv_link)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 2. Pre-planted CSV symlink inside output_dir
    out_csv_dir = tmp_path / "out_csv"
    out_csv_dir.mkdir()
    os.symlink(victim, out_csv_dir / "doc_table_01.csv")
    with pytest.raises(ValueError, match="symlink"):
        export_result(result, out_csv_dir)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 3. Pre-planted manifest symlink inside output_dir
    out_man_dir = tmp_path / "out_man"
    out_man_dir.mkdir()
    os.symlink(victim, out_man_dir / "doc_manifest.json")
    with pytest.raises(ValueError, match="symlink"):
        export_result(result, out_man_dir)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 4. Symlink ZIP target
    zip_link = tmp_path / "evil.zip"
    os.symlink(victim, zip_link)
    with pytest.raises(ValueError, match="symlink"):
        export_result_zip(result, zip_link)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    # 5. Symlink debug overlay target (both debug_viz.save_debug_overlays & pipeline helper)
    dbg_dir = tmp_path / "debug"
    dbg_dir.mkdir()
    os.symlink(victim, dbg_dir / "doc_page_001_img_0.png")
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (64, 64), (255, 255, 255)),
        width=64,
        height=64,
        source_mode="image",
    )
    with pytest.raises(ValueError, match="symlink"):
        save_debug_overlays(tmp_path / "doc.pdf", [page], [], {}, [group], dbg_dir)
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

    with pytest.raises(ValueError, match="symlink"):
        _write_debug_overlay_page(
            page,
            [],
            {},
            {1: group},
            dbg_dir,
            "doc",
            image_format="png",
            max_width=None,
        )
    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
