"""Real-PDF/image E2E, CLI, and unit tests for v1.0.7 features.

Covers:
1. Configurable CSV delimiters (',', ';', '\\t', '|') across API, ZIP, and CLI.
2. Opt-in European number normalization + safe negative European numbers under formula_guard.
3. Automatic 90° / 180° / 270° scan orientation (bordered, borderless, multi-page, parallel, debug).
4. Oversized raw raster image downscaling (`max_image_dimension`).
5. Per-cell OCR confidences, manifest quality/reconciliation, and OCR verification warnings.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest
from PIL import Image
from typer.testing import CliRunner

from pdf_table_extractor import (
    ExtractionConfig,
    VerificationError,
    extract_tables,
    normalize_european_number,
    open_input_pages,
)
from pdf_table_extractor.cli import app
from pdf_table_extractor.exporter import sanitize_csv_cell
from pdf_table_extractor.models import ExtractedTable, TableGroup, TableSchema

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "feature_e2e"
MANIFEST_PATH = FIXTURE_DIR / "manifest.json"


def _load_manifest() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 1. Unit tests: European number normalization, formula guard & config bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.234,56", "1234.56"),
        ("-1.234,56", "-1234.56"),
        ("+1.234,56", "+1234.56"),
        ("12.345.678,90", "12345678.90"),
        ("1 234,56", "1234.56"),
        ("1\u00a0234,56", "1234.56"),
        ("1\u202f234,56", "1234.56"),
        ("-45,00", "-45.00"),
        ("0,75", "0.75"),
        ("(320,50)", "(320.50)"),
        ("(1.234,56)", "(1234.56)"),
        ("12.500,00 €", "12500.00 €"),
        ("€ 12.500,00", "€ 12500.00"),
        ("-12.500,00 €", "-12500.00 €"),
        ("EUR 1.234,56", "EUR 1234.56"),
        ("(1.234,56 €)", "(1234.56 €)"),
        ("19,5%", "19.5%"),
        ("-3,25 %", "-3.25 %"),
        ("1.234.567", "1234567"),
        ("-1.234.567", "-1234567"),
        ("0,125", "0.125"),
        ("1.234,567", "1234.567"),
        ("1,0825", "1.0825"),
        ("1.234,56-", "1234.56-"),
        ("2.500,00 €-", "2500.00 €-"),
        ("-45 000,50 руб.", "-45000.50 руб."),
        ("-45 000,50 РУБ", "-45000.50 РУБ"),
        # False-positive guards & non-European global formats: MUST remain untouched
        ("$1,250", "$1,250"),
        ("10,000", "10,000"),
        ("¥12,500", "¥12,500"),
        ("-¥12,500", "-¥12,500"),
        ("-25,000원", "-25,000원"),
        ("-8,400円", "-8,400円"),
        ("₪1,200.50-", "₪1,200.50-"),
        ("1'234.56", "1'234.56"),
        ("CHF 1'234.50", "CHF 1'234.50"),
        ("1,23,456.78", "1,23,456.78"),
        ("-₹1,23,456.78", "-₹1,23,456.78"),
        ("-1.5e-3", "-1.5e-3"),
        ("+2.4E+6", "+2.4E+6"),
        ("-1.234,56-", "-1.234,56-"),
        ("05.12.2026", "05.12.2026"),
        ("2026.12.05", "2026.12.05"),
        ("ES91-2100", "ES91-2100"),
        ("FAC-2026.01", "FAC-2026.01"),
        ("1,234.56", "1,234.56"),
        ("1.234", "1.234"),
        ("192.168.100.200", "192.168.100.200"),
        ("1,2,3", "1,2,3"),
        ("Comision 19,5%", "Comision 19,5%"),
        ("Madrid, Spain", "Madrid, Spain"),
        ("EUR\n1,50", "EUR\n1,50"),
        ("١.٢٣٤,٥٦", "١.٢٣٤,٥٦"),
        ("(123,45", "(123,45"),
        ("+-12,34", "+-12,34"),
        ("", ""),
    ],
)
def test_normalize_european_number_cases(raw: str, expected: str) -> None:
    assert normalize_european_number(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("-1.234,56", "-1.234,56"),
        ("+1.234,56", "+1.234,56"),
        ("-45,00", "-45,00"),
        ("-1 234,56", "-1 234,56"),
        ("-1\u00a0234,56", "-1\u00a0234,56"),
        ("-1\u00a0234,56\u00a0€", "-1\u00a0234,56\u00a0€"),
        ("-12,5\u00a0%", "-12,5\u00a0%"),
        ("-EUR\u00a01.234,56", "-EUR\u00a01.234,56"),
        ("-12,5%", "-12,5%"),
        ("-1,234.56", "-1,234.56"),
        ("-$1,234.56", "-$1,234.56"),
        ("-1.234,56 €", "-1.234,56 €"),
        ("-€1.234,56", "-€1.234,56"),
        ("-45 000,50 ₽", "-45 000,50 ₽"),
        ("-45 000,50 руб.", "-45 000,50 руб."),
        ("-45 000,50 РУБ", "-45 000,50 РУБ"),
        ("-1'234.56", "-1'234.56"),
        ("-1,23,456.78", "-1,23,456.78"),
        ("-₹1,23,456.78", "-₹1,23,456.78"),
        ("-Rs. 1,23,456.78", "-Rs. 1,23,456.78"),
        ("-¥12,500", "-¥12,500"),
        ("-8,400円", "-8,400円"),
        ("-25,000원", "-25,000원"),
        ("-KRW 25,000", "-KRW 25,000"),
        ("-ILS 1,200.50", "-ILS 1,200.50"),
        ("-1,200.50 ש״ח", "-1,200.50 ש״ח"),
        ("-1.5e-3", "-1.5e-3"),
        ("+2.4E+6", "+2.4E+6"),
        # Actual formula payloads & Excel cell-ref lookalikes MUST still be neutralized
        ("=1+1", "'=1+1"),
        ("-1+1", "'-1+1"),
        ("-$A$1", "'-$A$1"),
        ("-EUR100", "'-EUR100"),
        ("-CAD1", "'-CAD1"),
        ("-INR5", "'-INR5"),
        ("-1.5e-3+2", "'-1.5e-3+2"),
        ("-SUM(A1:A5)", "'-SUM(A1:A5)"),
        ("+CMD|' /C calc'!A0", "'+CMD|' /C calc'!A0"),
        ("@SUM(1,2)", "'@SUM(1,2)"),
    ],
)
def test_formula_guard_non_numeric_accepts_european_signed_numbers(raw: str, expected: str) -> None:
    assert sanitize_csv_cell(raw, formula_guard="non_numeric") == expected


def test_config_validation_for_v107_options() -> None:
    cfg = ExtractionConfig(
        csv_delimiter=";",
        normalize_numbers="european",
        auto_rotate=False,
        max_image_dimension=2048,
    )
    assert cfg.csv_delimiter == ";"
    assert cfg.normalize_numbers == "european"
    assert cfg.auto_rotate is False
    assert cfg.max_image_dimension == 2048

    with pytest.raises(ValueError, match="csv_delimiter"):
        ExtractionConfig(csv_delimiter=":")
    with pytest.raises(ValueError, match="normalize_numbers"):
        ExtractionConfig(normalize_numbers="us")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_image_dimension"):
        ExtractionConfig(max_image_dimension=100)


def test_header_row_is_never_number_normalized() -> None:
    group = TableGroup(
        group_id=1,
        slug="table_01",
        schema=TableSchema(
            has_header=True,
            headers=("Fecha", "1,50"),
            normalized_headers=("fecha", "1 50"),
            num_columns=2,
            column_types=("text", "numeric"),
        ),
        rows=[["05.12.2026", "1.234,56"]],
    )
    csv_text = group.to_csv_string(delimiter=";", normalize_numbers="european")
    lines = csv_text.splitlines()
    assert lines[0] == "Fecha;1,50"
    assert lines[1] == "05.12.2026;1234.56"


# ---------------------------------------------------------------------------
# 2. Real PDF E2E: European bank statements (digital & scanned) + delimiters
# ---------------------------------------------------------------------------


def test_real_digital_spanish_bank_pdf_delimiters_and_european_normalization(
    tmp_path: Path,
) -> None:
    manifest = _load_manifest()
    fixtures: dict[str, dict[str, object]] = manifest["fixtures"]  # type: ignore[assignment]
    spec = fixtures["european_spanish_bank_digital.pdf"]
    pdf_path = FIXTURE_DIR / "european_spanish_bank_digital.pdf"

    result = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            csv_delimiter=";",
            normalize_numbers="european",
            formula_guard="non_numeric",
        ),
    )
    assert result.native_text_pages == 1
    assert result.ocr_pages == 0
    assert result.rotated_pages == {}
    assert result.warnings == []
    assert len(result.groups) == 1

    group = result.groups[0]
    assert group.cell_confidences is None  # Pure digital table -> 0 OCR overhead
    assert list(group.headers) == spec["headers"]
    assert group.rows == spec["rows"]

    # Semicolon + European normalization + non_numeric formula guard
    csv_semi = group.to_csv_string(
        delimiter=";", normalize_numbers="european", formula_guard="non_numeric"
    )
    parsed_semi = list(csv.reader(io.StringIO(csv_semi), delimiter=";"))
    assert parsed_semi[0] == spec["headers"]
    assert parsed_semi[1:] == spec["rows_european_normalized"]

    # Keep original numbers with non_numeric formula guard: -1.234,56 & -45,00 MUST NOT get "'"
    csv_orig = group.to_csv_string(
        delimiter=";", normalize_numbers="none", formula_guard="non_numeric"
    )
    parsed_orig = list(csv.reader(io.StringIO(csv_orig), delimiter=";"))
    assert parsed_orig[1:] == spec["rows"]
    assert "'-45,00" not in csv_orig
    assert "'-1.234,56" not in csv_orig

    # Tab and pipe delimiters
    for delim in ("\t", "|", ","):
        rendered = group.to_csv_string(delimiter=delim, normalize_numbers="european")
        parsed = list(csv.reader(io.StringIO(rendered), delimiter=delim))
        assert parsed[0] == spec["headers"]
        assert parsed[1:] == spec["rows_european_normalized"]

    # export_csvs & export_zip inherit ExtractionConfig defaults
    exported = result.export_csvs(tmp_path / "out")
    written_csv = Path(exported["csv_files"][0]).read_text(encoding="utf-8")
    assert written_csv == csv_semi
    manifest_data = exported["manifest"]
    assert manifest_data["reconciliation"]["merged_data_rows"] == 5
    assert manifest_data["quality"]["mean_ocr_confidence"] is None
    assert manifest_data["quality"]["low_confidence_cells"] == 0

    # Also verify exact parity when forcing OCR on the exact same digital PDF!
    ocr_result = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            csv_delimiter=";",
            normalize_numbers="european",
            formula_guard="non_numeric",
        ),
    )
    assert ocr_result.ocr_pages == 1
    assert len(ocr_result.groups) == 1
    assert ocr_result.groups[0].headers == group.headers
    assert ocr_result.groups[0].rows == group.rows
    assert ocr_result.groups[0].schema.column_types == group.schema.column_types
    assert (
        ocr_result.groups[0].to_csv_string(
            delimiter=";", normalize_numbers="european", formula_guard="non_numeric"
        )
        == csv_semi
    )

    zip_path = result.export_zip(tmp_path / "bundle.zip")
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        assert len(csv_names) == 1
        assert zf.read(csv_names[0]).decode("utf-8") == csv_semi


def test_real_scanned_spanish_bank_pdf_ocr_and_european_normalization() -> None:
    manifest = _load_manifest()
    fixtures: dict[str, dict[str, object]] = manifest["fixtures"]  # type: ignore[assignment]
    spec = fixtures["european_spanish_bank_scan.pdf"]
    pdf_path = FIXTURE_DIR / "european_spanish_bank_scan.pdf"

    result = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            ocr_lang="auto",
            csv_delimiter=";",
            normalize_numbers="european",
            formula_guard="non_numeric",
        ),
    )
    assert result.ocr_pages == 1
    assert result.rotated_pages == {}
    assert result.warnings == []
    assert len(result.groups) == 1

    group = result.groups[0]
    assert group.cell_confidences is not None
    assert len(group.cell_confidences) == len(group.rows)
    assert list(group.headers) == spec["headers"]
    assert group.rows == spec["rows"]

    csv_semi = group.to_csv_string(
        delimiter=";", normalize_numbers="european", formula_guard="non_numeric"
    )
    parsed = list(csv.reader(io.StringIO(csv_semi), delimiter=";"))
    assert parsed[1:] == spec["rows_european_normalized"]


# ---------------------------------------------------------------------------
# 3. Real PDF E2E: Automatic 90° / 180° / 270° scan rotation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture_name", "expected_deg"),
    [
        ("rotated_90_cw_scan.pdf", 270),
        ("rotated_180_upside_down_scan.pdf", 180),
        ("rotated_270_ccw_scan.pdf", 90),
        ("flipped_180_steep_skew_scan.pdf", 180),
        ("rotated_90_booktabs_steep_skew_scan.pdf", 270),
    ],
)
def test_real_rotated_scan_pdfs_auto_rotate_all_angles(
    fixture_name: str, expected_deg: int, tmp_path: Path
) -> None:
    manifest = _load_manifest()
    fixtures: dict[str, dict[str, object]] = manifest["fixtures"]  # type: ignore[assignment]
    spec = fixtures[fixture_name]
    pdf_path = FIXTURE_DIR / fixture_name

    debug_dir = tmp_path / "dbg"
    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", ocr_lang="auto", auto_rotate=True, debug_dir=debug_dir),
    )
    assert result.rotated_pages == {1: expected_deg}
    assert any(f"Page 1: auto-rotated {expected_deg}°" in w for w in result.warnings)
    assert len(result.groups) == 1
    assert list(result.groups[0].headers) == spec["headers"]
    assert result.groups[0].rows == spec["rows"]

    # Debug overlay must be rendered in the corrected upright orientation (portrait height > width)
    assert len(result.debug_images) == 1
    with Image.open(result.debug_images[0]) as dbg_im:
        assert dbg_im.height > dbg_im.width


def test_real_rotated_scan_respects_auto_rotate_false() -> None:
    pdf_path = FIXTURE_DIR / "rotated_90_cw_scan.pdf"
    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", ocr_lang="en", auto_rotate=False),
    )
    assert result.rotated_pages == {}
    assert not any("auto-rotated" in w for w in result.warnings)


@pytest.mark.parametrize("workers", [1, 2])
def test_real_multipage_mixed_rotation_scan_merges_cleanly(workers: int) -> None:
    manifest = _load_manifest()
    fixtures: dict[str, dict[str, object]] = manifest["fixtures"]  # type: ignore[assignment]
    spec = fixtures["multipage_mixed_rotation_scan.pdf"]
    pdf_path = FIXTURE_DIR / "multipage_mixed_rotation_scan.pdf"

    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", ocr_lang="auto", auto_rotate=True, workers=workers),
    )
    assert result.rotated_pages == {2: 270, 3: 180}
    assert "Page 2: auto-rotated 270°" in result.warnings
    assert "Page 3: auto-rotated 180°" in result.warnings
    assert len(result.groups) == 1
    group = result.groups[0]
    assert list(group.headers) == spec["headers"]
    assert group.rows == spec["rows"]
    assert group.cell_confidences is not None
    assert len(group.cell_confidences) == 9

    res_dict = result.to_dict()
    assert res_dict["reconciliation"]["raw_tables"] == 3
    assert res_dict["reconciliation"]["logical_tables"] == 1
    assert res_dict["reconciliation"]["deduplicated_header_rows"] == 2
    assert res_dict["reconciliation"]["merged_data_rows"] == 9
    assert res_dict["rotated_pages"] == {2: 270, 3: 180}


# ---------------------------------------------------------------------------
# 4. Real PDF E2E: Degraded low-confidence scan -> per-cell conf & warnings
# ---------------------------------------------------------------------------


def test_real_degraded_fax_scan_emits_cell_confidences_and_warning() -> None:
    pdf_path = FIXTURE_DIR / "degraded_low_conf_scan.pdf"
    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", ocr_lang="en", auto_rotate=True),
    )
    assert result.ocr_pages == 1
    assert result.rotated_pages == {}  # Must NOT false-flip degraded upright scan!
    assert len(result.groups) == 1

    group = result.groups[0]
    assert group.cell_confidences is not None
    assert len(group.cell_confidences) == len(group.rows)
    for row, conf_row in zip(group.rows, group.cell_confidences, strict=True):
        assert len(conf_row) == len(row)

    g_dict = group.to_dict()
    assert g_dict["low_confidence_cells"] >= 2
    assert g_dict["mean_ocr_confidence"] < 0.85

    assert any("low-confidence OCR cell" in w for w in result.warnings)
    res_dict = result.to_dict()
    assert res_dict["quality"]["low_confidence_cells"] == g_dict["low_confidence_cells"]
    assert res_dict["quality"]["mean_ocr_confidence"] == g_dict["mean_ocr_confidence"]


# ---------------------------------------------------------------------------
# 5. Real JPEG E2E: Oversized raw image downscaling (`max_image_dimension`)
# ---------------------------------------------------------------------------


def test_real_oversized_camera_jpeg_downscaling_and_extraction() -> None:
    manifest = _load_manifest()
    fixtures: dict[str, dict[str, object]] = manifest["fixtures"]  # type: ignore[assignment]
    spec = fixtures["oversized_camera_table.jpg"]
    img_path = FIXTURE_DIR / "oversized_camera_table.jpg"

    # Verify downscaling at loader boundary
    with open_input_pages(img_path, max_image_dimension=3200) as capped:
        pages_capped = list(capped.pages)
    assert len(pages_capped) == 1
    assert max(pages_capped[0].width, pages_capped[0].height) == 3200
    assert pages_capped[0].width == 3200
    assert pages_capped[0].height == round(3200 * (3200 / 4500))

    # Disabling cap preserves native 4500x3200 dimensions
    with open_input_pages(img_path, max_image_dimension=None) as uncapped:
        pages_uncapped = list(uncapped.pages)
    assert (pages_uncapped[0].width, pages_uncapped[0].height) == (4500, 3200)

    # Full extraction with default max_image_dimension=3200 succeeds accurately
    result = extract_tables(img_path, ExtractionConfig(device="cpu", ocr_lang="en"))
    assert len(result.groups) == 1
    assert list(result.groups[0].headers) == spec["headers"]
    assert result.groups[0].rows == spec["rows"]


# ---------------------------------------------------------------------------
# 6. CLI E2E tests for new flags
# ---------------------------------------------------------------------------


def test_cli_v107_flags_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "cli_out"
    pdf_path = FIXTURE_DIR / "european_spanish_bank_digital.pdf"

    res = runner.invoke(
        app,
        [
            "extract",
            str(pdf_path),
            "-o",
            str(out_dir),
            "--delimiter",
            ";",
            "--normalize-numbers",
            "european",
            "--sanitize-formulas",
            "non_numeric",
            "--no-auto-rotate",
            "--max-image-dim",
            "2400",
            "--zip",
        ],
    )
    assert res.exit_code == 0, res.output
    csv_files = list(out_dir.glob("*.csv"))
    assert len(csv_files) == 1
    text = csv_files[0].read_text(encoding="utf-8")
    assert "Fecha;Concepto;Referencia;Importe;Saldo" in text
    assert "05.12.2026;Transferencia nomina;ES91-2100;1234.56;12500.00 €" in text
    assert "07.12.2026;Alquiler oficina;REF-2026.02;-1234.56;11220.44 €" in text

    # Friendly alias `--delimiter tab`
    out_tsv = tmp_path / "cli_tsv"
    res_tab = runner.invoke(
        app,
        ["extract", str(pdf_path), "-o", str(out_tsv), "--delimiter", "tab"],
    )
    assert res_tab.exit_code == 0, res_tab.output
    tsv_text = list(out_tsv.glob("*.csv"))[0].read_text(encoding="utf-8")
    assert "Fecha\tConcepto\tReferencia\tImporte\tSaldo" in tsv_text

    # Invalid delimiter & max-image-dim rejected cleanly with exit code 2
    bad_delim = runner.invoke(app, ["extract", str(pdf_path), "--delimiter", ":"])
    assert bad_delim.exit_code == 2
    bad_dim = runner.invoke(app, ["extract", str(pdf_path), "--max-image-dim", "100"])
    assert bad_dim.exit_code == 2


def test_schema_group_tables_preserves_aligned_cell_confidences_on_merge() -> None:
    from pdf_table_extractor.schema import group_tables

    t1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[["Item", "Amount"], ["A", "10.00"], ["B", "20.00"]],
        cell_confidences=[[0.99, 0.98], [0.95, 0.62], [0.91, 0.88]],
    )
    t2 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[["Item", "Amount"], ["C", "30.00"]],
        cell_confidences=[[0.97, 0.99], [0.55, 0.94]],
    )
    groups, _ = group_tables([t1, t2], ExtractionConfig(merge="schema"))
    assert len(groups) == 1
    assert groups[0].rows == [["A", "10.00"], ["B", "20.00"], ["C", "30.00"]]
    assert groups[0].cell_confidences == [[0.95, 0.62], [0.91, 0.88], [0.55, 0.94]]


def test_real_global_number_formats_pdf_us_swiss_indian_jpy_scientific_and_eu() -> None:
    """Unicode PDF covering US/UK/Swiss/IN/JP/KR/IL/RU/FR/ES/Sci classifies, guards, and exports."""
    from pdf_table_extractor.schema import classify_cell

    manifest = _load_manifest()
    spec = manifest["fixtures"]["global_number_formats_digital.pdf"]
    pdf_path = FIXTURE_DIR / "global_number_formats_digital.pdf"

    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", formula_guard="non_numeric"),
    )
    assert result.native_text_pages == 1
    assert result.ocr_pages == 0
    assert result.warnings == []
    assert len(result.groups) == 1

    group = result.groups[0]
    assert list(group.headers) == spec["headers"]
    assert group.rows == spec["rows"]
    assert group.schema.column_types == ("text", "text", "text", "currency", "currency")

    # Default normalize_numbers="none" preserves every global number format verbatim (no "'"!)
    csv_verbatim = group.to_csv_string(formula_guard="non_numeric", normalize_numbers="none")
    parsed_verbatim = list(csv.reader(io.StringIO(csv_verbatim)))
    assert parsed_verbatim[1:] == spec["rows"]
    assert "'-" not in csv_verbatim
    assert "'+" not in csv_verbatim

    # Opt-in normalize_numbers="european" converts RU/FR/ES cells without corrupting
    # US/UK/Swiss/IN/JP/KR/IL/Scientific numbers
    csv_eu = group.to_csv_string(
        delimiter=";", formula_guard="non_numeric", normalize_numbers="european"
    )
    parsed_eu = list(csv.reader(io.StringIO(csv_eu), delimiter=";"))
    assert parsed_eu[1:] == spec["rows_european_normalized"]
    assert "'-" not in csv_eu
    assert "'+" not in csv_eu

    # Force OCR on the EXACT same digital PDF must match native output cell-for-cell!
    ocr_result = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            formula_guard="non_numeric",
        ),
    )
    assert ocr_result.ocr_pages == 1
    assert ocr_result.warnings == []
    assert len(ocr_result.groups) == 1
    ocr_group = ocr_result.groups[0]
    assert ocr_group.headers == group.headers
    assert ocr_group.rows == group.rows
    assert ocr_group.schema.column_types == group.schema.column_types
    assert (
        ocr_group.to_csv_string(formula_guard="non_numeric", normalize_numbers="none")
        == csv_verbatim
    )
    assert (
        ocr_group.to_csv_string(
            delimiter=";", formula_guard="non_numeric", normalize_numbers="european"
        )
        == csv_eu
    )

    # Semantic classifier recognizes Swiss, Indian, Japanese, Korean, Israeli, Russian & Scientific
    assert classify_cell("1'234.56") == "numeric"
    assert classify_cell("CHF 1’234.50") == "currency"
    assert classify_cell("1,23,456.78") == "numeric"
    assert classify_cell("-₹1,23,456.78") == "currency"
    assert classify_cell("-¥12,500") == "currency"
    assert classify_cell("-₩25,000") == "currency"
    assert classify_cell("-₪1,200.50") == "currency"
    assert classify_cell("-45 000,50 ₽") == "currency"
    assert classify_cell("-45 000,50 РУБ") == "currency"
    assert classify_cell("-25,000원") == "currency"
    assert classify_cell("-8,400円") == "currency"
    assert classify_cell("₪1,200.50-") == "currency"
    assert classify_cell("1.234,56-") == "numeric"
    assert classify_cell("-£840.25") == "currency"
    assert classify_cell("-1.5e-3") == "numeric"
    assert classify_cell("+2.4E+6") == "numeric"
    # Malformed double-signed strings must classify as text, never currency/numeric
    assert classify_cell("-€-100") == "text"
    assert classify_cell("-100- €") == "text"
    assert classify_cell("100- €-") == "text"
    assert classify_cell("-123-") == "text"


def test_real_scanned_global_number_formats_pdf_ocr_and_normalization() -> None:
    """Scanned OCR global ledger preserves US/UK/Swiss/IN/JP/Sci and normalizes RU/FR/ES."""
    manifest = _load_manifest()
    spec = manifest["fixtures"]["global_number_formats_scan.pdf"]
    pdf_path = FIXTURE_DIR / "global_number_formats_scan.pdf"

    result = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            ocr_lang="auto",
            csv_delimiter=";",
            normalize_numbers="european",
            formula_guard="non_numeric",
        ),
    )
    assert result.ocr_pages == 1
    assert result.rotated_pages == {}
    assert result.warnings == []
    assert len(result.groups) == 1

    group = result.groups[0]
    assert group.cell_confidences is not None
    assert len(group.cell_confidences) == len(group.rows)
    assert list(group.headers) == spec["headers"]
    assert group.rows == spec["rows"]
    assert group.schema.column_types == ("text", "text", "text", "currency", "currency")

    csv_verbatim = group.to_csv_string(
        delimiter=",", formula_guard="non_numeric", normalize_numbers="none"
    )
    assert list(csv.reader(io.StringIO(csv_verbatim)))[1:] == spec["rows"]
    assert "'-" not in csv_verbatim
    assert "'+" not in csv_verbatim

    csv_eu = group.to_csv_string(
        delimiter=";", formula_guard="non_numeric", normalize_numbers="european"
    )
    assert (
        list(csv.reader(io.StringIO(csv_eu), delimiter=";"))[1:]
        == (spec["rows_european_normalized"])
    )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "native_currency_hi_scan.pdf",
        "native_currency_he_scan.pdf",
        "native_currency_ko_scan.pdf",
        "native_currency_ja_scan.pdf",
        "native_currency_ru_scan.pdf",
    ],
)
def test_real_native_script_currency_scans_ocr_classification_and_export(
    fixture_name: str,
) -> None:
    """Native scanned OCR PDFs extract ₹, ₪ (RTL), 원, ¥/円, and РУБ cleanly end-to-end."""
    from pdf_table_extractor.languages import _is_script_model_installed

    manifest = _load_manifest()
    spec = manifest["fixtures"][fixture_name]
    lang = str(spec["lang"])
    if lang != "ja" and not _is_script_model_installed(lang):
        pytest.skip(f"OCR language pack {lang!r} not installed locally")

    pdf_path = FIXTURE_DIR / fixture_name
    result = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            ocr_lang="auto",
            formula_guard="non_numeric",
        ),
    )
    assert result.ocr_pages == 1
    assert result.rotated_pages == {}
    assert result.warnings == []
    assert len(result.groups) == 1

    group = result.groups[0]
    assert group.cell_confidences is not None
    assert group.rows == spec["rows"]
    assert list(group.schema.column_types) == spec["expected_column_types"]

    # Verbatim export preserves every native signed currency without formula-guard "'" prefix
    csv_none = group.to_csv_string(
        delimiter=",", formula_guard="non_numeric", normalize_numbers="none"
    )
    assert list(csv.reader(io.StringIO(csv_none)))[1:] == spec["rows"]
    assert "'-" not in csv_none
    assert "'+" not in csv_none

    # European normalization converts Russian space-thousands РУБ/RUB; leaves HI/HE/KO/JA intact
    csv_eu = group.to_csv_string(
        delimiter=";", formula_guard="non_numeric", normalize_numbers="european"
    )
    assert (
        list(csv.reader(io.StringIO(csv_eu), delimiter=";"))[1:] == spec["rows_european_normalized"]
    )
    assert "'-" not in csv_eu
    assert "'+" not in csv_eu


def _find_sans_ttf_path() -> Path | None:
    """Return an installed TrueType sans-serif font path (Noto or conftest fallbacks)."""
    from tests.conftest import _FONT_CANDIDATES

    for candidate in ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", *_FONT_CANDIDATES):
        p = Path(candidate)
        if p.is_file():
            return p
    return None


def _load_sans_font(size: int = 28) -> Any:
    """Load a sans-serif font using NotoSans if present, falling back to conftest._load_font."""
    from PIL import ImageFont

    from tests.conftest import _load_font

    font_path = _find_sans_ttf_path()
    if font_path is not None:
        return ImageFont.truetype(str(font_path), size=size)
    return _load_font(size=size)


def test_ocr_currency_repair_never_corrupts_genuine_letters() -> None:
    """Pixel-verified currency repair leaves genuine W/N/P letters and plain numbers untouched."""
    from PIL import ImageDraw

    font = _load_sans_font(28)

    headers = ["Metric", "Unit", "Ref", "Val1", "Val2"]
    rows = [
        ["Power", "Wattage", "W-1", "-W25,000", "W1,200,000"],
        ["Force", "Newtons", "N-1", "-N1,200.50", "N45,000.00"],
        ["Pages", "Points", "P-1", "-45 000,50 P", "1 234,56 P"],
        ["Count", "Plain", "C-1", "-1,23,456.78", "12,34,567.00"],
    ]
    col_w = [200, 240, 160, 340, 340]
    img = Image.new("RGB", (1500, 760), (250, 248, 244))
    draw = ImageDraw.Draw(img)
    x0, y, row_h = 110, 120, 78
    total_w = sum(col_w)
    for row in [headers, *rows]:
        cx = x0
        for c_idx, cell in enumerate(row):
            draw.text((cx + 18, y + 22), cell, fill=(22, 22, 26), font=font)
            cx += col_w[c_idx]
        draw.line([(x0, y), (x0 + total_w, y)], fill=(50, 55, 65), width=2)
        y += row_h
    draw.line([(x0, y), (x0 + total_w, y)], fill=(50, 55, 65), width=2)
    cx = x0
    for cw in col_w:
        draw.line([(cx, 120), (cx, y)], fill=(50, 55, 65), width=2)
        cx += cw
    draw.line([(cx, 120), (cx, y)], fill=(50, 55, 65), width=2)

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=200.0)
    res = extract_tables(buf.getvalue(), ExtractionConfig(device="cpu", ocr_lang="en"))
    assert len(res.groups) == 1
    assert res.groups[0].rows == rows


def test_real_missing_ocr_rows_and_sparse_cells_geometry_gates_logging_and_strict_mode(
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """Geometry-vs-OCR gate flags dropped rows & low M/N, logs warnings, and fails in strict."""
    import logging

    manifest = _load_manifest()

    # 1. Bordered scan with 2 completely washed-out rows (8 detected rows -> 2 dropped, 24/32 cells)
    mr_path = FIXTURE_DIR / "missing_ocr_rows_scan.pdf"
    mr_spec = manifest["fixtures"]["missing_ocr_rows_scan.pdf"]
    with caplog.at_level(logging.WARNING, logger="pdf_table_extractor"):
        mr_res = extract_tables(mr_path, ExtractionConfig(device="cpu", ocr_lang="en"))
    mr_dict = mr_res.to_dict()
    assert mr_dict["quality"]["detected_grid_cells"] == mr_spec["detected_grid_cells"]
    assert mr_dict["quality"]["dropped_empty_rows"] == mr_spec["expected_dropped_empty_rows"]
    assert mr_dict["quality"]["ocr_fill_ratio"] == 0.75
    assert mr_dict["reconciliation"]["dropped_empty_rows"] == 2
    assert any("2 of 8 detected grid row(s) returned empty OCR text" in w for w in mr_res.warnings)
    assert any("returned empty OCR text" in rec.message for rec in caplog.records)

    with pytest.raises(VerificationError) as mr_exc:
        extract_tables(
            mr_path,
            ExtractionConfig(device="cpu", ocr_lang="en", strict_verification=True),
        )
    assert mr_exc.value.result.groups[0].rows == mr_res.groups[0].rows
    assert any("returned empty OCR text" in w for w in mr_exc.value.warnings)

    # CLI --strict exits with code 3 when geometry verification fails
    runner = CliRunner()
    cli_strict = runner.invoke(
        app,
        ["extract", str(mr_path), "-o", str(tmp_path / "strict_out"), "--strict"],
    )
    assert cli_strict.exit_code == 3, cli_strict.output

    # 2. Bordered scan with 0 dropped rows but M/N = 13/24 (54.2%) < 65%
    sf_path = FIXTURE_DIR / "sparse_faded_cells_scan.pdf"
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pdf_table_extractor"):
        sf_res = extract_tables(sf_path, ExtractionConfig(device="cpu", ocr_lang="en"))
    sf_dict = sf_res.to_dict()
    assert sf_dict["quality"]["dropped_empty_rows"] == 0
    assert sf_dict["quality"]["detected_grid_cells"] == 24
    assert sf_dict["quality"]["ocr_populated_cells"] == 13
    assert sf_dict["quality"]["ocr_fill_ratio"] == round(13 / 24, 4)
    assert any("OCR filled only 13/24 detected grid cells" in w for w in sf_res.warnings)
    assert any("OCR filled only 13/24" in rec.message for rec in caplog.records)

    with pytest.raises(VerificationError):
        extract_tables(
            sf_path,
            ExtractionConfig(device="cpu", ocr_lang="en", strict_verification=True),
        )

    # 3. Blank page with 0 tables fails loudly in strict_verification=True mode (no doubled prefix)
    blank_buf = io.BytesIO()
    Image.new("RGB", (800, 1000), (255, 255, 255)).save(blank_buf, format="PDF", resolution=150.0)
    with pytest.raises(VerificationError, match="No tables extracted") as blank_exc:
        extract_tables(
            blank_buf.getvalue(),
            ExtractionConfig(device="cpu", ocr_lang="en", strict_verification=True),
        )
    assert str(blank_exc.value).count("Strict verification failed:") == 1


def test_rotation_invariance_known_table_90_180_270_identical_to_upright() -> None:
    """Rotating a known scanned table 90°/180°/270° returns identical row count and cell values."""
    base_path = FIXTURE_DIR / "european_spanish_bank_scan.pdf"
    rot90_path = FIXTURE_DIR / "rotation_invariance_90_es_bank_scan.pdf"

    base_res = extract_tables(
        base_path,
        ExtractionConfig(device="cpu", ocr_lang="auto", strict_verification=True),
    )
    rot90_res = extract_tables(
        rot90_path,
        ExtractionConfig(device="cpu", ocr_lang="auto", strict_verification=True),
    )
    assert rot90_res.rotated_pages == {1: 270}
    assert len(rot90_res.groups) == len(base_res.groups) == 1
    assert rot90_res.groups[0].headers == base_res.groups[0].headers
    assert len(rot90_res.groups[0].rows) == len(base_res.groups[0].rows) == 5
    assert rot90_res.groups[0].rows == base_res.groups[0].rows
    assert rot90_res.to_dict()["quality"]["ocr_fill_ratio"] == 1.0
    assert rot90_res.to_dict()["quality"]["dropped_empty_rows"] == 0

    # Also verify 180° and 270° rotations of the exact same known table page
    with open_input_pages(base_path, dpi=200) as opened:
        upright_im = next(opened.pages).image.copy()
    for transpose_op, expected_fix in (
        (Image.Transpose.ROTATE_180, 180),
        (Image.Transpose.ROTATE_90, 90),
    ):
        buf = io.BytesIO()
        upright_im.transpose(transpose_op).save(buf, format="PDF", resolution=200.0)
        res_rot = extract_tables(
            buf.getvalue(),
            ExtractionConfig(device="cpu", ocr_lang="auto", strict_verification=True),
        )
        assert res_rot.rotated_pages == {1: expected_fix}
        assert len(res_rot.groups) == 1
        assert res_rot.groups[0].headers == base_res.groups[0].headers
        assert len(res_rot.groups[0].rows) == len(base_res.groups[0].rows)
        assert res_rot.groups[0].rows == base_res.groups[0].rows


@pytest.mark.parametrize(
    "fixture_name",
    [
        "european_spanish_bank_digital.pdf",
        "european_spanish_bank_scan.pdf",
        "global_number_formats_digital.pdf",
        "global_number_formats_scan.pdf",
        "rotated_90_cw_scan.pdf",
        "multipage_mixed_rotation_scan.pdf",
    ],
)
def test_clean_fixtures_pass_strict_verification_with_zero_false_positives(
    fixture_name: str,
) -> None:
    """Clean digital, scanned, and rotated fixtures must never trip strict verification."""
    res = extract_tables(
        FIXTURE_DIR / fixture_name,
        ExtractionConfig(device="cpu", ocr_lang="auto", strict_verification=True),
    )
    assert len(res.groups) == 1
    d = res.to_dict()
    assert d["quality"]["dropped_empty_rows"] == 0
    if d["quality"]["ocr_fill_ratio"] is not None:
        assert d["quality"]["ocr_fill_ratio"] >= 0.85


def test_bates_stamped_straight_rotated_scan_auto_rotates_cleanly() -> None:
    """A 0.0°-skew 90° CW scan with a native PDF Bates stamp must auto-rotate, not transpose."""
    import ctypes

    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c
    from PIL import ImageDraw, ImageFont

    from pdf_table_extractor.pdf_loader import open_input_pages
    from pdf_table_extractor.preprocess import preprocess_page

    font_path = _find_sans_ttf_path()
    if font_path is None:
        pytest.skip("No TrueType sans-serif font installed")

    # Build a genuinely 0.0°-skew 90° CW rotated raster table PDF so default `deskew=True`
    # does NOT re-warp the image or clear `has_native_text`.
    font = ImageFont.truetype(str(font_path), 28)
    headers = ["Code", "Product", "Amount"]
    rows = [
        ["B-101", "Sensor", "$120.00"],
        ["B-102", "Motor", "$450.00"],
        ["B-103", "Switch", "$85.50"],
        ["B-104", "Relay", "$62.00"],
    ]
    col_w = [220, 320, 240]
    x0, y0, row_h = 220, 180, 76
    total_w = sum(col_w)
    img = Image.new("RGB", (1300, 900), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = y0
    for row in [headers, *rows]:
        cx = x0
        for c_i, cell in enumerate(row):
            draw.text((cx + 18, y + 22), cell, fill=(15, 15, 15), font=font)
            cx += col_w[c_i]
        draw.line([(x0, y), (x0 + total_w, y)], fill=(30, 30, 30), width=2)
        y += row_h
    draw.line([(x0, y), (x0 + total_w, y)], fill=(30, 30, 30), width=2)
    cx = x0
    for cw in col_w:
        draw.line([(cx, y0), (cx, y)], fill=(30, 30, 30), width=2)
        cx += cw
    draw.line([(cx, y0), (cx, y)], fill=(30, 30, 30), width=2)

    rotated_90_cw = img.transpose(Image.Transpose.ROTATE_270)
    raw_pdf_buf = io.BytesIO()
    rotated_90_cw.save(raw_pdf_buf, format="PDF", resolution=200.0)

    # Stamp a native PDF vector Bates number onto the 0.0°-skew rotated scan.
    doc = pdfium.PdfDocument(raw_pdf_buf.getvalue())
    page = doc[0]
    font_bytes = font_path.read_bytes()
    font_buf = (ctypes.c_uint8 * len(font_bytes)).from_buffer_copy(font_bytes)
    font_handle = pdfium_c.FPDFText_LoadFont(
        doc.raw, font_buf, len(font_bytes), pdfium_c.FPDF_FONT_TRUETYPE, True
    )
    txt_obj = pdfium_c.FPDFPageObj_CreateTextObj(doc.raw, font_handle, 10.0)
    utf16 = ("BATES-0001\x00").encode("utf-16-le")
    c_buf = (ctypes.c_ushort * (len(utf16) // 2)).from_buffer_copy(utf16)
    pdfium_c.FPDFText_SetText(txt_obj, c_buf)
    pdfium_c.FPDFPageObj_Transform(txt_obj, 1.0, 0.0, 0.0, 1.0, 24.0, 18.0)
    pdfium_c.FPDFPage_InsertObject(page.raw, txt_obj)
    pdfium_c.FPDFPage_GenerateContent(page.raw)
    out_buf = io.BytesIO()
    doc.save(out_buf)
    pdfium_c.FPDFFont_Close(font_handle)
    doc.close()
    stamped_pdf = out_buf.getvalue()

    # Prove this fixture genuinely enters the hybrid native-text fallback path under deskew=True.
    opened = open_input_pages(stamped_pdf)
    try:
        first_page = next(iter(opened.pages))
    finally:
        opened.close()
    pre = preprocess_page(first_page, deskew=True)
    assert pre.skew_angle == 0.0
    assert pre.has_native_text is True

    res = extract_tables(
        stamped_pdf,
        ExtractionConfig(
            device="cpu", text_source="auto", ocr_lang="auto", auto_rotate=True, deskew=True
        ),
    )
    assert res.rotated_pages == {1: 270}
    assert len(res.groups) == 1
    assert list(res.groups[0].headers) == headers
    assert res.groups[0].rows == rows


def test_double_bordered_ghost_edge_columns_pass_strict_verification() -> None:
    """Double outer table frame creating empty edge columns must not trip OCR fill-ratio gate."""
    from PIL import ImageDraw

    font = _load_sans_font(28)
    headers = ["Code", "Item", "Price"]
    rows = [
        ["A-101", "Valve", "$120.00"],
        ["A-102", "Pump", "$450.00"],
        ["A-103", "Relay", "$85.50"],
        ["A-104", "Gauge", "$62.00"],
    ]
    col_w = [220, 320, 240]
    x0, y0, row_h = 220, 180, 76
    total_w = sum(col_w)
    total_h = row_h * (len(rows) + 1)
    img = Image.new("RGB", (1300, 900), (250, 248, 244))
    draw = ImageDraw.Draw(img)
    # Outer decorative double-border frame 18 px outside the real table edges
    draw.rectangle([x0 - 18, y0, x0 + total_w + 18, y0 + total_h], outline=(40, 45, 55), width=2)
    y = y0
    for row in [headers, *rows]:
        cx = x0
        for c_i, cell in enumerate(row):
            draw.text((cx + 18, y + 22), cell, fill=(20, 20, 24), font=font)
            cx += col_w[c_i]
        draw.line([(x0 - 18, y), (x0 + total_w + 18, y)], fill=(40, 45, 55), width=2)
        y += row_h
    draw.line([(x0 - 18, y), (x0 + total_w + 18, y)], fill=(40, 45, 55), width=2)
    cx = x0
    for cw in col_w:
        draw.line([(cx, y0), (cx, y)], fill=(40, 45, 55), width=2)
        cx += cw
    draw.line([(cx, y0), (cx, y)], fill=(40, 45, 55), width=2)

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=200.0)
    res = extract_tables(
        buf.getvalue(),
        ExtractionConfig(device="cpu", ocr_lang="en", strict_verification=True),
    )
    assert len(res.groups) == 1
    assert list(res.groups[0].headers) == headers
    assert res.groups[0].rows == rows
    assert res.to_dict()["quality"]["ocr_fill_ratio"] == 1.0
    assert res.to_dict()["quality"]["dropped_empty_rows"] == 0


def test_shared_backend_concurrent_rotated_extractions_thread_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two threads sharing one OpenCVBackend on rotated scans must keep rotated_pages isolated."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    shared = OpenCVBackend()
    manifest = _load_manifest()

    # Synchronize both threads at TLS rotated-page capture so they deterministically overlap.
    overlap_barrier = threading.Barrier(2)
    seen_tls = threading.local()
    orig_record_rot = shared._record_rotated_page

    def _synced_record_rot(rotated_page: Any) -> None:
        orig_record_rot(rotated_page)
        if rotated_page.rotation_angle in (90, 180, 270) and not getattr(seen_tls, "hit", False):
            seen_tls.hit = True
            overlap_barrier.wait(timeout=30.0)

    monkeypatch.setattr(shared, "_record_rotated_page", _synced_record_rot)

    def _run_one(fname: str) -> tuple[dict[int, int], list[list[str]]]:
        res = extract_tables(
            FIXTURE_DIR / fname,
            ExtractionConfig(device="cpu", ocr_lang="auto", auto_rotate=True, workers=1),
            backend=shared,
        )
        return res.rotated_pages, res.groups[0].rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        f90 = pool.submit(_run_one, "rotated_90_cw_scan.pdf")
        f180 = pool.submit(_run_one, "rotated_180_upside_down_scan.pdf")
        rot90, rows90 = f90.result()
        rot180, rows180 = f180.result()

    assert rot90 == {1: 270}
    assert rot180 == {1: 180}
    assert rows90 == manifest["fixtures"]["rotated_90_cw_scan.pdf"]["rows"]
    assert rows180 == manifest["fixtures"]["rotated_180_upside_down_scan.pdf"]["rows"]


def test_four_sided_double_border_and_double_header_rule_pass_strict_verification() -> None:
    """4-sided outer double-border frame & double header rule must not trip strict verification."""
    from PIL import ImageDraw

    font = _load_sans_font(28)
    headers = ["Code", "Item", "Price"]
    rows = [
        ["A-101", "Valve", "$120.00"],
        ["A-102", "Pump", "$450.00"],
        ["A-103", "Relay", "$85.50"],
        ["A-104", "Gauge", "$62.00"],
    ]
    col_w = [220, 320, 240]
    x0, y0, row_h, rule_gap = 220, 180, 76, 14
    total_w = sum(col_w)
    total_h = row_h * (len(rows) + 1) + rule_gap
    img = Image.new("RGB", (1300, 960), (250, 248, 244))
    draw = ImageDraw.Draw(img)
    # 4-sided outer decorative double-border frame 18 px outside all 4 edges
    draw.rectangle(
        [x0 - 18, y0 - 18, x0 + total_w + 18, y0 + total_h + 18],
        outline=(40, 45, 55),
        width=2,
    )
    y = y0
    for r_i, row in enumerate([headers, *rows]):
        cx = x0
        for c_i, cell in enumerate(row):
            draw.text((cx + 18, y + 22), cell, fill=(20, 20, 24), font=font)
            cx += col_w[c_i]
        draw.line([(x0 - 18, y), (x0 + total_w + 18, y)], fill=(40, 45, 55), width=2)
        y += row_h
        if r_i == 0:
            # 14 px double horizontal rule immediately below the header row
            draw.line([(x0 - 18, y), (x0 + total_w + 18, y)], fill=(40, 45, 55), width=2)
            y += rule_gap
    draw.line([(x0 - 18, y), (x0 + total_w + 18, y)], fill=(40, 45, 55), width=2)
    cx = x0
    for cw in col_w:
        draw.line([(cx, y0 - 18), (cx, y + 18)], fill=(40, 45, 55), width=2)
        cx += cw
    draw.line([(cx, y0 - 18), (cx, y + 18)], fill=(40, 45, 55), width=2)

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=200.0)
    res = extract_tables(
        buf.getvalue(),
        ExtractionConfig(device="cpu", ocr_lang="en", strict_verification=True),
    )
    assert len(res.groups) == 1
    assert list(res.groups[0].headers) == headers
    assert res.groups[0].rows == rows
    q = res.to_dict()["quality"]
    assert q["dropped_empty_rows"] == 0
    assert q["ocr_fill_ratio"] == 1.0


def test_score_orientation_crops_forwards_engine_to_auto_probe_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_score_orientation_crops` must pass the active engine ('onnx'/'torch') to candidate list."""
    import numpy as np

    import pdf_table_extractor.backends.opencv_backend as ob
    from pdf_table_extractor.hardware import resolve_accelerator
    from pdf_table_extractor.languages import resolve_rapidocr_config

    seen_engines: list[str] = []

    def _fake_candidates(
        *,
        lang_dir: Path | None = None,
        hint: str | None = None,
        engine: str = "onnx",
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        _ = (lang_dir, hint)
        seen_engines.append(engine)
        return (), ()

    backend = ob.OpenCVBackend()
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", _fake_candidates)
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, cfg, acc, lang: (["?"], [0.1]),
    )
    dummy_crops = [np.zeros((24, 60, 3), dtype=np.uint8)]
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    resolved = resolve_rapidocr_config("en")
    cpu_acc = resolve_accelerator("cpu")
    backend._score_orientation_crops(dummy_crops, cfg, cpu_acc, resolved, None)
    assert seen_engines == ["onnx"]

    monkeypatch.setattr(ob, "_wants_torch_gpu", lambda acc: True)
    backend._score_orientation_crops(dummy_crops, cfg, cpu_acc, resolved, None)
    assert seen_engines == ["onnx", "torch"]
