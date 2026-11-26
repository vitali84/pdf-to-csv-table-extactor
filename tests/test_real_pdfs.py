"""End-to-end golden-result tests across every real-world PDF in ``samples/``.

Each sample PDF is verified against known, audited ground-truth CSV files under
``tests/expected/<sample>/table_XX.csv`` in both native PDF text extraction mode
(``auto`` / ``native``) and RapidOCR mode (``ocr`` / image-only scanned PDFs).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from pdf_table_extractor import ExtractionConfig, TableGroup, extract_pdf_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.models import TextSourceMode
from tests.conftest import EXPECTED_DIR, SAMPLES_DIR, pdf_to_scanned_pdf


@dataclass(frozen=True)
class TableExpectation:
    """Expected golden CSV + structural invariants for one logical table."""

    csv_relpath: str
    has_header: bool
    page_numbers: tuple[int, ...]
    title: str | None = None
    ocr_check_headers: bool = True
    ocr_min_cell_match: float = 1.0
    ocr_exact_columns: tuple[int, ...] = ()


@dataclass(frozen=True)
class SampleExpectation:
    """Golden test specification for one sample PDF under ``samples/``."""

    filename: str
    total_pages: int
    is_scanned: bool
    tables: tuple[TableExpectation, ...]
    borderless_tables: bool = True


SAMPLE_SPECS: tuple[SampleExpectation, ...] = (
    SampleExpectation(
        filename="foo.pdf",
        total_pages=1,
        is_scanned=False,
        tables=(
            TableExpectation(
                csv_relpath="foo/table_01.csv",
                has_header=True,
                page_numbers=(1,),
                ocr_min_cell_match=1.0,
            ),
        ),
    ),
    SampleExpectation(
        filename="foo_scanned.pdf",
        total_pages=1,
        is_scanned=True,
        tables=(
            TableExpectation(
                csv_relpath="foo/table_01.csv",
                has_header=True,
                page_numbers=(1,),
                ocr_min_cell_match=1.0,
            ),
        ),
    ),
    SampleExpectation(
        filename="multiple_tables.pdf",
        total_pages=1,
        is_scanned=False,
        tables=(
            TableExpectation(
                csv_relpath="multiple_tables/table_01.csv",
                has_header=False,
                page_numbers=(1,),
                ocr_min_cell_match=1.0,
            ),
            TableExpectation(
                csv_relpath="multiple_tables/table_02.csv",
                has_header=False,
                page_numbers=(1,),
                ocr_min_cell_match=1.0,
            ),
        ),
    ),
    SampleExpectation(
        filename="twotables_1.pdf",
        total_pages=1,
        is_scanned=False,
        tables=(
            TableExpectation(
                csv_relpath="twotables_1/table_01.csv",
                has_header=True,
                page_numbers=(1,),
                ocr_min_cell_match=0.95,
            ),
            TableExpectation(
                csv_relpath="twotables_1/table_02.csv",
                has_header=True,
                page_numbers=(1,),
                title="DISEASE OUTBREAKS OF PREVIOUS WEEKS REPORTED LATE",
                ocr_min_cell_match=0.92,
            ),
        ),
    ),
    SampleExpectation(
        filename="background_checks.pdf",
        total_pages=1,
        is_scanned=False,
        borderless_tables=False,
        tables=(
            TableExpectation(
                csv_relpath="background_checks/table_01.csv",
                has_header=True,
                page_numbers=(1,),
                title="NICS Firearm Background Checks November - 2015",
                # Multi-row spanning header splits slightly differently across cols 21-23 in OCR,
                # while all 1,344 numeric data cells (cols 1..24) match 100% verbatim.
                ocr_check_headers=False,
                ocr_min_cell_match=0.995,
                ocr_exact_columns=tuple(range(1, 25)),
            ),
        ),
    ),
    SampleExpectation(
        filename="warn_report.pdf",
        total_pages=16,
        is_scanned=False,
        borderless_tables=False,
        tables=(
            TableExpectation(
                csv_relpath="warn_report/table_01.csv",
                has_header=True,
                page_numbers=tuple(range(1, 16)),
                # All 2,532 structured date & employee-count cells match 100% verbatim in OCR;
                # overall 4,430/4,431 (99.98%) exact cells.
                ocr_min_cell_match=0.999,
                ocr_exact_columns=(0, 1, 2, 5),
            ),
            TableExpectation(
                csv_relpath="warn_report/table_02.csv",
                has_header=True,
                page_numbers=(15, 16),
                ocr_min_cell_match=1.0,
            ),
        ),
    ),
)

DIGITAL_SPECS: tuple[SampleExpectation, ...] = tuple(s for s in SAMPLE_SPECS if not s.is_scanned)
SCANNED_SPECS: tuple[SampleExpectation, ...] = tuple(s for s in SAMPLE_SPECS if s.is_scanned)


@pytest.fixture(scope="module")
def shared_opencv_backend() -> OpenCVBackend:
    """Reuse one RapidOCR session across real-PDF golden tests for speed."""
    return OpenCVBackend()


def _count_pdf_text_chars(pdf_path: Path) -> int:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return sum(len(page.get_textpage().get_text_bounded().strip()) for page in doc)
    finally:
        doc.close()


def _read_csv_rows(csv_path: Path) -> list[list[str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def _assert_group_matches_golden_exact(
    group: TableGroup,
    expected: TableExpectation,
) -> None:
    """Assert 100% exact CSV, schema, header, title, and page-number match vs. golden CSV."""
    golden_path = EXPECTED_DIR / expected.csv_relpath
    assert golden_path.is_file(), f"Missing golden CSV fixture: {golden_path}"

    assert group.schema.has_header is expected.has_header
    assert tuple(group.page_numbers) == expected.page_numbers
    if expected.title is not None:
        assert group.schema.title == expected.title

    expected_rows = _read_csv_rows(golden_path)
    actual_rows = group.csv_rows()
    assert len(actual_rows) == len(expected_rows), (
        f"{expected.csv_relpath}: row count {len(actual_rows)} != expected {len(expected_rows)}"
    )
    if actual_rows != expected_rows:
        diffs = [
            (r_idx, c_idx, exp_val, act_val)
            for r_idx, (act_r, exp_r) in enumerate(zip(actual_rows, expected_rows, strict=True))
            for c_idx, (act_val, exp_val) in enumerate(zip(act_r, exp_r, strict=True))
            if act_val != exp_val
        ]
        pytest.fail(f"{expected.csv_relpath}: {len(diffs)} cell mismatch(es), first 5: {diffs[:5]}")

    # Also verify exact serialized RFC 4180 CSV text matches the golden file byte-for-byte.
    assert group.to_csv_string() == golden_path.read_text(encoding="utf-8")


def _assert_group_matches_golden_ocr(
    group: TableGroup,
    expected: TableExpectation,
    *,
    max_data_rows: int | None = None,
    min_cell_match_override: float | None = None,
) -> None:
    """Assert OCR extraction matches the golden CSV within tight per-table accuracy bounds."""
    golden_path = EXPECTED_DIR / expected.csv_relpath
    assert golden_path.is_file(), f"Missing golden CSV fixture: {golden_path}"

    expected_csv_rows = _read_csv_rows(golden_path)
    assert group.schema.has_header is expected.has_header
    if expected.title is not None:
        assert group.schema.title is not None
        assert expected.title.split()[0].upper() in group.schema.title.upper()

    if expected.has_header:
        expected_header = expected_csv_rows[0]
        expected_data = expected_csv_rows[1:]
        if expected.ocr_check_headers:
            assert list(group.schema.headers) == expected_header
        else:
            assert group.schema.num_columns == len(expected_header)
            assert group.schema.headers[0] == expected_header[0]
            assert group.schema.headers[-1] == expected_header[-1]
    else:
        expected_data = expected_csv_rows

    if max_data_rows is not None:
        expected_data = expected_data[:max_data_rows]

    assert len(group.rows) == len(expected_data), (
        f"{expected.csv_relpath} (OCR): rows {len(group.rows)} != expected {len(expected_data)}"
    )

    total_cells = 0
    exact_cells = 0
    diffs: list[tuple[int, int, str, str]] = []
    for r_idx, (act_r, exp_r) in enumerate(zip(group.rows, expected_data, strict=True)):
        assert len(act_r) == len(exp_r), (
            f"{expected.csv_relpath} row {r_idx}: cols {len(act_r)} != {len(exp_r)}"
        )
        for strict_col in expected.ocr_exact_columns:
            assert act_r[strict_col] == exp_r[strict_col], (
                f"{expected.csv_relpath} row {r_idx} col {strict_col}: "
                f"expected {exp_r[strict_col]!r}, got {act_r[strict_col]!r}"
            )
        for c_idx, (act_val, exp_val) in enumerate(zip(act_r, exp_r, strict=True)):
            total_cells += 1
            if act_val == exp_val:
                exact_cells += 1
            else:
                diffs.append((r_idx, c_idx, exp_val, act_val))

    min_ratio = (
        min_cell_match_override
        if min_cell_match_override is not None
        else expected.ocr_min_cell_match
    )
    ratio = exact_cells / total_cells if total_cells else 1.0
    assert ratio >= min_ratio, (
        f"{expected.csv_relpath} (OCR): exact cell match {exact_cells}/{total_cells} "
        f"({ratio:.4%}) < required {min_ratio:.4%}; first 5 diffs: {diffs[:5]}"
    )


def _assert_background_checks_arithmetic(group: TableGroup) -> None:
    """Verify all 24 numeric FBI NICS columns sum exactly to the Totals row."""
    assert len(group.rows) == 56
    assert group.rows[-1][0] == "Totals"
    for col_idx in range(1, 25):
        col_sum = sum(
            int(row[col_idx].replace(",", "").replace(" ", ""))
            for row in group.rows[:-1]
            if row[col_idx].strip()
        )
        expected_total = int(group.rows[-1][col_idx].replace(",", "").replace(" ", ""))
        assert col_sum == expected_total, (
            f"background_checks col {col_idx}: sum {col_sum} != Totals row {expected_total}"
        )


def _assert_warn_report_arithmetic(groups: list[TableGroup]) -> None:
    """Independently cross-check all 633 WARN rows against the official Summary by Month table."""
    notices_group, summary_group = groups
    # 633 listed notices minus 1 "(CANCELLED)**" notice (61 employees) == Total (632 / 53,454).
    active_rows = [r for r in notices_group.rows if "CANCELLED" not in r[3].upper()]
    assert len(active_rows) == 632
    assert sum(int(r[5].replace(",", "")) for r in active_rows) == 53_454
    for col_idx in range(1, 9):
        col_sum = sum(int(r[col_idx].replace(",", "")) for r in summary_group.rows[:-1])
        expected_total = int(summary_group.rows[-1][col_idx].replace(",", ""))
        assert col_sum == expected_total


def test_all_sample_pdfs_have_golden_expectations() -> None:
    """Guard against adding a sample PDF without golden expected CSV coverage."""
    disk_pdfs = sorted(p.name for p in SAMPLES_DIR.glob("*.pdf"))
    spec_pdfs = sorted(spec.filename for spec in SAMPLE_SPECS)
    assert disk_pdfs == spec_pdfs

    for spec in SAMPLE_SPECS:
        for table in spec.tables:
            assert (EXPECTED_DIR / table.csv_relpath).is_file()


@pytest.mark.parametrize("spec", DIGITAL_SPECS, ids=lambda s: s.filename)
@pytest.mark.parametrize("text_source", ["auto", "native"])
def test_sample_digital_pdfs_match_golden_csvs_native(
    spec: SampleExpectation,
    text_source: TextSourceMode,
    shared_opencv_backend: OpenCVBackend,
) -> None:
    """Every digital sample PDF extracts 100% byte-for-byte identical CSVs in auto & native mode."""
    pdf_path = SAMPLES_DIR / spec.filename
    cfg = ExtractionConfig(
        device="cpu",
        borderless_tables=spec.borderless_tables,
        text_source=text_source,
        # Exercise both auto-parallel (auto) and sequential (native) on multi-page PDFs.
        workers=0 if text_source == "auto" else 1,
    )
    res = extract_pdf_tables(pdf_path, cfg, backend=shared_opencv_backend)

    assert res.total_pages == spec.total_pages
    assert (res.native_text_pages, res.ocr_pages) == (spec.total_pages, 0)
    assert len(res.groups) == len(spec.tables)

    for group, expected_table in zip(res.groups, spec.tables, strict=True):
        _assert_group_matches_golden_exact(group, expected_table)

    if spec.filename == "background_checks.pdf":
        _assert_background_checks_arithmetic(res.groups[0])
    elif spec.filename == "warn_report.pdf":
        _assert_warn_report_arithmetic(res.groups)


@pytest.mark.parametrize("spec", DIGITAL_SPECS, ids=lambda s: s.filename)
def test_sample_digital_pdfs_match_golden_csvs_forced_ocr(
    spec: SampleExpectation,
    shared_opencv_backend: OpenCVBackend,
) -> None:
    """Every digital sample PDF also matches its golden CSVs when forced through RapidOCR."""
    pdf_path = SAMPLES_DIR / spec.filename
    cfg = ExtractionConfig(
        device="cpu",
        borderless_tables=spec.borderless_tables,
        text_source="ocr",
        workers=0,
    )
    res = extract_pdf_tables(pdf_path, cfg, backend=shared_opencv_backend)

    assert res.total_pages == spec.total_pages
    assert (res.native_text_pages, res.ocr_pages) == (0, spec.total_pages)
    assert len(res.groups) == len(spec.tables)

    for group, expected_table in zip(res.groups, spec.tables, strict=True):
        assert tuple(group.page_numbers) == expected_table.page_numbers
        _assert_group_matches_golden_ocr(group, expected_table)

    if spec.filename == "background_checks.pdf":
        _assert_background_checks_arithmetic(res.groups[0])
    elif spec.filename == "warn_report.pdf":
        _assert_warn_report_arithmetic(res.groups)


@pytest.mark.parametrize("spec", SCANNED_SPECS, ids=lambda s: s.filename)
def test_sample_scanned_pdfs_match_golden_csvs(
    spec: SampleExpectation,
    shared_opencv_backend: OpenCVBackend,
) -> None:
    """Committed scanned image-only sample PDFs auto-route to deskew + OCR and match golden CSVs."""
    pdf_path = SAMPLES_DIR / spec.filename
    assert _count_pdf_text_chars(pdf_path) == 0

    cfg = ExtractionConfig(
        device="cpu",
        borderless_tables=spec.borderless_tables,
        deskew=True,
        text_source="auto",
    )
    res = extract_pdf_tables(pdf_path, cfg, backend=shared_opencv_backend)

    assert res.total_pages == spec.total_pages
    assert (res.native_text_pages, res.ocr_pages) == (0, spec.total_pages)
    assert len(res.groups) == len(spec.tables)

    for group, expected_table in zip(res.groups, spec.tables, strict=True):
        assert tuple(group.page_numbers) == expected_table.page_numbers
        _assert_group_matches_golden_ocr(group, expected_table)


@pytest.mark.parametrize(
    ("filename", "max_pages", "borderless_tables", "expected_rows_per_table"),
    [
        ("foo.pdf", 1, True, (5,)),
        ("multiple_tables.pdf", 1, True, (7, 3)),
        ("warn_report.pdf", 3, False, (122,)),
    ],
    ids=["foo_degraded_scan", "multiple_tables_degraded_scan", "warn_report_3p_degraded_scan"],
)
def test_degraded_scanned_copies_match_golden_csvs(
    tmp_path: Path,
    filename: str,
    max_pages: int,
    borderless_tables: bool,
    expected_rows_per_table: tuple[int, ...],
    shared_opencv_backend: OpenCVBackend,
) -> None:
    """Synthetic noisy, tilted, zero-text-layer scans fall back to OCR and match golden CSVs."""
    spec = next(s for s in SAMPLE_SPECS if s.filename == filename)
    scanned_pdf = pdf_to_scanned_pdf(
        SAMPLES_DIR / filename,
        tmp_path / f"scanned_{filename}",
        max_pages=max_pages,
    )
    assert _count_pdf_text_chars(scanned_pdf) == 0

    res = extract_pdf_tables(
        scanned_pdf,
        ExtractionConfig(
            pdf_mode="embedded",
            deskew=True,
            borderless_tables=borderless_tables,
            text_source="auto",
            device="cpu",
        ),
        backend=shared_opencv_backend,
    )
    assert (res.native_text_pages, res.ocr_pages) == (0, max_pages)
    assert len(res.groups) == len(expected_rows_per_table)

    for idx, (group, expected_rows) in enumerate(
        zip(res.groups, expected_rows_per_table, strict=True)
    ):
        expected_table = spec.tables[idx]
        assert group.page_numbers == list(range(1, max_pages + 1))
        if max_pages > 1:
            assert [s.matched_as for s in group.sources] == [
                "initial",
                *["continuation"] * (max_pages - 1),
            ]
        _assert_group_matches_golden_ocr(
            group,
            expected_table,
            max_data_rows=expected_rows,
            min_cell_match_override=0.98,
        )
