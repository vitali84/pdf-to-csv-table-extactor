# Python API

Call `extract_tables` (also aliased as `extract_pdf_tables`) with a PDF path, image path, folder of images, list of inputs, `PIL.Image`, or raw `bytes`.

## Basic Extraction

```python
from pathlib import Path
from pdf_table_extractor import ExtractionConfig, extract_tables

cfg = ExtractionConfig(
    text_source="auto",  # "auto" | "ocr" | "native"
    workers=0,  # 0 = auto CPU parallelism (page order is preserved before merging)
    pages="1-5",
    ocr_lang="auto",  # "auto" | "en" | "de" | "ru" | "he" | "ar" | ...
    ocr_lang_hint=None,  # optional hint (e.g. "he", "ru") checked first during auto-detect
    auto_rotate=True,  # per-page 90°/180°/270° scan rotation detection
    merge="schema",  # "schema" | "none" | "all"
    deduplicate_headers=True,
    csv_delimiter=",",  # "," | ";" | "\t" | "|"
    normalize_numbers="none",  # "none" | "european"
    device="auto",  # "auto" | "cpu" | "cuda" | "rocm"
    debug_dir=Path("debug_out"),
)

result = extract_tables("report.pdf", cfg)
print(
    f"Tables: {len(result)} | native={result.native_text_pages}p, "
    f"ocr={result.ocr_pages}p, detected_lang={result.detected_ocr_lang}, "
    f"rotated={result.rotated_pages}"
)
```

When `ocr_lang="auto"` is used:
- `result.detected_ocr_lang` holds the canonical detected code (`"en"`, `"ru"`, `"he"`, `"ar"`, `"ja"`, `"ko"`, `"hi"`, `"th"`, `"el"`, etc.), or `None` if no OCR tables were found (for example on pure digital PDFs or prose-only scans).
- Only models already installed locally are probed — extraction never silently downloads new models.
- Pure digital PDFs skip the sequential auto-detect prefetch and run across all configured workers immediately.

## Working With Results

Iterating over `result` yields `TableGroup` objects in document order:

```python
for table in result:
    records = table.to_records()  # list[dict[str, str]]
    columns = table.to_columns()  # dict[str, list[str]]
    rows = table.to_rows()  # list[list[str]]
    csv_str = table.to_csv_string()  # RFC 4180 CSV string
    markdown = table.to_markdown()  # GitHub-Flavored Markdown table
    json_str = table.to_json()  # JSON array of row objects

    # Optional DataFrames (lazy import if pandas / polars is installed):
    # df = table.to_dataframe()
    # pl_df = table.to_polars()
```

### Exporting to Excel (`.xlsx`)

Every extracted `TableGroup` converts directly to a pandas or Polars DataFrame, so exporting a multi-table PDF to a multi-sheet Excel `.xlsx` workbook takes three lines (or use **[TableCSV.com](https://tablecsv.com/pdf-to-excel-csv)** for one-click browser `.xlsx` downloads):

```python
import pandas as pd
from pdf_table_extractor import extract_tables

result = extract_tables("report.pdf")
with pd.ExcelWriter("output/report.xlsx") as writer:  # requires pandas + openpyxl
    for table in result:
        table.to_dataframe().to_excel(writer, sheet_name=f"Table_{table.group_id}", index=False)
```

Document-level export helpers (override `delimiter`, `normalize_numbers`, `utf8_bom`, or `formula_guard` per call, or inherit from `ExtractionConfig`):

```python
result.export_csvs(
    "output/",
    write_manifest=True,
    utf8_bom=True,
    delimiter=";",
    normalize_numbers="european",
)
result.export_zip("output/tables.zip", delimiter=";", normalize_numbers="european")
full_dict = result.to_dict()
full_json = result.to_json()
all_markdown = result.to_markdown()
```

You can also normalize standalone European number strings directly:

```python
from pdf_table_extractor import normalize_european_number

normalize_european_number("-1.234,56 €")  # "-1234.56 €"
normalize_european_number("12 500,00")  # "12500.00"
```

## OCR Quality Telemetry, Logging & Strict Verification

OCR extractions record per-cell confidences on `table.cell_confidences`, surface document-level quality and row/grid reconciliation metrics in `result.to_dict()["quality"]` and `result.to_dict()["reconciliation"]` (also written to `manifest.json`), and emit structured `WARNING` logs through Python's standard `logging` module (`pdf_table_extractor`, attached to `NullHandler()` by default).

Enable `strict_verification=True` in batch or CI pipelines to fail loudly with `VerificationError` if bordered-grid OCR drops empty rows, falls below the cell fill-ratio or mean OCR confidence thresholds, or finds 0 tables on a non-empty document:

```python
import logging
from pdf_table_extractor import ExtractionConfig, VerificationError, extract_tables

logging.basicConfig(level=logging.WARNING)  # opt in to engine warnings

try:
    result = extract_tables(
        "scanned_ledger.pdf",
        ExtractionConfig(ocr_lang="auto", strict_verification=True),
    )
except VerificationError as exc:
    print("Verification failed:", exc.warnings)
    # Inspect the partial result if needed:
    print(exc.result.to_dict()["quality"])
```

## Resource Limits & CSV Safety

If you process untrusted uploads (for example inside a web service or batch worker), `ExtractionConfig` exposes built-in limits and CWE-1236 spreadsheet formula escaping:

```python
cfg = ExtractionConfig(
    max_pages=50,
    max_page_pixels=85_000_000,
    max_total_pixels=500_000_000,
    max_image_dimension=3200,  # downscale oversized raw camera photos (None to disable)
    formula_guard="non_numeric",  # "none" | "non_numeric" (keeps signed global numbers) | "strict"
)
```

In `"non_numeric"` mode, plain signed numbers and global currencies (`-$42.50`, `-1.234,56 €`, `-12,500 원`, `-1 234,56 ₽`, `₹1,23,456.78`) stay numeric in Excel, while spreadsheet formulas and cell-reference lookalikes (`=SUM(...)`, `-EUR100`, `-$A$1`, `@CMD`) are safely escaped.

## Installing or Registering Languages in Code

```python
from pathlib import Path
from pdf_table_extractor import LanguagePack, install_language, register_language

install_language("he")
register_language(
    LanguagePack(
        code="custom_font",
        name="Custom Font",
        model_path=Path("./custom_rec.onnx"),
        keys_path=Path("./custom_keys.txt"),
    )
)
```
