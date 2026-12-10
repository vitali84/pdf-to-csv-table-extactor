# Python API

Call `extract_tables` (alias `extract_pdf_tables`) with a PDF path, image path, folder of images, list of inputs, `PIL.Image`, or raw `bytes`.

## Basic Extraction

```python
from pathlib import Path
from pdf_table_extractor import ExtractionConfig, extract_tables

cfg = ExtractionConfig(
    text_source="auto",  # "auto" | "ocr" | "native"
    layout="auto",  # "auto" | "always" (LayoutMode)
    layout_score_threshold=0.45,  # 0.1–0.95 confidence threshold for layout detections
    layout_model_path=None,  # optional Path override for docling_layout_egret_medium.onnx
    ori_model_path=None,  # optional Path override for pp_lcnet_doc_ori.onnx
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
    f"ocr={result.ocr_pages}p, layout={result.layout_pages}p, "
    f"detected_lang={result.detected_ocr_lang}, rotated={result.rotated_pages}"
)
```

Behavior under `ocr_lang="auto"` and `layout="auto"`:
- `result.detected_ocr_lang` holds the canonical detected code (`"en"`, `"ru"`, `"he"`, `"ar"`, `"ja"`, `"ko"`, `"hi"`, `"th"`, `"el"`, etc.), or `None` if no OCR tables were found (pure digital PDFs or prose-only scans).
- For `ocr_lang="auto"`, only OCR language packs already installed locally are probed; extra script packs are never downloaded during extraction.
- For `layout="auto"`, clean pure-digital bordered pages skip visual ONNX layout completely (`result.layout_pages == 0`, zero models needed). On scans, images, hybrid pages, and borderless/ambiguous pages, `pp_lcnet_doc_ori.onnx` and `docling_layout_egret_medium.onnx` load from `<lang_dir>/layout/` (downloading once with SHA-256 verification if uncached, unless `PDF2CSV_OFFLINE=1` is set).
- Pure digital PDFs skip sequential auto-detect prefetch and run across configured workers right away.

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

    # Optional DataFrames (lazy import when pandas / polars is installed):
    # df = table.to_dataframe()
    # pl_df = table.to_polars()
```

### Exporting to Excel (`.xlsx`)

Each `TableGroup` converts to a pandas or Polars DataFrame, which you can write to a multi-sheet `.xlsx` workbook with `pandas` and `openpyxl`. `to_dataframe()` produces string columns from `to_columns()`, so cast numeric or date columns with `pd.to_numeric()` / `pd.to_datetime()` if you want typed Excel cells (or use [tablecsv.com/pdf-to-excel-csv](https://tablecsv.com/pdf-to-excel-csv) for typed `.xlsx` in the browser):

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

Standalone European number helper:

```python
from pdf_table_extractor import normalize_european_number

normalize_european_number("-1.234,56 €")  # "-1234.56 €"
normalize_european_number("12 500,00")  # "12500.00"
```

## OCR Quality Metrics, Logging & Strict Verification

OCR runs store per-cell confidences on `table.cell_confidences` and expose `layout_pages`, `native_text_pages`, `ocr_pages`, `rotated_pages`, quality metrics (`result.to_dict()["quality"]`), and row/grid reconciliation counts (`result.to_dict()["reconciliation"]`) — all written to `<stem>_manifest.json`. Warnings are logged via Python's `logging` module under `pdf_table_extractor` (attached to `NullHandler()` by default).

Set `strict_verification=True` in batch or CI jobs to raise `VerificationError` when bordered-grid OCR drops empty rows, cell fill or mean confidence falls below threshold, or 0 tables are found on a non-empty document:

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
    print(exc.result.to_dict()["quality"])
```

## Hardware Detection

Inspect available ONNX Runtime / PyTorch GPU providers and fail fast on GPU initialization errors with `strict_device=True`:

```python
from pdf_table_extractor import ExtractionConfig, extract_tables, probe_hardware

hw = probe_hardware()
print("Recommended device:", hw.recommended_device)  # "cuda" | "rocm" | "cpu"

result = extract_tables(
    "report.pdf",
    ExtractionConfig(device="auto", gpu_id=0, strict_device=True),
)
print(f"Ran on: {result.resolved_device} ({result.execution_provider})")
```

## Resource Limits & CSV Safety

When processing untrusted uploads (in a web service or batch worker), `ExtractionConfig` exposes page/pixel limits and CWE-1236 spreadsheet formula escaping:

```python
cfg = ExtractionConfig(
    max_pages=50,
    max_page_pixels=85_000_000,
    max_total_pixels=500_000_000,
    max_image_dimension=3200,  # downscale oversized raw camera photos (None to disable)
    formula_guard="non_numeric",  # "none" | "non_numeric" (keeps signed global numbers) | "strict"
)
```

In `"non_numeric"` mode, plain signed numbers and global currencies (`-$42.50`, `-1.234,56 €`, `-12,500 원`, `-1 234,56 ₽`, `₹1,23,456.78`) stay unprefixed, while formulas and cell-reference lookalikes (`=SUM(...)`, `-EUR100`, `-$A$1`, `@CMD`) are prefixed with a leading apostrophe to prevent formula evaluation.

## Installing or Managing Layout Models & Languages in Code

Manage the base visual layout and document orientation ONNX models (`pp_lcnet_doc_ori.onnx`, CPU Conv-INT8 `docling_layout_egret_medium.onnx`, and GPU FP32 `docling_layout_egret_medium_fp32.onnx`) programmatically (respects `PDF2CSV_LANG_DIR`, `PDF2CSV_LAYOUT_MODEL`, `PDF2CSV_ORI_MODEL`, and `PDF2CSV_OFFLINE=1`):

```python
from pathlib import Path
from pdf_table_extractor import (
    LanguagePack,
    LayoutMode,
    LayoutVariant,
    get_layout_status,
    install_language,
    install_layout_models,
    register_language,
    remove_layout_models,
)

# Pre-download & SHA-256 verify layout/orientation ONNX models into <lang_dir>/layout/
# variant: "auto" (CPU INT8, plus GPU FP32 when a GPU ORT provider is available), "cpu", "gpu", or "all"
install_layout_models(variant="auto")
for status in get_layout_status():
    # status.sha256_ok is None when not installed or when override_active=True
    print(
        status.key,
        status.filename,
        status.installed,
        status.sha256_ok,
        status.override_active,
        status.path,
    )
# remove_layout_models()  # clear cached layout models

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
