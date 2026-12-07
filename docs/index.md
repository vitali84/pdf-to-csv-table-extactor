# PDF & Image to CSV Table Extractor

Extract tables from PDFs, scanned pages, and images into schema-matched CSVs or Python data structures — completely locally, with no Java, Ghostscript, Tesseract, or cloud APIs required.

## Highlights

- **Pure Python + local wheels:** Built on `pypdfium2`, `opencv-python-headless`, and `rapidocr` (ONNX Runtime). No external OS binaries to install.
- **Fast on digital PDFs, automatic OCR on scans (`--text-source auto`):** Digital PDFs are read straight from the PDF text layer (e.g., 16-page `warn_report.pdf` finishes in ~0.26 s with zero OCR typos). Scans, images, Bates-stamped hybrid PDFs, and broken font encodings fall back to RapidOCR automatically, with per-page 90°/180°/270° scan auto-rotation, deskewing, and automatic downscaling of oversized camera photos.
- **Global & European spreadsheet exports:** Supports configurable CSV delimiters (`","`, `";"`, `"\t"`, `"|"`), opt-in European number normalization (`1.234,56` → `1234.56`), Excel UTF-8 BOM, and CWE-1236 formula protection that preserves signed global currencies identically across digital and scanned PDFs.
- **OCR confidence & fail-loud verification:** Tracks per-cell OCR confidence and bordered-grid fill reconciliation, logs quality warnings via Python's `logging` (`pdf_table_extractor`), and offers `--strict` / `strict_verification=True` (exit code `3` / `VerificationError`) for automated batch pipelines.
- **Deterministic multi-page merging:** Stitches tables with matching headers or headerless continuations across pages into one CSV per schema, even when pages are extracted in parallel across multiple CPU workers.
- **Bounded memory (`v1.0.3+`):** Streams PDFs, multi-frame TIFFs, and image folders lazily (`<= 1` rendered page in RAM with `workers=1`, `<= N` pages in flight with `workers=N`).
- **51 built-in OCR languages + `--lang auto`:** Includes right-to-left Hebrew (`he`, works out of the box), Arabic, Persian, and Urdu (`[rtl]` extra), local-only script auto-detection, and custom ONNX language packs.
- **CPU & GPU acceleration:** Scales across CPU cores with `--workers` / `-j`, or runs OCR on NVIDIA CUDA (`onnxruntime-gpu`) and AMD ROCm (PyTorch HIP / MIGraphX).
- **Python 3.11–3.14** across Linux, macOS, and Windows (MIT License).

> **Try it in your browser:** **[TableCSV.com](https://tablecsv.com)** runs this library in memory — up to 50 pages per batch free, with one-click native **Excel (`.xlsx`)** workbooks, CSV, Markdown, JSON, and auto-detected OCR across all 51 languages. You can also browse the [benchmarks](https://tablecsv.com/compare), the [51-language reference](https://tablecsv.com/languages), and the [PDF to Excel](https://tablecsv.com/pdf-to-excel-csv) / [bank statement](https://tablecsv.com/bank-statement-pdf-to-csv) / [Arabic RTL](https://tablecsv.com/arabic-pdf-to-csv) guides, or reach out for API / enterprise support via the [contact form](https://tablecsv.com/?topic=api#contact).

## Installation

```bash
pip install pdf-to-csv-table-extractor
```

Or run one-off without installing via [`uv`](https://docs.astral.sh/uv/):

```bash
uvx --from pdf-to-csv-table-extractor pdf2csv-tables extract report.pdf -o output/
```

For right-to-left Arabic, Persian, or Urdu OCR (`ar`, `fa`, `ur`), install the optional `[rtl]` extra (not needed for Hebrew `he`):

```bash
pip install "pdf-to-csv-table-extractor[rtl]"
```

## Quick Start

### CLI

```bash
pdf2csv-tables extract report.pdf -o output/
```

### Python

```python
from pdf_table_extractor import extract_tables

result = extract_tables("report.pdf")
for table in result:
    print(table.slug, table.headers, len(table))
    records = table.to_records()
    table.to_csv(f"output/{table.slug}.csv")
```

Next: [CLI Usage](cli.md), [Python API](api.md), and [Languages & GPU](languages-gpu.md).
