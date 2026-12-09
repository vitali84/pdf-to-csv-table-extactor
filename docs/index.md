# pdf-to-csv-table-extractor

Local Python library and CLI for extracting tables from digital PDFs, scanned PDFs, and images into CSV, Markdown, JSON, or DataFrames without Java, Ghostscript, Poppler, or Tesseract.

## Installation

Requires Python 3.11–3.14 on Linux, macOS, or Windows:

```bash
pip install pdf-to-csv-table-extractor

# Optional: needed for Arabic, Persian, or Urdu OCR (installs python-bidi; not needed for Hebrew)
pip install "pdf-to-csv-table-extractor[rtl]"

# Or run once via uv without installing
uvx --from pdf-to-csv-table-extractor pdf2csv-tables extract report.pdf -o output/
```

## Quick Start

```bash
pdf2csv-tables extract report.pdf -o output/
```

```python
from pdf_table_extractor import extract_tables

result = extract_tables("report.pdf")
for table in result:
    print(table.slug, table.headers, len(table))
    records = table.to_records()
    table.to_csv(f"output/{table.slug}.csv")
```

## Overview

- Built on `pypdfium2`, `opencv-python-headless`, and `rapidocr` (ONNX Runtime) with no external OS binaries.
- Decides per page (`--text-source auto`): digital pages read `pypdfium2` word boxes, while scans, images, Bates-stamped hybrid PDFs, and broken `/ToUnicode` font maps fall back to RapidOCR with auto-rotation, deskewing, and `3200 px` photo downscaling.
- Merges multi-page tables with matching headers or headerless continuations into one CSV per schema, preserving page order across parallel CPU workers.
- Streams pages lazily (`<= 1` rendered page in RAM with `workers=1`, `<= N` in flight with `workers=N`).
- Supports configurable delimiters (`,`, `;`, `\t`, `|`), European number normalization (`1.234,56` → `1234.56`), UTF-8 BOM, CWE-1236 formula escaping, per-cell OCR confidence tracking, and `--strict` verification (exit code `3`).
- Covers 51 OCR languages across 15 RapidOCR script models plus built-in Hebrew (`he`), with local-only `--lang auto` detection, custom ONNX models, and CPU / CUDA / ROCm execution.

A browser frontend built on this package is at [tablecsv.com](https://tablecsv.com).

Next: [CLI Usage](cli.md), [Python API](api.md), and [Languages & GPU](languages-gpu.md).
