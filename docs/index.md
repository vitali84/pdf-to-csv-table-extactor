# pdf-to-csv-table-extractor

Lightweight, local Python library and CLI for extracting tables from digital PDFs, scanned PDFs, and images into CSV, Markdown, JSON, or DataFrames — pure `onnxruntime` with constant-RAM streaming, and no PyTorch, Java, Ghostscript, Poppler, or Tesseract required.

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

- Lightweight, pure-ONNX runtime built on `pypdfium2`, `opencv-python-headless`, `onnxruntime`, and `rapidocr` — no PyTorch, Java, Ghostscript, Poppler, or Tesseract required.
- Uses a unified visual-layout + fast-path pipeline (`--layout auto|always`): clean pure-digital bordered pages read `pypdfium2` word boxes with `0 ms` ML overhead, while scans, images, hybrid pages, and borderless/booktabs tables run lightweight ONNX document orientation (0°/90°/180°/270° before deskew) and visual page-element layout detection to isolate table ROIs, veto charts/photos/2-column prose/flowcharts, attach external captions, and run whole-table ROI RapidOCR with auto-deskew and `3200 px` photo downscaling.
- Pre-warm both base layout/orientation ONNX models (`pdf2csv-tables layout install`) and OCR language packs (`pdf2csv-tables languages install ...`) for 100% offline runs (`PDF2CSV_OFFLINE=1`).
- Merges multi-page tables with matching headers or headerless continuations into one CSV per schema, preserving page order across parallel CPU workers.
- Streams pages lazily (`<= 1` rendered page in RAM with `workers=1`, `<= N` in flight with `workers=N`).
- Supports configurable delimiters (`,`, `;`, `\t`, `|`), European number normalization (`1.234,56` → `1234.56`), UTF-8 BOM, CWE-1236 formula escaping, per-cell OCR confidence tracking, and `--strict` verification (exit code `3`).
- Covers 51 OCR languages across 15 RapidOCR script models plus built-in Hebrew (`he`), with local-only `--lang auto` detection, custom ONNX models, and CPU / CUDA / ROCm execution.
- MIT-licensed source code with Apache-2.0 pre-trained model notices in [`THIRD_PARTY_NOTICES.md`](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/THIRD_PARTY_NOTICES.md).

A browser frontend built on this package is at [tablecsv.com](https://tablecsv.com).

Next: [CLI Usage](cli.md), [Python API](api.md), and [Languages & GPU](languages-gpu.md).
