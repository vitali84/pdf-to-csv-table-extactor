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

## Pipeline Overview

```mermaid
flowchart TD
    IN(["Input: PDF · Images · Folder · PIL · bytes"])
    LOAD["1. Streaming Loader<br/>pypdfium2 raster + native text · PIL (EXIF + 3200 px cap)"]
    GATE["2. Fast Path vs. Layout Gate (--layout auto | always)"]

    FAST["Pure-Digital Fast Path (0 ms ONNX)<br/>OpenCV bordered grid + PDFium word boxes"]
    BLANK["Blank Scan<br/>Immediate exit (0 ms)"]

    subgraph ML["Scans · Images · Hybrid · Borderless · --layout always"]
        direction LR
        ORI["2a. Orientation ONNX<br/>0° / 90° / 180° / 270°<br/>(OCR fallback if &lt; 0.70)"]
        LAY["2b. Visual Layout ONNX<br/>table · picture · caption · prose<br/>CPU INT8 / GPU FP32"]
        DIV["3. ROI Table Division<br/>bordered · booktabs · borderless<br/>+ picture / chart veto"]
        ORI --> LAY --> DIV
    end

    NAT["Native PDF Tokens<br/>inside ROI (0 ms OCR)"]
    OCR["Whole-Table ROI RapidOCR<br/>Selective Det + Rec (CPU / CUDA / ROCm)"]

    MERGE["4. Schema &amp; Merge Engine (page-ordered)<br/>caption titles · header match · continuations · stacked headers"]
    OUT(["5. Outputs<br/>Per-Schema CSVs · DataFrames · JSON · Markdown · Manifest · Debug Overlays"])

    IN --> LOAD
    LOAD -->|"Bounded window (--workers)"| GATE
    GATE -->|"Digital bordered"| FAST
    GATE -->|"Blank"| BLANK
    GATE -->|"Layout gated"| ML
    DIV -->|"Native text"| NAT
    DIV -->|"Raster / scan"| OCR
    FAST --> MERGE
    NAT --> MERGE
    OCR --> MERGE
    MERGE --> OUT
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

A standalone single-binary Rust library and CLI (zero Python or OpenCV runtime, lower peak RAM) is published on [GitHub](https://github.com/vitali84/pdf-to-csv-table-extractor-rust), [crates.io](https://crates.io/crates/pdf-to-csv-table-extractor), [docs.rs](https://docs.rs/pdf-to-csv-table-extractor), and the [Rust guide](https://vitali84.github.io/pdf-to-csv-table-extractor-rust/).

Next: [CLI Usage](cli.md), [Python API](api.md), and [Languages & GPU](languages-gpu.md).
