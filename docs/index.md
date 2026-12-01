# PDF & Image to CSV Table Extractor

**100% local, private, zero-config** table extraction powered by a **native OpenCV multi-table engine + PDFium native text fast path + RapidOCR** — extracts all tables from PDFs, single/multiple images, or folders of images and groups tables with matching schemas into separate CSVs or Pythonic data structures.

- **Zero external OS binaries:** no Java, Ghostscript, Tesseract, or Poppler required (`pypdfium2` + `opencv-python-headless` + `rapidocr` via ONNX Runtime).
- **Fast native PDF text path (`--text-source auto`):** reads exact text coordinates from digital PDFs (~30×–70× faster, e.g. 16-page `warn_report.pdf` in 0.80 s) with automatic Adaptive Det + Selective Rec RapidOCR fallback on scans, images, stamped/hybrid scans, and garbled fonts.
- **Constant-RAM page-by-page streaming (`v1.0.3+`):** streams PDFs, multi-frame TIFFs, and image folders lazily (`<= 1` rendered page in RAM when `workers=1`, `<= N` pages in flight when `workers=N`).
- **50 built-in OCR languages (+ script aliases):** includes right-to-left Arabic, Persian, and Urdu (`[rtl]` extra) plus pluggable custom ONNX packs.
- **Multi-core CPU & GPU acceleration:** configurable `--workers` / `-j`, plus NVIDIA CUDA (`onnxruntime-gpu`) and AMD ROCm (PyTorch ROCm HIP / MIGraphX).
- **Python 3.11–3.14** across Linux, macOS, and Windows (MIT License).
- **Hosted Web App:** Try it directly in your browser at **[TableCSV.com](https://tablecsv.com)** (strictly in-memory RAM processing, up to 25 digital or scanned pages free with live progress, 12 UI languages).
- **Benchmarks & Guides:** See reproducible CPU/GPU benchmarks vs. Camelot, Tabula, pdfplumber, and Docling at **[TableCSV Benchmarks](https://tablecsv.com/compare)**, the **[50 OCR Languages Reference](https://tablecsv.com/languages)**, and **[Bank Statement](https://tablecsv.com/bank-statement-pdf-to-csv)** / **[Arabic RTL](https://tablecsv.com/arabic-pdf-to-csv)** guides.
- **Commercial API & Enterprise Support:** Need a managed REST API, custom layouts, or high-volume support? Reach out via the **[TableCSV Contact Form](https://tablecsv.com/?topic=api#contact)**.

## Installation

```bash
pip install pdf-to-csv-table-extractor
```

Or run one-off without installing via [`uv`](https://docs.astral.sh/uv/):

```bash
uvx --python 3.14 pdf-to-csv-table-extractor extract report.pdf -o output/
```

Optional right-to-left (Arabic, Persian, Urdu) text shaping extra:

```bash
pip install "pdf-to-csv-table-extractor[rtl]"
```

## Quick Start

### CLI

```bash
pdf2csv-tables extract report.pdf -o output/
```

### Python Library

```python
from pdf_table_extractor import extract_tables

result = extract_tables("report.pdf")
for table in result:
    print(table.slug, table.headers, len(table))
    records = table.to_records()
    table.to_csv(f"output/{table.slug}.csv")
```

See the [CLI Usage](cli.md), [Python API](api.md), and [Languages & GPU](languages-gpu.md) guides for full details.
