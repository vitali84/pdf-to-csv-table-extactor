# PDF & Image to CSV Table Extractor

**100% local, private, zero-config** table extraction powered by a **native OpenCV multi-table engine + PDFium native text fast path + RapidOCR** — extracts all tables from PDFs, single/multiple images, or folders of images and groups tables with matching schemas into separate CSVs or Pythonic data structures.

- **Zero external OS binaries:** no Tesseract or Poppler required (`pypdfium2` + `opencv-python-headless` + `rapidocr` via ONNX Runtime).
- **Fast native PDF text path (`--text-source auto`):** reads exact text coordinates from digital PDFs (~40×–80× faster, e.g. 16-page `warn_report.pdf` in 0.95 s) with automatic RapidOCR fallback on scans, images, stamped/hybrid scans, and garbled fonts.
- **Multi-core CPU & GPU acceleration:** configurable `--workers` / `-j`, plus NVIDIA CUDA (`onnxruntime-gpu`) and AMD ROCm (PyTorch ROCm HIP / MIGraphX).
- **Python 3.11–3.14** across Linux, macOS, and Windows (MIT License).
- **Hosted Web App:** Try it directly in your browser at **[TableCSV.com](https://tablecsv.com)** (in-memory processing, zero install required).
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
