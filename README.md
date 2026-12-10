# pdf-to-csv-table-extractor

[![PyPI](https://img.shields.io/pypi/v/pdf-to-csv-table-extractor)](https://pypi.org/project/pdf-to-csv-table-extractor/)
[![Python](https://img.shields.io/pypi/pyversions/pdf-to-csv-table-extractor)](https://pypi.org/project/pdf-to-csv-table-extractor/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/LICENSE)
[![CI](https://github.com/vitali84/pdf-to-csv-table-extactor/actions/workflows/ci.yml/badge.svg)](https://github.com/vitali84/pdf-to-csv-table-extactor/actions/workflows/ci.yml)

Local Python library and CLI for extracting tables from digital PDFs, scanned PDFs, and images into CSV, JSON, Markdown, or DataFrames. No Java, Ghostscript, Poppler, or Tesseract required.

Digital pages read word boxes directly from the PDF text layer via `pypdfium2` with `0 ms` ONNX overhead on clean bordered tables. Scanned pages, images, borderless/booktabs tables, Bates-stamped hybrid PDFs, and broken font maps run fast ONNX document orientation (`PP-LCNet_x1_0_doc_ori`) and visual page-element layout detection (`docling-layout-egret-medium`) paired with OpenCV grids and whole-table ROI RapidOCR (ONNX Runtime). Matching tables across pages merge into one CSV (whether headers repeat or not); unrelated tables stay in separate files.

A free browser frontend built on this package runs at [tablecsv.com](https://tablecsv.com), with technical notes on the implementation at [tablecsv.com/blog](https://tablecsv.com/blog).

## Install

Requires Python 3.11–3.14 on Linux, macOS, or Windows.

```bash
pip install pdf-to-csv-table-extractor

# Optional: needed for Arabic, Persian, or Urdu OCR (installs python-bidi; not needed for Hebrew)
pip install "pdf-to-csv-table-extractor[rtl]"

# Or run once without installing
uvx --from pdf-to-csv-table-extractor pdf2csv-tables extract document.pdf -o output/
```

<details>
<summary>Install from a git clone</summary>

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extactor.git
cd pdf-to-csv-table-extactor
uv sync   # or: pip install .
```

</details>

## Quick Start

```bash
# Digital PDF, scanned PDF, image, or folder of images
pdf2csv-tables extract report.pdf -o output/

# European Excel CSV (semicolon delimiter, dot-decimal normalization, UTF-8 BOM)
pdf2csv-tables extract rechnung.pdf --delimiter ";" --normalize-numbers european --utf8-bom -o output/
```

```python
from pdf_table_extractor import extract_tables

result = extract_tables("report.pdf")
for table in result:
    print(table.slug, table.headers, f"rows={len(table)}", f"pages={table.page_numbers}")
    table.to_csv(f"output/{table.slug}.csv")
    records = table.to_records()  # list[dict[str, str]]
    markdown = table.to_markdown()  # GFM table
```

Once the layout and OCR models you need are cached (or pre-installed with `pdf2csv-tables layout install` and `pdf2csv-tables languages install`), extraction runs offline with no network access (`PDF2CSV_OFFLINE=1`).

## Pipeline Overview

```text
  Input: PDF / Image(s) / Folder / PIL.Image / bytes
                   │
                   ▼
   1. Streaming loader (pypdfium2 raster + native text boxes, or PIL w/ EXIF & 3200px cap)
                   │
                   ▼   [Bounded in-flight window via --workers / -j / PDF2CSV_WORKERS]
   2. Fast path vs. Visual Layout & Orientation Gate (--layout auto|always)
          │
          ├─► Clean pure-digital bordered page (--layout auto): 0 ms ONNX overhead
          │     └─► OpenCV bordered grid + native PDFium word boxes
          │
          ├─► Blank scanned page: immediate exit (0 ms ONNX / OCR)
          │
          └─► Scans / images / hybrid / borderless / --layout always:
                ├─► 2a. PP-LCNet_x1_0_doc_ori (0°/90°/180°/270° before deskew on scans &
                │       unpopulated hybrid pages; OCR orientation fallback if conf < 0.70)
                └─► 2b. docling-layout-egret-medium (ONNX: table, picture, caption, prose ROIs)
                          │
                          ▼
   3. ROI-scoped table division (bordered grids, booktabs/borderless ROI grid, picture veto)
          │
          ├─► Native PDF tokens inside ROI (0 ms OCR)
          └─► Whole-table ROI RapidOCR (selective Det + Rec; CPU / CUDA / ROCm)
                   │
                   ▼   [Reassembled in page order before merging]
   4. Schema & merge engine (caption titles, header match, headerless continuations,
                             banner strip, stacked header flatten)
                   │
                   ▼
   5. Per-schema CSVs / Python objects + <stem>_manifest.json + optional debug overlays
```

Summary of defaults:
- `--layout auto` (default) skips visual ONNX models (`0 ms` overhead) on clean pure-digital bordered PDF pages and runs `PP-LCNet_x1_0_doc_ori` + `docling-layout-egret-medium` (ONNX Runtime, GPU-accelerated when available) on scans, images, hybrid pages, and ambiguous/borderless digital pages to isolate table ROIs, veto embedded charts/pictures/2-column prose/flowcharts, and link external captions. Use `--layout always` (`PDF2CSV_LAYOUT=always`) to run layout detection on every non-blank page.
- `--text-source auto` decides per page: digital pages read `pypdfium2` word boxes; image-only scans, pasted raster tables on Bates-stamped pages, and broken `/ToUnicode` font maps fall back to RapidOCR.
- `open_input_pages()` streams pages lazily (`<= 1` rendered page in RAM with `workers=1`, `<= N` in flight with `workers=N`), reassembling parallel workers in page order before schema merging.
- Built-in OCR packs cover 51 languages across 15 RapidOCR script models plus a built-in Hebrew (`he`) SVTRv2 model, including 4 RTL scripts (`ar`, `fa`, `ur`, `he`). `--lang auto` checks `PP-OCRv6` first and probes only locally installed packs when confidence drops.
- CSV export supports configurable delimiters (`,`, `;`, `tab`, `|`), opt-in European number normalization, UTF-8 BOM, CWE-1236 formula escaping, per-cell OCR confidence tracking, and `--strict` verification (exit code `3`).

## Comparison

| Capability | `pdf-to-csv-table-extractor` | Camelot | Tabula-py | pdfplumber | Docling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No external OS binaries (Java / Ghostscript / Tesseract / Poppler) | Yes | No (Ghostscript) | No (JVM) | Yes | Yes |
| Digital PDFs (native text layer) | Yes | Yes | Yes | Yes | Yes |
| Scanned PDFs, rotated/tilted scans & image folders | Yes | No | No | No | Yes |
| Stamped / hybrid scans (vector text + raster scan) | Yes | No | No | No | Yes |
| Automatic multi-page schema merging | Yes | Manual | Manual | Manual | Manual |
| Hardware support | CPU / CUDA / ROCm | CPU | CPU | CPU | CPU / GPU |
| Outputs | CSV, ZIP, JSON, Markdown, DataFrame, Polars | CSV, JSON, Excel, HTML, DataFrame | CSV, JSON, DataFrame | Lists / dicts | Markdown, JSON, HTML, DataFrame, DocTags |

When another tool is a better fit:
- Use `pdfplumber` if you only process digital PDFs and want low-level access to raw character/line coordinates.
- Use `Docling` if you need full-document conversion (headings, body paragraphs, figures, equations) rather than table extraction.
- Keep `Camelot` or `Tabula-py` if you already have working digital-only pipelines tuned around them.

Detailed comparison and benchmarks: [tablecsv.com/compare](https://tablecsv.com/compare).

## Examples

Sample PDFs under `samples/` live in the [GitHub repo](https://github.com/vitali84/pdf-to-csv-table-extactor/tree/master/samples) and are excluded from the PyPI wheel to keep package size small.

### 1. Basic PDF extraction

```bash
pdf2csv-tables extract samples/warn_report.pdf --pages 1 -o output/ --debug-dir debug_out/
```

Skips the agency logo, title block, and footer, extracts the 7-column header and all 36 rows on page 1, and writes a schema-named CSV plus `warn_report_manifest.json`:

| Notice Date | Effective | Received | Company | City | No. Of | Layoff/Closure |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 06/22/2015 | 03/25/2016 | 07/01/2015 | Maxim Integrated Product | San Jose | 150 | Closure Permanent |
| 06/30/2015 | 08/29/2015 | 07/01/2015 | McGraw-Hill Education | Monterey | 137 | Layoff Unknown at this time |
| 06/30/2015 | 08/30/2015 | 07/01/2015 | Long Beach Memorial Medical Center | Long Beach | 90 | Layoff Permanent |
| 07/01/2015 | 09/02/2015 | 07/01/2015 | Leidos | El Segundo | 72 | Layoff Permanent |
| 07/01/2015 | 09/30/2016 | 07/01/2015 | Bosch Healthcare Systems, Inc. | Palo Alto | 55 | Closure Permanent |

<sub>First 5 of 36 rows from <code>samples/warn_report.pdf</code> (page 1). Drop <code>--pages 1</code> to extract and merge all 16 pages (643 rows) via the native PDF text layer.</sub>

<details>
<summary>Output files &amp; raw CSV excerpt</summary>

```text
output/
├── warn_report_table_01_notice_date_effective_received.csv   # 36 rows x 7 columns
└── warn_report_manifest.json
```

```csv
Notice Date,Effective,Received,Company,City,No. Of,Layoff/Closure
06/22/2015,03/25/2016,07/01/2015,Maxim Integrated Product,San Jose,150,Closure Permanent
06/30/2015,08/29/2015,07/01/2015,McGraw-Hill Education,Monterey,137,Layoff Unknown at this time
06/30/2015,08/30/2015,07/01/2015,Long Beach Memorial Medical Center,Long Beach,90,Layoff Permanent
07/01/2015,09/02/2015,07/01/2015,Leidos,El Segundo,72,Layoff Permanent
07/01/2015,09/30/2016,07/01/2015,"Bosch Healthcare Systems, Inc.",Palo Alto,55,Closure Permanent
```

</details>

<p align="center">
  <img src="https://raw.githubusercontent.com/vitali84/pdf-to-csv-table-extactor/master/images/example_quickstart.jpg" alt="Detected table overlay on California EDD WARN Report" width="680" />
  <br />
  <sub><em>Debug overlay (<code>--debug-dir</code>): amber marks the detected header row; blue outlines each cell.</em></sub>
</p>

### 2. Images, image lists & scan folders

```bash
# Single image (.png, .jpg, .jpeg, .webp, .tif, .tiff, .bmp)
pdf2csv-tables extract scan_page1.png -o output/

# Folder of scans (naturally sorted: page_1.png, page_2.png, ..., page_10.png -> merged CSVs)
pdf2csv-tables extract ./monthly_scans/ -o output/ --zip

# Multiple image files treated as pages of one document
pdf2csv-tables extract page_1.png page_2.png page_3.png -o output/

# Or treat each image as an independent document
pdf2csv-tables extract invoice_a.png invoice_b.png --separate-images -o output/
```

### 3. Multiple tables on one page

```bash
pdf2csv-tables extract samples/multiple_tables.pdf -o output/ --debug-dir debug_out/
```

Prose between tables is ignored and each table writes to its own CSV (`G1` blue 4-column table, `G2` green 3-column table):

```text
output/
├── multiple_tables_table_01_4cols.csv   # 7 rows x 4 columns
├── multiple_tables_table_02_3cols.csv   # 3 rows x 3 columns
└── multiple_tables_manifest.json
```

<p align="center">
  <img src="https://raw.githubusercontent.com/vitali84/pdf-to-csv-table-extactor/master/images/multi_table_overlay.png" alt="Multi-table debug overlay" width="680" />
  <br />
  <sub><em>Two separate tables on one page (<code>G1</code> blue 4-column, <code>G2</code> green 3-column) with prose ignored.</em></sub>
</p>

### 4. Tilted scan with stacked headers

```bash
pdf2csv-tables extract samples/foo_scanned.pdf \
  --pdf-mode embedded \
  --deskew \
  -o output/ \
  --debug-dir debug_out/
```

On [samples/foo_scanned.pdf](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/samples/foo_scanned.pdf) (a JPEG scan tilted ~1.8°), the extractor deskews the image (`-1.74°`), skips headings and bullet prose, flattens the merged `Percent Fuel Savings` header span, and writes `output/foo_scanned_table_01_cycle_name_ki_1_km_distance_mi.csv`:

```csv
Cycle Name,KI (1/km),Distance (mi),Percent Fuel Savings - Improved Speed,Percent Fuel Savings - Decreased Accel,Percent Fuel Savings - Eliminate Stops,Percent Fuel Savings - Decreased Idle
2012_2,3.30,1.3,5.9%,9.5%,29.2%,17.4%
2145_1,0.68,11.2,2.4%,0.1%,9.5%,2.7%
4234_1,0.59,58.7,8.5%,1.3%,8.5%,3.3%
2032_2,0.17,57.8,21.7%,0.3%,2.7%,1.2%
4171_1,0.07,173.9,58.1%,1.6%,2.1%,0.5%
```

<p align="center">
  <img src="https://raw.githubusercontent.com/vitali84/pdf-to-csv-table-extactor/master/images/scanned_deskew_overlay.jpg" alt="Scanned page auto-deskew debug overlay" width="680" />
  <br />
  <sub><em>Tilted JPEG scan auto-deskewed (<code>-1.74°</code>) with stacked <code>Percent Fuel Savings</code> spanning header flattened.</em></sub>
</p>

### 5. Multi-page documents & CLI options

```bash
# Schema-grouped multi-page merge with ZIP bundle and UTF-8 BOM
pdf2csv-tables extract quarterly_report.pdf -o output/ --merge schema --zip --utf8-bom

# Force RapidOCR across 4 CPU workers (useful on broken /ToUnicode fonts)
pdf2csv-tables extract samples/warn_report.pdf --pages 1-3 --no-borderless --text-source ocr -j 4 -o output/

# Native PDF text only (never runs OCR)
pdf2csv-tables extract samples/background_checks.pdf --no-borderless --text-source native -o output/

# Exit code 3 if OCR drops bordered rows or fails quality thresholds
pdf2csv-tables extract scanned_ledger.pdf --lang auto --strict -o output/
```

Common flags:
- `-m, --merge schema|none|all` (default `schema`): group matching tables into one CSV per schema, keep each table separate, or concatenate all tables.
- `--deduplicate-headers` (default) / `--keep-repeated-headers`: strip or keep repeated headers on later pages.
- `--text-source auto|ocr|native` (default `auto`): native PDF text with OCR fallback, forced OCR, or native only.
- `--layout auto|always` or `PDF2CSV_LAYOUT=auto|always` (default `auto`): skip visual ONNX layout on clean pure-digital bordered pages (`auto`) or run on all non-blank pages (`always`).
- `--workers / -j <N>` or `PDF2CSV_WORKERS=<N>` (default `0` = auto): parallel CPU workers (`0` caps at 4 for native PDFs and CPU OCR; `1` keeps at most 1 page in RAM; GPU stays at 1 worker).
- `--auto-rotate / --no-auto-rotate` (default on): detect and correct 90°/180°/270° rotated scans before deskew via `PP-LCNet_x1_0_doc_ori` (~1 ms, with OCR orientation fallback when confidence `< 0.70`, e.g. RTL scripts).
- `--max-image-dim <PX>` (default `3200`, `0` to disable): downscale oversized raw raster images.
- `--delimiter ","|";"|tab|"|"` (default `","`): CSV field delimiter.
- `--normalize-numbers none|european` (default `none`): leave text verbatim or normalize European numbers (`1.234,56`, `-45,00 €`) to dot-decimal (`1234.56`, `-45.00 €`) in CSV exports.
- `--sanitize-formulas none|non_numeric|strict` (default `none`): CWE-1236 formula escaping (`non_numeric` keeps signed global numbers/currencies unprefixed).
- `--strict` (default off): exit with code `3` if bordered-grid OCR drops empty rows, cell fill or mean confidence falls below threshold, or 0 tables are found on a non-empty document.
- `--min-confidence <0-100>` (default `40`), `--implicit-rows / --no-implicit-rows` (default on), `--borderless / --no-borderless` (default on).

See [CLI Usage](https://pdf-to-csv-table-extactor.readthedocs.io/en/latest/cli/) for the full flag and exit-code reference.

### 6. OCR languages, layout models & offline cache

OCR defaults to English (`en`). Layout models (`pp_lcnet_doc_ori.onnx`, ~6.8 MB; `docling_layout_egret_medium.onnx`, ~40.4 MB `reduce_range` Conv-INT8 auto-selected on CPU; and `docling_layout_egret_medium_fp32.onnx`, ~78.5 MB FP32 auto-selected on CUDA/ROCm/MIGraphX GPU providers) and built-in OCR packs download on first use from pinned HTTPS releases with SHA-256 verification, or can be pre-installed for offline runs and `--lang auto`:

```bash
pdf2csv-tables layout                              # show layout & orientation ONNX cache status
pdf2csv-tables layout install                      # pre-download & SHA-256 verify layout models (auto: CPU INT8, + GPU FP32 if GPU EP installed)
pdf2csv-tables layout install --variant all        # pre-download both CPU INT8 and GPU FP32 variants
pdf2csv-tables layout remove                       # clear cached layout ONNX models
pdf2csv-tables languages                           # list built-in, cached, custom & plugin packs
pdf2csv-tables languages install de ru he ar ja    # pre-download for offline use / --lang auto
pdf2csv-tables extract invoice_scan.pdf --lang auto
pdf2csv-tables extract hebrew_invoice.pdf --lang he

# Register a custom RapidOCR / PaddleOCR ONNX model + character dict
pdf2csv-tables languages add hy \
  --model ./armenian_rec.onnx \
  --dict ./armenian_keys.txt \
  --name "Armenian" \
  --aliases hye,armenian

# Or install a portable folder / .zip pack (language.json + model + dict)
pdf2csv-tables languages install ./armenian_pack.zip
pdf2csv-tables languages remove hy
```

Notes:
- Language packs cache under `~/.local/share/pdf-to-csv-table-extractor/languages` and layout models under `<lang_dir>/layout/` (`--lang-dir` or `PDF2CSV_LANG_DIR` overrides the base directory).
- Offline & model override env vars: `PDF2CSV_OFFLINE=1` forbids automatic downloads of uncached layout/orientation models (raising an actionable error pointing to `pdf2csv-tables layout install`), `PDF2CSV_LAYOUT_MODEL` points to a custom `docling_layout_egret_medium.onnx`, and `PDF2CSV_ORI_MODEL` points to a custom `pp_lcnet_doc_ori.onnx`.
- `--lang auto` runs `PP-OCRv6` first (English, Latin, Chinese, Japanese) and probes only models already installed locally when confidence is low. On multi-page scans starting with cover or numeric-only pages, locking waits for the first text-bearing table page.
- Arabic, Persian, and Urdu (`ar`, `fa`, `ur`) require `pip install "pdf-to-csv-table-extractor[rtl]"` (for `python-bidi`). Hebrew (`he`, using the Apache-2.0 [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) SVTRv2 INT8 CTC model) outputs logical Unicode directly without `[rtl]`.
- Third-party packages can expose packs via the `pdf_table_extractor.languages` entry-point group in `pyproject.toml`.

### 7. Python API

`extract_tables` (alias `extract_pdf_tables`) accepts a file path, image path, directory, list of inputs, `PIL.Image`, or raw `bytes`:

```python
from pathlib import Path
from pdf_table_extractor import ExtractionConfig, extract_tables

result = extract_tables("samples/foo.pdf")
print(len(result), f"native={result.native_text_pages}p, ocr={result.ocr_pages}p")

for table in result:
    records = table.to_records()  # list[dict[str, str]]
    columns = table.to_columns()  # dict[str, list[str]]
    rows = table.to_rows()  # list[list[str]]
    csv_str = table.to_csv_string()
    md = table.to_markdown()  # GFM table
    js = table.to_json()
    # Optional DataFrames (lazy import when pandas / polars is installed):
    # df = table.to_dataframe()
    # pl_df = table.to_polars()

# Export to multi-sheet Excel (.xlsx) via pandas + openpyxl.
# Note: to_dataframe() holds string columns; cast numeric/date columns with
# pd.to_numeric() / pd.to_datetime() if you need typed Excel cells.
# import pandas as pd
# with pd.ExcelWriter("output/all_tables.xlsx") as writer:
#     for table in result:
#         table.to_dataframe().to_excel(writer, sheet_name=f"Table_{table.group_id}", index=False)

cfg = ExtractionConfig(
    pdf_mode="embedded",
    text_source="auto",
    layout="auto",
    workers=0,
    pages="1-5",
    ocr_lang="auto",
    ocr_lang_hint="he",
    auto_rotate=True,
    merge="schema",
    deduplicate_headers=True,
    csv_delimiter=";",
    normalize_numbers="european",
    strict_verification=False,
    device="auto",
    debug_dir=Path("debug_out"),
)
res = extract_tables("./scanned_folder/", cfg)
print("Detected OCR language:", res.detected_ocr_lang)
print("Auto-rotated pages:", res.rotated_pages)
print("Layout-evaluated pages:", res.layout_pages)
print("Quality metrics:", res.to_dict()["quality"])
res.export_csvs("output/", write_manifest=True, utf8_bom=True)
res.export_zip("output/all_tables.zip")
```

See [Python API](https://pdf-to-csv-table-extactor.readthedocs.io/en/latest/api/) for `LayoutMode`, `LayoutVariant`, `install_layout_models`, `get_layout_status`, `remove_layout_models`, `VerificationError`, `normalize_european_number`, `probe_hardware`, `LanguagePack`, and resource limits.

## GPU Acceleration (CUDA & ROCm)

Digital PDFs finish in milliseconds on CPU. GPU acceleration matters for scanned PDFs, image folders, and `--text-source ocr`, where RapidOCR accounts for 85%–97% of runtime. `--device auto` picks an available GPU and falls back to CPU otherwise (or inspect programmatically via `probe_hardware()`). `PP-LCNet_x1_0_doc_ori` always runs on CPU (~1 ms), while `docling-layout-egret-medium` runs on `CUDAExecutionProvider` (NVIDIA CUDA), `MIGraphXExecutionProvider` (AMD MIGraphX if installed), or `CPUExecutionProvider` (on CPU and AMD ROCm PyTorch HIP setups, where RapidOCR runs on ROCm GPU).

Check detected providers:

```bash
pdf2csv-tables doctor
```

**NVIDIA CUDA** (`onnxruntime` and `onnxruntime-gpu` share a namespace, so uninstall the CPU wheel first):

```bash
pip install pdf-to-csv-table-extractor
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu>=1.18.0"
```

**AMD ROCm (Linux)** (add your user to the `render` and `video` groups):

```bash
# Option A: RapidOCR PyTorch HIP engine (match your ROCm version)
pip install torch --index-url https://download.pytorch.org/whl/rocm7.1

# Option B: ONNX Runtime MIGraphX (requires matching host MIGraphX)
pip uninstall -y onnxruntime && pip install onnxruntime-migraphx
```

First run on a new AMD GPU spends ~15–20 s compiling MIOpen kernels into `~/.config/miopen/`; later runs reuse the cache.

```bash
pdf2csv-tables extract samples/warn_report.pdf --device cuda -o output/
pdf2csv-tables extract samples/warn_report.pdf --device rocm -o output/
pdf2csv-tables extract samples/warn_report.pdf --device cuda --gpu-id 1 --strict-device -o output/
pdf2csv-tables extract samples/warn_report.pdf --device cpu -j 4 -o output/
```

## Docker

Multi-target [Dockerfile](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/Dockerfile) provides `cpu`, `cuda`, and `rocm` targets and pre-warms both language models (`PREWARM_LANGS=en`) and visual layout/orientation ONNX models (`PREWARM_LAYOUT=1`, pass `--build-arg PREWARM_LAYOUT=0` to skip) into `/opt/languages` for offline non-root execution:

```bash
docker build --target cpu -t pdf2csv-tables:cpu .
docker run --rm -v "$PWD:/data" pdf2csv-tables:cpu extract /data/samples/warn_report.pdf -o /data/out

# Or via Docker Compose profiles (files under ./data)
docker compose --profile cpu run --rm cpu extract /data/report.pdf -o /data/out
docker compose --profile cuda run --rm cuda extract /data/report.pdf -o /data/out --device cuda
docker compose --profile rocm run --rm rocm extract /data/report.pdf -o /data/out --device rocm
```

## Benchmarks

### Auto mode vs. forced CPU OCR

Measured on an `Intel Core Ultra 7 270K Plus` (24 cores), Python `3.14.4`, ONNX Runtime `1.32.0`, 250 DPI (`v1.1.0`, unified `doc_ori` + `egret-medium` Conv-INT8 `reduce_range=True` layout-gated pipeline):

| Sample | Pages | Rows | Default (`--text-source auto`) | CPU OCR (`--text-source ocr`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 10 | 0.02 s | 0.27 s | Digital PDF (`layout_pages=0`) |
| `foo.pdf` (prose + 7-col table) | 1 | 5 | 0.04 s | 0.25 s | Digital PDF (`layout_pages=0`) |
| `twotables_1.pdf` (2 tables + prose) | 1 | 5 | 0.03 s | 1.06 s | Digital PDF (`layout_pages=0`) |
| `background_checks.pdf` (dense 56×25) | 1 | 56 | 0.04 s | 2.89 s | Digital PDF (`layout_pages=0`) |
| `warn_report.pdf` (all 16 pages) | 16 | 643 | 0.27 s (59.4 p/s) | 14.35 s | Digital PDF (auto workers) |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 5 | 0.50 s | 0.48 s | Image-only scan (`doc_ori` + layout + ROI OCR) |

Scaling notes:
- `warn_report.pdf` (`--text-source auto`): `workers=1` **0.66 s** → `workers=0` (auto) **0.27 s** (59.4 pages/s, `layout_pages=0`).
- `warn_report.pdf` (`--text-source ocr`): `workers=1` **17.54 s** → `workers=0` (4 workers) **14.35 s**.
- 2-core cap (`taskset -c 0,1`): `foo_scanned.pdf` takes **1.61 s** default (**1.53 s** `--no-borderless`, faster than `v1.0.6`'s 1.79 s even with visual layout gating); 16-page `warn_report.pdf` (`--text-source auto -j 2`) finishes in **0.50 s** (31.9 pages/s).

### Pure OCR: CPU vs. GPU (`--text-source ocr`)

Run via `benchmarks/benchmark.py --text-source ocr` (single-worker stage breakdown) comparing `Intel Core Ultra 7 270K Plus` (ONNX Runtime `1.32.0`) against `AMD Radeon RX 9070 XT` (`gfx1201`, ROCm `7.1`, PyTorch `2.10.0+rocm7.1` HIP), 250 DPI, warm steady-state (6/6 golden accuracy verified on both):

| Sample | Pages | Rows (CPU / GPU) | CPU Total | GPU Total (RX 9070 XT) | Total Speedup | CPU OCR | GPU OCR | OCR Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `multiple_tables.pdf` | 1 | 10 / 10 | 0.27 s | 0.14 s | 1.86× | 208 ms | 101 ms | 2.05× |
| `foo_scanned.pdf` | 1 | 5 / 5 | 0.48 s | 0.26 s | 1.83× | 353 ms | 175 ms | 2.01× |
| `foo.pdf` | 1 | 5 / 5 | 0.25 s | 0.21 s | 1.20× | 151 ms | 116 ms | 1.30× |
| `twotables_1.pdf` | 1 | 5 / 5 | 1.06 s | 0.45 s | 2.35× | 958 ms | 372 ms | 2.57× |
| `background_checks.pdf` | 1 | 56 / 56 | 2.89 s | 1.44 s | 2.01× | 2,764 ms | 1,322 ms | 2.09× |
| `warn_report.pdf` | 16 | 643 / 643 | 17.54 s | 9.81 s | 1.79× | 15,474 ms | 7,824 ms | 1.98× |

Run locally:

```bash
uv run python benchmarks/benchmark.py --device cpu --text-source auto
uv run python benchmarks/benchmark.py --device cpu --text-source ocr --json bench_cpu.json
uv run --no-sync python benchmarks/benchmark.py --device auto --text-source ocr --json bench_gpu.json
```

## Development & Testing

```bash
uv sync --extra dev --extra rtl
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run mypy tests

# Static E2E OCR accuracy checks
uv run --extra rtl python scripts/validate_all_languages_e2e.py   # all 51 languages
uv run --extra rtl python scripts/validate_scenarios_e2e.py       # 16 scanned/digital/hybrid scenarios
```

## Author, License & Third-Party Credits

Vitali Mogilevsky — MIT License ([LICENSE](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/LICENSE)). For hosted API or custom layout inquiries, use [tablecsv.com/?topic=api#contact](https://tablecsv.com/?topic=api#contact).

Pre-trained ONNX model artifacts and runtime components are governed by their respective Apache-2.0 licenses; see [THIRD_PARTY_NOTICES.md](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/THIRD_PARTY_NOTICES.md) for full license text, SHA-256 digests, and modification notices:

- **Visual page element layout (`docling_layout_egret_medium.onnx`):** Conv-INT8 quantized ONNX export of IBM [`docling-project/docling-layout-egret-medium`](https://huggingface.co/docling-project/docling-layout-egret-medium) (Apache-2.0; Nikolaos Livathinos et al., *"Advanced Layout Analysis Models for Docling"*, [arXiv:2509.11720](https://arxiv.org/abs/2509.11720), 2025; Deep Search Team, *"Docling Technical Report"*, [arXiv:2408.09869](https://arxiv.org/abs/2408.09869), 2024), built on [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) (Apache-2.0).
- **Document orientation classifier (`pp_lcnet_doc_ori.onnx`):** Baidu [`PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx`](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx) (Apache-2.0, part of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)).
- **OCR models:** [RapidOCR](https://github.com/RapidAI/RapidOCR), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), and Hebrew SVTRv2 from [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) (Apache-2.0).
