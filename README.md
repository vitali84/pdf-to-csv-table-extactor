# PDF & Image to CSV Table Extractor

[![PyPI version](https://img.shields.io/pypi/v/pdf-to-csv-table-extractor)](https://pypi.org/project/pdf-to-csv-table-extractor/)
[![Live Web App: tablecsv.com](https://img.shields.io/badge/Live_Web_App-tablecsv.com-4f46e5)](https://tablecsv.com)
[![Python versions](https://img.shields.io/pypi/pyversions/pdf-to-csv-table-extractor)](https://pypi.org/project/pdf-to-csv-table-extractor/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/LICENSE)
[![CI](https://github.com/vitali84/pdf-to-csv-table-extactor/actions/workflows/ci.yml/badge.svg)](https://github.com/vitali84/pdf-to-csv-table-extactor/actions/workflows/ci.yml)
[![PyPI Downloads](https://img.shields.io/pypi/dm/pdf-to-csv-table-extractor)](https://pypistats.org/packages/pdf-to-csv-table-extractor)
[![PyPkgScore](https://pypkgscore.com/badge/pdf-to-csv-table-extractor.svg)](https://pypkgscore.com/p/pdf-to-csv-table-extractor/)

**100% local, private, zero-config** table extraction powered by a **native OpenCV multi-table engine + PDFium native text fast path + RapidOCR** — extracts **all tables from PDFs, single/multiple images, or folders of images** and automatically groups tables with matching columns into **separate, schema-matched CSV files** or Pythonic data structures, with automatic native-text vs. OCR routing, multi-core CPU parallelism, pluggable/installable RapidOCR language packs, repeated-header & headerless-continuation merging, stacked header flattening, implicit sub-row splitting, headless visual debugging, and **CPU / NVIDIA CUDA / AMD ROCm** acceleration.

> **100% Local & Private:** Everything runs entirely on your own machine — no cloud services, no external API keys, no telemetry, and no documents ever leave your environment. Once language models are cached (or pre-installed via `pdf2csv-tables languages install`), extraction works completely **offline / air-gapped**.
>
> **Try it in your browser:** Want to test PDFs or scans without installing Python? Use the hosted web app at **[TableCSV.com](https://tablecsv.com)** (processed strictly in memory, powered by this library).
>
> **Commercial API, High-Volume & Enterprise Support:** Need managed REST API access, custom document layouts, or on-premise VPC support? Reach out via the **[TableCSV Contact Form](https://tablecsv.com/?topic=api#contact)**.

---

## Key Features

- **100% local & offline-ready engine (`OpenCV + RapidOCR`):** Runs completely on-device via ONNX Runtime (or local PyTorch GPU) — no cloud APIs, no API keys, no external OS binaries, and zero network calls during extraction once models are cached.
- **Unified PDF & image inputs (CLI and Python library):**
  - Accepts **PDFs** (`--pdf-mode render` default via `pypdfium2`, or `--pdf-mode embedded` raw scan extraction with automatic logo filtering & render fallback on hybrid PDFs),
  - **Single images** (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`, including multi-frame TIFFs and automatic EXIF orientation),
  - **Multiple images** or a **folder of images** (naturally sorted `page_1.png, page_2.png, ..., page_10.png` and processed seamlessly like pages of a multi-page PDF),
  - **In-memory inputs** in Python (`bytes` for PDFs or images, `PIL.Image.Image`, or sequences of images/paths).
- **Native OpenCV multi-table & borderless detector + fast native PDF text layer:**
  - Connected-component morphological grid & joint detector finds **all** bordered tables on every page while ignoring prose, diagrams, and decorative page frames.
  - **Automatic native PDF text-layer fast path (`--text-source auto`, default):** extracts exact word coordinates directly via `pypdfium2` on digital PDFs (**30×–70× faster**, **0.80 s** for 16-page `warn_report.pdf`, zero OCR typos) and automatically falls back to **RapidOCR** on image-only scans, raster images, or broken font maps. Override anytime with `--text-source ocr` or `--text-source native`.
  - Auto-deskews tilted scans (`--deskew`) while skipping redundant deskew on straight digital PDFs.
  - Splits tall unruled data bands (e.g., 5-row visual grouping blocks) into individual rows while preserving wrapped multi-line prose cells.
  - Detects horizontally merged cells from missing vertical dividers and extracts whitespace-aligned borderless tables (`--borderless`).
  - Paired with tuned **RapidOCR** (`onnxruntime` / PyTorch GPU) using **Adaptive Det + Selective Rec** (downscales normal-font pages into fixed GPU-friendly buckets for box detection, skips `Rec` completely on non-table prose, and recognizes only table cells cropped from the original full-resolution image) plus cgroup-aware multi-core CPU parallelism (`--workers` / `-j` / `PDF2CSV_WORKERS`).
- **Smart column detection, repeated headers & headerless continuations:**
  - Handles multi-page tables **with repeated headers on every page**, **without repeated headers** (headerless continuations), or **mixed** (headers repeated on some pages and omitted on others).
  - Deduplicates repeated single-row, 2-row stacked/spanning, and mid-table headers automatically (or keep them via `--keep-repeated-headers`).
  - Promotes full-width banner titles into `manifest.json` (`schema.title`) and flattens stacked 2-row spanning headers into clean column names.
  - Fuzzy-matches column headers across pages (Unicode-safe for Latin, Cyrillic, Hebrew, Arabic, CJK; absorbs OCR typos like `Descriptlon` ↔ `Description`).
  - Matches headerless continuations via column count, normalized/table-relative column spans (even on margin-shifted duplex scans), and column data-type profiles.
  - Keeps tables with different headers in **separate CSV files** — even when they share the same column count.
- **Pluggable & user-installable RapidOCR language packs (50 popular built-in languages + script aliases):**
  - Built-in support for **50 popular languages** across 15 RapidOCR script packs: English, Global Latin (`es`, `fr`, `de`, `pt`, `it`, `nl`, `pl`, `tr`, `vi`, `id`, `ms`, `tl`, `sw`, `uz`, `az`, `af`, `ro`, `hu`, `cs`, `sv`, `da`, `fi`, `no`, `ca`, `hr`, plus `latin` aliases for other Latin scripts), Cyrillic (`ru`, `uk`, `sr`, `bg`, `be`, plus `cyrillic` aliases), East Slavic, Right-to-Left Arabic script (`ar`, `fa`, `ur`), Chinese (`zh`, `zh_tw`), Japanese (`ja`), Korean (`ko`), Devanagari (`hi`, `mr`, `ne`, plus `devanagari` aliases), Thai (`th`), Greek (`el`), Tamil (`ta`), Telugu (`te`), and Kannada (`ka`).
  - Manage offline/cached models (`languages list`, `languages install`, `languages remove`), add custom ONNX recognition models + character dictionaries (`languages add`, `.zip`/folder packs), or plug in Python packages via `entry_points` (`pdf_table_extractor.languages`).
- **Hardware acceleration:** Automatic `--device auto|cpu|cuda|rocm` routing, `pdf2csv-tables doctor` diagnostics, and multi-target Docker images (`cpu`, `cuda`, `rocm`).

---

## How It Compares

| Capability | `pdf-to-csv-table-extractor` | Camelot | Tabula-py | pdfplumber | Docling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero external OS binaries** *(no Java / Ghostscript / Tesseract / Poppler)* | **Yes** | No *(Ghostscript)* | No *(Java JVM)* | **Yes** | **Yes** |
| **Digital PDFs (fast native text layer)** | **Yes** *(0.80 s / 16p)* | Yes | Yes | Yes | Yes |
| **Scanned PDFs, tilted scans & image folders** | **Yes** *(auto-deskew + RapidOCR)* | No | No | No | Yes *(heavier DL models)* |
| **Stamped / hybrid scans** *(vector text + tilted scan)* | **Yes** *(automatic fallback)* | No | No | No | Yes |
| **Multi-page schema-matched CSV merging** *(repeated + headerless)* | **Yes** *(automatic)* | Manual | Manual | Manual | Manual |
| **Lightweight install & CPU / CUDA / ROCm** | **Yes** *(ONNX Runtime / PyTorch)* | CPU | CPU | CPU | PyTorch / heavy |
| **Outputs** | CSV, ZIP, JSON, Markdown, DataFrame, Polars | CSV, JSON, DataFrame | CSV, JSON, DataFrame | Lists / dicts | Markdown, JSON, DocTags |

---

## Pipeline Overview

```text
  Input: PDF / Image(s) / Folder / bytes
                   │
                   ▼
   1. Streaming Document Loader (pypdfium2 raster + native text boxes / PIL, EXIF, lazy --pages)
                   │
                   ▼   [Bounded in-flight streaming window via --workers / -j / PDF2CSV_WORKERS]
   2. Preprocessing (auto-deskew on scans; skipped on straight digital PDFs)
                   │
                   ▼
   3. Native OpenCV Grid Detector (bordered grids, horizontal merges, sub-rows & borderless)
                   │
          ┌────────┴────────────────────────────┐
          ▼ (--text-source auto: digital PDF)   ▼ (scanned PDF / images / --text-source ocr)
   3a. Native PDF Text Layer             3b. Tuned RapidOCR (table-ROI crop on prose scans)
       (exact PDFium word boxes,             ◄── Pluggable Language Packs (ONNX / plugins)
        ~11 ms/page, zero OCR typos)         ◄── Accelerator (CPU / NVIDIA CUDA / AMD ROCm)
          └────────┬────────────────────────────┘
                   ▼
   4. Column & Schema Engine (repeated & headerless merging,
                              banner strip, stacked header flatten)
                   │
                   ▼
   5. Per-Schema CSVs / Pythonic API + manifest.json + debug overlays
```

---

## Installation

### From PyPI (recommended)

Requires **Python 3.11 – 3.14** (Linux, macOS, Windows).

```bash
# With pip (100% local, CPU-ready, zero external OS binaries)
pip install pdf-to-csv-table-extractor

# Optional Arabic / Persian / Urdu RTL support (installs python-bidi)
pip install "pdf-to-csv-table-extractor[rtl]"

# Or with uv
uv add pdf-to-csv-table-extractor

# Or run one-shot via uvx without creating a virtualenv
uvx --from pdf-to-csv-table-extractor pdf2csv-tables extract document.pdf -o output/

# Optional NVIDIA CUDA ONNX Runtime acceleration (swap CPU onnxruntime AFTER install)
pip install pdf-to-csv-table-extractor
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu>=1.18.0"
```

<details>
<summary>Install from a local git checkout</summary>

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extactor.git
cd pdf-to-csv-table-extactor
uv sync   # or: pip install .
```

</details>

---

## Examples

> *Note:* The example PDFs under `samples/` are available in the [GitHub repository](https://github.com/vitali84/pdf-to-csv-table-extactor/tree/master/samples) (excluded from the PyPI wheel to keep installs lean). Substitute any local PDF, image, or folder of images.

### Example 1 — Zero-Config PDF Extraction

```bash
pdf2csv-tables extract samples/warn_report.pdf --pages 1 -o output/ --debug-dir debug_out/
```

Ignores the agency logo, title block, and publication note, detects the 7-column header and all **36 data rows**, and writes a schema-named CSV alongside its manifest:

| Notice Date | Effective | Received | Company | City | No. Of | Layoff/Closure |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 06/22/2015 | 03/25/2016 | 07/01/2015 | Maxim Integrated Product | San Jose | 150 | Closure Permanent |
| 06/30/2015 | 08/29/2015 | 07/01/2015 | McGraw-Hill Education | Monterey | 137 | Layoff Unknown at this time |
| 06/30/2015 | 08/30/2015 | 07/01/2015 | Long Beach Memorial Medical Center | Long Beach | 90 | Layoff Permanent |
| 07/01/2015 | 09/02/2015 | 07/01/2015 | Leidos | El Segundo | 72 | Layoff Permanent |
| 07/01/2015 | 09/30/2016 | 07/01/2015 | Bosch Healthcare Systems, Inc. | Palo Alto | 55 | Closure Permanent |

<sub>Showing the first 5 of 36 extracted rows from <code>samples/warn_report.pdf</code> (page 1). Omit <code>--pages 1</code> to extract and merge all 16 pages (643 rows) in under 1 second via the automatic native PDF text fast path.</sub>

<details>
<summary>View output files &amp; raw CSV excerpt</summary>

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
  <sub><em>Headless debug overlay (<code>--debug-dir</code>): amber highlights the detected header row; blue outlines every extracted cell.</em></sub>
</p>

---

### Example 2 — Single Image, Multiple Images, or a Folder of Images

Images work the **exact same way** as PDFs — including auto-deskewing, multi-table detection, repeated-header deduplication, and headerless cross-page continuation merging:

```bash
# Single image (.png, .jpg, .jpeg, .webp, .tif, .tiff, .bmp)
pdf2csv-tables extract scan_page1.png -o output/

# Folder of images (sorted naturally: page_1.png, page_2.png, ..., page_10.png -> merged CSVs)
pdf2csv-tables extract ./monthly_scans/ -o output/ --zip

# Multiple image files merged as pages of one document
pdf2csv-tables extract page_1.png page_2.png page_3.png -o output/

# Or treat each image argument as an independent document
pdf2csv-tables extract invoice_a.png invoice_b.png --separate-images -o output/
```

---

### Example 3 — Multiple Tables & Prose on the Same Page

```bash
pdf2csv-tables extract samples/multiple_tables.pdf -o output/ --debug-dir debug_out/
```

Ignores the prose paragraph between the two tables and writes **two separate CSV files** (`G1` blue 4-column table and `G2` green 3-column table):

```text
output/
├── multiple_tables_table_01_4cols.csv   # 7 rows x 4 columns
├── multiple_tables_table_02_3cols.csv   # 3 rows x 3 columns
└── multiple_tables_manifest.json
```

<p align="center">
  <img src="https://raw.githubusercontent.com/vitali84/pdf-to-csv-table-extactor/master/images/multi_table_overlay.png" alt="Multi-table debug overlay" width="680" />
  <br />
  <sub><em>Two distinct tables on the same page (<code>G1</code> blue 4-column, <code>G2</code> green 3-column) with surrounding prose ignored.</em></sub>
</p>

---

### Example 4 — Tilted Image-Only Scan with Stacked Spanning Headers

```bash
pdf2csv-tables extract samples/foo_scanned.pdf \
  --pdf-mode embedded \
  --deskew \
  -o output/ \
  --debug-dir debug_out/
```

On [samples/foo_scanned.pdf](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/samples/foo_scanned.pdf) (zero PDF text layer, tilted ~1.8°, warm paper gradient, noise, and JPEG artifacts), the pipeline automatically deskews the page (`-1.74°`), ignores headings and numbered lists, detects the horizontally merged `Percent Fuel Savings` header span, and outputs `output/foo_scanned_table_01_cycle_name_ki_1_km_distance_mi.csv`:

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
  <sub><em>Tilted JPEG scan auto-deskewed (<code>-1.74°</code>) with stacked <code>Percent Fuel Savings</code> spanning header detected.</em></sub>
</p>

---

### Example 5 — Multi-Page Mixed Document (Repeated Headers, Headerless Continuations & Separate CSVs)

When a multi-page PDF (or folder of scanned images) mixes cover prose, multiple distinct tables per page, **repeated headers on some pages**, **no headers on continuation pages**, blank dividers, tilted scans, and borderless tables:

```bash
pdf2csv-tables extract quarterly_report.pdf -o output/ --merge schema --zip --utf8-bom
```

Tables with matching column schemas are automatically merged across pages into one CSV per schema (deduplicating repeated headers while keeping all continuation rows), while different tables stay in separate CSVs:

```text
output/
├── quarterly_report_table_01_date_merchant_category.csv   # Pages 2, 3 (continuation), 5 (dedup header)
├── quarterly_report_table_02_metric_value.csv             # Pages 2, 5 (dedup header)
├── quarterly_report_table_03_sku_product_qty.csv          # Page 3
├── quarterly_report_table_04_employee_department_ext.csv  # Page 6 (borderless)
├── quarterly_report_manifest.json
└── quarterly_report_tables.zip
```

Useful grouping flags:
- `--merge schema` *(default)* — group by column headers & continuations into separate CSVs
- `--merge none` — emit one CSV per individual table without cross-page merging
- `--merge all` — concatenate all detected tables into a single CSV
- `--deduplicate-headers` *(default)* / `--keep-repeated-headers` — control whether repeated header rows on subsequent pages are removed or kept

---

### Example 6 — Complex Real-World PDFs, Text-Source Routing & Multi-Core Parallelism

```bash
# Multi-page report with headerless continuations across all 16 pages -> 643 rows in <1s (auto native text + parallel workers)
pdf2csv-tables extract samples/warn_report.pdf --no-borderless -o output/

# Force RapidOCR even on digital PDFs (e.g. broken font encodings) with 4 parallel CPU workers
pdf2csv-tables extract samples/warn_report.pdf --pages 1-3 --no-borderless --text-source ocr -j 4 -o output/

# Strict native PDF text only (never invokes OCR; skips image-only pages)
pdf2csv-tables extract samples/background_checks.pdf --no-borderless --text-source native -o output/

# Two complex tables with banner title & wrapped paragraph cells -> banner promoted to schema.title
pdf2csv-tables extract samples/twotables_1.pdf -o output/
```

Key extraction & performance flags:
- `--text-source auto|ocr|native` *(default: `auto`)* — use fast native PDF text boxes on digital PDFs with automatic RapidOCR fallback on scans/images/garbled fonts; `ocr` forces RapidOCR on every page; `native` uses only the PDF text layer.
- `--workers / -j <N>` or `PDF2CSV_WORKERS=<N>` *(default: `0` = auto)* — parallel CPU page workers with bounded page-by-page streaming (`0` auto-scales up to 8 workers for native-text grids and up to 4 workers for CPU OCR; `1` streams strictly 1 rendered page at a time for minimal RAM; `N` keeps at most `N` rendered pages in flight while preserving exact page order; GPU OCR stays single-worker to avoid VRAM contention).
- `--min-confidence <0-100>` *(default: `40`)* — minimum OCR token confidence threshold.
- `--implicit-rows / --no-implicit-rows` *(default: enabled)* — split tall unruled visual bands into individual rows.
- `--fallback-render / --no-fallback-render` *(default: enabled)* — fall back to page rendering when `--pdf-mode embedded` encounters vector pages.

---

### Example 7 — Managing & Plugging In RapidOCR Languages

Defaults to English (`en`) with zero configuration. RapidOCR's built-in language models download on demand or can be explicitly pre-installed, removed, or extended with **custom ONNX recognition models + character dictionaries**:

```bash
# List built-in, cached/installed, custom, and plugin language packs
pdf2csv-tables languages

# Pre-download built-in RapidOCR models for offline / Docker use
pdf2csv-tables languages install de ru ja

# Use any built-in or installed language (or set PDF2CSV_LANG once)
pdf2csv-tables extract rechnung.pdf --lang de
export PDF2CSV_LANG=ru
pdf2csv-tables extract report.pdf

# Add a custom RapidOCR / PaddleOCR ONNX recognition model + character dict (e.g. Armenian or custom font)
pdf2csv-tables languages add hy \
  --model ./armenian_rec.onnx \
  --dict ./armenian_keys.txt \
  --name "Armenian" \
  --aliases hye,armenian

# Or install a portable folder / .zip language pack containing `language.json` + model + dict
pdf2csv-tables languages install ./armenian_pack.zip

# Remove a custom language pack or cached model
pdf2csv-tables languages remove hy
```

Store language packs in a custom directory via `--lang-dir /path/to/langs` or `export PDF2CSV_LANG_DIR=/path/to/langs` (defaults to `~/.local/share/pdf-to-csv-table-extractor/languages`). For right-to-left Arabic, Persian, or Urdu (`--lang ar|fa|ur`), install the optional RTL extra: `pip install "pdf-to-csv-table-extractor[rtl]"`.

Third-party Python packages can also register language packs automatically via standard entry points in their `pyproject.toml`:

```toml
[project.entry-points."pdf_table_extractor.languages"]
armenian = "my_armenian_pack:get_language_pack"
```

---

### Example 8 — Python Library API (PDFs, Images, Folders, Pythonic Formats & Custom Languages)

Use `extract_tables` (or `extract_pdf_tables`) directly from Python with **PDF paths, image paths, folders of images, lists of images, `PIL.Image.Image`, or raw `bytes`**, and consume results as native Python dicts/lists, JSON, Markdown, `pandas.DataFrame`, `polars.DataFrame`, or CSVs:

```python
from pathlib import Path
from pdf_table_extractor import (
    ExtractionConfig,
    LanguagePack,
    extract_tables,
    install_language,
    register_language,
)

# 1. Works identically on a PDF, single image, list of images, folder of images, PIL.Image, or bytes
result = extract_tables("samples/foo.pdf")
# result = extract_tables("scan_page1.png")
# result = extract_tables("./monthly_scans/")
# result = extract_tables(["page_1.png", "page_2.png", "page_3.png"])
# result = extract_tables(Path("samples/foo.pdf").read_bytes())

print(len(result))  # number of distinct logical tables
print(f"native={result.native_text_pages}p, ocr={result.ocr_pages}p")

for table in result:  # iterate directly over logical tables
    print(table.slug, table.headers, f"rows={len(table)}", f"pages={table.page_numbers}")

    # Native Python formats (zero extra dependencies)
    records = table.to_records()  # list[dict[str, str]]  (like csv.DictReader)
    columns = table.to_columns()  # dict[str, list[str]]  (column-oriented)
    rows = table.to_rows()  # list[list[str]]
    csv_str = table.to_csv_string()  # in-memory CSV string
    md = table.to_markdown()  # GitHub-Flavored Markdown (great for LLM/RAG)
    js = table.to_json()  # JSON array of row objects

    # Optional DataFrame conversions (lazy import if pandas / polars is installed)
    # df = table.to_dataframe()
    # pl_df = table.to_polars()

# Access by index, slice, or slug, or convert the entire document at once
first_table = result[0]
first_two = result[:2]
all_records = result.to_records()  # {slug: list[dict[str, str]]}
full_dict = result.to_dict()  # metadata + all tables & records
full_json = result.to_json()  # complete JSON string
all_md = result.to_markdown()  # all tables as Markdown sections

# 2. Pre-install a built-in RapidOCR language or register a custom ONNX language pack in Python
install_language("de")
register_language(
    LanguagePack(
        code="custom_font",
        name="Custom Font",
        model_path=Path("./custom_rec.onnx"),
        keys_path=Path("./custom_keys.txt"),
    )
)

# 3. Custom config + file export
cfg = ExtractionConfig(
    pdf_mode="embedded",  # extracts raw PDF scans, auto-falls back to render on vector pages
    text_source="auto",  # "auto" (native PDF text + OCR fallback) | "ocr" | "native"
    workers=0,  # 0 = auto multi-core CPU parallelism, 1 = sequential, N = explicit workers
    pages="1-5",
    ocr_lang="de",
    merge="schema",  # "schema" | "none" | "all"
    deduplicate_headers=True,
    device="auto",  # "auto" | "cpu" | "cuda" | "rocm"
    debug_dir=Path("debug_out"),
)
res = extract_tables("./scanned_folder/", cfg)
res.export_csvs("output/", write_manifest=True, utf8_bom=True)
res.export_zip("output/all_tables.zip")
```

---

## GPU Acceleration (NVIDIA CUDA & AMD ROCm)

Digital PDFs with embedded text extract in milliseconds on CPU via the native text fast path. For **scanned PDFs, image folders, and `--text-source ocr` workloads**, RapidOCR accounts for **85%–97%** of runtime — running on a GPU delivers **3×–6.6× faster** single-stream throughput (while multi-core CPUs also accelerate multi-page scans via `--workers`). By default, `--device auto` automatically uses an available GPU and falls back cleanly to CPU when none is installed.

### 1. Check Your GPU Readiness

```bash
pdf2csv-tables doctor
```

Look for `Recommended --device: cuda` (NVIDIA) or `Recommended --device: rocm` (AMD) in the output.

### 2. Install the GPU Runtime

#### NVIDIA CUDA

`onnxruntime` (CPU) and `onnxruntime-gpu` share the same Python package namespace and must not be co-installed. Install the package first, then swap `onnxruntime` for `onnxruntime-gpu`:

```bash
# With pip
pip install pdf-to-csv-table-extractor
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu>=1.18.0"

# Or with uv (inside a uv-managed repo venv, run with `uv run --no-sync` afterwards)
uv pip uninstall onnxruntime
uv pip install "onnxruntime-gpu>=1.18.0"
```

#### AMD ROCm (Linux)

Make sure your user belongs to the `render` and `video` groups (`sudo usermod -aG render,video "$USER"` and re-login) so `/dev/kfd` and `/dev/dri` are accessible. Two runtimes are supported:

```bash
# Option A (Recommended — self-contained wheel; activates RapidOCR's PyTorch HIP engine)
# Replace rocm7.1 with your installed ROCm series (e.g. rocm6.2, rocm6.4, rocm7.1):
pip install torch --index-url https://download.pytorch.org/whl/rocm7.1
# Or with uv:
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.1

# Option B (ONNX Runtime MIGraphX — requires host MIGraphX matching your ROCm release)
pip uninstall -y onnxruntime
pip install onnxruntime-migraphx
```

> **Note for AMD ROCm (MIOpen warmup):** On the very first run on a fresh AMD GPU, MIOpen compiles and caches convolution kernels on disk (`~/.config/miopen/`), which takes ~15–20 s once per new image shape. Every subsequent run reuses the cache at full GPU speed.

### 3. Run on GPU (CLI & Python Library)

#### CLI

```bash
# Auto-detect GPU (default)
pdf2csv-tables extract samples/warn_report.pdf -o output/

# Explicitly target NVIDIA CUDA or AMD ROCm
pdf2csv-tables extract samples/warn_report.pdf --device cuda -o output/
pdf2csv-tables extract samples/warn_report.pdf --device rocm -o output/

# Multi-GPU selection + fail fast if GPU is unavailable (recommended in CI / production)
pdf2csv-tables extract samples/warn_report.pdf --device cuda --gpu-id 1 --strict-device -o output/

# Force CPU even when a GPU is installed (optionally tune multi-core workers via -j / --workers / PDF2CSV_WORKERS)
pdf2csv-tables extract samples/warn_report.pdf --device cpu -j 4 -o output/

# Control text strategy: auto (default: native PDF text + OCR fallback), ocr (always OCR), or native
pdf2csv-tables extract samples/warn_report.pdf --text-source ocr --workers 4 -o output/
```

*(If you installed GPU wheels manually into a `uv` environment with `uv pip install`, invoke the CLI via `uv run --no-sync pdf2csv-tables ...` so `uv` does not re-sync back to CPU-only packages from `uv.lock`.)*

#### Python Library

```python
from pdf_table_extractor import ExtractionConfig, extract_tables, probe_hardware

hw = probe_hardware()
print("Recommended device:", hw.recommended_device)  # "cuda" | "rocm" | "cpu"

result = extract_tables(
    "samples/warn_report.pdf",
    ExtractionConfig(
        device="auto",  # "auto" | "cpu" | "cuda" | "rocm"
        gpu_id=0,  # GPU index on multi-GPU machines
        strict_device=True,  # raise RuntimeError instead of silently falling back to CPU
        text_source="auto",  # "auto" (native PDF text + OCR fallback) | "ocr" | "native"
        workers=0,  # 0 = auto multi-core CPU parallelism, 1 = sequential, N = explicit workers
    ),
)
print(f"Ran on: {result.resolved_device} ({result.execution_provider})")
```

---

## Docker (CPU, CUDA & ROCm)

The multi-target [Dockerfile](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/Dockerfile) builds ready-to-run CLI images for `cpu` *(default)*, `cuda`, and `rocm` — no local GPU Python setup required:

```bash
# Build CPU image and run one-shot extraction on PDFs or image folders
docker build --target cpu -t pdf2csv-tables:cpu .
docker run --rm -v "$PWD:/data" pdf2csv-tables:cpu extract /data/samples/warn_report.pdf -o /data/out

# Or run via Docker Compose profiles (place PDFs or images under ./data)
docker compose --profile cpu run --rm cpu extract /data/report.pdf -o /data/out
docker compose --profile cuda run --rm cuda extract /data/report.pdf -o /data/out --device cuda
docker compose --profile rocm run --rm rocm extract /data/report.pdf -o /data/out --device rocm
```

---

## Performance Benchmarks (Native Fast Path, Tuned CPU OCR & GPU)

### 1. Default Mode (`--text-source auto`) vs. Tuned CPU OCR (`--text-source ocr`)

Measured on `Intel Core Ultra 7 270K Plus` (24 cores), Python `3.14.10`, ONNX Runtime `1.32.0`, default 250 DPI (with Adaptive Det + Selective Rec):

| Sample | Pages | Rows | Default (`--text-source auto`) | Tuned CPU OCR (`--text-source ocr`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 10 | **0.06 s** | **0.48 s** | Digital PDF (native text) |
| `foo.pdf` (prose + 7-col table) | 1 | 5 | **0.08 s** | **0.87 s** | Digital PDF (native text) |
| `twotables_1.pdf` (2 tables + paragraphs) | 1 | 5 | **0.09 s** | **1.68 s** | Digital PDF (native text) |
| `background_checks.pdf` (dense 56×25) | 1 | 56 | **0.14 s** | **5.58 s** | Digital PDF (native text; dense grid kept full-res in OCR) |
| `warn_report.pdf` (all 16 pages) | 16 | 643 | **0.80 s** *(20.1 p/s, auto workers)* | **14.89 s** *(auto workers)* | Digital PDF (native text) |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 5 | **0.49 s** *(`--no-borderless`)* / **0.57 s** *(default)* | **0.49 s** / **0.62 s** | Image-only scan (auto → Adaptive Det + Selective Rec) |

> **Multi-Core CPU Scaling (`samples/warn_report.pdf`, all 16 pages / 643 rows):**
> - Default (`--text-source auto`): `workers=1` **1.26 s** → `workers=0` (auto) **0.80 s** (**20.1 pages/sec**, **32× faster** than tuned single-stream CPU OCR).
> - Forced OCR (`--text-source ocr`): `workers=1` **25.28 s** → `workers=0` (auto, 4 workers) **14.89 s**.
> - Constrained 2-vCPU container (`taskset -c 0,1`, cgroup-aware ORT threads): `foo_scanned.pdf` runs in **2.11 s** default (**1.94 s** `--no-borderless`), down from **6.08 s** prior to Adaptive Det + Selective Rec (**2.9× faster**).

### 2. Pure OCR Stage Breakdown: Tuned CPU vs. GPU (Scanned / `--text-source ocr`)

Measured head-to-head via `benchmarks/benchmark.py --text-source ocr` on **Tuned CPU** (`Intel Core Ultra 7 270K Plus`, ONNX Runtime `1.32.0` `CPUExecutionProvider`, 12 intra-op threads) vs. **GPU** (`AMD Radeon RX 9070 XT` `gfx1201`, ROCm `7.1`, PyTorch `2.10.0+rocm7.1` HIP via RapidOCR's Torch engine), default 250 DPI, warm steady-state (pure OCR workload, 6/6 golden accuracy verified on both CPU and GPU):

| Sample | Pages | Rows (CPU / GPU) | Tuned CPU Total | GPU Total (RX 9070 XT) | Total Speedup | Tuned CPU OCR | GPU OCR | OCR Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 10 / 10 | 0.48 s | **0.24 s** | **2.03×** | 409 ms | **173 ms** | **2.37×** |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 5 / 5 | 0.62 s | **0.30 s** | **2.10×** | 496 ms | **201 ms** | **2.47×** |
| `foo.pdf` (prose + 7-col table) | 1 | 5 / 5 | 0.87 s | **0.36 s** | **2.40×** | 751 ms | **266 ms** | **2.82×** |
| `twotables_1.pdf` (2 tables + paragraphs) | 1 | 5 / 5 | 1.68 s | **0.83 s** | **2.01×** | 1,535 ms | **718 ms** | **2.14×** |
| `background_checks.pdf` (dense 56×25) | 1 | 56 / 56 | 5.58 s | **2.44 s** | **2.29×** | 5,427 ms | **2,289 ms** | **2.37×** |
| `warn_report.pdf` (all 16 pages) | 16 | 643 / 643 | 25.79 s | **13.20 s** | **1.95×** | 23,728 ms | **11,068 ms** | **2.14×** |

### 3. Reproducing Benchmarks on Your Hardware

```bash
# Default auto mode (uses native PDF text on digital PDFs, RapidOCR on scans)
uv run python benchmarks/benchmark.py --device cpu --text-source auto

# Pure OCR benchmark on CPU or GPU
uv run python benchmarks/benchmark.py --device cpu --text-source ocr --json bench_cpu.json
uv run --no-sync python benchmarks/benchmark.py --device auto --text-source ocr --json bench_gpu.json
```

---

## Development & Testing

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run mypy tests
```

## Author

*Vitali Mogilevsky*

## License

MIT License — see [LICENSE](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/LICENSE) for details.
