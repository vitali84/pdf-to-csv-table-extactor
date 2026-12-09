# PDF & Image to CSV Table Extractor

[![PyPI version](https://img.shields.io/pypi/v/pdf-to-csv-table-extractor)](https://pypi.org/project/pdf-to-csv-table-extractor/)
[![Live Web App: tablecsv.com](https://img.shields.io/badge/Live_Web_App-tablecsv.com-4f46e5)](https://tablecsv.com)
[![Python versions](https://img.shields.io/pypi/pyversions/pdf-to-csv-table-extractor)](https://pypi.org/project/pdf-to-csv-table-extractor/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/LICENSE)
[![CI](https://github.com/vitali84/pdf-to-csv-table-extactor/actions/workflows/ci.yml/badge.svg)](https://github.com/vitali84/pdf-to-csv-table-extactor/actions/workflows/ci.yml)
[![PyPI Downloads](https://img.shields.io/pypi/dm/pdf-to-csv-table-extractor)](https://pypistats.org/packages/pdf-to-csv-table-extractor)
[![PyPkgScore](https://pypkgscore.com/badge/pdf-to-csv-table-extractor.svg)](https://pypkgscore.com/p/pdf-to-csv-table-extractor/)

Extract tables from PDFs, scanned pages, and images into clean CSVs or Python data structures — completely locally, with no Java, Ghostscript, Tesseract, or cloud APIs to install.

If a document has multiple tables across pages, tables with matching columns are merged into one CSV (whether headers repeat on each page or not), while unrelated tables stay in separate files. Digital PDFs are read straight from the PDF text layer; scanned pages and images fall back to local RapidOCR automatically.

> **Runs offline:** Nothing leaves your machine. Once the OCR models you need are cached (or pre-installed with `pdf2csv-tables languages install`), extraction works completely air-gapped.
>
> **Want to try it without installing Python?** Upload a file at **[TableCSV.com](https://tablecsv.com)** (runs this library in memory and exports native multi-sheet **Excel `.xlsx`**, CSV, Markdown, JSON, and ZIP). For commercial API access, custom layouts, or on-prem support, use the **[TableCSV Contact Form](https://tablecsv.com/?topic=api#contact)**.

---

## What It Handles

- **PDFs and images through one interface:** Pass a PDF, a single image (`.png`, `.jpg`, `.webp`, `.tif`, `.bmp`, including multi-frame TIFFs), a list of images, a folder of scans (naturally sorted `page_1.png`, `page_2.png`, ..., `page_10.png`), `PIL.Image`, or raw `bytes`.
- **Fast on digital PDFs, automatic OCR on scans (`--text-source auto`):** Digital PDFs already contain exact word coordinates, so reading them via `pypdfium2` avoids OCR altogether (16-page `warn_report.pdf` finishes in ~0.26 s with zero OCR typos). Image-only scans, pasted raster tables on Bates-stamped PDFs, and broken font encodings automatically fall back to RapidOCR. You can force either mode with `--text-source ocr` or `--text-source native`.
- **Multi-table layout detection & automatic scan orientation:** Finds all bordered tables on a page while ignoring surrounding text, logos, and decorative page frames. Automatically detects and corrects per-page 90°/180°/270° rotated scans (`--auto-rotate`, on by default, including Bates-stamped hybrid scans), straightens tilted scans (`--deskew`), downscales oversized 12–48 MP camera photos (`--max-image-dim 3200`), handles horizontally merged cells, splits tall unruled row bands without breaking wrapped multi-line cells, and detects whitespace-aligned borderless tables (`--borderless`).
- **Global number formats, European Excel exports & OCR verification:** Supports configurable CSV delimiters (`--delimiter ',' | ';' | 'tab' | '|'`), opt-in European number normalization (`--normalize-numbers european`: `1.234,56` / `-45,00 €` → `1234.56` / `-45.00 €`), and CWE-1236 formula protection (`--sanitize-formulas non_numeric`) that preserves signed global currencies (`-$42.50`, `-1.234,56 €`, `-12,500 원`, `-1 234,56 ₽`, `₹1,23,456.78`) identically across digital and scanned PDFs. Tracks per-cell OCR confidence, logs geometry-vs-OCR verification warnings via Python's `logging` (`pdf_table_extractor`), and offers `--strict` / `strict_verification=True` (exit code `3` / `VerificationError`) for fail-loud batch pipelines.
- **Multi-page merging without losing page order:**
  - Merges tables whose headers repeat on every page (and strips the duplicate headers unless you pass `--keep-repeated-headers`).
  - Merges headerless continuation pages by checking column count, column data types, and horizontal column alignment (including slightly shifted duplex scans).
  - Flattens 2-row stacked spanning headers and moves full-width banner rows into `schema.title` in `manifest.json`.
  - Keeps tables with different headers in separate CSVs, even when they happen to have the same number of columns.
  - When running across multiple CPU workers (`--workers` / `-j`), pages are extracted in parallel and reassembled in strict page order before merging, so row order never scrambles.
- **51 built-in OCR languages + `--lang auto`:** Includes English, 26 Latin languages, Cyrillic, Chinese, Japanese, Korean, Devanagari, Thai, Greek, Tamil, Telugu, Kannada, and four right-to-left scripts — Arabic, Persian, Urdu, and Hebrew (`he`). Passing `--lang auto` handles English, Latin, Chinese, and Japanese in one pass, and probes any other locally installed script packs automatically without downloading anything behind your back. You can also plug in your own ONNX recognition model + character dict.
- **Bounded memory & hardware acceleration:** Streams pages lazily (`<= 1` rendered page in RAM with `--workers 1`, `<= N` pages in flight with `--workers N`). Supports CPU, NVIDIA CUDA, and AMD ROCm, plus ready-to-build Docker images.

---

## How It Compares

| Capability | `pdf-to-csv-table-extractor` | Camelot | Tabula-py | pdfplumber | Docling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No external OS binaries** *(no Java / Ghostscript / Tesseract / Poppler)* | **Yes** | No *(Ghostscript)* | No *(Java JVM)* | **Yes** | **Yes** |
| **Digital PDFs (native text layer)** | **Yes** *(0.26 s / 16p)* | Yes | Yes | Yes | Yes |
| **Scanned PDFs, rotated/tilted scans & image folders** | **Yes** *(auto-rotate + deskew + RapidOCR)* | No | No | No | Yes *(heavier DL models)* |
| **Stamped / hybrid scans** *(vector text + raster scan)* | **Yes** *(auto fallback)* | No | No | No | Yes |
| **Multi-page schema-matched CSV merging** *(repeated + headerless)* | **Yes** *(automatic)* | Manual | Manual | Manual | Manual |
| **Lightweight install & CPU / CUDA / ROCm** | **Yes** *(ONNX Runtime / PyTorch)* | CPU | CPU | CPU | PyTorch / heavy |
| **Outputs** | CSV, ZIP, JSON, Markdown, DataFrame, Polars | CSV, JSON, DataFrame | CSV, JSON, DataFrame | Lists / dicts | Markdown, JSON, DocTags |

See the full feature breakdown and reproducible CPU/GPU timings at [tablecsv.com/compare](https://tablecsv.com/compare) (or test image/scan extraction directly in the browser at [tablecsv.com/image-to-csv](https://tablecsv.com/image-to-csv)).

---

## How the Pipeline Works

```text
  Input: PDF / Image(s) / Folder / bytes
                   │
                   ▼
   1. Streaming loader (pypdfium2 raster + native text boxes, or PIL w/ EXIF & 3200px cap)
                   │
                   ▼   [Bounded in-flight window via --workers / -j / PDF2CSV_WORKERS]
   2. Preprocessing (per-page 90°/180°/270° auto-rotate + auto-deskew on scans)
                   │
                   ▼
   3. OpenCV table detector (bordered grids, horizontal merges, sub-rows, borderless)
                   │
          ┌────────┴────────────────────────────┐
          ▼ (--text-source auto: digital PDF)   ▼ (scans / images / --text-source ocr)
   3a. Native PDF text layer             3b. RapidOCR (Adaptive Det + Selective table Rec)
       (exact PDFium word boxes,             ◄── Built-in / custom ONNX language packs
        ~11 ms/page, zero OCR typos)         ◄── CPU / NVIDIA CUDA / AMD ROCm
          └────────┬────────────────────────────┘
                   ▼   [Reassembled in strict page order before merging]
   4. Schema & merge engine (header match, headerless continuations,
                             banner strip, stacked header flatten)
                   │
                   ▼
   5. Per-schema CSVs / Python objects + manifest.json + optional debug overlays
```

---

## Installation

Requires **Python 3.11 – 3.14** on Linux, macOS, or Windows.

```bash
# Standard install (CPU-ready, no external OS binaries)
pip install pdf-to-csv-table-extractor

# Optional Arabic / Persian / Urdu RTL extra (installs python-bidi; not needed for Hebrew)
pip install "pdf-to-csv-table-extractor[rtl]"

# With uv
uv add pdf-to-csv-table-extractor

# Or run one-off without setting up a virtualenv
uvx --from pdf-to-csv-table-extractor pdf2csv-tables extract document.pdf -o output/
```

<details>
<summary>Installing from a local git clone</summary>

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extactor.git
cd pdf-to-csv-table-extactor
uv sync   # or: pip install .
```

</details>

---

## Examples

> *Note:* The sample PDFs under `samples/` live in the [GitHub repo](https://github.com/vitali84/pdf-to-csv-table-extactor/tree/master/samples) and are left out of the PyPI wheel to keep installs small. Substitute any PDF, image, or folder on your machine.

### 1. Basic PDF Extraction

```bash
pdf2csv-tables extract samples/warn_report.pdf --pages 1 -o output/ --debug-dir debug_out/
```

This skips the agency logo, title block, and footer note, picks up the 7-column header and all **36 data rows**, and writes a schema-named CSV plus `manifest.json`:

| Notice Date | Effective | Received | Company | City | No. Of | Layoff/Closure |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 06/22/2015 | 03/25/2016 | 07/01/2015 | Maxim Integrated Product | San Jose | 150 | Closure Permanent |
| 06/30/2015 | 08/29/2015 | 07/01/2015 | McGraw-Hill Education | Monterey | 137 | Layoff Unknown at this time |
| 06/30/2015 | 08/30/2015 | 07/01/2015 | Long Beach Memorial Medical Center | Long Beach | 90 | Layoff Permanent |
| 07/01/2015 | 09/02/2015 | 07/01/2015 | Leidos | El Segundo | 72 | Layoff Permanent |
| 07/01/2015 | 09/30/2016 | 07/01/2015 | Bosch Healthcare Systems, Inc. | Palo Alto | 55 | Closure Permanent |

<sub>First 5 of 36 rows from <code>samples/warn_report.pdf</code> (page 1). Drop <code>--pages 1</code> to extract and merge all 16 pages (643 rows) in ~0.26 s via the native PDF text layer.</sub>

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

---

### 2. Single Images, Image Lists & Scan Folders

Images go through the exact same pipeline as PDF pages, including deskewing and cross-page merging:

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

---

### 3. Multiple Tables & Prose on One Page

```bash
pdf2csv-tables extract samples/multiple_tables.pdf -o output/ --debug-dir debug_out/
```

Prose between tables is ignored and each table lands in its own CSV (`G1` blue 4-column table, `G2` green 3-column table):

```text
output/
├── multiple_tables_table_01_4cols.csv   # 7 rows x 4 columns
├── multiple_tables_table_02_3cols.csv   # 3 rows x 3 columns
└── multiple_tables_manifest.json
```

<p align="center">
  <img src="https://raw.githubusercontent.com/vitali84/pdf-to-csv-table-extactor/master/images/multi_table_overlay.png" alt="Multi-table debug overlay" width="680" />
  <br />
  <sub><em>Two separate tables on one page (<code>G1</code> blue 4-column, <code>G2</code> green 3-column) with middle prose ignored.</em></sub>
</p>

---

### 4. Tilted Scan with Stacked Spanning Headers

```bash
pdf2csv-tables extract samples/foo_scanned.pdf \
  --pdf-mode embedded \
  --deskew \
  -o output/ \
  --debug-dir debug_out/
```

On [samples/foo_scanned.pdf](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/samples/foo_scanned.pdf) (an image-only scan tilted ~1.8° with paper grain and JPEG compression), the extractor straightens the scan (`-1.74°`), skips headings and bullet text, flattens the merged `Percent Fuel Savings` header span, and writes `output/foo_scanned_table_01_cycle_name_ki_1_km_distance_mi.csv`:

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

---

### 5. Multi-Page Documents with Mixed Schemas

When a report mixes cover pages, different tables on the same page, repeated headers on some pages, and headerless continuations on others:

```bash
pdf2csv-tables extract quarterly_report.pdf -o output/ --merge schema --zip --utf8-bom
```

Matching tables are stitched into one CSV per schema while unrelated tables stay separate:

```text
output/
├── quarterly_report_table_01_date_merchant_category.csv   # Pages 2, 3 (continuation), 5 (dedup header)
├── quarterly_report_table_02_metric_value.csv             # Pages 2, 5 (dedup header)
├── quarterly_report_table_03_sku_product_qty.csv          # Page 3
├── quarterly_report_table_04_employee_department_ext.csv  # Page 6 (borderless)
├── quarterly_report_manifest.json
└── quarterly_report_tables.zip
```

Grouping options:
- `--merge schema` *(default)* — group by headers and continuations into one CSV per schema
- `--merge none` — write a separate CSV for every individual table
- `--merge all` — concatenate all tables into a single CSV
- `--deduplicate-headers` *(default)* / `--keep-repeated-headers` — strip or keep repeated header rows on later pages

---

### 6. Text-Source Routing & Multi-Core Workers

```bash
# 16-page report with headerless continuations -> 643 rows in ~0.26 s (native text + auto workers)
pdf2csv-tables extract samples/warn_report.pdf --no-borderless -o output/

# Force RapidOCR (useful if a PDF has broken font encodings) across 4 CPU workers
pdf2csv-tables extract samples/warn_report.pdf --pages 1-3 --no-borderless --text-source ocr -j 4 -o output/

# Strict native PDF text only (never runs OCR; ignores image-only pages)
pdf2csv-tables extract samples/background_checks.pdf --no-borderless --text-source native -o output/

# Banner titles & wrapped cells -> banner moves to schema.title in manifest.json
pdf2csv-tables extract samples/twotables_1.pdf -o output/

# European Excel export (semicolon delimiter + UTF-8 BOM + dot-decimal normalization)
pdf2csv-tables extract rechnung.pdf --delimiter ";" --normalize-numbers european --utf8-bom -o output/

# Fail-loud batch pipeline (exit code 3 if OCR drops grid rows or falls below quality thresholds)
pdf2csv-tables extract scanned_ledger.pdf --lang auto --strict -o output/
```

Useful performance, formatting, and verification flags:
- `--text-source auto|ocr|native` *(default: `auto`)* — uses the PDF text layer when available and falls back to RapidOCR on scans or garbled fonts.
- `--workers / -j <N>` or `PDF2CSV_WORKERS=<N>` *(default: `0` = auto)* — parallel CPU page workers (`0` scales up to 4 workers for native PDFs and CPU OCR; `1` keeps at most 1 page in RAM; GPU OCR stays single-worker to avoid VRAM contention).
- `--auto-rotate / --no-auto-rotate` *(default: on)* — automatically detects and rotates 90°/180°/270° sideways or upside-down scans page by page, then re-checks deskew once upright.
- `--max-image-dim <PX>` *(default: `3200`, `0` to disable)* — proportionally downscales oversized raw raster photos before grid detection and OCR.
- `--delimiter ","|";"|tab|"|"` *(default: `","`)* — CSV field delimiter (`";"` for European Excel, `tab` for TSV).
- `--normalize-numbers none|european` *(default: `none`)* — keeps cell text verbatim (`none`) or converts European formatted numbers (`1.234,56`, `-45,00 €`, `1 234,56`) to dot-decimal (`1234.56`, `-45.00 €`) in CSV exports.
- `--strict` *(default: off)* — exits with code `3` if OCR quality or bordered-grid geometry verification gates fire (dropped empty grid rows, low cell fill ratio, low mean OCR confidence, or 0 tables on a non-empty document).
- `--min-confidence <0-100>` *(default: `40`)* — drop OCR tokens below this confidence.
- `--implicit-rows / --no-implicit-rows` *(default: on)* — split tall unruled data bands into individual rows.
- `--fallback-render / --no-fallback-render` *(default: on)* — fall back to page rendering if `--pdf-mode embedded` encounters vector pages.

---

### 7. OCR Languages, Auto-Detection & Custom Models

OCR defaults to English (`en`). Built-in models download on demand the first time you use them, or you can pre-install them up front for offline runs and `--lang auto`:

```bash
# See built-in, cached/installed, custom, and plugin language packs
pdf2csv-tables languages

# Pre-download models for offline use or --lang auto
pdf2csv-tables languages install de ru he ar ja

# Auto-detect the script across locally installed models, or pick a language directly
pdf2csv-tables extract invoice_scan.pdf --lang auto
pdf2csv-tables extract rechnung.pdf --lang de
pdf2csv-tables extract hebrew_invoice.pdf --lang he
export PDF2CSV_LANG=ru
pdf2csv-tables extract report.pdf

# Add your own RapidOCR / PaddleOCR ONNX model + character dictionary
pdf2csv-tables languages add hy \
  --model ./armenian_rec.onnx \
  --dict ./armenian_keys.txt \
  --name "Armenian" \
  --aliases hye,armenian

# Or install a portable folder / .zip pack containing language.json + model + dict
pdf2csv-tables languages install ./armenian_pack.zip

# Remove a custom pack or cached model
pdf2csv-tables languages remove hy
```

A few notes on languages:
- Models are stored under `~/.local/share/pdf-to-csv-table-extractor/languages` by default. Override with `--lang-dir` or `PDF2CSV_LANG_DIR`.
- **`--lang auto`** runs the default `PP-OCRv6` model first (which already covers English, Latin languages, Chinese, and Japanese in one pass). If confidence is low, it probes only models that are already installed locally — it will never trigger surprise downloads during extraction. On multi-page scans with cover or numeric-only pages, it defers locking the language until the first text-bearing table page, then reuses the winner on the rest of the document.
- **RTL languages:** Arabic, Persian, and Urdu (`ar`, `fa`, `ur`) need `pip install "pdf-to-csv-table-extractor[rtl]"` (for `python-bidi`). Built-in Hebrew (`he`, using the Apache-2.0 [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) SVTRv2 INT8 CTC model) outputs logical Unicode order directly and works out of the box without `[rtl]`.
- Third-party packages can expose language packs via entry points in `pyproject.toml`:

```toml
[project.entry-points."pdf_table_extractor.languages"]
armenian = "my_armenian_pack:get_language_pack"
```

---

### 8. Python API

`extract_tables` (also aliased as `extract_pdf_tables`) accepts PDF paths, image paths, folders of images, lists of images, `PIL.Image`, or raw `bytes`:

```python
from pathlib import Path
from pdf_table_extractor import (
    ExtractionConfig,
    LanguagePack,
    extract_tables,
    install_language,
    register_language,
)

# Works with a PDF, image, folder, list of images, PIL.Image, or raw bytes
result = extract_tables("samples/foo.pdf")
# result = extract_tables("scan_page1.png")
# result = extract_tables("./monthly_scans/")
# result = extract_tables(["page_1.png", "page_2.png", "page_3.png"])
# result = extract_tables(Path("samples/foo.pdf").read_bytes())

print(len(result))  # number of logical tables
print(f"native={result.native_text_pages}p, ocr={result.ocr_pages}p")

for table in result:
    print(table.slug, table.headers, f"rows={len(table)}", f"pages={table.page_numbers}")

    # Built-in formats (no extra dependencies)
    records = table.to_records()  # list[dict[str, str]]
    columns = table.to_columns()  # dict[str, list[str]]
    rows = table.to_rows()  # list[list[str]]
    csv_str = table.to_csv_string()
    md = table.to_markdown()  # GFM table (handy for LLM/RAG pipelines)
    js = table.to_json()

    # Optional DataFrames (lazy import if pandas / polars is installed)
    # df = table.to_dataframe()
    # pl_df = table.to_polars()

# Export all extracted tables into one multi-sheet Excel (.xlsx) workbook (requires pandas + openpyxl)
# import pandas as pd
# with pd.ExcelWriter("output/all_tables.xlsx") as writer:
#     for table in result:
#         table.to_dataframe().to_excel(writer, sheet_name=f"Table_{table.group_id}", index=False)

# Index by position, slice, or slug, or export the whole document
first_table = result[0]
first_two = result[:2]
all_records = result.to_records()  # {slug: list[dict[str, str]]}
full_dict = result.to_dict()
full_json = result.to_json()
all_md = result.to_markdown()

# Pre-install a built-in language or register a custom ONNX model in code
install_language("he")
register_language(
    LanguagePack(
        code="custom_font",
        name="Custom Font",
        model_path=Path("./custom_rec.onnx"),
        keys_path=Path("./custom_keys.txt"),
    )
)

# Custom config + file export
cfg = ExtractionConfig(
    pdf_mode="embedded",  # extracts raw PDF scans; falls back to render on vector pages
    text_source="auto",  # "auto" | "ocr" | "native"
    workers=0,  # 0 = auto, 1 = sequential, N = explicit worker count
    pages="1-5",
    ocr_lang="auto",  # "auto" | "en" | "de" | "ru" | "he" | "ar" | ...
    ocr_lang_hint="he",  # optional hint checked first during auto-detect
    auto_rotate=True,  # per-page 90°/180°/270° scan rotation detection
    merge="schema",  # "schema" | "none" | "all"
    deduplicate_headers=True,
    csv_delimiter=";",  # "," | ";" | "\t" | "|"
    normalize_numbers="european",  # "none" | "european"
    strict_verification=False,  # set True to raise VerificationError on OCR quality anomalies
    device="auto",  # "auto" | "cpu" | "cuda" | "rocm"
    debug_dir=Path("debug_out"),
)
res = extract_tables("./scanned_folder/", cfg)
print("Detected OCR language:", res.detected_ocr_lang)
print("Auto-rotated pages:", res.rotated_pages)  # e.g. {2: 270, 4: 180}
print("Quality telemetry:", res.to_dict()["quality"])
res.export_csvs("output/", write_manifest=True, utf8_bom=True)
res.export_zip("output/all_tables.zip")
```

---

## GPU Acceleration (NVIDIA CUDA & AMD ROCm)

Digital PDFs already finish in milliseconds on CPU. GPU acceleration matters for **scanned PDFs, image folders, and `--text-source ocr` runs**, where RapidOCR makes up 85%–97% of total runtime. `--device auto` picks up a working GPU automatically and falls back to CPU if none is available.

### 1. Check What's Installed

```bash
pdf2csv-tables doctor
```

Look for `Recommended --device: cuda` (NVIDIA) or `Recommended --device: rocm` (AMD).

### 2. Install a GPU Runtime

#### NVIDIA CUDA

`onnxruntime` and `onnxruntime-gpu` share the same package namespace, so swap the CPU wheel out after installing:

```bash
# With pip
pip install pdf-to-csv-table-extractor
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu>=1.18.0"

# Inside a uv-managed repo venv (use `uv run --no-sync` afterwards so uv keeps the GPU wheel)
uv pip uninstall onnxruntime
uv pip install "onnxruntime-gpu>=1.18.0"
```

#### AMD ROCm (Linux)

Make sure your user is in the `render` and `video` groups (`sudo usermod -aG render,video "$USER"` and re-login) so `/dev/kfd` and `/dev/dri` are accessible.

```bash
# Option A (Recommended — activates RapidOCR's PyTorch HIP engine)
# Replace rocm7.1 with your ROCm version (e.g. rocm6.2, rocm6.4, rocm7.1):
pip install torch --index-url https://download.pytorch.org/whl/rocm7.1
# Or with uv:
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.1

# Option B (ONNX Runtime MIGraphX — requires host MIGraphX matching your ROCm release)
pip uninstall -y onnxruntime
pip install onnxruntime-migraphx
```

> **First-run warmup on AMD ROCm:** MIOpen compiles and caches convolution kernels in `~/.config/miopen/` the first time it sees a new image shape (~15–20 s once). After that, cached kernels run at full speed.

### 3. Run on GPU

```bash
# Auto-detect GPU (default)
pdf2csv-tables extract samples/warn_report.pdf -o output/

# Target NVIDIA CUDA or AMD ROCm explicitly
pdf2csv-tables extract samples/warn_report.pdf --device cuda -o output/
pdf2csv-tables extract samples/warn_report.pdf --device rocm -o output/

# Pick a specific GPU and fail fast if GPU init fails (handy in CI / batch jobs)
pdf2csv-tables extract samples/warn_report.pdf --device cuda --gpu-id 1 --strict-device -o output/

# Force CPU even when a GPU is present
pdf2csv-tables extract samples/warn_report.pdf --device cpu -j 4 -o output/
```

In Python:

```python
from pdf_table_extractor import ExtractionConfig, extract_tables, probe_hardware

hw = probe_hardware()
print("Recommended device:", hw.recommended_device)  # "cuda" | "rocm" | "cpu"

result = extract_tables(
    "samples/warn_report.pdf",
    ExtractionConfig(
        device="auto",
        gpu_id=0,
        strict_device=True,  # raise RuntimeError instead of falling back to CPU
        text_source="auto",
        workers=0,
    ),
)
print(f"Ran on: {result.resolved_device} ({result.execution_provider})")
```

---

## Docker (CPU, CUDA & ROCm)

The multi-target [Dockerfile](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/Dockerfile) builds images for `cpu` *(default)*, `cuda`, and `rocm`:

```bash
# Build CPU image and extract a mounted PDF or image folder
docker build --target cpu -t pdf2csv-tables:cpu .
docker run --rm -v "$PWD:/data" pdf2csv-tables:cpu extract /data/samples/warn_report.pdf -o /data/out

# Or use Docker Compose profiles (files under ./data)
docker compose --profile cpu run --rm cpu extract /data/report.pdf -o /data/out
docker compose --profile cuda run --rm cuda extract /data/report.pdf -o /data/out --device cuda
docker compose --profile rocm run --rm rocm extract /data/report.pdf -o /data/out --device rocm
```

---

## Benchmarks

### 1. Default (`--text-source auto`) vs. Forced CPU OCR (`--text-source ocr`)

Measured on an `Intel Core Ultra 7 270K Plus` (24 cores), Python `3.14.10`, ONNX Runtime `1.32.0`, default 250 DPI (`v1.0.6`):

| Sample | Pages | Rows | Default (`--text-source auto`) | Tuned CPU OCR (`--text-source ocr`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 10 | **0.02 s** | **0.25 s** | Digital PDF (native text) |
| `foo.pdf` (prose + 7-col table) | 1 | 5 | **0.03 s** | **0.30 s** | Digital PDF (native text) |
| `twotables_1.pdf` (2 tables + paragraphs) | 1 | 5 | **0.04 s** | **1.33 s** | Digital PDF (native text) |
| `background_checks.pdf` (dense 56×25) | 1 | 56 | **0.06 s** | **3.12 s** | Digital PDF (native text; dense grid full-res in OCR) |
| `warn_report.pdf` (all 16 pages) | 16 | 643 | **0.26 s** *(60.8 p/s, auto workers)* | **13.97 s** *(auto workers)* | Digital PDF (native text) |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 5 | **0.32 s** *(`--no-borderless`)* / **0.47 s** *(default)* | **0.27 s** / **0.43 s** | Image-only scan |

> **Multi-core CPU scaling (`samples/warn_report.pdf`, 16 pages / 643 rows):**
> - `--text-source auto`: `workers=1` **0.54 s** → `workers=0` (auto) **0.26 s** (**60.8 pages/sec**, 70× faster than single-stream CPU OCR).
> - `--text-source ocr`: `workers=1` **19.21 s** → `workers=0` (4 workers) **13.97 s**.
> - Constrained 2-vCPU container (`taskset -c 0,1`): `foo_scanned.pdf` takes **1.79 s** default (**0.91 s** `--no-borderless`, down from **6.08 s** in `v1.0.3`); 16-page `warn_report.pdf` (`--text-source auto`, `workers=2`) finishes in **0.49 s** (**32.8 pages/sec**).

### 2. Pure OCR Stage: Tuned CPU vs. GPU (`--text-source ocr`)

Run via `benchmarks/benchmark.py --text-source ocr` comparing `Intel Core Ultra 7 270K Plus` (ONNX Runtime `1.32.0`, tuned CPU) against `AMD Radeon RX 9070 XT` (`gfx1201`, ROCm `7.1`, PyTorch `2.10.0+rocm7.1` HIP), 250 DPI, warm steady-state (6/6 golden accuracy verified on both):

| Sample | Pages | Rows (CPU / GPU) | Tuned CPU Total | GPU Total (RX 9070 XT) | Total Speedup | Tuned CPU OCR | GPU OCR | OCR Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 10 / 10 | 0.25 s | **0.17 s** | **1.42×** | 184 ms | **116 ms** | **1.58×** |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 5 / 5 | 0.43 s | **0.30 s** | **1.45×** | 316 ms | **191 ms** | **1.65×** |
| `foo.pdf` (prose + 7-col table) | 1 | 5 / 5 | 0.30 s | **0.24 s** | **1.24×** | 195 ms | **148 ms** | **1.32×** |
| `twotables_1.pdf` (2 tables + paragraphs) | 1 | 5 / 5 | 1.33 s | **0.66 s** | **2.01×** | 1,184 ms | **575 ms** | **2.06×** |
| `background_checks.pdf` (dense 56×25) | 1 | 56 / 56 | 3.12 s | **2.27 s** | **1.38×** | 3,000 ms | **2,158 ms** | **1.39×** |
| `warn_report.pdf` (all 16 pages) | 16 | 643 / 643 | 18.35 s | **11.53 s** | **1.59×** | 16,288 ms | **9,529 ms** | **1.71×** |

### 3. Running Benchmarks Locally

```bash
# Default auto mode (native PDF text on digital PDFs, RapidOCR on scans)
uv run python benchmarks/benchmark.py --device cpu --text-source auto

# Pure OCR benchmark on CPU or GPU
uv run python benchmarks/benchmark.py --device cpu --text-source ocr --json bench_cpu.json
uv run --no-sync python benchmarks/benchmark.py --device auto --text-source ocr --json bench_gpu.json
```

---

## Development & Testing

```bash
uv sync --extra dev --extra rtl
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run mypy tests

# Full E2E OCR accuracy checks (static realistic scanned fixtures)
uv run --extra rtl python scripts/validate_all_languages_e2e.py   # all 51 languages
uv run --extra rtl python scripts/validate_scenarios_e2e.py       # 16 scanned/digital/hybrid scenarios
```

## Author

*Vitali Mogilevsky*

## License

MIT License — see [LICENSE](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/LICENSE) for details.
