# Changelog

All notable changes to `pdf-to-csv-table-extractor` will be documented in this file.

## [1.0.3] - 2026-11-29

### Performance & Memory
- **Page-by-page streaming & bounded multi-threaded memory window:** Replaced eager full-document page rendering with lazy streaming (`open_input_pages` / `OpenedInputPages`, exported at package root, and `OpenCVBackend.extract_pages_streaming`). Single-worker mode (`workers=1`) now holds at most **1 rendered page** in RAM at a time, and multi-threaded mode (`workers=N`) bounds in-flight rendered bitmaps to **`<= N`** while preserving exact output page and row order. Note: passing `--debug-dir` / `debug_dir` retains processed page images in memory until final debug overlay export.

### Fixed & Hardened
- **Resource lifecycle, GPU worker clamp & input bounds:** Closed `pypdfium2.PdfDocument` and multi-frame TIFF handles reliably via `OpenedInputPages.close()` and context-manager support (`with open_input_pages(...)`), clamped GPU execution to 1 worker on hybrid/stamped PDFs and `text_source="auto"|"ocr"`, streamed multi-frame TIFFs through a single handle, and fixed cumulative `max_total_pixels` enforcement.
- **Validation, CLI & security hardening:** Validated `ExtractionConfig` parameters and `formula_guard` across all export entry points, disallowed `\t`/`\r` and trailing newline bypasses in `"non_numeric"` CSV guard, fixed `_unique_column_names` `_N` suffix collisions, normalized CLI batch export stems before deduplication, preserved dotted directory names, escaped dynamic Rich markup in `doctor`, and streamed language-pack ZIP extraction with real decompressed byte counting.

## [1.0.2] - 2026-11-28

### Added & Improved
- **50 popular built-in OCR languages + script aliases:** Expanded `_BUILTIN_PACKS` from 39 to **50 popular languages** across the 15 RapidOCR script packs (adding Indonesian `id`, Swahili `sw`, Tagalog/Filipino `tl`, Malay `ms`, Uzbek `uz`, Azerbaijani `az`, Afrikaans `af`, Catalan `ca`, Croatian `hr`, Marathi `mr`, and Nepali `ne`) while keeping ~40 additional regional RapidOCR codes mapped as silent aliases on `latin`, `cyrillic`, `ar`, and `devanagari`.
- **Documentation & package metadata:** Added prominent [TableCSV.com](https://tablecsv.com) web demo links, guide navigation, and expanded PyPI project URLs (`Live Web App`, `Commercial API`).

## [1.0.1] - 2026-11-28

### Security & Hardening
- **PDF & image resource bounds:** Added `max_pages`, `max_page_pixels` (100 MP default), and `max_total_pixels` guardrails in `ExtractionConfig` and `pdf_loader`, preflighting PDF `/MediaBox` dimensions and embedded XObject sizes before rendering, validating `72 <= dpi <= 600`, and wrapping `PdfiumError` / `DecompressionBombError` cleanly as `ValueError`.
- **CSV formula injection guard (CWE-1236):** Added `formula_guard` (`"none" | "non_numeric" | "strict"`) across `ExtractionConfig`, `TableGroup.to_csv*`, `export_csvs`, `export_zip`, and CLI `--sanitize-formulas`.
- **ReDoS & grid bounds fixes:** Replaced backtracking currency/numeric/date regexes in `schema.py` with linear-time single-space patterns and bounded out-of-range horizontal merges (`0 <= c1 < width`) in `normalize_table_grid`.
- **Language pack safety:** Added thread-safe `_REGISTERED_PACKS_LOCK`, enforced `strict_base_dir=True` during `load_installed_languages` and plugin discovery, and added ZIP archive entry (`64` files) and uncompressed size (`512 MiB`) limits before extraction.

### Fixed & Improved
- Normalized Unicode whitespace (including non-breaking spaces `\u00a0`) in `preprocess.clean_cell_text`.
- Fixed CLI batch filename stem collision deduplication, escaped Rich markup in `languages` table rendering, and unified backend/export error handling.
- Added hosted web demo and commercial API links to [TableCSV.com](https://tablecsv.com) across docs and package metadata.

## [1.0.0] - 2026-11-26

### Added
- **100% local native OpenCV + RapidOCR engine + native PDF text-layer fast path** (`--text-source auto|ocr|native`, zero external OS binaries, zero cloud APIs, offline-ready, ~40×–80× faster on digital PDFs with automatic RapidOCR fallback for scans, table-ROI cropping, and `--workers` multi-page CPU parallelism).
- **Unified PDF & image ingestion** via `extract_tables()` / `extract_pdf_tables()` and `pdf2csv-tables extract`:
  - Digital & scanned PDFs (`--pdf-mode render` and `--pdf-mode embedded` with logo filtering & render fallback).
  - Single images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`, multi-frame TIFFs, EXIF auto-transpose).
  - Multiple images and naturally sorted folders of images merged as multi-page documents.
  - In-memory `bytes` and `PIL.Image.Image` inputs.
- **Multi-table detection & schema-matched grouping:**
  - Bordered grid detection (ignoring prose and decorative page frames), horizontal cell merge detection, implicit sub-row splitting for unruled bands, and whitespace-aligned borderless table detection.
  - Banner title promotion (`schema.title`), 2-row stacked header flattening, Unicode-safe fuzzy header matching, repeated-header deduplication (single-row, stacked, and mid-table, configurable via `--keep-repeated-headers`), and headerless cross-page continuation merging (including duplex margin-shifted scans).
- **Pythonic library outputs:** `.to_records()`, `.to_columns()`, `.to_rows()`, `.to_csv_string()`, `.to_json()`, `.to_markdown()`, lazy `.to_dataframe()` / `.to_polars()`, plus `export_csvs()` and `export_zip()`.
- **Pluggable & user-installable RapidOCR language packs:** `pdf2csv-tables languages [list|install|add|remove]`, custom ONNX recognition models + character dicts, portable `.zip`/folder packs, RTL token ordering, Python `register_language()`, and `entry_points` (`pdf_table_extractor.languages`).
- **GPU acceleration:** Automatic `--device auto|cpu|cuda|rocm` routing for NVIDIA CUDA (`onnxruntime-gpu` / PyTorch CUDA) and AMD ROCm (PyTorch ROCm HIP / ONNX Runtime MIGraphX), `pdf2csv-tables doctor`, and multi-target Docker images (`cpu`, `cuda`, `rocm`).
- **MIT License** and PEP 561 `py.typed` type annotations.
