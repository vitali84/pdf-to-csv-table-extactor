# Changelog

All notable changes to `pdf-to-csv-table-extractor` will be documented in this file.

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
