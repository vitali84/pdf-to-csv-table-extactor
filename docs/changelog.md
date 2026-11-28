# Changelog

See [CHANGELOG.md on GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/CHANGELOG.md) for the complete release history.

## 1.0.0 — 2026-11-26

- **100% local native OpenCV + RapidOCR engine + native PDF text-layer fast path** (`--text-source auto|ocr|native`, zero external OS binaries, offline-ready, automatic RapidOCR fallback for scans & tilted stamped/hybrid scans, table-ROI cropping, and `--workers` multi-core CPU parallelism).
- **Unified PDF & image ingestion** via `extract_tables()` and `pdf2csv-tables extract` (PDFs, single images, multi-frame TIFFs, folders of images, `PIL.Image.Image`, and raw `bytes`).
- **Multi-table detection & schema-matched grouping:** bordered & borderless tables, horizontal merges, implicit sub-row splitting, banner title promotion, stacked header flattening, repeated-header deduplication, and headerless continuation merging.
- **Pythonic library outputs:** `.to_records()`, `.to_columns()`, `.to_rows()`, `.to_csv_string()`, `.to_json()`, `.to_markdown()`, lazy `.to_dataframe()` / `.to_polars()`, plus `export_csvs()` and `export_zip()`.
- **Pluggable RapidOCR language packs:** `pdf2csv-tables languages [list|install|add|remove]`, custom ONNX packs, `.zip`/folder packs, RTL support, and `entry_points`.
- **GPU acceleration & Docker:** CPU, NVIDIA CUDA, and AMD ROCm support with `pdf2csv-tables doctor` and multi-target Docker images.
