# Changelog

See [CHANGELOG.md on GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/CHANGELOG.md) for the complete release history.

## 1.0.4 — 2026-12-01

- **Adaptive Det + Selective Rec OCR pipeline:** Downscales normal-font pages into fixed GPU-friendly Det buckets (`1280`, `1600`, `1920`) while keeping dense/tiny grids at full resolution, filters out non-table prose boxes after `Det`, and runs `Rec` strictly on table cells cropped from the original full-resolution image (~2.5×–2.9× faster scanned extraction on CPU and ~2.0×–2.9× faster on GPU with full golden accuracy preserved).
- **Container cgroup CPU quotas & worker-pool recovery:** Walks Linux cgroup v2/v1 quotas to prevent ONNX Runtime oversubscription in 1–2 vCPU containers and avoids leaving idle native-text workers throttled for subsequent OCR batches.
- **PyTorch ROCm language management & hardening:** Added `--engine onnx|torch|both` to `languages install`, tracked/cleaned up `.pth` weights in `list_languages()` and `remove_language()`, fixed flanked native tables on mixed raster+native pages, skipped degenerate `< 2 px` boxes and `NaN` OCR confidences, tightened `schema.py` merge/header handling, preserved native PDF `|` characters, and pinned `rapidocr>=3.10.0,<4.0`.

## 1.0.3 — 2026-11-29

- **Page-by-page streaming & bounded multi-threaded memory window:** Streams PDFs, multi-frame TIFFs, image folders, and sequences lazily (`open_input_pages` / `OpenedInputPages` + `OpenCVBackend.extract_pages_streaming`), keeping at most **1 rendered page** in RAM when `workers=1` and **`<= N` pages** in flight when `workers=N` while preserving exact page order (note: `--debug-dir` retains page images in RAM until debug overlay export).
- **Lifecycle, GPU clamp & hardening fixes:** Deterministic `PdfDocument` / TIFF handle cleanup (`OpenedInputPages` context manager), single-worker GPU clamp for hybrid/stamped PDFs under `auto`/`ocr`, strict `max_total_pixels` enforcement, full `ExtractionConfig` and `formula_guard` validation, CLI stem-collision & dotted-directory fixes, and streaming ZIP decompression byte caps.

## 1.0.2 — 2026-11-28

- **50 popular built-in OCR languages + script aliases:** Expanded built-in language definitions to 50 languages across the 15 RapidOCR script packs.
- **Documentation & package metadata:** Added hosted [TableCSV.com](https://tablecsv.com) links and expanded PyPI project URLs.

## 1.0.1 — 2026-11-28

- **Security & resource hardening:** Added `max_pages`, `max_page_pixels`, `max_total_pixels`, CWE-1236 `formula_guard` (`--sanitize-formulas`), linear-time regexes, thread-safe language pack registry, and ZIP extraction caps.

## 1.0.0 — 2026-11-26

- **100% local native OpenCV + RapidOCR engine + native PDF text-layer fast path** (`--text-source auto|ocr|native`, zero external OS binaries, offline-ready, automatic RapidOCR fallback for scans & tilted stamped/hybrid scans, table-ROI cropping, and `--workers` multi-core CPU parallelism).
- **Unified PDF & image ingestion** via `extract_tables()` and `pdf2csv-tables extract` (PDFs, single images, multi-frame TIFFs, folders of images, `PIL.Image.Image`, and raw `bytes`).
- **Multi-table detection & schema-matched grouping:** bordered & borderless tables, horizontal merges, implicit sub-row splitting, banner title promotion, stacked header flattening, repeated-header deduplication, and headerless continuation merging.
- **Pythonic library outputs:** `.to_records()`, `.to_columns()`, `.to_rows()`, `.to_csv_string()`, `.to_json()`, `.to_markdown()`, lazy `.to_dataframe()` / `.to_polars()`, plus `export_csvs()` and `export_zip()`.
- **Pluggable RapidOCR language packs:** `pdf2csv-tables languages [list|install|add|remove]`, custom ONNX packs, `.zip`/folder packs, RTL support, and `entry_points`.
- **GPU acceleration & Docker:** CPU, NVIDIA CUDA, and AMD ROCm support with `pdf2csv-tables doctor` and multi-target Docker images.
