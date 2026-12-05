# Changelog

All notable changes to `pdf-to-csv-table-extractor` are listed here.

## [1.0.5] - 2026-12-05

### Added
- **Automatic OCR language detection (`--lang auto` / `ocr_lang="auto"`):**
  - Handles English, Latin languages, Simplified/Traditional Chinese, and Japanese in one pass using `PP-OCRv6_rec_small.onnx` with zero extra probing overhead.
  - When confidence drops, probes only locally installed non-v6 script packs (`cyrillic`, `ar`, `he`, `ko`, `hi`, `th`, `el`, `ta`, `te`, `ka`) so extraction never triggers unexpected downloads.
  - Supports `ocr_lang_hint` to check a likely script first, header-first sampling on numeric-heavy tables, numeric-only/cover-page deferral until the first text-bearing table page, apples-to-apples native-script comparison on bilingual invoices, document-level script locking across sequential and parallel (`workers > 1`) workers, and `ExtractionResult.detected_ocr_lang` (also included in `to_dict()` and `manifest.json`, plus `is_auto_language` exported at package root).
- **Built-in right-to-left Hebrew (`he`) OCR:**
  - Expands built-in language support from 50 to **51 languages** (including **4 RTL scripts**: Arabic `ar`, Hebrew `he`, Persian `fa`, and Urdu `ur`).
  - Uses the Apache-2.0 Hebrew SVTRv2 INT8 CTC ONNX model from [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) (`ctc.int8.onnx` + `charset_v2f.txt`, SHA-256 verified via `pdf2csv-tables languages install he`). A dedicated white-padded CTC recognizer (`rec_pad_mode="white"`) outputs logical Unicode order directly without needing `python-bidi`.
- **Static scanned E2E fixture & cell-by-cell validation suites:**
  - Added realistic flatbed-scanned fixtures and cell-by-cell validators covering all 51 languages (`tests/fixtures/scanned_languages/`, `scripts/validate_all_languages_e2e.py`) and 16 multi-page scanned, pure digital, and hybrid scenarios (`tests/fixtures/scanned_scenarios/`, `scripts/validate_scenarios_e2e.py`, `tests/test_scanned_scenarios_e2e.py`).

### Fixed
- **Multi-worker parallelism & thread safety under `ocr_lang="auto"`:** Pure digital PDFs (`ocr_candidate_count == 0`) now skip the sequential auto-detect prefetch loop and run across all configured workers immediately. Added double-checked locking on `AutoLangState` for thread-safe dynamic fallback on hybrid pages, and added deterministic out-of-order worker tests proving headerless continuations and interleaved same-column-count tables stay in exact page order.
- **Tableless scans under `ocr_lang="auto"`:** Returns `detected_ocr_lang=None` (instead of `"en"`) when a scanned document contains no tables.

## [1.0.4] - 2026-12-01

### Performance
- **Adaptive Det + Selective Rec OCR:** Analyzes glyph height and grid density to snap normal-font pages into fixed GPU-friendly Det buckets (`1280`, `1600`, `1920`) while keeping dense/tiny grids at full resolution. Runs `Det` first, discards non-table prose boxes, and runs `Rec` only on table cells cropped from the full-resolution image (0 ms `Rec` on prose-only pages). Roughly **2.5×–2.9× faster** scanned extraction on CPU and **2.0×–2.9× faster** on GPU (`AMD Radeon RX 9070 XT` ROCm 7.1).
- **Container cgroup CPU quotas & worker-pool recovery:** Reads Linux cgroup v2/v1 CPU quotas so ONNX Runtime does not oversubscribe 1–2 vCPU containers, keeps thread scaling monotonic across CPU counts, and prevents idle native-text workers from throttling later OCR batches.

### Fixed & Hardened
- **Hybrid pages & OCR stability:** Preserves flanked native tables sitting between raster tables on mixed pages, drops `< 2 px` degenerate boxes before cropping, guards against `NaN` OCR confidences, and respects class-level `_run_page_ocr` overrides.
- **Language packs & ROCm Torch:** Added `--engine onnx|torch|both` to `install_language()` / CLI (and `--engine both` in the `rocm` Docker stage), tracked and cleaned up `.pth` weights in `list_languages()` and `remove_language()`, rejected `copy_files=False` / removed `--no-copy`, warned on invalid manifests, respected custom `rapidocr_lang`, and rejected empty manifests.
- **Schema & ingestion fixes:** Fixed stale post-flatten merges and 1-column banner guards in `schema.py`, cleared mismatched `column_x_spans` in `_group_all`, preserved native PDF `|` characters (`strip_pipes=False`), kept pure-LTR lines left-to-right under `rtl=True`, set `DEFAULT_MAX_PAGE_PIXELS = 85_000_000` with explicit `DecompressionBombError` handling, fixed `parse_page_ranges("5-", 3)` and bare `"-"`, tightened `_SIGNED_NUMBER_RE`, pinned `rapidocr>=3.10.0,<4.0`, and expanded cache keys in `OpenCVBackend._get_ocr`.

## [1.0.3] - 2026-11-29

### Performance & Memory
- **Page-by-page streaming & bounded RAM:** Replaced eager full-document rendering with lazy streaming (`open_input_pages` / `OpenedInputPages` and `OpenCVBackend.extract_pages_streaming`). `workers=1` keeps at most **1 rendered page** in RAM at a time; `workers=N` keeps **`<= N`** rendered pages in flight while preserving exact page and row order. (`--debug-dir` still retains page images until overlays are written.)

### Fixed & Hardened
- **Resource lifecycle & GPU clamp:** Reliably closes `pypdfium2.PdfDocument` and multi-frame TIFF handles via context managers, clamps GPU OCR to 1 worker on hybrid/stamped PDFs under `auto`/`ocr`, streams multi-frame TIFFs through one handle, and enforces cumulative `max_total_pixels`.
- **Validation & CLI safety:** Validated `ExtractionConfig` fields and `formula_guard` across all export paths, blocked `\t`/`\r` and trailing newline bypasses in `"non_numeric"` CSV guard, fixed `_unique_column_names` `_N` collisions, normalized batch export stems before deduplication, kept dotted directory names intact, escaped Rich markup in `doctor`, and counted real decompressed bytes when extracting language-pack ZIPs.

## [1.0.2] - 2026-11-28

### Added & Improved
- **50 built-in OCR languages:** Expanded built-in language definitions from 39 to **50 languages** across the 15 RapidOCR script packs (adding `id`, `sw`, `tl`, `ms`, `uz`, `az`, `af`, `ca`, `hr`, `mr`, and `ne`) while keeping ~40 regional codes as silent aliases on `latin`, `cyrillic`, `ar`, and `devanagari`.
- **Docs & metadata:** Added [TableCSV.com](https://tablecsv.com) web demo links and updated PyPI project URLs.

## [1.0.1] - 2026-11-28

### Security & Hardening
- **Resource bounds:** Added `max_pages`, `max_page_pixels`, and `max_total_pixels` guardrails in `ExtractionConfig` and `pdf_loader`, preflighting PDF `/MediaBox` sizes and embedded XObjects before rendering, validating `72 <= dpi <= 600`, and wrapping `PdfiumError` / `DecompressionBombError` as `ValueError`.
- **CSV formula injection guard (CWE-1236):** Added `formula_guard` (`"none" | "non_numeric" | "strict"`) across `ExtractionConfig`, `TableGroup.to_csv*`, `export_csvs`, `export_zip`, and CLI `--sanitize-formulas`.
- **Regex & grid safety:** Replaced backtracking patterns in `schema.py` with linear-time regexes and clamped out-of-range horizontal merges (`0 <= c1 < width`) in `normalize_table_grid`.
- **Language pack safety:** Added `_REGISTERED_PACKS_LOCK`, enforced `strict_base_dir=True` during language discovery, and capped ZIP extraction at 64 files / 512 MiB uncompressed.

### Fixed & Improved
- Normalized Unicode whitespace (including `\u00a0`) in `preprocess.clean_cell_text`.
- Fixed CLI batch stem deduplication, escaped Rich markup in `languages`, and unified export error handling.

## [1.0.0] - 2026-11-26

### Added
- **Local OpenCV + RapidOCR engine + native PDF text fast path** (`--text-source auto|ocr|native`, no external OS binaries, offline-ready, automatic OCR fallback for scans and stamped PDFs, and `--workers` multi-core CPU parallelism).
- **Unified PDF & image input** via `extract_tables()` and `pdf2csv-tables extract` (PDFs, single images, multi-frame TIFFs, folders of images, `PIL.Image`, and raw `bytes`).
- **Multi-table detection & schema-matched merging:** bordered and borderless tables, horizontal cell merges, implicit sub-row splitting, banner title promotion, stacked 2-row header flattening, fuzzy header matching, repeated-header deduplication, and headerless cross-page continuation merging.
- **Pythonic outputs:** `.to_records()`, `.to_columns()`, `.to_rows()`, `.to_csv_string()`, `.to_json()`, `.to_markdown()`, lazy `.to_dataframe()` / `.to_polars()`, plus `export_csvs()` and `export_zip()`.
- **Pluggable RapidOCR language packs:** `pdf2csv-tables languages [list|install|add|remove]`, custom ONNX packs, `.zip`/folder packs, RTL ordering, `register_language()`, and `entry_points`.
- **GPU & Docker support:** CPU, NVIDIA CUDA, and AMD ROCm with `pdf2csv-tables doctor` and multi-target Docker images.
- **MIT License** and PEP 561 `py.typed` marker.
