# Changelog

All notable changes to `pdf-to-csv-table-extractor` are listed here.

## [1.0.8] - 2026-12-08

### Fixed & Improved
- **Colored status columns & photo/chart false-positive rejection (`cv_tables.py`):** Strips thick solid dark interiors (`15×15` morphological open) from Otsu thresholding before building ruled-line masks so solid colored status columns (e.g., green `OK` / red `NC`) keep exact column dividers instead of shifting boundaries into cell centers. Rejects embedded high-contrast photo false positives (high solid-fill ratio with lines hugging solid blocks), dense graph-paper plot grids, single-cell (`< 2` populated cells) outputs, and ultra-sparse low-confidence bordered noise grids.
- **Partial-width super-headers & merged 2-column titles (`schema.py`):** Prevents `strip_title_banner_rows` from promoting partial-width column-group super-headers (e.g., a spanning group label over the last 2 columns alongside vertically merged left headers) to table titles so `flatten_stacked_headers` combines them cleanly; promotes leading full-width merged title banners on 2-column tables (`(0, 0, 2)`), and drops degenerate single-populated-cell tables during normalization.
- **Border-straddling overflow token rebalancing (`cv_tables.py`):** Rebalances single-line multi-token cells whose trailing or leading token physically crosses a vertical column rule (`>= max(6 px, 20% width)`) into an empty active neighbor cell (recovering machine-translated PDF tables where text runs overflow column borders) while guarding merges, wrapped prose cells, and unused columns.
- **Synthetic mixed-report E2E fixture:** Added a non-confidential 4-page hybrid lab report fixture (`tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf`) and regression suite covering embedded photos, colored status columns, 2-col merged titles, gridded charts, and border-straddling native tables.

## [1.0.7] - 2026-12-07

### Added
- **Configurable CSV delimiters & European number normalization:** Added `csv_delimiter` (`","`, `";"`, `"\t"`, `"|"`, CLI `--delimiter`) and opt-in `normalize_numbers` (`"none" | "european"`, CLI `--normalize-numbers`, plus root-exported `normalize_european_number()`) across `ExtractionConfig`, `TableGroup.to_csv*`, `ExtractionResult.export_csvs()`, and `export_zip()`.
- **Global number format parity (digital & OCR):** Expanded `schema.classify_cell` and CWE-1236 `formula_guard="non_numeric"` to recognize signed numbers, NBSP/NNBSP thousands grouping, Indian lakh/crore grouping, Swiss apostrophe grouping, accounting parentheses, trailing minus signs, and global currency symbols/codes (`$`, `€`, `£`, `¥`, `₹`, `₪`, `₽`, `₴`, `₩`, `₺`, `zł`, `Rs.`, `руб.`, `ש״ח`, `원`, `円`, `元`, ISO codes) while continuing to neutralize spreadsheet formulas and cell-reference lookalikes (`-EUR100`, `-$A$1`). Added pixel-verified post-OCR rare currency recovery (`₩`, `₪`, `₽`, CTC-dropped leading `₹`) so scanned OCR achieves exact parity with digital PDFs across all 13 global regions.
- **Automatic per-page 90°/180°/270° scan orientation (`auto_rotate=True`):** Detects sideways and upside-down scanned pages per page (including mixed-rotation multi-page PDFs and Bates-stamped hybrid scans), rotates them upright (upgrading lazy digital fast-path pages via `ensure_full_rgb`), re-checks deskew once upright, and records corrections in `ExtractionResult.rotated_pages` (CLI `--auto-rotate / --no-auto-rotate`).
- **Oversized raster photo downscaling (`max_image_dimension=3200`):** Automatically downscales oversized 12–48 MP raw raster images using `cv2.INTER_AREA` before copying pixels, grid detection, and OCR (CLI `--max-image-dim <PX>`, `0` to disable).
- **Per-cell OCR confidence, geometry-vs-OCR verification gate & fail-loud mode:** Tracks per-cell OCR confidence (`TableGroup.cell_confidences`), reconciles bordered grid geometry vs. OCR cell population (excluding decorative outer double-border frames and thin double header rules), surfaces `quality` and `reconciliation` metrics in `result.to_dict()` / `manifest.json`, logs structured warnings via Python's `logging` (`pdf_table_extractor`, with `NullHandler()` by default), and adds opt-in `strict_verification=True` (`VerificationError`) / CLI `--strict` (exit code `3`).
- **Real E2E feature fixture suite:** Added 20 static PDF/JPEG fixtures under `tests/fixtures/feature_e2e/` verifying delimiters, global/European formats, per-page rotation, oversized photos, digital-vs-OCR parity, and verification warnings.

## [1.0.6] - 2026-12-06

### Performance & Memory
- **Shared decoupled OCR model caches (`_SharedOcrModelCache`):** Splits RapidOCR's coupled `(Det+Rec)` cache into a shared Det-only cache (max 2) and a bounded LRU Rec-only cache (max 6) shared across worker threads and `--lang auto` probes, deduplicating identical `PP-OCRv6_rec_small.onnx` sessions across `en`, `ja`, `zh`, and `zh_tw` while capping CPU Rec intra-op threads (`<= 8`).
- **Smart Table-ROI Cropped Det & Direct Float32 Det:** Runs text detection directly on float32 `det.session` and crops to bordered-table ROIs when `table_area / page_area < 0.65` (preserving an unshrunk `< 736 px` floor, unique-closest-grid deduplication for `< 12 px`-apart adjacent grids, and a `2.5%`-dilation borderless-table CC gate). Adds single-step 32-aligned `INTER_LINEAR` Det resizing, strict blank-page early exit, `+2 px` horizontal Rec padding for narrow boxes (`bw < 1.6 * bh`), dynamic Rec `min_w=160` (keeping `320` for Thai), and single-pass `_FastCTCDecoder` (**1.8×–6.7× faster** OCR across dense and auto-language workloads).
- **Hebrew SVTRv2 RAM & accuracy improvements (`_WhitePaddedCtcRecognizer`):** Disables ONNX CPU memory arena (`-300 MiB` RSS), uses `batch_size=4` with `<= 3.0×` width-ratio batch splitting (fixing narrow-digit CTC collapse when mixed with wide lines), direct `blobFromImage` fill, and vectorized CTC decode.
- **Pure-digital 200-DPI grayscale fast path & affine PDF text extraction:** Renders pure-digital PDFs at `200 DPI` grayscale with `no_smoothpath=True` (gated strictly to `OpenCVBackend` with `denoise=False` and `debug_dir=None`), with a lazy, thread-safe 250-DPI RGB fallback (`ensure_full_rgb`) enforcing `max_page_pixels` and releasing PDF handles once materialized. Replaces per-character `FPDF_PageToDevice` calls with a 3-point affine transform and direct `FS_RECTF` char-box reads (**3.3× faster** on multi-page digital PDFs).
- **Streaming debug overlays & bounded memory (`_IncrementalTableGrouper`):** Adds `max_debug_pages`, `debug_image_format` (`"png" | "jpeg"`), and `debug_max_width` to `ExtractionConfig`, streaming debug overlays and releasing page bitmaps immediately (`50`-page digital `debug=True` peak RSS drops from `1,482 MiB` to `322 MiB`).
- **Faster CV, schema, auto-language, and CSV export:** Switches line detection to OpenCV `ADAPTIVE_THRESH_MEAN_C` with a ±2 px horizontal projection band (also improving `0.4°`-skewed rules), `CV_16U` connected components with automatic `CV_32S` overflow fallback, `bisect_left` cell lookup, single-pass `infer_column_types`, short-circuited `headers_match`, fast-path CWE-1236 `sanitize_csv_cell`, Greek promotion + calibrated core-`he` short-circuit + Signal-0 deferred default Rec load + mtime-cached candidate listing in `--lang auto`.

### Added & Hardened
- **Global PDFium thread safety & public preflight helpers:** Serializes all `pypdfium2` C calls across `pdf_loader` under re-entrant `_PDFIUM_LOCK` (never held across generator `yield`) and exports `inspect_pdf_preflight(pdf_source, *, password=None, max_pages=None, pages=None)` and `is_pdf_page_pure_digital(page)` from `pdf_table_extractor`.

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
