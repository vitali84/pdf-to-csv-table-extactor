# Changelog

See [CHANGELOG.md on GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/CHANGELOG.md) for the full release history.

## 1.0.8 — 2026-12-08

- **Colored-column boundary accuracy & photo/chart false-positive rejection:** Strips thick solid dark fills before line-mask extraction so dark colored status columns keep accurate dividers (no more merging adjacent values with status cells), rejects embedded photo and dense gridded-plot false positives before OCR, and drops degenerate single-cell / ultra-sparse low-confidence noise grids.
- **Partial-width super-headers, merged 2-col titles & border-straddling text:** Preserves partial-width column-group super-headers for stacked header flattening, promotes explicitly full-width-merged 2-column banner titles, and rebalances border-straddling overflow tokens on machine-translated / tightly typeset bordered tables.

## 1.0.7 — 2026-12-07

- **CSV delimiters, European normalization & global number parity:** Added `csv_delimiter` (`--delimiter ","|";"|tab|"|"`), opt-in `normalize_numbers="european"` (`--normalize-numbers european`, `normalize_european_number()`), unified global currency & number-format support across `schema.classify_cell` and CWE-1236 `formula_guard="non_numeric"`, and pixel-verified post-OCR rare currency recovery (`₩`, `₪`, `₽`, `₹`) for 100% digital vs. OCR parity.
- **Per-page 90°/180°/270° scan auto-rotation & oversized photo downscaling:** Added `auto_rotate=True` (`--auto-rotate / --no-auto-rotate`) with per-page orientation detection (including mixed-rotation and Bates-stamped scans), post-rotation deskew, `result.rotated_pages`, and `max_image_dimension=3200` (`--max-image-dim`) OpenCV `INTER_AREA` downscaling for oversized camera photos.
- **OCR confidence, geometry verification & `--strict` mode:** Tracks per-cell OCR confidences (`table.cell_confidences`), reconciles bordered grid rows/cells against OCR output in `result.to_dict()["quality"]` / `manifest.json`, emits warnings via Python's `logging` (`pdf_table_extractor` with `NullHandler`), and adds `strict_verification=True` (`VerificationError`) / CLI `--strict` (exit code `3`).

## 1.0.6 — 2026-12-06

- **Faster OCR & auto-language detection (1.8×–6.7× faster, zero accuracy loss across 51 languages):** Splits RapidOCR into shared decoupled Det + bounded LRU Rec-only caches (deduplicating `PP-OCRv6` across `en`/`ja`/`zh`/`zh_tw`), adds Smart Table-ROI cropped Det and direct float32 Det with single-step 32-aligned resize, `+2 px` narrow-box padding, dynamic Rec `min_w=160` (`320` for Thai), single-pass CTC decoding, Signal-0 deferred default Rec loading, Greek promotion, and Hebrew SVTRv2 arena-free + `<= 3.0×` width-ratio batching (`-300 MiB` RSS).
- **3.3× faster pure-digital PDFs & 4.6× lower debug peak RSS:** Adds a `200 DPI` grayscale `no_smoothpath=True` fast path with lazy thread-safe 250-DPI RGB fallback, 3-point affine native text extraction, OpenCV `ADAPTIVE_THRESH_MEAN_C` + ±2 px skewed-rule projection band, and incremental streaming debug overlays (`max_debug_pages`, `debug_image_format`, `debug_max_width` on `ExtractionConfig`).
- **Thread-safe PDFium & preflight API:** Serializes all `pypdfium2` C calls under `_PDFIUM_LOCK` and exports `inspect_pdf_preflight()` and `is_pdf_page_pure_digital()` from `pdf_table_extractor`.

## 1.0.5 — 2026-12-05

- **Automatic OCR language detection (`--lang auto` / `ocr_lang="auto"`):** Handles English, Latin languages, Chinese, and Japanese in one pass via `PP-OCRv6_rec_small.onnx` with zero extra overhead, and probes locally installed non-v6 script packs (`cyrillic`, `ar`, `he`, `ko`, `hi`, `th`, `el`, `ta`, `te`, `ka`) without downloading anything unexpectedly. Supports `ocr_lang_hint`, numeric/cover-page deferral, document-level locking across workers, and `result.detected_ocr_lang`.
- **Built-in right-to-left Hebrew (`he`) OCR:** Adds first-class Hebrew (`he`, RTL) using the Apache-2.0 [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) SVTRv2 INT8 CTC model (SHA-256 verified, logical Unicode output without `python-bidi`), bringing built-in support to **51 languages** (4 RTL).
- **Multi-worker & E2E improvements:** Pure digital PDFs under `ocr_lang="auto"` now run across all workers immediately instead of prefetching sequentially, `AutoLangState` is lock-protected for hybrid fallback, tableless scans return `detected_ocr_lang=None`, and a static cell-by-cell E2E fixture suite covers all 51 languages plus 16 scanned/digital/hybrid scenarios.

## 1.0.4 — 2026-12-01

- **Adaptive Det + Selective Rec OCR:** Snaps normal-font pages into fixed GPU-friendly Det buckets (`1280`, `1600`, `1920`) while keeping dense grids full-res, discards prose boxes after `Det`, and runs `Rec` only on full-res table cell crops (~2.5×–2.9× faster on CPU, ~2.0×–2.9× faster on GPU).
- **Container cgroup quotas & worker recovery:** Respects Linux cgroup v2/v1 CPU limits in 1–2 vCPU containers and avoids leaving idle native-text workers throttled for later OCR batches.
- **ROCm language packs & hardening:** Added `--engine onnx|torch|both` to `languages install`, tracked `.pth` weights in `list_languages()` / `remove_language()`, preserved flanked native tables on mixed pages, guarded `< 2 px` boxes and `NaN` confidences, tightened `schema.py`, preserved native `|` characters, and pinned `rapidocr>=3.10.0,<4.0`.

## 1.0.3 — 2026-11-29

- **Bounded-RAM page streaming:** Streams PDFs, multi-frame TIFFs, and image folders lazily (`<= 1` rendered page in RAM when `workers=1`, `<= N` pages in flight when `workers=N`) while preserving exact page order.
- **Lifecycle & hardening fixes:** Deterministic PDF/TIFF handle cleanup, single-worker GPU clamp for hybrid/stamped PDFs, cumulative `max_total_pixels` enforcement, strict `ExtractionConfig` and `formula_guard` validation, CLI stem fixes, and streaming ZIP decompression byte caps.

## 1.0.2 — 2026-11-28

- **50 built-in OCR languages:** Expanded built-in packs to 50 languages across the 15 RapidOCR script packs.
- **Docs & metadata:** Added [TableCSV.com](https://tablecsv.com) web demo links and expanded PyPI URLs.

## 1.0.1 — 2026-11-28

- **Security & resource limits:** Added `max_pages`, `max_page_pixels`, `max_total_pixels`, CWE-1236 `formula_guard` (`--sanitize-formulas`), linear-time regexes, thread-safe language registry, and ZIP extraction caps.

## 1.0.0 — 2026-11-26

- **Initial release:** Local OpenCV + RapidOCR engine with fast native PDF text path (`--text-source auto`), unified PDF/image/folder ingestion, schema-matched multi-page CSV merging, Pythonic outputs, pluggable RapidOCR language packs, and CPU/CUDA/ROCm + Docker support.
