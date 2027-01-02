# Changelog

Full release history: [CHANGELOG.md on GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor/blob/master/CHANGELOG.md).

## 1.1.11 — 2027-01-02

- Guarded `< 0.90` core-script auto-language short-circuits with dominant native alphabetic (`>= 70%`) and alphanumeric (`>= 45%`) share checks so sparse mixed-ASCII hallucinations cannot lock before remaining core scripts are probed (`opencv_backend.py`).
- Added starved wide-crop non-Latin recovery under `ocr_lang="auto"` to bypass `PP-OCRv6` Case A/B fast paths on under-filled wide lines, prioritize starved crops during probing, evaluate the `2.0x` alphanumeric recovery gate strictly over starved crops, exempt credible multi-char Japanese/Chinese crops, and preserve `180°` recovery (`opencv_backend.py`).
- Added zero-overhead OCR token orientation tracking (`_OcrOrientationStats`) to roll mistaken `90°`/`270°` `doc_ori` rotations (including zero-table and probe-fallback effective angles) back to upright `0°` when tokens are predominantly vertical, isolating `AutoLangState` while retaining rotated tables as backup if upright yields nothing (`opencv_backend.py`).
- Added complex-script-gated native PDF text-object hint analysis (zero extra PDFium FFI calls on Latin/CJK pages) to suppress Chromium/Skia stacked combining-mark `/ActualText` ghosts (ignoring invisible `3 Tr` objects, rotated text, and aliased Form XObjects), reconcile multi-glyph continuation clusters and generated spaces, attach floating combining marks, keep tightly-kerned Arabic RTL pairs joined, and guard non-finite charboxes (`pdf_loader.py`).
- Expanded unit and real-PDFium tests across `tests/test_backends.py` and `tests/test_pdf_loader.py` (`601` tests).

## 1.1.10 — 2026-12-29

- Migrated all 25 named Latin language packs (`de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `sw`, `tl`, `ms`, `uz`, `az`, `af`, `ca`, `hr`) to the default `PP-OCRv6_rec_small` (`LangRec.EN`) model, improving diacritics and degraded-scan recall (Hungarian, Romanian, Polish, Turkish, Nordic, Azerbaijani) with zero extra downloads while preserving explicit `--lang latin` and regional aliases on `latin_PP-OCRv5` (`languages.py`, `README.md`, `docs/languages-gpu.md`).
- Accelerated rotated multi-page `ocr_lang="auto"` extraction with interleaved orientation/script probing (`_score_orientation_pair`), probe-hint reuse, margin-guarded core short-circuiting, and stricter `ta`/`te`/`ka` Indic/Georgian disambiguation (`opencv_backend.py`).
- Added CC-validated sole-`picture` fallback strictly for standalone `"image"` inputs so tightly cropped table screenshots recover cleanly with zero chart, flowchart, or photo regressions (`opencv_backend.py`).
- Deferred `AutoLangState` locking on sparse-crop pages (`<= 1` crop, such as tiny cover logos) without triggering false `ocr_lang_uncertain=True` or unnecessary non-v6 script probes (`opencv_backend.py`).
- Expanded unit and real-OCR E2E coverage across `test_languages.py`, `test_backends.py`, `test_auto_language_e2e.py`, and `test_layout.py` (`595` tests).

## 1.1.9 — 2026-12-28

- Hardened model downloads and offline execution with a shared `_download_utils.py` (`StrictHTTPSRedirectHandler`, streaming `max_bytes` + SHA-256 atomic `.part` installs, and unified `PDF2CSV_OFFLINE=1` enforcement across `languages.py`, `layout.py`, and `opencv_backend.py`), read-only `PDF2CSV_LANG_DIR` cached det/rec resolution, Arabic BOM `0xFEFC` fix, and `rec_img_shape`/path-traversal validation.
- Hardened CSV exports, debug overlays, and logging against Unicode whitespace/control/BOM CWE-1236 formula bypasses, symlink/`O_NOFOLLOW` target attacks, path-containment and ZIP-member escapes, long UTF-8 filename stems, and PII leaks (`exporter.py`, `debug_viz.py`, `pipeline.py`).
- Added memory/DoS bounds and ingestion/GPU fixes: `PP-LCNet` pre-resize center crops (`<= 196 KB`), bounded `deskew_image()` pixel budgets (`"L"` fast path), raw-box ligature preservation, 16-bit grayscale & `PA`/`RGBa` white compositing, anchored PDF sniffing, pre-downscale pixel/strip caps, and hardened `*_VISIBLE_DEVICES` / cached `ctypes` GPU probing (`layout.py`, `preprocess.py`, `pdf_loader.py`, `hardware.py`).
- Improved CV table detection, OCR backend parity, and schema/CLI handling: dense/tilted grid clustering and horizontally padded `_KERNEL_V_PROJ_BAND`, zebra-table exemptions, consensus bands in `build_roi_scoped_table_grid()`, full-width invoice prose exemptions, RTL embedded-LTR run preservation, unified Category 3/4 orientation/zero-table fallback with cloned `AutoLangState` and thread-local diagnostic snapshots, GPU 1-worker clamping, parallel multi-strip debug drain and unique-page counters, stricter `schema.py` header/combining-mark/pruning rules, defensive `csv_rows()` copies, and `--lang-dir` / `--header-similarity` / case-insensitive CLI fixes (`cv_tables.py`, `opencv_backend.py`, `pipeline.py`, `schema.py`, `models.py`, `cli.py`).
- Pinned all GitHub Actions workflows to exact commit SHAs with least-privilege permissions, added cross-platform security/CLI/edge-case/pipeline E2E tests and a `test-rtl` CI job, and expanded the test suite to `587` tests.

## 1.1.8 — 2026-12-27

- Added a low-v6 median confidence floor (`_AUTO_CAND_LOW_V6_MIN_MEDIAN = 0.55` when `>= 4` probe crops score `< 0.70`) and gated early short-circuits on `qualifies == True` in `_auto_detect_and_recognize()`, preventing sparse foreign-script hallucinations on severely degraded/upside-down pages from prematurely locking `AutoLangState` or short-circuiting later valid script candidates (`opencv_backend.py`).
- Guarded `_extract_scanned_with_layout()` with `probe_ran_fallback` so zero-table borderless fallback is not re-run on a superseded `doc_ori` orientation after `_finish_after_probe_rotation()` already ran fallback and returned zero tables, and aligned upright `0°` processed/rotated page tracking and diagnostics when upright fallback invokes OCR (`opencv_backend.py`).
- Added unit regression tests covering sparse-hallucination rejection, short-circuit blocking, mixed bilingual lock preservation, and post-probe zero-table fallback deduplication (`tests/test_backends.py`).

## 1.1.7 — 2026-12-26

- Unified scanned-PDF and standalone-image Category-4 pipelines with three-pass zero-table borderless fallback (`_find_zero_table_fallback_rois()`, `_extract_zero_table_borderless_fallback()`, and `_has_substantial_unlabeled_ink()`) for receipts, invoices, mobile app cards, and sparse-layout aged scans while keeping charts, flowcharts, and 2-column wrapped prose at zero tables (`opencv_backend.py`).
- Added `_find_consensus_column_bands()` with descending gutter-width greedy split pruning and tight-gutter close-up photo retry in `detect_borderless_tables()` (`cv_tables.py`).
- Added zero-PII extraction diagnostics (`ocr_invoked_pages`, `ocr_token_count`, `zero_table_fallback_pages`, `borderless_prose_rejected`, `layout_label_counts`) to `ExtractionResult`, `to_dict()`, and `build_manifest()` (`models.py`, `exporter.py`, `pipeline.py`, `opencv_backend.py`, `cv_tables.py`).
- Added 19 real-world and mobile JPEG E2E fixtures (`tests/test_mobile_jpeg_e2e.py`, `tests/test_real_world_scans_e2e.py`) with JPEG-vs-scanned-PDF parity tests and optional `ko` script-pack skip guards.

## 1.1.6 — 2026-12-25

- Added per-ROI native → OCR fallback under `text_source="auto"` when an `egret-medium`-confirmed `Table` ROI fails native extraction (including per-grid fallback inside multi-grid bordered ROIs), guarded by unexplained-ink masking and ROI height so clean digital banners, callouts, and `"Page N"` separator pages incur zero extra OCR/layout overhead (`opencv_backend.py`).
- Resolved RTL ordering dynamically for both fallback OCR tables and attached native external captions after auto-language lock (`opencv_backend.py`).
- Unified `FPDFText_GetUnicode` CMap scanning across preflight (`inspect_pdf_preflight`, `is_pdf_page_pure_digital`) and token extraction to reject broken `/ToUnicode` fonts emitting `>= 3` unmapped `cp == 0` or control codes (`> 15%`) identically without double-rendering (`pdf_loader.py`).
- Added `tight_native_gaps` EM-box height compensation in `build_roi_scoped_table_grid()` so compact digital borderless tables with tall PDFium `loose=True` boxes extract natively without collapsing columns (`cv_tables.py`).

## 1.1.5 — 2026-12-23

- Added automatic upright `0°` fallback when `doc_ori` misrotates a scanned or hybrid page and yields `0` tables, clearing bogus `rotated_pages` warnings on recovery and isolating unlocked `AutoLangState` during speculative rotated/probe passes (`opencv_backend.py`).
- Added `ExtractionResult.ocr_lang_uncertain` (also serialized in `to_dict()` and `build_manifest()` when `True`) to flag failed/non-credible auto-language detection without affecting clean numeric-only scans (`models.py`, `exporter.py`, `pipeline.py`, `opencv_backend.py`).
- Added optional mid-page cooperative `cancel_check` hook on `extract_tables()` wired through layout detection, DBNet Det, orientation/language probes, and `<= 48`-crop OCR recognition batches (`pipeline.py`, `opencv_backend.py`).

## 1.1.4 — 2026-12-16

- Added automatic per-word OCR homoglyph cleanup (`normalize_ocr_homoglyphs` in `preprocess.py`, wired into `opencv_backend.py`) fixing mixed Cyrillic/Latin (`CуMма` → `Сумма`, `Tоtal` → `Total`, optional Ukrainian/Belarusian `I↔І`/`i↔і`), Greek/Latin (`Tιμή` → `Τιμή`, guarding SI/math units like `μA`/`MΩ`/`ΔT`), Greek/Cyrillic (`Кοличество` → `Количество`), and mixed fullwidth/ASCII Latin (`Ｔotal` → `Total`), while leaving pure single-script tokens (`PDF`, `USB`, `A4`), ambiguous all-lookalike tokens, and native PDF text untouched.
- Replaced fuzzy OCR cell checks across all 67 static fixtures (`51` scanned language fixtures + `16` scenario fixtures) with strict character-exact assertions and mixed-script homoglyph guards.

## 1.1.3 — 2026-12-15

- Hardened Windows model downloads, cache removals, and directory swaps against transient `PermissionError` (`WinError 5`) file locks from concurrent threads or antivirus scanners via bounded backoff retries (`languages.py`, `layout.py`).
- Avoided opening Win32 file handles via `Path.resolve()` on every layout cache lookup on Windows (`os.name == "nt"`), using pure path normalization instead (`layout.py`).

## 1.1.2 — 2026-12-15

- Filtered low-confidence (`< 0.70`) default-v6 OCR crops before script/language classification so hallucinated Kana/CJK glyphs on cursive Arabic/Persian scans no longer lock `auto` detection to `ja`, and deferred fallback locking across up to 3 pages when page 1 is degraded/low-confidence (`opencv_backend.py`).
- Kept the downstream orientation verification probe active when `PP-LCNet_x1_0_doc_ori_onnx` predicts a non-0° rotation with moderate confidence (`0.70 <= confidence < 0.85`) so bogus `180°` flips are caught and undone cleanly, and excluded net-0° cancelled rotations from `ExtractionResult.rotated_pages` (`opencv_backend.py`, `pipeline.py`).
- Added unit and real-OCR E2E tests for low-confidence Kana hallucinations, degraded page-1 deferral, wrong-180° recovery, and rotated Arabic/Persian scans (`90°`/`180°`/`270°`).

## 1.1.1 — 2026-12-13

- Added EXIF-aware Pillow JPEG DCT `draft()` pre-scaling (48–200 MP phone camera photos decode in ~80–90 ms with 4×–16× lower RAM), single-canvas white RGB alpha compositing (~50% lower peak RAM on large RGBA PNGs), and zero-copy EXIF orientation skipping (`pdf_loader.py`).
- Added automatic vertical slicing at inter-row horizontal gutters for tall scrolling screenshots (`height / width >= 3.0`) so long web-table captures keep full text width and merge cleanly into one table (`pdf_loader.py`).
- Added `_is_false_positive_borderless_prose` in `map_tokens_to_table` to reject 2–3 column wrapped-prose newsletters, articles, and sidebars in promoted-text ROIs and full-page fallback while preserving wide `>= 4`-column spec/bit-field tables, 2–3 column numeric/invoice subtotal blocks, bordered tables, and layout-backed `Table` ROIs (`cv_tables.py`, `opencv_backend.py`).

## 1.1.0.post2 — 2026-12-12

- Documentation-only post-release replacing the README ASCII pipeline diagram with high-DPI light/dark diagrams (PyPI + GitHub) and adding a native Mermaid pipeline diagram in Read the Docs (no code changes).

## 1.1.0.post1 — 2026-12-12

- Documentation-only post-release refreshing the PyPI README, Read the Docs guides, and feature comparison table (no code changes).

## 1.1.0 — 2026-12-11

- Added ONNX Runtime visual page-element layout detection (`docling-layout-egret-medium`, 17 DocLayNet classes — auto-selecting `reduce_range=True` Conv-INT8 on CPU and native FP32 on CUDA/ROCm/MIGraphX GPU providers) and pre-deskew document orientation classification (`PP-LCNet_x1_0_doc_ori_onnx`, `0°`/`90°`/`180°`/`270°`) with release `layout-models-v2` SHA-256 verification, `layout install --variant auto|cpu|gpu|all`, and `PDF2CSV_OFFLINE=1` enforcement (`layout.py`).
- Unified layout-gated extraction (`--layout auto|always`), preserving a `0 ms` ONNX-free fast path for clean pure-digital bordered pages while routing scans, images, and borderless tables through ROI gating, `build_roi_scoped_table_grid()`, external caption-to-title association, and `ExtractionResult.layout_pages`.
- Added `pdf2csv-tables layout [status|install|remove]`, `--layout` (`PDF2CSV_LAYOUT`), `PDF2CSV_LAYOUT_MODEL`, `PDF2CSV_ORI_MODEL`, `PDF2CSV_OFFLINE`, `doctor` layout/provider diagnostics, root exports (`LayoutMode`, `install_layout_models`, `get_layout_status`, `remove_layout_models`), `PREWARM_LAYOUT=1` Docker pre-warming, and `THIRD_PARTY_NOTICES.md`.

## 1.0.8 — 2026-12-08

- Stripped thick solid dark fills before line-mask extraction so dark colored status columns keep accurate column dividers instead of merging adjacent values.
- Rejected embedded photo and dense gridded-plot false positives before OCR, and dropped degenerate single-cell / sparse low-confidence noise grids.
- Preserved partial-width column-group super-headers for stacked header flattening, promoted full-width-merged 2-column title banners, and rebalanced border-straddling overflow tokens on tightly typeset bordered tables.

## 1.0.7 — 2026-12-07

- Added `csv_delimiter` (`--delimiter ","|";"|tab|"|"`), opt-in `normalize_numbers="european"` (`--normalize-numbers european`, `normalize_european_number()`), broader global currency/number handling in `schema.classify_cell` and `formula_guard="non_numeric"`, and pixel-verified post-OCR rare currency recovery (`₩`, `₪`, `₽`, `₹`).
- Added `auto_rotate=True` (`--auto-rotate / --no-auto-rotate`) for per-page 90°/180°/270° scan orientation detection (including mixed-rotation and Bates-stamped scans), post-rotation deskew, `result.rotated_pages`, and `max_image_dimension=3200` (`--max-image-dim`) photo downscaling.
- Added per-cell OCR confidence tracking (`table.cell_confidences`), bordered-grid row/cell fill reconciliation in `result.to_dict()["quality"]` / `<stem>_manifest.json`, `logging` warnings (`pdf_table_extractor` with `NullHandler`), and `strict_verification=True` (`VerificationError`) / CLI `--strict` (exit code `3`).

## 1.0.6 — 2026-12-06

- Split RapidOCR into shared decoupled Det + bounded LRU Rec-only caches (deduplicating `PP-OCRv6` across `en`/`ja`/`zh`/`zh_tw`) and added Table-ROI cropped float32 Det with 32-aligned resize, `+2 px` narrow-box padding, dynamic Rec `min_w=160` (`320` for Thai), and single-pass CTC decoding (1.8×–6.7× faster OCR).
- Disabled ONNX CPU memory arena on Hebrew SVTRv2 (`-300 MiB` RSS) with width-ratio batching, deferred default Rec loading, and Greek promotion in `--lang auto`.
- Added a 200-DPI grayscale `no_smoothpath=True` pure-digital fast path with lazy 250-DPI RGB fallback, 3-point affine PDFium text mapping, OpenCV `ADAPTIVE_THRESH_MEAN_C` + ±2 px skewed-rule projection band, and streaming debug overlays (`max_debug_pages`, `debug_image_format`, `debug_max_width`; 3.3× faster digital PDFs, 4.6× lower debug peak RSS).
- Serialized `pypdfium2` C calls under `_PDFIUM_LOCK` and exported `inspect_pdf_preflight()` and `is_pdf_page_pure_digital()`.

## 1.0.5 — 2026-12-05

- Added `--lang auto` / `ocr_lang="auto"`: runs `PP-OCRv6_rec_small.onnx` first (English, Latin, Chinese, Japanese) and probes only locally installed non-v6 script packs (`cyrillic`, `ar`, `he`, `ko`, `hi`, `th`, `el`, `ta`, `te`, `ka`) without downloading models during extraction. Added `ocr_lang_hint`, cover/numeric-page deferral, document-level locking across workers, and `result.detected_ocr_lang`.
- Added built-in Hebrew (`he`, RTL) via the Apache-2.0 [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) SVTRv2 INT8 CTC model (SHA-256 verified, logical Unicode output without `python-bidi`), bringing built-in coverage to 51 languages (4 RTL).
- Skipped sequential auto-detect prefetch on pure digital PDFs (`ocr_candidate_count == 0`), lock-protected `AutoLangState`, returned `detected_ocr_lang=None` on tableless scans, and added static E2E cell-by-cell fixture suites across all 51 languages and 16 scenarios.

## 1.0.4 — 2026-12-01

- Added Adaptive Det + Selective Rec OCR: snaps normal-font pages into GPU-friendly Det buckets (`1280`, `1600`, `1920`) while keeping dense grids at full resolution, discards prose boxes after `Det`, and runs `Rec` only on table-region text boxes (~2.5×–2.9× faster CPU, ~2.0×–2.9× faster GPU).
- Read Linux cgroup v2/v1 CPU limits so ONNX Runtime does not oversubscribe 1–2 vCPU containers, and avoided leaving idle native-text workers throttled for later OCR batches.
- Added `--engine onnx|torch|both` to `languages install`, tracked `.pth` weights in `list_languages()` / `remove_language()`, preserved flanked native tables on mixed pages, guarded `< 2 px` boxes and `NaN` confidences, tightened `schema.py`, preserved native `|` characters, and pinned `rapidocr>=3.10.0,<4.0`.

## 1.0.3 — 2026-11-29

- Replaced eager page rendering with lazy page-by-page streaming (`open_input_pages()`, `extract_pages_streaming()`): `<= 1` rendered page in RAM with `workers=1`, `<= N` pages in flight with `workers=N`, preserving exact page order.
- Added deterministic PDF/TIFF handle cleanup, single-worker GPU clamp for hybrid/stamped PDFs, cumulative `max_total_pixels` enforcement, strict `ExtractionConfig` / `formula_guard` validation, CLI stem fixes, and streaming ZIP decompression byte caps.

## 1.0.2 — 2026-11-28

- Expanded built-in OCR language coverage to 50 languages across the 15 RapidOCR script packs.
- Added [tablecsv.com](https://tablecsv.com) web demo links and updated PyPI project URLs.

## 1.0.1 — 2026-11-28

- Added `max_pages`, `max_page_pixels`, `max_total_pixels`, CWE-1236 `formula_guard` (`--sanitize-formulas`), linear-time regexes in `schema.py`, thread-safe language registry, and ZIP extraction caps.

## 1.0.0 — 2026-11-26

- Initial release: local OpenCV + RapidOCR engine with native PDF text fast path (`--text-source auto`), PDF/image/folder input, schema-matched multi-page CSV merging, CSV/JSON/Markdown/DataFrame outputs, pluggable RapidOCR language packs, and CPU/CUDA/ROCm + Docker support.
