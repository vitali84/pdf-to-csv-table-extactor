# Changelog

Notable changes to `pdf-to-csv-table-extractor`.

## [1.1.11] - 2027-01-02

### Fixed
- **Core auto-language short-circuit native-script share guard (`backends/opencv_backend.py`):** Required `< 0.90` core-script short-circuits in `_auto_detect_and_recognize()` to achieve both a dominant native alphabetic share (`>= 70%`) and alphanumeric share (`>= 45%`), preventing sparse mixed-ASCII hallucinations (e.g., Thai probing on Hebrew scans) from locking before remaining core scripts are evaluated.
- **Starved non-Latin `--lang auto` recovery (`backends/opencv_backend.py`):** Detected wide text crops (`aspect >= 3.0`, `h >= 10`, `w >= 48`) where `PP-OCRv6` produces empty or severely under-filled output (e.g., high-confidence 1–2 character Latin homoglyphs on wide Cyrillic, Arabic, Indic, or Korean lines), bypassed Case A/B fast paths and `v6_credible`, ranked starved crops first during candidate probing, and evaluated the `2.0x` alphanumeric recovery gate strictly over starved crops so numeric/English table cells do not block non-Latin script detection. Exempts credible multi-character Japanese/Chinese crops and preserves `180°` orientation recovery on starved pages.
- **Sideways `90°`/`270°` orientation rollback (`backends/opencv_backend.py`):** Tracked horizontal (`w >= 1.15 * h`) vs. vertical (`h >= 1.35 * w`) OCR token orientations per page (`_OcrOrientationStats`) with zero extra inference overhead on valid rotations, rolling mistaken `90°`/`270°` `doc_ori` turns (including zero-table fallback and probe-fallback effective angles) back to upright `0°` when OCR tokens are predominantly vertical (`vert >= 4` and `vert >= 2 * horiz + 2`), while isolating `AutoLangState` and keeping rotated tables as backup if upright `0°` yields nothing.
- **Complex-script native PDF text extraction (`pdf_loader.py`):** Added complex-script-gated PDFium text-object hint analysis (`_collect_complex_script_hints_locked` / `_analyze_complex_script_text_objects`, zero extra PDFium FFI calls on Latin/CJK pages) to suppress Chromium/Skia stacked combining-mark `/ActualText` duplicate ghosts while ignoring invisible `3 Tr` text objects, rotated text, and aliased Form XObject signatures; reconciled multi-glyph `/ActualText` continuation clusters via deferred x-bound expansion and `FPDFText_IsGenerated` space suppression; attached floating combining marks before line-break checks; kept tightly-kerned Arabic RTL glyphs joined; and guarded `NaN`/`Inf` charboxes cleanly.

### Testing
- **Expanded unit & real-PDFium coverage (`tests/test_backends.py`, `tests/test_pdf_loader.py`):** Added 6 new test suites covering core short-circuit native-script ratios, starved wide-crop non-Latin recovery (including Case A bypass, CJK guards, mixed numeric tables, and `180°` recovery), sideways `90°`/`270°` rollback (including `_dispatch_selective_ocr` anisotropic rescaling and `probe_ran_fallback` effective-angle handling), and complex-script native PDF `/ActualText` ghosts, `3 Tr` invisibility, continuation clusters, explicit spaces, aliased Form XObjects, and zero-walk gating (`601` tests).

## [1.1.10] - 2026-12-29

### Fixed & Improved
- **Named Latin language packs migrated to `PP-OCRv6_rec_small` (`languages.py`, `README.md`, `docs/languages-gpu.md`):** Routed all 25 named Latin language packs (`de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `sw`, `tl`, `ms`, `uz`, `az`, `af`, `ca`, `hr`) to the built-in `PP-OCRv6_rec_small` (`LangRec.EN`) model with zero extra model downloads, improving diacritic accuracy and degraded-scan recall across Hungarian (`ő`/`ű`), Romanian (`ă`/`ț`), Polish (`ł`), Turkish (`ı`/`ş`), Nordic (`å`/`ä`/`ö`), and Azerbaijani (`ə`). Preserved the explicit `latin` pack and regional Latin aliases on `latin_PP-OCRv5` (`LangRec.LATIN`) for backward compatibility, and updated `canonical_detected_lang_code()` to recognize both `EN` and `LATIN` hint packs.
- **Rotated multi-page `ocr_lang="auto"` speedups & strict Indic disambiguation (`backends/opencv_backend.py`):** Added interleaved orientation/script-candidate probing (`_score_orientation_pair`, `_prioritize_probe_script`, probe hint propagation across pages) and calibrated core-candidate short-circuiting with margin checks (`_ORIENT_CORE_SHORTCIRCUIT_MARGIN`, `_AUTO_CORE_SHORT_CIRCUIT_*`) to cut rotated multi-page `auto`-language latency dramatically while tightening `ta`/`te`/`ka` script disambiguation so Indic/Georgian candidates never confuse cross-script probes.
- **Standalone sole-`picture` cropped table screenshot recovery (`backends/opencv_backend.py`):** Added a strictly-gated fallback for standalone images (`page.source_type == "image"`) whose only layout detection is `picture` (such as tightly cropped mobile/desktop table screenshots), running CC-validated borderless/bordered recovery while keeping embedded PDF figures, charts, flowcharts, and photos at zero false-positive tables.
- **Sparse-crop auto-language deferral (`backends/opencv_backend.py`):** Deferred `AutoLangState` locking without setting false `ocr_lang_uncertain=True` when a page yields `<= 1` OCR crop (e.g., tiny cover logos or sparse hybrid stamps), skipping wasteful non-v6 script probing until a real content page is encountered.

### Testing
- **Expanded regression & E2E coverage (`tests/`):** Added unit and real-OCR E2E tests across `tests/test_languages.py`, `tests/test_backends.py`, `tests/test_auto_language_e2e.py`, and `tests/test_layout.py`, bringing the suite to `595` tests.

## [1.1.9] - 2026-12-28

### Security & Hardening
- **Verified model downloads & strict offline mode (`_download_utils.py`, `languages.py`, `layout.py`, `opencv_backend.py`):** Added shared hop-by-hop `StrictHTTPSRedirectHandler`, streaming `max_bytes` caps, SHA-256 verified atomic `.part` installs across RapidOCR weights/dicts and layout models, and unified `PDF2CSV_OFFLINE=1` enforcement (including read-only `PDF2CSV_LANG_DIR` cached det/rec resolution and deferred `mkdir`). Also fixed Arabic BOM `0xFEFC` handling, skipped dot-prefix backup files, forwarded custom `rapidocr_lang` fields, and validated `rec_img_shape` and backslash traversal paths.
- **CSV formula guard, symlink refusal & zero-PII logging (`exporter.py`, `debug_viz.py`, `pipeline.py`):** Hardened CWE-1236 `formula_guard` against leading Unicode whitespace, control characters, and BOM prefixes; added `_safe_group_slug`, UTF-8 byte-capped stems/slugs, output-directory containment and flat ZIP member validation, `O_NOFOLLOW`/symlink refusal on output writes, and zero-PII `Table G{group_id}` logging.
- **Memory/DoS caps & supply-chain hardened workflows (`layout.py`, `preprocess.py`, `pdf_loader.py`, `.github/workflows/{ci,release}.yml`):** Pre-resized `PP-LCNet` orientation center crops (`<= 196 KB`), bounded `deskew_image()` pixel budgets with a grayscale `"L"` fast path, enforced pre-downscale `pixel_counter` and directory/sequence vertical strip caps, pinned all GitHub Action steps to exact commit SHAs with `permissions: contents: read`, and fixed prerelease flags (`--prerelease --latest=false`) and lowercase GHCR image tagging.

### Fixed & Improved
- **CV grid detection, preprocessing & RTL ordering (`cv_tables.py`, `preprocess.py`):** Capped `row_tol`/`col_tol` with centroid clustering on dense grids, added horizontally zero-padded `_KERNEL_V_PROJ_BAND` dilation and scaled horizontal merge detection for tilted grids, exempted regular zebra-shaded tables (`_is_regular_shaded_table_grid`), integrated consensus column bands into `build_roi_scoped_table_grid()` and 3-band borderless refinement, exempted full-width invoice prose blocks, deduplicated coarse outer frames, preserved embedded LTR/numeric runs in `_order_rtl_line_tokens()`, and guarded `preprocess_page()` for `ensure_full_rgb`, empty, non-`uint8`, and RGBA inputs.
- **OCR backend, orientation fallback & auto-language parity (`backends/opencv_backend.py`, `layout.py`):** Unified Category 3 and Category 4 orientation layout and zero-table borderless fallback (adding pre-return 180° probing, upright `doc_ori < 0.70` fallback, cloned `AutoLangState` during 0° verification, and thread-local diagnostic snapshot/reset/restore), hardened Signal-0 alpha-ratio gating and coverage-penalized scoring, deferred auto-language lock when no extra script packs are installed, added per-session GPU locking and 1-worker GPU clamping for `layout="always"`/`borderless_tables`, guarded `is_custom_det_pack` Torch resolution, skipped empty crops in `_WhitePaddedCtcRecognizer`, and made `rotated_pages` ordering deterministic.
- **PDF/image ingestion, GPU probing, schema, models & CLI (`pdf_loader.py`, `hardware.py`, `pipeline.py`, `schema.py`, `models.py`, `cli.py`):** Preserved raw-box ligatures, added 16-bit grayscale and `PA`/`RGBa` white compositing plus anchored PDF sniffing, hardened `*_VISIBLE_DEVICES` handling, vendor-matched PyTorch distrust, cached `ctypes` runtime GPU probing, `gpu_id` bounds, and cgroup `OSError` guards. Fixed parallel multi-strip debug streaming drain and unique-page diagnostic counters, required non-empty normalized header pairs while preserving Unicode combining marks and width-gated empty edge-column pruning in `schema.py`, returned defensive copies from `TableGroup.csv_rows()`, and fixed `--lang-dir` CLI precedence, finite `--header-similarity` validation, and case-insensitive batch stem deduplication.

### CI & Testing
- **Expanded cross-platform CI & 587-test suite (`tests/`, `.github/workflows/ci.yml`):** Expanded cross-platform CI (`test-cross-platform`) to run security hardening, CLI, edge-case, and pipeline E2E suites across Linux, macOS, and Windows alongside a dedicated `test-rtl` job; strengthened real-world timetable schema-merge assertions and expanded the full test suite to `587` tests covering all security, CV, OCR, PDF/image, GPU, schema, exporter, and CLI fixes.

## [1.1.8] - 2026-12-27

### Fixed
- **Auto-language hallucination guard on degraded / upside-down foreign-script pages (`opencv_backend.py`):** When `PP-OCRv6` struggles on `>= 4` probe crops (`< 0.70`), candidate script packs in `_auto_detect_and_recognize()` must now also achieve a median confidence `>= 0.55` (`_AUTO_CAND_LOW_V6_MIN_MEDIAN`) across *all* of those low-v6 crops (counting empty outputs as `0.0`), and both early short-circuit branches now require `qualifies == True`. Fixes an edge case where a recognizer (e.g., Hebrew) could emit empty/noise output on most low-v6 crops of an upside-down blurred foreign-script page (`~0.41` overall median) while hallucinating `>= 0.72` strokes on 2–3 lucky crops and prematurely locking `AutoLangState` before clean subsequent pages were read.
- **Stale-orientation zero-table fallback & diagnostics guard (`opencv_backend.py`):** Tracked `probe_ran_fallback` in `_extract_scanned_with_layout()` so `_extract_zero_table_borderless_fallback()` is no longer re-run on the superseded `doc_ori` rotation after `_finish_after_probe_rotation()` already ran fallback on a probe-rotated angle and yielded zero tables — preventing mismatched table coordinates/angles and double-counted OCR diagnostics. Also updates `orig_ocr` from `orig_diag_snapshot[1]` and aligns upright `0°` processed/rotated page records when the upright fallback invokes OCR.
- **Regression tests (`tests/test_backends.py`):** Added `test_auto_lang_rejects_sparse_candidate_hallucination_on_degraded_crops` (including short-circuit blocking and mixed bilingual preservation) and `test_probe_can_fallback_zero_tables_does_not_rerun_superseded_orientation_fallback`.

## [1.1.7] - 2026-12-26

### Fixed & Improved
- **Unified scanned-PDF & JPEG zero-table borderless fallback (`opencv_backend.py`):** Removed the standalone-image divergence so image-only scanned PDFs and JPEGs/PNGs/WebPs execute the exact same Category-4 pipeline. Added `_find_zero_table_fallback_rois()` (covering `document_index`, `form`, `key_value_region`, large monospaced `code` receipts, margin-invariant compact 2-column `text`/`list_item` regions, horizontally paired columns, and tight-first / wide-second vertically stacked row/card boxes) and `_extract_zero_table_borderless_fallback()` (recovering catch-all full-frame desk photos and sparse-layout aged scans gated by in-place `_has_substantial_unlabeled_ink()`, plus wiring zero-table fallback after low/mid-confidence orientation-probe rotations) while keeping charts, flowcharts, short memos, and 2-column wrapped prose at zero tables.
- **Consensus vertical-gutter borderless column recovery (`cv_tables.py`):** Added `_find_consensus_column_bands()` with descending gutter-width greedy split pruning so an isolated spanning summary/VAT row bridging columns no longer collapses `_merge_x_bands` into 1–2 columns, and added a strictly-validated tight-gutter retry in `detect_borderless_tables()` for close-up large-font smartphone receipts where `1.8 * median_h` exceeds clean zero-crossing gutters.
- **Zero-PII extraction diagnostics (`models.py`, `exporter.py`, `pipeline.py`, `opencv_backend.py`, `cv_tables.py`):** Added `ocr_invoked_pages`, `ocr_token_count`, `zero_table_fallback_pages`, `borderless_prose_rejected`, and `layout_label_counts` to `ExtractionResult`, `to_dict()`, and `build_manifest()` — thread-isolated across streaming multi-worker execution and cleanly snapshotted/restored across orientation retries.
- **Real-world scan & mobile JPEG E2E suites (`tests/`):** Added `tests/test_mobile_jpeg_e2e.py` (7 mobile/web JPEG fixtures) and `tests/test_real_world_scans_e2e.py` (12 openly licensed Wikimedia Commons / Internet Archive scans across JPEG, PNG, WebP, and 1-page scanned PDFs, including JPEG-vs-scanned-PDF parity tests and provenance/attribution in `SOURCES.md` and `THIRD_PARTY_NOTICES.md`).

## [1.1.6] - 2026-12-25

### Fixed & Improved
- **Per-ROI native → OCR fallback (`opencv_backend.py`):** Under `text_source="auto"`, when an `egret-medium`-confirmed `Table` ROI (`not is_promoted_text`) has partial or malformed native PDF tokens (e.g., native header row above a vector-outlined/raster table body) that fail native extraction, the pipeline now falls back to selective OCR strictly on the failed grid(s) or ROI crop (including per-grid fallback inside multi-grid bordered ROIs via batched `pending_bordered_grids`), while guarding unbordered ROIs with `_has_unexplained_roi_ink` and raw ROI height (`>= max(24.0, 1.9 * med_native_h)`) so clean digital banners and pale-tinted callouts stay zero-OCR. Also resolves `rtl_flag` dynamically per extracted table and attached native caption after OCR auto-language lock, and runs layout on sparse `<6`-token digital pages when unexplained ink exists outside native tokens (`text_source != "native"`).
- **Missing `/ToUnicode` CMap parity across preflight and extraction (`pdf_loader.py`):** Unified `_scan_textpage_unicodes_locked` and `_is_usable_cmap_counts` across `_textpage_has_usable_native_text` and `_extract_native_pdf_tokens_locked` so real PDFium documents emitting `>= 3` unmapped `cp == 0` / invalid / ASCII control glyphs (`> 15%`) are rejected identically in preflight (`inspect_pdf_preflight`, `is_pdf_page_pure_digital`) and token extraction without double-rendering, while preserving isolated `< 3` PDFium markers.
- **Compact digital borderless table recovery (`cv_tables.py`, `opencv_backend.py`):** Added `tight_native_gaps` compensation to `build_roi_scoped_table_grid()` for native tokens (`used_native=True`), retrying once with an EM-height-adjusted gap threshold (`max(0.95 * med_h, 0.025 * roi_w)`) when PDFium's `loose=True` font-metric boxes (`1.6×–2.1×` ink height) collapse narrow columns on standard `1.6 * med_h` splitting, while keeping single-column prose rejected.

## [1.1.5] - 2026-12-23

### Fixed & Improved
- **Misrotated `doc_ori` upright `0°` fallback (`opencv_backend.py`):** When `PP-LCNet_x1_0_doc_ori_onnx` rotates a page (scanned Category 4 or hybrid Category 3) and extraction yields `0` tables (including after a moderate-confidence `orientation_probe` landing on a non-`0°` angle), the pipeline now retries the upright `0°` page (reusing the already-computed `0°` layout in Category 3). On recovery, it restores the upright processed page and clears the bogus `rotated_pages` entry/warning; normal rotated scans that already find tables incur `0 ms` overhead. Speculative rotated passes also isolate unlocked `AutoLangState` so discarded sideways passes never poison language detection.
- **Auto-language uncertainty tracking (`models.py`, `exporter.py`, `pipeline.py`, `opencv_backend.py`):** Added `AutoLangState.uncertain` and `ExtractionResult.ocr_lang_uncertain` (serialized in both `to_dict()` and `build_manifest()` when `True`) to distinguish failed/non-credible auto-language detection (including offline fallback) from clean auto-detected or pure-numeric scans.
- **Mid-page cooperative cancellation (`pipeline.py`, `opencv_backend.py`):** Added optional `cancel_check: Callable[[], None] | None = None` to `extract_tables()` and `OpenCVBackend`, checked before layout detection, per ROI, per-ROI/full-page DBNet Det, inside orientation/language probe loops, and between OCR recognition batches (`<= 48` crops in RapidOCR, including Stage-2 winning non-v6 `rec_ocr` sessions, and per chunk in `_WhitePaddedCtcRecognizer`).

## [1.1.4] - 2026-12-16

### Fixed & Improved
- **Per-word OCR homoglyph cleanup (`preprocess.py`, `opencv_backend.py`):** Added `normalize_ocr_homoglyphs()` running automatically after OCR recognition (leaving native PDF text untouched) to fix mixed-script homoglyphs emitted by multilingual CTC recognizers — covering **Cyrillic ↔ Latin** (18 pairs + mid-word small-caps `B/H/K/M/T` → `в/н/к/м/т` so `CуMма`/`CyMма` → `Сумма`, plus optional Ukrainian/Belarusian `I↔І`/`i↔і`), **Greek ↔ Latin** (15 pairs, with SI/math symbol guards for `μA`, `MΩ`, `ΔT`, etc.), **Greek ↔ Cyrillic** (11 pairs + 3-script words), and mixed fullwidth/ASCII Latin (`Ｔotal` → `Total`), while leaving pure single-script words (`PDF`, `USB`, `A4`), ambiguous all-lookalike tokens (`CA`, `POP`, `MOM`), and mixed-anchor words untouched.
- **Character-exact fixture regression coverage (`tests/`):** Added `tests/test_scanned_languages_exact_e2e.py` covering all 51 static language fixtures (816 cells, zero fuzzy similarity) and removed all `rapidfuzz.fuzz` cell comparisons from `tests/test_scanned_scenarios_e2e.py` (enforcing char-exact cell matching and zero mixed-script homoglyphs across all 67 static fixtures).

## [1.1.3] - 2026-12-15

### Fixed
- **Windows concurrent model download & cache safety (`languages.py`, `layout.py`):** Added bounded `PermissionError` (`WinError 5`) retry backoff (`_replace_file_with_retry`, `_unlink_file_with_retry`) around atomic ONNX/language-pack replacements and removals so concurrent threads or antivirus real-time scanners on Windows no longer fail downloads, and stopped opening Win32 `Path.resolve()` handles on every cache lookup in `_path_cache_key()` (`os.path.normcase(os.path.abspath(...))` on `nt`).

## [1.1.2] - 2026-12-15

### Fixed & Improved
- **Auto-language detection robustness on cursive RTL/non-Latin scans (`opencv_backend.py`):** Filtered low-confidence (`< 0.70`) default-v6 OCR crops out of script/language classification so hallucinated Kana/CJK glyphs on cursive Arabic/Persian scans no longer trigger false `ja` locks; deferred locking the default-v6 fallback across up to 3 pages when page 1 is degraded/low-confidence (`mean_conf < 0.78` or `> 40%` low-confidence cells) so readable later pages still detect the true script/language.
- **Moderate-confidence orientation verification (`opencv_backend.py`, `pipeline.py`):** Kept the downstream orientation probe enabled when `PP-LCNet_x1_0_doc_ori_onnx` predicts a non-0° rotation with moderate confidence (`0.70 <= confidence < 0.85`) so a wrong `180°` flip on Arabic/Persian/RTL scans is caught and undone automatically, and avoided reporting net-0° cancelled rotations in `ExtractionResult.rotated_pages`.
- **Regression & E2E coverage (`test_backends.py`, `test_auto_language_e2e.py`):** Added unit tests and 8 real-OCR E2E tests covering low-confidence Kana hallucination filtering, degraded-page-1 lock deferral, moderate-confidence wrong-180° recovery, and rotated Arabic/Persian scans across `90°`/`180°`/`270°`.

## [1.1.1] - 2026-12-13

### Fixed & Improved
- **Memory-safe high-MP camera & PNG decoding (`pdf_loader.py`):** Added EXIF-aware Pillow JPEG DCT `draft()` pre-scaling before pixel allocation so 48–200 MP phone camera photos decode at 1/2–1/8 scale in ~80–90 ms with 4×–16× lower RAM; replaced multi-buffer `Image.alpha_composite` with single-canvas white RGB `paste(..., mask=alpha)` (~50% lower peak RAM on large RGBA PNGs) and skipped redundant `ImageOps.exif_transpose` full copies when EXIF orientation is absent/upright.
- **Tall scrolling-screenshot vertical slicing (`pdf_loader.py`):** Automatically slices tall raster images (`width >= 400`, `height > max_image_dimension`, aspect ratio `>= 3.0`) at quiet horizontal inter-row gutters into A4-proportioned strips (`image_index=0, 1, ...`, capped by `MAX_VERTICAL_STRIPS_PER_PAGE = 25` / `max_pages`) so multi-page schema merging stitches long web-table screenshots into one continuous table instead of crushing text width.
- **Borderless wrapped-prose rejection (`cv_tables.py`, `opencv_backend.py`):** Added `_is_false_positive_borderless_prose` in `map_tokens_to_table(..., filter_borderless_prose=True)` to reject 2–3 column multi-column wrapped-prose newsletters, articles, and sidebars in promoted-text ROIs, full-page fallback, and direct borderless callers, while preserving wide `>= 4`-column spec/bit-field tables, 2–3 column numeric/invoice subtotal blocks, bordered tables, and layout-model-backed `Table` ROIs (`build_roi_scoped_table_grid`).

## [1.1.0.post2] - 2026-12-12

### Documentation
- Replaced the ASCII pipeline overview in `README.md` with rendered high-DPI light/dark pipeline diagrams (PyPI-safe `<img>` fallback + GitHub `<picture>`) and enabled native Mermaid rendering in Read the Docs (`mkdocs.yml`, `docs/index.md`); no code changes.

## [1.1.0.post1] - 2026-12-12

### Documentation
- Refreshed PyPI/GitHub README, Read the Docs guides, and feature comparison table (no code changes).

## [1.1.0] - 2026-12-11

### Added
- **Visual page-element layout & document orientation (`layout.py`):** Added ONNX Runtime inference for Baidu `PP-LCNet_x1_0_doc_ori_onnx` (`pp_lcnet_doc_ori.onnx`, `0°`/`90°`/`180°`/`270°` orientation classification before deskew) and IBM `docling-layout-egret-medium` (17 DocLayNet classes) with automatic hardware routing — static Conv-INT8 (`reduce_range=True`, non-VNNI x86-64 / ARM64 safe, `docling_layout_egret_medium.onnx`) on CPU and native FP32 (`docling_layout_egret_medium_fp32.onnx`) on CUDA/ROCm/MIGraphX GPU execution providers — hosted on release `layout-models-v2` with SHA-256 verification and `PDF2CSV_OFFLINE=1` enforcement.
- **Unified layout-gated pipeline (`--layout auto|always`):** Kept pure-digital bordered pages on a `0 ms` ONNX-free fast path under `layout="auto"`, routed scans/images/borderless pages through visual layout ROI gating (rejecting 2-column prose, embedded charts/pictures, and flowcharts), added `build_roi_scoped_table_grid()` for booktabs/zebra tables inside table ROIs, associated nearby `caption` regions with table titles, and tracked `ExtractionResult.layout_pages`.
- **CLI, Python API & Docker pre-warming:** Added `pdf2csv-tables layout [status|install|remove]`, `--layout` (`PDF2CSV_LAYOUT`), `PDF2CSV_LAYOUT_MODEL`, `PDF2CSV_ORI_MODEL`, `PDF2CSV_OFFLINE`, `doctor` layout/provider diagnostics, root exports (`LayoutMode`, `install_layout_models`, `get_layout_status`, `remove_layout_models`), `ARG PREWARM_LAYOUT=1` across `cpu`/`cuda`/`rocm` targets in `Dockerfile`, `tests/test_layout.py` in cross-platform CI, and Apache-2.0 attributions in `THIRD_PARTY_NOTICES.md` (included in PyPI/sdist license files).

## [1.0.8] - 2026-12-08

### Fixed & Improved
- **Colored status columns & photo/chart rejection (`cv_tables.py`):** Stripped thick solid dark fills (`15×15` morphological open) from Otsu thresholding before building ruled-line masks so solid colored status columns (e.g., green `OK` / red `NC`) keep exact column dividers instead of shifting boundaries into cell centers. Rejected embedded high-contrast photo false positives, dense graph-paper plot grids, single-cell (`< 2` populated cells) outputs, and sparse low-confidence bordered noise grids.
- **Partial-width super-headers & merged 2-column titles (`schema.py`):** Prevented `strip_title_banner_rows` from promoting partial-width column-group super-headers to table titles so `flatten_stacked_headers` combines them into compound headers; promoted leading full-width merged title banners on 2-column tables (`(0, 0, 2)`), and dropped degenerate single-populated-cell tables during normalization.
- **Border-straddling overflow tokens (`cv_tables.py`):** Rebalanced single-line multi-token cells whose leading or trailing token crosses a vertical column rule (`>= max(6 px, 20% width)`) into an empty active neighbor cell (recovering machine-translated tables where text runs cross borders) while guarding merges, wrapped prose cells, and unused columns.
- **Mixed-report E2E fixture:** Added a synthetic 4-page hybrid lab report (`tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf`) and regression tests covering embedded photos, colored status columns, 2-col merged titles, gridded charts, and border-straddling native tables.

## [1.0.7] - 2026-12-07

### Added
- **CSV delimiters & European number normalization:** Added `csv_delimiter` (`","`, `";"`, `"\t"`, `"|"`, CLI `--delimiter`) and opt-in `normalize_numbers` (`"none" | "european"`, CLI `--normalize-numbers`, plus root-exported `normalize_european_number()`) across `ExtractionConfig`, `TableGroup.to_csv*`, `ExtractionResult.export_csvs()`, and `export_zip()`.
- **Global number format parity (digital & OCR):** Expanded `schema.classify_cell` and CWE-1236 `formula_guard="non_numeric"` to recognize signed numbers, NBSP/NNBSP thousands grouping, Indian lakh/crore grouping, Swiss apostrophe grouping, accounting parentheses, trailing minus signs, and global currency symbols/codes (`$`, `€`, `£`, `¥`, `₹`, `₪`, `₽`, `₴`, `₩`, `₺`, `zł`, `Rs.`, `руб.`, `ש״ח`, `원`, `円`, `元`, ISO codes) while continuing to escape spreadsheet formulas and cell-reference lookalikes (`-EUR100`, `-$A$1`). Added pixel-verified post-OCR rare currency recovery (`₩`, `₪`, `₽`, CTC-dropped leading `₹`) to match digital extraction across all 13 global regions.
- **Per-page 90°/180°/270° scan auto-rotation (`auto_rotate=True`):** Added per-page orientation detection for sideways and upside-down scanned pages (including mixed-rotation PDFs and Bates-stamped hybrid scans), upright rotation (upgrading lazy digital fast-path pages via `ensure_full_rgb`), post-rotation deskew, and `ExtractionResult.rotated_pages` (CLI `--auto-rotate / --no-auto-rotate`).
- **Oversized raster photo downscaling (`max_image_dimension=3200`):** Added `cv2.INTER_AREA` downscaling for large 12–48 MP raw raster images before copying pixels, grid detection, and OCR (CLI `--max-image-dim <PX>`, `0` to disable).
- **Per-cell OCR confidence, geometry verification & `--strict` mode:** Added per-cell OCR confidence tracking (`TableGroup.cell_confidences`), bordered-grid vs. OCR cell reconciliation (excluding decorative outer double-border frames and thin double header rules), `quality` and `reconciliation` fields in `result.to_dict()` / `manifest.json`, warnings via Python's `logging` (`pdf_table_extractor` with `NullHandler()`), and `strict_verification=True` (`VerificationError`) / CLI `--strict` (exit code `3`).
- **Feature E2E fixture suite:** Added 20 static PDF/JPEG fixtures under `tests/fixtures/feature_e2e/` covering delimiters, global/European formats, per-page rotation, oversized photos, digital-vs-OCR parity, and verification warnings.

## [1.0.6] - 2026-12-06

### Performance & Memory
- **Shared decoupled OCR model caches (`_SharedOcrModelCache`):** Split RapidOCR's coupled `(Det+Rec)` cache into a shared Det-only cache (max 2) and bounded LRU Rec-only cache (max 6) shared across worker threads and `--lang auto` probes, deduplicating `PP-OCRv6_rec_small.onnx` across `en`, `ja`, `zh`, and `zh_tw` while capping CPU Rec intra-op threads (`<= 8`).
- **Table-ROI cropped Det & direct float32 Det:** Ran text detection directly on float32 `det.session` and cropped to bordered-table ROIs when `table_area / page_area < 0.65` (keeping an unshrunk `< 736 px` floor, unique-closest-grid deduplication for `< 12 px`-apart adjacent grids, and a `2.5%`-dilation borderless-table CC gate). Added single-step 32-aligned `INTER_LINEAR` Det resizing, blank-page early exit, `+2 px` horizontal Rec padding for narrow boxes (`bw < 1.6 * bh`), dynamic Rec `min_w=160` (`320` for Thai), and single-pass `_FastCTCDecoder` (1.8×–6.7× faster OCR across dense and auto-language workloads).
- **Hebrew SVTRv2 RAM & accuracy (`_WhitePaddedCtcRecognizer`):** Disabled ONNX CPU memory arena (`-300 MiB` RSS), added `batch_size=4` with `<= 3.0×` width-ratio batch splitting (fixing narrow-digit CTC collapse when mixed with wide lines), direct `blobFromImage` fill, and vectorized CTC decode.
- **Pure-digital 200-DPI grayscale fast path & affine PDF text mapping:** Rendered pure-digital PDFs at `200 DPI` grayscale with `no_smoothpath=True` (gated to `OpenCVBackend` with `denoise=False` and `debug_dir=None`), with a lazy, thread-safe 250-DPI RGB fallback (`ensure_full_rgb`) enforcing `max_page_pixels` and releasing PDF handles once materialized. Replaced per-character `FPDF_PageToDevice` calls with a 3-point affine transform and direct `FS_RECTF` char-box reads (3.3× faster on multi-page digital PDFs).
- **Streaming debug overlays (`_IncrementalTableGrouper`):** Added `max_debug_pages`, `debug_image_format` (`"png" | "jpeg"`), and `debug_max_width` to `ExtractionConfig`, streaming debug overlays and releasing page bitmaps immediately (`50`-page digital `debug=True` peak RSS drops from `1,482 MiB` to `322 MiB`).
- **CV, schema, auto-language, and CSV export speedups:** Switched line detection to OpenCV `ADAPTIVE_THRESH_MEAN_C` with a ±2 px horizontal projection band (improving `0.4°`-skewed rules), `CV_16U` connected components with `CV_32S` overflow fallback, `bisect_left` cell lookup, single-pass `infer_column_types`, short-circuited `headers_match`, fast-path CWE-1236 `sanitize_csv_cell`, Greek promotion, calibrated core-`he` short-circuit, deferred default Rec load, and mtime-cached candidate listing in `--lang auto`.

### Added & Hardened
- **PDFium thread safety & preflight helpers:** Serialized `pypdfium2` C calls in `pdf_loader` under re-entrant `_PDFIUM_LOCK` (never held across generator `yield`) and exported `inspect_pdf_preflight(pdf_source, *, password=None, max_pages=None, pages=None)` and `is_pdf_page_pure_digital(page)`.

## [1.0.5] - 2026-12-05

### Added
- **Automatic OCR language detection (`--lang auto` / `ocr_lang="auto"`):**
  - Added first-pass recognition via `PP-OCRv6_rec_small.onnx` (covering English, Latin languages, Simplified/Traditional Chinese, and Japanese).
  - Probed only locally installed non-v6 script packs (`cyrillic`, `ar`, `he`, `ko`, `hi`, `th`, `el`, `ta`, `te`, `ka`) when confidence dropped, avoiding network downloads during extraction.
  - Added `ocr_lang_hint`, header-first sampling on numeric-heavy tables, numeric-only/cover-page deferral until the first text-bearing table page, native-script comparison on bilingual invoices, document-level locking across sequential and parallel workers, and `ExtractionResult.detected_ocr_lang` (included in `to_dict()` and `manifest.json`, plus root export `is_auto_language`).
- **Built-in right-to-left Hebrew (`he`) OCR:**
  - Expanded built-in coverage from 50 to 51 languages (4 RTL scripts: `ar`, `he`, `fa`, `ur`).
  - Integrated the Apache-2.0 Hebrew SVTRv2 INT8 CTC ONNX model from [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) (`ctc.int8.onnx` + `charset_v2f.txt`, SHA-256 verified via `pdf2csv-tables languages install he`) with a white-padded CTC recognizer (`rec_pad_mode="white"`) outputting logical Unicode directly without `python-bidi`.
- **Static scanned E2E fixture & cell-by-cell validation suites:**
  - Added flatbed-scanned fixtures and cell-by-cell validators covering all 51 languages (`tests/fixtures/scanned_languages/`, `scripts/validate_all_languages_e2e.py`) and 16 multi-page scanned, digital, and hybrid scenarios (`tests/fixtures/scanned_scenarios/`, `scripts/validate_scenarios_e2e.py`, `tests/test_scanned_scenarios_e2e.py`).

### Fixed
- **Multi-worker parallelism & thread safety under `ocr_lang="auto"`:** Skipped sequential auto-detect prefetch on pure digital PDFs (`ocr_candidate_count == 0`) so they run across configured workers right away. Added double-checked locking on `AutoLangState` for hybrid fallback, and added out-of-order worker tests verifying headerless continuations and interleaved same-column-count tables keep exact page order.
- **Tableless scans under `ocr_lang="auto"`:** Returned `detected_ocr_lang=None` (instead of `"en"`) when a scan contains no tables.

## [1.0.4] - 2026-12-01

### Performance
- **Adaptive Det + Selective Rec OCR:** Added glyph-height and grid-density analysis to snap normal-font pages into fixed GPU-friendly Det buckets (`1280`, `1600`, `1920`) while keeping dense/tiny grids at full resolution. Ran `Det` first, discarded non-table prose boxes, and ran `Rec` only on table-region crops from the full-resolution image (0 ms `Rec` on prose-only pages; ~2.5×–2.9× faster CPU, ~2.0×–2.9× faster GPU on `AMD Radeon RX 9070 XT` ROCm 7.1).
- **Container cgroup CPU quotas & worker-pool recovery:** Added Linux cgroup v2/v1 CPU quota detection so ONNX Runtime does not oversubscribe 1–2 vCPU containers, kept thread scaling monotonic across CPU counts, and prevented idle native-text workers from throttling later OCR batches.

### Fixed & Hardened
- **Hybrid pages & OCR stability:** Preserved flanked native tables sitting between raster tables on mixed pages, dropped `< 2 px` degenerate boxes before cropping, guarded against `NaN` OCR confidences, and respected class-level `_run_page_ocr` overrides.
- **Language packs & ROCm Torch:** Added `--engine onnx|torch|both` to `install_language()` / CLI (and `--engine both` in the `rocm` Docker stage), tracked and cleaned up `.pth` weights in `list_languages()` and `remove_language()`, removed `--no-copy` / rejected `copy_files=False`, warned on invalid manifests, respected custom `rapidocr_lang`, and rejected empty manifests.
- **Schema & ingestion fixes:** Fixed stale post-flatten merges and 1-column banner guards in `schema.py`, cleared mismatched `column_x_spans` in `_group_all`, preserved native PDF `|` characters (`strip_pipes=False`), kept pure-LTR lines left-to-right under `rtl=True`, set `DEFAULT_MAX_PAGE_PIXELS = 85_000_000` with explicit `DecompressionBombError` handling, fixed `parse_page_ranges("5-", 3)` and bare `"-"`, tightened `_SIGNED_NUMBER_RE`, pinned `rapidocr>=3.10.0,<4.0`, and expanded cache keys in `OpenCVBackend._get_ocr`.

## [1.0.3] - 2026-11-29

### Performance & Memory
- **Page-by-page streaming & bounded RAM:** Replaced eager full-document rendering with lazy streaming (`open_input_pages` / `OpenedInputPages` and `OpenCVBackend.extract_pages_streaming`). `workers=1` holds at most 1 rendered page in RAM; `workers=N` holds `<= N` pages in flight while preserving page and row order. (`--debug-dir` still retains page images until overlays are written.)

### Fixed & Hardened
- **Resource lifecycle & GPU clamp:** Closed `pypdfium2.PdfDocument` and multi-frame TIFF handles via context managers, clamped GPU OCR to 1 worker on hybrid/stamped PDFs under `auto`/`ocr`, streamed multi-frame TIFFs through one handle, and enforced cumulative `max_total_pixels`.
- **Validation & CLI safety:** Validated `ExtractionConfig` fields and `formula_guard` across all export paths, blocked `\t`/`\r` and trailing newline bypasses in `"non_numeric"` CSV guard, fixed `_unique_column_names` `_N` collisions, normalized batch export stems before deduplication, kept dotted directory names intact, escaped Rich markup in `doctor`, and counted real decompressed bytes when extracting language-pack ZIPs.

## [1.0.2] - 2026-11-28

### Added & Improved
- **50 built-in OCR languages:** Expanded built-in language definitions from 39 to 50 languages across the 15 RapidOCR script packs (adding `id`, `sw`, `tl`, `ms`, `uz`, `az`, `af`, `ca`, `hr`, `mr`, and `ne`) while keeping ~40 regional codes as aliases on `latin`, `cyrillic`, `ar`, and `devanagari`.
- **Docs & metadata:** Added [tablecsv.com](https://tablecsv.com) web demo links and updated PyPI project URLs.

## [1.0.1] - 2026-11-28

### Security & Hardening
- **Resource bounds:** Added `max_pages`, `max_page_pixels`, and `max_total_pixels` limits in `ExtractionConfig` and `pdf_loader`, preflighting PDF `/MediaBox` sizes and embedded XObjects before rendering, validating `72 <= dpi <= 600`, and wrapping `PdfiumError` / `DecompressionBombError` as `ValueError`.
- **CSV formula guard (CWE-1236):** Added `formula_guard` (`"none" | "non_numeric" | "strict"`) across `ExtractionConfig`, `TableGroup.to_csv*`, `export_csvs`, `export_zip`, and CLI `--sanitize-formulas`.
- **Regex & grid safety:** Replaced backtracking patterns in `schema.py` with linear-time regexes and clamped out-of-range horizontal merges (`0 <= c1 < width`) in `normalize_table_grid`.
- **Language pack safety:** Added `_REGISTERED_PACKS_LOCK`, enforced `strict_base_dir=True` during language discovery, and capped ZIP extraction at 64 files / 512 MiB uncompressed.

### Fixed & Improved
- Normalized Unicode whitespace (including `\u00a0`) in `preprocess.clean_cell_text`.
- Fixed CLI batch stem deduplication, escaped Rich markup in `languages`, and unified export error handling.

## [1.0.0] - 2026-11-26

### Added
- Local OpenCV + RapidOCR engine with native PDF text fast path (`--text-source auto|ocr|native`), no external OS binaries, offline execution, automatic OCR fallback for scans and stamped PDFs, and `--workers` multi-core CPU parallelism.
- Unified PDF & image input via `extract_tables()` and `pdf2csv-tables extract` (PDFs, single images, multi-frame TIFFs, folders of images, `PIL.Image`, and raw `bytes`).
- Multi-table detection & schema-matched merging: bordered and borderless tables, horizontal cell merges, implicit sub-row splitting, banner title promotion, stacked 2-row header flattening, fuzzy header matching, repeated-header deduplication, and headerless continuation merging.
- Data exports: `.to_records()`, `.to_columns()`, `.to_rows()`, `.to_csv_string()`, `.to_json()`, `.to_markdown()`, lazy `.to_dataframe()` / `.to_polars()`, plus `export_csvs()` and `export_zip()`.
- Pluggable RapidOCR language packs: `pdf2csv-tables languages [list|install|add|remove]`, custom ONNX packs, `.zip`/folder packs, RTL ordering, `register_language()`, and `entry_points`.
- GPU & Docker support (CPU, NVIDIA CUDA, AMD ROCm, `pdf2csv-tables doctor`), MIT License, and PEP 561 `py.typed` marker.
