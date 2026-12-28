"""End-to-end table extraction pipeline orchestrator for PDFs and images."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from dataclasses import replace
from itertools import chain, islice
from pathlib import Path
from typing import Any

from PIL import Image

from pdf_table_extractor.backends import TableExtractionBackend, get_backend
from pdf_table_extractor.backends.opencv_backend import (
    _DEFAULT_EXTRACT_WITH_METADATA,
    AutoLangState,
    OpenCVBackend,
    _accepts_kwarg,
    _resolve_page_workers,
)
from pdf_table_extractor.debug_viz import render_debug_overlay
from pdf_table_extractor.exporter import (
    _ensure_within_directory,
    _open_write_nofollow,
    _safe_export_stem,
)
from pdf_table_extractor.hardware import resolve_accelerator
from pdf_table_extractor.languages import (
    ResolvedRapidOCRLanguage,
    is_auto_language,
    is_rtl_language,
    resolve_rapidocr_config,
)
from pdf_table_extractor.models import (
    DebugImageFormat,
    ExtractedTable,
    ExtractionConfig,
    ExtractionResult,
    PageImage,
    TableGroup,
    VerificationError,
)
from pdf_table_extractor.pdf_loader import InputSource, open_input_pages
from pdf_table_extractor.preprocess import preprocess_page
from pdf_table_extractor.schema import _IncrementalTableGrouper, group_tables

ProgressCallback = Callable[[int, int, str], None]

logger = logging.getLogger(__name__)
_MAX_AUTO_DIGITAL_WORKERS = 4
# Empirically calibrated over 96 clean OCR tables (min clean M/N = 86.5%, max empty rows = 0):
# flags genuine OCR dropout with 0.0% false positives on clean documents.
_MIN_BORDERED_OCR_FILL_RATIO = 0.65


def _write_debug_overlay_page(
    page: PageImage,
    page_tables: list[ExtractedTable],
    table_to_group: dict[tuple[int, int, int], int],
    groups_by_id: dict[int, TableGroup],
    debug_dir: Path,
    stem: str,
    *,
    image_format: DebugImageFormat,
    max_width: int | None,
) -> Path:
    """Render, optionally resize, and immediately write one page's debug overlay to disk."""
    annotated = render_debug_overlay(page, page_tables, table_to_group, groups_by_id)
    if max_width is not None and annotated.width > max_width:
        scale = max_width / float(annotated.width)
        new_h = max(1, round(annotated.height * scale))
        annotated = annotated.resize((max_width, new_h), Image.Resampling.LANCZOS)
    ext = "jpg" if image_format == "jpeg" else "png"
    safe_stem = _safe_export_stem(stem, Path("output"))
    out_path = _ensure_within_directory(
        debug_dir / f"{safe_stem}_page_{page.page_number:03d}_img_{page.image_index}.{ext}",
        debug_dir,
    )
    with _open_write_nofollow(out_path, binary=True) as fh:
        if image_format == "jpeg":
            annotated.save(fh, format="JPEG", quality=82, optimize=True)
        else:
            annotated.save(fh, format="PNG")
    return out_path


def _sort_page_tables_for_grouping(tables: list[ExtractedTable]) -> list[ExtractedTable]:
    if len(tables) <= 1:
        return tables
    return sorted(
        tables,
        key=lambda t: (
            t.bbox.y1 if t.bbox else float(t.table_index_on_page),
            t.table_index_on_page,
        ),
    )


def extract_tables(
    source: InputSource,
    config: ExtractionConfig | None = None,
    *,
    backend: TableExtractionBackend | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_check: Callable[[], None] | None = None,
    debug_stem_override: str | None = None,
) -> ExtractionResult:
    """Run the full document -> preprocessing -> OpenCV/RapidOCR -> schema grouping pipeline.

    `source` may be:
    - A PDF file path (`str | Path`) or raw PDF `bytes`
    - A single image file path (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`),
      raw image `bytes`, or a `PIL.Image.Image`
    - A directory path containing images (loaded in natural filename order as pages 1..N)
    - A sequence/list of image paths, `PIL.Image.Image` objects, or bytes (processed together
      as pages 1..N of one logical document so multi-page tables merge across images)
    """
    cfg = config if config is not None else ExtractionConfig()
    if cfg.text_source not in ("auto", "ocr", "native"):
        raise ValueError(
            f"Unsupported text_source: {cfg.text_source!r}. Expected 'auto', 'ocr', or 'native'."
        )
    if cfg.workers < 0:
        raise ValueError(f"workers must be >= 0 (0 = auto), got {cfg.workers}")

    accelerator = resolve_accelerator(
        cfg.device,
        gpu_id=cfg.gpu_id,
        strict=cfg.strict_device,
    )
    warnings = list(accelerator.warnings)

    active_backend = backend if backend is not None else get_backend(cfg.backend)

    keep_debug_images = cfg.debug_dir is not None
    debug_dir_path = Path(cfg.debug_dir) if cfg.debug_dir is not None else None
    if debug_dir_path is not None:
        debug_dir_path.mkdir(parents=True, exist_ok=True)

    # Pure-digital 200-DPI grayscale + no_smoothpath fast path: strictly gated on OpenCVBackend,
    # default 250 DPI, non-OCR text_source, and non-debug runs (each page is further verified for
    # native text & no large raster image before rendering, with lazy 250-DPI RGB fallback if OCR
    # ever triggers). Custom TableExtractionBackend implementations always receive 250-DPI RGB.
    use_digital_fast_path = (
        isinstance(active_backend, OpenCVBackend)
        and cfg.text_source in ("auto", "native")
        and cfg.debug_dir is None
        and cfg.dpi == 250
        and not cfg.denoise
    )

    stream_debug = keep_debug_images and cfg.merge in ("schema", "none")
    stream_grouper: _IncrementalTableGrouper | None = (
        _IncrementalTableGrouper(cfg) if stream_debug else None
    )
    deferred_debug_pages: list[tuple[PageImage, list[ExtractedTable]]] = []
    debug_images: list[Path] = []
    debug_pages_emitted = 0

    processed_page_set: set[int] = set()
    native_text_page_set: set[int] = set()
    ocr_page_set: set[int] = set()
    raw_tables: list[ExtractedTable] = []
    rotated_pages: dict[int, int] = {}
    layout_pages_list: list[int] = []
    layout_label_counts: dict[str, int] = {}
    ocr_invoked_pages_list: list[int] = []
    diag_counts: dict[str, int] = {}
    ocr_tables_count = 0

    with open_input_pages(
        source,
        mode=cfg.pdf_mode,
        dpi=cfg.dpi,
        pages=cfg.pages,
        fallback_render=cfg.fallback_render,
        extract_native_text=(cfg.text_source != "ocr"),
        max_pages=cfg.max_pages,
        max_page_pixels=cfg.max_page_pixels,
        max_total_pixels=cfg.max_total_pixels,
        max_image_dimension=cfg.max_image_dimension,
        digital_fast_path=use_digital_fast_path,
    ) as opened:
        total_pages = opened.total_pages
        source_path = opened.source_path
        selected_count = opened.selected_count
        total_steps = max(1, selected_count)
        debug_stem = _safe_export_stem(debug_stem_override, source_path)

        ocr_candidate_count = (
            0
            if cfg.text_source == "native"
            else (selected_count if cfg.text_source == "ocr" else opened.estimated_ocr_pages)
        )

        # Resolve RapidOCR language config at most once per document (skipping RapidOCR completely
        # when all pages are pure native PDF text; hybrid fallback still resolves on demand).
        auto_lang_requested = is_auto_language(cfg.ocr_lang)
        auto_state: AutoLangState | None = (
            AutoLangState() if (auto_lang_requested and active_backend.name == "opencv") else None
        )
        resolved_lang: ResolvedRapidOCRLanguage | None = None
        if active_backend.name == "opencv" and ocr_candidate_count > 0:
            resolved_lang = resolve_rapidocr_config(cfg.ocr_lang, lang_dir=cfg.lang_dir)
            warnings.extend(resolved_lang.warnings)

        is_rtl = False
        if active_backend.name == "opencv":
            is_rtl = (
                bool(resolved_lang.pack and resolved_lang.pack.rtl)
                if resolved_lang is not None
                else is_rtl_language(cfg.ocr_lang, lang_dir=cfg.lang_dir)
            )

        resolved_workers = (
            _resolve_page_workers(
                cfg,
                accelerator,
                selected_count,
                ocr_candidate_count,
                may_fallback_ocr=(cfg.text_source in ("auto", "ocr")),
            )
            if isinstance(active_backend, OpenCVBackend)
            else 1
        )
        # On pure-digital multi-page PDFs, >4 auto workers saturate the serial PDFium producer
        # while multiplying peak in-flight bitmap RAM; keep explicit user workers untouched.
        if (
            cfg.workers == 0
            and ocr_candidate_count == 0
            and resolved_workers > _MAX_AUTO_DIGITAL_WORKERS
        ):
            eff_workers = _MAX_AUTO_DIGITAL_WORKERS
            stream_cfg = replace(cfg, workers=eff_workers)
        else:
            eff_workers = resolved_workers
            stream_cfg = cfg

        use_parallel_batch = isinstance(active_backend, OpenCVBackend) and eff_workers > 1

        def _want_more_debug() -> bool:
            if not keep_debug_images:
                return False
            if cfg.max_debug_pages is None:
                return True
            return debug_pages_emitted < cfg.max_debug_pages

        def _record_page_result(
            page_number: int,
            image_index: int,
            page_tables: list[ExtractedTable],
            used_native: bool | None,
            kept_page: PageImage | None,
        ) -> None:
            nonlocal ocr_tables_count, debug_pages_emitted
            processed_page_set.add(page_number)
            if used_native is True:
                native_text_page_set.add(page_number)
            elif used_native is False:
                ocr_page_set.add(page_number)
                ocr_tables_count += len(page_tables)
            for tbl_idx, tbl in enumerate(page_tables, start=1):
                tbl.page_number = page_number
                tbl.image_index = image_index
                tbl.table_index_on_page = tbl_idx
                raw_tables.append(tbl)
            if stream_grouper is not None:
                for tbl in _sort_page_tables_for_grouping(page_tables):
                    stream_grouper.add_table(tbl)
            if kept_page is not None and debug_dir_path is not None and _want_more_debug():
                debug_pages_emitted += 1
                if stream_grouper is not None:
                    out_p = _write_debug_overlay_page(
                        kept_page,
                        page_tables,
                        stream_grouper.table_to_group,
                        stream_grouper.groups_by_id,
                        debug_dir_path,
                        debug_stem,
                        image_format=cfg.debug_image_format,
                        max_width=cfg.debug_max_width,
                    )
                    debug_images.append(out_p)
                else:
                    deferred_debug_pages.append((kept_page, list(page_tables)))

        def _run_opencv_page(
            raw_page: PageImage,
            *,
            eff_resolved: ResolvedRapidOCRLanguage | None,
            eff_rtl: bool,
            meta_accepts_auto: bool,
            uses_default_extract_meta: bool,
        ) -> tuple[list[ExtractedTable], bool, PageImage]:
            assert isinstance(active_backend, OpenCVBackend)
            if uses_default_extract_meta:
                input_page = raw_page
                opt_ctx = active_backend._extraction_options(
                    preprocess=True,
                    layout_pages_out=layout_pages_list,
                    layout_label_counts_out=layout_label_counts,
                    ocr_invoked_pages_out=ocr_invoked_pages_list,
                    diagnostics_out=diag_counts,
                    cancel_check=cancel_check,
                )
            else:
                input_page = preprocess_page(raw_page, deskew=cfg.deskew, denoise=cfg.denoise)
                opt_ctx = active_backend._extraction_options(
                    preprocess=False,
                    layout_pages_out=None,
                    cancel_check=cancel_check,
                )

            with (
                active_backend._capture_rotated_page() as rot_holder,
                active_backend._capture_processed_page() as proc_holder,
                opt_ctx,
            ):
                if auto_state is not None and meta_accepts_auto:
                    page_tables, used_native = active_backend.extract_with_metadata(
                        input_page,
                        cfg,
                        accelerator,
                        resolved_lang=eff_resolved,
                        is_rtl=eff_rtl,
                        auto_state=auto_state,
                    )
                else:
                    page_tables, used_native = active_backend.extract_with_metadata(
                        input_page,
                        cfg,
                        accelerator,
                        resolved_lang=eff_resolved,
                        is_rtl=eff_rtl,
                    )
            rot_page = rot_holder[0] if rot_holder else None
            proc_page = proc_holder[0] if proc_holder else None
            if rot_page is not None and rot_page.rotation_angle in (90, 180, 270):
                rotated_pages[raw_page.page_number] = rot_page.rotation_angle
            debug_page = (
                rot_page
                if rot_page is not None
                else (proc_page if proc_page is not None else input_page)
            )
            return page_tables, used_native, debug_page

        uses_default_extract_meta = isinstance(active_backend, OpenCVBackend) and (
            "extract_with_metadata" not in active_backend.__dict__
            and getattr(type(active_backend), "extract_with_metadata", None)
            is _DEFAULT_EXTRACT_WITH_METADATA
        )

        if use_parallel_batch and isinstance(active_backend, OpenCVBackend):
            pages_iter = iter(opened.pages)
            prefetched_count = 0
            prefetched_exhausted = False
            meta_accepts_auto = _accepts_kwarg(active_backend.extract_with_metadata, "auto_state")
            stream_accepts_auto = _accepts_kwarg(
                active_backend.extract_pages_streaming, "auto_state"
            )
            stream_accepts_rot = _accepts_kwarg(
                active_backend.extract_pages_streaming, "rotated_pages_out"
            )
            stream_accepts_layout = _accepts_kwarg(
                active_backend.extract_pages_streaming, "layout_pages_out"
            )
            stream_accepts_labels = _accepts_kwarg(
                active_backend.extract_pages_streaming, "layout_label_counts_out"
            )
            stream_accepts_ocr_invoked = _accepts_kwarg(
                active_backend.extract_pages_streaming, "ocr_invoked_pages_out"
            )
            stream_accepts_diag = _accepts_kwarg(
                active_backend.extract_pages_streaming, "diagnostics_out"
            )
            stream_accepts_cancel = _accepts_kwarg(
                active_backend.extract_pages_streaming, "cancel_check"
            )
            # When ocr_lang="auto" and OCR pages are expected, probe sequentially until the first
            # text-bearing OCR page locks the script so all parallel worker threads immediately
            # reuse the winning model. Skip prefetch for pure-digital PDFs (ocr_candidate_count==0)
            # so native pages run across all workers immediately.
            if auto_state is not None and ocr_candidate_count > 0:
                while not auto_state.locked:
                    if cancel_check is not None:
                        cancel_check()
                    next_page = next(pages_iter, None)
                    if next_page is None:
                        prefetched_exhausted = True
                        break
                    prefetched_count += 1
                    if on_progress is not None:
                        on_progress(
                            prefetched_count,
                            max(total_steps, prefetched_count),
                            f"Page {next_page.page_number} (image {next_page.image_index + 1})",
                        )
                    page_tables, used_native, debug_page = _run_opencv_page(
                        next_page,
                        eff_resolved=resolved_lang,
                        eff_rtl=is_rtl,
                        meta_accepts_auto=meta_accepts_auto,
                        uses_default_extract_meta=uses_default_extract_meta,
                    )
                    _record_page_result(
                        next_page.page_number,
                        next_page.image_index,
                        page_tables,
                        used_native,
                        debug_page if _want_more_debug() else None,
                    )
                    del next_page, debug_page
                if auto_state.locked and auto_state.resolved is not None:
                    resolved_lang = auto_state.resolved

            remaining_total = selected_count - prefetched_count
            if not prefetched_exhausted:

                def _run_stream_batch(
                    batch_iter: Iterator[PageImage],
                    *,
                    batch_total: int | None,
                    progress_offset: int,
                    batch_keep_debug: bool,
                ) -> list[tuple[int, int, list[ExtractedTable], bool, PageImage | None]]:
                    def _offset_progress(cur: int, tot: int, lbl: str) -> None:
                        if on_progress is not None:
                            on_progress(
                                progress_offset + cur,
                                max(total_steps, progress_offset + tot),
                                lbl,
                            )

                    stream_kwargs: dict[str, Any] = {
                        "total_pages": batch_total,
                        "estimated_ocr_pages": max(0, ocr_candidate_count - len(ocr_page_set)),
                        "on_progress": _offset_progress if on_progress is not None else None,
                        "preprocess": True,
                        "keep_debug_images": batch_keep_debug,
                        "resolved_lang": resolved_lang,
                    }
                    if auto_state is not None and stream_accepts_auto:
                        stream_kwargs["auto_state"] = auto_state
                    if stream_accepts_rot:
                        stream_kwargs["rotated_pages_out"] = rotated_pages
                    if stream_accepts_layout:
                        stream_kwargs["layout_pages_out"] = layout_pages_list
                    if stream_accepts_labels:
                        stream_kwargs["layout_label_counts_out"] = layout_label_counts
                    if stream_accepts_ocr_invoked:
                        stream_kwargs["ocr_invoked_pages_out"] = ocr_invoked_pages_list
                    if stream_accepts_diag:
                        stream_kwargs["diagnostics_out"] = diag_counts
                    if cancel_check is not None and stream_accepts_cancel:
                        stream_kwargs["cancel_check"] = cancel_check
                    return active_backend.extract_pages_streaming(
                        batch_iter, stream_cfg, accelerator, **stream_kwargs
                    )

                if not keep_debug_images or not _want_more_debug():
                    stream_total_pages: int | None = (
                        None
                        if cfg.pdf_mode == "embedded"
                        or (prefetched_count > 0 and remaining_total <= 0)
                        else (remaining_total if prefetched_count > 0 else selected_count)
                    )
                    batch_results = _run_stream_batch(
                        pages_iter,
                        batch_total=stream_total_pages,
                        progress_offset=prefetched_count,
                        batch_keep_debug=False,
                    )
                    for (
                        page_number,
                        image_index,
                        page_tables,
                        used_native,
                        kept_page,
                    ) in batch_results:
                        _record_page_result(
                            page_number, image_index, page_tables, used_native, kept_page
                        )
                else:
                    # Stream debug overlays in bounded windows so at most `window` bitmaps are ever
                    # retained simultaneously; once `max_debug_pages` is satisfied, process all
                    # remaining pages/strips in one pass with `keep_debug_images=False`.
                    progress_cursor = prefetched_count
                    debug_window = max(4, eff_workers)
                    while _want_more_debug():
                        rem_debug = (
                            debug_window
                            if cfg.max_debug_pages is None
                            else min(debug_window, cfg.max_debug_pages - debug_pages_emitted)
                        )
                        if rem_debug <= 0:
                            break
                        if cancel_check is not None:
                            cancel_check()
                        first_chunk_page = next(pages_iter, None)
                        if first_chunk_page is None:
                            break
                        remaining_selected = selected_count - progress_cursor
                        chunk_total: int | None = (
                            rem_debug
                            if cfg.pdf_mode == "embedded" or remaining_selected <= 0
                            else min(rem_debug, remaining_selected)
                        )
                        chunk_iter: Iterator[PageImage] = chain(
                            (first_chunk_page,), islice(pages_iter, rem_debug - 1)
                        )
                        del first_chunk_page
                        chunk_results = _run_stream_batch(
                            chunk_iter,
                            batch_total=chunk_total,
                            progress_offset=progress_cursor,
                            batch_keep_debug=True,
                        )
                        if not chunk_results:
                            break
                        progress_cursor += len(chunk_results)
                        for (
                            page_number,
                            image_index,
                            page_tables,
                            used_native,
                            kept_page,
                        ) in chunk_results:
                            _record_page_result(
                                page_number, image_index, page_tables, used_native, kept_page
                            )
                        chunk_len = len(chunk_results)
                        del chunk_results
                        if chunk_len < rem_debug:
                            break

                    # Always drain any remaining pages/strips past `max_debug_pages` without
                    # keeping bitmaps (multi-strip tall images exceed `selected_count`).
                    if not _want_more_debug():
                        if cancel_check is not None:
                            cancel_check()
                        first_tail_page = next(pages_iter, None)
                        if first_tail_page is not None:
                            remaining_tail = selected_count - progress_cursor
                            rem_tail: int | None = (
                                None
                                if cfg.pdf_mode == "embedded" or remaining_tail <= 0
                                else remaining_tail
                            )
                            tail_iter: Iterator[PageImage] = chain((first_tail_page,), pages_iter)
                            del first_tail_page
                            tail_results = _run_stream_batch(
                                tail_iter,
                                batch_total=rem_tail,
                                progress_offset=progress_cursor,
                                batch_keep_debug=False,
                            )
                            for (
                                page_number,
                                image_index,
                                page_tables,
                                used_native,
                                kept_page,
                            ) in tail_results:
                                _record_page_result(
                                    page_number, image_index, page_tables, used_native, kept_page
                                )
        else:
            seq_meta_accepts_auto = isinstance(active_backend, OpenCVBackend) and _accepts_kwarg(
                active_backend.extract_with_metadata, "auto_state"
            )
            for idx, page in enumerate(opened.pages, start=1):
                if cancel_check is not None:
                    cancel_check()
                if on_progress is not None:
                    on_progress(
                        idx,
                        max(total_steps, idx),
                        f"Page {page.page_number} (image {page.image_index + 1})",
                    )

                if isinstance(active_backend, OpenCVBackend):
                    eff_resolved = (
                        auto_state.resolved
                        if (auto_state is not None and auto_state.locked and auto_state.resolved)
                        else resolved_lang
                    )
                    eff_rtl = (
                        bool(eff_resolved.pack and eff_resolved.pack.rtl)
                        if eff_resolved is not None
                        else is_rtl
                    )
                    page_tables, used_native, debug_page = _run_opencv_page(
                        page,
                        eff_resolved=eff_resolved,
                        eff_rtl=eff_rtl,
                        meta_accepts_auto=seq_meta_accepts_auto,
                        uses_default_extract_meta=uses_default_extract_meta,
                    )
                    _record_page_result(
                        page.page_number,
                        page.image_index,
                        page_tables,
                        used_native,
                        debug_page if _want_more_debug() else None,
                    )
                    del page, debug_page
                else:
                    prepared = preprocess_page(page, deskew=cfg.deskew, denoise=cfg.denoise)
                    page_tables = active_backend.extract(prepared, cfg, accelerator)
                    used_native_flag: bool | None = None
                    _record_page_result(
                        prepared.page_number,
                        prepared.image_index,
                        page_tables,
                        used_native_flag,
                        prepared if _want_more_debug() else None,
                    )
                    del page, prepared
        warnings.extend(opened.warnings)

    # If a hybrid/stamped page dynamically fell back to OCR under `auto`, still surface any
    # RapidOCR language warnings cleanly.
    if active_backend.name == "opencv" and resolved_lang is None and ocr_page_set:
        fallback_lang = resolve_rapidocr_config(cfg.ocr_lang, lang_dir=cfg.lang_dir)
        warnings.extend(fallback_lang.warnings)

    detected_ocr_lang: str | None = None
    if auto_state is not None and ocr_tables_count > 0:
        detected_ocr_lang = auto_state.detected_code or "en"
    ocr_lang_uncertain = bool(auto_state is not None and auto_state.uncertain)

    if stream_grouper is not None:
        groups = stream_grouper.groups
        table_to_group = stream_grouper.table_to_group
    else:
        groups, table_to_group = group_tables(raw_tables, cfg)
        if debug_dir_path is not None and deferred_debug_pages:
            groups_by_id = {g.group_id: g for g in groups}
            for kept_page, page_tables in deferred_debug_pages:
                debug_images.append(
                    _write_debug_overlay_page(
                        kept_page,
                        page_tables,
                        table_to_group,
                        groups_by_id,
                        debug_dir_path,
                        debug_stem,
                        image_format=cfg.debug_image_format,
                        max_width=cfg.debug_max_width,
                    )
                )
            deferred_debug_pages.clear()

    # Surface page orientation corrections and actionable OCR quality / geometry-mismatch warnings
    # (never emitted for clean pure-digital tables or high-confidence well-populated OCR tables).
    sorted_rotated = dict(sorted(rotated_pages.items()))
    for page_num, deg in sorted_rotated.items():
        warnings.append(f"Page {page_num}: auto-rotated {deg}°")

    quality_failures: list[str] = []
    log_quality_failures: list[str] = []
    for tbl in raw_tables:
        if (
            tbl.detected_grid_cells is None
            or tbl.ocr_populated_cells is None
            or tbl.detected_grid_rows is None
            or tbl.detected_grid_cells < 6
        ):
            continue
        fill_ratio = tbl.ocr_populated_cells / tbl.detected_grid_cells
        if tbl.dropped_empty_rows >= 1:
            msg = (
                f"Page {tbl.page_number} table {tbl.table_index_on_page}: "
                f"{tbl.dropped_empty_rows} of {tbl.detected_grid_rows} detected grid row(s) "
                f"returned empty OCR text and were omitted "
                f"(OCR filled {tbl.ocr_populated_cells}/{tbl.detected_grid_cells} cells, "
                f"{fill_ratio:.0%})."
            )
            warnings.append(msg)
            quality_failures.append(msg)
            log_quality_failures.append(msg)
        elif fill_ratio < _MIN_BORDERED_OCR_FILL_RATIO:
            msg = (
                f"Page {tbl.page_number} table {tbl.table_index_on_page}: "
                f"OCR filled only {tbl.ocr_populated_cells}/{tbl.detected_grid_cells} "
                f"detected grid cells ({fill_ratio:.0%}); verify scan contrast or missing entries."
            )
            warnings.append(msg)
            quality_failures.append(msg)
            log_quality_failures.append(msg)

    for group in groups:
        if group.cell_confidences is None:
            continue
        total_cells = len(group.rows) * group.schema.num_columns
        populated = sum(1 for row in group.rows for cell in row if cell.strip())
        confs = [c for row in group.cell_confidences for c in row if c is not None]
        if len(confs) >= 4:
            mean_conf = sum(confs) / len(confs)
            low_70 = sum(1 for c in confs if c < 0.70)
            low_75 = sum(1 for c in confs if c < 0.75)
            if mean_conf < 0.75 or (low_70 >= 2 and (low_70 / len(confs)) >= 0.15):
                detail = (
                    f"has {low_75} low-confidence OCR cell(s) "
                    f"(mean confidence {mean_conf:.0%}); review low-confidence cells."
                )
                warnings.append(f"Table '{group.slug}' {detail}")
                quality_failures.append(f"Table '{group.slug}' {detail}")
                log_quality_failures.append(f"Table G{group.group_id} {detail}")
        if total_cells >= 8 and (populated / total_cells) < 0.45:
            detail = (
                f"is sparsely populated ({populated}/{total_cells} cells); "
                "verify scan contrast or try adjusting DPI / borderless settings."
            )
            warnings.append(f"Table '{group.slug}' {detail}")
            quality_failures.append(f"Table '{group.slug}' {detail}")
            log_quality_failures.append(f"Table G{group.group_id} {detail}")

    for log_warn in log_quality_failures:
        logger.warning("%s", log_warn)

    processed_page_nums = sorted(processed_page_set)
    result = ExtractionResult(
        source_pdf=source_path,
        backend=active_backend.name,
        resolved_device=accelerator.resolved_device,
        execution_provider=accelerator.active_runtime,
        total_pages=total_pages,
        processed_pages=processed_page_nums,
        raw_tables=raw_tables,
        groups=groups,
        warnings=warnings,
        debug_images=debug_images,
        default_utf8_bom=cfg.utf8_bom,
        default_formula_guard=cfg.formula_guard,
        default_csv_delimiter=cfg.csv_delimiter,
        default_normalize_numbers=cfg.normalize_numbers,
        native_text_pages=len(native_text_page_set - ocr_page_set),
        ocr_pages=len(ocr_page_set),
        layout_pages=len(set(layout_pages_list)),
        ocr_invoked_pages=len(set(ocr_invoked_pages_list)),
        ocr_token_count=diag_counts.get("ocr_token_count", 0),
        zero_table_fallback_pages=diag_counts.get("zero_table_fallback_pages", 0),
        borderless_prose_rejected=diag_counts.get("borderless_prose_rejected", 0),
        layout_label_counts=dict(sorted(layout_label_counts.items())),
        detected_ocr_lang=detected_ocr_lang,
        ocr_lang_uncertain=ocr_lang_uncertain,
        rotated_pages=sorted_rotated,
    )
    if cfg.strict_verification:
        if not groups:
            empty_msg = "No tables extracted from document."
            warnings.append(empty_msg)
            quality_failures.append(empty_msg)
            log_quality_failures.append(empty_msg)
        if quality_failures:
            summary = "; ".join(quality_failures)
            log_summary = "; ".join(log_quality_failures)
            logger.error("Strict verification failed: %s", log_summary)
            raise VerificationError(
                f"Strict verification failed: {summary}",
                result=result,
                warnings=quality_failures,
            )
    return result


# Backwards-compatible primary alias accepting PDFs, images, folders, or sequences.
extract_pdf_tables = extract_tables
