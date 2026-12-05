"""End-to-end table extraction pipeline orchestrator for PDFs and images."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pdf_table_extractor.backends import TableExtractionBackend, get_backend
from pdf_table_extractor.backends.opencv_backend import (
    AutoLangState,
    OpenCVBackend,
    _accepts_kwarg,
    _resolve_page_workers,
)
from pdf_table_extractor.debug_viz import save_debug_overlays
from pdf_table_extractor.hardware import resolve_accelerator
from pdf_table_extractor.languages import (
    ResolvedRapidOCRLanguage,
    is_auto_language,
    is_rtl_language,
    resolve_rapidocr_config,
)
from pdf_table_extractor.models import (
    ExtractedTable,
    ExtractionConfig,
    ExtractionResult,
    PageImage,
)
from pdf_table_extractor.pdf_loader import InputSource, open_input_pages
from pdf_table_extractor.preprocess import preprocess_page
from pdf_table_extractor.schema import group_tables

ProgressCallback = Callable[[int, int, str], None]


def extract_tables(
    source: InputSource,
    config: ExtractionConfig | None = None,
    *,
    backend: TableExtractionBackend | None = None,
    on_progress: ProgressCallback | None = None,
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
    processed_images: list[PageImage] = []
    processed_page_set: set[int] = set()
    raw_tables: list[ExtractedTable] = []
    native_text_pages = 0
    ocr_pages = 0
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
    ) as opened:
        total_pages = opened.total_pages
        source_path = opened.source_path
        selected_count = opened.selected_count
        total_steps = max(1, selected_count)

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

        use_parallel_batch = (
            isinstance(active_backend, OpenCVBackend)
            and _resolve_page_workers(
                cfg,
                accelerator,
                selected_count,
                ocr_candidate_count,
                may_fallback_ocr=(cfg.text_source in ("auto", "ocr")),
            )
            > 1
        )

        if use_parallel_batch and isinstance(active_backend, OpenCVBackend):
            pages_iter = iter(opened.pages)
            prefetched_count = 0
            prefetched_exhausted = False
            meta_accepts_auto = _accepts_kwarg(active_backend.extract_with_metadata, "auto_state")
            stream_accepts_auto = _accepts_kwarg(
                active_backend.extract_pages_streaming, "auto_state"
            )
            # When ocr_lang="auto" and OCR pages are expected, probe sequentially until the first
            # text-bearing OCR page locks the script so all parallel worker threads immediately
            # reuse the winning model. Skip prefetch for pure-digital PDFs (ocr_candidate_count==0)
            # so native pages run across all workers immediately.
            if auto_state is not None and ocr_candidate_count > 0:
                while not auto_state.locked:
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
                    prepared = preprocess_page(next_page, deskew=cfg.deskew, denoise=cfg.denoise)
                    processed_page_set.add(prepared.page_number)
                    if keep_debug_images:
                        processed_images.append(prepared)
                    if meta_accepts_auto:
                        page_tables, used_native = active_backend.extract_with_metadata(
                            prepared,
                            cfg,
                            accelerator,
                            resolved_lang=resolved_lang,
                            is_rtl=is_rtl,
                            auto_state=auto_state,
                        )
                    else:
                        page_tables, used_native = active_backend.extract_with_metadata(
                            prepared,
                            cfg,
                            accelerator,
                            resolved_lang=resolved_lang,
                            is_rtl=is_rtl,
                        )
                    if used_native:
                        native_text_pages += 1
                    else:
                        ocr_pages += 1
                        ocr_tables_count += len(page_tables)
                    for tbl_idx, tbl in enumerate(page_tables, start=1):
                        tbl.page_number = prepared.page_number
                        tbl.image_index = prepared.image_index
                        tbl.table_index_on_page = tbl_idx
                        raw_tables.append(tbl)
                    del next_page, prepared
                if auto_state.locked and auto_state.resolved is not None:
                    resolved_lang = auto_state.resolved

            remaining_total = max(0, selected_count - prefetched_count)
            if not prefetched_exhausted:

                def _offset_progress(cur: int, tot: int, lbl: str) -> None:
                    if on_progress is not None:
                        on_progress(
                            prefetched_count + cur,
                            max(total_steps, prefetched_count + tot),
                            lbl,
                        )

                stream_total_pages: int | None = (
                    None
                    if cfg.pdf_mode == "embedded"
                    else (remaining_total if prefetched_count > 0 else selected_count)
                )
                if auto_state is not None and stream_accepts_auto:
                    batch_results = active_backend.extract_pages_streaming(
                        pages_iter,
                        cfg,
                        accelerator,
                        total_pages=stream_total_pages,
                        estimated_ocr_pages=max(0, ocr_candidate_count - ocr_pages),
                        on_progress=_offset_progress if on_progress is not None else None,
                        preprocess=True,
                        keep_debug_images=keep_debug_images,
                        resolved_lang=resolved_lang,
                        auto_state=auto_state,
                    )
                else:
                    batch_results = active_backend.extract_pages_streaming(
                        pages_iter,
                        cfg,
                        accelerator,
                        total_pages=stream_total_pages,
                        estimated_ocr_pages=max(0, ocr_candidate_count - ocr_pages),
                        on_progress=_offset_progress if on_progress is not None else None,
                        preprocess=True,
                        keep_debug_images=keep_debug_images,
                        resolved_lang=resolved_lang,
                    )
                for page_number, image_index, page_tables, used_native, kept_page in batch_results:
                    processed_page_set.add(page_number)
                    if keep_debug_images and kept_page is not None:
                        processed_images.append(kept_page)
                    if used_native:
                        native_text_pages += 1
                    else:
                        ocr_pages += 1
                        ocr_tables_count += len(page_tables)
                    for tbl_idx, tbl in enumerate(page_tables, start=1):
                        tbl.page_number = page_number
                        tbl.image_index = image_index
                        tbl.table_index_on_page = tbl_idx
                        raw_tables.append(tbl)
        else:
            seq_meta_accepts_auto = isinstance(active_backend, OpenCVBackend) and _accepts_kwarg(
                active_backend.extract_with_metadata, "auto_state"
            )
            for idx, page in enumerate(opened.pages, start=1):
                if on_progress is not None:
                    on_progress(
                        idx,
                        max(total_steps, idx),
                        f"Page {page.page_number} (image {page.image_index + 1})",
                    )
                prepared = preprocess_page(page, deskew=cfg.deskew, denoise=cfg.denoise)
                processed_page_set.add(prepared.page_number)
                if keep_debug_images:
                    processed_images.append(prepared)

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
                    if auto_state is not None and seq_meta_accepts_auto:
                        page_tables, used_native = active_backend.extract_with_metadata(
                            prepared,
                            cfg,
                            accelerator,
                            resolved_lang=eff_resolved,
                            is_rtl=eff_rtl,
                            auto_state=auto_state,
                        )
                    else:
                        page_tables, used_native = active_backend.extract_with_metadata(
                            prepared,
                            cfg,
                            accelerator,
                            resolved_lang=eff_resolved,
                            is_rtl=eff_rtl,
                        )
                    if used_native:
                        native_text_pages += 1
                    else:
                        ocr_pages += 1
                        ocr_tables_count += len(page_tables)
                else:
                    page_tables = active_backend.extract(prepared, cfg, accelerator)

                for tbl_idx, tbl in enumerate(page_tables, start=1):
                    tbl.page_number = prepared.page_number
                    tbl.image_index = prepared.image_index
                    tbl.table_index_on_page = tbl_idx
                    raw_tables.append(tbl)
                del page, prepared
        warnings.extend(opened.warnings)

    # If a hybrid/stamped page dynamically fell back to OCR under `auto`, still surface any
    # RapidOCR language warnings cleanly.
    if active_backend.name == "opencv" and resolved_lang is None and ocr_pages > 0:
        fallback_lang = resolve_rapidocr_config(cfg.ocr_lang, lang_dir=cfg.lang_dir)
        warnings.extend(fallback_lang.warnings)

    detected_ocr_lang: str | None = None
    if auto_state is not None and ocr_tables_count > 0:
        detected_ocr_lang = auto_state.detected_code or "en"

    groups, table_to_group = group_tables(raw_tables, cfg)

    debug_images: list[Path] = []
    if cfg.debug_dir is not None:
        debug_images = save_debug_overlays(
            source_path,
            processed_images,
            raw_tables,
            table_to_group,
            groups,
            Path(cfg.debug_dir),
            stem_override=debug_stem_override,
        )

    processed_page_nums = sorted(processed_page_set)
    return ExtractionResult(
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
        native_text_pages=native_text_pages,
        ocr_pages=ocr_pages,
        detected_ocr_lang=detected_ocr_lang,
    )


# Backwards-compatible primary alias accepting PDFs, images, folders, or sequences.
extract_pdf_tables = extract_tables
