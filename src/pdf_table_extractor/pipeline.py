"""End-to-end table extraction pipeline orchestrator for PDFs and images."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pdf_table_extractor.backends import TableExtractionBackend, get_backend
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend, _resolve_page_workers
from pdf_table_extractor.debug_viz import save_debug_overlays
from pdf_table_extractor.hardware import resolve_accelerator
from pdf_table_extractor.languages import (
    ResolvedRapidOCRLanguage,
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
            batch_results = active_backend.extract_pages_streaming(
                opened.pages,
                cfg,
                accelerator,
                total_pages=selected_count,
                estimated_ocr_pages=ocr_candidate_count,
                on_progress=on_progress,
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
                for tbl_idx, tbl in enumerate(page_tables, start=1):
                    tbl.page_number = page_number
                    tbl.image_index = image_index
                    tbl.table_index_on_page = tbl_idx
                    raw_tables.append(tbl)
        else:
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
    )


# Backwards-compatible primary alias accepting PDFs, images, folders, or sequences.
extract_pdf_tables = extract_tables
