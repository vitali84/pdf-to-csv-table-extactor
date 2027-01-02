"""Default native OpenCV + RapidOCR table extraction backend (CPU / NVIDIA CUDA / AMD ROCm)."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import math
import os as os
import queue
import re
import statistics
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from pdf_table_extractor._download_utils import is_offline_mode as _is_offline_mode
from pdf_table_extractor.cv_tables import (
    DetectedGrid,
    OcrToken,
    _grid_region_coverage,
    _join_cell_tokens,
    _token_inside_grid,
    build_roi_scoped_table_grid,
    detect_bordered_tables,
    detect_borderless_tables,
    filter_bordered_grids_by_layout,
    has_suspicious_digital_bordered_grid,
    is_valid_roi_bordered_grid,
    map_tokens_to_table,
)
from pdf_table_extractor.hardware import (
    CUDA_EP,
    MIGRAPHX_EP,
    ROCM_EP,
    ResolvedAccelerator,
    _read_cgroup_cpu_limit,
)
from pdf_table_extractor.hardware import (
    compute_ort_intra_threads as _hw_compute_ort_intra_threads,
)
from pdf_table_extractor.hardware import (
    detect_available_cpus as _hw_detect_available_cpus,
)
from pdf_table_extractor.languages import (
    AUTO_PROBE_CORE_SCRIPTS,
    ResolvedRapidOCRLanguage,
    canonical_detected_lang_code,
    count_script_chars,
    detect_non_v6_script_from_text,
    ensure_external_builtin_model,
    is_auto_language,
    is_rtl_language,
    list_installed_auto_probe_candidates,
    resolve_rapidocr_config,
    select_rapidocr_rec_version_and_model,
)
from pdf_table_extractor.layout import (
    ORI_CONFIDENCE_THRESHOLD,
    LayoutDetector,
    LayoutRegion,
    OrientationClassifier,
    PageLayoutResult,
    get_shared_layout_detector,
    get_shared_orientation_classifier,
)
from pdf_table_extractor.models import ExtractedTable, ExtractionConfig, PageImage
from pdf_table_extractor.preprocess import (
    clean_cell_text,
    deskew_image,
    normalize_ocr_homoglyphs,
    preprocess_page,
)
from pdf_table_extractor.schema import strip_title_banner_rows

_ROCM_PATCH_LOCK = threading.Lock()
_RAPIDOCR_INIT_LOCK = threading.Lock()
_DEFAULT_MAX_SIDE_LEN = 2560
_MAX_HIGH_DPI_SIDE_LEN = 4096
_DEFAULT_REC_IMG_SHAPE: tuple[int, int, int] = (3, 48, 160)
_MAX_REC_ORT_THREADS = 8
_MAX_CACHED_WORKERS = 8
_MAX_CACHED_DET_MODELS = 2
_MAX_CACHED_REC_MODELS = 12
_TABLE_ROI_CROP_AREA_RATIO = 0.65
_TABLE_ROI_PAD_PX = 12
_TABLE_ROI_MIN_SHORT_SIDE_TO_SCALE = 736
_ADAPTIVE_DET_MIN_GLYPH_PX = 19.0
_ADAPTIVE_DET_TARGET_GLYPH_PX = 15.0
_ADAPTIVE_DET_COMPACT_TARGET_GLYPH_PX = 18.0
_ADAPTIVE_DET_MIN_LONG_SIDE = 1152
_ADAPTIVE_DET_MIN_SHORT_SIDE = 736
_ADAPTIVE_DET_CPU_MIN_SHORT_SIDE = 512
_ADAPTIVE_DET_MIN_SCALE_DELTA = 0.88
_DENSE_RELAX_MIN_GLYPH_PX = 20.0
_DENSE_RELAX_MIN_MED_ROW_H = 30.0
_BLANK_PAGE_MIN_PIXEL = 170
_BLANK_PAGE_MAX_STD = 8.0
_BLANK_PAGE_MAX_GLYPH_COMPONENTS = 5
_NARROW_BOX_ASPECT_RATIO = 1.6
_NARROW_BOX_HPAD_PX = 2.0
# 4-angle (90/180/270 deg) scan orientation thresholds (verified 40/40 across 10 scripts).
_ORIENT_MAX_CROPS = 12
_ORIENT_ASPECT_RATIO = 1.35
_ORIENT_HIGH_CONF_SHORTCIRCUIT = 0.82
_ORIENT_180_MIN_SCORE = 0.75
_ORIENT_180_MIN_MARGIN = 0.10
_ORIENT_SIDEWAYS_MIN_SCORE = 0.45
_LAYOUT_ROI_MIN_PAD_PX = 12
_LAYOUT_ROI_PAD_RATIO = 0.015
_LAYOUT_GRID_MATCH_COVERAGE = 0.50
_LAYOUT_MIN_NATIVE_ROI_TOKENS = 4
_CAPTION_MIN_SCORE = 0.50
_CAPTION_MIN_X_OVERLAP = 0.40
_CAPTION_MIN_GAP_PX = 45.0
_CAPTION_GAP_HEIGHT_RATIO = 0.045
_CAPTION_PREFIX_RE = re.compile(
    r"^(?:table|tab\.?|exhibit|schedule|appendix|chart|figure|fig\.)\b",
    re.IGNORECASE,
)
# Quantize adaptive Det long-side targets to coarse buckets so multi-page documents reuse identical
# tensor shapes on GPU backends (avoids MIOpen / cuDNN kernel JIT churn across pages).
_ADAPTIVE_DET_BUCKETS: tuple[int, ...] = (1280, 1600, 1920)


def _compute_max_side_len(dpi: int) -> int:
    """Scale RapidOCR max_side_len up when callers explicitly request > 250 DPI."""
    if dpi <= 250:
        return _DEFAULT_MAX_SIDE_LEN
    return min(_MAX_HIGH_DPI_SIDE_LEN, max(_DEFAULT_MAX_SIDE_LEN, round(dpi * 11.5)))


def _is_dense_bordered_grid(grids: Sequence[DetectedGrid]) -> bool:
    """Return True if any bordered grid is dense enough to require full-resolution Det."""
    for g in grids:
        col_widths = [g.col_bounds[i + 1] - g.col_bounds[i] for i in range(g.num_cols)]
        row_heights = [g.row_bounds[i + 1] - g.row_bounds[i] for i in range(g.num_rows)]
        min_cw = min(col_widths) if col_widths else 999
        med_rh = float(np.median(row_heights)) if row_heights else 999.0
        if g.num_cols >= 10 or min_cw < 110 or med_rh < 26.0:
            return True
    return False


def _is_compact_bordered_grid(grids: Sequence[DetectedGrid]) -> bool:
    """Return True for tightly stacked multi-row tables that benefit from finer Det boxes."""
    for g in grids:
        row_heights = [g.row_bounds[i + 1] - g.row_bounds[i] for i in range(g.num_rows)]
        med_rh = float(np.median(row_heights)) if row_heights else 999.0
        if g.num_rows >= 20 or med_rh < 36.0:
            return True
    return False


def _min_grid_median_row_height(grids: Sequence[DetectedGrid]) -> float:
    """Return the minimum median row height (px) across `grids`, or `999.0` if empty."""
    if not grids:
        return 999.0
    meds: list[float] = []
    for g in grids:
        if g.num_rows > 0:
            row_heights = [g.row_bounds[i + 1] - g.row_bounds[i] for i in range(g.num_rows)]
            meds.append(float(np.median(row_heights)))
    return min(meds) if meds else 999.0


def _measure_roi_glyph_stats(
    roi: np.ndarray, *, min_components: int = 15
) -> tuple[float | None, int]:
    """Measure `(p70_glyph_height_or_none, glyph_like_count)` in `roi`."""
    if roi.size == 0:
        return None, 0
    bw = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    # Strip horizontal/vertical table rules so border segments do not skew glyph heights.
    h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1))
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 45))
    bw = cv2.subtract(bw, cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_k))
    bw = cv2.subtract(bw, cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_k))

    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    glyph_hs: list[int] = []
    for i in range(1, n_labels):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 6 <= ch <= 65 and 2 <= cw <= 80 and area >= 10:
            glyph_hs.append(ch)
    if len(glyph_hs) < min_components:
        return None, len(glyph_hs)
    return float(np.percentile(glyph_hs, 70)), len(glyph_hs)


def _measure_roi_glyph_height(roi: np.ndarray, *, min_components: int = 15) -> float | None:
    """Measure 70th-percentile ink glyph height (cap/digit height) in `roi`, or `None` if sparse."""
    est, _ = _measure_roi_glyph_stats(roi, min_components=min_components)
    return est


def _is_blank_page_gray(gray: np.ndarray) -> bool:
    """Strict blank-page detector preserving faded scans while skipping empty separator pages."""
    if gray.size == 0:
        return True
    if int(gray.min()) <= _BLANK_PAGE_MIN_PIXEL:
        return False
    if float(gray.std()) >= _BLANK_PAGE_MAX_STD:
        return False
    _, glyph_like = _measure_roi_glyph_stats(gray, min_components=_BLANK_PAGE_MAX_GLYPH_COMPONENTS)
    return glyph_like < _BLANK_PAGE_MAX_GLYPH_COMPONENTS


def _has_unexplained_roi_ink(
    gray: np.ndarray,
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    tokens: Sequence[OcrToken],
    *,
    pad: int = 3,
) -> bool:
    """Return True if `gray[ry1:ry2, rx1:rx2]` still contains non-blank ink outside `tokens`."""
    h, w = gray.shape[:2]
    x1 = max(0, min(w, int(rx1)))
    y1 = max(0, min(h, int(ry1)))
    x2 = max(x1, min(w, int(rx2)))
    y2 = max(y1, min(h, int(ry2)))
    if x2 <= x1 or y2 <= y1:
        return False
    roi = gray[y1:y2, x1:x2]
    if not tokens:
        return not _is_blank_page_gray(roi)
    masked = roi.copy()
    bg_val = int(np.clip(float(np.median(roi)), 200.0, 255.0))
    rw, rh = x2 - x1, y2 - y1
    for tok in tokens:
        tx1 = max(0, min(rw, math.floor(tok.x1) - x1 - pad))
        ty1 = max(0, min(rh, math.floor(tok.y1) - y1 - pad))
        tx2 = max(tx1, min(rw, math.ceil(tok.x2) - x1 + pad))
        ty2 = max(ty1, min(rh, math.ceil(tok.y2) - y1 + pad))
        if tx2 > tx1 and ty2 > ty1:
            masked[ty1:ty2, tx1:tx2] = bg_val
    if int(masked.min()) <= _BLANK_PAGE_MIN_PIXEL:
        return True
    _, glyph_like = _measure_roi_glyph_stats(
        masked, min_components=_BLANK_PAGE_MAX_GLYPH_COMPONENTS
    )
    return glyph_like >= _BLANK_PAGE_MAX_GLYPH_COMPONENTS


def _outside_has_borderless_candidate(
    gray: np.ndarray,
    grids: Sequence[DetectedGrid],
) -> bool:
    """Fast 0.5x CC gate checking if ink outside bordered grids may hold a borderless table.

    Uses 2.5% horizontal dilation (tighter than `detect_borderless_tables`'s 3.0% column gap)
    and conservatively returns True whenever >= 3 horizontal lines contain >= 2 separated segments.
    """
    h, w = gray.shape[:2]
    if h < 64 or w < 64:
        return True
    sh, sw = max(32, h // 2), max(32, w // 2)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    for g in grids:
        gx1 = max(0, (g.x1 - _TABLE_ROI_PAD_PX) // 2)
        gy1 = max(0, (g.y1 - _TABLE_ROI_PAD_PX) // 2)
        gx2 = min(sw, (g.x2 + _TABLE_ROI_PAD_PX + 1) // 2)
        gy2 = min(sh, (g.y2 + _TABLE_ROI_PAD_PX + 1) // 2)
        small[gy1:gy2, gx1:gx2] = 255

    bw = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
    bw = cv2.subtract(bw, cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_k))
    bw = cv2.subtract(bw, cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_k))

    dil_w = max(9, int(round(sw * 0.025)))
    dil = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 3)))
    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)

    boxes: list[tuple[int, int, int, int]] = []
    min_cw = max(6, dil_w // 2)
    for i in range(1, n_labels):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 5 <= ch <= 80 and cw >= min_cw and area >= 30:
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            boxes.append((y, y + ch, x, x + cw))
    if len(boxes) < 6:
        return False

    boxes.sort(key=lambda b: (b[0] + b[1]) * 0.5)
    lines: list[list[tuple[int, int, int, int]]] = []
    for bx in boxes:
        cy = (bx[0] + bx[1]) * 0.5
        ch = bx[1] - bx[0]
        placed = False
        for ln in lines:
            lcy = sum((it[0] + it[1]) * 0.5 for it in ln) / len(ln)
            lh = sum((it[1] - it[0]) for it in ln) / len(ln)
            if abs(cy - lcy) <= max(6.0, 0.7 * max(ch, lh)):
                ln.append(bx)
                placed = True
                break
        if not placed:
            lines.append([bx])

    multi_col_lines = sum(1 for ln in lines if len(ln) >= 2)
    return multi_col_lines >= 3


def _pad_narrow_det_box(
    box: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    pad_px: float = _NARROW_BOX_HPAD_PX,
) -> np.ndarray:
    """Expand narrow Det boxes (`bw < 1.6 * bh`) horizontally by `pad_px` to prevent digit drops."""
    _ = img_h
    if box.ndim != 2 or box.shape[0] < 4 or box.shape[1] < 2:
        return box
    bw = float(np.max(box[:, 0]) - np.min(box[:, 0]))
    bh = float(np.max(box[:, 1]) - np.min(box[:, 1]))
    if bh <= 0.0 or bw >= _NARROW_BOX_ASPECT_RATIO * bh:
        return box
    padded = box.astype(np.float32, copy=True)
    order_x = np.argsort(padded[:, 0])
    padded[order_x[:2], 0] = np.clip(padded[order_x[:2], 0] - pad_px, 0.0, float(img_w))
    padded[order_x[2:], 0] = np.clip(padded[order_x[2:], 0] + pad_px, 0.0, float(img_w))
    return padded


def _rotate_page_image(page: PageImage, angle_cw: int) -> PageImage:
    """Return a rotated copy of `page` by `angle_cw` degrees clockwise (90, 180, or 270)."""
    if angle_cw not in (90, 180, 270):
        return page
    base_img = page.image
    render_dpi = page.render_dpi
    ensure_rgb = getattr(page, "ensure_full_rgb", None)
    if callable(ensure_rgb):
        full_rgb = ensure_rgb()
        if isinstance(full_rgb, Image.Image):
            base_img = full_rgb
            render_dpi = None
    if angle_cw == 90:
        rotated_img = base_img.transpose(Image.Transpose.ROTATE_270)
    elif angle_cw == 180:
        rotated_img = base_img.transpose(Image.Transpose.ROTATE_180)
    else:
        rotated_img = base_img.transpose(Image.Transpose.ROTATE_90)
    return PageImage(
        page_number=page.page_number,
        image_index=page.image_index,
        image=rotated_img,
        width=rotated_img.width,
        height=rotated_img.height,
        source_mode=page.source_mode,
        skew_angle=page.skew_angle,
        rotation_angle=(page.rotation_angle + angle_cw) % 360,
        native_tokens=None,
        has_native_text=False,
        has_raster_scan=page.has_raster_scan,
        gray=None,
        render_dpi=render_dpi,
        ensure_full_rgb=None,
    )


def _weighted_rec_score(
    txts: Sequence[str],
    scores: Sequence[float],
    *,
    expected_count: int | None = None,
) -> float:
    """Coverage-penalized length-weighted mean OCR confidence.

    Multi-character words outweigh single-char noise, and empty/unreadable crops apply a
    scale-invariant penalty weight (`0.5 * mean_word_weight` per missing crop) so 2 symmetric
    numeric tokens on an inverted page cannot outscore 12 readable upright crops.
    """
    w_sum = 0.0
    t_sum = 0.0
    total = 0
    non_empty = 0
    for txt, sc in zip(txts, scores, strict=False):
        total += 1
        cleaned = str(txt).strip()
        if not cleaned:
            continue
        conf = float(sc)
        if not math.isfinite(conf):
            continue
        w = float(min(len(cleaned), 12))
        w_sum += w
        t_sum += w * conf
        non_empty += 1
    denom = max(total, expected_count) if expected_count is not None else total
    if w_sum <= 0.0 or non_empty <= 0 or denom <= 0:
        return 0.0
    empty_count = max(0, denom - non_empty)
    return (t_sum / w_sum) * (float(non_empty) / (float(non_empty) + 0.5 * float(empty_count)))


def _partition_box_orientations(
    boxes: Sequence[np.ndarray],
) -> tuple[list[tuple[float, float, np.ndarray]], list[tuple[float, float, np.ndarray]]]:
    """Split detected text boxes into horizontal vs. vertical buckets by aspect ratio."""
    horiz: list[tuple[float, float, np.ndarray]] = []
    vert: list[tuple[float, float, np.ndarray]] = []
    for bx in boxes:
        if bx.ndim != 2 or bx.shape[0] < 4 or bx.shape[1] < 2:
            continue
        bw = float(np.max(bx[:, 0]) - np.min(bx[:, 0]))
        bh = float(np.max(bx[:, 1]) - np.min(bx[:, 1]))
        if bw <= 6.0 or bh <= 6.0:
            continue
        area = bw * bh
        if bw > bh * _ORIENT_ASPECT_RATIO:
            horiz.append((area, bw / bh, bx))
        elif bh > bw * _ORIENT_ASPECT_RATIO:
            vert.append((area, bh / bw, bx))
    return horiz, vert


def _crop_axis_boxes(
    bgr: np.ndarray,
    items: list[tuple[float, float, np.ndarray]],
    *,
    max_crops: int = _ORIENT_MAX_CROPS,
) -> list[np.ndarray]:
    """Crop the longest/largest axis-aligned text regions from `bgr` for orientation scoring."""
    if not items:
        return []
    h, w = bgr.shape[:2]
    ordered = sorted(items, key=lambda it: it[1] * math.sqrt(it[0]), reverse=True)
    crops: list[np.ndarray] = []
    for _area, _aspect, pts in ordered:
        x1 = max(0, int(math.floor(float(np.min(pts[:, 0])))))
        y1 = max(0, int(math.floor(float(np.min(pts[:, 1])))))
        x2 = min(w, int(math.ceil(float(np.max(pts[:, 0])))))
        y2 = min(h, int(math.ceil(float(np.max(pts[:, 1])))))
        if (x2 - x1) < 6 or (y2 - y1) < 6:
            continue
        crops.append(bgr[y1:y2, x1:x2])
        if len(crops) >= max_crops:
            break
    return crops


def _estimate_glyph_height_px(
    gray: np.ndarray,
    grids: Sequence[DetectedGrid],
    *,
    include_outside: bool = False,
) -> float:
    """Fast (<10 ms) OpenCV estimator of 70th-percentile cap/digit glyph height in pixels.

    Measures each bordered grid individually (taking the minimum so inter-table headings cannot
    bias upward), and optionally checks the masked non-grid region when searching for borderless
    tables alongside bordered ones.
    """
    h, w = gray.shape[:2]
    if grids:
        samples: list[float] = []
        for g in grids:
            gx1 = max(0, min(w, g.x1))
            gy1 = max(0, min(h, g.y1))
            gx2 = max(gx1, min(w, g.x2))
            gy2 = max(gy1, min(h, g.y2))
            est = _measure_roi_glyph_height(gray[gy1:gy2, gx1:gx2], min_components=15)
            if est is not None:
                samples.append(est)
        if include_outside:
            masked = gray.copy()
            for g in grids:
                gx1 = max(0, min(w, g.x1))
                gy1 = max(0, min(h, g.y1))
                gx2 = max(gx1, min(w, g.x2))
                gy2 = max(gy1, min(h, g.y2))
                masked[gy1:gy2, gx1:gx2] = 255
            outside_est = _measure_roi_glyph_height(masked, min_components=25)
            if outside_est is not None:
                samples.append(outside_est)
        return min(samples) if samples else 16.0

    est = _measure_roi_glyph_height(gray, min_components=15)
    # Conservatively keep full resolution when text is too sparse or faint to measure reliably.
    return est if est is not None else 16.0


def _pick_adaptive_det_scale(
    work_w: int,
    work_h: int,
    max_side_len: int,
    glyph_h: float,
    is_dense_grid: bool,
    *,
    is_compact_grid: bool = False,
    quantize_buckets: bool = True,
    min_short_side: int = _ADAPTIVE_DET_MIN_SHORT_SIDE,
) -> float:
    """Return safe Det downscale factor (<= 1.0) keeping glyphs crisp & short >= min_short_side."""
    long_side = max(work_w, work_h)
    short_side = min(work_w, work_h)
    if long_side <= _ADAPTIVE_DET_MIN_LONG_SIDE or short_side <= min_short_side:
        return 1.0
    target_glyph_px = (
        _ADAPTIVE_DET_COMPACT_TARGET_GLYPH_PX if is_compact_grid else _ADAPTIVE_DET_TARGET_GLYPH_PX
    )
    min_glyph_px = max(_ADAPTIVE_DET_MIN_GLYPH_PX, target_glyph_px + 2.0)
    if is_dense_grid or glyph_h < min_glyph_px:
        return 1.0

    effective_max = min(max_side_len, long_side)
    glyph_scale = target_glyph_px / glyph_h
    raw_side = round((long_side * glyph_scale) / 32.0) * 32
    min_long_for_short = math.ceil((min_short_side * long_side / short_side) / 32.0) * 32
    min_needed = max(raw_side, _ADAPTIVE_DET_MIN_LONG_SIDE, min_long_for_short)
    if quantize_buckets:
        target_long = next((b for b in _ADAPTIVE_DET_BUCKETS if b >= min_needed), effective_max)
    else:
        target_long = min(min_needed, effective_max)
    if target_long >= effective_max:
        return 1.0
    scale = target_long / float(long_side)
    if scale >= _ADAPTIVE_DET_MIN_SCALE_DELTA:
        return 1.0
    return scale


def _detect_available_cpus() -> int:
    """Re-exported CPU budget helper delegating to `hardware.detect_available_cpus`."""
    return _hw_detect_available_cpus(_read_cgroup_fn=_read_cgroup_cpu_limit)


def _compute_ort_intra_threads(num_workers: int = 1) -> int:
    """Re-exported ORT thread budget helper delegating to `hardware.compute_ort_intra_threads`."""
    return _hw_compute_ort_intra_threads(num_workers, _detect_cpus_fn=_detect_available_cpus)


def _resolve_page_workers(
    config: ExtractionConfig,
    accelerator: ResolvedAccelerator,
    total_pages: int | None,
    num_ocr_pages: int,
    *,
    may_fallback_ocr: bool = False,
) -> int:
    """Determine how many parallel worker threads to use across pages.

    - `config.workers == 1`: deterministic single-threaded execution.
    - `config.workers > 1`: honors user-requested worker count (clamped to `total_pages`
      when known, and clamped to `1` when GPU OCR is active or possible so workers do not
      contend for VRAM).
    - `config.workers == 0` (auto):
        * Pure native-text digital PDFs (zero OCR model RAM): scales up to 8 CPU workers
          for parallel OpenCV grid detection.
        * Multi-page CPU OCR (scans/images): scales up to 4 parallel workers (optimal
          throughput vs. memory bandwidth sweet spot on modern multi-core CPUs).
        * GPU OCR: stays at 1 worker so RapidOCR runs cleanly on the GPU.
    """
    if config.workers == 1 or (total_pages is not None and total_pages <= 1):
        return 1
    if accelerator.resolved_device != "cpu" and (
        num_ocr_pages > 0
        or config.text_source == "ocr"
        or may_fallback_ocr
        or config.layout == "always"
        or config.borderless_tables
    ):
        return 1
    if config.workers > 1:
        return min(config.workers, total_pages) if total_pages is not None else config.workers

    logical = _detect_available_cpus()
    if num_ocr_pages == 0:
        if logical < 4:
            return 1
        auto_cap = max(2, logical // 3)
        return min(8, total_pages, auto_cap) if total_pages is not None else min(8, auto_cap)

    if logical < 4:
        return 1
    if logical < 8:
        return min(2, total_pages) if total_pages is not None else 2
    auto_cap = max(2, logical // 6)
    return min(4, total_pages, auto_cap) if total_pages is not None else min(4, auto_cap)


def _resolve_ocr_workers(
    config: ExtractionConfig,
    accelerator: ResolvedAccelerator,
    num_ocr_pages: int,
) -> int:
    """Backwards-compatible helper computing worker count for `num_ocr_pages` OCR pages."""
    return _resolve_page_workers(config, accelerator, num_ocr_pages, num_ocr_pages)


def _page_uses_native_text(page: PageImage, config: ExtractionConfig) -> bool:
    if config.text_source == "native":
        return True
    if config.text_source == "ocr":
        return False
    return bool(page.has_native_text and page.native_tokens)


def _compute_table_union_crop(
    grids: Sequence[DetectedGrid],
    page_w: int,
    page_h: int,
    *,
    force: bool = False,
) -> tuple[int, int, int, int] | None:
    """Return a padded union crop box for `grids` (by default when < 65% of page area)."""
    if not grids or page_w <= 0 or page_h <= 0:
        return None
    ux1 = max(0, min(g.x1 for g in grids) - _TABLE_ROI_PAD_PX)
    uy1 = max(0, min(g.y1 for g in grids) - _TABLE_ROI_PAD_PX)
    ux2 = min(page_w, max(g.x2 for g in grids) + _TABLE_ROI_PAD_PX)
    uy2 = min(page_h, max(g.y2 for g in grids) + _TABLE_ROI_PAD_PX)
    crop_area = max(0, ux2 - ux1) * max(0, uy2 - uy1)
    if crop_area <= 0:
        return None
    if not force and (crop_area / (page_w * page_h)) >= _TABLE_ROI_CROP_AREA_RATIO:
        return None
    return (ux1, uy1, ux2, uy2)


def _count_populated_grid_cells(
    grid: DetectedGrid,
    tokens: Sequence[OcrToken],
    *,
    min_confidence: float = 0.0,
) -> int:
    """Count distinct (row, col) cells in `grid` receiving at least one token."""
    margin = 6.0
    populated: set[tuple[int, int]] = set()
    row_bounds = grid.row_bounds
    col_bounds = grid.col_bounds
    n_rows = grid.num_rows
    n_cols = grid.num_cols

    for tok in tokens:
        if tok.confidence < min_confidence:
            continue
        cx, cy = tok.cx, tok.cy
        if not (
            (grid.x1 - margin) <= cx <= (grid.x2 + margin)
            and (grid.y1 - margin) <= cy <= (grid.y2 + margin)
        ):
            continue
        r_idx: int | None = None
        for r in range(n_rows):
            if (row_bounds[r] - margin) <= cy <= (row_bounds[r + 1] + margin):
                r_idx = r
                break
        if r_idx is None:
            continue
        c_idx: int | None = None
        for c in range(n_cols):
            if (col_bounds[c] - margin) <= cx <= (col_bounds[c + 1] + margin):
                c_idx = c
                break
        if c_idx is not None:
            populated.add((r_idx, c_idx))
    return len(populated)


def _wants_torch_gpu(accelerator: ResolvedAccelerator) -> bool:
    if accelerator.resolved_device == "cuda":
        return accelerator.onnx_primary_provider != CUDA_EP and accelerator.torch_device.startswith(
            "cuda"
        )
    if accelerator.resolved_device == "rocm":
        return accelerator.onnx_primary_provider not in (
            MIGRAPHX_EP,
            ROCM_EP,
        ) and accelerator.torch_device.startswith("cuda")
    return False


def _has_local_rec_model(
    resolved: ResolvedRapidOCRLanguage,
    accelerator: ResolvedAccelerator,
) -> bool:
    """Return True when the local recognition model (and optional keys file) exist on disk."""
    if resolved.keys_path is not None and not resolved.keys_path.is_file():
        return False

    is_custom_rec_pack = resolved.pack is not None and resolved.pack.model_path is not None
    if is_custom_rec_pack:
        return resolved.model_path is not None and resolved.model_path.is_file()

    if _wants_torch_gpu(accelerator):
        try:
            import rapidocr
            from rapidocr import EngineType
            from rapidocr.inference_engine.base import FileInfo, InferSession
            from rapidocr.utils.typings import TaskType

            torch_ver, torch_mtype = select_rapidocr_rec_version_and_model(
                resolved.lang_rec,
                engine_type=EngineType.TORCH,
            )
            if torch_ver is not None and torch_mtype is not None:
                info = InferSession.get_model_url(
                    FileInfo(
                        engine_type=EngineType.TORCH,
                        ocr_version=torch_ver,
                        task_type=TaskType.REC,
                        lang_type=resolved.lang_rec,
                        model_type=torch_mtype,
                    )
                )
                model_dir = info.get("model_dir") if isinstance(info, dict) else None
                if not model_dir:
                    return False
                fname = Path(str(model_dir)).name
                if (
                    resolved.model_root_dir is not None
                    and (resolved.model_root_dir / fname).is_file()
                ):
                    return True
                default_dir = Path(rapidocr.__file__).resolve().parent / "models"
                return (default_dir / fname).is_file()
        except Exception:
            return False

    return resolved.model_path is not None and resolved.model_path.is_file()


def _ensure_rtl_support(resolved: ResolvedRapidOCRLanguage) -> None:
    """Raise an actionable error if RapidOCR Arabic/RTL recognition lacks `python-bidi`."""
    from rapidocr import LangRec

    if resolved.lang_rec == LangRec.ARABIC and importlib.util.find_spec("bidi") is None:
        raise ModuleNotFoundError(
            "Arabic/Persian/Urdu OCR requires the optional RTL dependency 'python-bidi'. "
            "Install it with: pip install 'pdf-to-csv-table-extractor[rtl]'"
        )


# Auto script-detection probe thresholds (calibrated on EN/DE/JA/RU/AR/HE/KO/HI/TH/EL).
_AUTO_PROBE_SAMPLE_CROPS = 16
_AUTO_PROBE_MAX_HEADER_CROPS = 10
_AUTO_PROBE_CAND_CROPS = 10
_AUTO_LOW_CONF_THRESHOLD = 0.70
_AUTO_MAX_FAST_PATH_LOW_RATIO = 0.25
_AUTO_FAST_PATH_MIN_CONF = 0.88
_AUTO_NUMERIC_PAGE_MIN_CONF = 0.90
_AUTO_SHORT_CIRCUIT_CONF = 0.90
_AUTO_SHORT_CIRCUIT_MARGIN = 0.08
_AUTO_CORE_SHORT_CIRCUIT_CONF = 0.80
_AUTO_CORE_SHORT_CIRCUIT_CHARS = 15
_AUTO_CORE_SHORT_CIRCUIT_MARGIN = 0.30
_AUTO_CORE_SKIP_EXTRA_MIN_CHARS = 10
_AUTO_CORE_SKIP_EXTRA_MIN_MARGIN = 0.20
_AUTO_PROBE_CORE_SCRIPT_SET: frozenset[str] = frozenset(AUTO_PROBE_CORE_SCRIPTS)
_AUTO_HE_SHORT_CIRCUIT_CONF = _AUTO_CORE_SHORT_CIRCUIT_CONF
_AUTO_HE_SHORT_CIRCUIT_CHARS = _AUTO_CORE_SHORT_CIRCUIT_CHARS
_AUTO_HE_SHORT_CIRCUIT_MARGIN = _AUTO_CORE_SHORT_CIRCUIT_MARGIN
_AUTO_WINNER_MIN_CONF = 0.72
_AUTO_WINNER_MIN_MARGIN = 0.06
_AUTO_DEGRADED_WINNER_MIN_CONF = 0.64
_AUTO_DEGRADED_WINNER_MIN_CHARS = 12
_AUTO_DEGRADED_WINNER_MIN_MARGIN = 0.22
_AUTO_CAND_LOW_V6_MIN_MEDIAN = 0.55
_AUTO_FALLBACK_LOCK_MIN_CONF = 0.78
_AUTO_FALLBACK_LOCK_MAX_LOW_RATIO = 0.40
_AUTO_MAX_DEFERRED_PROBE_PAGES = 3
_ORI_ROTATE_HIGH_CONF_THRESHOLD = 0.85
_ORIENT_CORE_SHORTCIRCUIT_CONF = 0.78
_ORIENT_CORE_SHORTCIRCUIT_CHARS = 10
_ORIENT_CORE_SHORTCIRCUIT_MARGIN = 0.18
_ORIENT_SKIP_EXTRA_CONF = 0.70
_ORIENT_SKIP_EXTRA_MARGIN = 0.15
_AUTO_MIN_NATIVE_CHARS = 4
_AUTO_MIN_NATIVE_RATIO = 0.35
_MAX_WHITE_REC_WIDTH = 2048
_WHITE_REC_BATCH_SIZE = 4
_WHITE_REC_MAX_WIDTH_RATIO = 2.0
_RAPIDOCR_MAX_WH_RATIO_JUMP = 1.35
_MAX_PICTURE_PAGE_AREA_RATIO = 0.85


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if callable `fn` accepts keyword argument `name` (or `**kwargs`)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind is not inspect.Parameter.POSITIONAL_ONLY)
        for p in params
    )


def _stitch_precomputed_crops(
    crops: Sequence[np.ndarray],
    precomputed_indices: Sequence[int],
    precomputed_txts: Sequence[str],
    precomputed_scores: Sequence[float],
    recognize_fn: Callable[[Sequence[np.ndarray]], tuple[list[str], list[float]]],
) -> tuple[list[str], list[float]]:
    """Reuse already-recognized probe crops and run `recognize_fn` only on remaining crops."""
    n = len(crops)
    txts: list[str] = [""] * n
    scores: list[float] = [0.0] * n
    done: set[int] = set()
    for orig_idx, txt, sc in zip(
        precomputed_indices, precomputed_txts, precomputed_scores, strict=False
    ):
        if 0 <= orig_idx < n:
            txts[orig_idx] = txt
            scores[orig_idx] = sc
            done.add(orig_idx)
    rem_indices = [i for i in range(n) if i not in done]
    if rem_indices:
        rem_txts, rem_scores = recognize_fn([crops[i] for i in rem_indices])
        for orig_idx, txt, sc in zip(rem_indices, rem_txts, rem_scores, strict=False):
            txts[orig_idx] = txt
            scores[orig_idx] = sc
    return txts, scores


@dataclass(slots=True)
class AutoLangState:
    """Document-level state tracking dynamically detected OCR script under `ocr_lang='auto'`."""

    resolved: ResolvedRapidOCRLanguage | None = None
    detected_code: str | None = None
    locked: bool = False
    uncertain: bool = False
    failed_probe_pages: int = 0
    probe_hint_script: str | None = None
    parent: AutoLangState | None = field(default=None, repr=False, compare=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


def _get_probe_hint_script(auto_state: AutoLangState | None) -> str | None:
    """Return any orientation-discovered script ordering hint from `auto_state` or its root."""
    if auto_state is None:
        return None
    if auto_state.probe_hint_script:
        return auto_state.probe_hint_script
    if auto_state.parent is not None:
        return auto_state.parent.probe_hint_script
    return None


def _record_probe_hint_script(auto_state: AutoLangState | None, script_code: str | None) -> None:
    """Remember a non-v6 script that won orientation scoring to prioritize it first next."""
    if auto_state is None or not script_code:
        return
    auto_state.probe_hint_script = script_code
    if auto_state.parent is not None:
        auto_state.parent.probe_hint_script = script_code


def _prioritize_probe_script(
    core_cands: list[str], extra_cands: list[str], script: str | None
) -> tuple[list[str], list[str]]:
    """Promote `script` to `core_cands[0]` if it is present in either candidate list."""
    if not script:
        return core_cands, extra_cands
    if script in core_cands:
        return [script, *[c for c in core_cands if c != script]], extra_cands
    if script in extra_cands:
        return [script, *core_cands], [c for c in extra_cands if c != script]
    return core_cands, extra_cands


def _is_v6_cjk_char(ch: str) -> bool:
    """Return True if `ch` is a Japanese/Chinese glyph covered natively by PP-OCRv6."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
    )


def _is_starved_wide_probe(wide_count: int, starved_count: int) -> bool:
    """Return True when a significant share of wide crops came back starved from PP-OCRv6."""
    return wide_count >= 4 and starved_count >= 3 and (starved_count / float(wide_count)) >= 0.35


def _find_starved_wide_crop_indices(
    crops: Sequence[np.ndarray],
    txts: Sequence[str],
    scores: Sequence[float],
) -> tuple[int, list[int]]:
    """Find wide text crops where the default PP-OCRv6 probe produced near-empty or severely
    under-filled output (characteristic of non-Latin Cyrillic/Arabic/Indic/Korean lines read by
    the English/Latin/CJK model). Returns `(wide_crop_count, starved_indices)`.
    """
    wide_count = 0
    starved: list[int] = []
    for idx, (crop, txt, sc) in enumerate(zip(crops, txts, scores, strict=False)):
        if crop is None or crop.ndim < 2:
            continue
        h, w = int(crop.shape[0]), int(crop.shape[1])
        if h < 10 or w < 48:
            continue
        aspect = w / float(h)
        if aspect < 3.0:
            continue
        wide_count += 1
        conf = float(sc)
        if not math.isfinite(conf) or conf < 0.65:
            starved.append(idx)
            continue
        alnum_len = sum(c.isalnum() for c in txt)
        est_latin_chars = aspect * 1.4
        cjk_count = sum(_is_v6_cjk_char(c) for c in txt)
        if cjk_count >= 2 and (alnum_len + 1.5 * cjk_count) >= 0.25 * est_latin_chars:
            continue
        is_starved = (
            alnum_len == 0
            or (alnum_len <= 2 and aspect >= 5.0)
            or (alnum_len < 0.25 * est_latin_chars and aspect >= 6.0)
        )
        if is_starved:
            starved.append(idx)
    return wide_count, starved


@dataclass(slots=True)
class _OcrOrientationStats:
    """Zero-overhead tracker of horizontal vs. vertical OCR token orientations on a page."""

    horiz_count: int = 0
    vert_count: int = 0

    def record(self, tokens: Sequence[OcrToken]) -> None:
        for tok in tokens:
            if sum(ch.isalnum() for ch in tok.text.strip()) < 2:
                continue
            w = float(tok.width)
            h = float(tok.height)
            if not math.isfinite(w) or not math.isfinite(h) or w <= 6.0 or h <= 6.0:
                continue
            if h >= 1.35 * w:
                self.vert_count += 1
            elif w >= 1.15 * h:
                self.horiz_count += 1

    def predominantly_vertical(self) -> bool:
        return self.vert_count >= 4 and self.vert_count >= 2 * self.horiz_count + 2

    def copy(self) -> _OcrOrientationStats:
        return _OcrOrientationStats(self.horiz_count, self.vert_count)

    def restore(self, other: _OcrOrientationStats) -> None:
        self.horiz_count = other.horiz_count
        self.vert_count = other.vert_count

    def reset(self) -> None:
        self.horiz_count = 0
        self.vert_count = 0


def _clone_tentative_auto_state(auto_state: AutoLangState | None) -> AutoLangState | None:
    """Clone an unlocked `AutoLangState` for speculative passes (e.g. `doc_ori` rotated pass)."""
    if auto_state is None:
        return None
    root = auto_state.parent if auto_state.parent is not None else auto_state
    with root.lock:
        if root.locked:
            return root
        return AutoLangState(
            failed_probe_pages=auto_state.failed_probe_pages,
            uncertain=auto_state.uncertain,
            probe_hint_script=root.probe_hint_script or auto_state.probe_hint_script,
            parent=root,
        )


def _commit_tentative_auto_state(
    target: AutoLangState | None, scratch: AutoLangState | None
) -> None:
    """Commit a speculative `AutoLangState` back to `target` unless already locked."""
    if target is None or scratch is None or target is scratch:
        return
    with target.lock:
        if scratch.probe_hint_script and not target.probe_hint_script:
            target.probe_hint_script = scratch.probe_hint_script
        if target.locked:
            return
        target.failed_probe_pages = max(target.failed_probe_pages, scratch.failed_probe_pages)
        if scratch.locked:
            target.resolved = scratch.resolved
            target.detected_code = scratch.detected_code
            target.locked = True
            target.uncertain = scratch.uncertain
        else:
            target.uncertain = target.uncertain or scratch.uncertain


class _WhitePaddedCtcRecognizer:
    """Lightweight ONNX Runtime CTC recognizer for white-padded models (e.g. Rivok Hebrew SVTRv2).

    Preprocesses crops identically to Rivok/paddleocr-hebrew: resize height to 48 keeping aspect
    ratio, add a 4 px white right margin to avoid edge clipping, right-pad with white (255) to a
    multiple of 16, normalize `(x / 255 - 0.5) / 0.5`, and run greedy CTC decoding in logical
    Unicode reading order.
    """

    def __init__(
        self,
        model_path: Path,
        keys_path: Path,
        *,
        accelerator: ResolvedAccelerator,
        ort_intra_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        self.keys_path = keys_path
        raw_lines = keys_path.read_text(encoding="utf-8-sig").splitlines()
        self.chars: list[str] = ["<blank>", *raw_lines, " "]

        providers: list[Any]
        if accelerator.resolved_device == "cuda" and accelerator.onnx_primary_provider == CUDA_EP:
            providers = [(CUDA_EP, {"device_id": accelerator.gpu_id}), "CPUExecutionProvider"]
        elif accelerator.resolved_device == "rocm" and accelerator.onnx_primary_provider in (
            MIGRAPHX_EP,
            ROCM_EP,
        ):
            providers = [
                (accelerator.onnx_primary_provider, {"device_id": accelerator.gpu_id}),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.enable_cpu_mem_arena = False
        if providers == ["CPUExecutionProvider"]:
            eff_threads = (
                ort_intra_threads
                if ort_intra_threads is not None
                else _compute_ort_intra_threads(1)
            )
            sess_opts.intra_op_num_threads = max(1, min(_MAX_REC_ORT_THREADS, eff_threads))
            sess_opts.inter_op_num_threads = 1
        sess_opts.log_severity_level = 3

        self._session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=providers
        )
        self._input_name = self._session.get_inputs()[0].name
        self._outputs_probs: bool | None = None

    def recognize_crops(
        self,
        crops: Sequence[np.ndarray],
        *,
        cancel_check: Callable[[], None] | None = None,
    ) -> tuple[list[str], list[float]]:
        if not crops:
            return [], []

        txts: list[str] = [""] * len(crops)
        scores: list[float] = [0.0] * len(crops)

        prepared: list[tuple[int, int, np.ndarray]] = []
        for idx, crop in enumerate(crops):
            if crop is None or crop.ndim < 2 or crop.size == 0:
                continue
            h, w = crop.shape[:2]
            if h <= 0 or w <= 0:
                continue
            if crop.ndim == 2:
                bgr_crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            elif crop.shape[2] == 4:
                bgr_crop = crop[:, :, :3]
            elif crop.shape[2] == 1:
                bgr_crop = cv2.cvtColor(crop[:, :, 0], cv2.COLOR_GRAY2BGR)
            else:
                bgr_crop = crop
            new_w = max(16, min(_MAX_WHITE_REC_WIDTH, int(round(w * (48.0 / float(h))))))
            interp = cv2.INTER_AREA if h > 48 else cv2.INTER_CUBIC
            resized = cv2.resize(bgr_crop, (new_w, 48), interpolation=interp)
            # Small white right margin prevents edge-clipped trailing characters (e.g. "USB-C").
            padded_w = new_w + 4
            pad_w = max(16, ((padded_w + 15) // 16) * 16)
            prepared.append((idx, pad_w, resized))

        if not prepared:
            return txts, scores

        # Sort by width and pack compact batches (<= 4 crops and <= 3x width ratio).
        # Splitting when width ratio exceeds 3x avoids extreme white-padding blank collapse
        # on narrow single-digit cells (e.g. "3" mixed with wide multi-word Hebrew phrases).
        prepared.sort(key=lambda item: item[1])
        batches: list[list[tuple[int, int, np.ndarray]]] = []
        cur_batch: list[tuple[int, int, np.ndarray]] = []
        for item in prepared:
            if cur_batch and (
                len(cur_batch) >= _WHITE_REC_BATCH_SIZE
                or item[1] > cur_batch[0][1] * _WHITE_REC_MAX_WIDTH_RATIO
            ):
                batches.append(cur_batch)
                cur_batch = [item]
            else:
                cur_batch.append(item)
        if cur_batch:
            batches.append(cur_batch)

        chars = self.chars
        n_chars = len(chars)

        for chunk in batches:
            if cancel_check is not None:
                cancel_check()
            max_w = max(item[1] for item in chunk)
            # Normalized white pixel: (255 / 255 - 0.5) / 0.5 == 1.0.
            batch_arr = np.ones((len(chunk), 3, 48, max_w), dtype=np.float32)
            for b_idx, (_orig_idx, _pw, crop_img) in enumerate(chunk):
                nw = crop_img.shape[1]
                blob = cv2.dnn.blobFromImage(
                    crop_img,
                    scalefactor=1.0 / 127.5,
                    mean=(127.5, 127.5, 127.5),
                    swapRB=False,
                    crop=False,
                )
                batch_arr[b_idx, :, :, :nw] = blob[0]

            logits_batch = self._session.run(None, {self._input_name: batch_arr})[0]
            for b_idx, (orig_idx, _pw, _resized) in enumerate(chunk):
                logits = logits_batch[b_idx]
                if logits.size == 0:
                    continue
                if self._outputs_probs is None:
                    self._outputs_probs = float(logits.min()) >= -1e-3 and bool(
                        np.allclose(logits.sum(axis=-1), 1.0, atol=1e-2)
                    )
                indices = logits.argmax(axis=-1)
                max_vals = np.take_along_axis(logits, indices[:, None], axis=-1).squeeze(-1)
                if not self._outputs_probs:
                    # Since max(logits - max_vals) == 0 -> exp(0) == 1.0, max softmax prob is
                    # simply 1.0 / sum(exp(logits - max_vals)).
                    denom = np.exp(logits - max_vals[:, None]).sum(axis=-1)
                    probs = 1.0 / denom
                else:
                    probs = max_vals

                selection = indices != 0
                if selection.size > 1:
                    selection[1:] &= indices[1:] != indices[:-1]
                valid_indices = indices[selection]
                if valid_indices.size == 0:
                    continue
                valid_probs = probs[selection]
                out_chars: list[str] = []
                out_probs: list[float] = []
                for ci_raw, pr_raw in zip(
                    valid_indices.tolist(), valid_probs.tolist(), strict=True
                ):
                    if ci_raw < n_chars:
                        out_chars.append(chars[ci_raw])
                        out_probs.append(float(pr_raw))
                txts[orig_idx] = "".join(out_chars).strip()
                scores[orig_idx] = float(np.mean(out_probs)) if out_probs else 0.0

        return txts, scores


class _FastCTCDecoder:
    """Single-pass wrapper around RapidOCR's CTCLabelDecode avoiding double 18k-class scans."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(
        self,
        preds: np.ndarray,
        return_word_box: bool = False,
        **kwargs: Any,
    ) -> Any:
        if isinstance(preds, np.ndarray) and preds.ndim == 3:
            preds_idx = preds.argmax(axis=2)
            preds_prob = np.take_along_axis(preds, preds_idx[:, :, None], axis=2).squeeze(2)
            wh_ratio_list = kwargs.get("wh_ratio_list", (1.0,))
            max_wh_ratio = kwargs.get("max_wh_ratio", 1.0)
            return self._inner.decode(
                preds_idx,
                preds_prob,
                return_word_box,
                wh_ratio_list,
                max_wh_ratio,
                remove_duplicate=True,
            )
        return self._inner(preds, return_word_box, **kwargs)


def _install_fast_ctc_decode(ocr: Any) -> None:
    """Wrap `ocr.text_rec.postprocess_op` with single-pass `np.take_along_axis` CTC decoding."""
    text_rec = getattr(ocr, "text_rec", None)
    if text_rec is None:
        return
    post = getattr(text_rec, "postprocess_op", None)
    if (
        post is not None
        and not isinstance(post, _FastCTCDecoder)
        and callable(getattr(post, "decode", None))
    ):
        text_rec.postprocess_op = _FastCTCDecoder(post)


def _has_direct_text_det(ocr: Any) -> bool:
    """Return True if `ocr` exposes a stateless RapidOCR `text_det` session & postprocessor."""
    text_det = getattr(ocr, "text_det", None)
    if text_det is None and callable(getattr(ocr, "_load_det_model", None)):
        text_det = ocr._load_det_model()
    return (
        text_det is not None
        and callable(getattr(text_det, "session", None))
        and callable(getattr(text_det, "postprocess_op", None))
        and callable(getattr(text_det, "sorted_boxes", None))
    )


def _run_direct_text_det(
    det_ocr: Any,
    bgr: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
    bypass_min_upscale: bool = False,
    max_side_len: int = _DEFAULT_MAX_SIDE_LEN,
) -> np.ndarray:
    """Run stateless float32 DBNet Det directly via `det_ocr.text_det.session`.

    Eliminates RapidOCR's float64 DetPreProcess promotion, redundant prose cropping, and
    2-step resize blur while faithfully preserving `Global.max_side_len`, `min_side_len`,
    vertical padding for ultra-wide strips, and custom Det mean/std normalization.
    """
    text_det = getattr(det_ocr, "text_det", None)
    if text_det is None:
        text_det = det_ocr._load_det_model()

    h0, w0 = bgr.shape[:2]
    if h0 <= 0 or w0 <= 0:
        return np.empty((0, 4, 2), dtype=np.float32)

    cfg_global = getattr(getattr(det_ocr, "cfg", None), "Global", None)
    use_preprocess_img = bool(getattr(cfg_global, "use_preprocess_img", True))
    min_side_len = int(getattr(det_ocr, "min_side_len", 30) or 30)
    eff_max_side_len = int(getattr(det_ocr, "max_side_len", max_side_len) or max_side_len)
    use_vpad = bool(getattr(cfg_global, "use_vertical_padding", True))
    min_height = float(getattr(det_ocr, "min_height", 30) or 30)
    wh_ratio = float(getattr(det_ocr, "width_height_ratio", 8))

    work_bgr = bgr
    pad_top = 0
    if use_vpad and (h0 <= min_height or (wh_ratio != -1 and (w0 / float(h0)) > wh_ratio)):
        new_h = max(int(w0 / wh_ratio) if wh_ratio > 0 else 0, int(min_height)) * 2
        pad_top = int(abs(new_h - h0) / 2)
        if pad_top > 0:
            work_bgr = cv2.copyMakeBorder(
                bgr, pad_top, pad_top, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )

    hp, wp = work_bgr.shape[:2]
    if target_size is not None and pad_top == 0:
        tw, th = target_size
    elif target_size is not None and pad_top > 0:
        scale_t = target_size[0] / float(max(1, w0))
        tw = max(32, int(round(wp * scale_t)))
        th = max(32, int(round(hp * scale_t)))
    else:
        tw, th = wp, hp

    if use_preprocess_img and max(tw, th) > eff_max_side_len:
        r = float(eff_max_side_len) / float(max(tw, th))
        tw = int(tw * r)
        th = int(th * r)
    if use_preprocess_img and min(tw, th) < min_side_len:
        r = float(min_side_len) / float(max(1, min(tw, th)))
        tw = int(tw * r)
        th = int(th * r)

    if not bypass_min_upscale:
        limit_type = getattr(text_det, "limit_type", "min")
        limit_side_len = int(getattr(text_det, "limit_side_len", 736) or 736)
        if limit_type == "max" and max(tw, th) > limit_side_len:
            r = float(limit_side_len) / float(max(tw, th))
            tw = int(tw * r)
            th = int(th * r)
        elif limit_type != "max" and min(tw, th) < limit_side_len:
            r = float(limit_side_len) / float(max(1, min(tw, th)))
            tw = int(tw * r)
            th = int(th * r)

    rw = max(32, int(round(tw / 32.0)) * 32)
    rh = max(32, int(round(th / 32.0)) * 32)
    if rw == wp and rh == hp:
        resized = work_bgr if work_bgr.flags.c_contiguous else np.ascontiguousarray(work_bgr)
    else:
        resized = cv2.resize(work_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)

    det_mean = getattr(text_det, "mean", None)
    det_std = getattr(text_det, "std", None)
    mean_vals = [0.5, 0.5, 0.5] if det_mean is None else [float(x) for x in det_mean]
    std_vals = [0.5, 0.5, 0.5] if det_std is None else [float(x) for x in det_std]
    is_default_norm = (
        len(mean_vals) == 3
        and len(std_vals) == 3
        and all(abs(m - 0.5) < 1e-6 for m in mean_vals)
        and all(abs(s - 0.5) < 1e-6 for s in std_vals)
    )
    if is_default_norm:
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0 / 127.5,
            mean=(127.5, 127.5, 127.5),
            swapRB=False,
            crop=False,
        )
    else:
        mean_arr = np.asarray(mean_vals, dtype=np.float32).reshape(1, 1, 3)
        std_arr = np.asarray(std_vals, dtype=np.float32).reshape(1, 1, 3)
        norm = (resized.astype(np.float32) * np.float32(1.0 / 255.0) - mean_arr) / std_arr
        blob = np.ascontiguousarray(norm.transpose(2, 0, 1)[np.newaxis, :], dtype=np.float32)

    preds = text_det.session(blob)
    boxes, _scores = text_det.postprocess_op(preds, (hp, wp))
    if len(boxes) < 1:
        return np.empty((0, 4, 2), dtype=np.float32)
    sorted_boxes: np.ndarray = text_det.sorted_boxes(boxes).astype(np.float32, copy=False)
    if pad_top > 0:
        sorted_boxes = sorted_boxes.copy()
        sorted_boxes[:, :, 1] = np.clip(sorted_boxes[:, :, 1] - float(pad_top), 0.0, float(h0))
        sorted_boxes[:, :, 0] = np.clip(sorted_boxes[:, :, 0], 0.0, float(w0))
    return sorted_boxes


class _SharedOcrModelCache:
    """Thread-safe decoupled Det + bounded LRU Rec-only session cache shared across workers."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        # Serializes non-direct `det_ocr(...)` fallback calls across shared workers so they
        # cannot race on mutable RapidOCR attributes (`use_rec`, `text_det.preprocess_op`).
        self.det_fallback_lock = threading.Lock()
        self.det_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self.rec_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def get_det(self, key: tuple[Any, ...]) -> Any | None:
        with self.lock:
            val = self.det_cache.get(key)
            if val is not None:
                self.det_cache.move_to_end(key)
            return val

    def put_det(self, key: tuple[Any, ...], val: Any) -> Any:
        with self.lock:
            existing = self.det_cache.get(key)
            if existing is not None:
                self.det_cache.move_to_end(key)
                return existing
            self.det_cache[key] = val
            while len(self.det_cache) > _MAX_CACHED_DET_MODELS:
                self.det_cache.popitem(last=False)
            return val

    def get_rec(self, key: tuple[Any, ...]) -> Any | None:
        with self.lock:
            val = self.rec_cache.get(key)
            if val is not None:
                self.rec_cache.move_to_end(key)
            return val

    def put_rec(self, key: tuple[Any, ...], val: Any) -> Any:
        with self.lock:
            existing = self.rec_cache.get(key)
            if existing is not None:
                self.rec_cache.move_to_end(key)
                return existing
            self.rec_cache[key] = val
            while len(self.rec_cache) > _MAX_CACHED_REC_MODELS:
                self.rec_cache.popitem(last=False)
            return val


def build_rapidocr_params(
    config: ExtractionConfig,
    accelerator: ResolvedAccelerator,
    *,
    resolved: ResolvedRapidOCRLanguage | None = None,
    ort_intra_threads: int | None = None,
    rec_only: bool = False,
    det_only: bool = False,
) -> dict[str, Any]:
    """Build RapidOCR v3 parameter dictionary for the requested language and accelerator."""
    from rapidocr import EngineType, LangRec

    lang_cfg = (
        resolved
        if resolved is not None
        else resolve_rapidocr_config(config.ocr_lang, lang_dir=config.lang_dir)
    )
    min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
    use_external_white_rec = lang_cfg.rec_pad_mode == "white" and not rec_only
    skip_rec_params = det_only or use_external_white_rec

    params: dict[str, Any] = {
        "Global.log_level": "warning",
        "Global.max_side_len": _compute_max_side_len(config.dpi),
        # Document table pages are deskewed upright at page level; disabling 180-deg line angle
        # classification avoids unnecessary inference and skips downloading the unused cls model.
        "Global.use_cls": False,
        "Global.text_score": min_conf,
        "Det.max_candidates": 5000,
        "Rec.lang_type": LangRec.EN if det_only else lang_cfg.lang_rec,
    }
    if det_only:
        params["Global.use_det"] = True
        params["Global.use_rec"] = False
    elif rec_only:
        params["Global.use_det"] = False
        params["Global.use_rec"] = True
    elif use_external_white_rec:
        params["Global.use_rec"] = False
    if lang_cfg.model_root_dir is not None:
        params["Global.model_root_dir"] = str(lang_cfg.model_root_dir)
    if not skip_rec_params:
        if lang_cfg.keys_path is not None:
            params["Rec.rec_keys_path"] = str(lang_cfg.keys_path)
        if lang_cfg.rec_img_shape is not None:
            rec_shape = lang_cfg.rec_img_shape
        elif lang_cfg.lang_rec == LangRec.TH:
            rec_shape = (3, 48, 320)
        else:
            rec_shape = _DEFAULT_REC_IMG_SHAPE
        params["Rec.rec_img_shape"] = list(rec_shape)
    is_custom_det_pack = lang_cfg.pack is not None and lang_cfg.pack.det_model_path is not None
    is_custom_rec_pack = (
        not skip_rec_params and lang_cfg.pack is not None and lang_cfg.pack.model_path is not None
    )
    wants_torch = _wants_torch_gpu(accelerator)

    if wants_torch:
        params["EngineConfig.torch.use_cuda"] = True
        params["EngineConfig.torch.cuda_ep_cfg.device_id"] = accelerator.gpu_id

        # Detection: keep ONNX Runtime if user supplied a custom `.onnx` detection pack;
        # ignore cached built-in `.onnx` det paths so PyTorch GPU continues using Torch Det.
        if is_custom_det_pack and lang_cfg.det_model_path is not None:
            if not rec_only:
                params["Det.model_path"] = str(lang_cfg.det_model_path)
            if lang_cfg.det_model_path.suffix.lower() == ".onnx":
                params["Det.engine_type"] = EngineType.ONNXRUNTIME
            else:
                params["Det.engine_type"] = EngineType.TORCH
        else:
            params["Det.engine_type"] = EngineType.TORCH

        # Recognition: honor custom `.onnx` packs via ONNXRUNTIME and route built-in scripts
        # using EngineType.TORCH-compatible (OCRVersion, ModelType) pairs (falling back to
        # ONNXRUNTIME for scripts that have no PyTorch weights such as ESLAV/TH/EL).
        if not skip_rec_params:
            if is_custom_rec_pack and lang_cfg.model_path is not None:
                params["Rec.model_path"] = str(lang_cfg.model_path)
                if lang_cfg.model_path.suffix.lower() == ".onnx":
                    params["Rec.engine_type"] = EngineType.ONNXRUNTIME
                else:
                    params["Rec.engine_type"] = EngineType.TORCH
            else:
                torch_ver, torch_mtype = select_rapidocr_rec_version_and_model(
                    lang_cfg.lang_rec,
                    engine_type=EngineType.TORCH,
                )
                if torch_ver is not None and torch_mtype is not None:
                    params["Rec.engine_type"] = EngineType.TORCH
                    params["Rec.ocr_version"] = torch_ver
                    params["Rec.model_type"] = torch_mtype
                else:
                    params["Rec.engine_type"] = EngineType.ONNXRUNTIME
                    if lang_cfg.ocr_version is not None and lang_cfg.model_type is not None:
                        params["Rec.ocr_version"] = lang_cfg.ocr_version
                        params["Rec.model_type"] = lang_cfg.model_type
                    if lang_cfg.model_path is not None:
                        params["Rec.model_path"] = str(lang_cfg.model_path)
    else:
        if not rec_only and lang_cfg.det_model_path is not None:
            params["Det.model_path"] = str(lang_cfg.det_model_path)
        if not skip_rec_params:
            if lang_cfg.ocr_version is not None and lang_cfg.model_type is not None:
                params["Rec.ocr_version"] = lang_cfg.ocr_version
                params["Rec.model_type"] = lang_cfg.model_type
            if lang_cfg.model_path is not None:
                params["Rec.model_path"] = str(lang_cfg.model_path)

        if accelerator.resolved_device == "cpu":
            threads = (
                ort_intra_threads if ort_intra_threads is not None else _compute_ort_intra_threads()
            )
            if rec_only:
                threads = max(1, min(_MAX_REC_ORT_THREADS, threads))
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
            params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        elif accelerator.resolved_device == "cuda" and accelerator.onnx_primary_provider == CUDA_EP:
            params["EngineConfig.onnxruntime.use_cuda"] = True
            params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"] = accelerator.gpu_id
        elif accelerator.resolved_device == "rocm" and accelerator.onnx_primary_provider in (
            MIGRAPHX_EP,
            ROCM_EP,
        ):
            params["EngineConfig.onnxruntime.use_cuda"] = False

    return params


@contextlib.contextmanager
def _rocm_ort_provider_patch(accelerator: ResolvedAccelerator) -> Iterator[None]:
    """Thread-safely prepend AMD MIGraphX/ROCm EP to RapidOCR's ProviderConfig.get_ep_list."""
    if accelerator.resolved_device != "rocm" or accelerator.onnx_primary_provider not in (
        MIGRAPHX_EP,
        ROCM_EP,
    ):
        yield
        return

    from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig

    with _ROCM_PATCH_LOCK:
        original_get_ep_list = ProviderConfig.get_ep_list
        target_provider = accelerator.onnx_primary_provider
        gpu_id = accelerator.gpu_id

        def _patched_get_ep_list(self: Any) -> list[tuple[str, dict[str, Any]]]:
            eps = list(original_get_ep_list(self))
            if target_provider in getattr(self, "had_providers", ()):
                eps.insert(0, (target_provider, {"device_id": gpu_id}))
            return eps

        ProviderConfig.get_ep_list = _patched_get_ep_list  # type: ignore[method-assign]
        try:
            yield
        finally:
            ProviderConfig.get_ep_list = original_get_ep_list  # type: ignore[method-assign]


def _eager_load_rapidocr_sessions(ocr: Any) -> None:
    """Force RapidOCR 3.10+ lazy det/cls/rec sessions to instantiate while EP patch is active."""
    for flag_attr, loader_attr in (
        ("use_det", "_load_det_model"),
        ("use_cls", "_load_cls_model"),
        ("use_rec", "_load_rec_model"),
    ):
        if getattr(ocr, flag_attr, True) and hasattr(ocr, loader_attr):
            getattr(ocr, loader_attr)()


_CURR_LOOKALIKE_PRE_RE = re.compile(r"^([+-]? ?)(W|N|则|天|P|Р)( ?[0-9][0-9., ']*[+-]?)$")
_CURR_LOOKALIKE_SUF_RE = re.compile(r"^([+-]? ?[0-9][0-9.,']*(?: [0-9.,']+)* ?)(P|Р|W|N|则)$")
_CURR_DROPPED_NUM_RE = re.compile(r"^([+-]?)([0-9][0-9 ']*[.,][0-9., ']*[+-]?)$")


def _max_true_run(row: np.ndarray) -> int:
    """Return the longest contiguous run of True values in a 1D boolean array."""
    best = 0
    cur = 0
    for val in row:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _extract_glyph_segments(
    gray: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> tuple[np.ndarray | None, list[tuple[int, int]], int]:
    """Binarize a token crop and return `(ink_mask, x_segments, ink_height)`."""
    h_img, w_img = gray.shape
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w_img, x2), min(h_img, y2)
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None, [], 0
    crop = gray[cy1:cy2, cx1:cx2]
    lo = int(np.percentile(crop, 5))
    hi = int(np.percentile(crop, 95))
    if hi - lo < 25:
        return None, [], 0
    ink = (crop < ((lo + hi) // 2)).copy()
    # Strip horizontal/vertical table border lines touching the outer 4 px edges of the crop.
    ch, cw = ink.shape
    row_cov = ink.mean(axis=1)
    for r_idx in (*range(min(4, ch)), *range(max(0, ch - 4), ch)):
        if row_cov[r_idx] >= 0.70:
            ink[r_idx, :] = False
    col_cov = ink.mean(axis=0)
    for c_idx in (*range(min(4, cw)), *range(max(0, cw - 4), cw)):
        if col_cov[c_idx] >= 0.80:
            ink[:, c_idx] = False
    ys_all = np.where(ink.any(axis=1))[0]
    if ys_all.size == 0:
        return None, [], 0
    ink_h = int(ys_all[-1] - ys_all[0] + 1)
    col_has = ink.any(axis=0)
    segs: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for idx, has_ink in enumerate(col_has):
        if has_ink and not in_seg:
            seg_start = idx
            in_seg = True
        elif not has_ink and in_seg:
            if int(ink[:, seg_start:idx].sum()) >= 4:
                segs.append((seg_start, idx))
            in_seg = False
    if in_seg and int(ink[:, seg_start:].sum()) >= 4:
        segs.append((seg_start, len(col_has)))
    return ink, segs, ink_h


def _crop_glyph_segment(ink: np.ndarray, seg: tuple[int, int]) -> np.ndarray | None:
    sub = ink[:, seg[0] : seg[1]]
    ys, xs = np.where(sub)
    if ys.size == 0:
        return None
    return np.asarray(sub[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1])


def _is_won_glyph(mask: np.ndarray) -> bool:
    """Distinguish Korean Won `₩` (solid horizontal crossbar across middle) from Latin `W`."""
    h, w = mask.shape
    if h < 10 or w < 10:
        return False
    mid = mask[int(h * 0.34) : int(h * 0.72), :]
    if mid.size == 0:
        return False
    mid_run = max(_max_true_run(r) for r in mid) / float(w)
    top_fill = float(mask[: max(1, int(h * 0.18)), :].mean())
    bot_fill = float(mask[int(h * 0.82) :, :].mean())
    return mid_run >= 0.72 and top_fill < 0.75 and bot_fill < 0.75


def _is_ruble_glyph(mask: np.ndarray) -> bool:
    """Distinguish Russian Ruble `₽` (horizontal bar crossing left/right of lower stem) from `P`."""
    h, w = mask.shape
    if h < 10 or w < 8:
        return False
    left_band = mask[int(h * 0.10) : int(h * 0.90), : max(2, int(w * 0.60))]
    stem_x = int(np.argmax(left_band.mean(axis=0)))
    if stem_x < 1:
        return False
    left_mid = float(mask[int(h * 0.44) : int(h * 0.84), :stem_x].mean())
    left_top = float(mask[: max(1, int(h * 0.25)), :stem_x].mean())
    low_right = mask[int(h * 0.60) : int(h * 0.85), int(w * 0.40) : int(w * 0.82)]
    mid_bar_r = float(low_right.any(axis=0).mean()) if low_right.size else 0.0
    return left_mid >= 0.20 and left_mid > left_top + 0.15 and mid_bar_r >= 0.45


def _is_shekel_glyph(mask: np.ndarray) -> bool:
    """Distinguish Israeli Shekel `₪` (top-left + bottom-right bars & 3 vertical stems) from `N`."""
    h, w = mask.shape
    if h < 10 or w < 10:
        return False
    top_l = float(mask[: max(1, int(h * 0.24)), int(w * 0.15) : int(w * 0.62)].any(axis=0).mean())
    bot_r = float(mask[int(h * 0.76) :, int(w * 0.38) : int(w * 0.85)].any(axis=0).mean())
    mid = mask[int(h * 0.35) : int(h * 0.65), :]
    mid_run = max(_max_true_run(r) for r in mid) / float(w) if mid.size else 1.0
    col_mid = mask[int(h * 0.28) : int(h * 0.72), :].mean(axis=0)
    has_left = float(np.max(col_mid[: max(1, int(w * 0.25))])) >= 0.65
    has_right = float(np.max(col_mid[int(w * 0.75) :])) >= 0.65
    center_box = mask[int(h * 0.28) : int(h * 0.72), int(w * 0.36) : int(w * 0.64)]
    has_center_stem = bool(center_box.size and float(np.max(center_box.mean(axis=0))) >= 0.50)
    has_center_gap = float(np.min(col_mid[int(w * 0.20) : int(w * 0.80)])) <= 0.25
    left_low = (
        float(np.max(mask[int(h * 0.55) : int(h * 0.92), : max(2, int(w * 0.24))].mean(axis=0)))
        >= 0.65
    )
    right_high = (
        float(np.max(mask[int(h * 0.08) : int(h * 0.45), int(w * 0.76) :].mean(axis=0))) >= 0.65
    )
    return (
        top_l >= 0.80
        and bot_r >= 0.80
        and mid_run < 0.55
        and has_left
        and has_right
        and has_center_stem
        and has_center_gap
        and left_low
        and right_high
    )


def _is_rupee_glyph(mask: np.ndarray) -> bool:
    """Distinguish Indian Rupee `₹` (two top bars + diagonal leg + open mid-right) from digits."""
    h, w = mask.shape
    if h < 10 or w < 8 or (w / float(h)) < 0.45:
        return False
    run1 = max(_max_true_run(r) for r in mask[: max(2, int(h * 0.20)), :]) / float(w)
    run2 = max(_max_true_run(r) for r in mask[int(h * 0.20) : int(h * 0.50), :]) / float(w)
    bot_left = float(mask[int(h * 0.65) :, : max(1, int(w * 0.22))].mean())
    bot_right = float(mask[int(h * 0.65) :, int(w * 0.45) :].mean())
    mid_right_void = float(mask[int(h * 0.50) : int(h * 0.78), int(w * 0.74) :].mean())
    return (
        run1 >= 0.78
        and run2 >= 0.72
        and bot_left < 0.25
        and bot_right > max(0.14, bot_left)
        and mid_right_void < 0.20
    )


_UK_BE_LANG_CODES: frozenset[str] = frozenset(
    {"uk", "ua", "ukr", "ukrainian", "be", "bel", "belarusian"}
)
_LANG_SPEC_SPLIT_RE = re.compile(r"[+,\s]+")


def _is_uk_be_ocr_context(
    config: ExtractionConfig,
    resolved: ResolvedRapidOCRLanguage,
    auto_state: AutoLangState | None = None,
) -> bool:
    """Return True when the active OCR language/hint (incl. multi-lang specs) targets uk or be."""
    raw_values = (
        config.ocr_lang or "",
        config.ocr_lang_hint or "",
        resolved.pack.code if resolved.pack is not None else "",
        auto_state.detected_code or "" if auto_state is not None else "",
    )
    for raw in raw_values:
        for token in _LANG_SPEC_SPLIT_RE.split(raw.strip().lower()):
            if token in _UK_BE_LANG_CODES:
                return True
    return False


def _repair_ocr_currency_tokens(
    tokens: list[OcrToken],
    page_image: Image.Image,
    *,
    gray: np.ndarray | None = None,
) -> list[OcrToken]:
    """Pixel-verify rare Unicode currency symbols (`₩`, `₪`, `₽`, `₹`) misread or dropped by OCR.

    PP-OCRv6/v5 frequently confuses `₩`->`W`, `₪`->`N`/`则`, `₽`->`P`, or CTC-drops leading `₹`
    when recognizing English/multi-currency tables. This pass inspects ONLY tokens matching a
    currency-adjacent lookalike or formatted number pattern, lazily converts the page once (or
    reuses `gray` when provided), and only rewrites a character when its cropped glyph pixels
    pass strict geometric verification.
    """
    if not tokens:
        return tokens
    gray_buf: np.ndarray | None = gray

    def _get_gray() -> np.ndarray:
        nonlocal gray_buf
        if gray_buf is None:
            gray_buf = np.asarray(page_image.convert("L"), dtype=np.uint8)
        return gray_buf

    repaired: list[OcrToken] = []
    for tok in tokens:
        text = tok.text
        if len(text) > 64:
            repaired.append(tok)
            continue
        new_text: str | None = None

        m_pre = _CURR_LOOKALIKE_PRE_RE.match(text)
        if m_pre is not None:
            lead, sym, rest = m_pre.groups()
            ink, segs, _ = _extract_glyph_segments(
                _get_gray(), int(tok.x1), int(tok.y1), int(tok.x2), int(tok.y2)
            )
            if ink is not None and segs:
                seg_idx = 1 if lead.strip() in ("+", "-") else 0
                if seg_idx < len(segs):
                    gm = _crop_glyph_segment(ink, segs[seg_idx])
                    if gm is not None:
                        if sym == "W" and _is_won_glyph(gm):
                            new_text = f"{lead}₩{rest}"
                        elif sym in ("N", "则") and _is_shekel_glyph(gm):
                            new_text = f"{lead}₪{rest}"
                        elif sym == "天" and _is_rupee_glyph(gm):
                            new_text = f"{lead}₹{rest}"
                        elif sym in ("P", "Р") and _is_ruble_glyph(gm):
                            new_text = f"{lead}₽{rest}"

        if new_text is None:
            m_suf = _CURR_LOOKALIKE_SUF_RE.match(text)
            if m_suf is not None:
                body, sym = m_suf.groups()
                ink, segs, _ = _extract_glyph_segments(
                    _get_gray(), int(tok.x1), int(tok.y1), int(tok.x2), int(tok.y2)
                )
                if ink is not None and segs:
                    gm = _crop_glyph_segment(ink, segs[-1])
                    if gm is not None:
                        if sym in ("P", "Р") and _is_ruble_glyph(gm):
                            new_text = f"{body}₽"
                        elif sym == "W" and _is_won_glyph(gm):
                            new_text = f"{body}₩"
                        elif sym in ("N", "则") and _is_shekel_glyph(gm):
                            new_text = f"{body}₪"

        if new_text is None and len(text) >= 5:
            m_num = _CURR_DROPPED_NUM_RE.match(text)
            if m_num is not None:
                sign, num = m_num.groups()
                non_space = len(text.replace(" ", ""))
                ink, segs, ink_h = _extract_glyph_segments(
                    _get_gray(), int(tok.x1), int(tok.y1), int(tok.x2), int(tok.y2)
                )
                if ink is not None and len(segs) == non_space + 1 and ink_h >= 12:
                    min_glyph_h = max(10, int(ink_h * 0.55))
                    lead_idx = 1 if sign in ("+", "-") else 0
                    if lead_idx < len(segs):
                        gm_lead = _crop_glyph_segment(ink, segs[lead_idx])
                        if (
                            gm_lead is not None
                            and gm_lead.shape[0] >= min_glyph_h
                            and _is_rupee_glyph(gm_lead)
                        ):
                            new_text = f"{sign}₹{num}"

        if new_text is not None:
            repaired.append(
                OcrToken(
                    text=new_text,
                    x1=tok.x1,
                    y1=tok.y1,
                    x2=tok.x2,
                    y2=tok.y2,
                    confidence=tok.confidence,
                )
            )
        else:
            repaired.append(tok)
    return repaired


def _valid_box_to_geom_token(
    pts: np.ndarray, *, x_off: float = 0.0, y_off: float = 0.0
) -> OcrToken | None:
    """Validate a 4-point Det box (>= 2 px sides) and convert to a geometry-only `OcrToken`."""
    bx_min_x = float(np.min(pts[:, 0]))
    bx_max_x = float(np.max(pts[:, 0]))
    bx_min_y = float(np.min(pts[:, 1]))
    bx_max_y = float(np.max(pts[:, 1]))
    # Skip degenerate/edge-clipped boxes (< 2 px): cv2.warpPerspective treats dsize=0
    # as full image dimensions, which would feed full-page crops into recognize_txt().
    if (bx_max_x - bx_min_x) < 2.0 or (bx_max_y - bx_min_y) < 2.0:
        return None
    if len(pts) >= 4:
        edge_w = max(
            float(np.linalg.norm(pts[0] - pts[1])),
            float(np.linalg.norm(pts[2] - pts[3])),
        )
        edge_h = max(
            float(np.linalg.norm(pts[0] - pts[3])),
            float(np.linalg.norm(pts[1] - pts[2])),
        )
        if edge_w < 2.0 or edge_h < 2.0:
            return None
    return OcrToken(
        text="x",
        x1=bx_min_x + x_off,
        y1=bx_min_y + y_off,
        x2=bx_max_x + x_off,
        y2=bx_max_y + y_off,
        confidence=1.0,
    )


def _point_to_grid_dist_sq(cx: float, cy: float, grid: DetectedGrid) -> float:
    """Return squared Euclidean distance from `(cx, cy)` to grid rectangle `[x1..x2, y1..y2]`."""
    dx = 0.0
    if cx < grid.x1:
        dx = grid.x1 - cx
    elif cx > grid.x2:
        dx = cx - grid.x2
    dy = 0.0
    if cy < grid.y1:
        dy = grid.y1 - cy
    elif cy > grid.y2:
        dy = cy - grid.y2
    return dx * dx + dy * dy


def _is_closest_matching_grid(
    tok: OcrToken,
    grid_idx: int,
    grids: Sequence[DetectedGrid],
    *,
    margin: float = 6.0,
) -> bool:
    """Return True iff `grids[grid_idx]` matches `tok` within `margin` and is uniquely closest.

    Uses minimum squared Euclidean distance to `[g.x1..g.x2, g.y1..g.y2]` with deterministic
    tie-break by lowest grid index so adjacent tables `< 12px` apart never duplicate tokens.
    """
    target = grids[grid_idx]
    if not _token_inside_grid(tok, target, margin=margin):
        return False
    if len(grids) <= 1:
        return True
    cx, cy = tok.cx, tok.cy
    best_idx = grid_idx
    best_dist = _point_to_grid_dist_sq(cx, cy, target)
    for other_idx, other in enumerate(grids):
        if other_idx == grid_idx:
            continue
        if not _token_inside_grid(tok, other, margin=margin):
            continue
        dist = _point_to_grid_dist_sq(cx, cy, other)
        if dist < best_dist or (dist == best_dist and other_idx < best_idx):
            best_dist = dist
            best_idx = other_idx
    return best_idx == grid_idx


def _scale_detected_grid(
    grid: DetectedGrid, sx: float, sy: float, max_w: int, max_h: int
) -> DetectedGrid:
    """Scale a `DetectedGrid` into a higher/lower-resolution coordinate space."""
    return DetectedGrid(
        x1=max(0, min(max_w, round(grid.x1 * sx))),
        y1=max(0, min(max_h, round(grid.y1 * sy))),
        x2=max(0, min(max_w, round(grid.x2 * sx))),
        y2=max(0, min(max_h, round(grid.y2 * sy))),
        row_bounds=tuple(max(0, min(max_h, round(y * sy))) for y in grid.row_bounds),
        col_bounds=tuple(max(0, min(max_w, round(x * sx))) for x in grid.col_bounds),
        is_borderless=grid.is_borderless,
        horizontal_merges=grid.horizontal_merges,
    )


def _offset_detected_grid(grid: DetectedGrid, dx: int, dy: int) -> DetectedGrid:
    """Translate an ROI-local `DetectedGrid` into full-page pixel coordinates."""
    return DetectedGrid(
        x1=grid.x1 + dx,
        y1=grid.y1 + dy,
        x2=grid.x2 + dx,
        y2=grid.y2 + dy,
        row_bounds=tuple(y + dy for y in grid.row_bounds),
        col_bounds=tuple(x + dx for x in grid.col_bounds),
        is_borderless=grid.is_borderless,
        horizontal_merges=grid.horizontal_merges,
    )


def _get_page_gray(page: PageImage) -> np.ndarray:
    """Return a 2D uint8 grayscale array matching `(page.height, page.width)`."""
    page_gray = getattr(page, "gray", None)
    if (
        isinstance(page_gray, np.ndarray)
        and page_gray.ndim == 2
        and page_gray.shape == (page.height, page.width)
    ):
        return page_gray
    img = page.image
    if img.mode == "L":
        return np.asarray(img, dtype=np.uint8)
    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2GRAY)


def _page_to_rgb_array(page: PageImage) -> np.ndarray:
    """Convert `page.image` to a `(H, W, 3)` uint8 RGB numpy array without `ensure_full_rgb`."""
    img = page.image
    if img.mode == "RGB":
        return np.asarray(img, dtype=np.uint8)
    if img.mode == "L":
        return cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_GRAY2RGB)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _detect_bordered_tables_compat(
    page: PageImage, *, gray: np.ndarray | None = None
) -> list[DetectedGrid]:
    """Call `detect_bordered_tables`, preserving compatibility with 1-arg test mocks."""
    if gray is not None and _accepts_kwarg(detect_bordered_tables, "gray"):
        return detect_bordered_tables(page, gray=gray)
    return detect_bordered_tables(page)


def _looks_like_prose_sentence(text: str) -> bool:
    stripped = text.strip()
    return (
        len(stripped.split()) >= 6
        and stripped.endswith((".", "!", "?"))
        and _CAPTION_PREFIX_RE.match(stripped) is None
    )


def _extract_caption_text(
    cap: LayoutRegion,
    native_tokens: Sequence[OcrToken],
    *,
    rtl: bool,
) -> str | None:
    """Extract non-prose caption text inside `cap` from `native_tokens`, or `None`."""
    cap_toks = [
        tok
        for tok in native_tokens
        if (cap.x1 - 4.0) <= tok.cx <= (cap.x2 + 4.0)
        and (cap.y1 - 4.0) <= tok.cy <= (cap.y2 + 4.0)
        and tok.text.strip()
    ]
    if not cap_toks:
        return None
    cap_text = _join_cell_tokens(cap_toks, rtl=rtl)
    if not cap_text or _looks_like_prose_sentence(cap_text):
        return None
    return cap_text


def _attach_external_captions(
    tables: Sequence[ExtractedTable],
    captions: Sequence[LayoutRegion],
    native_tokens: Sequence[OcrToken],
    page_w: int,
    page_h: int,
    *,
    rtl: bool,
) -> None:
    """Attach nearby external `caption` text from native tokens when `tbl.title is None`."""
    if not tables or not captions or not native_tokens:
        return
    eligible_caps = [c for c in captions if c.score >= _CAPTION_MIN_SCORE]
    if not eligible_caps:
        return
    max_vgap = max(_CAPTION_MIN_GAP_PX, _CAPTION_GAP_HEIGHT_RATIO * float(page_h))

    table_candidates: list[
        tuple[
            ExtractedTable,
            list[tuple[float, float, int, LayoutRegion]],
            list[tuple[float, float, int, LayoutRegion]],
        ]
    ] = []
    for tbl in tables:
        if tbl.title is not None or tbl.bbox is None:
            continue
        if (
            strip_title_banner_rows(tbl.rows, list(tbl.horizontal_merges or ()), None)[2]
            is not None
        ):
            continue

        tx1, ty1, tx2, ty2 = tbl.bbox.to_pixels(page_w, page_h)
        tbl_w = max(1.0, float(tx2 - tx1))
        above: list[tuple[float, float, int, LayoutRegion]] = []
        below: list[tuple[float, float, int, LayoutRegion]] = []

        for cap_idx, cap in enumerate(eligible_caps):
            x_inter = max(0.0, min(float(tx2), cap.x2) - max(float(tx1), cap.x1))
            cap_w = max(1.0, cap.x2 - cap.x1)
            if (x_inter / min(cap_w, tbl_w)) < _CAPTION_MIN_X_OVERLAP:
                continue
            if cap.y1 < float(ty1) and -12.0 <= (float(ty1) - cap.y2) <= max_vgap:
                above.append((max(0.0, float(ty1) - cap.y2), -cap.score, cap_idx, cap))
            elif cap.y2 > float(ty2) and -12.0 <= (cap.y1 - float(ty2)) <= max_vgap:
                below.append((max(0.0, cap.y1 - float(ty2)), -cap.score, cap_idx, cap))

        above.sort(key=lambda item: (item[0], item[1], item[2]))
        below.sort(key=lambda item: (item[0], item[1], item[2]))
        if above or below:
            table_candidates.append((tbl, above, below))

    used_captions: set[int] = set()

    def _attach_first_unused(
        tbl: ExtractedTable,
        candidates: Sequence[tuple[float, float, int, LayoutRegion]],
    ) -> None:
        for _dist, _neg_sc, cap_idx, cap in candidates:
            if cap_idx in used_captions:
                continue
            cap_text = _extract_caption_text(cap, native_tokens, rtl=rtl)
            if cap_text is not None:
                tbl.title = cap_text
                used_captions.add(cap_idx)
                return

    # Pass 1: attach closest eligible `above` captions across all tables first so an upper
    # table cannot steal a lower table's `above` caption via its `below` window.
    for tbl, above, _below in table_candidates:
        _attach_first_unused(tbl, above)

    # Pass 2: attach `below` captions only for still-untitled tables from unused captions.
    for tbl, _above, below in table_candidates:
        if tbl.title is None:
            _attach_first_unused(tbl, below)


def _filter_effective_pictures(
    pictures: Sequence[LayoutRegion],
    page_w: int,
    page_h: int,
) -> tuple[LayoutRegion, ...]:
    """Drop catch-all full-page `picture` predictions covering >= 85% of the page canvas."""
    page_area = float(max(1, page_w * page_h))
    return tuple(
        pic
        for pic in pictures
        if ((max(0.0, pic.x2 - pic.x1) * max(0.0, pic.y2 - pic.y1)) / page_area)
        < _MAX_PICTURE_PAGE_AREA_RATIO
    )


def _region_overlap_ratio(a: LayoutRegion, b: LayoutRegion) -> float:
    """Return intersection area divided by the smaller region's area."""
    iw = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    area_a = max(1.0, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1.0, (b.x2 - b.x1) * (b.y2 - b.y1))
    return (iw * ih) / min(area_a, area_b)


def _build_padded_roi_region(
    reg: LayoutRegion,
    pad: int,
    page_w: int,
    page_h: int,
) -> tuple[int, int, int, int, LayoutRegion] | None:
    """Return clamped padded `(rx1, ry1, rx2, ry2, roi_region)` or `None` if empty."""
    rx1 = max(0, math.floor(reg.x1) - pad)
    ry1 = max(0, math.floor(reg.y1) - pad)
    rx2 = min(page_w, math.ceil(reg.x2) + pad)
    ry2 = min(page_h, math.ceil(reg.y2) + pad)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    return (
        rx1,
        ry1,
        rx2,
        ry2,
        LayoutRegion("roi", 1.0, float(rx1), float(ry1), float(rx2), float(ry2)),
    )


def _roi_has_native_population(
    roi_native_tokens: Sequence[OcrToken],
    matched_grids: Sequence[DetectedGrid],
) -> bool:
    """Return True when native tokens populate `matched_grids` (or an unbordered ROI)."""
    if matched_grids:
        return len(roi_native_tokens) >= 2 and all(
            _count_populated_grid_cells(g, roi_native_tokens) >= 2 for g in matched_grids
        )
    return len(roi_native_tokens) >= _LAYOUT_MIN_NATIVE_ROI_TOKENS


def _grid_to_region(grid: DetectedGrid) -> LayoutRegion:
    """Convert a `DetectedGrid` bounding box into a `LayoutRegion` for overlap checks."""
    return LayoutRegion("grid", 1.0, float(grid.x1), float(grid.y1), float(grid.x2), float(grid.y2))


def _mark_overlapping_grids_consumed(
    extracted_grid: DetectedGrid,
    vetoed_safe_grids: Sequence[DetectedGrid],
    consumed_grid_indices: set[int],
) -> None:
    """Mark any safe bordered grid significantly overlapped by `extracted_grid` as consumed."""
    ext_reg = _grid_to_region(extracted_grid)
    for g_idx, safe_grid in enumerate(vetoed_safe_grids):
        if g_idx in consumed_grid_indices:
            continue
        if (
            _region_overlap_ratio(_grid_to_region(safe_grid), ext_reg)
            >= _LAYOUT_GRID_MATCH_COVERAGE
        ):
            consumed_grid_indices.add(g_idx)


def _region_has_borderless_table_layout(
    gray: np.ndarray,
    region: LayoutRegion,
    *,
    min_cols: int = 3,
    require_compact_col: bool = False,
) -> bool:
    """Return True if `region` holds >= 3 rows aligned across >= `min_cols` disjoint bands."""
    h, w = gray.shape[:2]
    rx1, ry1 = max(0, int(region.x1)), max(0, int(region.y1))
    rx2, ry2 = min(w, int(region.x2)), min(h, int(region.y2))
    roi_w = rx2 - rx1
    roi_h = ry2 - ry1
    if roi_w < 200 or roi_h < 60:
        return False
    roi = gray[ry1:ry2, rx1:rx2]
    bw = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1))
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 45))
    bw = cv2.subtract(bw, cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_k))
    bw = cv2.subtract(bw, cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_k))
    dil_base = min(w, roi_w) if min_cols <= 2 else w
    dil_ratio = 0.022 if min_cols <= 2 else 0.025
    dil_w = max(10 if min_cols <= 2 else 12, int(round(dil_base * dil_ratio)))
    dil = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, 3)))
    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    min_cw = max(10, dil_w // 2)
    for i in range(1, n_labels):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 8 <= ch <= 80 and cw >= min_cw and area >= 40:
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            boxes.append((y, y + ch, x, x + cw))
    if len(boxes) < 3 * min_cols:
        return False
    boxes.sort(key=lambda b: (b[0] + b[1]) * 0.5)
    lines: list[list[tuple[int, int, int, int]]] = []
    for bx in boxes:
        cy = (bx[0] + bx[1]) * 0.5
        ch = bx[1] - bx[0]
        for ln in lines:
            lcy = sum((it[0] + it[1]) * 0.5 for it in ln) / len(ln)
            lh = sum((it[1] - it[0]) for it in ln) / len(ln)
            if abs(cy - lcy) <= max(6.0, 0.7 * max(ch, lh)):
                ln.append(bx)
                break
        else:
            lines.append([bx])

    multi_lines = [sorted(ln, key=lambda b: b[2]) for ln in lines if len(ln) >= min_cols]
    if len(multi_lines) < 3:
        return False

    # Project segment X-intervals across candidate rows into disjoint vertical column bands.
    all_segs = [(bx[2], bx[3], row_idx) for row_idx, ln in enumerate(multi_lines) for bx in ln]
    all_segs.sort(key=lambda item: (item[0], item[1]))
    gap_pad = max(6, int(round(roi_w * 0.005)))
    bands: list[list[Any]] = []
    for sx1, sx2, row_idx in all_segs:
        if bands and sx1 <= bands[-1][1] + gap_pad:
            bands[-1][1] = max(bands[-1][1], sx2)
            bands[-1][2].append((sx1, sx2, row_idx))
        else:
            bands.append([sx1, sx2, [(sx1, sx2, row_idx)]])
    if len(bands) < min_cols:
        return False

    # Keep only narrow bands with consistent left/right/center x-alignment across >= 3 rows.
    align_tol = max(18.0, 0.02 * float(roi_w))
    max_band_frac = 0.68 if min_cols <= 2 else 0.45
    aligned_bands: list[tuple[int, float, float]] = []
    row_band_hits: dict[int, set[int]] = {}
    for band_idx, (bx1, bx2, segs) in enumerate(bands):
        if (bx2 - bx1) > max_band_frac * float(roi_w):
            continue
        by_row: dict[int, tuple[int, int]] = {}
        for sx1, sx2, r_idx in segs:
            if r_idx in by_row:
                px1, px2 = by_row[r_idx]
                by_row[r_idx] = (min(px1, sx1), max(px2, sx2))
            else:
                by_row[r_idx] = (sx1, sx2)
        if len(by_row) < 3:
            continue
        x1s = [span[0] for span in by_row.values()]
        x2s = [span[1] for span in by_row.values()]
        cxs = [0.5 * (span[0] + span[1]) for span in by_row.values()]
        edge_spread = min(
            float(max(x1s) - min(x1s)),
            float(max(x2s) - min(x2s)),
            float(max(cxs) - min(cxs)),
        )
        if edge_spread > align_tol:
            continue
        aligned_bands.append((band_idx, float(bx1), float(bx2)))
        for r_idx in by_row:
            row_band_hits.setdefault(r_idx, set()).add(band_idx)

    if len(aligned_bands) < min_cols:
        return False
    if sum(1 for hits in row_band_hits.values() if len(hits) >= min_cols) < 3:
        return False

    if min_cols <= 2 and require_compact_col:
        aligned_bands.sort(key=lambda item: item[1])
        # Normalize column widths against ink content span (margin-invariant so wide page/desk
        # margins cannot make twin 45%/45% prose columns appear falsely compact).
        content_span = max(1.0, aligned_bands[-1][2] - aligned_bands[0][1])
        band_fracs = [(bx2 - bx1) / content_span for _, bx1, bx2 in aligned_bands]
        # Reject twin wide prose columns; require at least one compact value/numeric/code column
        # (<= 30% of content span) and a clear column gutter.
        if min(band_fracs) > 0.30:
            return False
        min_gutter = max(16.0, 0.03 * content_span)
        if not any(
            (aligned_bands[i + 1][1] - aligned_bands[i][2]) >= min_gutter
            for i in range(len(aligned_bands) - 1)
        ):
            return False

    return True


def _region_has_3col_borderless_layout(gray: np.ndarray, region: LayoutRegion) -> bool:
    """Return True if `region` holds >= 3 rows aligned across >= 3 disjoint column bands."""
    return _region_has_borderless_table_layout(gray, region, min_cols=3, require_compact_col=False)


def _find_promoted_borderless_rois(
    gray: np.ndarray,
    layout_res: PageLayoutResult,
    effective_pictures: Sequence[LayoutRegion],
) -> list[LayoutRegion]:
    """Find unruled >=3-column `text`/`list_item` regions missed by layout `table` class."""
    high_pics = [p for p in effective_pictures if p.score >= 0.55]
    promoted: list[LayoutRegion] = []
    for reg in layout_res.regions:
        if reg.label not in ("text", "list_item"):
            continue
        if any(_region_overlap_ratio(reg, tbl) >= 0.25 for tbl in layout_res.tables):
            continue
        if any(_region_overlap_ratio(reg, pic) >= 0.25 for pic in high_pics):
            continue
        if _region_has_3col_borderless_layout(gray, reg):
            promoted.append(reg)
    return promoted


_STRUCTURED_FALLBACK_LABELS: frozenset[str] = frozenset(
    {"document_index", "form", "key_value_region", "code"}
)


def _has_substantial_unlabeled_ink(
    gray: np.ndarray,
    regions: Sequence[LayoutRegion],
    *,
    min_unlabeled_fraction: float = 0.50,
    min_active_row_fraction: float = 0.08,
) -> bool:
    """Return True when most foreground ink on `gray` lies outside every detected layout box.

    Distinguishes genuine layout-blind pages (e.g. aged/yellowed scans where the detector only
    tagged header/footer and missed the table body) from short memos with mostly blank whitespace.
    """
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return False

    bin_inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 18
    )
    mx = max(1, int(0.03 * w))
    my = max(1, int(0.03 * h))
    # Zero the 4 outer border strips in-place (avoids extra full-page uint8 array allocations).
    bin_inv[:my, :] = 0
    bin_inv[h - my :, :] = 0
    bin_inv[:, :mx] = 0
    bin_inv[:, w - mx :] = 0

    total_ink = int(np.count_nonzero(bin_inv))
    if total_ink < max(400, int(0.001 * h * w)):
        return False

    pad = 12
    for reg in regions:
        x1 = max(0, int(reg.x1) - pad)
        y1 = max(0, int(reg.y1) - pad)
        x2 = min(w, int(reg.x2) + pad)
        y2 = min(h, int(reg.y2) + pad)
        bin_inv[y1:y2, x1:x2] = 0

    unlabeled_ink = int(np.count_nonzero(bin_inv))
    if (unlabeled_ink / float(total_ink)) < min_unlabeled_fraction:
        return False

    row_ink_counts = np.count_nonzero(bin_inv, axis=1)
    min_row_px = max(10, int(0.015 * w))
    active_rows = int(np.count_nonzero(row_ink_counts >= min_row_px))
    return (active_rows / float(h)) >= min_active_row_fraction


def _find_zero_table_fallback_rois(
    gray: np.ndarray,
    layout_res: PageLayoutResult,
    effective_pictures: Sequence[LayoutRegion],
    *,
    allow_picture_overlap: bool = False,
) -> list[LayoutRegion]:
    """Find 2+ column borderless candidate ROIs when primary layout found 0 `table` regions.

    Covers common mobile/web JPEG & scan blind spots:
    1. `document_index`, `form`, `key_value_region`, and monospaced `code` receipt/table blocks.
    2. Compact 2-column tables (receipts, invoices, price lists) emitted as `text`/`list_item`.
    3. Horizontally paired `text`/`list_item` columns (when layout splits col 1 & col 2).
    4. Vertically stacked horizontal row/card `text`/`list_item` boxes (tight receipt rows first,
       then wide-spaced mobile app cards).
    """
    h, w = gray.shape[:2]
    page_area = float(max(1, h * w))
    pic_thresh = 0.78 if allow_picture_overlap else 0.55
    high_pics = [p for p in effective_pictures if p.score >= pic_thresh]
    tall_text_count = sum(
        1 for r in layout_res.regions if r.label == "text" and (r.y2 - r.y1) >= 0.08 * float(h)
    )

    promoted: list[LayoutRegion] = []

    def _overlaps_any(cand: LayoutRegion, others: Sequence[LayoutRegion], thresh: float) -> bool:
        return any(_region_overlap_ratio(cand, other) >= thresh for other in others)

    # Pass 1: single structured or compact-2-col text/list regions.
    text_candidates: list[LayoutRegion] = []
    for reg in layout_res.regions:
        if reg.label not in _STRUCTURED_FALLBACK_LABELS and reg.label not in ("text", "list_item"):
            continue
        if _overlaps_any(reg, layout_res.tables, 0.25):
            continue
        if _overlaps_any(reg, high_pics, 0.25):
            continue
        if reg.label in ("text", "list_item"):
            text_candidates.append(reg)
        require_compact = reg.label not in _STRUCTURED_FALLBACK_LABELS
        reg_area = max(0.0, reg.x2 - reg.x1) * max(0.0, reg.y2 - reg.y1)
        # Monospaced thermal receipts are frequently labeled `code` by layout models and can have
        # faint ink that breaks adaptive-threshold CCs; promote large `code` blocks on zero-prose
        # pages directly so DBNet+Rec + borderless gutter validation decides cleanly.
        is_large_receipt_code = (
            reg.label == "code" and tall_text_count == 0 and reg_area >= 0.15 * page_area
        )
        if (
            is_large_receipt_code
            or _region_has_borderless_table_layout(
                gray, reg, min_cols=2, require_compact_col=require_compact
            )
        ) and not _overlaps_any(reg, promoted, 0.50):
            promoted.append(reg)

    # Pass 2: horizontally paired text/list boxes (layout split left & right columns).
    unclaimed = [r for r in text_candidates if not _overlaps_any(r, promoted, 0.35)]
    if len(unclaimed) >= 2:
        by_x = sorted(unclaimed, key=lambda r: (r.x1, r.y1))
        min_pair_gap = max(12.0, 0.015 * float(w))
        used_pair_idx: set[int] = set()
        for i, left in enumerate(by_x):
            if i in used_pair_idx:
                continue
            lh = max(1.0, left.y2 - left.y1)
            for j in range(i + 1, len(by_x)):
                if j in used_pair_idx:
                    continue
                right = by_x[j]
                if right.x1 - left.x2 < min_pair_gap:
                    continue
                rh = max(1.0, right.y2 - right.y1)
                v_overlap = max(0.0, min(left.y2, right.y2) - max(left.y1, right.y1))
                if v_overlap < 0.50 * min(lh, rh):
                    continue
                union_reg = LayoutRegion(
                    label="text",
                    score=min(left.score, right.score),
                    x1=min(left.x1, right.x1),
                    y1=min(left.y1, right.y1),
                    x2=max(left.x2, right.x2),
                    y2=max(left.y2, right.y2),
                )
                if _overlaps_any(union_reg, high_pics, 0.35) or _overlaps_any(
                    union_reg, promoted, 0.50
                ):
                    continue
                if _region_has_borderless_table_layout(
                    gray, union_reg, min_cols=2, require_compact_col=True
                ):
                    promoted.append(union_reg)
                    used_pair_idx.add(i)
                    used_pair_idx.add(j)
                    break

    # Pass 3: vertically stacked short row/card text boxes.
    # Run tight row spacing first (isolates receipt/invoice item rows from header lines above a
    # blank gap), then wide card spacing on remaining boxes (mobile app expense cards).
    row_like = [
        r
        for r in text_candidates
        if not _overlaps_any(r, promoted, 0.35)
        and (r.y2 - r.y1) <= 0.12 * float(h)
        and (r.x2 - r.x1) >= 0.25 * float(w)
    ]
    if len(row_like) >= 3:
        row_like.sort(key=lambda r: (r.y1, r.x1))
        med_bh = float(np.median([max(1.0, r.y2 - r.y1) for r in row_like]))
        tight_v_gap = max(1.0 * med_bh, 0.03 * float(h))
        wide_v_gap = max(140.0, 4.0 * med_bh, 0.08 * float(h))

        def _promote_row_stacks(boxes: Sequence[LayoutRegion], v_gap_limit: float) -> None:
            stacks: list[list[LayoutRegion]] = []
            for box in boxes:
                bw = max(1.0, box.x2 - box.x1)
                placed = False
                for stack in stacks:
                    prev = stack[-1]
                    pw = max(1.0, prev.x2 - prev.x1)
                    h_ov = max(0.0, min(prev.x2, box.x2) - max(prev.x1, box.x1))
                    v_gap = box.y1 - prev.y2
                    if h_ov >= 0.50 * min(pw, bw) and -0.5 * med_bh <= v_gap <= v_gap_limit:
                        stack.append(box)
                        placed = True
                        break
                if not placed:
                    stacks.append([box])
            for stack in stacks:
                if len(stack) < 3:
                    continue
                stack_reg = LayoutRegion(
                    label="text",
                    score=float(np.mean([r.score for r in stack])),
                    x1=min(r.x1 for r in stack),
                    y1=min(r.y1 for r in stack),
                    x2=max(r.x2 for r in stack),
                    y2=max(r.y2 for r in stack),
                )
                if _overlaps_any(stack_reg, high_pics, 0.35) or _overlaps_any(
                    stack_reg, promoted, 0.50
                ):
                    continue
                if _region_has_borderless_table_layout(
                    gray, stack_reg, min_cols=2, require_compact_col=True
                ):
                    promoted.append(stack_reg)

        _promote_row_stacks(row_like, tight_v_gap)
        remaining_rows = [r for r in row_like if not _overlaps_any(r, promoted, 0.35)]
        if len(remaining_rows) >= 3 and wide_v_gap > tight_v_gap:
            _promote_row_stacks(remaining_rows, wide_v_gap)

    promoted.sort(key=lambda r: (r.y1, r.x1))
    return promoted


def _deskew_only_page(page: PageImage) -> PageImage:
    """Deskew `page` once after 90/180/270 rotation when `post_skew != 0.0`."""
    deskewed_img, post_skew = deskew_image(page.image)
    if post_skew == 0.0:
        return page
    return PageImage(
        page_number=page.page_number,
        image_index=page.image_index,
        image=deskewed_img,
        width=deskewed_img.width,
        height=deskewed_img.height,
        source_mode=page.source_mode,
        skew_angle=post_skew,
        rotation_angle=page.rotation_angle,
        native_tokens=None,
        has_native_text=False,
        has_raster_scan=page.has_raster_scan,
        gray=None,
        render_dpi=page.render_dpi,
        ensure_full_rgb=None,
    )


class OpenCVBackend:
    """Native OpenCV multi-table grid detector paired with native PDF text & RapidOCR."""

    name = "opencv"

    def __init__(self, *, ort_intra_threads: int | None = None) -> None:
        self._ocr: Any = None
        self._ocr_key: tuple[Any, ...] | None = None
        self._shared_models = _SharedOcrModelCache()
        self._ort_intra_threads = ort_intra_threads
        self._lock = threading.RLock()
        self._pool_lock = threading.Lock()
        self._pool_idle: list[OpenCVBackend] = []
        self._tls = threading.local()

    @contextlib.contextmanager
    def _capture_rotated_page(self) -> Iterator[list[PageImage]]:
        """Thread-local per-call capture for auto-rotated `PageImage` without leaking bitmaps."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        holder: list[PageImage] = []
        prev = getattr(tls, "rotated_page_out", None)
        tls.rotated_page_out = holder
        try:
            yield holder
        finally:
            tls.rotated_page_out = prev

    def _record_rotated_page(self, rotated_page: PageImage) -> None:
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        holder: list[PageImage] | None = getattr(tls, "rotated_page_out", None)
        if holder is not None:
            holder.clear()
            if rotated_page.rotation_angle in (90, 180, 270):
                holder.append(rotated_page)

    @contextlib.contextmanager
    def _capture_processed_page(self) -> Iterator[list[PageImage]]:
        """Thread-local per-call capture for final preprocessed/upright `PageImage`."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        holder: list[PageImage] = []
        prev = getattr(tls, "processed_page_out", None)
        tls.processed_page_out = holder
        try:
            yield holder
        finally:
            tls.processed_page_out = prev

    def _record_processed_page(self, processed_page: PageImage) -> None:
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        holder: list[PageImage] | None = getattr(tls, "processed_page_out", None)
        if holder is not None:
            holder.clear()
            holder.append(processed_page)

    @contextlib.contextmanager
    def _extraction_options(
        self,
        *,
        preprocess: bool = False,
        layout_pages_out: list[int] | None = None,
        layout_label_counts_out: dict[str, int] | None = None,
        ocr_invoked_pages_out: list[int] | None = None,
        diagnostics_out: dict[str, int] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> Iterator[None]:
        """Thread-local per-call options for deferred preprocessing, diagnostics, and cancel."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        prev_preprocess = getattr(tls, "defer_preprocess", False)
        prev_layout_out = getattr(tls, "layout_pages_out", None)
        prev_label_counts_out = getattr(tls, "layout_label_counts_out", None)
        prev_ocr_invoked_out = getattr(tls, "ocr_invoked_pages_out", None)
        prev_diagnostics_out = getattr(tls, "diagnostics_out", None)
        prev_page_labels = getattr(tls, "page_layout_labels", None)
        prev_page_ocr_invoked = getattr(tls, "page_ocr_invoked", None)
        prev_page_diag = getattr(tls, "page_diagnostics", None)
        prev_page_ocr_orient = getattr(tls, "page_ocr_orient", None)
        prev_cancel_check = getattr(tls, "cancel_check", None)
        tls.defer_preprocess = preprocess
        tls.layout_pages_out = layout_pages_out
        tls.layout_label_counts_out = layout_label_counts_out
        tls.ocr_invoked_pages_out = ocr_invoked_pages_out
        tls.diagnostics_out = diagnostics_out
        tls.page_layout_labels = None
        tls.page_ocr_invoked = None
        tls.page_diagnostics = None
        tls.page_ocr_orient = None
        tls.cancel_check = cancel_check
        try:
            yield
        finally:
            tls.defer_preprocess = prev_preprocess
            tls.layout_pages_out = prev_layout_out
            tls.layout_label_counts_out = prev_label_counts_out
            tls.ocr_invoked_pages_out = prev_ocr_invoked_out
            tls.diagnostics_out = prev_diagnostics_out
            tls.page_layout_labels = prev_page_labels
            tls.page_ocr_invoked = prev_page_ocr_invoked
            tls.page_diagnostics = prev_page_diag
            tls.page_ocr_orient = prev_page_ocr_orient
            tls.cancel_check = prev_cancel_check

    def _record_page_layout_labels(self, layout_res: PageLayoutResult) -> None:
        """Record the latest layout label histogram for the current page."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        holder: dict[str, int] | None = getattr(tls, "page_layout_labels", None)
        if holder is None:
            return
        holder.clear()
        for reg in layout_res.regions:
            holder[reg.label] = holder.get(reg.label, 0) + 1

    def _record_ocr_invoked(self) -> None:
        """Mark that OCR actually ran on the current page."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        holder: list[bool] | None = getattr(tls, "page_ocr_invoked", None)
        if holder is not None:
            holder[0] = True

    def _record_page_diag_delta(self, key: str, delta: int) -> None:
        """Accumulate a zero-PII integer counter on the current page."""
        if delta <= 0:
            return
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        holder: dict[str, int] | None = getattr(tls, "page_diagnostics", None)
        if holder is not None:
            holder[key] = holder.get(key, 0) + delta

    def _record_zero_table_fallback(self) -> None:
        """Mark that the zero-table borderless fallback ran OCR on the current page."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        holder: dict[str, int] | None = getattr(tls, "page_diagnostics", None)
        if holder is not None:
            holder["zero_table_fallback_pages"] = 1

    def _record_ocr_token_orientations(self, tokens: Sequence[OcrToken]) -> None:
        """Record horizontal vs. vertical OCR token bounding-box orientations for the page."""
        if not tokens:
            return
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        orient: _OcrOrientationStats | None = getattr(tls, "page_ocr_orient", None)
        if orient is not None:
            orient.record(tokens)

    def _ocr_tokens_predominantly_vertical(self) -> bool:
        """Return True if OCR tokens recorded on the current page are predominantly vertical."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return False
        orient: _OcrOrientationStats | None = getattr(tls, "page_ocr_orient", None)
        return bool(orient is not None and orient.predominantly_vertical())

    def _snapshot_page_diagnostics(
        self,
    ) -> tuple[dict[str, int], bool, dict[str, int], _OcrOrientationStats]:
        """Capture current page diagnostic state before probing an alternate orientation."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return {}, False, {}, _OcrOrientationStats()
        labels: dict[str, int] | None = getattr(tls, "page_layout_labels", None)
        ocr_flag: list[bool] | None = getattr(tls, "page_ocr_invoked", None)
        diag: dict[str, int] | None = getattr(tls, "page_diagnostics", None)
        orient: _OcrOrientationStats | None = getattr(tls, "page_ocr_orient", None)
        return (
            dict(labels) if labels is not None else {},
            bool(ocr_flag[0]) if ocr_flag is not None else False,
            dict(diag) if diag is not None else {},
            orient.copy() if orient is not None else _OcrOrientationStats(),
        )

    def _restore_page_diagnostics(
        self,
        snapshot: tuple[dict[str, int], bool, dict[str, int], _OcrOrientationStats],
    ) -> None:
        """Restore previously captured page diagnostics when discarding an alternate probe."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            return
        snap_labels, snap_ocr, snap_diag, snap_orient = snapshot
        labels: dict[str, int] | None = getattr(tls, "page_layout_labels", None)
        if labels is not None:
            labels.clear()
            labels.update(snap_labels)
        ocr_flag: list[bool] | None = getattr(tls, "page_ocr_invoked", None)
        if ocr_flag is not None:
            ocr_flag[0] = snap_ocr
        diag: dict[str, int] | None = getattr(tls, "page_diagnostics", None)
        if diag is not None:
            diag.clear()
            diag.update(snap_diag)
        orient: _OcrOrientationStats | None = getattr(tls, "page_ocr_orient", None)
        if orient is not None:
            orient.restore(snap_orient)

    def _reset_page_diagnostics(self) -> None:
        """Clear per-page diagnostic counters before evaluating a fresh orientation candidate."""
        self._restore_page_diagnostics(({}, False, {}, _OcrOrientationStats()))

    def _detect_page_layout(
        self,
        detector: Any,
        work_page: PageImage,
        config: ExtractionConfig,
        layout_used: list[bool],
    ) -> PageLayoutResult:
        """Run layout detector on `work_page`, setting `layout_used` and label diagnostics."""
        res: PageLayoutResult = detector.detect(
            _page_to_rgb_array(work_page),
            score_threshold=config.layout_score_threshold,
        )
        layout_used[0] = True
        self._record_page_layout_labels(res)
        return res

    def _get_cancel_check(self) -> Callable[[], None] | None:
        tls = getattr(self, "_tls", None)
        if tls is None:
            return None
        cb: Callable[[], None] | None = getattr(tls, "cancel_check", None)
        return cb

    def _check_cancelled(self) -> None:
        cb = self._get_cancel_check()
        if cb is not None:
            cb()

    def _has_custom_get_ocr(self) -> bool:
        return (
            "_get_ocr" in self.__dict__
            or getattr(type(self), "_get_ocr", None) is not _DEFAULT_GET_OCR
        )

    def _has_custom_get_rec_ocr(self) -> bool:
        return (
            "_get_rec_ocr" in self.__dict__
            or getattr(type(self), "_get_rec_ocr", None) is not _DEFAULT_GET_REC_OCR
        )

    def _has_custom_ocr_hooks(self) -> bool:
        return (
            self._has_custom_get_ocr()
            or "_run_page_ocr" in self.__dict__
            or getattr(type(self), "_run_page_ocr", None) is not _DEFAULT_RUN_PAGE_OCR
            or "_run_selective_page_ocr" in self.__dict__
            or getattr(type(self), "_run_selective_page_ocr", None)
            is not _DEFAULT_RUN_SELECTIVE_PAGE_OCR
        )

    def _get_orientation_classifier(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
    ) -> OrientationClassifier:
        """Return shared `OrientationClassifier` instance (monkeypatchable test hook)."""
        return get_shared_orientation_classifier(
            lang_dir=config.lang_dir,
            override_path=config.ori_model_path,
            intra_threads=(
                min(4, eff)
                if (eff := self._effective_ort_threads(accelerator)) is not None
                else None
            ),
        )

    def _get_layout_detector(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
    ) -> LayoutDetector:
        """Return shared `LayoutDetector` instance (monkeypatchable test hook)."""
        return get_shared_layout_detector(
            accelerator,
            lang_dir=config.lang_dir,
            override_path=config.layout_model_path,
            intra_threads=self._effective_ort_threads(accelerator),
        )

    def _effective_ort_threads(self, accelerator: ResolvedAccelerator) -> int | None:
        return (
            self._ort_intra_threads
            if self._ort_intra_threads is not None
            else (_compute_ort_intra_threads(1) if accelerator.resolved_device == "cpu" else None)
        )

    def _effective_rec_ort_threads(self, accelerator: ResolvedAccelerator) -> int | None:
        eff = self._effective_ort_threads(accelerator)
        if eff is None:
            return None
        return max(1, min(_MAX_REC_ORT_THREADS, eff))

    def _get_det_ocr(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
    ) -> Any:
        """Return a shared Det-only RapidOCR session (language-agnostic, decoupled from Rec)."""
        eff_threads = self._effective_ort_threads(accelerator)
        max_side_len = _compute_max_side_len(config.dpi)
        det_key = (
            str(resolved.det_model_path or ""),
            str(resolved.model_root_dir or ""),
            max_side_len,
            accelerator.resolved_device,
            accelerator.gpu_id,
            accelerator.onnx_primary_provider,
            accelerator.torch_device,
            eff_threads,
        )
        cached = self._shared_models.get_det(det_key)
        if cached is not None:
            return cached

        from rapidocr import RapidOCR

        params = build_rapidocr_params(
            config,
            accelerator,
            resolved=resolved,
            ort_intra_threads=eff_threads,
            det_only=True,
        )
        with _RAPIDOCR_INIT_LOCK, _rocm_ort_provider_patch(accelerator):
            cached = self._shared_models.get_det(det_key)
            if cached is not None:
                return cached
            det_ocr = RapidOCR(params=params)
            _eager_load_rapidocr_sessions(det_ocr)
            return self._shared_models.put_det(det_key, det_ocr)

    def _build_rec_cache_key(
        self,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        *,
        model_path: Path | None,
        keys_path: Path | None,
        rec_threads: int | None,
    ) -> tuple[Any, ...]:
        from rapidocr import LangRec

        is_rtl_postproc = resolved.lang_rec == LangRec.ARABIC
        rec_shape = (
            resolved.rec_img_shape
            if resolved.rec_img_shape is not None
            else (
                None
                if resolved.rec_pad_mode == "white"
                else ((3, 48, 320) if resolved.lang_rec == LangRec.TH else _DEFAULT_REC_IMG_SHAPE)
            )
        )
        # When loading a concrete ONNX model file (not Torch GPU weight routing by `lang_rec`),
        # RapidOCR's `TextRecognizer` reads the charset from ONNX metadata / `keys_path` and only
        # branches on `is_rtl_postproc` + `rec_img_shape`. Normalizing `lang_rec`/`ocr_version`/
        # `model_type` lets `en`, `ja`, `zh`, and `zh_tw` share one `PP-OCRv6_rec_small.onnx`.
        use_onnx_model_path = model_path is not None and (
            not _wants_torch_gpu(accelerator) or model_path.suffix.lower() == ".onnx"
        )
        key_lang_rec = "" if use_onnx_model_path else str(resolved.lang_rec)
        key_ocr_version = "" if use_onnx_model_path else str(resolved.ocr_version or "")
        key_model_type = "" if use_onnx_model_path else str(resolved.model_type or "")
        return (
            str(model_path or ""),
            str(keys_path or ""),
            key_lang_rec,
            key_ocr_version,
            key_model_type,
            is_rtl_postproc,
            resolved.rec_pad_mode,
            rec_shape,
            str(resolved.external_model_code or ""),
            accelerator.resolved_device,
            accelerator.gpu_id,
            accelerator.onnx_primary_provider,
            accelerator.torch_device,
            rec_threads,
            str(resolved.model_root_dir or ""),
        )

    def _get_rec_ocr(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        *,
        allow_download: bool = True,
    ) -> Any:
        """Return a cached Rec-only session (`RapidOCR` or `_WhitePaddedCtcRecognizer`)."""
        rec_threads = self._effective_rec_ort_threads(accelerator)
        if resolved.rec_pad_mode == "white":
            model_path = resolved.model_path
            keys_path = resolved.keys_path
            if (
                model_path is None
                or keys_path is None
                or not model_path.is_file()
                or not keys_path.is_file()
            ):
                if not allow_download or _is_offline_mode() or resolved.external_model_code is None:
                    return None
                model_path, keys_path = ensure_external_builtin_model(
                    resolved.external_model_code, lang_dir=config.lang_dir
                )
            rec_key = self._build_rec_cache_key(
                accelerator,
                resolved,
                model_path=model_path,
                keys_path=keys_path,
                rec_threads=rec_threads,
            )
            cached = self._shared_models.get_rec(rec_key)
            if cached is not None:
                return cached
            with _RAPIDOCR_INIT_LOCK:
                cached = self._shared_models.get_rec(rec_key)
                if cached is not None:
                    return cached
                rec = _WhitePaddedCtcRecognizer(
                    model_path,
                    keys_path,
                    accelerator=accelerator,
                    ort_intra_threads=rec_threads,
                )
                return self._shared_models.put_rec(rec_key, rec)

        rec_key = self._build_rec_cache_key(
            accelerator,
            resolved,
            model_path=resolved.model_path,
            keys_path=resolved.keys_path,
            rec_threads=rec_threads,
        )
        cached = self._shared_models.get_rec(rec_key)
        if cached is not None:
            return cached

        if (not allow_download or _is_offline_mode()) and not _has_local_rec_model(
            resolved, accelerator
        ):
            return None

        _ensure_rtl_support(resolved)

        from rapidocr import RapidOCR

        params = build_rapidocr_params(
            config,
            accelerator,
            resolved=resolved,
            ort_intra_threads=rec_threads,
            rec_only=True,
        )
        with _RAPIDOCR_INIT_LOCK, _rocm_ort_provider_patch(accelerator):
            cached = self._shared_models.get_rec(rec_key)
            if cached is not None:
                return cached
            rec_ocr = RapidOCR(params=params)
            _eager_load_rapidocr_sessions(rec_ocr)
            _install_fast_ctc_decode(rec_ocr)
            return self._shared_models.put_rec(rec_key, rec_ocr)

    def _get_white_padded_rec(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
    ) -> _WhitePaddedCtcRecognizer:
        rec = self._get_rec_ocr(config, accelerator, resolved, allow_download=True)
        if not isinstance(rec, _WhitePaddedCtcRecognizer):
            if _is_offline_mode():
                raise RuntimeError(
                    f"OCR model for {resolved.external_model_code or config.ocr_lang!r} is not "
                    "cached locally and PDF2CSV_OFFLINE is enabled."
                )
            raise ValueError("White-padded CTC recognition requires both model_path and keys_path.")
        return rec

    def _get_ocr(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
    ) -> Any:
        eff_threads = self._effective_ort_threads(accelerator)
        max_side_len = _compute_max_side_len(config.dpi)
        is_custom_rec_pack = bool(
            resolved.pack is not None and resolved.pack.model_path is not None
        )
        lang_key = resolved.pack.code if resolved.pack is not None else str(resolved.lang_rec)
        cache_key = (
            lang_key,
            str(config.lang_dir or ""),
            str(resolved.model_root_dir or ""),
            str(resolved.lang_rec),
            str(resolved.ocr_version or ""),
            str(resolved.model_type or ""),
            is_custom_rec_pack,
            resolved.rec_pad_mode,
            str(resolved.external_model_code or ""),
            str(resolved.model_path or ""),
            str(resolved.keys_path or ""),
            str(resolved.det_model_path or ""),
            resolved.rec_img_shape,
            config.min_confidence,
            max_side_len,
            accelerator.resolved_device,
            accelerator.gpu_id,
            accelerator.onnx_primary_provider,
            accelerator.torch_device,
            eff_threads,
        )
        with self._lock:
            if self._ocr is not None and self._ocr_key == cache_key:
                return self._ocr

            _ensure_rtl_support(resolved)

            from rapidocr import RapidOCR

            params = build_rapidocr_params(
                config,
                accelerator,
                resolved=resolved,
                ort_intra_threads=eff_threads,
            )
            # Serialize model downloads & eager session loads globally so concurrent worker
            # threads on a cold cache can never corrupt RapidOCR's DownloadFile target path.
            with _RAPIDOCR_INIT_LOCK, _rocm_ort_provider_patch(accelerator):
                ocr = RapidOCR(params=params)
                _eager_load_rapidocr_sessions(ocr)
                _install_fast_ctc_decode(ocr)
            self._ocr = ocr
            self._ocr_key = cache_key
            return self._ocr

    def _recognize_crops_with_lang(
        self,
        crops: Sequence[np.ndarray],
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        *,
        det_ocr: Any | None = None,
        rec_ocr: Any | None = None,
    ) -> tuple[list[str], list[float]]:
        """Recognize cropped BGR text boxes using either white-padded CTC or RapidOCR."""
        if not crops:
            return [], []
        self._check_cancelled()
        cancel_cb = self._get_cancel_check()
        if resolved.rec_pad_mode == "white":
            candidate_white = rec_ocr if rec_ocr is not None else det_ocr
            rec = (
                candidate_white
                if isinstance(candidate_white, _WhitePaddedCtcRecognizer)
                else self._get_white_padded_rec(config, accelerator, resolved)
            )
            return rec.recognize_crops(crops, cancel_check=cancel_cb)

        from rapidocr.main import RapidOCRError

        if rec_ocr is not None:
            ocr = rec_ocr
        elif det_ocr is not None:
            ocr = det_ocr
        elif self._has_custom_get_ocr():
            ocr = self._get_ocr(config, accelerator, resolved)
        else:
            ocr = self._get_rec_ocr(config, accelerator, resolved)
        if ocr is None:
            raise RuntimeError(
                f"OCR recognition model for {resolved.lang_rec} is not cached locally "
                "and PDF2CSV_OFFLINE is enabled."
            )
        try:
            if (
                det_ocr is None
                and not self._has_custom_get_ocr()
                and not self._has_custom_get_rec_ocr()
                and hasattr(ocr, "text_rec")
                and len(crops) > 1
            ):
                indexed = sorted(
                    enumerate(crops),
                    key=lambda it: (
                        (it[1].shape[1] / max(1.0, float(it[1].shape[0])))
                        if it[1].ndim >= 2 and it[1].shape[0] > 0
                        else 1.0
                    ),
                )
                groups: list[list[tuple[int, np.ndarray]]] = []
                cur: list[tuple[int, np.ndarray]] = []
                cur_min = 0.0
                for idx, crop in indexed:
                    ratio = (
                        (crop.shape[1] / max(1.0, float(crop.shape[0])))
                        if crop.ndim >= 2 and crop.shape[0] > 0
                        else 1.0
                    )
                    if cur and (
                        ratio > cur_min * _RAPIDOCR_MAX_WH_RATIO_JUMP
                        or (cancel_cb is not None and len(cur) >= 48)
                    ):
                        groups.append(cur)
                        cur = [(idx, crop)]
                        cur_min = ratio
                    else:
                        if not cur:
                            cur_min = ratio
                        cur.append((idx, crop))
                if cur:
                    groups.append(cur)
                if len(groups) > 1:
                    all_txts = [""] * len(crops)
                    all_scores = [0.0] * len(crops)
                    for grp in groups:
                        self._check_cancelled()
                        grp_res = ocr.recognize_txt([c for _, c in grp])
                        grp_txts = [str(t) for t in (getattr(grp_res, "txts", None) or ())]
                        grp_scores = [float(s) for s in (getattr(grp_res, "scores", None) or ())]
                        for (idx, _c), t, s in zip(grp, grp_txts, grp_scores, strict=False):
                            all_txts[idx] = t
                            all_scores[idx] = s
                    return all_txts, all_scores
            rec_res = ocr.recognize_txt(list(crops))
        except RapidOCRError:
            return [], []
        except ModuleNotFoundError as exc:
            if "bidi" in str(exc).lower():
                raise ModuleNotFoundError(
                    "RTL OCR requires the optional dependency 'python-bidi'. "
                    "Install it with: pip install 'pdf-to-csv-table-extractor[rtl]'"
                ) from exc
            raise
        txts = [str(t) for t in (getattr(rec_res, "txts", None) or ())]
        scores = [float(s) for s in (getattr(rec_res, "scores", None) or ())]
        return txts, scores

    def _probe_candidate_rec(
        self,
        probe_crops: Sequence[np.ndarray],
        cand_code: str,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
    ) -> tuple[float, int, ResolvedRapidOCRLanguage, str, list[str], list[float], Any, list[int]]:
        """Run lightweight Rec-only inference on `probe_crops` for one installed script."""
        cand_cfg = resolve_rapidocr_config(cand_code, lang_dir=config.lang_dir)
        loaded_rec: Any = None
        if cand_cfg.rec_pad_mode == "white":
            rec = self._get_rec_ocr(config, accelerator, cand_cfg, allow_download=False)
            if not isinstance(rec, _WhitePaddedCtcRecognizer):
                return 0.0, 0, cand_cfg, "", [], [], None, []
            loaded_rec = rec
            txts, scores = rec.recognize_crops(probe_crops, cancel_check=self._get_cancel_check())
        else:
            from rapidocr.main import RapidOCRError

            try:
                rec_ocr = self._get_rec_ocr(config, accelerator, cand_cfg, allow_download=False)
            except ModuleNotFoundError:
                return 0.0, 0, cand_cfg, "", [], [], None, []
            if rec_ocr is None:
                return 0.0, 0, cand_cfg, "", [], [], None, []
            loaded_rec = rec_ocr
            try:
                rec_res = rec_ocr.recognize_txt(list(probe_crops))
            except (RapidOCRError, ModuleNotFoundError):
                return 0.0, 0, cand_cfg, "", [], [], None, []
            txts = [str(t) for t in (getattr(rec_res, "txts", None) or ())]
            scores = [float(s) for s in (getattr(rec_res, "scores", None) or ())]

        if not txts or not scores:
            return 0.0, 0, cand_cfg, "", [], [], None, []

        native_chars = sum(count_script_chars(t, cand_code) for t in txts)
        total_alpha = sum(sum(ch.isalpha() for ch in t) for t in txts)
        if native_chars < _AUTO_MIN_NATIVE_CHARS or total_alpha <= 0:
            return 0.0, native_chars, cand_cfg, "", [], [], None, []
        if (native_chars / float(total_alpha)) < _AUTO_MIN_NATIVE_RATIO:
            return 0.0, native_chars, cand_cfg, "", [], [], None, []

        native_scores: list[float] = []
        native_indices: list[int] = []
        for idx, (t, sc) in enumerate(zip(txts, scores, strict=True)):
            if math.isfinite(float(sc)) and count_script_chars(t, cand_code) >= 2:
                native_scores.append(float(sc))
                native_indices.append(idx)
        min_native_crops = 2 if len(probe_crops) >= 4 else 1
        if len(native_scores) < min_native_crops:
            return 0.0, native_chars, cand_cfg, "", [], [], None, []

        return (
            statistics.median(native_scores),
            native_chars,
            cand_cfg,
            " ".join(txts),
            txts,
            scores,
            loaded_rec,
            native_indices,
        )

    def _auto_detect_and_recognize(
        self,
        crops: Sequence[np.ndarray],
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        default_resolved: ResolvedRapidOCRLanguage,
        default_ocr: Any,
        auto_state: AutoLangState,
        *,
        native_text_hint: str = "",
        header_crop_indices: Sequence[int] = (),
        orientation_probe: dict[str, Any] | None = None,
        orientation_180_crops: tuple[Sequence[np.ndarray], Sequence[np.ndarray]] | None = None,
    ) -> tuple[list[str], list[float]]:
        """Detect OCR script once on the first text-bearing OCR page and recognize all crops.

        Prioritizes header-row crops first so 80%-numeric tables still expose native headers, and
        reuses already-recognized probe crops + the winning Rec session in Stage 2 so EN/Latin/ZH/JA
        incurs 0 ms extra recognition overhead and non-v6 avoids duplicate session loading.
        """
        probe_engine: Literal["onnx", "torch"] = (
            "torch" if _wants_torch_gpu(accelerator) else "onnx"
        )
        core_cands, extra_cands = list_installed_auto_probe_candidates(
            lang_dir=config.lang_dir, hint=config.ocr_lang_hint, engine=probe_engine
        )
        installed_set = set(core_cands) | set(extra_cands)

        # Signal 0 (0 ms): Embedded PDF Unicode text on hybrid pages reveals dominant non-v6
        # script directly. Require a dominant alpha ratio before hard-locking so English/Latin/CJK
        # pages containing a few Greek SI symbols or a stray foreign name never poison the lock;
        # low-ratio hits are kept only as a candidate-ordering hint if Case C runs.
        native_priority_script: str | None = None
        if native_text_hint:
            cleaned_native_hint = native_text_hint.replace("\ufeff", "")
            hinted_script = detect_non_v6_script_from_text(cleaned_native_hint)
            if hinted_script is not None and hinted_script in installed_set:
                native_chars = count_script_chars(cleaned_native_hint, hinted_script)
                total_alpha = sum(ch.isalpha() for ch in cleaned_native_hint)
                if (
                    native_chars >= _AUTO_MIN_NATIVE_CHARS
                    and total_alpha > 0
                    and (native_chars / float(total_alpha)) >= _AUTO_MIN_NATIVE_RATIO
                ):
                    win_cfg = resolve_rapidocr_config(hinted_script, lang_dir=config.lang_dir)
                    auto_state.resolved = win_cfg
                    auto_state.detected_code = canonical_detected_lang_code(
                        hinted_script,
                        hint=config.ocr_lang_hint,
                        sample_text=cleaned_native_hint,
                        lang_dir=config.lang_dir,
                    )
                    auto_state.locked = True
                    auto_state.uncertain = False
                    return self._recognize_crops_with_lang(crops, config, accelerator, win_cfg)
                native_priority_script = hinted_script

        # Pick up to 16 non-tiny crops with table header rows prioritized first (up to 10 header
        # crops widest-first), followed by the widest body crops so numeric-heavy financial tables
        # never crowd out non-Latin column headers.
        indexed_crops = [
            (idx, c.shape[1] if c is not None and c.ndim >= 2 else 0) for idx, c in enumerate(crops)
        ]
        non_tiny = [item for item in indexed_crops if item[1] >= 12]
        pool = non_tiny if non_tiny else indexed_crops
        header_set = set(header_crop_indices)
        header_pool = sorted(
            [item for item in pool if item[0] in header_set],
            key=lambda item: item[1],
            reverse=True,
        )
        body_pool = sorted(
            [item for item in pool if item[0] not in header_set],
            key=lambda item: item[1],
            reverse=True,
        )
        selected_headers = header_pool[:_AUTO_PROBE_MAX_HEADER_CROPS]
        rem_slots = max(0, _AUTO_PROBE_SAMPLE_CROPS - len(selected_headers))
        selected_body = body_pool[:rem_slots]
        # If body had fewer crops than rem_slots, top up from any remaining header crops.
        if len(selected_headers) + len(selected_body) < _AUTO_PROBE_SAMPLE_CROPS:
            extra_slots = _AUTO_PROBE_SAMPLE_CROPS - (len(selected_headers) + len(selected_body))
            selected_headers.extend(
                header_pool[
                    _AUTO_PROBE_MAX_HEADER_CROPS : _AUTO_PROBE_MAX_HEADER_CROPS + extra_slots
                ]
            )
        probe_indices = [idx for idx, _w in selected_headers] + [idx for idx, _w in selected_body]
        probing_all = len(probe_indices) == len(crops)
        probe_crops = list(crops) if probing_all else [crops[idx] for idx in probe_indices]
        if probing_all:
            probe_indices = list(range(len(crops)))
        if not probe_crops:
            return [], []

        # Step 1: Run default PP-OCRv6 (covers EN + 48 Latin + ZH + ZH_TW + JA in one model).
        v6_txts, v6_scores = self._recognize_crops_with_lang(
            probe_crops, config, accelerator, default_resolved, det_ocr=default_ocr
        )
        if len(v6_txts) < len(probe_crops):
            v6_txts = [*v6_txts, *([""] * (len(probe_crops) - len(v6_txts)))]
        if len(v6_scores) < len(probe_crops):
            v6_scores = [*v6_scores, *([0.0] * (len(probe_crops) - len(v6_scores)))]
        v6_alpha_scores = [
            float(sc)
            for t, sc in zip(v6_txts, v6_scores, strict=True)
            if math.isfinite(float(sc)) and sum(ch.isalpha() for ch in t) >= 2
        ]
        v6_all_scores = [
            float(sc) if (t.strip() and math.isfinite(float(sc))) else 0.0
            for t, sc in zip(v6_txts, v6_scores, strict=True)
        ]
        v6_med_alpha = statistics.median(v6_alpha_scores) if v6_alpha_scores else 0.0
        v6_med_all = statistics.median(v6_all_scores) if v6_all_scores else 0.0
        v6_low_count = sum(1 for sc in v6_all_scores if sc < _AUTO_LOW_CONF_THRESHOLD)
        v6_low_ratio = v6_low_count / float(max(1, len(v6_all_scores)))
        v6_sample_text = " ".join(v6_txts)
        v6_confident_text = " ".join(
            t
            for t, sc in zip(v6_txts, v6_scores, strict=True)
            if math.isfinite(float(sc)) and float(sc) >= _AUTO_LOW_CONF_THRESHOLD
        )
        v6_greek_chars = count_script_chars(v6_sample_text, "el")
        wide_probe_count, starved_probe_indices = _find_starved_wide_crop_indices(
            probe_crops, v6_txts, v6_scores
        )
        v6_starved = _is_starved_wide_probe(wide_probe_count, len(starved_probe_indices))
        starved_mask = [False] * len(probe_crops)
        if v6_starved:
            for s_idx in starved_probe_indices:
                if 0 <= s_idx < len(starved_mask):
                    starved_mask[s_idx] = True

        def _finish_with_v6(*, lock: bool) -> tuple[list[str], list[float]]:
            if lock:
                auto_state.resolved = default_resolved
                auto_state.detected_code = canonical_detected_lang_code(
                    "en",
                    hint=config.ocr_lang_hint,
                    sample_text=v6_confident_text,
                    lang_dir=config.lang_dir,
                )
                auto_state.locked = True
            if probing_all:
                return v6_txts, v6_scores
            return _stitch_precomputed_crops(
                crops,
                probe_indices,
                v6_txts,
                v6_scores,
                lambda rem: self._recognize_crops_with_lang(
                    rem, config, accelerator, default_resolved, det_ocr=default_ocr
                ),
            )

        # Case A: Pure numeric/date page where v6 cleanly recognized almost every crop — don't
        # waste probes, and defer locking so a later page with headers can still detect scripts.
        if (
            not v6_starved
            and len(v6_alpha_scores) < 2
            and v6_med_all >= _AUTO_NUMERIC_PAGE_MIN_CONF
            and v6_low_count <= 1
        ):
            return _finish_with_v6(lock=False)

        # Case A2: Too few crops/glyph-width to reliably classify a document script (e.g. a lone
        # cover-page logo or footer stamp on a mostly-digital hybrid PDF where `ocr_token_count=1`).
        # Skip expensive non-v6 probing and defer locking WITHOUT setting `uncertain=True`.
        if len(probe_crops) <= 1:
            return _finish_with_v6(lock=False)
        if len(v6_alpha_scores) < 2 and len(probe_crops) == 2:
            low_dims = [
                (
                    probe_crops[i].shape[1] if probe_crops[i].ndim >= 2 else 0,
                    probe_crops[i].shape[0] if probe_crops[i].ndim >= 2 else 0,
                )
                for i, sc in enumerate(v6_all_scores)
                if sc < _AUTO_LOW_CONF_THRESHOLD
            ]
            if len(low_dims) == 1 and max(v6_all_scores) >= _AUTO_NUMERIC_PAGE_MIN_CONF:
                lw, lh = low_dims[0]
                if lw < 36 or lw < int(1.5 * max(lh, 8)):
                    return _finish_with_v6(lock=False)
            elif low_dims:
                est_low_chars = sum(lw / float(max(lh, 8)) for lw, lh in low_dims)
                v6_non_ws_chars = sum(len(t.strip()) for t in v6_txts)
                if est_low_chars < 3.0 and v6_non_ws_chars < _AUTO_MIN_NATIVE_CHARS:
                    return _finish_with_v6(lock=False)

        # Case B: Clear PP-OCRv6 fast path (EN / Latin / ZH / JA) -> 0 ms extra overhead!
        # Requiring low unrecognized-crop ratio prevents bilingual invoices (e.g. "USB-C" + Hebrew
        # or Korean) from falsely locking English while dropping non-Latin cells.
        if (
            not v6_starved
            and len(v6_alpha_scores) >= 2
            and v6_med_alpha >= _AUTO_FAST_PATH_MIN_CONF
            and v6_greek_chars < 3
            and v6_low_ratio < _AUTO_MAX_FAST_PATH_LOW_RATIO
        ):
            auto_state.uncertain = False
            return _finish_with_v6(lock=True)

        v6_credible = (
            not v6_starved
            and len(v6_alpha_scores) >= 2
            and v6_med_alpha >= _AUTO_FALLBACK_LOCK_MIN_CONF
            and v6_low_ratio < _AUTO_FALLBACK_LOCK_MAX_LOW_RATIO
        )

        def _finish_v6_with_deferral() -> tuple[list[str], list[float]]:
            # Do not permanently lock a multi-page document to PP-OCRv6 when page 1 was degraded,
            # sparse, or mis-oriented and no script achieved credible confidence; defer up to
            # `_AUTO_MAX_DEFERRED_PROBE_PAGES` so subsequent readable pages can still detect
            # ja/zh/zh_tw/ar/he/etc. and clear `uncertain`.
            if not v6_credible:
                auto_state.uncertain = True
                auto_state.failed_probe_pages += 1
                if auto_state.failed_probe_pages < _AUTO_MAX_DEFERRED_PROBE_PAGES:
                    return _finish_with_v6(lock=False)
                return _finish_with_v6(lock=True)
            auto_state.uncertain = False
            return _finish_with_v6(lock=True)

        # Case C: Probe installed non-v6 script models on the crops where v6 scored lowest
        # (focuses candidate Rec on unrecognized non-Latin text instead of numeric columns!).
        # When orientation is unconfirmed (`orientation_probe` + `orientation_180_crops`), check
        # already-loaded PP-OCRv6 on 180°-rotated crops FIRST so upside-down EN/Latin/CJK scans
        # short-circuit in 1 pass without loading non-v6 models, and interleave 180° checks per
        # candidate so upside-down non-Latin scans (e.g. Arabic) stop as soon as their script wins.
        raw_h_crops: Sequence[np.ndarray] | None = None
        crops_180: Sequence[np.ndarray] | None = None
        v6_weighted_upright = _weighted_rec_score(
            v6_txts, v6_scores, expected_count=len(probe_crops)
        )
        v6_non_empty_upright = sum(1 for t in v6_txts if t.strip())
        if (
            orientation_probe is not None
            and orientation_180_crops is not None
            and (
                v6_starved
                or v6_weighted_upright < _ORIENT_HIGH_CONF_SHORTCIRCUIT
                or v6_non_empty_upright < 3
            )
        ):
            raw_h_crops, crops_180 = orientation_180_crops

        sa_v6_on_h: float | None = None

        def _get_sa_v6_on_h() -> float:
            nonlocal sa_v6_on_h
            if sa_v6_on_h is None:
                if raw_h_crops:
                    h_txts, h_scores = self._recognize_crops_with_lang(
                        raw_h_crops, config, accelerator, default_resolved, det_ocr=default_ocr
                    )
                    if len(h_txts) < len(raw_h_crops):
                        h_txts = [*h_txts, *([""] * (len(raw_h_crops) - len(h_txts)))]
                    if len(h_scores) < len(raw_h_crops):
                        h_scores = [*h_scores, *([0.0] * (len(raw_h_crops) - len(h_scores)))]
                    h_wide, h_starved = _find_starved_wide_crop_indices(
                        raw_h_crops, h_txts, h_scores
                    )
                    if _is_starved_wide_probe(h_wide, len(h_starved)):
                        sa_v6_on_h = 0.0
                    else:
                        sa_v6_on_h = _weighted_rec_score(
                            h_txts, h_scores, expected_count=len(raw_h_crops)
                        )
                elif v6_starved:
                    sa_v6_on_h = 0.0
                else:
                    sa_v6_on_h = v6_weighted_upright
            return sa_v6_on_h

        best_180_score = 0.0
        best_180_code: str | None = None
        if crops_180 and orientation_probe is not None:
            v6_180_txts, v6_180_scores = self._recognize_crops_with_lang(
                crops_180, config, accelerator, default_resolved, det_ocr=default_ocr
            )
            if len(v6_180_txts) < len(crops_180):
                v6_180_txts = [*v6_180_txts, *([""] * (len(crops_180) - len(v6_180_txts)))]
            if len(v6_180_scores) < len(crops_180):
                v6_180_scores = [*v6_180_scores, *([0.0] * (len(crops_180) - len(v6_180_scores)))]
            w180, s180 = _find_starved_wide_crop_indices(crops_180, v6_180_txts, v6_180_scores)
            if _is_starved_wide_probe(w180, len(s180)):
                sb_v6 = 0.0
            else:
                sb_v6 = _weighted_rec_score(
                    v6_180_txts, v6_180_scores, expected_count=len(crops_180)
                )
            best_180_score = sb_v6
            if (
                sb_v6 >= _ORIENT_180_MIN_SCORE
                and sb_v6 > _get_sa_v6_on_h() + _ORIENT_180_MIN_MARGIN
            ):
                orientation_probe["rotate_cw"] = 180
                return [], []

        if not core_cands and not extra_cands:
            if crops_180 and orientation_probe is not None:
                orientation_probe["_checked_180"] = True
            return _finish_v6_with_deferral()

        ranked_for_cand = sorted(
            range(len(probe_crops)),
            key=lambda i: (
                0.0 if starved_mask[i] else v6_all_scores[i],
                -(
                    probe_crops[i].shape[1]
                    if probe_crops[i] is not None and probe_crops[i].ndim >= 2
                    else 0
                ),
            ),
        )
        cand_indices = ranked_for_cand[:_AUTO_PROBE_CAND_CROPS]
        cand_orig_indices = [probe_indices[i] for i in cand_indices]
        cand_probe_crops = [probe_crops[i] for i in cand_indices]
        v6_cand_scores = [v6_all_scores[i] for i in cand_indices]
        v6_cand_eff_scores = [0.0 if starved_mask[i] else v6_all_scores[i] for i in cand_indices]
        starved_cand_positions = [
            pos for pos, orig_idx in enumerate(cand_indices) if starved_mask[orig_idx]
        ]
        v6_starved_alnum = sum(
            sum(ch.isalnum() for ch in v6_txts[cand_indices[pos]]) for pos in starved_cand_positions
        )
        v6_cand_baseline = statistics.median(v6_cand_scores) if v6_cand_scores else 0.0
        v6_cand_eff_baseline = statistics.median(v6_cand_eff_scores) if v6_cand_eff_scores else 0.0
        low_v6_indices = [
            idx for idx, sc in enumerate(v6_cand_eff_scores) if sc < _AUTO_LOW_CONF_THRESHOLD
        ]

        best_code: str | None = None
        best_score = 0.0
        best_margin = float("-inf")
        best_baseline = v6_cand_baseline
        best_chars = 0
        best_cfg: ResolvedRapidOCRLanguage | None = None
        best_text = ""
        best_txts: list[str] = []
        best_scores: list[float] = []
        best_loaded_rec: Any = None
        short_circuited = False
        detected_180_early = False
        best_upright_cand_weighted = 0.0

        def _matched_v6_baseline(native_indices: Sequence[int]) -> float:
            if not native_indices:
                return v6_cand_baseline
            matched = [v6_cand_scores[i] for i in native_indices if 0 <= i < len(v6_cand_scores)]
            return statistics.median(matched) if matched else v6_cand_baseline

        def _matched_v6_eff_baseline(native_indices: Sequence[int]) -> float:
            if not native_indices:
                return v6_cand_eff_baseline
            matched = [
                v6_cand_eff_scores[i] for i in native_indices if 0 <= i < len(v6_cand_eff_scores)
            ]
            return statistics.median(matched) if matched else v6_cand_eff_baseline

        # Promote any orientation-discovered script hint first, then native-text priority script,
        # then Greek if PP-OCRv6 already emitted >= 3 Greek characters (highest precedence last).
        core_cands, extra_cands = _prioritize_probe_script(
            core_cands, extra_cands, _get_probe_hint_script(auto_state)
        )
        core_cands, extra_cands = _prioritize_probe_script(
            core_cands, extra_cands, native_priority_script
        )
        if v6_greek_chars >= 3:
            core_cands, extra_cands = _prioritize_probe_script(core_cands, extra_cands, "el")

        def _consider_candidate(cand_code: str) -> bool:
            nonlocal best_code, best_score, best_margin, best_baseline
            nonlocal best_chars, best_cfg, best_text, best_txts, best_scores, best_loaded_rec
            nonlocal best_180_score, best_180_code, detected_180_early, best_upright_cand_weighted
            is_core_script = cand_code in _AUTO_PROBE_CORE_SCRIPT_SET
            score, n_chars, cand_cfg, sample_txt, c_txts, c_scores, loaded_rec, nat_idx = (
                self._probe_candidate_rec(cand_probe_crops, cand_code, config, accelerator)
            )
            if crops_180 and orientation_probe is not None:
                sa_cand = _weighted_rec_score(
                    c_txts, c_scores, expected_count=len(cand_probe_crops)
                )
                if sa_cand > best_upright_cand_weighted:
                    best_upright_cand_weighted = sa_cand
            raw_baseline = _matched_v6_baseline(nat_idx)
            total_alpha = sum(ch.isalpha() for ch in sample_txt)
            total_alnum = sum(ch.isalnum() for ch in sample_txt)
            cand_starved_alnum = sum(
                sum(ch.isalnum() for ch in c_txts[pos])
                for pos in starved_cand_positions
                if pos < len(c_txts)
            )
            if (
                v6_starved
                and starved_cand_positions
                and n_chars >= 12
                and cand_starved_alnum >= max(15, math.ceil(v6_starved_alnum * 2.0))
            ):
                cand_baseline = _matched_v6_eff_baseline(nat_idx)
            else:
                cand_baseline = raw_baseline
            margin = score - cand_baseline
            core_ratio_credible = (
                total_alpha > 0
                and (n_chars / float(total_alpha)) >= 0.70
                and (total_alnum == 0 or (n_chars / float(total_alnum)) >= 0.45)
            )
            # Guard against sparse hallucinations on severely degraded / upside-down foreign-script
            # pages where a candidate emits empty/low-conf noise on most low-v6 crops but lucky
            # strokes on 2-3 crops push `median(native_scores)` past `_AUTO_WINNER_MIN_CONF`.
            low_v6_cand_credible = True
            if len(low_v6_indices) >= 4:
                low_v6_cand_scores = [
                    float(c_scores[idx])
                    if c_txts[idx].strip() and math.isfinite(float(c_scores[idx]))
                    else 0.0
                    for idx in low_v6_indices
                    if idx < len(c_txts) and idx < len(c_scores)
                ]
                if len(low_v6_cand_scores) >= 4:
                    low_v6_cand_credible = (
                        statistics.median(low_v6_cand_scores) >= _AUTO_CAND_LOW_V6_MIN_MEDIAN
                    )
            clean_qualifies = (
                n_chars >= _AUTO_MIN_NATIVE_CHARS
                and score >= _AUTO_WINNER_MIN_CONF
                and margin >= _AUTO_WINNER_MIN_MARGIN
            )
            degraded_qualifies = (
                n_chars >= _AUTO_DEGRADED_WINNER_MIN_CHARS
                and score >= _AUTO_DEGRADED_WINNER_MIN_CONF
                and margin >= _AUTO_DEGRADED_WINNER_MIN_MARGIN
            )
            qualifies = low_v6_cand_credible and (clean_qualifies or degraded_qualifies)
            if qualifies and (score, margin) > (best_score, best_margin):
                best_code = cand_code
                best_score = score
                best_margin = margin
                best_baseline = cand_baseline
                best_chars = n_chars
                best_cfg = cand_cfg
                best_text = sample_txt
                best_txts = c_txts
                best_scores = c_scores
                best_loaded_rec = loaded_rec
            if (
                qualifies
                and score >= _AUTO_SHORT_CIRCUIT_CONF
                and n_chars >= 6
                and margin >= _AUTO_SHORT_CIRCUIT_MARGIN
            ):
                return True
            # Disjoint core scripts (cyrillic/ar/ko/hi/th/el/he) with strong native char count,
            # strong native script share (preventing e.g. Thai from hallucinating sparse glyphs
            # mixed with ASCII digits/Latin on Hebrew scans and short-circuiting before `he`),
            # and wide margin over v6 can short-circuit immediately without probing remaining
            # scripts; NEVER apply `< 0.90` short-circuit to extra scripts (even when promoted
            # into `core_cands[0]` via hint — preserves Telugu vs Kannada disambiguation).
            if (
                qualifies
                and is_core_script
                and core_ratio_credible
                and score >= _AUTO_CORE_SHORT_CIRCUIT_CONF
                and n_chars >= _AUTO_CORE_SHORT_CIRCUIT_CHARS
                and margin >= _AUTO_CORE_SHORT_CIRCUIT_MARGIN
            ):
                return True
            # If orientation is unconfirmed and no upright script has qualified yet, immediately
            # test the same already-cached `cand_code` model on 180°-rotated horizontal crops so
            # upside-down non-Latin scans trigger 180° rotation without probing all remaining packs.
            if not qualifies and best_code is None and crops_180 and orientation_probe is not None:
                (
                    _sc180,
                    n_chars_180,
                    _cfg180,
                    _txt180,
                    c180_txts,
                    c180_scores,
                    _loaded180,
                    _nat180,
                ) = self._probe_candidate_rec(crops_180, cand_code, config, accelerator)
                wb_180 = _weighted_rec_score(c180_txts, c180_scores, expected_count=len(crops_180))
                if wb_180 > best_180_score:
                    best_180_score = wb_180
                    best_180_code = cand_code
                strong_180 = wb_180 >= 0.88 or (
                    is_core_script
                    and wb_180 >= _ORIENT_CORE_SHORTCIRCUIT_CONF
                    and n_chars_180 >= _ORIENT_CORE_SHORTCIRCUIT_CHARS
                )
                if strong_180 and wb_180 >= _ORIENT_180_MIN_SCORE:
                    sa_base = max(_get_sa_v6_on_h(), best_upright_cand_weighted)
                    if wb_180 > sa_base + _ORIENT_180_MIN_MARGIN:
                        orientation_probe["rotate_cw"] = 180
                        _record_probe_hint_script(auto_state, cand_code)
                        detected_180_early = True
                        return True
            return False

        for cand_code in core_cands:
            self._check_cancelled()
            if _consider_candidate(cand_code):
                short_circuited = True
                break

        if detected_180_early:
            return [], []

        core_clearly_won = (
            best_code in _AUTO_PROBE_CORE_SCRIPT_SET
            and best_score >= _AUTO_WINNER_MIN_CONF
            and best_chars >= _AUTO_CORE_SKIP_EXTRA_MIN_CHARS
            and best_margin >= _AUTO_CORE_SKIP_EXTRA_MIN_MARGIN
        )
        if not short_circuited and not core_clearly_won:
            for cand_code in extra_cands:
                self._check_cancelled()
                if _consider_candidate(cand_code):
                    break

        if detected_180_early:
            return [], []

        if best_code is None and crops_180 and orientation_probe is not None:
            sa_post_base = max(_get_sa_v6_on_h(), best_upright_cand_weighted)
            if (
                best_180_score >= _ORIENT_180_MIN_SCORE
                and best_180_score > sa_post_base + _ORIENT_180_MIN_MARGIN
            ):
                orientation_probe["rotate_cw"] = 180
                _record_probe_hint_script(auto_state, best_180_code)
                return [], []
            orientation_probe["_checked_180"] = True

        if best_code is not None and best_cfg is not None:
            auto_state.resolved = best_cfg
            auto_state.detected_code = canonical_detected_lang_code(
                best_code,
                hint=config.ocr_lang_hint,
                sample_text=best_text,
                lang_dir=config.lang_dir,
            )
            auto_state.locked = True
            auto_state.uncertain = False
            _record_probe_hint_script(auto_state, best_code)

            if best_cfg.rec_pad_mode == "white" and isinstance(
                best_loaded_rec, _WhitePaddedCtcRecognizer
            ):
                cancel_cb = self._get_cancel_check()
                return _stitch_precomputed_crops(
                    crops,
                    cand_orig_indices,
                    best_txts,
                    best_scores,
                    lambda rem: best_loaded_rec.recognize_crops(rem, cancel_check=cancel_cb),
                )

            win_cfg = best_cfg
            win_rec = best_loaded_rec
            return _stitch_precomputed_crops(
                crops,
                cand_orig_indices,
                best_txts,
                best_scores,
                lambda rem: self._recognize_crops_with_lang(
                    rem,
                    config,
                    accelerator,
                    win_cfg,
                    rec_ocr=win_rec,
                ),
            )

        return _finish_v6_with_deferral()

    def _run_page_ocr(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        *,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> list[OcrToken]:
        # Pass a PIL RGB image directly: RapidOCR's LoadImage converts PIL RGB -> BGR,
        # whereas passing a numpy array assumes BGR and would swap red/blue channels.
        img = page.image
        x_off = 0.0
        y_off = 0.0
        if crop_box is not None:
            img = img.crop(crop_box)
            x_off = float(crop_box[0])
            y_off = float(crop_box[1])
        rgb_img = img if img.mode == "RGB" else img.convert("RGB")

        # Hold per-instance lock across session lookup & inference so direct multi-threaded
        # callers sharing one OpenCVBackend instance never race inside RapidOCR.__call__.
        with self._lock:
            ocr = self._get_ocr(config, accelerator, resolved)
            if resolved.rec_pad_mode == "white":
                prev_use_rec = getattr(ocr, "use_rec", True)
                try:
                    det_res = ocr(rgb_img, use_det=True, use_cls=False, use_rec=False)
                finally:
                    if hasattr(ocr, "use_rec"):
                        ocr.use_rec = prev_use_rec
                raw_boxes = getattr(det_res, "boxes", None)
                if raw_boxes is None or len(raw_boxes) == 0:
                    return []
                bgr = cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2BGR)
                boxes_arr = np.asarray(raw_boxes, dtype=np.float32)
                crops = ocr.crop_text_regions(bgr, boxes_arr)
                txts, scores = self._recognize_crops_with_lang(crops, config, accelerator, resolved)
                boxes = raw_boxes
            else:
                try:
                    res = ocr(rgb_img)
                except ModuleNotFoundError as exc:
                    if "bidi" in str(exc).lower():
                        raise ModuleNotFoundError(
                            "RTL OCR requires the optional dependency 'python-bidi'. "
                            "Install it with: pip install 'pdf-to-csv-table-extractor[rtl]'"
                        ) from exc
                    raise
                raw_txts = getattr(res, "txts", None)
                boxes = getattr(res, "boxes", None)
                raw_scores = getattr(res, "scores", None)
                if res is None or raw_txts is None or boxes is None or raw_scores is None:
                    return []
                txts = [str(t) for t in raw_txts]
                scores = [float(s) for s in raw_scores]

        if not txts or boxes is None or not scores:
            return []

        min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
        include_uk_be_i = _is_uk_be_ocr_context(config, resolved)
        tokens: list[OcrToken] = []
        for text, score, box in zip(txts, scores, boxes, strict=True):
            conf = float(score)
            if not math.isfinite(conf) or conf < min_conf:
                continue
            cleaned = normalize_ocr_homoglyphs(
                clean_cell_text(str(text)), include_uk_be_i=include_uk_be_i
            )
            if not cleaned:
                continue
            xs = [float(pt[0]) + x_off for pt in box]
            ys = [float(pt[1]) + y_off for pt in box]
            tokens.append(
                OcrToken(
                    text=cleaned,
                    x1=min(xs),
                    y1=min(ys),
                    x2=max(xs),
                    y2=max(ys),
                    confidence=conf,
                )
            )
        return _repair_ocr_currency_tokens(tokens, page.image)

    def _score_orientation_crops(
        self,
        crops: Sequence[np.ndarray],
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        auto_state: AutoLangState | None,
        *,
        allow_auto_probe: bool = True,
    ) -> tuple[float, ResolvedRapidOCRLanguage | None]:
        """Score a small batch of orientation-candidate crops using cached Rec session(s)."""
        if not crops:
            return 0.0, None
        txts, scores = self._recognize_crops_with_lang(crops, config, accelerator, resolved)
        base_score = _weighted_rec_score(txts, scores, expected_count=len(crops))
        best_score = base_score
        best_lang: ResolvedRapidOCRLanguage | None = resolved
        best_code: str | None = None
        if (
            best_score < _ORIENT_HIGH_CONF_SHORTCIRCUIT
            and allow_auto_probe
            and is_auto_language(config.ocr_lang)
            and (auto_state is None or not auto_state.locked)
        ):
            probe_engine: Literal["onnx", "torch"] = (
                "torch" if _wants_torch_gpu(accelerator) else "onnx"
            )
            core_cands, extra_cands = list_installed_auto_probe_candidates(
                lang_dir=config.lang_dir, hint=config.ocr_lang_hint, engine=probe_engine
            )
            core_cands, extra_cands = _prioritize_probe_script(
                core_cands, extra_cands, _get_probe_hint_script(auto_state)
            )
            short_circuited = False

            def _try_orient_cand(cand_code: str) -> bool:
                nonlocal best_score, best_lang, best_code
                self._check_cancelled()
                is_core_script = cand_code in _AUTO_PROBE_CORE_SCRIPT_SET
                (
                    _avg_conf,
                    script_chars,
                    cand_cfg,
                    _cand_text,
                    cand_txts,
                    cand_scores,
                    _loaded,
                    _empty,
                ) = self._probe_candidate_rec(crops, cand_code, config, accelerator)
                cand_weighted = _weighted_rec_score(
                    cand_txts, cand_scores, expected_count=len(crops)
                )
                if cand_weighted > best_score:
                    best_score = cand_weighted
                    best_lang = cand_cfg
                    best_code = cand_code
                if best_score >= 0.90:
                    return True
                return bool(
                    is_core_script
                    and cand_weighted >= _ORIENT_CORE_SHORTCIRCUIT_CONF
                    and script_chars >= _ORIENT_CORE_SHORTCIRCUIT_CHARS
                    and (cand_weighted - base_score) >= _ORIENT_CORE_SHORTCIRCUIT_MARGIN
                )

            for cand_code in core_cands:
                if _try_orient_cand(cand_code):
                    short_circuited = True
                    break

            core_clear = (
                best_code in _AUTO_PROBE_CORE_SCRIPT_SET
                and best_score >= _ORIENT_SKIP_EXTRA_CONF
                and (best_score - base_score) >= _ORIENT_SKIP_EXTRA_MARGIN
            )
            if not short_circuited and not core_clear:
                for cand_code in extra_cands:
                    if _try_orient_cand(cand_code):
                        break

            if best_code is not None and best_score >= _ORIENT_SIDEWAYS_MIN_SCORE:
                _record_probe_hint_script(auto_state, best_code)
        return best_score, best_lang

    def _score_orientation_pair(
        self,
        crops_a: Sequence[np.ndarray],
        crops_b: Sequence[np.ndarray],
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        auto_state: AutoLangState | None,
        *,
        allow_auto_probe: bool = True,
        shortcircuit_a_only: bool = False,
    ) -> tuple[float, float]:
        """Score two opposite orientations with interleaved candidate probing to avoid 10x waste.

        Evaluates `resolved` on both orientations first; if neither hits high confidence and
        `allow_auto_probe` is active, each installed script is tested on both directions together
        so a clear winner immediately short-circuits without probing remaining packs on the
        discarded inverted orientation.
        """
        if not crops_a and not crops_b:
            return 0.0, 0.0
        txts_a, scores_a = (
            self._recognize_crops_with_lang(crops_a, config, accelerator, resolved)
            if crops_a
            else ([], [])
        )
        best_a = _weighted_rec_score(txts_a, scores_a, expected_count=len(crops_a))
        if shortcircuit_a_only and best_a >= _ORIENT_HIGH_CONF_SHORTCIRCUIT:
            return best_a, 0.0
        txts_b, scores_b = (
            self._recognize_crops_with_lang(crops_b, config, accelerator, resolved)
            if crops_b
            else ([], [])
        )
        best_b = _weighted_rec_score(txts_b, scores_b, expected_count=len(crops_b))
        if max(best_a, best_b) >= _ORIENT_HIGH_CONF_SHORTCIRCUIT:
            return best_a, best_b

        if (
            allow_auto_probe
            and is_auto_language(config.ocr_lang)
            and (auto_state is None or not auto_state.locked)
        ):
            probe_engine: Literal["onnx", "torch"] = (
                "torch" if _wants_torch_gpu(accelerator) else "onnx"
            )
            core_cands, extra_cands = list_installed_auto_probe_candidates(
                lang_dir=config.lang_dir, hint=config.ocr_lang_hint, engine=probe_engine
            )
            core_cands, extra_cands = _prioritize_probe_script(
                core_cands, extra_cands, _get_probe_hint_script(auto_state)
            )
            best_code_a: str | None = None
            best_code_b: str | None = None
            short_circuited = False

            def _try_pair_cand(cand_code: str) -> bool:
                nonlocal best_a, best_b, best_code_a, best_code_b
                self._check_cancelled()
                is_core_script = cand_code in _AUTO_PROBE_CORE_SCRIPT_SET
                wa = 0.0
                chars_a = 0
                if crops_a:
                    _, chars_a, _, _, c_ta, c_sa, _, _ = self._probe_candidate_rec(
                        crops_a, cand_code, config, accelerator
                    )
                    wa = _weighted_rec_score(c_ta, c_sa, expected_count=len(crops_a))
                    if wa > best_a:
                        best_a = wa
                        best_code_a = cand_code
                self._check_cancelled()
                wb = 0.0
                chars_b = 0
                if crops_b:
                    _, chars_b, _, _, c_tb, c_sb, _, _ = self._probe_candidate_rec(
                        crops_b, cand_code, config, accelerator
                    )
                    wb = _weighted_rec_score(c_tb, c_sb, expected_count=len(crops_b))
                    if wb > best_b:
                        best_b = wb
                        best_code_b = cand_code
                if max(best_a, best_b) >= 0.90 and abs(best_a - best_b) >= 0.10:
                    return True
                win_w, win_chars = (wa, chars_a) if wa >= wb else (wb, chars_b)
                return bool(
                    is_core_script
                    and win_w >= _ORIENT_CORE_SHORTCIRCUIT_CONF
                    and win_chars >= _ORIENT_CORE_SHORTCIRCUIT_CHARS
                    and abs(best_a - best_b) >= _ORIENT_CORE_SHORTCIRCUIT_MARGIN
                    and win_w >= max(best_a, best_b) - 1e-9
                )

            for cand_code in core_cands:
                if _try_pair_cand(cand_code):
                    short_circuited = True
                    break

            pair_winner_code = best_code_a if best_a >= best_b else best_code_b
            core_clear = (
                pair_winner_code in _AUTO_PROBE_CORE_SCRIPT_SET
                and max(best_a, best_b) >= _ORIENT_SKIP_EXTRA_CONF
                and abs(best_a - best_b) >= _ORIENT_SKIP_EXTRA_MARGIN
            )
            if not short_circuited and not core_clear:
                for cand_code in extra_cands:
                    if _try_pair_cand(cand_code):
                        break

            winner_code = best_code_a if best_a >= best_b else best_code_b
            if winner_code is not None and max(best_a, best_b) >= _ORIENT_SIDEWAYS_MIN_SCORE:
                _record_probe_hint_script(auto_state, winner_code)

        return best_a, best_b

    def _maybe_detect_180_rotation(
        self,
        all_det_boxes: Sequence[np.ndarray],
        bgr: np.ndarray,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        auto_state: AutoLangState | None,
        orientation_probe: dict[str, Any],
        *,
        upright_lang: ResolvedRapidOCRLanguage | None = None,
        upright_auto_state: AutoLangState | None = None,
        allow_auto_probe_upright: bool = False,
        allow_auto_probe_180: bool = True,
        shortcircuit_on_upright: bool = False,
    ) -> bool:
        """Detect 180° inverted scans by scoring horizontal Det crops upright vs rotated 180°."""
        horiz_boxes, _ = _partition_box_orientations(all_det_boxes)
        if len(horiz_boxes) < 3:
            return False
        raw_h = _crop_axis_boxes(bgr, horiz_boxes)
        if not raw_h:
            return False
        crops_180 = [cv2.rotate(c, cv2.ROTATE_180) for c in raw_h]
        eff_upright_lang = upright_lang or resolved
        if allow_auto_probe_upright and allow_auto_probe_180 and eff_upright_lang == resolved:
            sa, sb = self._score_orientation_pair(
                raw_h,
                crops_180,
                config,
                accelerator,
                resolved,
                auto_state or upright_auto_state,
                allow_auto_probe=True,
                shortcircuit_a_only=shortcircuit_on_upright,
            )
        else:
            sa, _ = self._score_orientation_crops(
                raw_h,
                config,
                accelerator,
                eff_upright_lang,
                upright_auto_state,
                allow_auto_probe=allow_auto_probe_upright,
            )
            if shortcircuit_on_upright and sa >= _ORIENT_HIGH_CONF_SHORTCIRCUIT:
                return False
            sb, _ = self._score_orientation_crops(
                crops_180,
                config,
                accelerator,
                resolved,
                auto_state,
                allow_auto_probe=allow_auto_probe_180,
            )
        if sb >= _ORIENT_180_MIN_SCORE and sb > sa + _ORIENT_180_MIN_MARGIN:
            orientation_probe["rotate_cw"] = 180
            return True
        return False

    def _maybe_detect_sideways_rotation(
        self,
        all_det_boxes: Sequence[np.ndarray],
        work_rgb: np.ndarray,
        bgr: np.ndarray | None,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        auto_state: AutoLangState | None,
        orientation_probe: dict[str, Any],
    ) -> bool:
        """Detect 90°/270° rotated scans from vertical Det boxes and score both candidates."""
        horiz_boxes, vert_boxes = _partition_box_orientations(all_det_boxes)
        if len(vert_boxes) < 3 or len(vert_boxes) <= len(horiz_boxes) * 1.5:
            return False
        img_bgr = bgr if bgr is not None else cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
        raw_v = _crop_axis_boxes(img_bgr, vert_boxes)
        if not raw_v:
            return False
        crops_90 = [cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE) for c in raw_v]
        crops_270 = [cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE) for c in raw_v]
        is_locked = bool(auto_state is not None and auto_state.locked)
        base_lang = (
            auto_state.resolved
            if (auto_state is not None and is_locked and auto_state.resolved)
            else resolved
        )
        s90, s270 = self._score_orientation_pair(
            crops_90,
            crops_270,
            config,
            accelerator,
            base_lang,
            auto_state,
            allow_auto_probe=not is_locked,
        )
        if max(s90, s270) < _ORIENT_SIDEWAYS_MIN_SCORE:
            return False
        orientation_probe["rotate_cw"] = 90 if s90 >= s270 else 270
        return True

    def _run_selective_page_ocr(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
        *,
        bordered_grids: Sequence[DetectedGrid],
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: AutoLangState | None = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        """Run Adaptive/Table-ROI Det + Selective Rec so only table cells run full-res Rec.

        1. Skip strictly blank pages before running DBNet.
        2. Use Smart Table-ROI Cropped Det when bordered tables cover < 65% of page area (gated
           by a fast 0.5x outside-table CC check when `borderless_tables=True`), bypassing
           RapidOCR's 736 min-side upscaler while keeping small ROIs (< 736px) unshrunk.
        3. Otherwise run Adaptive Decoupled Det via single-step 32-aligned `INTER_LINEAR` resize
           and direct float32 `text_det.session`.
        4. Crop ONLY table boxes from full-res BGR (with `+2px` horizontal pad on narrow boxes)
           and run decoupled LRU-cached Rec. Falls back cleanly for custom/mock OCR callables.
        """
        with self._lock:
            has_custom_get_ocr = self._has_custom_get_ocr()

            img = page.image
            x_off = 0.0
            y_off = 0.0
            if crop_box is not None:
                img = img.crop(crop_box)
                x_off = float(crop_box[0])
                y_off = float(crop_box[1])
            rgb_img = img if img.mode == "RGB" else img.convert("RGB")
            work_rgb = np.asarray(rgb_img)
            work_h, work_w = work_rgb.shape[:2]

            page_gray = getattr(page, "gray", None)
            if (
                crop_box is None
                and isinstance(page_gray, np.ndarray)
                and page_gray.ndim == 2
                and page_gray.shape == (work_h, work_w)
            ):
                work_gray: np.ndarray | None = page_gray
            else:
                work_gray = None

            def _get_work_gray() -> np.ndarray:
                nonlocal work_gray
                if work_gray is None:
                    work_gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
                return work_gray

            # Strict blank-page early exit (skips DBNet on empty separator pages while preserving
            # faint/faded photocopies). Bypassed when `_get_ocr` is monkeypatched in unit tests.
            if (
                not has_custom_get_ocr
                and not bordered_grids
                and crop_box is None
                and _is_blank_page_gray(_get_work_gray())
            ):
                return []

            if has_custom_get_ocr:
                det_ocr = self._get_ocr(config, accelerator, resolved)
                supports_selective = callable(
                    getattr(det_ocr, "crop_text_regions", None)
                ) and callable(getattr(det_ocr, "recognize_txt", None))
                if not supports_selective:
                    return self._run_page_ocr(
                        page, config, accelerator, resolved, crop_box=crop_box
                    )
                can_direct_det = False
            else:
                det_ocr = self._get_det_ocr(config, accelerator, resolved)
                if not callable(getattr(det_ocr, "crop_text_regions", None)):
                    return self._run_page_ocr(
                        page, config, accelerator, resolved, crop_box=crop_box
                    )
                can_direct_det = _has_direct_text_det(det_ocr)

            is_cpu = accelerator.resolved_device == "cpu"
            max_side_len = _compute_max_side_len(config.dpi)
            bgr: np.ndarray | None = None
            target_grids: list[DetectedGrid] = list(bordered_grids)
            kept_pairs: list[tuple[np.ndarray, OcrToken]] = []
            all_det_boxes: list[np.ndarray] = []
            used_table_roi_det = False

            if can_direct_det and crop_box is None and bordered_grids:
                roi_specs: list[tuple[int, DetectedGrid, int, int, int, int]] = []
                total_roi_area = 0
                for g_idx, g in enumerate(bordered_grids):
                    rx1 = max(0, g.x1 - _TABLE_ROI_PAD_PX)
                    ry1 = max(0, g.y1 - _TABLE_ROI_PAD_PX)
                    rx2 = min(work_w, g.x2 + _TABLE_ROI_PAD_PX)
                    ry2 = min(work_h, g.y2 + _TABLE_ROI_PAD_PX)
                    if rx2 > rx1 and ry2 > ry1:
                        roi_specs.append((g_idx, g, rx1, ry1, rx2, ry2))
                        total_roi_area += (rx2 - rx1) * (ry2 - ry1)
                page_area = max(1, work_w * work_h)
                if roi_specs and (total_roi_area / float(page_area)) < _TABLE_ROI_CROP_AREA_RATIO:
                    allow_roi_det = not detect_borderless or not _outside_has_borderless_candidate(
                        _get_work_gray(), bordered_grids
                    )
                    if allow_roi_det:
                        used_table_roi_det = True
                        bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
                        gray_full = _get_work_gray()
                        dedup_adjacent = len(roi_specs) > 1
                        for g_idx, g, rx1, ry1, rx2, ry2 in roi_specs:
                            self._check_cancelled()
                            roi_bgr = bgr[ry1:ry2, rx1:rx2]
                            roi_h, roi_w = roi_bgr.shape[:2]
                            roi_target_size: tuple[int, int] | None = None
                            # Guardrail: never shrink table ROIs when min(roi_h, roi_w) < 736.
                            if (
                                min(roi_h, roi_w) >= _TABLE_ROI_MIN_SHORT_SIDE_TO_SCALE
                                and max(roi_h, roi_w) > _ADAPTIVE_DET_MIN_LONG_SIDE
                            ):
                                roi_dense = _is_dense_bordered_grid([g])
                                roi_compact = _is_compact_bordered_grid([g])
                                roi_med_rh = _min_grid_median_row_height([g])
                                roi_gh_est = _measure_roi_glyph_height(
                                    gray_full[ry1:ry2, rx1:rx2], min_components=15
                                )
                                roi_gh = roi_gh_est if roi_gh_est is not None else 16.0
                                relax_dense = (
                                    roi_gh >= _DENSE_RELAX_MIN_GLYPH_PX
                                    and roi_med_rh >= _DENSE_RELAX_MIN_MED_ROW_H
                                )
                                eff_dense = False if (roi_dense and relax_dense) else roi_dense
                                roi_scale = _pick_adaptive_det_scale(
                                    roi_w,
                                    roi_h,
                                    max_side_len,
                                    roi_gh,
                                    eff_dense,
                                    is_compact_grid=roi_compact,
                                    quantize_buckets=(not is_cpu),
                                    min_short_side=(
                                        _ADAPTIVE_DET_CPU_MIN_SHORT_SIDE
                                        if is_cpu
                                        else _ADAPTIVE_DET_MIN_SHORT_SIDE
                                    ),
                                )
                                if roi_scale < 1.0:
                                    roi_target_size = (
                                        max(32, round(roi_w * roi_scale)),
                                        max(32, round(roi_h * roi_scale)),
                                    )
                            raw_roi_boxes = _run_direct_text_det(
                                det_ocr,
                                roi_bgr,
                                target_size=roi_target_size,
                                bypass_min_upscale=True,
                                max_side_len=max_side_len,
                            )
                            for bx in raw_roi_boxes:
                                pts = np.asarray(bx, dtype=np.float32).copy()
                                pts[:, 0] = np.clip(pts[:, 0] + float(rx1), 0.0, float(work_w))
                                pts[:, 1] = np.clip(pts[:, 1] + float(ry1), 0.0, float(work_h))
                                tok = _valid_box_to_geom_token(pts, x_off=x_off, y_off=y_off)
                                if tok is None:
                                    continue
                                # Filter each ROI's boxes strictly to its originating grid (and
                                # uniquely closest grid when adjacent grids are < 12px apart).
                                owned = (
                                    _is_closest_matching_grid(
                                        tok, g_idx, bordered_grids, margin=6.0
                                    )
                                    if dedup_adjacent
                                    else _token_inside_grid(tok, g, margin=6.0)
                                )
                                if owned:
                                    kept_pairs.append((pts, tok))
                                if orientation_probe is not None:
                                    all_det_boxes.append(pts)
                        if (
                            orientation_probe is not None
                            and all_det_boxes
                            and self._maybe_detect_sideways_rotation(
                                all_det_boxes,
                                work_rgb,
                                bgr,
                                config,
                                accelerator,
                                resolved,
                                auto_state,
                                orientation_probe,
                            )
                        ):
                            return []

            if not used_table_roi_det:
                is_dense = _is_dense_bordered_grid(bordered_grids)
                is_compact = _is_compact_bordered_grid(bordered_grids)
                min_med_rh = _min_grid_median_row_height(bordered_grids)
                min_short_for_scale = (
                    _ADAPTIVE_DET_CPU_MIN_SHORT_SIDE
                    if (can_direct_det and is_cpu)
                    else _ADAPTIVE_DET_MIN_SHORT_SIDE
                )
                can_try_scale = (
                    max(work_w, work_h) > _ADAPTIVE_DET_MIN_LONG_SIDE
                    and min(work_w, work_h) > min_short_for_scale
                    and not (
                        crop_box is not None
                        and min(work_w, work_h) < _TABLE_ROI_MIN_SHORT_SIDE_TO_SCALE
                    )
                )
                det_scale = 1.0
                if can_try_scale and (not is_dense or min_med_rh >= _DENSE_RELAX_MIN_MED_ROW_H):
                    glyph_grids: Sequence[DetectedGrid] = (
                        () if crop_box is not None else bordered_grids
                    )
                    glyph_h = _estimate_glyph_height_px(
                        _get_work_gray(),
                        glyph_grids,
                        include_outside=bool(detect_borderless and crop_box is None),
                    )
                    relax_dense = (
                        glyph_h >= _DENSE_RELAX_MIN_GLYPH_PX
                        and min_med_rh >= _DENSE_RELAX_MIN_MED_ROW_H
                    )
                    eff_dense = False if (is_dense and relax_dense) else is_dense
                    det_scale = _pick_adaptive_det_scale(
                        work_w,
                        work_h,
                        max_side_len,
                        glyph_h,
                        eff_dense,
                        is_compact_grid=is_compact,
                        quantize_buckets=(not is_cpu),
                        min_short_side=min_short_for_scale,
                    )

                self._check_cancelled()
                if can_direct_det:
                    bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
                    target_size = (
                        (max(32, round(work_w * det_scale)), max(32, round(work_h * det_scale)))
                        if det_scale < 1.0
                        else None
                    )
                    raw_boxes: Any = _run_direct_text_det(
                        det_ocr,
                        bgr,
                        target_size=target_size,
                        bypass_min_upscale=bool(
                            crop_box is not None or (is_cpu and det_scale < 1.0)
                        ),
                        max_side_len=max_side_len,
                    )
                    sx = 1.0
                    sy = 1.0
                    needs_box_rescale = False
                else:
                    if det_scale < 1.0:
                        dw = max(32, round(work_w * det_scale))
                        dh = max(32, round(work_h * det_scale))
                        det_pil = Image.fromarray(
                            cv2.resize(work_rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
                        )
                        sx = work_w / float(dw)
                        sy = work_h / float(dh)
                    else:
                        det_pil = rgb_img
                        sx = 1.0
                        sy = 1.0

                    fallback_ctx: contextlib.AbstractContextManager[Any] = (
                        contextlib.nullcontext()
                        if has_custom_get_ocr
                        else self._shared_models.det_fallback_lock
                    )
                    with fallback_ctx:
                        prev_use_rec = getattr(det_ocr, "use_rec", True)
                        try:
                            det_res = det_ocr(det_pil, use_det=True, use_cls=False, use_rec=False)
                        finally:
                            if hasattr(det_ocr, "use_rec"):
                                det_ocr.use_rec = prev_use_rec
                    raw_boxes = getattr(det_res, "boxes", None)
                    needs_box_rescale = det_scale < 1.0

                if raw_boxes is None or len(raw_boxes) == 0:
                    return []

                work_boxes: list[np.ndarray] = []
                geom_tokens: list[OcrToken] = []
                for bx in raw_boxes:
                    pts = np.asarray(bx, dtype=np.float32)
                    if needs_box_rescale:
                        scaled = np.empty_like(pts)
                        scaled[:, 0] = np.clip(pts[:, 0] * sx, 0.0, float(work_w))
                        scaled[:, 1] = np.clip(pts[:, 1] * sy, 0.0, float(work_h))
                    else:
                        scaled = pts
                    tok = _valid_box_to_geom_token(scaled, x_off=x_off, y_off=y_off)
                    if tok is None:
                        continue
                    work_boxes.append(scaled)
                    geom_tokens.append(tok)

                if orientation_probe is not None:
                    all_det_boxes = work_boxes
                    if work_boxes and self._maybe_detect_sideways_rotation(
                        work_boxes,
                        work_rgb,
                        bgr,
                        config,
                        accelerator,
                        resolved,
                        auto_state,
                        orientation_probe,
                    ):
                        return []

                if detect_borderless and crop_box is None:
                    target_grids.extend(
                        detect_borderless_tables(page, geom_tokens, list(bordered_grids))
                    )
                if target_grids:
                    kept_pairs = [
                        (wbx, tok)
                        for wbx, tok in zip(work_boxes, geom_tokens, strict=True)
                        if any(_token_inside_grid(tok, g, margin=6.0) for g in target_grids)
                    ]

            if not kept_pairs:
                if orientation_probe is not None and all_det_boxes:
                    if bgr is None:
                        bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
                    is_locked = bool(auto_state is not None and auto_state.locked)
                    active_lang = (
                        auto_state.resolved
                        if (auto_state is not None and is_locked and auto_state.resolved)
                        else resolved
                    )
                    self._maybe_detect_180_rotation(
                        all_det_boxes,
                        bgr,
                        config,
                        accelerator,
                        active_lang if is_locked else resolved,
                        auto_state,
                        orientation_probe,
                        upright_lang=active_lang,
                        upright_auto_state=auto_state,
                        allow_auto_probe_upright=not is_locked,
                        allow_auto_probe_180=not is_locked,
                        shortcircuit_on_upright=True,
                    )
                return []

            if bgr is None:
                bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
            crop_boxes = np.array(
                [_pad_narrow_det_box(pair[0], work_w, work_h) for pair in kept_pairs],
                dtype=np.float32,
            )
            crops = det_ocr.crop_text_regions(bgr, crop_boxes)
            run_with_lang: ResolvedRapidOCRLanguage | None = None
            checked_180_in_lock = False
            if auto_state is not None and not auto_state.locked:
                sync_state = auto_state.parent if auto_state.parent is not None else auto_state
                with sync_state.lock:
                    if auto_state.parent is not None and auto_state.parent.locked:
                        auto_state.resolved = auto_state.parent.resolved
                        auto_state.detected_code = auto_state.parent.detected_code
                        auto_state.locked = True
                        auto_state.uncertain = auto_state.parent.uncertain
                        if auto_state.parent.probe_hint_script:
                            auto_state.probe_hint_script = auto_state.parent.probe_hint_script
                    if not auto_state.locked:
                        native_hint = " ".join(t.text for t in (page.native_tokens or ()) if t.text)
                        header_indices = [
                            idx
                            for idx, (_wbx, tok) in enumerate(kept_pairs)
                            if any(
                                (g.x1 - 6.0) <= tok.cx <= (g.x2 + 6.0)
                                and g.row_bounds
                                and (g.row_bounds[0] - 6.0)
                                <= tok.cy
                                <= (g.row_bounds[min(2, g.num_rows)] + 6.0)
                                for g in target_grids
                            )
                        ]
                        # Defer loading default PP-OCRv6 Rec until after Signal-0 native_text_hint
                        # in `_auto_detect_and_recognize` so hybrid non-v6 pages skip loading EN.
                        default_rec_ocr = det_ocr if has_custom_get_ocr else None
                        # When orientation isn't confirmed yet, run auto-detect into a local probe
                        # state under `sync_state.lock` and commit monotonically ONLY after
                        # confirming the page isn't upside down (never lock then unlock!).
                        target_state = (
                            AutoLangState(
                                failed_probe_pages=auto_state.failed_probe_pages,
                                uncertain=auto_state.uncertain,
                                probe_hint_script=_get_probe_hint_script(auto_state),
                            )
                            if orientation_probe is not None
                            else auto_state
                        )
                        auto_kwargs: dict[str, Any] = {
                            "native_text_hint": native_hint,
                            "header_crop_indices": header_indices,
                        }
                        if orientation_probe is not None and all_det_boxes:
                            horiz_boxes_180, _ = _partition_box_orientations(all_det_boxes)
                            if len(horiz_boxes_180) >= 3:
                                raw_h_180 = _crop_axis_boxes(bgr, horiz_boxes_180)
                                if raw_h_180 and _accepts_kwarg(
                                    self._auto_detect_and_recognize, "orientation_180_crops"
                                ):
                                    auto_kwargs["orientation_probe"] = orientation_probe
                                    auto_kwargs["orientation_180_crops"] = (
                                        raw_h_180,
                                        [cv2.rotate(c, cv2.ROTATE_180) for c in raw_h_180],
                                    )
                        txts, scores = self._auto_detect_and_recognize(
                            crops,
                            config,
                            accelerator,
                            resolved,
                            default_rec_ocr,
                            target_state,
                            **auto_kwargs,
                        )
                        if orientation_probe is not None:
                            if target_state.probe_hint_script:
                                _record_probe_hint_script(
                                    auto_state, target_state.probe_hint_script
                                )
                            rot_180 = orientation_probe.get("rotate_cw")
                            if isinstance(rot_180, int) and rot_180 in (90, 180, 270):
                                orientation_probe.pop("_checked_180", None)
                                return []
                            already_checked_180 = bool(orientation_probe.pop("_checked_180", False))
                            checked_180_in_lock = True
                            s0_lock = _weighted_rec_score(txts, scores, expected_count=len(crops))
                            non_empty_lock = sum(1 for t in txts if str(t).strip())
                            if (
                                not already_checked_180
                                and all_det_boxes
                                and (s0_lock < _ORIENT_HIGH_CONF_SHORTCIRCUIT or non_empty_lock < 3)
                                and self._maybe_detect_180_rotation(
                                    all_det_boxes,
                                    bgr,
                                    config,
                                    accelerator,
                                    resolved,
                                    auto_state,
                                    orientation_probe,
                                    upright_lang=target_state.resolved or resolved,
                                    upright_auto_state=target_state,
                                    allow_auto_probe_upright=False,
                                    allow_auto_probe_180=True,
                                )
                            ):
                                return []
                            if target_state.locked:
                                auto_state.resolved = target_state.resolved
                                auto_state.detected_code = target_state.detected_code
                                auto_state.locked = True
                            auto_state.uncertain = target_state.uncertain
                            auto_state.failed_probe_pages = target_state.failed_probe_pages
                    else:
                        run_with_lang = auto_state.resolved or resolved
            else:
                run_with_lang = (
                    auto_state.resolved
                    if (auto_state is not None and auto_state.locked and auto_state.resolved)
                    else resolved
                )

            if run_with_lang is not None:
                # Reuse monkeypatched `det_ocr` only when `_get_ocr` is overridden and language
                # matches; otherwise `_recognize_crops_with_lang` uses the decoupled LRU Rec cache.
                reuse_det_ocr = (
                    det_ocr
                    if (
                        has_custom_get_ocr
                        and run_with_lang == resolved
                        and run_with_lang.rec_pad_mode != "white"
                    )
                    else None
                )
                txts, scores = self._recognize_crops_with_lang(
                    crops,
                    config,
                    accelerator,
                    run_with_lang,
                    det_ocr=reuse_det_ocr,
                )

            if orientation_probe is not None and all_det_boxes and not checked_180_in_lock:
                s0 = _weighted_rec_score(txts, scores, expected_count=len(crops))
                non_empty_toks = sum(1 for t in txts if str(t).strip())
                if s0 < _ORIENT_HIGH_CONF_SHORTCIRCUIT or non_empty_toks < 3:
                    is_locked = bool(auto_state is not None and auto_state.locked)
                    active_lang = (
                        auto_state.resolved
                        if (auto_state is not None and is_locked and auto_state.resolved)
                        else resolved
                    )
                    if self._maybe_detect_180_rotation(
                        all_det_boxes,
                        bgr,
                        config,
                        accelerator,
                        active_lang if is_locked else resolved,
                        auto_state if is_locked else None,
                        orientation_probe,
                        upright_lang=active_lang,
                        upright_auto_state=auto_state,
                        allow_auto_probe_upright=False,
                        allow_auto_probe_180=not is_locked,
                    ):
                        return []

        if not txts or not scores:
            return []

        min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
        include_uk_be_i = _is_uk_be_ocr_context(config, resolved, auto_state)
        tokens: list[OcrToken] = []
        for text, score, (_wbx, tok) in zip(txts, scores, kept_pairs, strict=True):
            conf = float(score)
            if not math.isfinite(conf) or conf < min_conf:
                continue
            cleaned = normalize_ocr_homoglyphs(
                clean_cell_text(str(text)), include_uk_be_i=include_uk_be_i
            )
            if not cleaned:
                continue
            tokens.append(
                OcrToken(
                    text=cleaned,
                    x1=tok.x1,
                    y1=tok.y1,
                    x2=tok.x2,
                    y2=tok.y2,
                    confidence=conf,
                )
            )
        reusable_gray = work_gray if crop_box is None else None
        return _repair_ocr_currency_tokens(tokens, page.image, gray=reusable_gray)

    def _prepare_ocr_page(
        self,
        page: PageImage,
        cache: list[tuple[PageImage, float, float, float, float]] | None = None,
    ) -> tuple[PageImage, float, float, float, float]:
        """Upgrade 200-DPI grayscale fast-path page via `ensure_full_rgb` once per page."""
        if cache:
            return cache[0]
        ocr_page = page
        sx = 1.0
        sy = 1.0
        inv_sx = 1.0
        inv_sy = 1.0

        ensure_rgb = getattr(page, "ensure_full_rgb", None)
        if callable(ensure_rgb):
            full_rgb = ensure_rgb()
            if isinstance(full_rgb, Image.Image):
                rw, rh = full_rgb.size
                if (
                    rw > 0
                    and rh > 0
                    and page.width > 0
                    and page.height > 0
                    and (rw != page.width or rh != page.height)
                ):
                    sx = rw / float(page.width)
                    sy = rh / float(page.height)
                    inv_sx = page.width / float(rw)
                    inv_sy = page.height / float(rh)
                    scaled_native_tokens = tuple(
                        OcrToken(
                            text=t.text,
                            x1=t.x1 * sx,
                            y1=t.y1 * sy,
                            x2=t.x2 * sx,
                            y2=t.y2 * sy,
                            confidence=t.confidence,
                        )
                        for t in (page.native_tokens or ())
                    )
                    ocr_page = PageImage(
                        page_number=page.page_number,
                        image_index=page.image_index,
                        image=full_rgb,
                        width=rw,
                        height=rh,
                        source_mode=page.source_mode,
                        skew_angle=page.skew_angle,
                        rotation_angle=page.rotation_angle,
                        native_tokens=scaled_native_tokens,
                        has_native_text=page.has_native_text,
                        has_raster_scan=page.has_raster_scan,
                    )
                elif full_rgb is not page.image:
                    ocr_page = PageImage(
                        page_number=page.page_number,
                        image_index=page.image_index,
                        image=full_rgb,
                        width=page.width,
                        height=page.height,
                        source_mode=page.source_mode,
                        skew_angle=page.skew_angle,
                        rotation_angle=page.rotation_angle,
                        native_tokens=page.native_tokens,
                        has_native_text=page.has_native_text,
                        has_raster_scan=page.has_raster_scan,
                    )

        res = (ocr_page, sx, sy, inv_sx, inv_sy)
        if cache is not None:
            cache.append(res)
        return res

    def _resolve_effective_lang(
        self,
        config: ExtractionConfig,
        resolved: ResolvedRapidOCRLanguage | None,
        auto_state: AutoLangState | None,
    ) -> ResolvedRapidOCRLanguage:
        if auto_state is not None and auto_state.locked and auto_state.resolved is not None:
            return auto_state.resolved
        if resolved is not None:
            return resolved
        return resolve_rapidocr_config(config.ocr_lang, lang_dir=config.lang_dir)

    def _resolve_rtl_flag(
        self,
        config: ExtractionConfig,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
    ) -> bool:
        if effective_auto is not None and effective_auto.resolved is not None:
            return bool(effective_auto.resolved.pack and effective_auto.resolved.pack.rtl)
        if is_rtl is not None:
            return is_rtl
        if resolved_lang is not None:
            return bool(resolved_lang.pack and resolved_lang.pack.rtl)
        return is_rtl_language(config.ocr_lang, lang_dir=config.lang_dir)

    def _dispatch_selective_ocr(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        lang_cfg: ResolvedRapidOCRLanguage,
        target_grids: Sequence[DetectedGrid],
        *,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None,
        auto_state: AutoLangState | None = None,
        orientation_probe: dict[str, Any] | None = None,
        use_orientation_probe: bool = True,
        ocr_page_cache: list[tuple[PageImage, float, float, float, float]] | None = None,
    ) -> list[OcrToken]:
        """Run OCR (with lazy `ensure_full_rgb` upgrade + coordinate rescaling) on `page`."""
        self._record_ocr_invoked()
        use_legacy_ocr = (
            "_run_page_ocr" in self.__dict__
            or getattr(type(self), "_run_page_ocr", None) is not _DEFAULT_RUN_PAGE_OCR
        )
        ocr_page, sx, sy, inv_sx, inv_sy = self._prepare_ocr_page(page, cache=ocr_page_cache)
        if sx != 1.0 or sy != 1.0:
            rw, rh = ocr_page.width, ocr_page.height
            ocr_grids: Sequence[DetectedGrid] = [
                _scale_detected_grid(g, sx, sy, rw, rh) for g in target_grids
            ]
            ocr_crop_box = (
                (
                    max(0, min(rw, round(crop_box[0] * sx))),
                    max(0, min(rh, round(crop_box[1] * sy))),
                    max(0, min(rw, round(crop_box[2] * sx))),
                    max(0, min(rh, round(crop_box[3] * sy))),
                )
                if crop_box is not None
                else None
            )
        else:
            ocr_grids = target_grids
            ocr_crop_box = crop_box

        if use_legacy_ocr:
            out_tokens = self._run_page_ocr(
                ocr_page, config, accelerator, lang_cfg, crop_box=ocr_crop_box
            )
        elif (
            use_orientation_probe
            and orientation_probe is not None
            and _accepts_kwarg(self._run_selective_page_ocr, "orientation_probe")
        ):
            out_tokens = self._run_selective_page_ocr(
                ocr_page,
                config,
                accelerator,
                lang_cfg,
                bordered_grids=ocr_grids,
                detect_borderless=detect_borderless,
                crop_box=ocr_crop_box,
                auto_state=auto_state,
                orientation_probe=orientation_probe,
            )
        else:
            out_tokens = self._run_selective_page_ocr(
                ocr_page,
                config,
                accelerator,
                lang_cfg,
                bordered_grids=ocr_grids,
                detect_borderless=detect_borderless,
                crop_box=ocr_crop_box,
                auto_state=auto_state,
            )

        self._record_page_diag_delta("ocr_token_count", len(out_tokens))
        if inv_sx != 1.0 or inv_sy != 1.0:
            rescaled_tokens = [
                OcrToken(
                    text=t.text,
                    x1=t.x1 * inv_sx,
                    y1=t.y1 * inv_sy,
                    x2=t.x2 * inv_sx,
                    y2=t.y2 * inv_sy,
                    confidence=t.confidence,
                )
                for t in out_tokens
            ]
            self._record_ocr_token_orientations(rescaled_tokens)
            return rescaled_tokens
        self._record_ocr_token_orientations(out_tokens)
        return out_tokens

    def _get_page_tokens(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage | None,
        bordered_grids: list[DetectedGrid],
        *,
        auto_state: AutoLangState | None = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> tuple[list[OcrToken], bool]:
        """Acquire page text tokens via native PDF text layer or RapidOCR.

        In `text_source="auto"`, hybrid/stamped PDFs (e.g. vector header/footer/Bates stamp
        alongside a pasted raster table image) are detected by verifying that native tokens
        actually populate each detected bordered grid; unpopulated raster grids automatically
        fall back to RapidOCR so tables are never silently dropped.
        """
        use_legacy_ocr = (
            "_run_page_ocr" in self.__dict__
            or getattr(type(self), "_run_page_ocr", None) is not _DEFAULT_RUN_PAGE_OCR
        )
        ocr_cache: list[tuple[PageImage, float, float, float, float]] = []

        if _page_uses_native_text(page, config):
            native_tokens = list(page.native_tokens or ())
            if config.text_source == "auto" and bordered_grids:
                unpopulated = [
                    g for g in bordered_grids if _count_populated_grid_cells(g, native_tokens) < 2
                ]
                if unpopulated:
                    lang_cfg = self._resolve_effective_lang(config, resolved, auto_state)
                    if len(unpopulated) < len(bordered_grids):
                        # Mixed page with both populated native table(s) and raster table(s):
                        # OCR strictly the unpopulated raster grid region and preserve native text.
                        crop_box = _compute_table_union_crop(
                            unpopulated, page.width, page.height, force=True
                        )
                        target_grids: Sequence[DetectedGrid] = unpopulated
                        detect_bl = False
                    elif not config.borderless_tables:
                        crop_box = (
                            _compute_table_union_crop(unpopulated, page.width, page.height)
                            if (use_legacy_ocr or self._has_custom_get_ocr())
                            else None
                        )
                        target_grids = unpopulated
                        detect_bl = False
                    else:
                        crop_box = None
                        target_grids = bordered_grids
                        detect_bl = True

                    ocr_tokens = self._dispatch_selective_ocr(
                        page,
                        config,
                        accelerator,
                        lang_cfg,
                        target_grids,
                        detect_borderless=detect_bl,
                        crop_box=crop_box,
                        auto_state=auto_state,
                        orientation_probe=orientation_probe,
                        use_orientation_probe=(len(unpopulated) == len(bordered_grids)),
                        ocr_page_cache=ocr_cache,
                    )
                    if crop_box is not None or len(unpopulated) < len(bordered_grids):
                        kept_native = [
                            t
                            for t in native_tokens
                            if not any(_token_inside_grid(t, g, margin=6.0) for g in unpopulated)
                        ]
                        return kept_native + ocr_tokens, False
                    return ocr_tokens, False
            return native_tokens, True

        lang_cfg = self._resolve_effective_lang(config, resolved, auto_state)
        crop_box = None
        if (
            not config.borderless_tables
            and bordered_grids
            and (use_legacy_ocr or self._has_custom_get_ocr())
        ):
            crop_box = _compute_table_union_crop(bordered_grids, page.width, page.height)

        tokens = self._dispatch_selective_ocr(
            page,
            config,
            accelerator,
            lang_cfg,
            bordered_grids,
            detect_borderless=config.borderless_tables,
            crop_box=crop_box,
            auto_state=auto_state,
            orientation_probe=orientation_probe,
            ocr_page_cache=ocr_cache,
        )
        return tokens, False

    def _rotate_and_deskew_page(
        self,
        page: PageImage,
        angle_cw: int,
        config: ExtractionConfig,
        *,
        run_denoise: bool = False,
    ) -> PageImage:
        """Rotate `page` by `angle_cw` CW and run deskew (and optional denoise) once upright."""
        rotated = _rotate_page_image(page, angle_cw)
        if run_denoise:
            rotated = preprocess_page(rotated, deskew=config.deskew, denoise=config.denoise)
        elif config.deskew:
            rotated = _deskew_only_page(rotated)
        self._record_rotated_page(rotated)
        self._record_processed_page(rotated)
        return rotated

    def _should_run_digital_layout(
        self,
        page: PageImage,
        config: ExtractionConfig,
        bordered_grids: Sequence[DetectedGrid],
        native_tokens: Sequence[OcrToken],
        *,
        gray: np.ndarray | None = None,
    ) -> bool:
        """Apply Row 1 vs Row 2 gating matrix on pure-digital native PDF pages."""
        if config.layout == "always":
            return True
        if bordered_grids:
            if has_suspicious_digital_bordered_grid(bordered_grids, native_tokens):
                return True
            return config.borderless_tables and bool(
                detect_borderless_tables(page, list(native_tokens), list(bordered_grids))
            )
        if not config.borderless_tables:
            return False
        if len(native_tokens) >= 6:
            return True
        if config.text_source == "native":
            return False
        page_gray = gray if gray is not None else _get_page_gray(page)
        return _has_unexplained_roi_ink(page_gray, 0, 0, page.width, page.height, native_tokens)

    def _extract_layout_regions_and_grids(
        self,
        work_page: PageImage,
        work_gray: np.ndarray,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        layout_res: PageLayoutResult,
        bordered_grids: Sequence[DetectedGrid],
        *,
        use_native_layer: bool,
        allow_ocr: bool,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
        orientation_probe: dict[str, Any] | None,
    ) -> tuple[list[ExtractedTable], bool, int | None]:
        """Extract tables via asymmetric layout fusion, ROI OCR/native routing, and captions."""
        page_w, page_h = work_page.width, work_page.height
        native_tokens = list(work_page.native_tokens or ()) if use_native_layer else []
        min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
        pad = max(_LAYOUT_ROI_MIN_PAD_PX, round(_LAYOUT_ROI_PAD_RATIO * min(page_w, page_h)))
        ocr_cache: list[tuple[PageImage, float, float, float, float]] = []

        effective_pics = _filter_effective_pictures(layout_res.pictures, page_w, page_h)
        vetoed_safe_grids = filter_bordered_grids_by_layout(
            bordered_grids,
            table_regions=layout_res.tables,
            picture_regions=effective_pics,
        )
        consumed_grid_indices: set[int] = set()
        extracted: list[ExtractedTable] = []
        any_ocr_ran = False
        can_local_roi_bordered = _accepts_kwarg(detect_bordered_tables, "gray")
        use_custom_ocr = self._has_custom_ocr_hooks()

        def _append_grid(
            grid: DetectedGrid,
            tokens: list[OcrToken],
            *,
            used_native: bool,
            filter_borderless_prose: bool = True,
        ) -> ExtractedTable | None:
            cur_rtl = self._resolve_rtl_flag(config, resolved_lang, is_rtl, effective_auto)
            prose_rej = [0]
            tbl = map_tokens_to_table(
                grid,
                tokens,
                work_page,
                table_index=len(extracted) + 1,
                backend_name=self.name,
                min_confidence=min_conf,
                implicit_rows=config.implicit_rows,
                rtl=cur_rtl,
                track_cell_confidences=not used_native,
                filter_borderless_prose=filter_borderless_prose,
                prose_rejected_out=prose_rej,
            )
            if prose_rej[0]:
                self._record_page_diag_delta("borderless_prose_rejected", prose_rej[0])
            if tbl is not None:
                extracted.append(tbl)
            return tbl

        def _run_roi_ocr(
            matched_grids: Sequence[DetectedGrid],
            rx1: int,
            ry1: int,
            rx2: int,
            ry2: int,
        ) -> tuple[list[OcrToken], int | None]:
            nonlocal any_ocr_ran
            self._check_cancelled()
            lang_cfg = self._resolve_effective_lang(config, resolved_lang, effective_auto)
            if matched_grids:
                ocr_grids: Sequence[DetectedGrid] = matched_grids
                ocr_crop_box = (
                    min(rx1, *(max(0, g.x1 - _TABLE_ROI_PAD_PX) for g in matched_grids)),
                    min(ry1, *(max(0, g.y1 - _TABLE_ROI_PAD_PX) for g in matched_grids)),
                    max(rx2, *(min(page_w, g.x2 + _TABLE_ROI_PAD_PX) for g in matched_grids)),
                    max(ry2, *(min(page_h, g.y2 + _TABLE_ROI_PAD_PX) for g in matched_grids)),
                )
            else:
                ocr_grids = [
                    DetectedGrid(
                        x1=rx1,
                        y1=ry1,
                        x2=rx2,
                        y2=ry2,
                        row_bounds=(ry1, ry2),
                        col_bounds=(rx1, rx2),
                        is_borderless=True,
                    )
                ]
                ocr_crop_box = (rx1, ry1, rx2, ry2)

            tokens = self._dispatch_selective_ocr(
                work_page,
                config,
                accelerator,
                lang_cfg,
                ocr_grids,
                detect_borderless=False,
                crop_box=ocr_crop_box,
                auto_state=effective_auto,
                orientation_probe=orientation_probe,
                use_orientation_probe=orientation_probe is not None,
                ocr_page_cache=ocr_cache,
            )
            any_ocr_ran = True
            rot_cw = orientation_probe.get("rotate_cw") if orientation_probe is not None else None
            return tokens, (
                rot_cw if isinstance(rot_cw, int) and rot_cw in (90, 180, 270) else None
            )

        def _extract_roi_tables(
            tokens: list[OcrToken],
            matched_grids: Sequence[DetectedGrid],
            rx1: int,
            ry1: int,
            rx2: int,
            ry2: int,
            *,
            is_promoted: bool,
            used_native: bool,
        ) -> tuple[int, list[DetectedGrid]]:
            added = 0
            failed_bordered: list[DetectedGrid] = []
            if not tokens:
                return 0, list(matched_grids)
            if matched_grids:
                for grid in sorted(matched_grids, key=lambda g: (g.y1, g.x1)):
                    if _append_grid(grid, tokens, used_native=used_native) is not None:
                        added += 1
                        _mark_overlapping_grids_consumed(
                            grid, vetoed_safe_grids, consumed_grid_indices
                        )
                    else:
                        failed_bordered.append(grid)
            elif config.borderless_tables:
                bl_grids = (
                    detect_borderless_tables(work_page, tokens, [])
                    if is_promoted
                    else (
                        [g]
                        if (
                            g := build_roi_scoped_table_grid(
                                tokens,
                                rx1,
                                ry1,
                                rx2,
                                ry2,
                                tight_native_gaps=used_native,
                            )
                        )
                        is not None
                        else []
                    )
                )
                for bl_grid in bl_grids:
                    if (
                        _append_grid(
                            bl_grid,
                            tokens,
                            used_native=used_native,
                            filter_borderless_prose=is_promoted,
                        )
                        is not None
                    ):
                        added += 1
                        _mark_overlapping_grids_consumed(
                            bl_grid, vetoed_safe_grids, consumed_grid_indices
                        )
            return added, failed_bordered

        roi_candidates: list[tuple[LayoutRegion, bool]] = [
            (reg, False) for reg in layout_res.tables
        ]
        if config.borderless_tables:
            for promo in _find_promoted_borderless_rois(work_gray, layout_res, effective_pics):
                roi_candidates.append((promo, True))
        roi_candidates.sort(key=lambda item: (item[0].y1, item[0].x1))

        pending_bordered_grids: list[DetectedGrid] = []
        seen_bordered_keys: set[tuple[int, int, int, int]] = set()

        def _queue_bordered_grid(grid: DetectedGrid) -> None:
            pending_bordered_grids.append(grid)
            seen_bordered_keys.add((grid.x1, grid.y1, grid.x2, grid.y2))

        for table_reg, is_promoted_text in roi_candidates:
            self._check_cancelled()
            padded = _build_padded_roi_region(table_reg, pad, page_w, page_h)
            if padded is None:
                continue
            rx1, ry1, rx2, ry2, roi_region = padded
            roi_h = ry2 - ry1

            matched_bordered: list[DetectedGrid] = []
            for g_idx, grid in enumerate(vetoed_safe_grids):
                if g_idx in consumed_grid_indices:
                    continue
                if _grid_region_coverage(
                    grid, roi_region
                ) >= _LAYOUT_GRID_MATCH_COVERAGE and is_valid_roi_bordered_grid(grid, roi_h):
                    consumed_grid_indices.add(g_idx)
                    matched_bordered.append(grid)

            if not matched_bordered and not is_promoted_text and can_local_roi_bordered:
                roi_gray = work_gray[ry1:ry2, rx1:rx2]
                local_raw = detect_bordered_tables(work_page, gray=roi_gray)
                if local_raw:
                    local_offset = [_offset_detected_grid(lg, rx1, ry1) for lg in local_raw]
                    local_filtered = filter_bordered_grids_by_layout(
                        local_offset,
                        table_regions=layout_res.tables,
                        picture_regions=effective_pics,
                    )
                    matched_bordered = [
                        lg for lg in local_filtered if is_valid_roi_bordered_grid(lg, roi_h)
                    ]

            if not matched_bordered and not config.borderless_tables:
                continue

            roi_native_tokens = (
                [tok for tok in native_tokens if rx1 <= tok.cx <= rx2 and ry1 <= tok.cy <= ry2]
                if native_tokens
                else []
            )
            native_populates_roi = use_native_layer and _roi_has_native_population(
                roi_native_tokens, matched_bordered
            )

            if native_populates_roi or (not allow_ocr and roi_native_tokens):
                roi_tokens = roi_native_tokens
                roi_used_native = True
            elif not allow_ocr:
                continue
            elif matched_bordered and not use_custom_ocr:
                for grid in sorted(matched_bordered, key=lambda g: (g.y1, g.x1)):
                    key = (grid.x1, grid.y1, grid.x2, grid.y2)
                    if key not in seen_bordered_keys:
                        _queue_bordered_grid(grid)
                    _mark_overlapping_grids_consumed(grid, vetoed_safe_grids, consumed_grid_indices)
                continue
            else:
                roi_tokens, rot_cw = _run_roi_ocr(matched_bordered, rx1, ry1, rx2, ry2)
                roi_used_native = False
                if rot_cw is not None:
                    return [], True, rot_cw

            added_tables, failed_bordered = _extract_roi_tables(
                roi_tokens,
                matched_bordered,
                rx1,
                ry1,
                rx2,
                ry2,
                is_promoted=is_promoted_text,
                used_native=roi_used_native,
            )
            # If an egret-medium Table ROI had partial/malformed native text that failed native
            # extraction, fall back to selective OCR strictly on the failed grid(s) / ROI.
            if roi_used_native and allow_ocr and not is_promoted_text:
                if failed_bordered:
                    if not use_custom_ocr:
                        for grid in sorted(failed_bordered, key=lambda g: (g.y1, g.x1)):
                            key = (grid.x1, grid.y1, grid.x2, grid.y2)
                            if key not in seen_bordered_keys:
                                _queue_bordered_grid(grid)
                            _mark_overlapping_grids_consumed(
                                grid, vetoed_safe_grids, consumed_grid_indices
                            )
                    else:
                        fallback_tokens, rot_cw = _run_roi_ocr(failed_bordered, rx1, ry1, rx2, ry2)
                        if rot_cw is not None:
                            return [], True, rot_cw
                        _extract_roi_tables(
                            fallback_tokens,
                            failed_bordered,
                            rx1,
                            ry1,
                            rx2,
                            ry2,
                            is_promoted=is_promoted_text,
                            used_native=False,
                        )
                elif not matched_bordered and added_tables == 0:
                    med_native_h = (
                        float(np.median([t.height for t in roi_native_tokens]))
                        if roi_native_tokens
                        else 0.0
                    )
                    raw_roi_h = max(0.0, float(table_reg.y2 - table_reg.y1))
                    if raw_roi_h >= max(24.0, 1.9 * med_native_h) and _has_unexplained_roi_ink(
                        work_gray, rx1, ry1, rx2, ry2, roi_native_tokens
                    ):
                        fallback_tokens, rot_cw = _run_roi_ocr([], rx1, ry1, rx2, ry2)
                        if rot_cw is not None:
                            return [], True, rot_cw
                        _extract_roi_tables(
                            fallback_tokens,
                            [],
                            rx1,
                            ry1,
                            rx2,
                            ry2,
                            is_promoted=is_promoted_text,
                            used_native=False,
                        )

        # Asymmetric safety net: extract valid non-picture bordered grids missed by layout.
        for g_idx, grid in enumerate(vetoed_safe_grids):
            if g_idx in consumed_grid_indices or grid.num_rows < 2:
                continue
            grid_has_native = (
                use_native_layer and _count_populated_grid_cells(grid, native_tokens) >= 2
            )
            if grid_has_native or (not allow_ocr and native_tokens):
                if native_tokens:
                    _append_grid(grid, native_tokens, used_native=True)
            elif allow_ocr:
                key = (grid.x1, grid.y1, grid.x2, grid.y2)
                if key not in seen_bordered_keys:
                    _queue_bordered_grid(grid)

        # Run ONE batched selective OCR pass for all unpopulated bordered grids on the page so
        # multi-table pages share one Det/Rec pass and preserve >=65% full-page adaptive scaling.
        if pending_bordered_grids:
            self._check_cancelled()
            lang_cfg = self._resolve_effective_lang(config, resolved_lang, effective_auto)
            crop_box = (
                _compute_table_union_crop(pending_bordered_grids, page_w, page_h, force=True)
                if use_custom_ocr
                else None
            )
            batched_tokens = self._dispatch_selective_ocr(
                work_page,
                config,
                accelerator,
                lang_cfg,
                pending_bordered_grids,
                detect_borderless=False,
                crop_box=crop_box,
                auto_state=effective_auto,
                orientation_probe=orientation_probe,
                use_orientation_probe=orientation_probe is not None,
                ocr_page_cache=ocr_cache,
            )
            any_ocr_ran = True
            if orientation_probe is not None:
                rot_cw = orientation_probe.get("rotate_cw")
                if isinstance(rot_cw, int) and rot_cw in (90, 180, 270):
                    return [], True, rot_cw
            if batched_tokens:
                for grid in sorted(pending_bordered_grids, key=lambda g: (g.y1, g.x1)):
                    _append_grid(grid, batched_tokens, used_native=False)

        if extracted:
            extracted.sort(
                key=lambda t: (
                    t.bbox.y1 if t.bbox else float(t.table_index_on_page),
                    t.bbox.x1 if t.bbox else 0.0,
                )
            )
            for idx, tbl in enumerate(extracted, start=1):
                tbl.table_index_on_page = idx
            if use_native_layer and native_tokens and layout_res.captions:
                _attach_external_captions(
                    extracted,
                    layout_res.captions,
                    native_tokens,
                    page_w,
                    page_h,
                    rtl=self._resolve_rtl_flag(config, resolved_lang, is_rtl, effective_auto),
                )

        return extracted, any_ocr_ran, None

    def _run_ocr_orientation_fallback(
        self,
        work_page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        layout_res: PageLayoutResult,
        bordered_grids: Sequence[DetectedGrid],
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
        layout_used: list[bool],
    ) -> tuple[list[ExtractedTable], bool]:
        """Fallback OCR `orientation_probe` when `doc_ori` confidence < 0.70 & 0 layout tables."""
        if not bordered_grids and not config.borderless_tables:
            return [], False

        orientation_probe: dict[str, Any] = {}
        ocr_page = (
            replace(work_page, has_native_text=False, native_tokens=None)
            if (work_page.has_native_text or work_page.native_tokens is not None)
            else work_page
        )
        tokens, used_native = self._get_page_tokens(
            ocr_page,
            config,
            accelerator,
            resolved_lang,
            list(bordered_grids),
            auto_state=effective_auto,
            orientation_probe=orientation_probe,
        )
        rot_cw = orientation_probe.get("rotate_cw")
        if isinstance(rot_cw, int) and rot_cw in (90, 180, 270):
            return self._finish_after_probe_rotation(
                work_page,
                rot_cw,
                config,
                accelerator,
                allow_ocr=True,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=effective_auto,
                layout_used=layout_used,
            )

        fallback_tables: list[ExtractedTable] = []
        if tokens:
            effective_pics = _filter_effective_pictures(
                layout_res.pictures, work_page.width, work_page.height
            )
            safe_grids = [
                g
                for g in filter_bordered_grids_by_layout(
                    bordered_grids,
                    table_regions=layout_res.tables,
                    picture_regions=effective_pics,
                )
                if g.num_rows >= 2
            ]
            if config.borderless_tables:
                bl_candidates = detect_borderless_tables(work_page, tokens, safe_grids)
                if bl_candidates:
                    safe_grids.extend(
                        filter_bordered_grids_by_layout(
                            bl_candidates,
                            table_regions=layout_res.tables,
                            picture_regions=effective_pics,
                        )
                    )
            if safe_grids:
                min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
                rtl_flag = self._resolve_rtl_flag(config, resolved_lang, is_rtl, effective_auto)
                for grid in sorted(safe_grids, key=lambda g: (g.y1, g.x1)):
                    prose_rej = [0]
                    tbl = map_tokens_to_table(
                        grid,
                        tokens,
                        work_page,
                        table_index=len(fallback_tables) + 1,
                        backend_name=self.name,
                        min_confidence=min_conf,
                        implicit_rows=config.implicit_rows,
                        rtl=rtl_flag,
                        track_cell_confidences=not used_native,
                        prose_rejected_out=prose_rej,
                    )
                    if prose_rej[0]:
                        self._record_page_diag_delta("borderless_prose_rejected", prose_rej[0])
                    if tbl is not None:
                        fallback_tables.append(tbl)

        if not fallback_tables and config.borderless_tables and not layout_res.tables:
            zero_tables = self._extract_zero_table_borderless_fallback(
                work_page,
                _get_page_gray(work_page),
                config,
                accelerator,
                layout_res,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=effective_auto,
            )
            if zero_tables:
                return zero_tables, False

        return fallback_tables, used_native

    def _finish_after_probe_rotation(
        self,
        work_page: PageImage,
        rot_cw: int,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        allow_ocr: bool,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
        layout_used: list[bool],
    ) -> tuple[list[ExtractedTable], bool]:
        self._check_cancelled()
        self._reset_page_diagnostics()
        rot_page = self._rotate_and_deskew_page(work_page, rot_cw, config)
        rot_gray = _get_page_gray(rot_page)
        detector = self._get_layout_detector(config, accelerator)
        rot_layout = self._detect_page_layout(detector, rot_page, config, layout_used)
        rot_grids = _detect_bordered_tables_compat(rot_page, gray=rot_gray)
        extracted, any_ocr, _ = self._extract_layout_regions_and_grids(
            rot_page,
            rot_gray,
            config,
            accelerator,
            rot_layout,
            rot_grids,
            use_native_layer=False,
            allow_ocr=allow_ocr,
            resolved_lang=resolved_lang,
            is_rtl=is_rtl,
            effective_auto=effective_auto,
            orientation_probe=None,
        )
        _ = any_ocr
        if not extracted and allow_ocr and config.borderless_tables and not rot_layout.tables:
            extracted = self._extract_zero_table_borderless_fallback(
                rot_page,
                rot_gray,
                config,
                accelerator,
                rot_layout,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=effective_auto,
            )
        return extracted, (not allow_ocr)

    def _extract_zero_table_borderless_fallback(
        self,
        work_page: PageImage,
        work_gray: np.ndarray,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        layout_res: PageLayoutResult,
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
    ) -> list[ExtractedTable]:
        """Guarded fallback when primary layout + bordered detection yield 0 tables on a scan/image.

        Recovers 2-column receipts/invoices, mobile app lists (`document_index` / stacked cards),
        horizontally split `text` columns, and shadowed desk photos while keeping high-confidence
        charts, flowcharts, and 2-column wrapped prose at 0 tables.
        """
        if not config.borderless_tables or layout_res.tables:
            return []

        page_w, page_h = work_page.width, work_page.height
        page_area = float(max(1, page_w * page_h))
        effective_pics = _filter_effective_pictures(layout_res.pictures, page_w, page_h)
        has_large_chart_picture = any(
            p.score >= 0.65 and (max(0.0, p.x2 - p.x1) * max(0.0, p.y2 - p.y1)) >= 0.12 * page_area
            for p in effective_pics
        )
        has_doc_chart_context = has_large_chart_picture and any(
            r.label in ("caption", "section_header") for r in layout_res.regions
        )
        allow_pic_overlap = not has_doc_chart_context

        fallback_rois = _find_zero_table_fallback_rois(
            work_gray,
            layout_res,
            effective_pics,
            allow_picture_overlap=allow_pic_overlap,
        )

        # Unified layout-blind fallbacks (identical flow for scanned PDFs and standalone images):
        # 1. Catch-all full-frame `picture`-only photo (handheld desk photo or Scan-to-PDF).
        # 2. Sparse-layout missed-body scan (<8% non-picture coverage, <=8 non-picture boxes,
        #    0 large pictures, 0 tall prose blocks — e.g., aged invoices where only header/footer
        #    were tagged).
        # 3. Moderate-confidence `picture` or full-page CC-validated borderless table fallback.
        if not fallback_rois and not has_doc_chart_context:
            high_chart_pics = [p for p in effective_pics if p.score >= 0.78]
            non_pic_regions = [r for r in layout_res.regions if r.label != "picture"]
            full_reg = LayoutRegion("image", 1.0, 0.0, 0.0, float(page_w), float(page_h))
            if not high_chart_pics:
                has_full_frame_photo_picture = bool(layout_res.pictures) and not effective_pics
                has_non_picture_region = bool(non_pic_regions)
                tall_text_count = sum(
                    1
                    for r in non_pic_regions
                    if r.label == "text" and (r.y2 - r.y1) >= 0.08 * float(page_h)
                )
                non_pic_coverage = (
                    sum(max(0.0, r.x2 - r.x1) * max(0.0, r.y2 - r.y1) for r in non_pic_regions)
                    / page_area
                )
                max_pic_area_ratio = max(
                    (
                        (max(0.0, p.x2 - p.x1) * max(0.0, p.y2 - p.y1)) / page_area
                        for p in effective_pics
                    ),
                    default=0.0,
                )
                is_sparse_missed_body = (
                    bool(layout_res.regions)
                    and max_pic_area_ratio < 0.08
                    and tall_text_count == 0
                    and non_pic_coverage < 0.08
                    and len(non_pic_regions) <= 8
                    and _has_substantial_unlabeled_ink(work_gray, layout_res.regions)
                )
                if (has_full_frame_photo_picture and not has_non_picture_region) or (
                    is_sparse_missed_body
                ):
                    fallback_rois.append(full_reg)
                else:
                    for pic in sorted(effective_pics, key=lambda r: r.score, reverse=True):
                        pic_area = max(0.0, pic.x2 - pic.x1) * max(0.0, pic.y2 - pic.y1)
                        if pic_area >= 0.15 * page_area and _region_has_borderless_table_layout(
                            work_gray, pic, min_cols=2, require_compact_col=True
                        ):
                            fallback_rois.append(pic)
                            break
                    if not fallback_rois and _region_has_borderless_table_layout(
                        work_gray, full_reg, min_cols=2, require_compact_col=True
                    ):
                        fallback_rois.append(full_reg)
            elif not non_pic_regions:
                # Standalone image/page whose ONLY layout detection is `picture` (e.g. a small
                # cropped table screenshot with zero surrounding document text/captions/headers):
                # allow CC-validated borderless table recovery while tagging the ROI as `"image"`
                # so downstream extraction requires strict `detect_borderless_tables` (never the
                # looser `build_roi_scoped_table_grid`, guarding against cropped flowchart FPs).
                for pic in sorted(effective_pics, key=lambda r: r.score, reverse=True):
                    pic_area = max(0.0, pic.x2 - pic.x1) * max(0.0, pic.y2 - pic.y1)
                    if pic_area >= 0.15 * page_area and _region_has_borderless_table_layout(
                        work_gray, pic, min_cols=2, require_compact_col=True
                    ):
                        fallback_rois.append(
                            LayoutRegion("image", pic.score, pic.x1, pic.y1, pic.x2, pic.y2)
                        )
                        break
                if not fallback_rois and _region_has_borderless_table_layout(
                    work_gray, full_reg, min_cols=2, require_compact_col=True
                ):
                    fallback_rois.append(full_reg)

        if not fallback_rois:
            return []

        self._record_zero_table_fallback()
        pad = max(_LAYOUT_ROI_MIN_PAD_PX, round(_LAYOUT_ROI_PAD_RATIO * min(page_w, page_h)))
        min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
        ocr_cache: list[tuple[PageImage, float, float, float, float]] = []
        extracted: list[ExtractedTable] = []

        for reg in fallback_rois:
            self._check_cancelled()
            padded = _build_padded_roi_region(reg, pad, page_w, page_h)
            if padded is None:
                continue
            rx1, ry1, rx2, ry2, _ = padded
            lang_cfg = self._resolve_effective_lang(config, resolved_lang, effective_auto)
            roi_grid = DetectedGrid(
                x1=rx1,
                y1=ry1,
                x2=rx2,
                y2=ry2,
                row_bounds=(ry1, ry2),
                col_bounds=(rx1, rx2),
                is_borderless=True,
            )
            roi_tokens = self._dispatch_selective_ocr(
                work_page,
                config,
                accelerator,
                lang_cfg,
                [roi_grid],
                detect_borderless=False,
                crop_box=(rx1, ry1, rx2, ry2),
                auto_state=effective_auto,
                orientation_probe=None,
                use_orientation_probe=False,
                ocr_page_cache=ocr_cache,
            )
            if len(roi_tokens) < 4:
                continue
            bl_grids = detect_borderless_tables(work_page, roi_tokens, [])
            if not bl_grids and reg.label not in ("image", "code"):
                scoped = build_roi_scoped_table_grid(roi_tokens, rx1, ry1, rx2, ry2)
                if scoped is not None and scoped.num_rows >= 3 and scoped.num_cols >= 2:
                    bl_grids = [scoped]
            cur_rtl = self._resolve_rtl_flag(config, resolved_lang, is_rtl, effective_auto)
            for bl_grid in bl_grids:
                prose_rej = [0]
                tbl = map_tokens_to_table(
                    bl_grid,
                    roi_tokens,
                    work_page,
                    table_index=len(extracted) + 1,
                    backend_name=self.name,
                    min_confidence=min_conf,
                    implicit_rows=config.implicit_rows,
                    rtl=cur_rtl,
                    track_cell_confidences=True,
                    filter_borderless_prose=True,
                    prose_rejected_out=prose_rej,
                )
                if prose_rej[0]:
                    self._record_page_diag_delta("borderless_prose_rejected", prose_rej[0])
                if tbl is not None:
                    extracted.append(tbl)

        if extracted:
            extracted.sort(
                key=lambda t: (
                    t.bbox.y1 if t.bbox else float(t.table_index_on_page),
                    t.bbox.x1 if t.bbox else 0.0,
                )
            )
            for idx, tbl in enumerate(extracted, start=1):
                tbl.table_index_on_page = idx
        return extracted

    def _extract_oriented_layout_and_fallback(
        self,
        work_page: PageImage,
        work_gray: np.ndarray,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        detector: Any,
        layout_res: PageLayoutResult,
        bordered_grids: Sequence[DetectedGrid],
        *,
        use_native_layer: bool,
        allow_ocr: bool,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
        layout_used: list[bool],
        ori_confident: bool,
        ori_needs_verify: bool,
        rotated_initially: bool,
        allow_zero_table_fallback: bool,
        orig_page_raw: PageImage | None = None,
        orig_preprocess: bool = False,
        orig_gray: np.ndarray | None = None,
        orig_layout: PageLayoutResult | None = None,
        orig_grids: Sequence[DetectedGrid] | None = None,
        orig_use_native: bool = False,
        orig_allow_zero_table_fallback: bool = True,
    ) -> tuple[list[ExtractedTable], bool]:
        """Shared Category 3/4 extraction, OCR probe rotation, 0° verification, and fallback."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        bound_local_orient = getattr(tls, "page_ocr_orient", None) is None
        if bound_local_orient:
            tls.page_ocr_orient = _OcrOrientationStats()
        try:
            probe: dict[str, Any] | None = (
                {}
                if (
                    config.auto_rotate
                    and ((not ori_confident and work_page.rotation_angle == 0) or ori_needs_verify)
                )
                else None
            )
            rot_auto = (
                _clone_tentative_auto_state(effective_auto) if rotated_initially else effective_auto
            )
            tentative_auto = rot_auto
            extracted, any_ocr_ran, rot_cw = self._extract_layout_regions_and_grids(
                work_page,
                work_gray,
                config,
                accelerator,
                layout_res,
                bordered_grids,
                use_native_layer=use_native_layer,
                allow_ocr=allow_ocr,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=rot_auto,
                orientation_probe=probe,
            )
            probe_ran_fallback = False
            effective_rot_angle = work_page.rotation_angle
            if rot_cw is not None:
                probe_can_fallback = (
                    rotated_initially and (work_page.rotation_angle + rot_cw) % 360 != 0
                )
                probe_auto = (
                    _clone_tentative_auto_state(effective_auto)
                    if probe_can_fallback
                    else effective_auto
                )
                probe_tables, probe_used_native = self._finish_after_probe_rotation(
                    work_page,
                    rot_cw,
                    config,
                    accelerator,
                    allow_ocr=allow_ocr,
                    resolved_lang=resolved_lang,
                    is_rtl=is_rtl,
                    effective_auto=probe_auto,
                    layout_used=layout_used,
                )
                if probe_tables or not probe_can_fallback:
                    _commit_tentative_auto_state(effective_auto, probe_auto)
                    return probe_tables, probe_used_native
                probe_ran_fallback = True
                effective_rot_angle = (work_page.rotation_angle + rot_cw) % 360
                tentative_auto = probe_auto
                extracted = []
                any_ocr_ran = True

            sideways_misoriented = (
                rotated_initially
                and orig_page_raw is not None
                and effective_rot_angle in (90, 270)
                and self._ocr_tokens_predominantly_vertical()
            )

            if extracted and not sideways_misoriented:
                _commit_tentative_auto_state(effective_auto, tentative_auto)
                used_native = (not allow_ocr) or (use_native_layer and not any_ocr_ran)
                return extracted, used_native

            # If doc_ori rotated the page and layout/extraction yielded 0 tables — or a 90°/270°
            # turn produced predominantly vertical OCR tokens — verify the original upright 0° page
            # first before committing the sideways result.
            if (
                rotated_initially
                and (not extracted or sideways_misoriented)
                and orig_page_raw is not None
            ):
                self._check_cancelled()
                rot_diag_snapshot = self._snapshot_page_diagnostics()
                self._reset_page_diagnostics()
                orig_auto = _clone_tentative_auto_state(effective_auto)

                orig_page = (
                    preprocess_page(orig_page_raw, deskew=config.deskew, denoise=config.denoise)
                    if orig_preprocess
                    else orig_page_raw
                )
                eff_orig_gray = orig_gray if orig_gray is not None else _get_page_gray(orig_page)
                eff_orig_layout: PageLayoutResult | None = orig_layout
                orig_ocr = False
                orig_is_blank = _is_blank_page_gray(eff_orig_gray)
                if orig_layout is not None or not orig_is_blank:
                    if eff_orig_layout is None:
                        eff_orig_layout = self._detect_page_layout(
                            detector, orig_page, config, layout_used
                        )
                    else:
                        self._record_page_layout_labels(eff_orig_layout)
                    eff_orig_grids = (
                        orig_grids
                        if orig_grids is not None
                        else _detect_bordered_tables_compat(orig_page, gray=eff_orig_gray)
                    )
                    orig_extracted, orig_ocr, _orig_rot = self._extract_layout_regions_and_grids(
                        orig_page,
                        eff_orig_gray,
                        config,
                        accelerator,
                        eff_orig_layout,
                        eff_orig_grids,
                        use_native_layer=orig_use_native,
                        allow_ocr=allow_ocr,
                        resolved_lang=resolved_lang,
                        is_rtl=is_rtl,
                        effective_auto=orig_auto,
                        orientation_probe=None,
                    )
                    if orig_extracted and not self._ocr_tokens_predominantly_vertical():
                        _commit_tentative_auto_state(effective_auto, orig_auto)
                        self._record_processed_page(orig_page)
                        self._record_rotated_page(orig_page)
                        used_native = (not allow_ocr) or (orig_use_native and not orig_ocr)
                        return orig_extracted, used_native

                orig_diag_snapshot = self._snapshot_page_diagnostics()
                deferred_sideways_fallback: list[ExtractedTable] | None = None
                if (
                    not probe_ran_fallback
                    and not sideways_misoriented
                    and not extracted
                    and allow_zero_table_fallback
                    and allow_ocr
                    and config.borderless_tables
                    and not layout_res.tables
                ):
                    self._restore_page_diagnostics(rot_diag_snapshot)
                    rot_fallback = self._extract_zero_table_borderless_fallback(
                        work_page,
                        work_gray,
                        config,
                        accelerator,
                        layout_res,
                        resolved_lang=resolved_lang,
                        is_rtl=is_rtl,
                        effective_auto=tentative_auto,
                    )
                    fb_sideways = (
                        work_page.rotation_angle in (90, 270)
                        and self._ocr_tokens_predominantly_vertical()
                    )
                    if rot_fallback and not fb_sideways:
                        _commit_tentative_auto_state(effective_auto, tentative_auto)
                        return rot_fallback, False
                    if rot_fallback:
                        deferred_sideways_fallback = rot_fallback
                    rot_diag_snapshot = self._snapshot_page_diagnostics()

                if (
                    eff_orig_layout is not None
                    and not orig_is_blank
                    and orig_allow_zero_table_fallback
                    and allow_ocr
                    and config.borderless_tables
                    and not eff_orig_layout.tables
                ):
                    self._restore_page_diagnostics(orig_diag_snapshot)
                    orig_fallback = self._extract_zero_table_borderless_fallback(
                        orig_page,
                        eff_orig_gray,
                        config,
                        accelerator,
                        eff_orig_layout,
                        resolved_lang=resolved_lang,
                        is_rtl=is_rtl,
                        effective_auto=orig_auto,
                    )
                    orig_diag_snapshot = self._snapshot_page_diagnostics()
                    orig_ocr = orig_ocr or orig_diag_snapshot[1]
                    if orig_fallback and not self._ocr_tokens_predominantly_vertical():
                        _commit_tentative_auto_state(effective_auto, orig_auto)
                        self._record_processed_page(orig_page)
                        self._record_rotated_page(orig_page)
                        return orig_fallback, False

                if deferred_sideways_fallback is not None:
                    extracted = deferred_sideways_fallback
                    any_ocr_ran = True

                rot_is_sideways_vertical = (
                    effective_rot_angle in (90, 270)
                    and rot_diag_snapshot[3].predominantly_vertical()
                )
                if extracted or (not orig_ocr and not rot_is_sideways_vertical):
                    self._restore_page_diagnostics(rot_diag_snapshot)
                    _commit_tentative_auto_state(effective_auto, tentative_auto)
                    used_native = (not allow_ocr) or (
                        use_native_layer and not any_ocr_ran and not rot_diag_snapshot[1]
                    )
                    return extracted, used_native

                _commit_tentative_auto_state(effective_auto, orig_auto)
                self._record_processed_page(orig_page)
                self._record_rotated_page(orig_page)
                self._restore_page_diagnostics(orig_diag_snapshot)
                used_native = (not allow_ocr) or (orig_use_native and not orig_ocr)
                return extracted, used_native

            if (
                allow_zero_table_fallback
                and allow_ocr
                and config.borderless_tables
                and not layout_res.tables
            ):
                fallback_extracted = self._extract_zero_table_borderless_fallback(
                    work_page,
                    work_gray,
                    config,
                    accelerator,
                    layout_res,
                    resolved_lang=resolved_lang,
                    is_rtl=is_rtl,
                    effective_auto=tentative_auto,
                )
                if fallback_extracted:
                    _commit_tentative_auto_state(effective_auto, tentative_auto)
                    return fallback_extracted, False
                _, fallback_ocr_ran, _, _ = self._snapshot_page_diagnostics()
                any_ocr_ran = any_ocr_ran or fallback_ocr_ran
            used_native = (not allow_ocr) or (use_native_layer and not any_ocr_ran)
            return extracted, used_native
        finally:
            if bound_local_orient:
                tls.page_ocr_orient = None

    def _extract_scanned_with_layout(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        allow_ocr: bool,
        resolved_lang: ResolvedRapidOCRLanguage | None,
        is_rtl: bool | None,
        effective_auto: AutoLangState | None,
        preprocess: bool,
        layout_used: list[bool],
        already_preprocessed: bool = False,
    ) -> tuple[list[ExtractedTable], bool]:
        """Category 4 (Scanned PDF / Image): blank -> doc_ori -> deskew -> egret -> ROI extract."""
        work_page = page
        if not already_preprocessed:
            raw_gray = _get_page_gray(work_page)
            if _is_blank_page_gray(raw_gray):
                if preprocess:
                    self._record_processed_page(work_page)
                return [], (not allow_ocr)

        if not allow_ocr:
            if preprocess and not already_preprocessed:
                work_page = preprocess_page(work_page, deskew=config.deskew, denoise=config.denoise)
                self._record_processed_page(work_page)
            return [], True

        ori_confident = True
        rotated_initially = False
        ori_needs_verify = False
        if config.auto_rotate and work_page.rotation_angle == 0:
            ori_clf = self._get_orientation_classifier(config, accelerator)
            pred = ori_clf.predict(_page_to_rgb_array(work_page))
            if pred.confidence >= ORI_CONFIDENCE_THRESHOLD:
                ori_confident = True
                if pred.angle_deg != 0 and pred.rotate_cw_to_upright in (90, 180, 270):
                    work_page = _rotate_page_image(work_page, pred.rotate_cw_to_upright)
                    rotated_initially = True
                    if pred.confidence < _ORI_ROTATE_HIGH_CONF_THRESHOLD:
                        ori_needs_verify = True
            else:
                ori_confident = False

        if preprocess:
            work_page = preprocess_page(work_page, deskew=config.deskew, denoise=config.denoise)
            self._record_processed_page(work_page)
        elif rotated_initially:
            if config.deskew:
                work_page = _deskew_only_page(work_page)
            self._record_processed_page(work_page)

        if rotated_initially:
            self._record_rotated_page(work_page)

        work_gray = _get_page_gray(work_page)
        if _is_blank_page_gray(work_gray):
            return [], False

        self._check_cancelled()
        detector = self._get_layout_detector(config, accelerator)
        layout_res = self._detect_page_layout(detector, work_page, config, layout_used)
        bordered_grids = _detect_bordered_tables_compat(work_page, gray=work_gray)
        has_promoted_rois = config.borderless_tables and bool(
            _find_promoted_borderless_rois(
                work_gray,
                layout_res,
                _filter_effective_pictures(layout_res.pictures, work_page.width, work_page.height),
            )
        )

        if (
            not layout_res.tables
            and not has_promoted_rois
            and not ori_confident
            and config.auto_rotate
            and allow_ocr
            and work_page.rotation_angle == 0
        ):
            return self._run_ocr_orientation_fallback(
                work_page,
                config,
                accelerator,
                layout_res,
                bordered_grids,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=effective_auto,
                layout_used=layout_used,
            )

        return self._extract_oriented_layout_and_fallback(
            work_page,
            work_gray,
            config,
            accelerator,
            detector,
            layout_res,
            bordered_grids,
            use_native_layer=False,
            allow_ocr=allow_ocr,
            resolved_lang=resolved_lang,
            is_rtl=is_rtl,
            effective_auto=effective_auto,
            layout_used=layout_used,
            ori_confident=ori_confident,
            ori_needs_verify=ori_needs_verify,
            rotated_initially=rotated_initially,
            allow_zero_table_fallback=True,
            orig_page_raw=page,
            orig_preprocess=preprocess,
            orig_use_native=False,
            orig_allow_zero_table_fallback=True,
        )

    def _extract_with_layout_flow(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
        is_rtl: bool | None = None,
        auto_state: AutoLangState | None = None,
        preprocess: bool = False,
        layout_used: list[bool],
    ) -> tuple[list[ExtractedTable], bool]:
        """Run Unified Option B gating, doc_ori-before-deskew, egret-medium, and ROI fusion."""
        allow_ocr = config.text_source != "native"
        use_native_layer = config.text_source != "ocr" and bool(
            page.has_native_text and page.native_tokens
        )
        if not allow_ocr and not use_native_layer:
            if preprocess:
                if _is_blank_page_gray(_get_page_gray(page)):
                    self._record_processed_page(page)
                else:
                    work_page = preprocess_page(page, deskew=config.deskew, denoise=config.denoise)
                    self._record_processed_page(work_page)
            return [], True

        effective_auto = (
            auto_state
            if auto_state is not None
            else (AutoLangState() if is_auto_language(config.ocr_lang) else None)
        )

        # Category 1 & 2: Pure-digital native PDF page.
        if use_native_layer and page.source_mode == "render" and not page.has_raster_scan:
            work_page = (
                preprocess_page(page, deskew=config.deskew, denoise=config.denoise)
                if preprocess
                else page
            )
            if preprocess:
                self._record_processed_page(work_page)

            work_gray = _get_page_gray(work_page)
            native_tokens = list(work_page.native_tokens or ())
            bordered_grids = _detect_bordered_tables_compat(work_page, gray=work_gray)

            if not self._should_run_digital_layout(
                work_page, config, bordered_grids, native_tokens, gray=work_gray
            ):
                if not bordered_grids:
                    return [], True
                min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
                rtl_flag = self._resolve_rtl_flag(config, resolved_lang, is_rtl, effective_auto)
                fast_tables: list[ExtractedTable] = []
                for grid in sorted(bordered_grids, key=lambda g: (g.y1, g.x1)):
                    tbl = map_tokens_to_table(
                        grid,
                        native_tokens,
                        work_page,
                        table_index=len(fast_tables) + 1,
                        backend_name=self.name,
                        min_confidence=min_conf,
                        implicit_rows=config.implicit_rows,
                        rtl=rtl_flag,
                        track_cell_confidences=False,
                    )
                    if tbl is not None:
                        fast_tables.append(tbl)
                return fast_tables, True

            self._check_cancelled()
            detector = self._get_layout_detector(config, accelerator)
            layout_res = self._detect_page_layout(detector, work_page, config, layout_used)
            extracted, any_ocr_ran, _ = self._extract_layout_regions_and_grids(
                work_page,
                work_gray,
                config,
                accelerator,
                layout_res,
                bordered_grids,
                use_native_layer=True,
                allow_ocr=allow_ocr,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=effective_auto,
                orientation_probe=None,
            )
            used_native = (not allow_ocr) or (not any_ocr_ran)
            return extracted, used_native

        # Category 3: Hybrid native text + raster scan.
        if use_native_layer:
            work_page = (
                preprocess_page(page, deskew=config.deskew, denoise=config.denoise)
                if preprocess
                else page
            )
            if preprocess:
                self._record_processed_page(work_page)

            # If deskewing a tilted stamped scan invalidated native text coordinates, treat as
            # an already-preprocessed upright scan (short-circuiting when OCR is disabled).
            if not (work_page.has_native_text and work_page.native_tokens):
                if not allow_ocr:
                    return [], True
                return self._extract_scanned_with_layout(
                    work_page,
                    config,
                    accelerator,
                    allow_ocr=allow_ocr,
                    resolved_lang=resolved_lang,
                    is_rtl=is_rtl,
                    effective_auto=effective_auto,
                    preprocess=False,
                    layout_used=layout_used,
                    already_preprocessed=True,
                )

            work_gray = _get_page_gray(work_page)
            native_tokens = list(work_page.native_tokens or ())
            self._check_cancelled()
            detector = self._get_layout_detector(config, accelerator)
            layout_res = self._detect_page_layout(detector, work_page, config, layout_used)
            bordered_grids = _detect_bordered_tables_compat(work_page, gray=work_gray)
            vetoed_grids = filter_bordered_grids_by_layout(
                bordered_grids,
                table_regions=layout_res.tables,
                picture_regions=_filter_effective_pictures(
                    layout_res.pictures, work_page.width, work_page.height
                ),
            )

            roi_pad = max(
                _LAYOUT_ROI_MIN_PAD_PX,
                round(_LAYOUT_ROI_PAD_RATIO * min(work_page.width, work_page.height)),
            )
            has_native_table_roi = False
            for reg in layout_res.tables:
                padded = _build_padded_roi_region(reg, roi_pad, work_page.width, work_page.height)
                if padded is None:
                    continue
                rx1, ry1, rx2, ry2, roi_region = padded
                roi_native_tokens = [
                    tok for tok in native_tokens if rx1 <= tok.cx <= rx2 and ry1 <= tok.cy <= ry2
                ]
                roi_grids = [
                    g
                    for g in vetoed_grids
                    if _grid_region_coverage(g, roi_region) >= _LAYOUT_GRID_MATCH_COVERAGE
                ]
                if _roi_has_native_population(roi_native_tokens, roi_grids):
                    has_native_table_roi = True
                    break
            has_native_grid = any(
                _count_populated_grid_cells(g, native_tokens) >= 2 for g in vetoed_grids
            )
            has_native_populated_table = has_native_table_roi or has_native_grid

            ori_confident = True
            ori_needs_verify = False
            rotated_initially = False
            orig_page = work_page
            orig_gray = work_gray
            orig_layout = layout_res
            orig_grids = bordered_grids
            orig_use_native = use_native_layer
            if (
                not has_native_populated_table
                and config.auto_rotate
                and work_page.rotation_angle == 0
                and allow_ocr
            ):
                ori_clf = self._get_orientation_classifier(config, accelerator)
                pred = ori_clf.predict(_page_to_rgb_array(work_page))
                if pred.confidence >= ORI_CONFIDENCE_THRESHOLD:
                    ori_confident = True
                    if pred.angle_deg != 0 and pred.rotate_cw_to_upright in (90, 180, 270):
                        self._reset_page_diagnostics()
                        work_page = self._rotate_and_deskew_page(
                            work_page, pred.rotate_cw_to_upright, config
                        )
                        rotated_initially = True
                        if pred.confidence < _ORI_ROTATE_HIGH_CONF_THRESHOLD:
                            ori_needs_verify = True
                        work_gray = _get_page_gray(work_page)
                        self._check_cancelled()
                        layout_res = self._detect_page_layout(
                            detector, work_page, config, layout_used
                        )
                        bordered_grids = _detect_bordered_tables_compat(work_page, gray=work_gray)
                        use_native_layer = False
                else:
                    ori_confident = False

            if (
                not ori_confident
                and config.auto_rotate
                and work_page.rotation_angle == 0
                and allow_ocr
                and not layout_res.tables
                and not vetoed_grids
                and len(native_tokens) < 12
            ):
                return self._run_ocr_orientation_fallback(
                    work_page,
                    config,
                    accelerator,
                    layout_res,
                    bordered_grids,
                    resolved_lang=resolved_lang,
                    is_rtl=is_rtl,
                    effective_auto=effective_auto,
                    layout_used=layout_used,
                )

            return self._extract_oriented_layout_and_fallback(
                work_page,
                work_gray,
                config,
                accelerator,
                detector,
                layout_res,
                bordered_grids,
                use_native_layer=use_native_layer,
                allow_ocr=allow_ocr,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                effective_auto=effective_auto,
                layout_used=layout_used,
                ori_confident=ori_confident,
                ori_needs_verify=ori_needs_verify,
                rotated_initially=rotated_initially,
                allow_zero_table_fallback=not has_native_populated_table,
                orig_page_raw=orig_page,
                orig_preprocess=False,
                orig_gray=orig_gray,
                orig_layout=orig_layout,
                orig_grids=orig_grids,
                orig_use_native=orig_use_native,
                orig_allow_zero_table_fallback=not has_native_populated_table,
            )

        # Category 4: Scanned PDF / Image (or forced `text_source="ocr"`).
        return self._extract_scanned_with_layout(
            page,
            config,
            accelerator,
            allow_ocr=allow_ocr,
            resolved_lang=resolved_lang,
            is_rtl=is_rtl,
            effective_auto=effective_auto,
            preprocess=preprocess,
            layout_used=layout_used,
        )

    def _extract_with_context(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
        is_rtl: bool | None = None,
        auto_state: AutoLangState | None = None,
    ) -> tuple[list[ExtractedTable], bool]:
        """Extract tables from one page reusing optional pre-resolved language metadata."""
        tls = getattr(self, "_tls", None)
        preprocess = bool(getattr(tls, "defer_preprocess", False)) if tls is not None else False
        layout_pages_out: list[int] | None = (
            getattr(tls, "layout_pages_out", None) if tls is not None else None
        )
        label_counts_out: dict[str, int] | None = (
            getattr(tls, "layout_label_counts_out", None) if tls is not None else None
        )
        ocr_invoked_out: list[int] | None = (
            getattr(tls, "ocr_invoked_pages_out", None) if tls is not None else None
        )
        diagnostics_out: dict[str, int] | None = (
            getattr(tls, "diagnostics_out", None) if tls is not None else None
        )
        page_labels: dict[str, int] = {}
        page_ocr_invoked = [False]
        page_diag: dict[str, int] = {}
        page_ocr_orient = _OcrOrientationStats()
        prev_page_labels = getattr(tls, "page_layout_labels", None) if tls is not None else None
        prev_page_ocr = getattr(tls, "page_ocr_invoked", None) if tls is not None else None
        prev_page_diag = getattr(tls, "page_diagnostics", None) if tls is not None else None
        prev_page_orient = getattr(tls, "page_ocr_orient", None) if tls is not None else None
        if tls is not None:
            tls.page_layout_labels = page_labels
            tls.page_ocr_invoked = page_ocr_invoked
            tls.page_diagnostics = page_diag
            tls.page_ocr_orient = page_ocr_orient
        layout_used = [False]
        try:
            tables, used_native = self._extract_with_layout_flow(
                page,
                config,
                accelerator,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                auto_state=auto_state,
                preprocess=preprocess,
                layout_used=layout_used,
            )
        finally:
            if tls is not None:
                tls.page_layout_labels = prev_page_labels
                tls.page_ocr_invoked = prev_page_ocr
                tls.page_diagnostics = prev_page_diag
                tls.page_ocr_orient = prev_page_orient
        if layout_used[0] and layout_pages_out is not None:
            layout_pages_out.append(page.page_number)
        if page_labels and label_counts_out is not None:
            for lbl, cnt in page_labels.items():
                label_counts_out[lbl] = label_counts_out.get(lbl, 0) + cnt
        if page_ocr_invoked[0] and ocr_invoked_out is not None:
            ocr_invoked_out.append(page.page_number)
        if page_diag and diagnostics_out is not None:
            for key, cnt in page_diag.items():
                diagnostics_out[key] = diagnostics_out.get(key, 0) + cnt
        return tables, used_native

    def extract_with_metadata(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
        is_rtl: bool | None = None,
        auto_state: AutoLangState | None = None,
    ) -> tuple[list[ExtractedTable], bool]:
        """Extract tables from one page and report whether native PDF text was used."""
        if _accepts_kwarg(self._extract_with_context, "auto_state"):
            return self._extract_with_context(
                page,
                config,
                accelerator,
                resolved_lang=resolved_lang,
                is_rtl=is_rtl,
                auto_state=auto_state,
            )
        return self._extract_with_context(
            page,
            config,
            accelerator,
            resolved_lang=resolved_lang,
            is_rtl=is_rtl,
        )

    def extract(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
    ) -> list[ExtractedTable]:
        tables, _ = self.extract_with_metadata(page, config, accelerator)
        return tables

    def _create_worker_backend(self, ort_intra_threads: int) -> OpenCVBackend:
        """Instantiate a fresh worker backend instance (preserving subclass overrides)."""
        try:
            return type(self)(ort_intra_threads=ort_intra_threads)
        except TypeError:
            return type(self)()

    def _checkout_worker_backends(self, num_workers: int) -> list[OpenCVBackend]:
        """Thread-safely check out warm worker backends without thrashing or oversubscribing."""
        with self._pool_lock:
            target_threads = (
                self._ort_intra_threads
                if self._ort_intra_threads is not None
                else _compute_ort_intra_threads(num_workers)
            )
            checked_out: list[OpenCVBackend] = []
            while self._pool_idle and len(checked_out) < num_workers:
                worker = self._pool_idle.pop()
                if self._ort_intra_threads is not None:
                    worker._ort_intra_threads = self._ort_intra_threads
                elif (
                    worker._ocr is None
                    or worker._ort_intra_threads is None
                    or worker._ort_intra_threads > target_threads
                ):
                    worker._ort_intra_threads = target_threads
                if hasattr(worker, "_shared_models"):
                    worker._shared_models = self._shared_models
                checked_out.append(worker)

            missing = num_workers - len(checked_out)
            if missing > 0:
                for _ in range(missing):
                    new_worker = self._create_worker_backend(target_threads)
                    if hasattr(new_worker, "_shared_models"):
                        new_worker._shared_models = self._shared_models
                    checked_out.append(new_worker)
            return checked_out

    def _return_worker_backends(self, workers: Sequence[OpenCVBackend]) -> None:
        with self._pool_lock:
            capacity = max(0, _MAX_CACHED_WORKERS - len(self._pool_idle))
            if capacity > 0:
                self._pool_idle.extend(workers[:capacity])

    def extract_pages_streaming(
        self,
        pages: Iterable[PageImage],
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        total_pages: int | None = None,
        estimated_ocr_pages: int | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        preprocess: bool = False,
        keep_debug_images: bool = False,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
        auto_state: AutoLangState | None = None,
        rotated_pages_out: dict[int, int] | None = None,
        layout_pages_out: list[int] | None = None,
        layout_label_counts_out: dict[str, int] | None = None,
        ocr_invoked_pages_out: list[int] | None = None,
        diagnostics_out: dict[str, int] | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> list[tuple[int, int, list[ExtractedTable], bool, PageImage | None]]:
        """Stream pages through a bounded multi-threaded worker window in exact input order.

        At most `num_workers` `PageImage` bitmaps are held in flight at any moment: the next page
        is only pulled from `pages` once a worker finishes an earlier page and releases its bitmap.
        Each worker exclusively checks out its own `OpenCVBackend` / `RapidOCR` session from a
        thread-safe queue.
        """
        if isinstance(pages, Sequence):
            if not pages:
                return []
            worker_total_pages: int | None = len(pages)
            total_steps = len(pages)
            ocr_count = (
                estimated_ocr_pages
                if estimated_ocr_pages is not None
                else sum(
                    1
                    for p in pages
                    if not _page_uses_native_text(p, config)
                    or (config.text_source == "auto" and p.has_raster_scan)
                )
            )
        else:
            worker_total_pages = total_pages
            total_steps = max(1, total_pages) if total_pages is not None else 1
            ocr_count = (
                estimated_ocr_pages
                if estimated_ocr_pages is not None
                else (
                    0
                    if config.text_source == "native"
                    else (total_pages if total_pages is not None else 1)
                )
            )

        num_workers = _resolve_page_workers(
            config,
            accelerator,
            worker_total_pages,
            ocr_count,
            may_fallback_ocr=(config.text_source in ("auto", "ocr")),
        )

        # Resolve language config at most once per document (skipping RapidOCR completely when
        # all pages are expected to use native PDF text).
        lang_cfg = (
            resolved_lang
            if resolved_lang is not None
            else (
                resolve_rapidocr_config(config.ocr_lang, lang_dir=config.lang_dir)
                if ocr_count > 0
                else None
            )
        )
        rtl_flag = (
            bool(lang_cfg.pack and lang_cfg.pack.rtl)
            if lang_cfg is not None
            else is_rtl_language(config.ocr_lang, lang_dir=config.lang_dir)
        )
        effective_auto = (
            auto_state
            if auto_state is not None
            else (AutoLangState() if is_auto_language(config.ocr_lang) else None)
        )
        use_direct_context = (
            "extract_with_metadata" not in self.__dict__
            and getattr(type(self), "extract_with_metadata", None) is _DEFAULT_EXTRACT_WITH_METADATA
        )
        ctx_accepts_auto = _accepts_kwarg(self._extract_with_context, "auto_state")

        def _process_one_page(
            worker: OpenCVBackend, page: PageImage
        ) -> tuple[
            list[ExtractedTable],
            bool,
            PageImage | None,
            PageImage | None,
            list[int],
            dict[str, int],
            list[int],
            dict[str, int],
        ]:
            if cancel_check is not None:
                cancel_check()
            local_layout: list[int] = []
            local_labels: dict[str, int] = {}
            local_ocr_invoked: list[int] = []
            local_diag: dict[str, int] = {}
            if use_direct_context:
                with (
                    worker._capture_rotated_page() as rot_holder,
                    worker._capture_processed_page() as proc_holder,
                    worker._extraction_options(
                        preprocess=preprocess,
                        layout_pages_out=local_layout,
                        layout_label_counts_out=local_labels,
                        ocr_invoked_pages_out=local_ocr_invoked,
                        diagnostics_out=local_diag,
                        cancel_check=cancel_check,
                    ),
                ):
                    ctx_kwargs: dict[str, Any] = {
                        "resolved_lang": lang_cfg,
                        "is_rtl": rtl_flag,
                    }
                    if ctx_accepts_auto:
                        ctx_kwargs["auto_state"] = effective_auto
                    tables, used_native = worker._extract_with_context(
                        page, config, accelerator, **ctx_kwargs
                    )
                work_page = page
            else:
                work_page = (
                    preprocess_page(page, deskew=config.deskew, denoise=config.denoise)
                    if preprocess
                    else page
                )
                with (
                    worker._capture_rotated_page() as rot_holder,
                    worker._capture_processed_page() as proc_holder,
                    worker._extraction_options(cancel_check=cancel_check),
                ):
                    tables, used_native = worker.extract_with_metadata(
                        work_page, config, accelerator
                    )

            rot_page = rot_holder[0] if rot_holder else None
            proc_page = proc_holder[0] if proc_holder else None
            debug_page = (
                rot_page
                if rot_page is not None
                else (proc_page if proc_page is not None else work_page)
            )
            return (
                tables,
                used_native,
                rot_page,
                debug_page,
                local_layout,
                local_labels,
                local_ocr_invoked,
                local_diag,
            )

        if num_workers <= 1:
            results: list[tuple[int, int, list[ExtractedTable], bool, PageImage | None]] = []
            for idx, page in enumerate(pages, start=1):
                if cancel_check is not None:
                    cancel_check()
                if on_progress is not None:
                    on_progress(
                        idx,
                        max(total_steps, idx),
                        f"Page {page.page_number} (image {page.image_index + 1})",
                    )
                (
                    tables,
                    used_native,
                    rot_page,
                    debug_page,
                    local_layout,
                    local_labels,
                    local_ocr_invoked,
                    local_diag,
                ) = _process_one_page(self, page)
                if rot_page is not None and rotated_pages_out is not None:
                    rotated_pages_out[page.page_number] = rot_page.rotation_angle
                if local_layout and layout_pages_out is not None:
                    layout_pages_out.extend(local_layout)
                if local_labels and layout_label_counts_out is not None:
                    for lbl, cnt in local_labels.items():
                        layout_label_counts_out[lbl] = layout_label_counts_out.get(lbl, 0) + cnt
                if local_ocr_invoked and ocr_invoked_pages_out is not None:
                    ocr_invoked_pages_out.extend(local_ocr_invoked)
                if local_diag and diagnostics_out is not None:
                    for key, cnt in local_diag.items():
                        diagnostics_out[key] = diagnostics_out.get(key, 0) + cnt
                results.append(
                    (
                        page.page_number,
                        page.image_index,
                        tables,
                        used_native,
                        debug_page if keep_debug_images else None,
                    )
                )
                del page, rot_page, debug_page
            return results

        workers = self._checkout_worker_backends(num_workers)
        worker_queue: queue.Queue[OpenCVBackend] = queue.Queue()
        for w in workers:
            worker_queue.put(w)

        ordered_results: dict[
            int, tuple[int, int, list[ExtractedTable], bool, PageImage | None]
        ] = {}
        ordered_rotated: dict[int, tuple[int, int] | None] = {}
        ordered_layout: dict[int, list[int]] = {}
        ordered_labels: dict[int, dict[str, int]] = {}
        ordered_ocr_invoked: dict[int, list[int]] = {}
        ordered_diag: dict[int, dict[str, int]] = {}
        progress_lock = threading.Lock()
        completed_count = 0

        def _run_one(
            seq_idx: int, page: PageImage
        ) -> tuple[
            int,
            int,
            int,
            list[ExtractedTable],
            bool,
            PageImage | None,
            int | None,
            list[int],
            dict[str, int],
            list[int],
            dict[str, int],
        ]:
            nonlocal completed_count
            page_num = page.page_number
            img_idx = page.image_index
            worker = worker_queue.get()
            rot_page: PageImage | None = None
            try:
                (
                    tables,
                    used_native,
                    rot_page,
                    debug_page,
                    local_layout,
                    local_labels,
                    local_ocr_invoked,
                    local_diag,
                ) = _process_one_page(worker, page)
            finally:
                worker_queue.put(worker)

            rot_angle = rot_page.rotation_angle if rot_page is not None else None
            if on_progress is not None:
                with progress_lock:
                    completed_count += 1
                    on_progress(
                        completed_count,
                        max(total_steps, completed_count),
                        f"Page {page_num} (image {img_idx + 1})",
                    )
            return (
                seq_idx,
                page_num,
                img_idx,
                tables,
                used_native,
                debug_page if keep_debug_images else None,
                rot_angle,
                local_layout,
                local_labels,
                local_ocr_invoked,
                local_diag,
            )

        in_flight: set[
            Future[
                tuple[
                    int,
                    int,
                    int,
                    list[ExtractedTable],
                    bool,
                    PageImage | None,
                    int | None,
                    list[int],
                    dict[str, int],
                    list[int],
                    dict[str, int],
                ]
            ]
        ] = set()

        def _drain_completed(wait_all: bool = False) -> None:
            while in_flight and (wait_all or len(in_flight) >= num_workers):
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.remove(fut)
                    (
                        seq_idx,
                        page_num,
                        img_idx,
                        tables,
                        used_native,
                        kept_page,
                        rot_angle,
                        local_layout,
                        local_labels,
                        local_ocr_invoked,
                        local_diag,
                    ) = fut.result()
                    ordered_results[seq_idx] = (
                        page_num,
                        img_idx,
                        tables,
                        used_native,
                        kept_page,
                    )
                    ordered_rotated[seq_idx] = (
                        (page_num, rot_angle) if rot_angle is not None else None
                    )
                    ordered_layout[seq_idx] = local_layout
                    ordered_labels[seq_idx] = local_labels
                    ordered_ocr_invoked[seq_idx] = local_ocr_invoked
                    ordered_diag[seq_idx] = local_diag

        try:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                try:
                    for seq_idx, page in enumerate(pages):
                        if cancel_check is not None:
                            cancel_check()
                        in_flight.add(executor.submit(_run_one, seq_idx, page))
                        del page
                        # Drain BEFORE pulling the next page from `pages` so at most `num_workers`
                        # rendered bitmaps are ever alive simultaneously.
                        _drain_completed(wait_all=False)
                    _drain_completed(wait_all=True)
                except BaseException:
                    for fut in in_flight:
                        fut.cancel()
                    raise
        finally:
            self._return_worker_backends(workers)

        if rotated_pages_out is not None:
            for i in range(len(ordered_results)):
                rot_entry = ordered_rotated[i]
                if rot_entry is not None:
                    rotated_pages_out[rot_entry[0]] = rot_entry[1]
        if layout_pages_out is not None:
            for i in range(len(ordered_results)):
                layout_pages_out.extend(ordered_layout[i])
        if layout_label_counts_out is not None:
            for i in range(len(ordered_results)):
                for lbl, cnt in ordered_labels[i].items():
                    layout_label_counts_out[lbl] = layout_label_counts_out.get(lbl, 0) + cnt
        if ocr_invoked_pages_out is not None:
            for i in range(len(ordered_results)):
                ocr_invoked_pages_out.extend(ordered_ocr_invoked[i])
        if diagnostics_out is not None:
            for i in range(len(ordered_results)):
                for key, cnt in ordered_diag[i].items():
                    diagnostics_out[key] = diagnostics_out.get(key, 0) + cnt
        return [ordered_results[i] for i in range(len(ordered_results))]

    def extract_pages(
        self,
        pages: Sequence[PageImage],
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        on_progress: Callable[[int, int, str], None] | None = None,
        preprocess: bool = False,
        keep_debug_images: bool = False,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
    ) -> list[tuple[list[ExtractedTable], bool, PageImage | None]]:
        """Extract tables across multiple pages using a thread-safe worker pool on multi-core CPUs.

        Each concurrent thread exclusively checks out its own `OpenCVBackend` / `RapidOCR`
        session from a queue (preventing concurrent mutation of one RapidOCR instance) and runs
        preprocessing (deskew/denoise), OpenCV grid detection, and OCR/native extraction in
        parallel while returning results in exact input page order.
        """
        streamed = self.extract_pages_streaming(
            pages,
            config,
            accelerator,
            on_progress=on_progress,
            preprocess=preprocess,
            keep_debug_images=keep_debug_images,
            resolved_lang=resolved_lang,
        )
        return [
            (tables, used_native, kept_page)
            for _page_num, _img_idx, tables, used_native, kept_page in streamed
        ]


_DEFAULT_EXTRACT_WITH_METADATA = OpenCVBackend.extract_with_metadata
_DEFAULT_RUN_PAGE_OCR = OpenCVBackend._run_page_ocr
_DEFAULT_RUN_SELECTIVE_PAGE_OCR = OpenCVBackend._run_selective_page_ocr
_DEFAULT_GET_OCR = OpenCVBackend._get_ocr
_DEFAULT_GET_REC_OCR = OpenCVBackend._get_rec_ocr
