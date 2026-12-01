"""Default native OpenCV + RapidOCR table extraction backend (CPU / NVIDIA CUDA / AMD ROCm)."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import queue
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from pdf_table_extractor.cv_tables import (
    DetectedGrid,
    OcrToken,
    _token_inside_grid,
    detect_bordered_tables,
    detect_borderless_tables,
    map_tokens_to_table,
)
from pdf_table_extractor.hardware import (
    CUDA_EP,
    MIGRAPHX_EP,
    ROCM_EP,
    ResolvedAccelerator,
)
from pdf_table_extractor.languages import (
    ResolvedRapidOCRLanguage,
    is_rtl_language,
    resolve_rapidocr_config,
    select_rapidocr_rec_version_and_model,
)
from pdf_table_extractor.models import ExtractedTable, ExtractionConfig, PageImage
from pdf_table_extractor.preprocess import clean_cell_text, preprocess_page

_ROCM_PATCH_LOCK = threading.Lock()
_RAPIDOCR_INIT_LOCK = threading.Lock()
_DEFAULT_MAX_SIDE_LEN = 2560
_MAX_HIGH_DPI_SIDE_LEN = 4096
_MAX_CACHED_WORKERS = 8
_TABLE_ROI_CROP_AREA_RATIO = 0.65
_TABLE_ROI_PAD_PX = 12
_ADAPTIVE_DET_MIN_GLYPH_PX = 19.0
_ADAPTIVE_DET_TARGET_GLYPH_PX = 15.0
_ADAPTIVE_DET_COMPACT_TARGET_GLYPH_PX = 18.0
_ADAPTIVE_DET_MIN_LONG_SIDE = 1152
_ADAPTIVE_DET_MIN_SHORT_SIDE = 736
_ADAPTIVE_DET_MIN_SCALE_DELTA = 0.88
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


def _measure_roi_glyph_height(roi: np.ndarray, *, min_components: int = 15) -> float | None:
    """Measure 70th-percentile ink glyph height (cap/digit height) in `roi`, or `None` if sparse."""
    if roi.size == 0:
        return None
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
        return None
    return float(np.percentile(glyph_hs, 70))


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
) -> float:
    """Return safe Det downscale factor (<= 1.0) keeping glyphs crisp & short side >= 736."""
    long_side = max(work_w, work_h)
    short_side = min(work_w, work_h)
    if long_side <= _ADAPTIVE_DET_MIN_LONG_SIDE or short_side <= _ADAPTIVE_DET_MIN_SHORT_SIDE:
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
    # Prevent downscaling short side below DBNet's Det.limit_side_len (736), which would cause
    # RapidOCR to upscale the downscaled image back to 736 (blurrier and slower).
    min_long_for_short = (
        math.ceil((_ADAPTIVE_DET_MIN_SHORT_SIDE * long_side / short_side) / 32.0) * 32
    )
    min_needed = max(raw_side, _ADAPTIVE_DET_MIN_LONG_SIDE, min_long_for_short)
    target_long = next((b for b in _ADAPTIVE_DET_BUCKETS if b >= min_needed), effective_max)
    if target_long >= effective_max:
        return 1.0
    scale = target_long / float(long_side)
    if scale >= _ADAPTIVE_DET_MIN_SCALE_DELTA:
        return 1.0
    return scale


def _read_cgroup_cpu_limit(
    *,
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_cpu_root: Path = Path("/sys/fs/cgroup/cpu"),
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Return integer CPU quota from Linux cgroup v2 or v1, or `None` when unlimited/unavailable.

    Walks cgroup v2 and v1 from the process's leaf cgroup (from `/proc/self/cgroup`) up to the
    cgroup mount root and takes the tightest finite quota. Fractional quotas (e.g. `150000 100000`
    = 1.5 CPUs) are conservatively floored (`>= 1`) to avoid ONNX Runtime thread oversubscription.
    """
    proc_lines: list[str] = []
    with contextlib.suppress(OSError):
        proc_lines = proc_cgroup_path.read_text(encoding="utf-8").splitlines()

    def _walk_dirs(root: Path, rel_path: str | None) -> list[Path]:
        try:
            resolved_root = root.resolve()
        except OSError:
            resolved_root = root
        dirs: list[Path] = []
        if rel_path:
            rel = rel_path.strip().lstrip("/")
            if rel:
                leaf = (resolved_root / rel).resolve()
                if leaf.is_relative_to(resolved_root):
                    cur = leaf
                    while True:
                        dirs.append(cur)
                        if cur == resolved_root or cur.parent == cur:
                            break
                        cur = cur.parent
        if resolved_root not in dirs:
            dirs.append(resolved_root)
        return dirs

    v2_rel: str | None = None
    v1_rel: str | None = None
    for line in proc_lines:
        parts = line.split(":", maxsplit=2)
        if len(parts) != 3:
            continue
        hier_id, controllers, rel = parts
        if hier_id == "0" and controllers == "":
            v2_rel = rel
        elif "cpu" in controllers.split(","):
            v1_rel = rel

    v2_limits: list[int] = []
    for cdir in _walk_dirs(cgroup_v2_root, v2_rel):
        try:
            raw = (cdir / "cpu.max").read_text(encoding="utf-8").strip().split()
            if len(raw) >= 2 and raw[0] != "max":
                quota = int(raw[0])
                period = int(raw[1])
                if quota > 0 and period > 0:
                    v2_limits.append(max(1, quota // period))
        except (OSError, ValueError):
            continue

    if v2_limits:
        return min(v2_limits)

    v1_limits: list[int] = []
    for cdir in _walk_dirs(cgroup_v1_cpu_root, v1_rel):
        try:
            quota = int((cdir / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
            period = int((cdir / "cpu.cfs_period_us").read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                v1_limits.append(max(1, quota // period))
        except (OSError, ValueError):
            continue

    if v1_limits:
        return min(v1_limits)

    return None


def _detect_available_cpus() -> int:
    """Detect effective CPU budget from OS count, CPU affinity, and container cgroup quotas."""
    limits: list[int] = []
    os_count = os.cpu_count()
    if os_count is not None and os_count > 0:
        limits.append(os_count)

    getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(getaffinity):
        try:
            aff_count = len(getaffinity(0))
            if aff_count > 0:
                limits.append(aff_count)
        except OSError:
            pass

    cgroup_limit = _read_cgroup_cpu_limit()
    if cgroup_limit is not None and cgroup_limit > 0:
        limits.append(cgroup_limit)

    return min(limits) if limits else 1


def _compute_ort_intra_threads(num_workers: int = 1) -> int:
    """Pick an ONNX Runtime CPU intra-op thread count without oversubscribing containers or SMT."""
    available = _detect_available_cpus()
    if num_workers <= 1:
        if available <= 4:
            return max(1, available)
        return max(4, min(12, available // 2))
    budget = available if available <= 4 else max(4, round((available * 2) / 3))
    return max(1, min(8, budget // num_workers))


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
        num_ocr_pages > 0 or config.text_source == "ocr" or may_fallback_ocr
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


def _ensure_rtl_support(resolved: ResolvedRapidOCRLanguage) -> None:
    """Raise an actionable error if RapidOCR Arabic/RTL recognition lacks `python-bidi`."""
    from rapidocr import LangRec

    if resolved.lang_rec == LangRec.ARABIC and importlib.util.find_spec("bidi") is None:
        raise ModuleNotFoundError(
            "Arabic/Persian/Urdu OCR requires the optional RTL dependency 'python-bidi'. "
            "Install it with: pip install 'pdf-to-csv-table-extractor[rtl]'"
        )


def build_rapidocr_params(
    config: ExtractionConfig,
    accelerator: ResolvedAccelerator,
    *,
    resolved: ResolvedRapidOCRLanguage | None = None,
    ort_intra_threads: int | None = None,
) -> dict[str, Any]:
    """Build RapidOCR v3 parameter dictionary for the requested language and accelerator."""
    from rapidocr import EngineType

    lang_cfg = (
        resolved
        if resolved is not None
        else resolve_rapidocr_config(config.ocr_lang, lang_dir=config.lang_dir)
    )
    min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))

    params: dict[str, Any] = {
        "Global.log_level": "warning",
        "Global.max_side_len": _compute_max_side_len(config.dpi),
        # Document table pages are deskewed upright at page level; disabling 180-deg line angle
        # classification avoids unnecessary inference and skips downloading the unused cls model.
        "Global.use_cls": False,
        "Global.text_score": min_conf,
        "Det.max_candidates": 5000,
        "Rec.lang_type": lang_cfg.lang_rec,
    }
    if lang_cfg.model_root_dir is not None:
        params["Global.model_root_dir"] = str(lang_cfg.model_root_dir)
    if lang_cfg.keys_path is not None:
        params["Rec.rec_keys_path"] = str(lang_cfg.keys_path)
    if lang_cfg.det_model_path is not None:
        params["Det.model_path"] = str(lang_cfg.det_model_path)
    if lang_cfg.rec_img_shape is not None:
        params["Rec.rec_img_shape"] = list(lang_cfg.rec_img_shape)

    is_custom_rec_pack = lang_cfg.pack is not None and lang_cfg.pack.model_path is not None
    wants_torch = _wants_torch_gpu(accelerator)

    if wants_torch:
        params["EngineConfig.torch.use_cuda"] = True
        params["EngineConfig.torch.cuda_ep_cfg.device_id"] = accelerator.gpu_id

        # Detection: keep ONNX Runtime if user supplied a custom `.onnx` detection model.
        if (
            lang_cfg.det_model_path is not None
            and lang_cfg.det_model_path.suffix.lower() == ".onnx"
        ):
            params["Det.engine_type"] = EngineType.ONNXRUNTIME
        else:
            params["Det.engine_type"] = EngineType.TORCH

        # Recognition: honor custom `.onnx` packs via ONNXRUNTIME and route built-in scripts
        # using EngineType.TORCH-compatible (OCRVersion, ModelType) pairs (falling back to
        # ONNXRUNTIME for scripts that have no PyTorch weights such as ESLAV/TH/EL).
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
        if lang_cfg.ocr_version is not None and lang_cfg.model_type is not None:
            params["Rec.ocr_version"] = lang_cfg.ocr_version
            params["Rec.model_type"] = lang_cfg.model_type
        if lang_cfg.model_path is not None:
            params["Rec.model_path"] = str(lang_cfg.model_path)

        if accelerator.resolved_device == "cpu":
            threads = (
                ort_intra_threads if ort_intra_threads is not None else _compute_ort_intra_threads()
            )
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


class OpenCVBackend:
    """Native OpenCV multi-table grid detector paired with native PDF text & RapidOCR."""

    name = "opencv"

    def __init__(self, *, ort_intra_threads: int | None = None) -> None:
        self._ocr: Any = None
        self._ocr_key: tuple[Any, ...] | None = None
        self._ort_intra_threads = ort_intra_threads
        self._lock = threading.RLock()
        self._pool_lock = threading.Lock()
        self._pool_idle: list[OpenCVBackend] = []

    def _get_ocr(
        self,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage,
    ) -> Any:
        eff_threads = (
            self._ort_intra_threads
            if self._ort_intra_threads is not None
            else (_compute_ort_intra_threads(1) if accelerator.resolved_device == "cpu" else None)
        )
        max_side_len = _compute_max_side_len(config.dpi)
        is_custom_rec_pack = bool(
            resolved.pack is not None and resolved.pack.model_path is not None
        )
        cache_key = (
            config.ocr_lang,
            str(config.lang_dir or ""),
            str(resolved.model_root_dir or ""),
            str(resolved.lang_rec),
            str(resolved.ocr_version or ""),
            str(resolved.model_type or ""),
            is_custom_rec_pack,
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
            self._ocr = ocr
            self._ocr_key = cache_key
            return self._ocr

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
            try:
                res = ocr(rgb_img)
            except ModuleNotFoundError as exc:
                if "bidi" in str(exc).lower():
                    raise ModuleNotFoundError(
                        "RTL OCR requires the optional dependency 'python-bidi'. "
                        "Install it with: pip install 'pdf-to-csv-table-extractor[rtl]'"
                    ) from exc
                raise

        txts = getattr(res, "txts", None)
        boxes = getattr(res, "boxes", None)
        scores = getattr(res, "scores", None)
        if res is None or txts is None or boxes is None or scores is None:
            return []

        tokens: list[OcrToken] = []
        for text, score, box in zip(txts, scores, boxes, strict=True):
            conf = float(score)
            if not math.isfinite(conf):
                continue
            cleaned = clean_cell_text(str(text))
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
        return tokens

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
    ) -> list[OcrToken]:
        """Run Adaptive Det + Selective Rec so only table cells are recognized at full resolution.

        1. Measure text glyph height (<10 ms) and bordered grid density; safely shrink large-glyph
           pages for the Det pass only while keeping tiny/dense grids at untouched full resolution.
        2. Run Det-only (`use_det=True, use_cls=False, use_rec=False`) to locate all text boxes.
        3. Detect any borderless tables purely from box geometry, discard every box outside
           bordered + borderless tables, and crop ONLY table boxes from the original full-res image
           for Rec. Falls back seamlessly to `_run_page_ocr` for custom/mock OCR callables.
        """
        with self._lock:
            ocr = self._get_ocr(config, accelerator, resolved)
            supports_selective = callable(getattr(ocr, "crop_text_regions", None)) and callable(
                getattr(ocr, "recognize_txt", None)
            )
            if not supports_selective:
                return self._run_page_ocr(page, config, accelerator, resolved, crop_box=crop_box)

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

            max_side_len = _compute_max_side_len(config.dpi)
            is_dense = _is_dense_bordered_grid(bordered_grids)
            is_compact = _is_compact_bordered_grid(bordered_grids)
            det_scale = 1.0
            if (
                not is_dense
                and max(work_w, work_h) > _ADAPTIVE_DET_MIN_LONG_SIDE
                and min(work_w, work_h) > _ADAPTIVE_DET_MIN_SHORT_SIDE
            ):
                work_gray = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY)
                glyph_grids: Sequence[DetectedGrid] = () if crop_box is not None else bordered_grids
                glyph_h = _estimate_glyph_height_px(
                    work_gray,
                    glyph_grids,
                    include_outside=bool(detect_borderless and crop_box is None),
                )
                det_scale = _pick_adaptive_det_scale(
                    work_w,
                    work_h,
                    max_side_len,
                    glyph_h,
                    is_dense,
                    is_compact_grid=is_compact,
                )

            if det_scale < 1.0:
                dw = max(32, round(work_w * det_scale))
                dh = max(32, round(work_h * det_scale))
                det_pil = Image.fromarray(
                    cv2.resize(work_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
                )
                sx = work_w / float(dw)
                sy = work_h / float(dh)
            else:
                det_pil = rgb_img
                sx = 1.0
                sy = 1.0

            prev_use_rec = getattr(ocr, "use_rec", True)
            try:
                det_res = ocr(det_pil, use_det=True, use_cls=False, use_rec=False)
            finally:
                if hasattr(ocr, "use_rec"):
                    ocr.use_rec = prev_use_rec

            raw_boxes = getattr(det_res, "boxes", None)
            if raw_boxes is None or len(raw_boxes) == 0:
                return []

            work_boxes: list[np.ndarray] = []
            geom_tokens: list[OcrToken] = []
            for bx in raw_boxes:
                pts = np.asarray(bx, dtype=np.float32)
                if det_scale < 1.0:
                    scaled = np.empty_like(pts)
                    scaled[:, 0] = np.clip(pts[:, 0] * sx, 0.0, float(work_w))
                    scaled[:, 1] = np.clip(pts[:, 1] * sy, 0.0, float(work_h))
                else:
                    scaled = pts
                bx_min_x = float(np.min(scaled[:, 0]))
                bx_max_x = float(np.max(scaled[:, 0]))
                bx_min_y = float(np.min(scaled[:, 1]))
                bx_max_y = float(np.max(scaled[:, 1]))
                # Skip degenerate/edge-clipped boxes (< 2 px): cv2.warpPerspective treats dsize=0
                # as full image dimensions, which would feed full-page crops into recognize_txt().
                if (bx_max_x - bx_min_x) < 2.0 or (bx_max_y - bx_min_y) < 2.0:
                    continue
                if len(scaled) >= 4:
                    edge_w = max(
                        float(np.linalg.norm(scaled[0] - scaled[1])),
                        float(np.linalg.norm(scaled[2] - scaled[3])),
                    )
                    edge_h = max(
                        float(np.linalg.norm(scaled[0] - scaled[3])),
                        float(np.linalg.norm(scaled[1] - scaled[2])),
                    )
                    if edge_w < 2.0 or edge_h < 2.0:
                        continue
                work_boxes.append(scaled)
                geom_tokens.append(
                    OcrToken(
                        text="x",
                        x1=bx_min_x + x_off,
                        y1=bx_min_y + y_off,
                        x2=bx_max_x + x_off,
                        y2=bx_max_y + y_off,
                        confidence=1.0,
                    )
                )

            target_grids: list[DetectedGrid] = list(bordered_grids)
            if detect_borderless and crop_box is None:
                target_grids.extend(
                    detect_borderless_tables(page, geom_tokens, list(bordered_grids))
                )
            if not target_grids:
                return []

            kept_pairs = [
                (wbx, tok)
                for wbx, tok in zip(work_boxes, geom_tokens, strict=True)
                if any(_token_inside_grid(tok, g, margin=6.0) for g in target_grids)
            ]
            if not kept_pairs:
                return []

            from rapidocr.main import RapidOCRError

            bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
            crops = ocr.crop_text_regions(
                bgr, np.array([pair[0] for pair in kept_pairs], dtype=np.float32)
            )
            try:
                rec_res = ocr.recognize_txt(crops)
            except RapidOCRError:
                return []
            except ModuleNotFoundError as exc:
                if "bidi" in str(exc).lower():
                    raise ModuleNotFoundError(
                        "RTL OCR requires the optional dependency 'python-bidi'. "
                        "Install it with: pip install 'pdf-to-csv-table-extractor[rtl]'"
                    ) from exc
                raise

        txts = getattr(rec_res, "txts", None)
        scores = getattr(rec_res, "scores", None)
        if txts is None or scores is None:
            return []

        min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
        tokens: list[OcrToken] = []
        for text, score, (_wbx, tok) in zip(txts, scores, kept_pairs, strict=True):
            conf = float(score)
            if not math.isfinite(conf) or conf < min_conf:
                continue
            cleaned = clean_cell_text(str(text))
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
        return tokens

    def _get_page_tokens(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        resolved: ResolvedRapidOCRLanguage | None,
        bordered_grids: list[DetectedGrid],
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

        def _dispatch_ocr(
            lang_cfg: ResolvedRapidOCRLanguage,
            target_grids: Sequence[DetectedGrid],
            *,
            detect_borderless: bool,
            crop_box: tuple[int, int, int, int] | None,
        ) -> list[OcrToken]:
            if use_legacy_ocr:
                return self._run_page_ocr(page, config, accelerator, lang_cfg, crop_box=crop_box)
            return self._run_selective_page_ocr(
                page,
                config,
                accelerator,
                lang_cfg,
                bordered_grids=target_grids,
                detect_borderless=detect_borderless,
                crop_box=crop_box,
            )

        if _page_uses_native_text(page, config):
            native_tokens = list(page.native_tokens or ())
            if config.text_source == "auto" and bordered_grids:
                unpopulated = [
                    g for g in bordered_grids if _count_populated_grid_cells(g, native_tokens) < 2
                ]
                if unpopulated:
                    lang_cfg = (
                        resolved
                        if resolved is not None
                        else resolve_rapidocr_config(config.ocr_lang, lang_dir=config.lang_dir)
                    )
                    if len(unpopulated) < len(bordered_grids):
                        # Mixed page with both populated native table(s) and raster table(s):
                        # OCR strictly the unpopulated raster grid region and preserve native text.
                        crop_box = _compute_table_union_crop(
                            unpopulated, page.width, page.height, force=True
                        )
                        target_grids: Sequence[DetectedGrid] = unpopulated
                        detect_bl = False
                    elif not config.borderless_tables:
                        crop_box = _compute_table_union_crop(unpopulated, page.width, page.height)
                        target_grids = unpopulated
                        detect_bl = False
                    else:
                        crop_box = None
                        target_grids = bordered_grids
                        detect_bl = True

                    ocr_tokens = _dispatch_ocr(
                        lang_cfg,
                        target_grids,
                        detect_borderless=detect_bl,
                        crop_box=crop_box,
                    )
                    if crop_box is not None:
                        kept_native = [
                            t
                            for t in native_tokens
                            if not any(_token_inside_grid(t, g, margin=6.0) for g in unpopulated)
                        ]
                        return kept_native + ocr_tokens, False
                    return ocr_tokens, False
            return native_tokens, True

        lang_cfg = (
            resolved
            if resolved is not None
            else resolve_rapidocr_config(config.ocr_lang, lang_dir=config.lang_dir)
        )
        crop_box = None
        if not config.borderless_tables and bordered_grids:
            crop_box = _compute_table_union_crop(bordered_grids, page.width, page.height)

        tokens = _dispatch_ocr(
            lang_cfg,
            bordered_grids,
            detect_borderless=config.borderless_tables,
            crop_box=crop_box,
        )
        return tokens, False

    def _extract_with_context(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
        is_rtl: bool | None = None,
    ) -> tuple[list[ExtractedTable], bool]:
        """Extract tables from one page reusing optional pre-resolved language metadata."""
        bordered_grids = detect_bordered_tables(page)
        use_native = _page_uses_native_text(page, config)
        if not bordered_grids and not config.borderless_tables:
            return [], use_native

        tokens, used_native = self._get_page_tokens(
            page, config, accelerator, resolved_lang, bordered_grids
        )
        if not tokens:
            return [], used_native

        all_grids = list(bordered_grids)
        if config.borderless_tables:
            all_grids.extend(detect_borderless_tables(page, tokens, bordered_grids))

        all_grids.sort(key=lambda g: (g.y1, g.x1))
        min_conf = max(0.0, min(1.0, config.min_confidence / 100.0))
        if is_rtl is not None:
            rtl_flag = is_rtl
        elif resolved_lang is not None:
            rtl_flag = bool(resolved_lang.pack and resolved_lang.pack.rtl)
        else:
            rtl_flag = is_rtl_language(config.ocr_lang, lang_dir=config.lang_dir)

        extracted: list[ExtractedTable] = []
        for grid in all_grids:
            tbl = map_tokens_to_table(
                grid,
                tokens,
                page,
                table_index=len(extracted) + 1,
                backend_name=self.name,
                min_confidence=min_conf,
                implicit_rows=config.implicit_rows,
                rtl=rtl_flag,
            )
            if tbl is not None:
                extracted.append(tbl)
        return extracted, used_native

    def extract_with_metadata(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
        *,
        resolved_lang: ResolvedRapidOCRLanguage | None = None,
        is_rtl: bool | None = None,
    ) -> tuple[list[ExtractedTable], bool]:
        """Extract tables from one page and report whether native PDF text was used."""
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
                checked_out.append(worker)

            missing = num_workers - len(checked_out)
            if missing > 0:
                for _ in range(missing):
                    checked_out.append(self._create_worker_backend(target_threads))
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
        use_direct_context = (
            "extract_with_metadata" not in self.__dict__
            and getattr(type(self), "extract_with_metadata", None) is _DEFAULT_EXTRACT_WITH_METADATA
        )

        if num_workers <= 1:
            results: list[tuple[int, int, list[ExtractedTable], bool, PageImage | None]] = []
            for idx, page in enumerate(pages, start=1):
                if on_progress is not None:
                    on_progress(
                        idx,
                        max(total_steps, idx),
                        f"Page {page.page_number} (image {page.image_index + 1})",
                    )
                work_page = (
                    preprocess_page(page, deskew=config.deskew, denoise=config.denoise)
                    if preprocess
                    else page
                )
                if use_direct_context:
                    tables, used_native = self._extract_with_context(
                        work_page, config, accelerator, resolved_lang=lang_cfg, is_rtl=rtl_flag
                    )
                else:
                    tables, used_native = self.extract_with_metadata(work_page, config, accelerator)
                results.append(
                    (
                        page.page_number,
                        page.image_index,
                        tables,
                        used_native,
                        work_page if keep_debug_images else None,
                    )
                )
                del page, work_page
            return results

        workers = self._checkout_worker_backends(num_workers)
        worker_queue: queue.Queue[OpenCVBackend] = queue.Queue()
        for w in workers:
            worker_queue.put(w)

        ordered_results: dict[
            int, tuple[int, int, list[ExtractedTable], bool, PageImage | None]
        ] = {}
        progress_lock = threading.Lock()
        completed_count = 0

        def _run_one(
            seq_idx: int, page: PageImage
        ) -> tuple[int, int, int, list[ExtractedTable], bool, PageImage | None]:
            nonlocal completed_count
            page_num = page.page_number
            img_idx = page.image_index
            worker = worker_queue.get()
            try:
                work_page = (
                    preprocess_page(page, deskew=config.deskew, denoise=config.denoise)
                    if preprocess
                    else page
                )
                if use_direct_context:
                    tables, used_native = worker._extract_with_context(
                        work_page, config, accelerator, resolved_lang=lang_cfg, is_rtl=rtl_flag
                    )
                else:
                    tables, used_native = worker.extract_with_metadata(
                        work_page, config, accelerator
                    )
            finally:
                worker_queue.put(worker)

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
                work_page if keep_debug_images else None,
            )

        in_flight: set[
            Future[tuple[int, int, int, list[ExtractedTable], bool, PageImage | None]]
        ] = set()

        def _drain_completed(wait_all: bool = False) -> None:
            while in_flight and (wait_all or len(in_flight) >= num_workers):
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.remove(fut)
                    seq_idx, page_num, img_idx, tables, used_native, kept_page = fut.result()
                    ordered_results[seq_idx] = (
                        page_num,
                        img_idx,
                        tables,
                        used_native,
                        kept_page,
                    )

        try:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                try:
                    for seq_idx, page in enumerate(pages):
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
