"""ONNX Runtime layout detection (`egret-medium`) and orientation classification (`doc_ori`)."""

from __future__ import annotations

import contextlib
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import numpy as np

from pdf_table_extractor._download_utils import (
    DOWNLOAD_TIMEOUT_S as _DOWNLOAD_TIMEOUT_S,
)
from pdf_table_extractor._download_utils import (
    download_verified_file as _download_verified_url,
)
from pdf_table_extractor._download_utils import (
    is_offline_mode as _is_offline_mode,
)
from pdf_table_extractor._download_utils import (
    sha256_file as _sha256_file,
)
from pdf_table_extractor._download_utils import (
    unlink_file_with_retry as _unlink_file_with_retry,
)
from pdf_table_extractor.hardware import (
    CPU_EP,
    CUDA_EP,
    MIGRAPHX_EP,
    ROCM_EP,
    ResolvedAccelerator,
    compute_ort_intra_threads,
    detect_available_cpus,
)
from pdf_table_extractor.languages import get_languages_dir

LayoutModelKey = Literal["ori", "layout", "layout_fp32"]
LayoutVariant = Literal["auto", "cpu", "gpu", "all"]
_VALID_LAYOUT_VARIANTS: tuple[LayoutVariant, ...] = ("auto", "cpu", "gpu", "all")
_GPU_ORT_EPS: tuple[str, ...] = (CUDA_EP, MIGRAPHX_EP, ROCM_EP)

ORI_CONFIDENCE_THRESHOLD: float = 0.70
_ORI_RESIZE_SHORT_SIDE = 256
_ORI_CROP_SIZE = 224
_ORI_ANGLES: tuple[int, ...] = (0, 90, 180, 270)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_EGRET_INPUT_SIZE = 640
_LAYOUT_NMS_IOU_THRESHOLD = 0.65
_MAX_CACHED_LAYOUT_MODELS = 8

# 17 DocLayNet classes emitted by docling-project/docling-layout-egret-medium.
LAYOUT_LABELS: tuple[str, ...] = (
    "caption",
    "footnote",
    "formula",
    "list_item",
    "page_footer",
    "page_header",
    "picture",
    "section_header",
    "table",
    "text",
    "title",
    "document_index",
    "code",
    "checkbox_selected",
    "checkbox_unselected",
    "form",
    "key_value_region",
)


@dataclass(frozen=True, slots=True)
class _LayoutModelSpec:
    """Pinned release URL, SHA-256, byte limit, and env override metadata for an ONNX model."""

    key: LayoutModelKey
    filename: str
    url: str
    sha256: str
    max_bytes: int
    env_var: str
    config_field: str


_LAYOUT_MODELS: dict[LayoutModelKey, _LayoutModelSpec] = {
    "ori": _LayoutModelSpec(
        key="ori",
        filename="pp_lcnet_doc_ori.onnx",
        url=(
            "https://github.com/vitali84/pdf-to-csv-table-extactor/"
            "releases/download/layout-models-v2/pp_lcnet_doc_ori.onnx"
        ),
        sha256="af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92",
        max_bytes=16 * 1024 * 1024,
        env_var="PDF2CSV_ORI_MODEL",
        config_field="ori_model_path",
    ),
    "layout": _LayoutModelSpec(
        key="layout",
        filename="docling_layout_egret_medium.onnx",
        url=(
            "https://github.com/vitali84/pdf-to-csv-table-extactor/"
            "releases/download/layout-models-v2/docling_layout_egret_medium.onnx"
        ),
        sha256="5aacfb776ae319125ef4c84ab65bff8b34be9cd9ec87b40e34c6f6f4bfe621c5",
        max_bytes=96 * 1024 * 1024,
        env_var="PDF2CSV_LAYOUT_MODEL",
        config_field="layout_model_path",
    ),
    "layout_fp32": _LayoutModelSpec(
        key="layout_fp32",
        filename="docling_layout_egret_medium_fp32.onnx",
        url=(
            "https://github.com/vitali84/pdf-to-csv-table-extactor/"
            "releases/download/layout-models-v2/docling_layout_egret_medium_fp32.onnx"
        ),
        sha256="7861634ce106bd1d80534e6f62bf15512f4077ed9639b71cbadc54292860b79b",
        max_bytes=128 * 1024 * 1024,
        env_var="PDF2CSV_LAYOUT_MODEL",
        config_field="layout_model_path",
    ),
}
_LAYOUT_MODEL_KEYS: tuple[LayoutModelKey, ...] = ("ori", "layout", "layout_fp32")
_LAYOUT_DOWNLOAD_LOCK = threading.Lock()


def resolve_layout_model_key(accelerator: ResolvedAccelerator | None) -> LayoutModelKey:
    """Select FP32 ONNX for GPU ONNX Runtime EPs and `reduce_range=True` INT8 for CPU."""
    if accelerator is not None and accelerator.onnx_primary_provider != CPU_EP:
        return "layout_fp32"
    return "layout"


def _has_gpu_ort_provider() -> bool:
    """Return True when the installed ONNX Runtime exposes a CUDA/ROCm/MIGraphX GPU provider."""
    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
    except Exception:
        return False
    return any(ep in available for ep in _GPU_ORT_EPS)


def _resolve_install_keys(variant: LayoutVariant) -> tuple[LayoutModelKey, ...]:
    if variant == "cpu":
        return ("ori", "layout")
    if variant == "gpu":
        return ("ori", "layout_fp32")
    if variant == "all":
        return ("ori", "layout", "layout_fp32")
    if variant == "auto":
        return ("ori", "layout", "layout_fp32") if _has_gpu_ort_provider() else ("ori", "layout")
    raise ValueError(
        f"Unsupported layout model variant: {variant!r}. "
        f"Expected one of {', '.join(_VALID_LAYOUT_VARIANTS)}."
    )


@dataclass(frozen=True, slots=True)
class LayoutRegion:
    """Single detected visual page element in original page pixel coordinates."""

    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class PageLayoutResult:
    """Post-processed page layout detections partitioned by key element types."""

    regions: tuple[LayoutRegion, ...]
    tables: tuple[LayoutRegion, ...]
    pictures: tuple[LayoutRegion, ...]
    captions: tuple[LayoutRegion, ...]


@dataclass(frozen=True, slots=True)
class OrientationPrediction:
    """Predicted document orientation and clockwise rotation needed to make the page upright."""

    angle_deg: int
    rotate_cw_to_upright: int
    confidence: float


@dataclass(frozen=True, slots=True)
class LayoutModelStatus:
    """Cache and SHA-256 verification status for one base layout/orientation ONNX model."""

    key: str
    filename: str
    path: Path
    installed: bool
    size_bytes: int | None
    sha256_ok: bool | None
    override_active: bool


def get_layout_dir(lang_dir: Path | str | None = None) -> Path:
    """Return the cache directory storing base visual layout and orientation ONNX models."""
    return get_languages_dir(lang_dir) / "layout"


def _get_spec(key: LayoutModelKey) -> _LayoutModelSpec:
    spec = _LAYOUT_MODELS.get(key)
    if spec is None:
        raise ValueError(
            f"Unknown layout model key: {key!r}. Expected 'ori', 'layout', or 'layout_fp32'."
        )
    return spec


def _resolve_target_model_path(
    key: LayoutModelKey,
    *,
    lang_dir: Path | str | None = None,
    override_path: Path | str | None = None,
) -> tuple[Path, bool]:
    """Return `(resolved_path, is_override)` honoring `override_path > env_var > cache_dir`."""
    spec = _get_spec(key)
    if override_path is not None:
        return Path(override_path).expanduser(), True
    env_val = os.environ.get(spec.env_var, "").strip()
    if env_val:
        return Path(env_val).expanduser(), True
    return get_layout_dir(lang_dir) / spec.filename, False


def _offline_error(spec: _LayoutModelSpec, target_path: Path, *, reason: str) -> RuntimeError:
    install_cmd = (
        "pdf2csv-tables layout install --variant gpu"
        if spec.key == "layout_fp32"
        else "pdf2csv-tables layout install"
    )
    return RuntimeError(
        f"Layout model {spec.filename!r} {reason} at {target_path} and PDF2CSV_OFFLINE is "
        f"enabled. Run `{install_cmd}` to cache base models locally, or set "
        f"{spec.env_var} / ExtractionConfig.{spec.config_field}."
    )


def _download_verified_model(spec: _LayoutModelSpec, final_path: Path) -> Path:
    """Download `spec.url` into a `.part` temp file, verify SHA-256, and atomically replace."""
    return _download_verified_url(
        spec.url,
        final_path,
        expected_sha256=spec.sha256,
        max_bytes=spec.max_bytes,
        target_label=spec.filename,
        timeout=_DOWNLOAD_TIMEOUT_S,
        offline_error_factory=lambda: _offline_error(spec, final_path, reason="is not cached"),
        mismatch_error_cls=RuntimeError,
        mismatch_hint=(
            " Re-run `pdf2csv-tables layout install --force` or verify your network/proxy."
        ),
        size_hint=(
            " Aborting download; verify your network/proxy or run "
            "`pdf2csv-tables layout install --force`."
        ),
        network_hint=(
            f" Run `pdf2csv-tables layout install` or set {spec.env_var} / "
            f"ExtractionConfig.{spec.config_field}."
        ),
    )


def ensure_layout_model(
    key: LayoutModelKey,
    *,
    lang_dir: Path | str | None = None,
    override_path: Path | str | None = None,
) -> Path:
    """Return path to a ready-to-load layout ONNX model, downloading & verifying if uncached."""
    spec = _get_spec(key)
    target_path, is_override = _resolve_target_model_path(
        key, lang_dir=lang_dir, override_path=override_path
    )
    if is_override:
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Configured {spec.config_field} / {spec.env_var} model not found: {target_path}"
            )
        return target_path

    expected = spec.sha256.strip().lower()
    with _LAYOUT_DOWNLOAD_LOCK:
        if target_path.is_file():
            if _sha256_file(target_path) == expected:
                return target_path
            if _is_offline_mode():
                raise _offline_error(spec, target_path, reason="failed SHA-256 verification")
        elif _is_offline_mode():
            raise _offline_error(spec, target_path, reason="is not cached")

        return _download_verified_model(spec, target_path)


def get_layout_status(lang_dir: Path | str | None = None) -> list[LayoutModelStatus]:
    """Return cache, size, SHA-256 verification, and override status for base layout models."""
    statuses: list[LayoutModelStatus] = []
    for key in _LAYOUT_MODEL_KEYS:
        spec = _LAYOUT_MODELS[key]
        path, override_active = _resolve_target_model_path(key, lang_dir=lang_dir)
        installed = path.is_file()
        size_bytes = path.stat().st_size if installed else None
        sha256_ok = (
            (_sha256_file(path) == spec.sha256.strip().lower())
            if (installed and not override_active)
            else None
        )
        statuses.append(
            LayoutModelStatus(
                key=spec.key,
                filename=spec.filename,
                path=path,
                installed=installed,
                size_bytes=size_bytes,
                sha256_ok=sha256_ok,
                override_active=override_active,
            )
        )
    return statuses


def install_layout_models(
    *,
    lang_dir: Path | str | None = None,
    force: bool = False,
    variant: LayoutVariant = "auto",
) -> list[Path]:
    """Download and SHA-256 verify base layout/orientation ONNX models into `<lang_dir>/layout/`.

    `variant`:
      - `"auto"` (default): installs `doc_ori` + CPU INT8 (`layout`), plus GPU FP32
        (`layout_fp32`) when a GPU ONNX Runtime provider (`CUDA`/`ROCm`/`MIGraphX`) is installed.
      - `"cpu"`: installs `doc_ori` + CPU INT8 (`reduce_range=True`, 47.2 MB total).
      - `"gpu"`: installs `doc_ori` + GPU FP32 (85.3 MB total).
      - `"all"`: installs `doc_ori` + CPU INT8 + GPU FP32 (125.7 MB total).
    """
    keys = _resolve_install_keys(variant)
    layout_dir = get_layout_dir(lang_dir)
    installed: list[Path] = []
    downloaded = False
    with _LAYOUT_DOWNLOAD_LOCK:
        try:
            for key in keys:
                spec = _LAYOUT_MODELS[key]
                target_path = layout_dir / spec.filename
                if (
                    not force
                    and target_path.is_file()
                    and _sha256_file(target_path) == spec.sha256.strip().lower()
                ):
                    installed.append(target_path)
                    continue
                downloaded = True
                installed.append(_download_verified_model(spec, target_path))
        finally:
            if force or downloaded:
                _SHARED_LAYOUT_CACHE.clear()
    return installed


def remove_layout_models(*, lang_dir: Path | str | None = None) -> bool:
    """Remove cached layout and orientation ONNX models from `<lang_dir>/layout/`."""
    layout_dir = get_layout_dir(lang_dir)
    removed = False
    with _LAYOUT_DOWNLOAD_LOCK:
        for key in _LAYOUT_MODEL_KEYS:
            model_file = layout_dir / _LAYOUT_MODELS[key].filename
            if _unlink_file_with_retry(model_file):
                removed = True
        if layout_dir.is_dir():
            for part_file in layout_dir.glob("*.part"):
                with contextlib.suppress(OSError):
                    part_file.unlink()
            with contextlib.suppress(OSError):
                if not any(layout_dir.iterdir()):
                    layout_dir.rmdir()
        _SHARED_LAYOUT_CACHE.clear()
    return removed


def _normalize_rgb_image(rgb: np.ndarray) -> np.ndarray:
    """Validate and coerce a `uint8` image array to non-empty 3-channel `(H, W, 3)` RGB.

    Rejects empty/0x0 arrays, unsupported ranks/channel counts, and non-`uint8` dtypes cleanly
    with `ValueError` (preventing OpenCV errors and `/255.0` mis-scaling), and composites RGBA
    inputs onto a white background rather than dropping alpha onto black.
    """
    arr = np.asarray(rgb)
    if arr.size == 0 or arr.ndim not in (2, 3) or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError("Input image must be a non-empty 2D or 3D array.")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got dtype {arr.dtype}.")
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 3:
        return arr
    if arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.uint32)
        rgb_ch = arr[:, :, :3].astype(np.uint32)
        composited = (
            rgb_ch * alpha + np.uint32(255) * (np.uint32(255) - alpha) + np.uint32(127)
        ) // np.uint32(255)
        return composited.astype(np.uint8)
    if arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape!r}.")


def _resolve_ort_providers(accelerator: ResolvedAccelerator) -> list[Any]:
    providers: list[Any] = []
    for ep in accelerator.onnx_providers:
        if ep in (CUDA_EP, MIGRAPHX_EP, ROCM_EP) and accelerator.gpu_id > 0:
            providers.append((ep, {"device_id": accelerator.gpu_id}))
        else:
            providers.append(ep)
    return providers or [CPU_EP]


def _provider_cache_key(providers: list[Any]) -> tuple[Any, ...]:
    key_parts: list[Any] = []
    for entry in providers:
        if isinstance(entry, tuple):
            ep_name, opts = entry
            key_parts.append((ep_name, tuple(sorted(opts.items()))))
        else:
            key_parts.append(entry)
    return tuple(key_parts)


def _path_cache_key(path: Path) -> str:
    if os.name == "nt":
        # Avoid Path.resolve() opening a Win32 handle (CreateFileW / GetFinalPathNameByHandleW)
        # on every cache lookup, which collides with concurrent os.replace()/unlink() on Windows.
        return os.path.normcase(os.path.abspath(str(path)))
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


class OrientationClassifier:
    """4-way document orientation classifier (`0/90/180/270` deg) on CPU ONNX Runtime."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        intra_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        eff_threads = (
            max(1, int(intra_threads))
            if intra_threads is not None
            else min(4, max(1, detect_available_cpus()))
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = eff_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.log_severity_level = 3

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=[CPU_EP],
        )
        inputs = self._session.get_inputs()
        self._input_name = inputs[0].name if inputs else "x"

    def predict(self, rgb: np.ndarray) -> OrientationPrediction:
        """Predict page orientation `(angle_deg, rotate_cw_to_upright, confidence)`."""
        rgb_arr = _normalize_rgb_image(rgb)
        h, w = rgb_arr.shape[:2]
        # Center-crop the long axis BEFORE resizing to the exact source window feeding the
        # 224x224 center crop (+4px bilinear margin), capping resize RAM to ~200 KB even on
        # extreme aspect ratios like 100000x1.
        crop_span_ratio = float(_ORI_CROP_SIZE + 4) / float(_ORI_RESIZE_SHORT_SIDE)
        if w < h:
            max_src_h = max(1, math.ceil(w * crop_span_ratio))
            if h > max_src_h:
                y0 = (h - max_src_h) // 2
                rgb_arr = rgb_arr[y0 : y0 + max_src_h, :]
                h = max_src_h
            new_w = _ORI_RESIZE_SHORT_SIDE
            new_h = max(_ORI_CROP_SIZE, int(round(h * float(_ORI_RESIZE_SHORT_SIDE) / float(w))))
        else:
            max_src_w = max(1, math.ceil(h * crop_span_ratio))
            if w > max_src_w:
                x0 = (w - max_src_w) // 2
                rgb_arr = rgb_arr[:, x0 : x0 + max_src_w]
                w = max_src_w
            new_h = _ORI_RESIZE_SHORT_SIDE
            new_w = max(_ORI_CROP_SIZE, int(round(w * float(_ORI_RESIZE_SHORT_SIDE) / float(h))))

        resized = cv2.resize(rgb_arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        left = (new_w - _ORI_CROP_SIZE) // 2
        top = (new_h - _ORI_CROP_SIZE) // 2
        crop = resized[top : top + _ORI_CROP_SIZE, left : left + _ORI_CROP_SIZE]

        normed = (crop.astype(np.float32) / np.float32(255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
        chw = np.ascontiguousarray(normed.transpose(2, 0, 1)[None], dtype=np.float32)

        raw_probs = np.asarray(
            self._session.run(None, {self._input_name: chw})[0], dtype=np.float32
        )
        probs = raw_probs[0] if raw_probs.ndim >= 2 else raw_probs
        probs = probs.reshape(-1)
        if probs.size < len(_ORI_ANGLES):
            raise RuntimeError(
                f"Unexpected doc_ori output shape {raw_probs.shape!r}; expected >= 4 classes."
            )
        probs_4 = probs[: len(_ORI_ANGLES)]
        idx = int(np.argmax(probs_4))
        conf = float(probs_4[idx])
        if not bool(np.all(np.isfinite(probs_4))) or not math.isfinite(conf):
            return OrientationPrediction(angle_deg=0, rotate_cw_to_upright=0, confidence=0.0)
        angle_deg = _ORI_ANGLES[idx]
        rotate_cw = (360 - angle_deg) % 360
        return OrientationPrediction(
            angle_deg=angle_deg,
            rotate_cw_to_upright=rotate_cw,
            confidence=conf,
        )


def _region_iou(a: LayoutRegion, b: LayoutRegion) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / max(1e-6, area_a + area_b - inter)


def _nms_same_class(regions: list[LayoutRegion], iou_threshold: float) -> list[LayoutRegion]:
    kept: list[LayoutRegion] = []
    for region in sorted(regions, key=lambda r: r.score, reverse=True):
        if any(k.label == region.label and _region_iou(k, region) >= iou_threshold for k in kept):
            continue
        kept.append(region)
    return kept


class LayoutDetector:
    """Visual page element detector backed by `docling-layout-egret-medium` ONNX Runtime."""

    def __init__(
        self,
        model_path: Path | str,
        accelerator: ResolvedAccelerator | None = None,
        *,
        intra_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        acc = (
            accelerator
            if accelerator is not None
            else ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
        )
        providers = _resolve_ort_providers(acc)
        avail_cpus = detect_available_cpus()
        eff_threads = (
            max(1, int(intra_threads))
            if intra_threads is not None
            else compute_ort_intra_threads(1)
        )

        sess_opts = ort.SessionOptions()
        if avail_cpus <= 4:
            sess_opts.enable_cpu_mem_arena = False
        sess_opts.intra_op_num_threads = eff_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.log_severity_level = 3

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        ep_names = tuple(
            entry[0] if isinstance(entry, tuple) else str(entry) for entry in providers
        )
        self._gpu_lock: threading.Lock | None = (
            threading.Lock() if any(ep != CPU_EP for ep in ep_names) else None
        )
        inputs = self._session.get_inputs()
        self._input_name = inputs[0].name if inputs else "pixel_values"

    def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
        """Detect visual document elements in `rgb` and return post-processed `PageLayoutResult`."""
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(score_threshold)
            or not (0.0 <= score_threshold <= 1.0)
        ):
            raise ValueError(
                f"score_threshold must be a finite float in [0.0, 1.0], got {score_threshold!r}"
            )

        rgb_arr = _normalize_rgb_image(rgb)
        h, w = rgb_arr.shape[:2]
        resized = cv2.resize(
            rgb_arr, (_EGRET_INPUT_SIZE, _EGRET_INPUT_SIZE), interpolation=cv2.INTER_LINEAR
        )
        scaled = resized.astype(np.float32) / np.float32(255.0)
        chw = np.ascontiguousarray(scaled.transpose(2, 0, 1)[None], dtype=np.float32)

        if self._gpu_lock is not None:
            with self._gpu_lock:
                outputs = self._session.run(None, {self._input_name: chw})
        else:
            outputs = self._session.run(None, {self._input_name: chw})
        if len(outputs) < 2:
            raise RuntimeError(
                f"Expected >= 2 outputs (logits, pred_boxes) from layout model, got {len(outputs)}."
            )
        logits = np.asarray(outputs[0], dtype=np.float32)
        pred_boxes = np.asarray(outputs[1], dtype=np.float32)
        logits_2d = logits[0] if logits.ndim == 3 else logits
        boxes_2d = pred_boxes[0] if pred_boxes.ndim == 3 else pred_boxes

        # Clip -logits before exp() so extreme negatives never overflow float32.
        neg_logits = np.clip(-logits_2d, np.float32(-88.0), np.float32(88.0))
        probs = np.float32(1.0) / (np.float32(1.0) + np.exp(neg_logits))
        class_ids = probs.argmax(axis=-1)
        scores = probs.max(axis=-1)

        raw_regions: list[LayoutRegion] = []
        w_f = float(w)
        h_f = float(h)
        for row_idx, (cid, sc, box) in enumerate(zip(class_ids, scores, boxes_2d, strict=True)):
            score_val = float(sc)
            if not math.isfinite(score_val) or score_val < score_threshold:
                continue
            cid_int = int(cid)
            if not (0 <= cid_int < len(LAYOUT_LABELS)):
                continue
            if not math.isfinite(float(logits_2d[row_idx, cid_int])):
                continue
            cx, cy, bw, bh = (float(v) for v in box)
            if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                continue
            x1 = max(0.0, min(w_f, (cx - bw * 0.5) * w_f))
            y1 = max(0.0, min(h_f, (cy - bh * 0.5) * h_f))
            x2 = max(0.0, min(w_f, (cx + bw * 0.5) * w_f))
            y2 = max(0.0, min(h_f, (cy + bh * 0.5) * h_f))
            if x2 <= x1 or y2 <= y1:
                continue
            raw_regions.append(
                LayoutRegion(
                    label=LAYOUT_LABELS[cid_int],
                    score=score_val,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        kept = _nms_same_class(raw_regions, _LAYOUT_NMS_IOU_THRESHOLD)
        regions_t = tuple(kept)
        return PageLayoutResult(
            regions=regions_t,
            tables=tuple(r for r in regions_t if r.label == "table"),
            pictures=tuple(r for r in regions_t if r.label == "picture"),
            captions=tuple(r for r in regions_t if r.label == "caption"),
        )


class _SharedLayoutModelCache:
    """Bounded, thread-safe cache sharing one ONNX session per `(model_path, provider, threads)`."""

    def __init__(self, max_entries: int = _MAX_CACHED_LAYOUT_MODELS) -> None:
        self._lock = threading.RLock()
        self._max_entries = max(1, max_entries)
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._key_locks: dict[tuple[Any, ...], list[Any]] = {}
        self._generation = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._generation += 1

    def get(self, key: tuple[Any, ...]) -> Any | None:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
            return val

    def get_or_create(self, key: tuple[Any, ...], factory: Callable[[], Any]) -> Any:
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                return existing
            lock_entry = self._key_locks.get(key)
            if lock_entry is None:
                key_lock = threading.RLock()
                self._key_locks[key] = [key_lock, 1]
            else:
                key_lock = cast(threading.RLock, lock_entry[0])
                lock_entry[1] = int(lock_entry[1]) + 1

        try:
            with key_lock:
                with self._lock:
                    existing = self._entries.get(key)
                    if existing is not None:
                        self._entries.move_to_end(key)
                        return existing
                    gen_before = self._generation
                created = factory()
                with self._lock:
                    existing = self._entries.get(key)
                    if existing is not None:
                        self._entries.move_to_end(key)
                        return existing
                    if self._generation == gen_before:
                        self._entries[key] = created
                        while len(self._entries) > self._max_entries:
                            self._entries.popitem(last=False)
                return created
        finally:
            with self._lock:
                ref = self._key_locks.get(key)
                if ref is not None:
                    remaining = int(ref[1]) - 1
                    if remaining <= 0:
                        del self._key_locks[key]
                    else:
                        ref[1] = remaining


_SHARED_LAYOUT_CACHE = _SharedLayoutModelCache()


def get_shared_orientation_classifier(
    *,
    lang_dir: Path | str | None = None,
    override_path: Path | str | None = None,
    intra_threads: int | None = None,
) -> OrientationClassifier:
    """Return a shared, thread-safe `OrientationClassifier` instance."""
    eff_threads = (
        max(1, int(intra_threads))
        if intra_threads is not None
        else min(4, max(1, detect_available_cpus()))
    )
    target_path, _ = _resolve_target_model_path(
        "ori", lang_dir=lang_dir, override_path=override_path
    )
    cache_key = ("ori", _path_cache_key(target_path), (CPU_EP,), eff_threads)

    def _build() -> OrientationClassifier:
        model_path = ensure_layout_model("ori", lang_dir=lang_dir, override_path=override_path)
        return OrientationClassifier(model_path, intra_threads=eff_threads)

    return cast(
        OrientationClassifier,
        _SHARED_LAYOUT_CACHE.get_or_create(cache_key, _build),
    )


def get_shared_layout_detector(
    accelerator: ResolvedAccelerator,
    *,
    lang_dir: Path | str | None = None,
    override_path: Path | str | None = None,
    intra_threads: int | None = None,
) -> LayoutDetector:
    """Return a shared, thread-safe `LayoutDetector` instance for `accelerator`."""
    eff_threads = (
        max(1, int(intra_threads)) if intra_threads is not None else compute_ort_intra_threads(1)
    )
    providers = _resolve_ort_providers(accelerator)
    provider_key = _provider_cache_key(providers)
    model_key = resolve_layout_model_key(accelerator)
    target_path, _ = _resolve_target_model_path(
        model_key, lang_dir=lang_dir, override_path=override_path
    )
    cache_key = (model_key, _path_cache_key(target_path), provider_key, eff_threads)

    def _build() -> LayoutDetector:
        model_path = ensure_layout_model(model_key, lang_dir=lang_dir, override_path=override_path)
        return LayoutDetector(model_path, accelerator, intra_threads=eff_threads)

    return cast(
        LayoutDetector,
        _SHARED_LAYOUT_CACHE.get_or_create(cache_key, _build),
    )
