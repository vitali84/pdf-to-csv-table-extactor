"""Offline unit tests for layout models, config validation, and ONNX inference engine."""

from __future__ import annotations

import hashlib
import http.client
import io
import math
import threading
import time
import urllib.request
import warnings
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.hardware import CPU_EP, CUDA_EP, ResolvedAccelerator
from pdf_table_extractor.layout import (
    _LAYOUT_MODELS,
    _SHARED_LAYOUT_CACHE,
    LAYOUT_LABELS,
    ORI_CONFIDENCE_THRESHOLD,
    LayoutDetector,
    LayoutModelStatus,
    LayoutRegion,
    OrientationClassifier,
    OrientationPrediction,
    PageLayoutResult,
    ensure_layout_model,
    get_layout_dir,
    get_layout_status,
    get_shared_layout_detector,
    get_shared_orientation_classifier,
    install_layout_models,
    remove_layout_models,
)
from pdf_table_extractor.models import (
    ExtractionConfig,
    ExtractionResult,
    LayoutMode,
    OcrToken,
    PageImage,
)
from pdf_table_extractor.pdf_loader import OpenedInputPages
from pdf_table_extractor.pipeline import extract_tables


class _FakeHTTPResponse:
    """Minimal streaming HTTP response context manager for mocked `urlopen` calls."""

    def __init__(self, payload: bytes, *, chunk_size: int = 7) -> None:
        self._buf = io.BytesIO(payload)
        self._chunk_size = chunk_size

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(self._chunk_size if n <= 0 else min(n, self._chunk_size))

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _reset_shared_layout_cache() -> Any:
    _SHARED_LAYOUT_CACHE.clear()
    yield
    _SHARED_LAYOUT_CACHE.clear()


def test_extraction_config_layout_validation() -> None:
    cfg_default = ExtractionConfig()
    mode_auto: LayoutMode = "auto"
    mode_always: LayoutMode = "always"
    assert cfg_default.layout == mode_auto
    assert cfg_default.layout_score_threshold == 0.45
    assert cfg_default.layout_model_path is None
    assert cfg_default.ori_model_path is None

    cfg_always = ExtractionConfig(
        layout=mode_always,
        layout_score_threshold=0.1,
        layout_model_path=Path("/tmp/custom_layout.onnx"),
        ori_model_path=Path("/tmp/custom_ori.onnx"),
    )
    assert cfg_always.layout == "always"
    assert cfg_always.layout_score_threshold == 0.1
    assert cfg_always.layout_model_path == Path("/tmp/custom_layout.onnx")
    assert cfg_always.ori_model_path == Path("/tmp/custom_ori.onnx")
    assert ExtractionConfig(layout_score_threshold=0.95).layout_score_threshold == 0.95

    for bad_mode in ("off", "invalid", ""):
        with pytest.raises(ValueError, match="Unsupported layout mode"):
            ExtractionConfig(layout=bad_mode)  # type: ignore[arg-type]

    for bad_thr in (0.09, 0.96, -0.1, 1.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="layout_score_threshold"):
            ExtractionConfig(layout_score_threshold=bad_thr)  # type: ignore[arg-type]

    result = ExtractionResult(
        source_pdf=Path("doc.pdf"),
        backend="opencv",
        resolved_device="cpu",
        execution_provider=CPU_EP,
        total_pages=4,
        processed_pages=[1, 2, 3, 4],
        raw_tables=[],
        groups=[],
        layout_pages=3,
    )
    assert result.layout_pages == 3
    assert result.to_dict()["layout_pages"] == 3
    default_res = ExtractionResult(
        source_pdf=Path("doc.pdf"),
        backend="opencv",
        resolved_device="cpu",
        execution_provider=CPU_EP,
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[],
    )
    assert default_res.layout_pages == 0
    assert default_res.to_dict()["layout_pages"] == 0


def test_orientation_classifier_preprocessing_and_angle_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ORI_CONFIDENCE_THRESHOLD == 0.70

    model_file = tmp_path / "pp_lcnet_doc_ori.onnx"
    model_file.write_bytes(b"mock-ori-model")

    captured_init: list[dict[str, Any]] = []
    captured_feeds: list[np.ndarray] = []
    probs_to_return = np.array([[0.91, 0.03, 0.03, 0.03]], dtype=np.float32)

    class _FakeOriSession:
        def __init__(
            self,
            path: str,
            *,
            sess_options: Any = None,
            providers: list[Any] | None = None,
        ) -> None:
            captured_init.append(
                {
                    "path": path,
                    "sess_options": sess_options,
                    "providers": providers,
                }
            )

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="x")]

        def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            captured_feeds.append(feed["x"].copy())
            return [probs_to_return]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeOriSession)
    monkeypatch.setattr("pdf_table_extractor.layout.detect_available_cpus", lambda: 8)

    clf = OrientationClassifier(model_file)
    assert len(captured_init) == 1
    assert captured_init[0]["providers"] == [CPU_EP]
    sess_opts = captured_init[0]["sess_options"]
    assert sess_opts.enable_cpu_mem_arena is False
    assert sess_opts.intra_op_num_threads == 4

    # Construct a 300x600 RGB image: short side=300 -> resized to 512x256,
    # then center-cropped 224x224 from x=[144..368], y=[16..240].
    # Paint the outer margins black and a centered 240x400 block solid (128, 64, 32)
    # so the entire 224x224 center crop is strictly (128, 64, 32).
    rgb = np.zeros((300, 600, 3), dtype=np.uint8)
    rgb[10:290, 140:460] = np.array([128, 64, 32], dtype=np.uint8)

    pred = clf.predict(rgb)
    assert isinstance(pred, OrientationPrediction)
    assert len(captured_feeds) == 1
    chw = captured_feeds[0]
    assert chw.shape == (1, 3, 224, 224)
    assert chw.dtype == np.float32
    assert chw.flags["C_CONTIGUOUS"]

    expected_c0 = (128.0 / 255.0 - 0.485) / 0.229
    expected_c1 = (64.0 / 255.0 - 0.456) / 0.224
    expected_c2 = (32.0 / 255.0 - 0.406) / 0.225
    assert np.allclose(chw[0, 0], expected_c0, atol=1e-5)
    assert np.allclose(chw[0, 1], expected_c1, atol=1e-5)
    assert np.allclose(chw[0, 2], expected_c2, atol=1e-5)

    expected_mapping = [
        (np.array([[0.95, 0.02, 0.02, 0.01]], dtype=np.float32), 0, 0, 0.95),
        (np.array([[0.02, 0.88, 0.05, 0.05]], dtype=np.float32), 90, 270, 0.88),
        (np.array([[0.01, 0.02, 0.92, 0.05]], dtype=np.float32), 180, 180, 0.92),
        (np.array([[0.03, 0.04, 0.03, 0.90]], dtype=np.float32), 270, 90, 0.90),
    ]
    for arr, exp_angle, exp_cw, exp_conf in expected_mapping:
        probs_to_return = arr
        res = clf.predict(rgb)
        assert res.angle_deg == exp_angle
        assert res.rotate_cw_to_upright == exp_cw
        assert math.isclose(res.confidence, exp_conf, rel_tol=1e-5)


def test_layout_detector_preprocessing_sigmoid_scaling_and_nms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(LAYOUT_LABELS) == 17
    assert LAYOUT_LABELS[0] == "caption"
    assert LAYOUT_LABELS[6] == "picture"
    assert LAYOUT_LABELS[8] == "table"
    assert LAYOUT_LABELS[16] == "key_value_region"

    model_file = tmp_path / "docling_layout_egret_medium.onnx"
    model_file.write_bytes(b"mock-egret-model")

    captured_init: list[dict[str, Any]] = []
    captured_feeds: list[np.ndarray] = []

    logits = np.full((1, 300, 17), -1000.0, dtype=np.float32)
    pred_boxes = np.zeros((1, 300, 4), dtype=np.float32)

    # Query 0: high-score table at center [0.5, 0.5, 0.4, 0.3] -> score sigmoid(3.0)
    logits[0, 0, 8] = 3.0
    pred_boxes[0, 0] = [0.5, 0.5, 0.4, 0.3]

    # Query 1: duplicate overlapping table (IoU >= 0.65 with Query 0) -> NMS suppressed
    logits[0, 1, 8] = 1.5
    pred_boxes[0, 1] = [0.51, 0.5, 0.4, 0.3]

    # Query 2: picture overlapping Query 0 (different class -> must NOT be suppressed)
    logits[0, 2, 6] = 2.0
    pred_boxes[0, 2] = [0.5, 0.5, 0.4, 0.3]

    # Query 3: caption near bottom-right corner extending outside [0, 1] -> clipped to W=800, H=1000
    logits[0, 3, 0] = 2.5
    pred_boxes[0, 3] = [0.95, 0.95, 0.3, 0.2]

    # Query 4: low-score table below 0.45 threshold -> sigmoid(-1.0) ~= 0.2689 -> filtered out
    logits[0, 4, 8] = -1.0
    pred_boxes[0, 4] = [0.2, 0.2, 0.1, 0.1]

    # Query 5: NaN logit score -> must be dropped (not bypass `< score_threshold`)
    logits[0, 5, 8] = np.nan
    pred_boxes[0, 5] = [0.5, 0.5, 0.2, 0.2]

    # Query 6: +inf logit score -> must be dropped
    logits[0, 6, 8] = np.inf
    pred_boxes[0, 6] = [0.3, 0.3, 0.2, 0.2]

    # Query 7: valid score with NaN / inf box coordinates -> must be dropped (not clamped to W/H)
    logits[0, 7, 8] = 3.5
    pred_boxes[0, 7] = [np.nan, 0.5, 0.2, 0.2]

    logits[0, 8, 6] = 3.5
    pred_boxes[0, 8] = [0.5, np.inf, 0.2, 0.2]

    class _FakeEgretSession:
        def __init__(
            self,
            path: str,
            *,
            sess_options: Any = None,
            providers: list[Any] | None = None,
        ) -> None:
            captured_init.append(
                {
                    "path": path,
                    "sess_options": sess_options,
                    "providers": providers,
                }
            )

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="pixel_values")]

        def run(self, _output_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            captured_feeds.append(feed["pixel_values"].copy())
            return [logits, pred_boxes]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeEgretSession)
    monkeypatch.setattr("pdf_table_extractor.layout.detect_available_cpus", lambda: 2)
    monkeypatch.setattr("pdf_table_extractor.layout.compute_ort_intra_threads", lambda _w=1: 2)

    acc = ResolvedAccelerator("auto", "cuda", 0, (CUDA_EP, CPU_EP), CUDA_EP, "cuda:0")
    detector = LayoutDetector(model_file, acc)
    assert len(captured_init) == 1
    assert captured_init[0]["providers"] == [CUDA_EP, CPU_EP]
    assert captured_init[0]["sess_options"].enable_cpu_mem_arena is False

    # Uniform RGB image (1000x800): verifies direct 640x640 /255.0 (no ImageNet mean/std).
    rgb = np.full((1000, 800, 3), [128, 64, 32], dtype=np.uint8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = detector.detect(rgb, score_threshold=0.45)

    overflow_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert overflow_warnings == []

    assert len(captured_feeds) == 1
    chw = captured_feeds[0]
    assert chw.shape == (1, 3, 640, 640)
    assert chw.dtype == np.float32
    assert np.allclose(chw[0, 0], 128.0 / 255.0, atol=1e-6)
    assert np.allclose(chw[0, 1], 64.0 / 255.0, atol=1e-6)
    assert np.allclose(chw[0, 2], 32.0 / 255.0, atol=1e-6)

    assert isinstance(result, PageLayoutResult)
    assert len(result.regions) == 3
    assert len(result.tables) == 1
    assert len(result.pictures) == 1
    assert len(result.captions) == 1

    tbl = result.tables[0]
    assert isinstance(tbl, LayoutRegion)
    assert tbl.label == "table"
    assert math.isclose(tbl.score, 1.0 / (1.0 + math.exp(-3.0)), rel_tol=1e-5)
    assert (round(tbl.x1, 3), round(tbl.y1, 3), round(tbl.x2, 3), round(tbl.y2, 3)) == (
        240.0,
        350.0,
        560.0,
        650.0,
    )

    cap = result.captions[0]
    assert (round(cap.x1, 3), round(cap.y1, 3), round(cap.x2, 3), round(cap.y2, 3)) == (
        640.0,
        850.0,
        800.0,
        1000.0,
    )


def test_ensure_layout_model_sha256_mismatch_cleans_part_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _FakeHTTPResponse(b"corrupted-onnx-payload"),
    )

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_layout_model("ori", lang_dir=tmp_path)

    layout_dir = tmp_path / "layout"
    leftovers = list(layout_dir.glob("*")) if layout_dir.exists() else []
    assert leftovers == []


def test_ensure_layout_model_http_exception_wrapped_and_cleans_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    class _IncompleteHTTPResponse:
        def __init__(self) -> None:
            self._calls = 0

        def read(self, _n: int = -1) -> bytes:
            self._calls += 1
            if self._calls == 1:
                return b"partial-chunk"
            raise http.client.IncompleteRead(b"partial-chunk", expected=1024)

        def __enter__(self) -> _IncompleteHTTPResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _IncompleteHTTPResponse(),
    )
    with pytest.raises(RuntimeError, match="Failed to download"):
        ensure_layout_model("ori", lang_dir=tmp_path)

    layout_dir = tmp_path / "layout"
    assert (list(layout_dir.glob("*")) if layout_dir.exists() else []) == []

    def _raise_remote_disconnected(*_args: Any, **_kwargs: Any) -> Any:
        raise http.client.RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_remote_disconnected)
    with pytest.raises(RuntimeError, match="Failed to download"):
        ensure_layout_model("ori", lang_dir=tmp_path)
    assert (list(layout_dir.glob("*")) if layout_dir.exists() else []) == []


def test_ensure_layout_model_oversized_download_aborts_and_cleans_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    assert _LAYOUT_MODELS["ori"].max_bytes == 16 * 1024 * 1024
    assert _LAYOUT_MODELS["layout"].max_bytes == 96 * 1024 * 1024

    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], max_bytes=32),
    )

    class _OversizedHTTPResponse:
        def __init__(self) -> None:
            self.reads = 0

        def read(self, _n: int = -1) -> bytes:
            self.reads += 1
            if self.reads > 3:
                raise AssertionError("Download must abort immediately once max_bytes is exceeded")
            return b"x" * 16

        def __enter__(self) -> _OversizedHTTPResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    resp = _OversizedHTTPResponse()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_args, **_kwargs: resp)

    with pytest.raises(RuntimeError, match="exceeded maximum allowed size"):
        ensure_layout_model("ori", lang_dir=tmp_path)

    assert resp.reads == 3
    layout_dir = tmp_path / "layout"
    assert (list(layout_dir.glob("*")) if layout_dir.exists() else []) == []

    # Exact max_bytes boundary with valid SHA-256 succeeds cleanly.
    exact_payload = b"y" * 32
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(
            _LAYOUT_MODELS["ori"],
            max_bytes=32,
            sha256=hashlib.sha256(exact_payload).hexdigest(),
        ),
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _FakeHTTPResponse(exact_payload, chunk_size=16),
    )
    cached = ensure_layout_model("ori", lang_dir=tmp_path)
    assert cached.read_bytes() == exact_payload


def test_ensure_layout_model_rejects_http_downgrade_redirect_and_cleans_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    class _RedirectHTTPResponse(_FakeHTTPResponse):
        def __init__(self, payload: bytes, final_url: str) -> None:
            super().__init__(payload)
            self._final_url = final_url

        def geturl(self) -> str:
            return self._final_url

    payload = b"redirected-ori-bytes"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(payload).hexdigest()),
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _RedirectHTTPResponse(
            payload, "http://insecure.example.com/pp_lcnet_doc_ori.onnx"
        ),
    )

    with pytest.raises(RuntimeError, match="non-HTTPS redirect"):
        ensure_layout_model("ori", lang_dir=tmp_path)

    layout_dir = tmp_path / "layout"
    assert (list(layout_dir.glob("*")) if layout_dir.exists() else []) == []

    # HTTPS redirect remains allowed.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _RedirectHTTPResponse(
            payload, "https://cdn.example.com/pp_lcnet_doc_ori.onnx"
        ),
    )
    cached = ensure_layout_model("ori", lang_dir=tmp_path)
    assert cached.read_bytes() == payload


def test_ensure_layout_model_offline_raises_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    def _forbid_http(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("HTTP download must not be attempted in offline mode")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_http)

    for offline_val in ("1", "true", "YES"):
        monkeypatch.setenv("PDF2CSV_OFFLINE", offline_val)
        with pytest.raises(RuntimeError, match="pdf2csv-tables layout install"):
            ensure_layout_model("layout", lang_dir=tmp_path)


def test_ensure_layout_model_env_and_config_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    layout_dir = get_layout_dir(tmp_path)
    layout_dir.mkdir(parents=True)

    cached_bytes = b"cached-layout-bytes"
    cached_sha = hashlib.sha256(cached_bytes).hexdigest()
    cached_file = layout_dir / _LAYOUT_MODELS["layout"].filename
    cached_file.write_bytes(cached_bytes)
    monkeypatch.setitem(
        _LAYOUT_MODELS, "layout", replace(_LAYOUT_MODELS["layout"], sha256=cached_sha)
    )

    env_file = tmp_path / "env_layout.onnx"
    env_file.write_bytes(b"env-layout-bytes")
    cfg_file = tmp_path / "cfg_layout.onnx"
    cfg_file.write_bytes(b"cfg-layout-bytes")

    # 1. Explicit override_path > env var > cache
    monkeypatch.setenv("PDF2CSV_LAYOUT_MODEL", str(env_file))
    assert ensure_layout_model("layout", lang_dir=tmp_path, override_path=cfg_file) == cfg_file

    # 2. Env var > cache
    assert ensure_layout_model("layout", lang_dir=tmp_path) == env_file

    # 3. Unset env var -> verified cache file
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL")
    assert ensure_layout_model("layout", lang_dir=tmp_path) == cached_file

    # 4. Explicit missing override raises FileNotFoundError instead of falling back
    with pytest.raises(FileNotFoundError):
        ensure_layout_model("layout", lang_dir=tmp_path, override_path=tmp_path / "missing.onnx")


def test_shared_layout_cache_thread_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)

    payload = b"valid-egret-bytes"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(payload).hexdigest()),
    )
    layout_dir = tmp_path / "layout"
    layout_dir.mkdir(parents=True)
    (layout_dir / _LAYOUT_MODELS["layout"].filename).write_bytes(payload)

    ctor_lock = threading.Lock()
    ctor_calls = 0

    class _CountingSession:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            nonlocal ctor_calls
            time.sleep(0.02)
            with ctor_lock:
                ctor_calls += 1

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="pixel_values")]

    monkeypatch.setattr("onnxruntime.InferenceSession", _CountingSession)

    acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    results: list[LayoutDetector] = []
    results_lock = threading.Lock()
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            det = get_shared_layout_detector(acc, lang_dir=tmp_path)
            with results_lock:
                results.append(det)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    assert len(results) == num_threads
    assert ctor_calls == 1
    assert all(det is results[0] for det in results)

    # Orientation classifier sharing across calls
    ori_payload = b"valid-ori-bytes"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(ori_payload).hexdigest()),
    )
    (layout_dir / _LAYOUT_MODELS["ori"].filename).write_bytes(ori_payload)
    c1 = get_shared_orientation_classifier(lang_dir=tmp_path)
    c2 = get_shared_orientation_classifier(lang_dir=tmp_path)
    assert c1 is c2
    assert ctor_calls == 2


def test_install_status_remove_layout_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    ori_bytes = b"fake-pp-lcnet-doc-ori-onnx"
    egret_bytes = b"fake-docling-layout-egret-medium-onnx"
    egret_fp32_bytes = b"fake-docling-layout-egret-medium-fp32-onnx"
    ori_sha = hashlib.sha256(ori_bytes).hexdigest()
    egret_sha = hashlib.sha256(egret_bytes).hexdigest()
    egret_fp32_sha = hashlib.sha256(egret_fp32_bytes).hexdigest()

    monkeypatch.setitem(_LAYOUT_MODELS, "ori", replace(_LAYOUT_MODELS["ori"], sha256=ori_sha))
    monkeypatch.setitem(
        _LAYOUT_MODELS, "layout", replace(_LAYOUT_MODELS["layout"], sha256=egret_sha)
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS, "layout_fp32", replace(_LAYOUT_MODELS["layout_fp32"], sha256=egret_fp32_sha)
    )
    monkeypatch.setattr("pdf_table_extractor.layout._has_gpu_ort_provider", lambda: False)

    http_calls: list[str] = []

    def _fake_urlopen(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        http_calls.append(url)
        if url == _LAYOUT_MODELS["ori"].url:
            return _FakeHTTPResponse(ori_bytes)
        if url == _LAYOUT_MODELS["layout"].url:
            return _FakeHTTPResponse(egret_bytes)
        if url == _LAYOUT_MODELS["layout_fp32"].url:
            return _FakeHTTPResponse(egret_fp32_bytes)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    before_statuses = get_layout_status(tmp_path)
    assert all(isinstance(st, LayoutModelStatus) for st in before_statuses)
    assert {st.key: st.installed for st in before_statuses} == {
        "ori": False,
        "layout": False,
        "layout_fp32": False,
    }
    assert all(st.sha256_ok is None and st.size_bytes is None for st in before_statuses)

    installed_paths = install_layout_models(lang_dir=tmp_path)
    assert len(installed_paths) == 2
    assert all(p.is_file() for p in installed_paths)
    assert list((tmp_path / "layout").glob("*.part")) == []
    assert len(http_calls) == 2

    # Second call with force=False must reuse verified cache with zero HTTP requests
    installed_again = install_layout_models(lang_dir=tmp_path, force=False)
    assert installed_again == installed_paths
    assert len(http_calls) == 2

    after_statuses = {st.key: st for st in get_layout_status(tmp_path)}
    assert after_statuses["ori"].installed is True
    assert after_statuses["ori"].sha256_ok is True
    assert after_statuses["ori"].size_bytes == len(ori_bytes)
    assert after_statuses["ori"].override_active is False

    assert after_statuses["layout"].installed is True
    assert after_statuses["layout"].sha256_ok is True
    assert after_statuses["layout"].size_bytes == len(egret_bytes)
    assert after_statuses["layout"].override_active is False
    assert after_statuses["layout_fp32"].installed is False

    # Installing --variant all adds the GPU FP32 model while reusing cached ori + CPU INT8.
    all_paths = install_layout_models(lang_dir=tmp_path, variant="all")
    assert len(all_paths) == 3
    assert len(http_calls) == 3
    assert get_layout_status(tmp_path)[2].installed is True
    assert get_layout_status(tmp_path)[2].sha256_ok is True

    assert remove_layout_models(lang_dir=tmp_path) is True
    assert all(not p.exists() for p in all_paths)
    assert remove_layout_models(lang_dir=tmp_path) is False
    assert {st.key: st.installed for st in get_layout_status(tmp_path)} == {
        "ori": False,
        "layout": False,
        "layout_fp32": False,
    }


def test_shared_layout_cache_no_deadlock_with_install_and_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent cache lookup/miss never deadlocks with force install or remove."""
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    ori_bytes = b"ori-lock-test"
    egret_bytes = b"egret-lock-test"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(ori_bytes).hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(egret_bytes).hexdigest()),
    )

    layout_dir = tmp_path / "layout"
    layout_dir.mkdir(parents=True)
    (layout_dir / _LAYOUT_MODELS["ori"].filename).write_bytes(ori_bytes)
    (layout_dir / _LAYOUT_MODELS["layout"].filename).write_bytes(egret_bytes)

    class _FastSession:
        def __init__(self, path: str, **_kwargs: Any) -> None:
            self.name = "pixel_values" if "egret" in path else "x"

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name=self.name)]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FastSession)

    # Pre-populate the ori entry in _SHARED_LAYOUT_CACHE before starting the force download.
    cached_ori = get_shared_orientation_classifier(lang_dir=tmp_path)
    acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")

    in_download = threading.Event()
    allow_download_finish = threading.Event()
    miss_waiting_on_download_lock = threading.Event()
    errors: list[BaseException] = []

    real_ensure = ensure_layout_model

    def _spy_ensure(key: Any, **kwargs: Any) -> Path:
        if key == "layout":
            miss_waiting_on_download_lock.set()
        return real_ensure(key, **kwargs)

    monkeypatch.setattr("pdf_table_extractor.layout.ensure_layout_model", _spy_ensure)

    def _blocking_urlopen(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url == _LAYOUT_MODELS["ori"].url:
            in_download.set()
            assert allow_download_finish.wait(timeout=2.0), (
                "Timed out waiting to finish download (cache lock blocked unrelated ori lookup)"
            )
            return _FakeHTTPResponse(ori_bytes)
        if url == _LAYOUT_MODELS["layout"].url:
            return _FakeHTTPResponse(egret_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _blocking_urlopen)

    def _run_force_install() -> None:
        try:
            install_layout_models(lang_dir=tmp_path, force=True)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _run_layout_miss() -> None:
        try:
            get_shared_layout_detector(acc, lang_dir=tmp_path)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_install = threading.Thread(target=_run_force_install)
    t_install.start()
    assert in_download.wait(timeout=2.0)

    # Start a concurrent cache-miss get_shared_layout_detector (blocks on _LAYOUT_DOWNLOAD_LOCK,
    # must NOT hold _SHARED_LAYOUT_CACHE._lock while waiting!).
    t_miss = threading.Thread(target=_run_layout_miss)
    t_miss.start()
    assert miss_waiting_on_download_lock.wait(timeout=2.0)

    # Meanwhile an unrelated cache lookup (or shared ori lookup) must NOT be stalled by the
    # download lock or cache-miss thread, and unblocking the download must not AB-BA deadlock.
    ori_result: list[OrientationClassifier] = []

    def _run_unrelated_ori() -> None:
        try:
            ori_result.append(get_shared_orientation_classifier(lang_dir=tmp_path))
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_ori = threading.Thread(target=_run_unrelated_ori)
    t_ori.start()
    t_ori.join(timeout=1.5)
    assert not t_ori.is_alive(), "Unrelated cache lookup stalled while download lock was held"
    assert len(ori_result) == 1 and ori_result[0] is cached_ori

    allow_download_finish.set()
    t_install.join(timeout=2.0)
    t_miss.join(timeout=2.0)
    assert not t_install.is_alive(), "install_layout_models(force=True) deadlocked"
    assert not t_miss.is_alive(), "get_shared_layout_detector deadlocked"
    assert errors == []

    # Stress concurrent get_shared_* alongside remove_layout_models & force install.
    stop = threading.Event()
    stress_errors: list[BaseException] = []

    def _stress_reader() -> None:
        try:
            while not stop.is_set():
                try:
                    get_shared_layout_detector(acc, lang_dir=tmp_path)
                    get_shared_orientation_classifier(lang_dir=tmp_path)
                except FileNotFoundError:
                    pass
                except RuntimeError as exc:
                    # Expected transiently if files are unlinked mid-check before reinstall.
                    if "not cached" not in str(exc):
                        raise
        except BaseException as exc:  # pragma: no cover
            stress_errors.append(exc)

    def _stress_mutator() -> None:
        try:
            for _ in range(5):
                remove_layout_models(lang_dir=tmp_path)
                install_layout_models(lang_dir=tmp_path, force=True)
        except BaseException as exc:  # pragma: no cover
            stress_errors.append(exc)

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, **_kw: _FakeHTTPResponse(
            ori_bytes
            if (req.full_url if hasattr(req, "full_url") else str(req)) == _LAYOUT_MODELS["ori"].url
            else egret_bytes
        ),
    )
    readers = [threading.Thread(target=_stress_reader) for _ in range(4)]
    mutator = threading.Thread(target=_stress_mutator)
    for t in readers:
        t.start()
    mutator.start()
    mutator.join(timeout=5.0)
    stop.set()
    for t in readers:
        t.join(timeout=5.0)
    assert not mutator.is_alive()
    assert all(not t.is_alive() for t in readers)
    assert stress_errors == []


def _draw_bordered_grid_image(
    width: int,
    height: int,
    grids: list[tuple[int, int, int, int, int, int]],
    *,
    extra_ink_rects: Sequence[tuple[int, int, int, int]] = (),
) -> Image.Image:
    """Render a white RGB image with crisp 3px black grid lines and optional dark ink blocks."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x1, y1, x2, y2, n_rows, n_cols in grids:
        for r in range(n_rows + 1):
            y = round(y1 + (y2 - y1) * r / float(n_rows))
            draw.line([(x1, y), (x2, y)], fill=(0, 0, 0), width=3)
        for c in range(n_cols + 1):
            x = round(x1 + (x2 - x1) * c / float(n_cols))
            draw.line([(x, y1), (x, y2)], fill=(0, 0, 0), width=3)
    for rx1, ry1, rx2, ry2 in extra_ink_rects:
        draw.rectangle([rx1, ry1, rx2, ry2], fill=(20, 20, 20))
    return img


def _make_grid_native_tokens(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    rows: list[list[str]],
) -> tuple[OcrToken, ...]:
    """Place native OcrTokens cleanly inside cell centers for `rows`."""
    n_rows = len(rows)
    n_cols = len(rows[0])
    tokens: list[OcrToken] = []
    row_h = (y2 - y1) / float(n_rows)
    col_w = (x2 - x1) / float(n_cols)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            if not val:
                continue
            cx = x1 + (c_idx + 0.5) * col_w
            cy = y1 + (r_idx + 0.5) * row_h
            tokens.append(
                OcrToken(
                    text=val,
                    x1=cx - 30.0,
                    y1=cy - 10.0,
                    x2=cx + 30.0,
                    y2=cy + 10.0,
                    confidence=1.0,
                )
            )
    return tuple(tokens)


def _mock_opened_pages(
    monkeypatch: pytest.MonkeyPatch,
    pages: list[PageImage],
    *,
    estimated_ocr_pages: int = 0,
) -> None:
    """Patch `open_input_pages` in `pipeline` to yield deterministic offline `PageImage`s."""

    def _fake_open(*_args: Any, **_kwargs: Any) -> OpenedInputPages:
        return OpenedInputPages(
            total_pages=len(pages),
            selected_count=len(pages),
            estimated_ocr_pages=estimated_ocr_pages,
            source_path=Path("offline_mock.pdf"),
            warnings=[],
            pages=iter(pages),
        )

    monkeypatch.setattr("pdf_table_extractor.pipeline.open_input_pages", _fake_open)


def _forbid_network_and_onnx(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Offline integration test hit network/ONNX: {args} {kwargs}")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    monkeypatch.setattr("pdf_table_extractor.layout.ensure_layout_model", _boom)


def _noop_deskew(monkeypatch: pytest.MonkeyPatch) -> None:
    def _passthru(img: Image.Image, **_kw: Any) -> tuple[Image.Image, float]:
        return img, 0.0

    monkeypatch.setattr("pdf_table_extractor.preprocess.deskew_image", _passthru)
    monkeypatch.setattr("pdf_table_extractor.backends.opencv_backend.deskew_image", _passthru)


def test_pure_digital_clean_bordered_skips_layout_zero_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    rows = [["Item", "Qty", "Price"], ["Widget", "4", "$10"], ["Gadget", "2", "$25"]]
    img = _draw_bordered_grid_image(1000, 1200, [(100, 120, 700, 360, 3, 3)])
    tokens = _make_grid_native_tokens(100, 120, 700, 360, rows)
    page = PageImage(1, 0, img, 1000, 1200, "render", native_tokens=tokens, has_native_text=True)

    detect_calls = 0
    ori_calls = 0

    class _SpyOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            nonlocal ori_calls
            ori_calls += 1
            return OrientationPrediction(0, 0, 0.99)

    class _SpyDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            return PageLayoutResult((), (), (), ())

    monkeypatch.setattr(OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _SpyOri())
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _SpyDetector())
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )

    for workers in (1, 2):
        detect_calls = 0
        ori_calls = 0
        _mock_opened_pages(monkeypatch, [replace(page)], estimated_ocr_pages=0)
        res = extract_tables(
            "dummy.pdf",
            ExtractionConfig(device="cpu", layout="auto", workers=workers),
            backend=OpenCVBackend(),
        )
        assert detect_calls == 0
        assert ori_calls == 0
        assert res.layout_pages == 0
        assert res.native_text_pages == 1
        assert res.ocr_pages == 0
        assert len(res.groups) == 1
        assert res.groups[0].csv_rows() == rows


def test_pure_digital_always_mode_runs_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_network_and_onnx(monkeypatch)
    rows = [["Item", "Qty", "Price"], ["Widget", "4", "$10"], ["Gadget", "2", "$25"]]
    img = _draw_bordered_grid_image(1000, 1200, [(100, 120, 700, 360, 3, 3)])
    tokens = _make_grid_native_tokens(100, 120, 700, 360, rows)
    page = PageImage(1, 0, img, 1000, 1200, "render", native_tokens=tokens, has_native_text=True)

    detect_calls = 0
    ori_calls = 0
    tbl_reg = LayoutRegion("table", 0.95, 95.0, 115.0, 705.0, 365.0)

    class _SpyOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            nonlocal ori_calls
            ori_calls += 1
            return OrientationPrediction(0, 0, 0.99)

    class _SpyDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            return PageLayoutResult((tbl_reg,), (tbl_reg,), (), ())

    monkeypatch.setattr(OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _SpyOri())
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _SpyDetector())
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )
    _mock_opened_pages(monkeypatch, [page], estimated_ocr_pages=0)

    res = extract_tables(
        "dummy.pdf",
        ExtractionConfig(device="cpu", layout="always", workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_calls == 1
    assert ori_calls == 0
    assert res.layout_pages == 1
    assert res.native_text_pages == 1
    assert res.ocr_pages == 0
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == rows

    from pdf_table_extractor.exporter import build_manifest

    assert build_manifest(res, {})["layout_pages"] == 1


def test_pure_digital_1row_zebra_banner_and_sparse_chart_trigger_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("doc_ori not needed on digital")),
    )

    # Case A: 1-row shaded banner grid at top of 4-row zebra borderless table.
    zebra_rows = [
        ["Code", "Product", "Total"],
        ["A1", "Sensor", "$100"],
        ["A2", "Motor", "$200"],
        ["A3", "Relay", "$300"],
    ]
    zebra_img = _draw_bordered_grid_image(1000, 1200, [(100, 100, 700, 160, 1, 3)])
    zebra_tokens = _make_grid_native_tokens(100, 100, 700, 340, zebra_rows)
    zebra_page = PageImage(
        1, 0, zebra_img, 1000, 1200, "render", native_tokens=zebra_tokens, has_native_text=True
    )

    detect_calls = 0
    zebra_tbl_reg = LayoutRegion("table", 0.93, 95.0, 95.0, 705.0, 345.0)

    class _ZebraDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            return PageLayoutResult((zebra_tbl_reg,), (zebra_tbl_reg,), (), ())

    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _ZebraDetector())
    _mock_opened_pages(monkeypatch, [zebra_page], estimated_ocr_pages=0)
    res_zebra = extract_tables(
        "zebra.pdf",
        ExtractionConfig(device="cpu", layout="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_calls == 1
    assert res_zebra.layout_pages == 1
    assert res_zebra.native_text_pages == 1
    assert len(res_zebra.groups) == 1
    assert res_zebra.groups[0].csv_rows() == zebra_rows

    # Case B: 5x6 sparse gridded chart (< 25% fill) + clean 3x2 real bordered table.
    chart_rows = [["0", "", "", "", "", ""], ["", "", "10", "", "", ""]]
    real_rows = [["Metric", "Value"], ["Temp", "22C"], ["Load", "80%"]]
    chart_img = _draw_bordered_grid_image(
        1000,
        1200,
        [(100, 100, 700, 400, 5, 6), (100, 500, 700, 740, 3, 2)],
    )
    chart_tokens = (
        OcrToken("0", 120, 120, 150, 145, 1.0),
        OcrToken("10", 320, 240, 360, 265, 1.0),
        *_make_grid_native_tokens(100, 500, 700, 740, real_rows),
    )
    _ = chart_rows
    chart_page = PageImage(
        1, 0, chart_img, 1000, 1200, "render", native_tokens=chart_tokens, has_native_text=True
    )

    detect_calls = 0
    pic_reg = LayoutRegion("picture", 0.90, 95.0, 95.0, 705.0, 405.0)
    real_reg = LayoutRegion("table", 0.94, 95.0, 495.0, 705.0, 745.0)

    class _ChartDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            return PageLayoutResult((pic_reg, real_reg), (real_reg,), (pic_reg,), ())

    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _ChartDetector())
    _mock_opened_pages(monkeypatch, [chart_page], estimated_ocr_pages=0)
    res_chart = extract_tables(
        "chart.pdf",
        ExtractionConfig(device="cpu", layout="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_calls == 1
    assert res_chart.layout_pages == 1
    assert len(res_chart.groups) == 1
    assert res_chart.groups[0].csv_rows() == real_rows


def test_scanned_non_table_page_skips_ocr_completely(monkeypatch: pytest.MonkeyPatch) -> None:
    _forbid_network_and_onnx(monkeypatch)
    scan_img = _draw_bordered_grid_image(
        800,
        1000,
        [],
        extra_ink_rects=[(100, 120, 680, 145), (100, 180, 650, 205), (100, 240, 690, 265)],
    )
    scan_page = PageImage(1, 0, scan_img, 800, 1000, "image")

    ori_calls = 0
    detect_calls = 0

    class _UprightOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            nonlocal ori_calls
            ori_calls += 1
            return OrientationPrediction(0, 0, 0.92)

    class _ProseDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            txt = LayoutRegion("text", 0.95, 90.0, 110.0, 700.0, 280.0)
            return PageLayoutResult((txt,), (), (), ())

    monkeypatch.setattr(
        OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _UprightOri()
    )
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _ProseDetector())
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must be skipped")),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Legacy OCR must be skipped")),
    )
    _mock_opened_pages(monkeypatch, [scan_page], estimated_ocr_pages=1)

    res = extract_tables(
        "prose_scan.pdf",
        ExtractionConfig(device="cpu", layout="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert ori_calls == 1
    assert detect_calls == 1
    assert res.groups == []
    assert res.layout_pages == 1
    assert res.ocr_pages == 1
    assert res.rotated_pages == {}


def test_scanned_rotated_90_cw_rotates_before_deskew_and_runs_layout_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    # 1000x800 sideways (90 deg CW) scan; after 270 deg CW upright rotation becomes 800x1000.
    events: list[tuple[str, Any]] = []

    class _Rot90Ori:
        def predict(self, rgb: np.ndarray) -> OrientationPrediction:
            events.append(("ori", (rgb.shape[1], rgb.shape[0])))
            return OrientationPrediction(90, 270, 0.92)

    def _spy_deskew(image: Image.Image, *, max_angle: float = 15.0) -> tuple[Image.Image, float]:
        _ = max_angle
        events.append(("deskew", image.size))
        return image, 0.0

    class _UprightTableDetector:
        def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            events.append(("detect", (rgb.shape[1], rgb.shape[0])))
            tbl = LayoutRegion("table", 0.94, 80.0, 120.0, 720.0, 420.0)
            return PageLayoutResult((tbl,), (tbl,), (), ())

    ocr_calls: list[tuple[tuple[int, int], tuple[int, int, int, int] | None, bool]] = []

    def _fake_selective_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, auto_state, orientation_probe)
        ocr_calls.append(((page.width, page.height), crop_box, detect_borderless))
        return [
            OcrToken("Item", 120, 150, 240, 185, 0.98),
            OcrToken("Qty", 460, 150, 560, 185, 0.98),
            OcrToken("Bolt", 120, 260, 240, 295, 0.97),
            OcrToken("12", 460, 260, 560, 295, 0.97),
        ]

    monkeypatch.setattr(
        OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _Rot90Ori()
    )
    monkeypatch.setattr(
        OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _UprightTableDetector()
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fake_selective_ocr)
    monkeypatch.setattr("pdf_table_extractor.preprocess.deskew_image", _spy_deskew)
    monkeypatch.setattr("pdf_table_extractor.backends.opencv_backend.deskew_image", _spy_deskew)

    for workers in (1, 2):
        events.clear()
        ocr_calls.clear()
        # Draw dark bars inside the 1000x800 sideways page (non-blank).
        sideways_img = _draw_bordered_grid_image(
            1000,
            800,
            [],
            extra_ink_rects=[(150, 120, 350, 680), (450, 120, 650, 680)],
        )
        scan_page = PageImage(1, 0, sideways_img, 1000, 800, "image")
        _mock_opened_pages(monkeypatch, [scan_page], estimated_ocr_pages=1)
        res = extract_tables(
            "rot90.pdf",
            ExtractionConfig(device="cpu", layout="auto", deskew=True, workers=workers),
            backend=OpenCVBackend(),
        )
        assert events == [
            ("ori", (1000, 800)),
            ("deskew", (800, 1000)),
            ("detect", (800, 1000)),
        ]
        assert len(ocr_calls) == 1
        assert ocr_calls[0][0] == (800, 1000)
        assert ocr_calls[0][1] is not None
        assert ocr_calls[0][2] is False
        assert res.rotated_pages == {1: 270}
        assert res.layout_pages == 1
        assert res.ocr_pages == 1
        assert len(res.groups) == 1
        assert res.groups[0].csv_rows() == [["Item", "Qty"], ["Bolt", "12"]]


def test_scanned_rtl_low_ori_conf_0_tables_falls_back_to_ocr_orientation_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    class _LowConfOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            return OrientationPrediction(180, 180, 0.49)

    monkeypatch.setattr(
        OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _LowConfOri()
    )

    # Part A: doc_ori conf=0.49 (< 0.70) and egret-medium finds 0 tables on upside-down page ->
    # MUST NOT short-circuit to []; MUST invoke OCR with orientation_probe and recover after 180°!
    detect_calls_a = 0
    seen_probes_a: list[bool] = []

    class _RtlZeroThenOneDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls_a
            _ = score_threshold
            detect_calls_a += 1
            if detect_calls_a == 1:
                return PageLayoutResult((), (), (), ())
            tbl = LayoutRegion("table", 0.91, 80.0, 120.0, 720.0, 420.0)
            return PageLayoutResult((tbl,), (tbl,), (), ())

    def _rtl_probe_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state)
        seen_probes_a.append(orientation_probe is not None)
        if page.rotation_angle == 0:
            assert orientation_probe is not None
            orientation_probe["rotate_cw"] = 180
            return []
        return [
            OcrToken("שם", 500, 150, 620, 185, 0.96),
            OcrToken("כמות", 150, 150, 270, 185, 0.96),
            OcrToken("פריט", 500, 260, 620, 295, 0.95),
            OcrToken("7", 150, 260, 240, 295, 0.95),
        ]

    monkeypatch.setattr(
        OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _RtlZeroThenOneDetector()
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _rtl_probe_ocr)

    scan_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(100, 150, 700, 400)])
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, scan_img, 800, 1000, "image")], estimated_ocr_pages=1
    )
    res_a = extract_tables(
        "rtl_180_0tbl.pdf",
        ExtractionConfig(device="cpu", auto_rotate=True, ocr_lang="he", workers=1),
        backend=OpenCVBackend(),
    )
    assert seen_probes_a == [True, False]
    assert detect_calls_a == 2
    assert res_a.rotated_pages == {1: 180}
    assert res_a.layout_pages == 1
    assert len(res_a.groups) == 1

    # Part B: doc_ori conf=0.49 and egret-medium finds >= 1 table -> orientation_probe MUST still
    # be passed into ROI OCR so upside-down RTL tables still rotate upright cleanly.
    seen_probes_b: list[bool] = []

    class _AlwaysTableDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            tbl = LayoutRegion("table", 0.91, 80.0, 120.0, 720.0, 420.0)
            return PageLayoutResult((tbl,), (tbl,), (), ())

    def _rtl_roi_probe_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state)
        seen_probes_b.append(orientation_probe is not None)
        if page.rotation_angle == 0:
            assert orientation_probe is not None
            orientation_probe["rotate_cw"] = 180
            return []
        return [
            OcrToken("שם", 500, 150, 620, 185, 0.96),
            OcrToken("כמות", 150, 150, 270, 185, 0.96),
            OcrToken("פריט", 500, 260, 620, 295, 0.95),
            OcrToken("7", 150, 260, 240, 295, 0.95),
        ]

    monkeypatch.setattr(
        OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _AlwaysTableDetector()
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _rtl_roi_probe_ocr)
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, scan_img, 800, 1000, "image")], estimated_ocr_pages=1
    )
    res_b = extract_tables(
        "rtl_180_1tbl.pdf",
        ExtractionConfig(device="cpu", auto_rotate=True, ocr_lang="he", workers=1),
        backend=OpenCVBackend(),
    )
    assert seen_probes_b == [True, False]
    assert res_b.rotated_pages == {1: 180}
    assert res_b.layout_pages == 1
    assert len(res_b.groups) == 1


def test_hybrid_photo_report_preserves_native_tokens_while_bates_rotated_scan_rotates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    # Subcase A: Hybrid page with upright native table + large photo -> doc_ori NOT called,
    # native table extracted with 0 ms OCR, photo bordered FP vetoed.
    photo_img = _draw_bordered_grid_image(
        800,
        1000,
        [(80, 80, 680, 280, 3, 2), (80, 420, 680, 860, 4, 4)],
    )
    native_rows = [["Metric", "Result"], ["CBR", "94%"], ["Pass", "OK"]]
    native_toks = _make_grid_native_tokens(80, 80, 680, 280, native_rows)
    photo_page = PageImage(
        1,
        0,
        photo_img,
        800,
        1000,
        "render",
        native_tokens=native_toks,
        has_native_text=True,
        has_raster_scan=True,
    )

    tbl_reg = LayoutRegion("table", 0.94, 75.0, 75.0, 685.0, 285.0)
    pic_reg = LayoutRegion("picture", 0.92, 75.0, 415.0, 685.0, 865.0)

    class _PhotoDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            return PageLayoutResult((tbl_reg, pic_reg), (tbl_reg,), (pic_reg,), ())

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda _rgb: (_ for _ in ()).throw(
                AssertionError("doc_ori must NOT be called when native-populated table exists")
            )
        ),
    )
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _PhotoDetector())
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must NOT run on photo page")),
    )
    _mock_opened_pages(monkeypatch, [photo_page], estimated_ocr_pages=1)

    res_photo = extract_tables(
        "photo_report.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_photo.native_text_pages == 1
    assert res_photo.ocr_pages == 0
    assert res_photo.layout_pages == 1
    assert res_photo.rotated_pages == {}
    assert len(res_photo.groups) == 1
    assert res_photo.groups[0].csv_rows() == native_rows

    # Subcase B: Hybrid page with tiny native Bates stamp + 0 native-populated tables (90° CW
    # rotated raster scan) -> doc_ori IS called, rotates 270° CW, re-runs egret-medium, OCRs table.
    bates_sideways_img = _draw_bordered_grid_image(
        1000, 800, [], extra_ink_rects=[(150, 120, 750, 620)]
    )
    bates_page = PageImage(
        1,
        0,
        bates_sideways_img,
        1000,
        800,
        "render",
        native_tokens=(OcrToken("BATES-0042", 20, 20, 140, 45, 1.0),),
        has_native_text=True,
        has_raster_scan=True,
    )

    ori_calls = 0
    bates_detect_sizes: list[tuple[int, int]] = []

    class _BatesOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            nonlocal ori_calls
            ori_calls += 1
            return OrientationPrediction(90, 270, 0.93)

    class _BatesDetector:
        def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            bates_detect_sizes.append((rgb.shape[1], rgb.shape[0]))
            if rgb.shape[1] == 1000:
                return PageLayoutResult((), (), (), ())
            reg = LayoutRegion("table", 0.92, 80.0, 120.0, 720.0, 420.0)
            return PageLayoutResult((reg,), (reg,), (), ())

    def _bates_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state, orientation_probe)
        assert (page.width, page.height) == (800, 1000)
        return [
            OcrToken("Code", 120, 150, 240, 185, 0.98),
            OcrToken("Amount", 460, 150, 600, 185, 0.98),
            OcrToken("B-1", 120, 260, 240, 295, 0.97),
            OcrToken("$99", 460, 260, 560, 295, 0.97),
        ]

    monkeypatch.setattr(
        OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _BatesOri()
    )
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _BatesDetector())
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _bates_ocr)
    _mock_opened_pages(monkeypatch, [bates_page], estimated_ocr_pages=1)

    res_bates = extract_tables(
        "bates_rotated.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert ori_calls == 1
    assert bates_detect_sizes == [(1000, 800), (800, 1000)]
    assert res_bates.layout_pages == 1
    assert res_bates.rotated_pages == {1: 270}
    assert res_bates.ocr_pages == 1
    assert res_bates.native_text_pages == 0
    assert len(res_bates.groups) == 1
    assert res_bates.groups[0].csv_rows() == [["Code", "Amount"], ["B-1", "$99"]]


def test_no_borderless_skips_unbordered_layout_table_rois(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda _rgb: OrientationPrediction(0, 0, 0.95)),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )

    # Case A: Unbordered layout table ROI with borderless_tables=False -> 0 OCR calls, [].
    unbordered_img = _draw_bordered_grid_image(
        800, 1000, [], extra_ink_rects=[(120, 200, 680, 420)]
    )
    tbl_reg = LayoutRegion("table", 0.91, 100.0, 180.0, 700.0, 440.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((tbl_reg,), (tbl_reg,), (), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, unbordered_img, 800, 1000, "image")], estimated_ocr_pages=1
    )
    res_unbordered = extract_tables(
        "unbordered_no_bl.pdf",
        ExtractionConfig(device="cpu", borderless_tables=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_unbordered.groups == []
    assert res_unbordered.layout_pages == 1

    # Case B: Bordered grid overlapped by picture + borderless_tables=False -> FP vetoed, [].
    chart_img = _draw_bordered_grid_image(800, 1000, [(100, 120, 650, 520, 4, 4)])
    pic_reg = LayoutRegion("picture", 0.92, 95.0, 115.0, 655.0, 525.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((pic_reg,), (), (pic_reg,), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, chart_img, 800, 1000, "image")], estimated_ocr_pages=1
    )
    res_chart = extract_tables(
        "chart_no_bl.pdf",
        ExtractionConfig(device="cpu", borderless_tables=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_chart.groups == []
    assert res_chart.layout_pages == 1


def test_caption_box_attaches_external_title_from_native_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    tbl_rows = [["Quarter", "Revenue"], ["Q1", "$1.2M"], ["Q2", "$1.5M"]]
    cap_tokens = (
        OcrToken("Table", 110, 172, 165, 194, 1.0),
        OcrToken("1:", 172, 172, 195, 194, 1.0),
        OcrToken("Quarterly", 202, 172, 295, 194, 1.0),
        OcrToken("Revenue", 302, 172, 390, 194, 1.0),
    )
    tbl_tokens = _make_grid_native_tokens(100, 216, 700, 390, tbl_rows)
    page = PageImage(
        1,
        0,
        Image.new("RGB", (800, 1000), (255, 255, 255)),
        800,
        1000,
        "render",
        native_tokens=(*cap_tokens, *tbl_tokens),
        has_native_text=True,
    )

    cap_reg = LayoutRegion("caption", 0.88, 100.0, 170.0, 410.0, 196.0)
    tbl_reg = LayoutRegion("table", 0.94, 100.0, 216.0, 700.0, 390.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("doc_ori not needed")),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult(
                (cap_reg, tbl_reg), (tbl_reg,), (), (cap_reg,)
            )
        ),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )
    _mock_opened_pages(monkeypatch, [page], estimated_ocr_pages=0)

    res = extract_tables(
        "caption_table.pdf",
        ExtractionConfig(device="cpu", layout="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert res.layout_pages == 1
    assert res.native_text_pages == 1
    assert res.ocr_pages == 0
    assert len(res.raw_tables) == 1
    assert res.raw_tables[0].title == "Table 1: Quarterly Revenue"
    assert len(res.groups) == 1
    assert res.groups[0].title == "Table 1: Quarterly Revenue"
    assert res.groups[0].csv_rows() == tbl_rows


def test_blank_scanned_page_exits_before_preprocess_ori_layout_and_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.preprocess_page",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("preprocess_page must not run")),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.preprocess_page",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("preprocess_page must not run")),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.preprocess.deskew_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("deskew_image must not run")),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.deskew_image",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("deskew_image must not run")),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.get_shared_orientation_classifier",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("doc_ori must not run on blank")),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.get_shared_layout_detector",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("egret-medium must not run on blank")
        ),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_det_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR Det must not run on blank")),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_rec_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR Rec must not run on blank")),
    )

    blank_img = Image.new("RGB", (800, 1000), (255, 255, 255))
    for layout_mode in ("auto", "always"):
        for workers in (1, 2):
            blank_page = PageImage(1, 0, blank_img, 800, 1000, "image")
            _mock_opened_pages(monkeypatch, [blank_page], estimated_ocr_pages=1)
            res = extract_tables(
                "blank.pdf",
                ExtractionConfig(
                    device="cpu",
                    layout=layout_mode,  # type: ignore[arg-type]
                    deskew=True,
                    auto_rotate=True,
                    workers=workers,
                ),
                backend=OpenCVBackend(),
            )
            assert res.groups == []
            assert res.layout_pages == 0
            assert res.rotated_pages == {}

    # Also verify blank fast-exit with custom layout/OCR hooks active & text_source="native".
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("doc_ori must not run on blank")),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("egret-medium must not run on blank")
        ),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run on blank")),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Legacy OCR must not run on blank")
        ),
    )
    for text_src in ("auto", "native"):
        _mock_opened_pages(
            monkeypatch,
            [PageImage(1, 0, blank_img, 800, 1000, "image")],
            estimated_ocr_pages=1 if text_src == "auto" else 0,
        )
        res_hook = extract_tables(
            "blank_hooks.pdf",
            ExtractionConfig(device="cpu", text_source=text_src, deskew=True, workers=1),  # type: ignore[arg-type]
            backend=OpenCVBackend(),
        )
        assert res_hook.groups == []
        assert res_hook.layout_pages == 0


def test_promoted_3col_aligned_text_region_borderless_recall_and_no_borderless_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.conftest import _load_font

    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    # Render a bare 3-column vertically aligned whitespace table (4 rows x 3 columns).
    col_xs = [120, 520, 920]
    row_ys = [220, 290, 360, 430]
    rows = [
        ["Employee", "Department", "Extension"],
        ["Alice Cohen", "Finance", "4102"],
        ["David Miller", "Operations", "4218"],
        ["Sarah Patel", "Logistics", "4390"],
    ]
    tbl_img = Image.new("RGB", (1400, 1000), (255, 255, 255))
    draw = ImageDraw.Draw(tbl_img)
    font = _load_font(26)
    for y, row in zip(row_ys, rows, strict=True):
        for x, cell in zip(col_xs, row, strict=True):
            draw.text((x, y), cell, fill=(0, 0, 0), font=font)

    text_reg = LayoutRegion("text", 0.86, 100.0, 200.0, 1200.0, 480.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda _rgb: OrientationPrediction(0, 0, 0.96)),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((text_reg,), (), (), ())
        ),
    )

    seen_crops: list[tuple[tuple[int, int, int, int] | None, bool]] = []

    def _mock_roi_ocr(
        _self: OpenCVBackend,
        _page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, auto_state, orientation_probe)
        seen_crops.append((crop_box, detect_borderless))
        tokens: list[OcrToken] = []
        for r_idx, row in enumerate(rows):
            y1 = row_ys[r_idx]
            for c_idx, cell in enumerate(row):
                x1 = col_xs[c_idx]
                tokens.append(
                    OcrToken(cell, float(x1), float(y1), float(x1 + 150), float(y1 + 28), 0.98)
                )
        return tokens

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _mock_roi_ocr)
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, tbl_img, 1400, 1000, "image")], estimated_ocr_pages=1
    )
    res_bl = extract_tables(
        "aligned_3col_text.pdf",
        ExtractionConfig(device="cpu", borderless_tables=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert len(seen_crops) == 1
    assert seen_crops[0][0] is not None
    assert seen_crops[0][1] is False
    assert res_bl.layout_pages == 1
    assert len(res_bl.groups) == 1
    assert res_bl.groups[0].csv_rows() == rows

    # borderless_tables=False must NOT promote "text" regions and must skip OCR cleanly.
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("OCR must not run")),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, tbl_img, 1400, 1000, "image")], estimated_ocr_pages=1
    )
    res_no_bl = extract_tables(
        "aligned_3col_text_nobl.pdf",
        ExtractionConfig(device="cpu", borderless_tables=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_no_bl.groups == []
    assert res_no_bl.layout_pages == 1


def test_2col_prose_and_jagged_bullets_in_text_list_item_not_promoted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.conftest import _load_font

    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda _rgb: OrientationPrediction(0, 0, 0.95)),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("OCR must not run on prose/bullets")
        ),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_page_ocr",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("OCR must not run on prose/bullets")
        ),
    )

    font = _load_font(24)

    # Part A: 2-column prose block labeled "text" -> only 2 column bands -> NOT promoted.
    prose_img = Image.new("RGB", (1400, 1000), (255, 255, 255))
    pdraw = ImageDraw.Draw(prose_img)
    for r in range(5):
        y = 160 + r * 58
        pdraw.text((100, y), "Quarterly regional operations revenue", fill=(0, 0, 0), font=font)
        pdraw.text((740, y), "expanded across all service segments.", fill=(0, 0, 0), font=font)
    prose_reg = LayoutRegion("text", 0.94, 80.0, 140.0, 1300.0, 480.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((prose_reg,), (), (), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, prose_img, 1400, 1000, "image")], estimated_ocr_pages=1
    )
    res_prose = extract_tables(
        "two_col_prose.pdf",
        ExtractionConfig(device="cpu", borderless_tables=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_prose.groups == []
    assert res_prose.layout_pages == 1

    # Part B: Jagged 3-segment bullet list labeled "list_item" -> unaligned x -> NOT promoted.
    bullet_img = Image.new("RGB", (1400, 1000), (255, 255, 255))
    bdraw = ImageDraw.Draw(bullet_img)
    jagged_lines = [
        [(100, "- Alpha"), (320, "metric check"), (640, "completed")],
        [(100, "- Beta"), (470, "pipeline sync"), (880, "verified")],
        [(100, "- Gamma"), (290, "backup job"), (750, "pending")],
        [(100, "- Delta"), (520, "audit trail"), (940, "archived")],
    ]
    for r, segs in enumerate(jagged_lines):
        y = 160 + r * 60
        for x, txt in segs:
            bdraw.text((x, y), txt, fill=(0, 0, 0), font=font)
    bullet_reg = LayoutRegion("list_item", 0.91, 80.0, 140.0, 1180.0, 420.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((bullet_reg,), (), (), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, bullet_img, 1400, 1000, "image")], estimated_ocr_pages=1
    )
    res_bullets = extract_tables(
        "jagged_bullets.pdf",
        ExtractionConfig(device="cpu", borderless_tables=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_bullets.groups == []
    assert res_bullets.layout_pages == 1


def test_hybrid_stamped_bordered_scan_triggers_ori_and_ocr_when_cells_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    expected_rows = [["Item", "Qty"], ["Bolt", "12"], ["Nut", "24"]]
    upright_img = _draw_bordered_grid_image(800, 1000, [(100, 140, 700, 380, 3, 2)])
    upright_reg = LayoutRegion("table", 0.94, 85.0, 115.0, 715.0, 405.0)
    upright_ocr_tokens = list(_make_grid_native_tokens(100, 140, 700, 380, expected_rows))

    # Native stamp/watermark tokens sit inside padded ROI [85..715, 115..405] but outside
    # grid cells [100..700, 140..380] (0 populated grid cells).
    upright_stamp_tokens = (
        OcrToken("CONFIDENTIAL", 140, 118, 280, 130, 1.0),
        OcrToken("WATERMARK", 340, 118, 480, 130, 1.0),
        OcrToken("BATES-0041", 140, 390, 260, 402, 1.0),
        OcrToken("EXHIBIT-A", 340, 390, 460, 402, 1.0),
    )

    # Part A: Upright hybrid bordered scan with native stamps in ROI padding -> OCR runs & extracts.
    ocr_calls_a: list[tuple[int, int]] = []

    def _ocr_a(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state, orientation_probe)
        ocr_calls_a.append((page.width, page.height))
        return list(upright_ocr_tokens)

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda _rgb: OrientationPrediction(0, 0, 0.96)),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((upright_reg,), (upright_reg,), (), ())
        ),
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _ocr_a)

    hybrid_upright = PageImage(
        1,
        0,
        upright_img,
        800,
        1000,
        "render",
        native_tokens=upright_stamp_tokens,
        has_native_text=True,
        has_raster_scan=True,
    )
    _mock_opened_pages(monkeypatch, [hybrid_upright], estimated_ocr_pages=1)
    res_a = extract_tables(
        "hybrid_stamped_upright.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert ocr_calls_a == [(800, 1000)]
    assert res_a.ocr_pages == 1
    assert res_a.native_text_pages == 0
    assert res_a.rotated_pages == {}
    assert len(res_a.groups) == 1
    assert res_a.groups[0].csv_rows() == expected_rows

    # Part B: Rotated 90 deg CW hybrid bordered scan whose rotated table ROI padding has >= 4
    # native stamp/watermark tokens -> must NOT skip doc_ori; rotates 270 CW and extracts table.
    sideways_img = upright_img.transpose(Image.Transpose.ROTATE_270)
    assert sideways_img.size == (1000, 800)
    # In 1000x800 (rotated 90 deg CW), the grid sits at x=[620..860], y=[100..700].
    # Place 4 native stamp tokens inside rotated ROI [595..885, 85..715] outside grid cells.
    rot_reg = LayoutRegion("table", 0.93, 595.0, 85.0, 885.0, 715.0)
    rot_stamp_tokens = (
        OcrToken("STAMP-1", 600, 140, 612, 200, 1.0),
        OcrToken("STAMP-2", 600, 260, 612, 320, 1.0),
        OcrToken("STAMP-3", 600, 380, 612, 440, 1.0),
        OcrToken("STAMP-4", 600, 500, 612, 560, 1.0),
    )

    ori_calls_b = 0
    detect_sizes_b: list[tuple[int, int]] = []
    ocr_calls_b: list[tuple[int, int]] = []

    class _Ori90:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            nonlocal ori_calls_b
            ori_calls_b += 1
            return OrientationPrediction(90, 270, 0.94)

    class _RotThenUprightDetector:
        def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            size = (rgb.shape[1], rgb.shape[0])
            detect_sizes_b.append(size)
            reg = rot_reg if size == (1000, 800) else upright_reg
            return PageLayoutResult((reg,), (reg,), (), ())

    def _ocr_b(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state, orientation_probe)
        ocr_calls_b.append((page.width, page.height))
        return list(upright_ocr_tokens)

    monkeypatch.setattr(OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _Ori90())
    monkeypatch.setattr(
        OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _RotThenUprightDetector()
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _ocr_b)

    hybrid_rotated = PageImage(
        1,
        0,
        sideways_img,
        1000,
        800,
        "render",
        native_tokens=rot_stamp_tokens,
        has_native_text=True,
        has_raster_scan=True,
    )
    _mock_opened_pages(monkeypatch, [hybrid_rotated], estimated_ocr_pages=1)
    res_b = extract_tables(
        "hybrid_stamped_rotated.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert ori_calls_b == 1
    assert detect_sizes_b == [(1000, 800), (800, 1000)]
    assert ocr_calls_b == [(800, 1000)]
    assert res_b.rotated_pages == {1: 270}
    assert res_b.ocr_pages == 1
    assert res_b.native_text_pages == 0
    assert len(res_b.groups) == 1
    assert res_b.groups[0].csv_rows() == expected_rows


def test_oversized_layout_table_roi_preserves_bordered_grid_without_duplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    rows = [["Item", "Qty"], ["Bolt", "12"], ["Nut", "24"]]
    # Bordered grid is 200px tall; oversized egret box is 680px tall -> grid is < 40% of ROI height.
    grid_img = _draw_bordered_grid_image(800, 1000, [(100, 120, 700, 320, 3, 2)])
    oversized_reg = LayoutRegion("table", 0.92, 80.0, 100.0, 720.0, 780.0)
    ocr_tokens = list(_make_grid_native_tokens(100, 120, 700, 320, rows))

    seen_crops: list[tuple[int, int, int, int] | None] = []

    def _mock_ocr(
        _self: OpenCVBackend,
        _page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, auto_state, orientation_probe)
        seen_crops.append(crop_box)
        return list(ocr_tokens)

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda _rgb: OrientationPrediction(0, 0, 0.95)),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((oversized_reg,), (oversized_reg,), (), ())
        ),
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _mock_ocr)

    # Case A: borderless_tables=False -> must NOT drop bordered grid; safety net recovers it.
    seen_crops.clear()
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, grid_img, 800, 1000, "image")], estimated_ocr_pages=1
    )
    res_no_bl = extract_tables(
        "oversized_roi_no_bl.pdf",
        ExtractionConfig(device="cpu", borderless_tables=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert len(seen_crops) == 1
    assert seen_crops[0] is not None
    # Recovered via safety net cropped tightly around the 200px grid, not the 780px oversized box.
    assert seen_crops[0][3] < 400
    assert len(res_no_bl.groups) == 1
    assert res_no_bl.groups[0].csv_rows() == rows

    # Case B: borderless_tables=True -> extracts once via ROI without duplicating via safety net.
    seen_crops.clear()
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, grid_img, 800, 1000, "image")], estimated_ocr_pages=1
    )
    res_with_bl = extract_tables(
        "oversized_roi_with_bl.pdf",
        ExtractionConfig(device="cpu", borderless_tables=True, workers=1),
        backend=OpenCVBackend(),
    )
    assert len(seen_crops) == 1
    assert len(res_with_bl.groups) == 1
    assert res_with_bl.groups[0].csv_rows() == rows


def test_stacked_tables_caption_ownership_and_thread_budget_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-pass caption ownership stops upper tables stealing lower tables' `above` captions,
    and OpenCVBackend forwards ORT intra_threads uniformly to shared layout/ori caches.
    """
    from pdf_table_extractor.backends.opencv_backend import _attach_external_captions
    from pdf_table_extractor.models import BoundingBox, ExtractedTable

    # 1. Stacked tables: caption at y=[275..298] sits within max_vgap of BOTH Table 1's bottom
    #    (y=260) and Table 2's top (y=320). Pass 1 must assign it to Table 2 (`above`), leaving
    #    Table 1 untitled, while Table 3 (below-only caption) still receives its `below` caption.
    t1 = ExtractedTable(
        page_number=1,
        image_index=0,
        table_index_on_page=1,
        rows=[["A", "B"], ["1", "2"]],
        bbox=BoundingBox.from_pixels(100, 100, 700, 260, 800, 1000),
    )
    t2 = ExtractedTable(
        page_number=1,
        image_index=0,
        table_index_on_page=2,
        rows=[["C", "D"], ["3", "4"]],
        bbox=BoundingBox.from_pixels(100, 320, 700, 480, 800, 1000),
    )
    t3 = ExtractedTable(
        page_number=1,
        image_index=0,
        table_index_on_page=3,
        rows=[["E", "F"], ["5", "6"]],
        bbox=BoundingBox.from_pixels(100, 560, 700, 720, 800, 1000),
    )
    captions = (
        LayoutRegion("caption", 0.91, 100.0, 275.0, 420.0, 298.0),
        LayoutRegion("caption", 0.89, 100.0, 735.0, 420.0, 758.0),
    )
    tokens = (
        OcrToken("Table", 110, 278, 160, 295, 1.0),
        OcrToken("2:", 166, 278, 185, 295, 1.0),
        OcrToken("Breakdown", 192, 278, 320, 295, 1.0),
        OcrToken("Table", 110, 738, 160, 755, 1.0),
        OcrToken("3:", 166, 738, 185, 755, 1.0),
        OcrToken("Appendix", 192, 738, 300, 755, 1.0),
    )
    _attach_external_captions([t1, t2, t3], captions, tokens, 800, 1000, rtl=False)
    assert t1.title is None
    assert t2.title == "Table 2: Breakdown"
    assert t3.title == "Table 3: Appendix"

    # 2. Thread-budget forwarding: backend forwards intra_threads (capped at 4 for doc_ori) and
    #    multi-worker pools share a single cached session per model in _SHARED_LAYOUT_CACHE.
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    ori_bytes = b"thread-ori-bytes"
    egret_bytes = b"thread-egret-bytes"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(ori_bytes).hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(egret_bytes).hexdigest()),
    )
    layout_dir = tmp_path / "layout"
    layout_dir.mkdir(parents=True)
    (layout_dir / _LAYOUT_MODELS["ori"].filename).write_bytes(ori_bytes)
    (layout_dir / _LAYOUT_MODELS["layout"].filename).write_bytes(egret_bytes)

    session_threads: list[tuple[str, int]] = []

    class _ThreadRecordingSession:
        def __init__(self, path: str, *, sess_options: Any = None, **_kwargs: Any) -> None:
            session_threads.append((Path(path).name, int(sess_options.intra_op_num_threads)))

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="x")]

    monkeypatch.setattr("onnxruntime.InferenceSession", _ThreadRecordingSession)
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend._detect_available_cpus", lambda: 8
    )
    monkeypatch.setattr("pdf_table_extractor.layout.detect_available_cpus", lambda: 8)

    acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    cfg = ExtractionConfig(device="cpu", lang_dir=tmp_path)
    owner = OpenCVBackend(ort_intra_threads=6)
    owner._get_orientation_classifier(cfg, acc)
    owner._get_layout_detector(cfg, acc)
    assert session_threads == [
        ("pp_lcnet_doc_ori.onnx", 4),
        ("docling_layout_egret_medium.onnx", 6),
    ]

    _SHARED_LAYOUT_CACHE.clear()
    pool_owner = OpenCVBackend()
    workers = pool_owner._checkout_worker_backends(2)
    try:
        for w in workers:
            w._get_orientation_classifier(cfg, acc)
            w._get_layout_detector(cfg, acc)
        assert len(_SHARED_LAYOUT_CACHE._entries) == 2
    finally:
        pool_owner._return_worker_backends(workers)


def test_layout_non_finite_ori_non_numeric_threshold_override_status_and_force_cache_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard non-finite doc_ori outputs, non-numeric score_threshold, override status hashing,
    and cache clearing when `install_layout_models(force=True)` fails mid-run.
    """
    ori_file = tmp_path / "doc_ori.onnx"
    ori_file.write_bytes(b"ori")
    layout_file = tmp_path / "egret.onnx"
    layout_file.write_bytes(b"egret")

    ori_probs = np.array([[np.nan, np.nan, np.nan, np.nan]], dtype=np.float32)

    class _FakeSession:
        def __init__(self, path: str, **_kwargs: Any) -> None:
            self._is_ori = "doc_ori" in path

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="x" if self._is_ori else "pixel_values")]

        def run(self, _output_names: Any, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [ori_probs]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeSession)

    clf = OrientationClassifier(ori_file)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    for bad_probs in (
        np.array([[np.nan, np.nan, np.nan, np.nan]], dtype=np.float32),
        np.array([[0.90, np.nan, 0.05, 0.05]], dtype=np.float32),
        np.array([[np.inf, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[0.90, -np.inf, 0.05, 0.05]], dtype=np.float32),
    ):
        ori_probs = bad_probs
        assert clf.predict(rgb) == OrientationPrediction(
            angle_deg=0, rotate_cw_to_upright=0, confidence=0.0
        )

    detector = LayoutDetector(
        layout_file, ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    )
    for bad_thr in ("0.5", None, True, float("nan"), -0.1, 1.5):
        with pytest.raises(ValueError, match="score_threshold"):
            detector.detect(rgb, score_threshold=bad_thr)  # type: ignore[arg-type]

    # Override handling in get_layout_status(): skips SHA-256 hashing and sets sha256_ok=None.
    override_ori = tmp_path / "custom_ori.onnx"
    override_ori.write_bytes(b"custom-ori-payload")
    missing_layout = tmp_path / "missing_layout.onnx"
    monkeypatch.setenv("PDF2CSV_ORI_MODEL", str(override_ori))
    monkeypatch.setenv("PDF2CSV_LAYOUT_MODEL", str(missing_layout))
    monkeypatch.setattr(
        "pdf_table_extractor.layout._sha256_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("override files must not be hashed")
        ),
    )
    statuses = {st.key: st for st in get_layout_status(lang_dir=tmp_path)}
    assert statuses["ori"].override_active is True
    assert statuses["ori"].installed is True
    assert statuses["ori"].size_bytes == len(b"custom-ori-payload")
    assert statuses["ori"].sha256_ok is None
    assert statuses["layout"].override_active is True
    assert statuses["layout"].installed is False
    assert statuses["layout"].size_bytes is None
    assert statuses["layout"].sha256_ok is None

    # Partial failure during install_layout_models(force=True) still clears _SHARED_LAYOUT_CACHE.
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    cache_dir = tmp_path / "cache_test"
    (cache_dir / "layout").mkdir(parents=True)
    cached_ori = cache_dir / "layout" / _LAYOUT_MODELS["ori"].filename
    cached_ori.write_bytes(b"old-ori")
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(b"new-ori").hexdigest()),
    )
    _SHARED_LAYOUT_CACHE.get_or_create(("ori", "dummy"), lambda: object())
    assert len(_SHARED_LAYOUT_CACHE._entries) == 1

    def _partial_fail_urlopen(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url == _LAYOUT_MODELS["ori"].url:
            return _FakeHTTPResponse(b"new-ori")
        raise http.client.HTTPException("simulated mid-install failure")

    monkeypatch.setattr(urllib.request, "urlopen", _partial_fail_urlopen)
    with pytest.raises(RuntimeError, match="Failed to download"):
        install_layout_models(lang_dir=cache_dir, force=True)
    assert len(_SHARED_LAYOUT_CACHE._entries) == 0


def test_install_layout_models_force_false_clears_cache_only_when_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)

    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(b"good-ori").hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(b"good-egret").hexdigest()),
    )
    layout_dir = tmp_path / "layout"
    layout_dir.mkdir(parents=True)
    ori_path = layout_dir / _LAYOUT_MODELS["ori"].filename
    egret_path = layout_dir / _LAYOUT_MODELS["layout"].filename
    ori_path.write_bytes(b"good-ori")
    egret_path.write_bytes(b"good-egret")

    def _ok_urlopen(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        return _FakeHTTPResponse(b"good-ori" if url == _LAYOUT_MODELS["ori"].url else b"good-egret")

    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen)

    # Valid cached files under force=False do not download and preserve _SHARED_LAYOUT_CACHE.
    _SHARED_LAYOUT_CACHE.get_or_create(("ori", "keep"), lambda: object())
    assert len(_SHARED_LAYOUT_CACHE._entries) == 1
    install_layout_models(lang_dir=tmp_path, force=False)
    assert len(_SHARED_LAYOUT_CACHE._entries) == 1

    # Replacing a corrupted cached file under force=False clears _SHARED_LAYOUT_CACHE.
    ori_path.write_bytes(b"corrupted-ori")
    install_layout_models(lang_dir=tmp_path, force=False)
    assert len(_SHARED_LAYOUT_CACHE._entries) == 0
    assert ori_path.read_bytes() == b"good-ori"


def test_hybrid_bates_rotated_borderless_low_ori_conf_runs_ocr_probe_and_respects_native_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    ori_calls = 0

    class _LowConfOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            nonlocal ori_calls
            ori_calls += 1
            return OrientationPrediction(180, 180, 0.48)

    detect_calls = 0

    class _ZeroThenOneTableDetector:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            if detect_calls == 1:
                return PageLayoutResult((), (), (), ())
            tbl = LayoutRegion("table", 0.92, 80.0, 120.0, 720.0, 420.0)
            return PageLayoutResult((tbl,), (tbl,), (), ())

    seen_ocr_calls: list[tuple[bool, tuple[OcrToken, ...] | None, bool, int]] = []

    def _hybrid_probe_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state)
        seen_ocr_calls.append(
            (
                page.has_native_text,
                page.native_tokens,
                orientation_probe is not None,
                page.rotation_angle,
            )
        )
        if page.rotation_angle == 0:
            assert orientation_probe is not None
            orientation_probe["rotate_cw"] = 180
            return []
        return [
            OcrToken("שם", 500, 150, 620, 185, 0.96),
            OcrToken("כמות", 150, 150, 270, 185, 0.96),
            OcrToken("פריט", 500, 260, 620, 295, 0.95),
            OcrToken("7", 150, 260, 240, 295, 0.95),
        ]

    monkeypatch.setattr(
        OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _LowConfOri()
    )
    monkeypatch.setattr(
        OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _ZeroThenOneTableDetector()
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _hybrid_probe_ocr)

    scan_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(100, 150, 700, 400)])
    bates_tokens = (
        OcrToken("BATES-0042", 20, 20, 140, 45, 1.0),
        OcrToken("CONFIDENTIAL", 620, 20, 770, 45, 1.0),
    )

    # Part A: Category 3 hybrid rotated/RTL Bates-stamped borderless scan (< 12 native tokens,
    # bordered_grids=[], egret-medium returns 0 tables, doc_ori conf < 0.70) -> MUST force raster
    # OCR with orientation_probe, rotate upright, re-run layout, and extract the table.
    hybrid_page = PageImage(
        1,
        0,
        scan_img,
        800,
        1000,
        "render",
        native_tokens=bates_tokens,
        has_native_text=True,
        has_raster_scan=True,
    )
    _mock_opened_pages(monkeypatch, [hybrid_page], estimated_ocr_pages=1)
    res = extract_tables(
        "hybrid_bates_rtl_180.pdf",
        ExtractionConfig(device="cpu", auto_rotate=True, ocr_lang="he", workers=1),
        backend=OpenCVBackend(),
    )
    assert ori_calls == 1
    assert detect_calls == 2
    assert seen_ocr_calls == [
        (False, None, True, 0),
        (False, None, False, 180),
    ]
    assert res.rotated_pages == {1: 180}
    assert res.layout_pages == 1
    assert res.ocr_pages == 1
    assert res.native_text_pages == 0
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == [["כמות", "שם"], ["7", "פריט"]]

    # Part B: text_source="native" disables OCR -> doc_ori MUST NOT run, no rotation/2nd detect.
    ori_calls = 0
    detect_calls = 0
    seen_ocr_calls.clear()
    _mock_opened_pages(monkeypatch, [hybrid_page], estimated_ocr_pages=0)
    res_native = extract_tables(
        "hybrid_bates_native_only.pdf",
        ExtractionConfig(
            device="cpu", auto_rotate=True, text_source="native", ocr_lang="he", workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ori_calls == 0
    assert detect_calls == 1
    assert seen_ocr_calls == []
    assert res_native.rotated_pages == {}
    assert res_native.groups == []


def test_upright_low_ori_conf_borderless_fallback_extracts_table_and_vetoes_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda _rgb: OrientationPrediction(0, 0, 0.46)),
    )

    pic_reg = LayoutRegion("picture", 0.93, 80.0, 520.0, 680.0, 820.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((pic_reg,), (), (pic_reg,), ())
        ),
    )

    ocr_calls = 0

    def _upright_borderless_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
        orientation_probe: dict[str, Any] | None = None,
    ) -> list[OcrToken]:
        nonlocal ocr_calls
        _ = (page, bordered_grids, crop_box, auto_state)
        ocr_calls += 1
        assert detect_borderless is True
        assert orientation_probe is not None
        # Leave rot_cw unset (upright low-conf page).
        return [
            # Real 3x2 borderless table outside picture region (y=140..292).
            OcrToken("Item", 110, 140, 210, 162, 0.96),
            OcrToken("Qty", 460, 140, 560, 162, 0.96),
            OcrToken("Bolt", 110, 200, 210, 222, 0.95),
            OcrToken("12", 460, 200, 520, 222, 0.95),
            OcrToken("Nut", 110, 260, 210, 282, 0.95),
            OcrToken("24", 460, 260, 520, 282, 0.95),
            # Aligned chart labels inside picture region [80..680, 520..820] -> MUST be vetoed.
            OcrToken("Series", 120, 560, 220, 582, 0.94),
            OcrToken("Value", 460, 560, 560, 582, 0.94),
            OcrToken("Alpha", 120, 620, 220, 642, 0.94),
            OcrToken("100", 460, 620, 540, 642, 0.94),
            OcrToken("Beta", 120, 680, 220, 702, 0.94),
            OcrToken("200", 460, 680, 540, 702, 0.94),
        ]

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _upright_borderless_ocr)

    scan_img = _draw_bordered_grid_image(
        800,
        1000,
        [],
        extra_ink_rects=[(100, 140, 580, 290), (100, 540, 620, 780)],
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, scan_img, 800, 1000, "image")], estimated_ocr_pages=1
    )

    res = extract_tables(
        "upright_low_conf_borderless.pdf",
        ExtractionConfig(
            device="cpu", auto_rotate=True, borderless_tables=True, ocr_lang="en", workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 1
    assert res.rotated_pages == {}
    assert res.layout_pages == 1
    assert res.ocr_pages == 1
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == [
        ["Item", "Qty"],
        ["Bolt", "12"],
        ["Nut", "24"],
    ]


def test_export_script_enforces_int8_reduce_range_for_non_vnni_x86_safety() -> None:
    """Export script must keep `reduce_range=True` + weight-range check for AVX2 VPMADDUBSW."""
    import ast

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "export_egret_onnx.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    quant_fn = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "quantize_conv_int8"
        ),
        None,
    )
    assert quant_fn is not None, "quantize_conv_int8 not found in scripts/export_egret_onnx.py"

    quantize_calls = [
        node
        for node in ast.walk(quant_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "quantize_static"
    ]
    assert len(quantize_calls) == 1
    kw_map = {kw.arg: kw.value for kw in quantize_calls[0].keywords}
    assert "reduce_range" in kw_map, "quantize_static must explicitly set reduce_range=True"
    rr_val = kw_map["reduce_range"]
    assert isinstance(rr_val, ast.Constant) and rr_val.value is True

    called_names = {
        node.func.id
        for node in ast.walk(quant_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_verify_int8_reduce_range" in called_names
    assert "layout-models-v2" in _LAYOUT_MODELS["layout"].url
    assert "layout-models-v2" in _LAYOUT_MODELS["layout_fp32"].url
    assert "layout-models-v2" in _LAYOUT_MODELS["ori"].url


def test_dual_layout_model_auto_selection_cpu_int8_vs_gpu_fp32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPU EPs auto-select reduce_range INT8; GPU ONNX EPs auto-select FP32; overrides win."""
    from pdf_table_extractor.hardware import MIGRAPHX_EP, ROCM_EP
    from pdf_table_extractor.layout import resolve_layout_model_key

    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    cpu_acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    rocm_torch_only = ResolvedAccelerator("rocm", "rocm", 0, (CPU_EP,), CPU_EP, "cuda:0")
    cuda_acc = ResolvedAccelerator("cuda", "cuda", 0, (CUDA_EP, CPU_EP), CUDA_EP, "cuda:0")
    rocm_ort_acc = ResolvedAccelerator("rocm", "rocm", 0, (ROCM_EP, CPU_EP), ROCM_EP, "cuda:0")
    migraphx_acc = ResolvedAccelerator(
        "rocm", "rocm", 0, (MIGRAPHX_EP, CPU_EP), MIGRAPHX_EP, "cuda:0"
    )

    assert resolve_layout_model_key(None) == "layout"
    assert resolve_layout_model_key(cpu_acc) == "layout"
    assert resolve_layout_model_key(rocm_torch_only) == "layout"
    assert resolve_layout_model_key(cuda_acc) == "layout_fp32"
    assert resolve_layout_model_key(rocm_ort_acc) == "layout_fp32"
    assert resolve_layout_model_key(migraphx_acc) == "layout_fp32"

    layout_dir = tmp_path / "layout"
    layout_dir.mkdir(parents=True)
    int8_bytes = b"fake-int8-layout"
    fp32_bytes = b"fake-fp32-layout"
    ori_bytes = b"fake-ori-layout"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(ori_bytes).hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(int8_bytes).hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout_fp32",
        replace(_LAYOUT_MODELS["layout_fp32"], sha256=hashlib.sha256(fp32_bytes).hexdigest()),
    )
    (layout_dir / _LAYOUT_MODELS["layout"].filename).write_bytes(int8_bytes)
    (layout_dir / _LAYOUT_MODELS["layout_fp32"].filename).write_bytes(fp32_bytes)

    loaded_models: list[tuple[str, list[Any]]] = []

    class _RecordingSession:
        def __init__(self, model_path: str, **_kwargs: Any) -> None:
            loaded_models.append((Path(model_path).name, list(_kwargs.get("providers", []))))

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="pixel_values")]

    monkeypatch.setattr("onnxruntime.InferenceSession", _RecordingSession)

    det_cpu = get_shared_layout_detector(cpu_acc, lang_dir=tmp_path)
    det_rocm_torch = get_shared_layout_detector(rocm_torch_only, lang_dir=tmp_path)
    det_cuda = get_shared_layout_detector(cuda_acc, lang_dir=tmp_path)

    assert det_cpu is det_rocm_torch
    assert det_cpu.model_path.name == "docling_layout_egret_medium.onnx"
    assert det_cuda.model_path.name == "docling_layout_egret_medium_fp32.onnx"
    assert loaded_models == [
        ("docling_layout_egret_medium.onnx", [CPU_EP]),
        ("docling_layout_egret_medium_fp32.onnx", [CUDA_EP, CPU_EP]),
    ]

    # Explicit override wins on GPU as well as CPU.
    custom_model = tmp_path / "custom_egret.onnx"
    custom_model.write_bytes(b"custom-onnx")
    det_override = get_shared_layout_detector(
        cuda_acc, lang_dir=tmp_path, override_path=custom_model
    )
    assert det_override.model_path == custom_model

    # install_layout_models variant matrix ("auto" GPU vs CPU, "gpu", "cpu", invalid).
    install_dir = tmp_path / "variants"

    def _variant_urlopen(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url == _LAYOUT_MODELS["ori"].url:
            return _FakeHTTPResponse(ori_bytes)
        if url == _LAYOUT_MODELS["layout"].url:
            return _FakeHTTPResponse(int8_bytes)
        if url == _LAYOUT_MODELS["layout_fp32"].url:
            return _FakeHTTPResponse(fp32_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _variant_urlopen)
    monkeypatch.setattr("pdf_table_extractor.layout._has_gpu_ort_provider", lambda: True)
    gpu_auto = install_layout_models(lang_dir=install_dir, variant="auto")
    assert [p.name for p in gpu_auto] == [
        "pp_lcnet_doc_ori.onnx",
        "docling_layout_egret_medium.onnx",
        "docling_layout_egret_medium_fp32.onnx",
    ]

    gpu_only = install_layout_models(lang_dir=install_dir, variant="gpu")
    assert [p.name for p in gpu_only] == [
        "pp_lcnet_doc_ori.onnx",
        "docling_layout_egret_medium_fp32.onnx",
    ]

    cpu_only = install_layout_models(lang_dir=install_dir, variant="cpu")
    assert [p.name for p in cpu_only] == [
        "pp_lcnet_doc_ori.onnx",
        "docling_layout_egret_medium.onnx",
    ]

    with pytest.raises(ValueError, match="Unsupported layout model variant"):
        install_layout_models(lang_dir=install_dir, variant="tpu")  # type: ignore[arg-type]


def test_windows_transient_permission_error_retries_and_no_resolve_handle_on_nt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layout download/remove must retry transient Windows PermissionError (WinError 5),
    fail cleanly when persistent, and avoid Path.resolve() Win32 handles in _path_cache_key.
    """
    import os

    import pdf_table_extractor.layout as layout_mod

    ori_bytes = b"win-retry-ori"
    egret_bytes = b"win-retry-egret"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(ori_bytes).hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(egret_bytes).hexdigest()),
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, **_kw: _FakeHTTPResponse(
            ori_bytes
            if (req.full_url if hasattr(req, "full_url") else str(req)) == _LAYOUT_MODELS["ori"].url
            else egret_bytes
        ),
    )

    # 1. Transient PermissionError (2 fails, then success) during os.replace recovers cleanly.
    real_replace = os.replace
    replace_failures_left = {"count": 2}
    replace_calls = 0

    def _flaky_replace(src: Any, dst: Any) -> None:
        nonlocal replace_calls
        replace_calls += 1
        if replace_failures_left["count"] > 0:
            replace_failures_left["count"] -= 1
            raise PermissionError(13, "Access is denied", str(src), 5, str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    installed = install_layout_models(lang_dir=tmp_path, force=True, variant="cpu")
    assert len(installed) == 2
    assert replace_calls == 4  # 2 retries + 2 successful replaces
    assert (tmp_path / "layout" / _LAYOUT_MODELS["ori"].filename).read_bytes() == ori_bytes
    assert (tmp_path / "layout" / _LAYOUT_MODELS["layout"].filename).read_bytes() == egret_bytes

    # 2. Persistent PermissionError still raises RuntimeError and cleans up .part files.
    monkeypatch.setattr(
        os,
        "replace",
        lambda src, dst: (_ for _ in ()).throw(
            PermissionError(13, "Access is denied", str(src), 5, str(dst))
        ),
    )
    with pytest.raises(RuntimeError, match="Failed to download"):
        install_layout_models(lang_dir=tmp_path, force=True, variant="cpu")
    assert list((tmp_path / "layout").glob("*.part")) == []
    monkeypatch.setattr(os, "replace", real_replace)

    # 3. Transient PermissionError during remove_layout_models unlink recovers cleanly.
    real_unlink = Path.unlink
    unlink_failures_left = {"count": 2}

    def _flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".onnx" and unlink_failures_left["count"] > 0:
            unlink_failures_left["count"] -= 1
            raise PermissionError(13, "Access is denied", str(self))
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _flaky_unlink)
    assert remove_layout_models(lang_dir=tmp_path) is True
    assert not (tmp_path / "layout" / _LAYOUT_MODELS["ori"].filename).exists()
    assert not (tmp_path / "layout" / _LAYOUT_MODELS["layout"].filename).exists()

    # 4. On Windows (os.name == "nt"), _path_cache_key must not call Path.resolve() (no handle).
    monkeypatch.setattr(layout_mod.os, "name", "nt")
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, strict=False: (_ for _ in ()).throw(
            AssertionError("Path.resolve() must not be called on Windows in _path_cache_key")
        ),
    )
    key_a = layout_mod._path_cache_key(tmp_path / "layout" / "a.onnx")
    key_b = layout_mod._path_cache_key(tmp_path / "layout" / "." / "a.onnx")
    assert key_a == key_b and key_a.endswith("a.onnx")


def test_table_roi_falls_back_to_ocr_when_partial_native_tokens_yield_zero_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an egret-medium Table ROI has >=4 native tokens (e.g. header-only above a
    vector-outlined or unmapped table body) that produce 0 native tables, `auto` falls back
    to selective ROI OCR, while `native` skips OCR and clean digital tables stay zero-OCR.
    """
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    tbl_reg = LayoutRegion("table", 0.94, 80.0, 120.0, 740.0, 420.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((tbl_reg,), (tbl_reg,), (), ())
        ),
    )

    ocr_crops: list[tuple[int, int, int, int] | None] = []

    def _roi_fallback_ocr(
        _self: OpenCVBackend,
        _page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, auto_state)
        ocr_crops.append(crop_box)
        return [
            OcrToken("Date", 100, 140, 175, 165, 0.99),
            OcrToken("Item", 280, 140, 355, 165, 0.99),
            OcrToken("Qty", 470, 140, 530, 165, 0.99),
            OcrToken("Total", 620, 140, 700, 165, 0.99),
            OcrToken("2026-12-25", 100, 210, 220, 235, 0.99),
            OcrToken("Widget", 280, 210, 370, 235, 0.99),
            OcrToken("2", 470, 210, 505, 235, 0.99),
            OcrToken("19,50", 620, 210, 695, 235, 0.99),
            OcrToken("2026-12-26", 100, 280, 220, 305, 0.99),
            OcrToken("Gadget", 280, 280, 375, 305, 0.99),
            OcrToken("5", 470, 280, 505, 305, 0.99),
            OcrToken("42,00", 620, 280, 695, 305, 0.99),
        ]

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _roi_fallback_ocr)

    # Page has >=6 native tokens total (letterhead + 4 header tokens inside Table ROI on 1 line),
    # so `_roi_has_native_population` returns True, yet native tokens yield 0 tables!
    page_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(100, 140, 700, 350)])
    partial_native = (
        OcrToken("Company", 100, 40, 210, 65, 1.0),
        OcrToken("Invoice", 230, 40, 320, 65, 1.0),
        OcrToken("Date", 100, 140, 175, 165, 1.0),
        OcrToken("Item", 280, 140, 355, 165, 1.0),
        OcrToken("Qty", 470, 140, 530, 165, 1.0),
        OcrToken("Total", 620, 140, 700, 165, 1.0),
    )
    partial_page = PageImage(
        1,
        0,
        page_img,
        800,
        1000,
        "render",
        native_tokens=partial_native,
        has_native_text=True,
        has_raster_scan=False,
    )

    # 1. text_source="auto": falls back to ROI OCR and extracts the full 3x4 table.
    _mock_opened_pages(monkeypatch, [partial_page], estimated_ocr_pages=0)
    res_auto = extract_tables(
        "partial_outlined.pdf",
        ExtractionConfig(device="cpu", text_source="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert len(ocr_crops) == 1
    assert ocr_crops[0] is not None
    assert res_auto.layout_pages == 1
    assert res_auto.ocr_pages == 1
    assert res_auto.native_text_pages == 0
    assert len(res_auto.groups) == 1
    assert res_auto.groups[0].csv_rows() == [
        ["Date", "Item", "Qty", "Total"],
        ["2026-12-25", "Widget", "2", "19,50"],
        ["2026-12-26", "Gadget", "5", "42,00"],
    ]

    # 2. text_source="native": OCR fallback is strictly disabled.
    ocr_crops.clear()
    _mock_opened_pages(monkeypatch, [partial_page], estimated_ocr_pages=0)
    res_native = extract_tables(
        "partial_outlined.pdf",
        ExtractionConfig(device="cpu", text_source="native", workers=1),
        backend=OpenCVBackend(),
    )
    assert ocr_crops == []
    assert res_native.groups == []
    assert res_native.ocr_pages == 0

    # 3. Clean native borderless table: extracts natively with 0 OCR calls.
    ocr_crops.clear()
    full_native = partial_native + (
        OcrToken("2026-12-25", 100, 210, 220, 235, 1.0),
        OcrToken("Widget", 280, 210, 370, 235, 1.0),
        OcrToken("2", 470, 210, 505, 235, 1.0),
        OcrToken("19,50", 620, 210, 695, 235, 1.0),
    )
    full_page = replace(partial_page, native_tokens=full_native)
    _mock_opened_pages(monkeypatch, [full_page], estimated_ocr_pages=0)
    res_clean = extract_tables(
        "clean_digital.pdf",
        ExtractionConfig(device="cpu", text_source="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert ocr_crops == []
    assert res_clean.native_text_pages == 1
    assert res_clean.ocr_pages == 0
    assert len(res_clean.groups) == 1
    assert res_clean.groups[0].csv_rows() == [
        ["Date", "Item", "Qty", "Total"],
        ["2026-12-25", "Widget", "2", "19,50"],
    ]


def test_sparse_native_tokens_on_nonblank_page_runs_layout_and_recovers_outlined_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-blank digital page with <6 native tokens (e.g. 'Page 1' footer + vector-outlined
    borderless table) still runs layout + ROI OCR under `auto` instead of returning 0 tables.
    """
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    tbl_reg = LayoutRegion("table", 0.93, 80.0, 140.0, 720.0, 380.0)
    detect_calls = 0

    class _SpyDet:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            nonlocal detect_calls
            _ = score_threshold
            detect_calls += 1
            return PageLayoutResult((tbl_reg,), (tbl_reg,), (), ())

    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _SpyDet())
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: [
            OcrToken("Code", 110, 170, 190, 195, 0.99),
            OcrToken("Amount", 500, 170, 620, 195, 0.99),
            OcrToken("A-1", 110, 240, 175, 265, 0.99),
            OcrToken("100,00", 500, 240, 610, 265, 0.99),
        ],
    )

    page_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(100, 160, 680, 340)])
    sparse_page = PageImage(
        1,
        0,
        page_img,
        800,
        1000,
        "render",
        native_tokens=(
            OcrToken("Page", 620, 930, 675, 952, 1.0),
            OcrToken("1", 685, 930, 705, 952, 1.0),
        ),
        has_native_text=True,
        has_raster_scan=False,
    )

    _mock_opened_pages(monkeypatch, [sparse_page], estimated_ocr_pages=0)
    res = extract_tables(
        "sparse_outlined.pdf",
        ExtractionConfig(device="cpu", text_source="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_calls == 1
    assert res.layout_pages == 1
    assert res.ocr_pages == 1
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == [["Code", "Amount"], ["A-1", "100,00"]]

    # Guardrail A: text_source="native" skips layout on sparse <6 native-token pages.
    detect_calls = 0
    _mock_opened_pages(monkeypatch, [sparse_page], estimated_ocr_pages=0)
    res_native = extract_tables(
        "sparse_outlined.pdf",
        ExtractionConfig(device="cpu", text_source="native", workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_calls == 0
    assert res_native.groups == []

    # Guardrail B: blank separator page containing ONLY visible "Page 1" native text (no extra ink)
    # skips layout completely so separator pages don't waste an egret-medium inference.
    detect_calls = 0
    sep_img = Image.new("RGB", (800, 1000), (255, 255, 255))
    sep_draw = ImageDraw.Draw(sep_img)
    sep_draw.rectangle([620, 930, 675, 952], fill=(20, 20, 20))
    sep_draw.rectangle([685, 930, 705, 952], fill=(20, 20, 20))
    sep_page = replace(sparse_page, image=sep_img)
    _mock_opened_pages(monkeypatch, [sep_page], estimated_ocr_pages=0)
    res_sep = extract_tables(
        "separator_page.pdf",
        ExtractionConfig(device="cpu", text_source="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_calls == 0
    assert res_sep.layout_pages == 0
    assert res_sep.groups == []


def test_roi_ocr_fallback_guardrails_multi_grid_and_rtl_caption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    1. Pure-native 1-line banner / callout ROI with no unexplained ink skips OCR fallback.
    2. Multi-grid bordered ROI where G1 extracts natively and G2 fails natively retries ONLY G2
       through batched `pending_bordered_grids` (without custom OCR hooks).
    3. Dynamic RTL resolution updates both OCR fallback table cells and attached native captions
       when `AutoLangState` locks to an RTL script during ROI OCR fallback.
    """
    from pdf_table_extractor.cv_tables import DetectedGrid

    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    # 1. Pure-native 1-line banner & single-column callout (no unmasked ink) -> 0 OCR calls.
    banner_reg = LayoutRegion("table", 0.72, 90.0, 100.0, 700.0, 134.0)
    callout_reg = LayoutRegion("table", 0.68, 90.0, 220.0, 420.0, 340.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult(
                (banner_reg, callout_reg), (banner_reg, callout_reg), (), ()
            )
        ),
    )
    ocr_calls = 0

    def _forbid_ocr(*_a: Any, **_kw: Any) -> list[OcrToken]:
        nonlocal ocr_calls
        ocr_calls += 1
        return []

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _forbid_ocr)

    callout_img = Image.new("RGB", (800, 1000), (255, 255, 255))
    cdraw = ImageDraw.Draw(callout_img)
    # Paint dark ink strictly inside the native token boxes on a pale-gray callout tint.
    cdraw.rectangle([90, 220, 420, 340], fill=(235, 235, 235))
    native_banner_callout = (
        OcrToken("Quarterly", 100, 106, 200, 128, 1.0),
        OcrToken("Financial", 210, 106, 300, 128, 1.0),
        OcrToken("Summary", 310, 106, 400, 128, 1.0),
        OcrToken("Report", 410, 106, 480, 128, 1.0),
        OcrToken("Note:", 105, 235, 160, 257, 1.0),
        OcrToken("All", 170, 235, 200, 257, 1.0),
        OcrToken("amounts", 210, 235, 290, 257, 1.0),
        OcrToken("are", 105, 275, 140, 297, 1.0),
        OcrToken("audited", 150, 275, 225, 297, 1.0),
        OcrToken("annually.", 235, 275, 325, 297, 1.0),
    )
    for tok in native_banner_callout:
        cdraw.rectangle([int(tok.x1), int(tok.y1), int(tok.x2), int(tok.y2)], fill=(20, 20, 20))

    callout_page = PageImage(
        1,
        0,
        callout_img,
        800,
        1000,
        "render",
        native_tokens=native_banner_callout,
        has_native_text=True,
        has_raster_scan=False,
    )
    _mock_opened_pages(monkeypatch, [callout_page], estimated_ocr_pages=0)
    res_callout = extract_tables(
        "pure_digital_callout.pdf",
        ExtractionConfig(device="cpu", text_source="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 0
    assert res_callout.ocr_pages == 0
    assert res_callout.native_text_pages == 1
    assert res_callout.groups == []

    # 2. Multi-grid bordered ROI without custom OCR hooks: G1 extracts natively, G2 fails natively
    #    (merged header span leaves only 1 populated cell) -> ONLY G2 queued into pending_bordered.
    monkeypatch.undo()
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    # Two side-by-side bordered grids inside one egret Table ROI (each >= 40% of roi_h).
    g1 = DetectedGrid(
        x1=80,
        y1=120,
        x2=370,
        y2=320,
        row_bounds=(120, 220, 320),
        col_bounds=(80, 225, 370),
    )
    g2 = DetectedGrid(
        x1=410,
        y1=120,
        x2=700,
        y2=320,
        row_bounds=(120, 220, 320),
        col_bounds=(410, 555, 700),
        horizontal_merges=((0, 0, 2),),
    )
    roi_both = LayoutRegion("table", 0.95, 70.0, 110.0, 710.0, 330.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((roi_both,), (roi_both,), (), ())
        ),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.detect_bordered_tables",
        lambda _page, **_kw: [g1, g2],
    )
    dispatched_grids: list[list[DetectedGrid]] = []

    def _spy_dispatch(
        _self: OpenCVBackend,
        _page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _lang: Any,
        target_grids: Any,
        **_kw: Any,
    ) -> list[OcrToken]:
        dispatched_grids.append(list(target_grids))
        return [
            OcrToken("Summary", 440, 155, 540, 180, 0.98),
            OcrToken("A", 440, 255, 480, 280, 0.98),
            OcrToken("42", 590, 255, 640, 280, 0.98),
        ]

    monkeypatch.setattr(OpenCVBackend, "_dispatch_selective_ocr", _spy_dispatch)

    # G1 has 4 native cells; G2 has 2 tokens in row 0 across cols 0 and 1, so
    # `_count_populated_grid_cells(g2, ...)` == 2, but horizontal merge (0, 0, 2) consolidates
    # them into 1 cell so `map_tokens_to_table(g2, native)` returns None!
    multi_grid_native = (
        OcrToken("Key", 110, 155, 170, 180, 1.0),
        OcrToken("Val", 250, 155, 310, 180, 1.0),
        OcrToken("X", 110, 255, 140, 280, 1.0),
        OcrToken("10", 250, 255, 290, 280, 1.0),
        OcrToken("Banner", 440, 155, 530, 180, 1.0),
        OcrToken("Title", 590, 155, 660, 180, 1.0),
    )
    multi_img = _draw_bordered_grid_image(800, 1000, [(80, 120, 370, 320, 2, 2)])
    multi_page = PageImage(
        1,
        0,
        multi_img,
        800,
        1000,
        "render",
        native_tokens=multi_grid_native,
        has_native_text=True,
        has_raster_scan=False,
    )
    _mock_opened_pages(monkeypatch, [multi_page], estimated_ocr_pages=0)
    res_multi = extract_tables(
        "multi_grid_partial.pdf",
        ExtractionConfig(device="cpu", text_source="auto", layout="always", workers=1),
        backend=OpenCVBackend(),
    )
    assert len(dispatched_grids) == 1
    assert dispatched_grids[0] == [g2]
    assert len(res_multi.raw_tables) == 2
    assert res_multi.raw_tables[0].rows == [["Key", "Val"], ["X", "10"]]
    assert res_multi.raw_tables[1].rows == [["Summary", ""], ["A", "42"]]

    # 3. Dynamic RTL resolution: when AutoLangState locks to Hebrew during ROI OCR fallback,
    #    BOTH table cells and attached native external caption use RTL word ordering.
    monkeypatch.undo()
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    rtl_tbl_reg = LayoutRegion("table", 0.94, 80.0, 150.0, 740.0, 420.0)
    rtl_cap_reg = LayoutRegion("caption", 0.91, 200.0, 95.0, 620.0, 138.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult(
                (rtl_cap_reg, rtl_tbl_reg), (rtl_tbl_reg,), (), (rtl_cap_reg,)
            )
        ),
    )

    def _rtl_lock_ocr(
        _self: OpenCVBackend,
        _page: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _resolved: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: tuple[int, int, int, int] | None = None,
        auto_state: Any = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box)
        if auto_state is not None:
            auto_state.detected_code = "he"
            auto_state.resolved = SimpleNamespace(pack=SimpleNamespace(rtl=True))
            auto_state.locked = True
        return [
            # Row 0: two words in col 1 (right-to-left: "שם" at x=600, "מלא" at x=520)
            OcrToken("שם", 600, 175, 650, 200, 0.98),
            OcrToken("מלא", 520, 175, 585, 200, 0.98),
            OcrToken("סכום", 140, 175, 220, 200, 0.98),
            OcrToken("פריט", 560, 255, 640, 280, 0.98),
            OcrToken("100", 140, 255, 210, 280, 0.98),
        ]

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _rtl_lock_ocr)

    rtl_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(120, 175, 660, 320)])
    # Native caption tokens arranged right-to-left ("טבלה" on the right, "1" on the left) +
    # 4 single-line header tokens inside Table ROI so native yields 0 tables -> OCR fallback.
    rtl_native = (
        OcrToken("טבלה", 480, 105, 560, 130, 1.0),
        OcrToken("1", 440, 105, 465, 130, 1.0),
        OcrToken("א", 140, 175, 165, 200, 1.0),
        OcrToken("ב", 260, 175, 285, 200, 1.0),
        OcrToken("ג", 400, 175, 425, 200, 1.0),
        OcrToken("ד", 540, 175, 565, 200, 1.0),
    )
    rtl_page = PageImage(
        1,
        0,
        rtl_img,
        800,
        1000,
        "render",
        native_tokens=rtl_native,
        has_native_text=True,
        has_raster_scan=False,
    )
    _mock_opened_pages(monkeypatch, [rtl_page], estimated_ocr_pages=0)
    res_rtl = extract_tables(
        "rtl_fallback_caption.pdf",
        ExtractionConfig(device="cpu", text_source="auto", ocr_lang="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert len(res_rtl.groups) == 1
    assert res_rtl.groups[0].csv_rows() == [["סכום", "שם מלא"], ["100", "פריט"]]
    assert res_rtl.raw_tables[0].title == "טבלה 1"

    # 4. Promoted text ROI (`is_promoted_text=True`) yielding 0 native tables must NOT trigger
    #    ROI OCR fallback even when dark ink exists inside the region.
    monkeypatch.undo()
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    promo_reg = LayoutRegion("text", 0.90, 80.0, 120.0, 740.0, 420.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((promo_reg,), (), (), ())
        ),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend._find_promoted_borderless_rois",
        lambda *_a, **_kw: [promo_reg],
    )
    promo_ocr_calls = 0

    def _forbid_promo_ocr(*_a: Any, **_kw: Any) -> list[OcrToken]:
        nonlocal promo_ocr_calls
        promo_ocr_calls += 1
        return []

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _forbid_promo_ocr)
    promo_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(100, 140, 700, 350)])
    promo_native = (
        OcrToken("Intro", 100, 40, 180, 65, 1.0),
        OcrToken("Note", 200, 40, 270, 65, 1.0),
        OcrToken("One", 100, 140, 160, 165, 1.0),
        OcrToken("Two", 260, 140, 320, 165, 1.0),
        OcrToken("Three", 420, 140, 490, 165, 1.0),
        OcrToken("Four", 580, 140, 640, 165, 1.0),
    )
    promo_page = PageImage(
        1,
        0,
        promo_img,
        800,
        1000,
        "render",
        native_tokens=promo_native,
        has_native_text=True,
        has_raster_scan=False,
    )
    _mock_opened_pages(monkeypatch, [promo_page], estimated_ocr_pages=0)
    res_promo = extract_tables(
        "promoted_no_fallback.pdf",
        ExtractionConfig(device="cpu", text_source="auto", workers=1),
        backend=OpenCVBackend(),
    )
    assert promo_ocr_calls == 0
    assert res_promo.ocr_pages == 0
    assert res_promo.groups == []


def test_extraction_result_layout_diagnostics_serialization() -> None:
    """ExtractionResult exposes zero-PII layout_label_counts and ocr_invoked_pages."""
    from pdf_table_extractor.exporter import build_manifest

    res = ExtractionResult(
        source_pdf=Path("photo.jpg"),
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[],
        ocr_pages=1,
        layout_pages=1,
        ocr_invoked_pages=1,
        ocr_token_count=42,
        zero_table_fallback_pages=1,
        borderless_prose_rejected=2,
        layout_label_counts={"text": 2, "picture": 1},
    )
    assert res.ocr_invoked_pages == 1
    assert res.ocr_token_count == 42
    assert res.zero_table_fallback_pages == 1
    assert res.borderless_prose_rejected == 2
    assert res.layout_label_counts == {"text": 2, "picture": 1}

    as_dict = res.to_dict()
    assert as_dict["ocr_invoked_pages"] == 1
    assert as_dict["ocr_token_count"] == 42
    assert as_dict["zero_table_fallback_pages"] == 1
    assert as_dict["borderless_prose_rejected"] == 2
    assert as_dict["layout_label_counts"] == {"text": 2, "picture": 1}

    manifest = build_manifest(res, {})
    assert manifest["ocr_invoked_pages"] == 1
    assert manifest["ocr_token_count"] == 42
    assert manifest["zero_table_fallback_pages"] == 1
    assert manifest["borderless_prose_rejected"] == 2
    assert manifest["layout_label_counts"] == {"text": 2, "picture": 1}

    default_res = ExtractionResult(
        source_pdf=Path("digital.pdf"),
        backend="opencv",
        resolved_device="cpu",
        execution_provider="CPUExecutionProvider",
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[],
    )
    assert default_res.ocr_invoked_pages == 0
    assert default_res.layout_label_counts == {}
    assert "layout_label_counts" not in default_res.to_dict()
    assert "layout_label_counts" not in build_manifest(default_res, {})


def test_promoted_borderless_rois_supports_document_index_2col_and_paired_text() -> None:
    """Zero-table fallback ROI promoter supports document_index/form/kv, compact 2-col text,
    and horizontally paired 2-col text boxes while rejecting wide 2-col prose columns.
    """
    from pdf_table_extractor.backends.opencv_backend import (
        _find_zero_table_fallback_rois,
    )

    # 1. Clean 2-col document_index (label + right-aligned price) -> promoted.
    # Draw glyph-like stroke sequences rather than hollow-edged solid blocks.
    gray_idx = np.full((600, 900), 255, dtype=np.uint8)
    for r in range(5):
        y = 80 + r * 80
        for gx in range(70, 290, 12):
            gray_idx[y : y + 20, gx : gx + 6] = 30
        for gx in range(680, 785, 12):
            gray_idx[y : y + 20, gx : gx + 6] = 30
    doc_idx_reg = LayoutRegion("document_index", 0.56, 40.0, 50.0, 840.0, 520.0)
    lr_idx = PageLayoutResult((doc_idx_reg,), (), (), ())
    promoted_idx = _find_zero_table_fallback_rois(gray_idx, lr_idx, ())
    assert len(promoted_idx) == 1

    # 2. Compact 2-col invoice inside a single text region -> promoted.
    text_reg = LayoutRegion("text", 0.80, 40.0, 50.0, 840.0, 520.0)
    lr_txt = PageLayoutResult((text_reg,), (), (), ())
    promoted_txt = _find_zero_table_fallback_rois(gray_idx, lr_txt, ())
    assert len(promoted_txt) == 1

    # 3. Horizontally paired left/right text regions (split 2-col table) -> union ROI promoted.
    left_reg = LayoutRegion("text", 0.58, 50.0, 60.0, 340.0, 500.0)
    right_reg = LayoutRegion("text", 0.52, 640.0, 60.0, 820.0, 500.0)
    lr_pair = PageLayoutResult((left_reg, right_reg), (), (), ())
    promoted_pair = _find_zero_table_fallback_rois(gray_idx, lr_pair, ())
    assert len(promoted_pair) == 1
    assert promoted_pair[0].x1 <= 50.0 and promoted_pair[0].x2 >= 820.0

    # 4. Wide 2-col prose (two ~45% width columns with dense wrapped text) -> NOT promoted.
    gray_prose = np.full((600, 900), 255, dtype=np.uint8)
    for r in range(8):
        y = 60 + r * 50
        for gx in range(40, 415, 12):
            gray_prose[y : y + 18, gx : gx + 6] = 30
        for gx in range(465, 845, 12):
            gray_prose[y : y + 18, gx : gx + 6] = 30
    prose_left = LayoutRegion("text", 0.95, 35.0, 50.0, 420.0, 500.0)
    prose_right = LayoutRegion("text", 0.95, 460.0, 50.0, 850.0, 500.0)
    lr_prose = PageLayoutResult((prose_left, prose_right), (), (), ())
    assert _find_zero_table_fallback_rois(gray_prose, lr_prose, ()) == []


def test_zero_table_fallback_promotes_tight_row_stack_and_large_code_roi() -> None:
    """Pass 3 groups tightly-spaced item rows separately from wide header lines above a blank gap,
    and large monospaced 'code' regions on zero-prose pages are promoted as fallback ROIs.
    """
    from pdf_table_extractor.backends.opencv_backend import (
        _find_zero_table_fallback_rois,
    )

    # 1. Two wide header lines (y=200..285) separated by a 60px blank gap from 4 tight item rows
    #    (y=345..520, v_gap=10px) with compact right-aligned prices -> tight item stack promoted!
    gray_receipt = np.full((900, 1000), 255, dtype=np.uint8)
    for y in (205, 250):
        # Wide left + wide right header fields (> 35% width, fails compact check if merged)
        for gx in range(120, 460, 12):
            gray_receipt[y : y + 20, gx : gx + 6] = 30
        for gx in range(520, 880, 12):
            gray_receipt[y : y + 20, gx : gx + 6] = 30
    item_ys = (350, 395, 440, 485)
    for y in item_ys:
        for gx in range(130, 440, 12):
            gray_receipt[y : y + 20, gx : gx + 6] = 30
        for gx in range(770, 860, 12):
            gray_receipt[y : y + 20, gx : gx + 6] = 30

    regions = (
        LayoutRegion("text", 0.65, 110.0, 200.0, 890.0, 235.0),
        LayoutRegion("text", 0.65, 110.0, 245.0, 890.0, 280.0),
        LayoutRegion("text", 0.72, 120.0, 345.0, 880.0, 380.0),
        LayoutRegion("text", 0.74, 120.0, 390.0, 880.0, 425.0),
        LayoutRegion("text", 0.76, 120.0, 435.0, 880.0, 470.0),
        LayoutRegion("text", 0.78, 120.0, 480.0, 880.0, 515.0),
    )
    promoted = _find_zero_table_fallback_rois(
        gray_receipt, PageLayoutResult(regions, (), (), ()), ()
    )
    assert len(promoted) == 1
    assert promoted[0].y1 >= 340.0
    assert promoted[0].y2 <= 525.0

    # 2. Large monospaced 'code' region (e.g. faded thermal receipt with broken low-contrast CCs)
    #    on a zero-prose page -> promoted even when adaptive-threshold CC is blank/faint.
    gray_faint = np.full((1000, 800), 255, dtype=np.uint8)
    code_reg = LayoutRegion("code", 0.65, 60.0, 100.0, 740.0, 900.0)
    hdr_reg = LayoutRegion("section_header", 0.55, 260.0, 95.0, 500.0, 140.0)
    promoted_code = _find_zero_table_fallback_rois(
        gray_faint, PageLayoutResult((code_reg, hdr_reg), (), (), ()), ()
    )
    assert len(promoted_code) == 1
    assert promoted_code[0].label == "code"


def test_sparse_layout_body_fallback_recovers_scanned_pdf_and_blocks_charts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When layout covers <8% of a scanned PDF/image with <=8 non-picture boxes, substantial
    unlabeled ink, no large pictures, and 0 tall prose blocks (aged/faded invoice where layout
    missed the body), zero-table fallback runs guarded OCR on both scanned PDFs and standalone
    images; short memos and confirmed chart pages remain at 0 OCR calls.
    """
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    hdr_reg = LayoutRegion("section_header", 0.60, 60.0, 40.0, 320.0, 85.0)
    ftr_reg = LayoutRegion("page_footer", 0.70, 300.0, 940.0, 520.0, 970.0)

    class _SparseDet:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            return PageLayoutResult((hdr_reg, ftr_reg), (), (), ())

    ocr_calls = 0

    def _fake_ocr(*_a: Any, **_kw: Any) -> list[OcrToken]:
        nonlocal ocr_calls
        ocr_calls += 1
        return [
            OcrToken("Item", 80, 260, 180, 288, 0.99),
            OcrToken("Price", 580, 260, 690, 288, 0.99),
            OcrToken("Velour", 80, 320, 200, 348, 0.99),
            OcrToken("164.50", 580, 320, 695, 348, 0.99),
            OcrToken("Seide", 80, 380, 190, 408, 0.99),
            OcrToken("291.60", 580, 380, 695, 408, 0.99),
        ]

    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _SparseDet())
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fake_ocr)

    # Scanned PDF page (source_mode="render", has_native_text=False) with faint ink
    scan_img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(80, 260, 700, 420)])
    scan_page = PageImage(1, 0, scan_img, 800, 1000, "render", has_native_text=False)
    _mock_opened_pages(monkeypatch, [scan_page], estimated_ocr_pages=1)

    res = extract_tables(
        "aged_scan_invoice.pdf",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=False, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 1
    assert res.ocr_invoked_pages == 1
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == [
        ["Item", "Price"],
        ["Velour", "164.50"],
        ["Seide", "291.60"],
    ]

    # Guardrail B: short memo with sparse boxes (<8% area) and NO unlabeled body ink skips OCR.
    ocr_calls = 0
    memo_img = _draw_bordered_grid_image(
        800, 1000, [], extra_ink_rects=[(65, 45, 315, 80), (305, 945, 515, 965)]
    )
    memo_page = PageImage(1, 0, memo_img, 800, 1000, "render", has_native_text=False)
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _SparseDet())
    _mock_opened_pages(monkeypatch, [memo_page], estimated_ocr_pages=1)
    res_memo = extract_tables(
        "short_memo.pdf",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=False, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 0
    assert res_memo.groups == []

    # Guardrail C: confirmed chart page (large picture score>=0.65 + section_header) skips OCR.
    ocr_calls = 0
    chart_pic = LayoutRegion("picture", 0.85, 100.0, 200.0, 700.0, 650.0)

    class _ChartOnlyDet:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            return PageLayoutResult((hdr_reg, chart_pic), (), (chart_pic,), ())

    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _ChartOnlyDet())
    _mock_opened_pages(monkeypatch, [scan_page], estimated_ocr_pages=1)
    res_chart = extract_tables(
        "chart_only.pdf",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=False, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 0
    assert res_chart.groups == []


def test_compact_col_check_is_margin_invariant_and_probe_rotation_runs_zero_table_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wide outer page margins must not make twin equal prose columns pass `require_compact_col`,
    and low-confidence `doc_ori` rotation recovery must still run zero-table borderless fallback.
    """
    from pdf_table_extractor.backends.opencv_backend import (
        _region_has_borderless_table_layout,
    )

    # 1. Twin equal 45%/45% prose columns centered inside wide desk margins (25% each side)
    #    occupy only ~23% of full page width each, yet must still be rejected by compact check.
    gray_wide_margin_prose = np.full((600, 1200), 255, dtype=np.uint8)
    for r in range(6):
        y = 80 + r * 65
        for gx in range(300, 560, 12):
            gray_wide_margin_prose[y : y + 18, gx : gx + 6] = 30
        for gx in range(640, 900, 12):
            gray_wide_margin_prose[y : y + 18, gx : gx + 6] = 30
    full_page_reg = LayoutRegion("image", 1.0, 0.0, 0.0, 1200.0, 600.0)
    assert not _region_has_borderless_table_layout(
        gray_wide_margin_prose, full_page_reg, min_cols=2, require_compact_col=True
    )

    # 2. Low-confidence doc_ori -> OCR orientation probe rotates 90° CW -> upright layout tags
    #    receipt as `code` (0 `table` regions) -> zero-table fallback still extracts the table
    #    and resets discarded sideways diagnostics cleanly.
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    class _LowConfOri:
        def predict(self, _rgb: np.ndarray) -> OrientationPrediction:
            return OrientationPrediction(angle_deg=0, rotate_cw_to_upright=0, confidence=0.42)

    class _RotateAwareDet:
        def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            h, w = rgb.shape[:2]
            if w > h:
                # Sideways (initial 1000x800): only a stray header
                hdr = LayoutRegion("section_header", 0.55, 50.0, 50.0, 260.0, 95.0)
                return PageLayoutResult((hdr,), (), (), ())
            # Upright (rotated 800x1000): receipt labeled as large `code` block
            code = LayoutRegion("code", 0.68, 60.0, 100.0, 740.0, 880.0)
            return PageLayoutResult((code,), (), (), ())

    def _fake_probe_and_roi_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        *_args: Any,
        **kwargs: Any,
    ) -> list[OcrToken]:
        probe = kwargs.get("orientation_probe")
        if probe is not None and page.width > page.height:
            probe["rotate_cw"] = 90
            return [OcrToken("sideways", 100, 100, 200, 140, 0.90)]
        return [
            OcrToken("Item", 90, 180, 190, 210, 0.99),
            OcrToken("Price", 560, 180, 680, 210, 0.99),
            OcrToken("Coffee", 90, 240, 220, 270, 0.99),
            OcrToken("4.50", 575, 240, 680, 270, 0.99),
            OcrToken("Tea", 90, 300, 180, 330, 0.99),
            OcrToken("3.00", 575, 300, 680, 330, 0.99),
        ]

    monkeypatch.setattr(
        OpenCVBackend, "_get_orientation_classifier", lambda *_a, **_kw: _LowConfOri()
    )
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _RotateAwareDet())
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fake_probe_and_roi_ocr)

    sideways_img = _draw_bordered_grid_image(1000, 800, [], extra_ink_rects=[(100, 120, 820, 640)])
    sideways_page = PageImage(1, 0, sideways_img, 1000, 800, "image", has_native_text=False)
    _mock_opened_pages(monkeypatch, [sideways_page], estimated_ocr_pages=1)

    res = extract_tables(
        "sideways_receipt.jpg",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=True, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == [["Item", "Price"], ["Coffee", "4.50"], ["Tea", "3.00"]]
    assert res.layout_label_counts == {"code": 1}
    assert res.ocr_token_count == 6
    assert res.zero_table_fallback_pages == 1
    assert res.rotated_pages == {1: 90}


def test_streaming_multiworker_diagnostics_aggregation_matches_single_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #16c: Multi-worker streaming (`workers=2`) matches `workers=1` across all
    diagnostic counters (including `borderless_prose_rejected`) and extracted rows.
    """
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    code_reg = LayoutRegion("code", 0.66, 60.0, 100.0, 740.0, 880.0)

    class _CodeDet:
        def detect(self, _rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            return PageLayoutResult((code_reg,), (), (), ())

    def _fake_ocr(_self: OpenCVBackend, page: PageImage, *_a: Any, **_kw: Any) -> list[OcrToken]:
        if page.page_number == 3:
            # 2-column wrapped prose paragraphs (no numbers/currency) -> rejected as prose!
            prose_rows = [
                ("the quarterly newsletter highlights", "several ongoing initiatives across"),
                ("regional operations and explains", "how community teams coordinate"),
                ("their weekly planning sessions", "while sharing practical lessons"),
                ("from recent field deployments", "across multiple partner sites"),
                ("and reviewing feedback collected", "during seasonal listening tours"),
            ]
            toks: list[OcrToken] = []
            for idx, (left_col, right_col) in enumerate(prose_rows):
                y0 = 180.0 + idx * 45.0
                toks.append(OcrToken(left_col, 80.0, y0, 360.0, y0 + 26.0, 0.98))
                toks.append(OcrToken(right_col, 430.0, y0, 710.0, y0 + 26.0, 0.98))
            return toks
        return [
            OcrToken("Item", 90, 180, 190, 210, 0.99),
            OcrToken("Price", 560, 180, 680, 210, 0.99),
            OcrToken("Milk", 90, 240, 200, 270, 0.99),
            OcrToken("2.49", 575, 240, 680, 270, 0.99),
            OcrToken("Bread", 90, 300, 210, 330, 0.99),
            OcrToken("3.20", 575, 300, 680, 330, 0.99),
        ]

    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _CodeDet())
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fake_ocr)

    img = _draw_bordered_grid_image(800, 1000, [], extra_ink_rects=[(80, 180, 710, 420)])

    def _run_with_workers(workers: int) -> ExtractionResult:
        pages = [
            PageImage(1, 0, img.copy(), 800, 1000, "render", has_native_text=False),
            PageImage(2, 0, img.copy(), 800, 1000, "render", has_native_text=False),
            PageImage(3, 0, img.copy(), 800, 1000, "render", has_native_text=False),
        ]
        _mock_opened_pages(monkeypatch, pages, estimated_ocr_pages=3)
        return extract_tables(
            "three_page_scan.pdf",
            ExtractionConfig(
                device="cpu",
                layout="auto",
                borderless_tables=True,
                auto_rotate=False,
                workers=workers,
            ),
            backend=OpenCVBackend(),
        )

    res_w1 = _run_with_workers(1)
    res_w2 = _run_with_workers(2)

    assert res_w1.layout_pages == 3
    assert res_w1.ocr_invoked_pages == 3
    assert res_w1.ocr_token_count == 22
    assert res_w1.zero_table_fallback_pages == 3
    assert res_w1.borderless_prose_rejected == 1
    assert res_w1.layout_label_counts == {"code": 3}
    assert len(res_w1.groups) == 1

    assert res_w2.layout_pages == res_w1.layout_pages
    assert res_w2.ocr_invoked_pages == res_w1.ocr_invoked_pages
    assert res_w2.ocr_token_count == res_w1.ocr_token_count
    assert res_w2.zero_table_fallback_pages == res_w1.zero_table_fallback_pages
    assert res_w2.borderless_prose_rejected == res_w1.borderless_prose_rejected
    assert res_w2.layout_label_counts == res_w1.layout_label_counts
    assert [g.csv_rows() for g in res_w2.groups] == [g.csv_rows() for g in res_w1.groups]


def test_orientation_classifier_extreme_aspect_ratio_caps_resize_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High #1: center-cropping long axis before cv2.resize caps memory on extreme aspects."""
    import cv2

    model_file = tmp_path / "pp_lcnet_doc_ori.onnx"
    model_file.write_bytes(b"mock-ori-model")

    resize_sizes: list[tuple[int, int]] = []
    real_resize = cv2.resize

    def _spy_resize(src: np.ndarray, dsize: tuple[int, int], *args: Any, **kwargs: Any) -> Any:
        resize_sizes.append((int(dsize[0]), int(dsize[1])))
        return real_resize(src, dsize, *args, **kwargs)

    class _FakeOriSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="x")]

        def run(self, _out: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert feed["x"].shape == (1, 3, 224, 224)
            return [np.array([[0.94, 0.02, 0.02, 0.02]], dtype=np.float32)]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeOriSession)
    monkeypatch.setattr(cv2, "resize", _spy_resize)

    clf = OrientationClassifier(model_file)
    for shape in ((100_000, 1, 3), (1, 100_000, 3), (50_000, 10, 3), (10, 50_000, 3)):
        arr = np.full(shape, 180, dtype=np.uint8)
        pred = clf.predict(arr)
        assert pred.angle_deg == 0
        assert pred.confidence == pytest.approx(0.94)

    assert len(resize_sizes) == 4
    for new_w, new_h in resize_sizes:
        assert 224 <= new_w <= 256
        assert 224 <= new_h <= 256
        assert new_w * new_h * 3 <= 256 * 256 * 3


def test_download_utils_hop_by_hop_https_redirect_handler_blocks_downgrade_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium #19: StrictHTTPSRedirectHandler rejects https->http->https before sending hop 2."""
    import email.message
    import urllib.request as _ur

    from pdf_table_extractor._download_utils import (
        StrictHTTPSRedirectHandler,
        download_verified_file,
    )

    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)

    requested_urls: list[str] = []
    payload = b"verified-https-hop-payload"
    payload_sha = hashlib.sha256(payload).hexdigest()

    def _redirect_headers(location: str) -> email.message.Message:
        msg = email.message.Message()
        msg["Location"] = location
        return msg

    class _StubHTTPHandler(_ur.HTTPHandler):
        def http_open(self, req: _ur.Request) -> Any:
            requested_urls.append(req.full_url)
            raise AssertionError(f"Insecure HTTP hop must never be sent: {req.full_url}")

    class _StubHTTPSHandler(_ur.HTTPSHandler):
        def https_open(self, req: _ur.Request) -> Any:
            url = req.full_url
            requested_urls.append(url)
            if url == "https://start.example.com/downgrade":
                resp = io.BytesIO(b"")
                return self.parent.error(
                    "http",
                    req,
                    resp,
                    302,
                    "Found",
                    _redirect_headers("http://insecure.example.com/mid"),
                )
            if url == "https://start.example.com/safe":
                resp = io.BytesIO(b"")
                return self.parent.error(
                    "http",
                    req,
                    resp,
                    302,
                    "Found",
                    _redirect_headers("https://cdn.example.com/final.onnx"),
                )
            if url == "https://cdn.example.com/final.onnx":
                import urllib.response as _uresp

                ok_resp: Any = _uresp.addinfourl(
                    io.BytesIO(payload), email.message.Message(), url, code=200
                )
                ok_resp.msg = "OK"
                return ok_resp
            raise AssertionError(f"Unexpected HTTPS URL requested: {url}")

    real_build_opener = _ur.build_opener

    def _fake_build_opener(*handlers: Any) -> Any:
        assert any(isinstance(h, StrictHTTPSRedirectHandler) for h in handlers)
        return real_build_opener(_StubHTTPHandler(), _StubHTTPSHandler(), *handlers)

    monkeypatch.setattr(_ur, "build_opener", _fake_build_opener)

    # 1. https -> http downgrade MUST be blocked before http_open is ever called.
    target_bad = tmp_path / "downgrade.onnx"
    with pytest.raises(RuntimeError, match="Refusing non-HTTPS redirect target"):
        download_verified_file(
            "https://start.example.com/downgrade",
            target_bad,
            expected_sha256=payload_sha,
            max_bytes=1024,
        )
    assert requested_urls == ["https://start.example.com/downgrade"]
    assert not target_bad.exists()
    assert list(tmp_path.glob("*.part")) == []

    # 2. https -> https redirect succeeds and verifies SHA-256 cleanly.
    requested_urls.clear()
    target_ok = tmp_path / "safe.onnx"
    out = download_verified_file(
        "https://start.example.com/safe",
        target_ok,
        expected_sha256=payload_sha,
        max_bytes=1024,
    )
    assert out == target_ok
    assert out.read_bytes() == payload
    assert requested_urls == [
        "https://start.example.com/safe",
        "https://cdn.example.com/final.onnx",
    ]


def test_layout_detector_gpu_session_lock_serializes_concurrent_detect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium #21: GPU LayoutDetector serializes concurrent detect(); CPU allows parallelism."""
    model_file = tmp_path / "egret.onnx"
    model_file.write_bytes(b"mock-egret")

    logits = np.full((1, 1, 17), -10.0, dtype=np.float32)
    boxes = np.zeros((1, 1, 4), dtype=np.float32)

    active = 0
    max_active = 0
    counter_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()
    cpu_barrier = threading.Barrier(2)

    class _TrackingSession:
        def __init__(self, *_a: Any, providers: list[Any] | None = None, **_kw: Any) -> None:
            self.is_gpu = any(
                (p[0] if isinstance(p, tuple) else p) != CPU_EP for p in (providers or [])
            )

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="pixel_values")]

        def run(self, _out: Any, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                if self.is_gpu:
                    if not first_entered.is_set():
                        first_entered.set()
                        release_first.wait(timeout=2.0)
                else:
                    cpu_barrier.wait(timeout=2.0)
                return [logits, boxes]
            finally:
                with counter_lock:
                    active -= 1

    monkeypatch.setattr("onnxruntime.InferenceSession", _TrackingSession)

    # 1. GPU LayoutDetector (CUDA_EP) serializes concurrent session.run() calls.
    gpu_acc = ResolvedAccelerator("cuda", "cuda", 0, (CUDA_EP, CPU_EP), CUDA_EP, "cuda:0")
    gpu_det = LayoutDetector(model_file, gpu_acc)
    assert gpu_det._gpu_lock is not None

    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    start_barrier = threading.Barrier(2)
    errs: list[BaseException] = []

    def _run_gpu() -> None:
        try:
            start_barrier.wait(timeout=2.0)
            gpu_det.detect(img)
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)

    t1 = threading.Thread(target=_run_gpu)
    t2 = threading.Thread(target=_run_gpu)
    t1.start()
    t2.start()
    assert first_entered.wait(timeout=2.0)
    # Give thread 2 a moment to contend on the lock; max_active must remain 1!
    release_first.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert errs == []
    assert max_active == 1

    # 2. CPU LayoutDetector does NOT hold a GPU lock and permits concurrent session.run().
    active = 0
    max_active = 0
    cpu_acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    cpu_det = LayoutDetector(model_file, cpu_acc)
    assert cpu_det._gpu_lock is None

    def _run_cpu() -> None:
        try:
            cpu_det.detect(img)
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)

    c1 = threading.Thread(target=_run_cpu)
    c2 = threading.Thread(target=_run_cpu)
    c1.start()
    c2.start()
    c1.join(timeout=3.0)
    c2.join(timeout=3.0)
    assert errs == []
    assert max_active == 2


def test_normalize_rgb_image_guards_empty_dtype_and_rgba_white_composite() -> None:
    """Low #12: _normalize_rgb_image rejects 0x0/non-uint8 cleanly & composites RGBA on white."""
    from pdf_table_extractor.layout import _normalize_rgb_image

    # Invalid empty / rank / channel shapes raise ValueError (not cv2.error).
    for bad_shape in ((0, 0, 3), (0, 10, 3), (10, 0), (10,), (1, 10, 10, 3), (10, 10, 2)):
        with pytest.raises(ValueError):
            _normalize_rgb_image(np.zeros(bad_shape, dtype=np.uint8))

    # Non-uint8 dtypes raise ValueError cleanly (no /255 mis-scaling or cv2.error).
    for bad_dtype in (np.float32, np.float64, np.uint16, np.int32, np.bool_):
        with pytest.raises(ValueError, match="uint8"):
            _normalize_rgb_image(np.zeros((8, 8, 3), dtype=bad_dtype))
        with pytest.raises(ValueError, match="uint8"):
            _normalize_rgb_image(np.zeros((8, 8), dtype=bad_dtype))

    # 2D grayscale & (H, W, 1) uint8 convert to (H, W, 3) RGB.
    gray2d = np.full((4, 5), 100, dtype=np.uint8)
    out2d = _normalize_rgb_image(gray2d)
    assert out2d.shape == (4, 5, 3) and np.all(out2d == 100)
    out1ch = _normalize_rgb_image(gray2d[:, :, None])
    assert out1ch.shape == (4, 5, 3) and np.all(out1ch == 100)

    # RGBA uint8 composites alpha onto white rather than dropping alpha onto black.
    rgba = np.zeros((1, 3, 4), dtype=np.uint8)
    rgba[0, 0] = [0, 0, 0, 0]  # fully transparent -> white
    rgba[0, 1] = [10, 20, 30, 128]  # 50% alpha -> (132, 137, 142)
    rgba[0, 2] = [10, 20, 30, 255]  # opaque -> (10, 20, 30)
    out_rgba = _normalize_rgb_image(rgba)
    assert tuple(int(v) for v in out_rgba[0, 0]) == (255, 255, 255)
    assert tuple(int(v) for v in out_rgba[0, 1]) == (132, 137, 142)
    assert tuple(int(v) for v in out_rgba[0, 2]) == (10, 20, 30)


def test_shared_layout_cache_cold_start_hashes_once_and_does_not_block_unrelated_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Low #13: N concurrent cold-start threads hash SHA-256 once & don't block unrelated keys."""
    import pdf_table_extractor.layout as layout_mod

    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    monkeypatch.delenv("PDF2CSV_LAYOUT_MODEL", raising=False)
    monkeypatch.delenv("PDF2CSV_ORI_MODEL", raising=False)

    layout_bytes = b"cold-start-egret-model"
    ori_bytes = b"cold-start-ori-model"
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "layout",
        replace(_LAYOUT_MODELS["layout"], sha256=hashlib.sha256(layout_bytes).hexdigest()),
    )
    monkeypatch.setitem(
        _LAYOUT_MODELS,
        "ori",
        replace(_LAYOUT_MODELS["ori"], sha256=hashlib.sha256(ori_bytes).hexdigest()),
    )
    layout_dir = tmp_path / "layout"
    layout_dir.mkdir(parents=True)
    (layout_dir / _LAYOUT_MODELS["layout"].filename).write_bytes(layout_bytes)
    (layout_dir / _LAYOUT_MODELS["ori"].filename).write_bytes(ori_bytes)

    sha_calls: dict[str, int] = {}
    sha_lock = threading.Lock()
    real_sha = layout_mod._sha256_file

    def _counting_sha(path: Path) -> str:
        with sha_lock:
            sha_calls[path.name] = sha_calls.get(path.name, 0) + 1
        return real_sha(path)

    monkeypatch.setattr(layout_mod, "_sha256_file", _counting_sha)

    layout_init_entered = threading.Event()
    allow_layout_init_finish = threading.Event()
    init_counts: dict[str, int] = {}
    init_lock = threading.Lock()

    class _ControlledSession:
        def __init__(self, path: str, **_kw: Any) -> None:
            name = Path(path).name
            with init_lock:
                init_counts[name] = init_counts.get(name, 0) + 1
            if "egret" in name:
                layout_init_entered.set()
                assert allow_layout_init_finish.wait(timeout=3.0), (
                    "Layout init stalled waiting on unrelated ori lookup"
                )
            self._inp = "pixel_values" if "egret" in name else "x"

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name=self._inp)]

    monkeypatch.setattr("onnxruntime.InferenceSession", _ControlledSession)

    acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    n_threads = 6
    barrier = threading.Barrier(n_threads)
    detectors: list[LayoutDetector] = []
    det_lock = threading.Lock()
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait(timeout=3.0)
            det = get_shared_layout_detector(acc, lang_dir=tmp_path)
            with det_lock:
                detectors.append(det)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for t in threads:
        t.start()

    assert layout_init_entered.wait(timeout=3.0)

    # While layout InferenceSession init is blocked, unrelated `ori` cold-start MUST complete!
    ori_clf = get_shared_orientation_classifier(lang_dir=tmp_path)
    assert isinstance(ori_clf, OrientationClassifier)

    allow_layout_init_finish.set()
    for t in threads:
        t.join(timeout=3.0)

    assert errors == []
    assert len(detectors) == n_threads
    assert all(d is detectors[0] for d in detectors)
    assert sha_calls[_LAYOUT_MODELS["layout"].filename] == 1
    assert init_counts[_LAYOUT_MODELS["layout"].filename] == 1
    assert sha_calls[_LAYOUT_MODELS["ori"].filename] == 1
    assert init_counts[_LAYOUT_MODELS["ori"].filename] == 1


def test_layout_and_ori_malformed_onnx_outputs_handled_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M25 / Low #18: malformed ONNX output shapes, invalid class IDs, and degenerate boxes."""
    ori_file = tmp_path / "ori.onnx"
    ori_file.write_bytes(b"ori")
    egret_file = tmp_path / "egret.onnx"
    egret_file.write_bytes(b"egret")

    ori_output: list[np.ndarray] = [np.array([[0.5, 0.5]], dtype=np.float32)]
    layout_outputs: list[np.ndarray] = [np.zeros((1, 2, 17), dtype=np.float32)]

    class _MalformedSession:
        def __init__(self, path: str, **_kw: Any) -> None:
            self._is_ori = "ori" in Path(path).name

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="x" if self._is_ori else "pixel_values")]

        def run(self, _out: Any, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return ori_output if self._is_ori else layout_outputs

    monkeypatch.setattr("onnxruntime.InferenceSession", _MalformedSession)
    rgb = np.full((64, 64, 3), 255, dtype=np.uint8)

    # 1. OrientationClassifier with < 4 classes raises RuntimeError; NaN falls back to 0/0.0.
    clf = OrientationClassifier(ori_file)
    with pytest.raises(RuntimeError, match="expected >= 4 classes"):
        clf.predict(rgb)
    ori_output = [np.array([[np.nan, 0.1, 0.2, 0.3]], dtype=np.float32)]
    assert clf.predict(rgb) == OrientationPrediction(0, 0, 0.0)

    # 2. LayoutDetector with < 2 outputs raises RuntimeError.
    det = LayoutDetector(egret_file)
    with pytest.raises(RuntimeError, match="Expected >= 2 outputs"):
        det.detect(rgb)

    # 3. Out-of-range class ID (> 16) and degenerate zero-area boxes are skipped cleanly.
    bad_logits = np.full((1, 3, 20), -10.0, dtype=np.float32)
    bad_logits[0, 0, 19] = 5.0  # class_id=19 >= len(LAYOUT_LABELS) -> skipped
    bad_logits[0, 1, 8] = 5.0  # valid table class, but zero-width box -> skipped
    bad_logits[0, 2, 8] = 5.0  # valid table class & valid box -> kept
    bad_boxes = np.array(
        [[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.0, 0.2], [0.5, 0.5, 0.4, 0.4]]],
        dtype=np.float32,
    )
    layout_outputs = [bad_logits, bad_boxes]
    res = det.detect(rgb, score_threshold=0.45)
    assert len(res.regions) == 1
    assert res.tables[0].label == "table"


def test_sole_picture_cropped_table_screenshot_recovers_table_and_blocks_doc_charts_and_flowcharts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Problem #3 regression: standalone cropped table screenshot (~690x150) whose ONLY layout
    detection is `picture` (score >= 0.78, area < 85%, zero non-picture regions) runs CC-validated
    borderless fallback and extracts the table, while document charts (with any non-picture region)
    and cropped flowcharts (rejected by strict `detect_borderless_tables`) still yield 0 tables.
    """
    _forbid_network_and_onnx(monkeypatch)
    _noop_deskew(monkeypatch)

    # Render a realistic ~690x150 cropped 4x4 borderless table screenshot (clear 4-col CC bands).
    w, h = 690, 150
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    row_ys = (14, 46, 78, 110)
    col_spans = ((18, 220), (285, 360), (425, 500), (565, 650))
    for ry in row_ys:
        for cx1, cx2 in col_spans:
            for gx in range(cx1, cx2, 10):
                arr[ry : ry + 16, gx : min(gx + 5, cx2)] = 25
    screenshot_img = Image.fromarray(arr)
    sole_pic = LayoutRegion("picture", 0.90, 20.0, 12.0, 668.0, 138.0)  # ~79% of 690x150

    table_tokens = [
        OcrToken("Показатель", 20, 14, 210, 32, 0.98),
        OcrToken("2024", 288, 14, 355, 32, 0.99),
        OcrToken("2025", 428, 14, 495, 32, 0.99),
        OcrToken("Изм.", 568, 14, 640, 32, 0.98),
        OcrToken("Выручка", 20, 46, 175, 64, 0.98),
        OcrToken("1240", 288, 46, 355, 64, 0.99),
        OcrToken("1580", 428, 46, 495, 64, 0.99),
        OcrToken("+27%", 568, 46, 645, 64, 0.99),
        OcrToken("Прибыль", 20, 78, 180, 96, 0.98),
        OcrToken("310", 288, 78, 345, 96, 0.99),
        OcrToken("420", 428, 78, 485, 96, 0.99),
        OcrToken("+35%", 568, 78, 645, 96, 0.99),
        OcrToken("Чистая", 20, 110, 165, 128, 0.98),
        OcrToken("215", 288, 110, 345, 128, 0.99),
        OcrToken("298", 428, 110, 485, 128, 0.99),
        OcrToken("+39%", 568, 110, 645, 128, 0.99),
    ]

    ocr_calls = 0

    def _fake_ocr(*_a: Any, **_kw: Any) -> list[OcrToken]:
        nonlocal ocr_calls
        ocr_calls += 1
        return list(table_tokens)

    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fake_ocr)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((sole_pic,), (), (sole_pic,), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, screenshot_img, w, h, "image")], estimated_ocr_pages=1
    )

    # 1. Sole `picture` (0 non-picture regions) recovers the 4x4 table via CC-validated fallback!
    res = extract_tables(
        "ru_crop_690x150.png",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=False, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 1
    assert res.ocr_invoked_pages == 1
    assert res.zero_table_fallback_pages == 1
    assert len(res.groups) == 1
    assert res.groups[0].csv_rows() == [
        ["Показатель", "2024", "2025", "Изм."],
        ["Выручка", "1240", "1580", "+27%"],
        ["Прибыль", "310", "420", "+35%"],
        ["Чистая", "215", "298", "+39%"],
    ]

    # 2. Guardrail A: Same high-confidence `picture` accompanied by ANY non-picture document
    #    region (e.g. body text) MUST NOT trigger sole-picture fallback (0 OCR calls, 0 tables).
    ocr_calls = 0
    doc_txt = LayoutRegion("text", 0.85, 20.0, 2.0, 220.0, 12.0)
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((sole_pic, doc_txt), (), (sole_pic,), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, screenshot_img, w, h, "image")], estimated_ocr_pages=1
    )
    res_doc = extract_tables(
        "doc_chart.png",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=False, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert ocr_calls == 0
    assert res_doc.groups == []

    # 3. Guardrail B: Sole-picture ROI tagged `"image"` MUST require strict
    #    `detect_borderless_tables` (never `build_roi_scoped_table_grid`) -> scattered flowchart
    #    tokens yield 0 false positives!
    ocr_calls = 0
    flowchart_tokens = [
        OcrToken("Start Pipeline", 20, 14, 180, 32, 0.97),
        OcrToken("Validate Input Schema", 220, 44, 460, 62, 0.97),
        OcrToken("Branch A", 30, 76, 150, 94, 0.97),
        OcrToken("Branch B", 510, 76, 650, 94, 0.97),
        OcrToken("Merge Outputs & Notify", 210, 112, 470, 130, 0.97),
    ]
    monkeypatch.setattr(
        OpenCVBackend,
        "_run_selective_page_ocr",
        lambda *_a, **_kw: list(flowchart_tokens),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda _rgb, **_kw: PageLayoutResult((sole_pic,), (), (sole_pic,), ())
        ),
    )
    _mock_opened_pages(
        monkeypatch, [PageImage(1, 0, screenshot_img, w, h, "image")], estimated_ocr_pages=1
    )
    res_flow = extract_tables(
        "cropped_flowchart.png",
        ExtractionConfig(
            device="cpu", layout="auto", borderless_tables=True, auto_rotate=False, workers=1
        ),
        backend=OpenCVBackend(),
    )
    assert res_flow.groups == []
