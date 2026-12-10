"""Offline unit tests for layout models, config validation, and ONNX inference engine."""

from __future__ import annotations

import hashlib
import io
import math
import threading
import time
import urllib.request
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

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
from pdf_table_extractor.models import ExtractionConfig, ExtractionResult, LayoutMode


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
    ori_sha = hashlib.sha256(ori_bytes).hexdigest()
    egret_sha = hashlib.sha256(egret_bytes).hexdigest()

    monkeypatch.setitem(_LAYOUT_MODELS, "ori", replace(_LAYOUT_MODELS["ori"], sha256=ori_sha))
    monkeypatch.setitem(
        _LAYOUT_MODELS, "layout", replace(_LAYOUT_MODELS["layout"], sha256=egret_sha)
    )

    http_calls: list[str] = []

    def _fake_urlopen(req: Any, **_kwargs: Any) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        http_calls.append(url)
        if url == _LAYOUT_MODELS["ori"].url:
            return _FakeHTTPResponse(ori_bytes)
        if url == _LAYOUT_MODELS["layout"].url:
            return _FakeHTTPResponse(egret_bytes)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    before_statuses = get_layout_status(tmp_path)
    assert all(isinstance(st, LayoutModelStatus) for st in before_statuses)
    assert {st.key: st.installed for st in before_statuses} == {"ori": False, "layout": False}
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

    assert remove_layout_models(lang_dir=tmp_path) is True
    assert all(not p.exists() for p in installed_paths)
    assert remove_layout_models(lang_dir=tmp_path) is False
    assert {st.key: st.installed for st in get_layout_status(tmp_path)} == {
        "ori": False,
        "layout": False,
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
    errors: list[BaseException] = []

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
    time.sleep(0.05)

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
