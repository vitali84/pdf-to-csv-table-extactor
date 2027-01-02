"""Tests for the RapidOCR OpenCV backend registry, GPU params, and custom language packs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pdf_table_extractor.backends import BACKEND_NAMES, get_backend
from pdf_table_extractor.backends.opencv_backend import (
    _rocm_ort_provider_patch,
    build_rapidocr_params,
)
from pdf_table_extractor.hardware import (
    CPU_EP,
    CUDA_EP,
    MIGRAPHX_EP,
    ResolvedAccelerator,
)
from pdf_table_extractor.languages import LanguagePack, register_language, unregister_language
from pdf_table_extractor.models import ExtractionConfig


def _cpu_acc() -> ResolvedAccelerator:
    return ResolvedAccelerator(
        requested="cpu",
        resolved_device="cpu",
        gpu_id=0,
        onnx_providers=(CPU_EP,),
        onnx_primary_provider=CPU_EP,
        torch_device="cpu",
    )


def test_backend_registry() -> None:
    assert BACKEND_NAMES == ("opencv",)
    backend = get_backend("opencv")
    assert backend.name == "opencv"

    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("nonexistent")


def test_build_rapidocr_params_cuda_and_rocm() -> None:
    cfg = ExtractionConfig(ocr_lang="en")

    cuda_acc = ResolvedAccelerator(
        requested="cuda",
        resolved_device="cuda",
        gpu_id=1,
        onnx_providers=(CUDA_EP, CPU_EP),
        onnx_primary_provider=CUDA_EP,
        torch_device="cuda:1",
    )
    cuda_params = build_rapidocr_params(cfg, cuda_acc)
    assert cuda_params["Global.max_side_len"] == 2560
    assert cuda_params["Global.use_cls"] is False
    assert cuda_params["Det.max_candidates"] == 5000
    assert cuda_params["EngineConfig.onnxruntime.use_cuda"] is True
    assert cuda_params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"] == 1

    cpu_params = build_rapidocr_params(cfg, _cpu_acc())
    assert cpu_params["Global.use_cls"] is False
    assert cpu_params["EngineConfig.onnxruntime.intra_op_num_threads"] >= 1

    # NVIDIA CUDA with PyTorch fallback when onnxruntime-gpu is not installed
    cuda_torch_acc = ResolvedAccelerator(
        requested="cuda",
        resolved_device="cuda",
        gpu_id=2,
        onnx_providers=(CPU_EP,),
        onnx_primary_provider=CPU_EP,
        torch_device="cuda:2",
    )
    cuda_torch_params = build_rapidocr_params(cfg, cuda_torch_acc)
    assert cuda_torch_params["EngineConfig.torch.use_cuda"] is True
    assert cuda_torch_params["EngineConfig.torch.cuda_ep_cfg.device_id"] == 2

    # AMD ROCm with PyTorch HIP fallback when ORT is CPU-only
    rocm_torch_acc = ResolvedAccelerator(
        requested="rocm",
        resolved_device="rocm",
        gpu_id=0,
        onnx_providers=(CPU_EP,),
        onnx_primary_provider=CPU_EP,
        torch_device="cuda:0",
    )
    rocm_torch_params = build_rapidocr_params(cfg, rocm_torch_acc)
    assert rocm_torch_params["EngineConfig.torch.use_cuda"] is True
    assert rocm_torch_params["EngineConfig.torch.cuda_ep_cfg.device_id"] == 0

    # AMD ROCm with MIGraphX ORT EP keeps ONNX Runtime engine active
    rocm_ort_acc = ResolvedAccelerator(
        requested="rocm",
        resolved_device="rocm",
        gpu_id=0,
        onnx_providers=(MIGRAPHX_EP, CPU_EP),
        onnx_primary_provider=MIGRAPHX_EP,
        torch_device="cpu",
    )
    rocm_ort_params = build_rapidocr_params(cfg, rocm_ort_acc)
    assert rocm_ort_params["EngineConfig.onnxruntime.use_cuda"] is False
    assert "EngineConfig.torch.use_cuda" not in rocm_ort_params


def test_build_rapidocr_params_custom_language_pack(tmp_path: Path) -> None:
    rec_onnx = tmp_path / "hebrew_rec.onnx"
    rec_onnx.write_bytes(b"fake-onnx")
    keys_txt = tmp_path / "hebrew_keys.txt"
    keys_txt.write_text("א\nב\nג\n", encoding="utf-8")
    det_onnx = tmp_path / "custom_det.onnx"
    det_onnx.write_bytes(b"fake-det")

    register_language(
        LanguagePack(
            code="he_custom",
            name="Hebrew Custom",
            aliases=("heb_custom",),
            model_path=rec_onnx,
            keys_path=keys_txt,
            det_model_path=det_onnx,
            rec_img_shape=(3, 48, 320),
            rtl=True,
        )
    )
    try:
        params = build_rapidocr_params(ExtractionConfig(ocr_lang="heb_custom"), _cpu_acc())
        assert params["Rec.model_path"] == str(rec_onnx)
        assert params["Rec.rec_keys_path"] == str(keys_txt)
        assert params["Det.model_path"] == str(det_onnx)
        assert params["Rec.rec_img_shape"] == [3, 48, 320]
    finally:
        unregister_language("he_custom")


def test_rocm_ort_provider_patch_injects_and_restores() -> None:
    from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig

    orig = ProviderConfig.get_ep_list
    rocm_acc = ResolvedAccelerator(
        requested="rocm",
        resolved_device="rocm",
        gpu_id=2,
        onnx_providers=(MIGRAPHX_EP, CPU_EP),
        onnx_primary_provider=MIGRAPHX_EP,
        torch_device="cpu",
    )
    with _rocm_ort_provider_patch(rocm_acc):
        assert ProviderConfig.get_ep_list is not orig
    assert ProviderConfig.get_ep_list is orig


def test_rtl_token_joining_in_map_tokens_to_table() -> None:
    from PIL import Image

    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken, map_tokens_to_table
    from pdf_table_extractor.models import PageImage

    page = PageImage(1, 0, Image.new("RGB", (600, 300), (255, 255, 255)), 600, 300, "image")
    grid = DetectedGrid(
        x1=50,
        y1=50,
        x2=550,
        y2=200,
        row_bounds=(50, 125, 200),
        col_bounds=(50, 300, 550),
    )
    tokens = [
        # Rightmost Hebrew word ("שלום") must come first even under default rtl=False (`--lang en`).
        OcrToken("עולם", x1=70, y1=70, x2=150, y2=100, confidence=0.95),
        OcrToken("שלום", x1=180, y1=70, x2=270, y2=100, confidence=0.95),
        OcrToken("100", x1=350, y1=70, x2=420, y2=100, confidence=0.98),
        # Pure LTR Latin words follow explicit rtl flag.
        OcrToken("Alpha", x1=70, y1=145, x2=150, y2=175, confidence=0.95),
        OcrToken("Beta", x1=180, y1=145, x2=270, y2=175, confidence=0.95),
        OcrToken("200", x1=350, y1=145, x2=420, y2=175, confidence=0.98),
    ]
    tbl_rtl = map_tokens_to_table(
        grid, tokens, page, table_index=1, backend_name="opencv", rtl=True
    )
    assert tbl_rtl is not None
    assert tbl_rtl.rows[0][0] == "שלום עולם"
    # Pure-LTR Latin cells stay left-to-right even under rtl=True (e.g. English names in Arabic).
    assert tbl_rtl.rows[1][0] == "Alpha Beta"

    tbl_ltr = map_tokens_to_table(
        grid, tokens, page, table_index=1, backend_name="opencv", rtl=False
    )
    assert tbl_ltr is not None
    # Hebrew cell auto-orders right-to-left under default rtl=False while Latin stays left-to-right.
    assert tbl_ltr.rows[0][0] == "שלום עולם"
    assert tbl_ltr.rows[1][0] == "Alpha Beta"


def test_build_rapidocr_params_torch_non_english_onnx_and_text_score(tmp_path: Path) -> None:
    from rapidocr.utils.typings import EngineType, ModelType, OCRVersion

    rocm_torch_acc = ResolvedAccelerator(
        requested="rocm",
        resolved_device="rocm",
        gpu_id=0,
        onnx_providers=(CPU_EP,),
        onnx_primary_provider=CPU_EP,
        torch_device="cuda:0",
    )

    # 1. min_confidence propagates to RapidOCR Global.text_score (even below 50!).
    low_conf = build_rapidocr_params(ExtractionConfig(ocr_lang="en", min_confidence=20), _cpu_acc())
    assert low_conf["Global.text_score"] == pytest.approx(0.2)

    # 2. Migrated named Latin (`de`) on PyTorch ROCm picks PP-OCRv6/small (valid Torch weights!),
    #    while explicit `latin` & Cyrillic (`ru`) pick PP-OCRv4/mobile, and all omit unused
    #    Cls.engine_type since Global.use_cls=False.
    de_torch = build_rapidocr_params(ExtractionConfig(ocr_lang="de"), rocm_torch_acc)
    assert de_torch["Det.engine_type"] == EngineType.TORCH
    assert de_torch["Rec.engine_type"] == EngineType.TORCH
    assert de_torch["Rec.ocr_version"] == OCRVersion.PPOCRV6
    assert de_torch["Rec.model_type"] == ModelType.SMALL
    assert "Rec.model_path" not in de_torch
    assert "Cls.engine_type" not in de_torch

    for v4_torch_lang in ("latin", "ru"):
        v4_torch = build_rapidocr_params(ExtractionConfig(ocr_lang=v4_torch_lang), rocm_torch_acc)
        assert v4_torch["Det.engine_type"] == EngineType.TORCH
        assert v4_torch["Rec.engine_type"] == EngineType.TORCH
        assert v4_torch["Rec.ocr_version"] == OCRVersion.PPOCRV4
        assert v4_torch["Rec.model_type"] == ModelType.MOBILE
        assert "Rec.model_path" not in v4_torch
        assert "Cls.engine_type" not in v4_torch

    # 2b. High explicit --dpi scales Global.max_side_len up (capped at 4096).
    assert (
        build_rapidocr_params(ExtractionConfig(dpi=250), _cpu_acc())["Global.max_side_len"] == 2560
    )
    assert (
        build_rapidocr_params(ExtractionConfig(dpi=300), _cpu_acc())["Global.max_side_len"] == 3450
    )
    assert (
        build_rapidocr_params(ExtractionConfig(dpi=600), _cpu_acc())["Global.max_side_len"] == 4096
    )

    # 3. Languages lacking Torch weights (e.g. Greek `el`, Thai `th`, `eslav`) fall back to
    #    ONNXRUNTIME for recognition while keeping Torch for Det/Cls.
    el_torch = build_rapidocr_params(ExtractionConfig(ocr_lang="el"), rocm_torch_acc)
    assert el_torch["Det.engine_type"] == EngineType.TORCH
    assert el_torch["Rec.engine_type"] == EngineType.ONNXRUNTIME

    # 4. Custom `.onnx` language pack on ROCm Torch keeps ONNXRUNTIME for `.onnx` models
    #    instead of crashing torch.load().
    rec_onnx = tmp_path / "custom_rec.onnx"
    det_onnx = tmp_path / "custom_det.onnx"
    rec_onnx.write_bytes(b"fake-rec")
    det_onnx.write_bytes(b"fake-det")
    register_language(LanguagePack(code="onnx_rocm", model_path=rec_onnx, det_model_path=det_onnx))
    try:
        custom_torch = build_rapidocr_params(ExtractionConfig(ocr_lang="onnx_rocm"), rocm_torch_acc)
        assert custom_torch["Rec.engine_type"] == EngineType.ONNXRUNTIME
        assert custom_torch["Det.engine_type"] == EngineType.ONNXRUNTIME
        assert custom_torch["Rec.model_path"] == str(rec_onnx)
        assert custom_torch["Det.model_path"] == str(det_onnx)
    finally:
        unregister_language("onnx_rocm")


def test_opencv_backend_pil_rgb_textdetoutput_rtl_guard_and_rocm_eager_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    from PIL import Image
    from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.models import PageImage

    # 1. Verify _run_page_ocr passes a PIL.Image.Image (not BGR-expecting numpy array)
    #    and survives TextDetOutput (no `.txts` attribute) cleanly.
    seen_inputs: list[Any] = []

    class _FakeDetOnlyOutput:
        boxes = [[[0, 0], [10, 0], [10, 10], [0, 10]]]

    def _fake_ocr(img: Any) -> Any:
        seen_inputs.append(img)
        return _FakeDetOnlyOutput()

    backend = OpenCVBackend()
    monkeypatch.setattr(backend, "_get_ocr", lambda _c, _a, _r: _fake_ocr)
    page = PageImage(1, 0, Image.new("RGB", (200, 100), (255, 0, 0)), 200, 100, "image")
    tokens = backend._run_page_ocr(
        page, ExtractionConfig(), _cpu_acc(), resolve_rapidocr_config("en")
    )
    assert tokens == []
    assert len(seen_inputs) == 1
    assert isinstance(seen_inputs[0], Image.Image)

    # 2. Verify Arabic raises actionable ModuleNotFoundError when python-bidi is missing.
    backend_ar = OpenCVBackend()
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name: None if name == "bidi" else object()
    )
    with pytest.raises(ModuleNotFoundError, match=r"pdf-to-csv-table-extractor\[rtl\]"):
        backend_ar._get_ocr(
            ExtractionConfig(ocr_lang="ar"), _cpu_acc(), resolve_rapidocr_config("ar")
        )
    monkeypatch.undo()

    # 3. Verify ROCm ORT provider patch is active when lazy det/cls/rec sessions are loaded.
    orig_get_ep = ProviderConfig.get_ep_list
    ep_patched_during_load: list[bool] = []

    class _FakeRapidOCR:
        use_det = True
        use_cls = True
        use_rec = True

        def __init__(self, params: dict[str, Any] | None = None) -> None:
            _ = params

        def _load_det_model(self) -> None:
            ep_patched_during_load.append(ProviderConfig.get_ep_list is not orig_get_ep)

        def _load_cls_model(self) -> None:
            ep_patched_during_load.append(ProviderConfig.get_ep_list is not orig_get_ep)

        def _load_rec_model(self) -> None:
            ep_patched_during_load.append(ProviderConfig.get_ep_list is not orig_get_ep)

    monkeypatch.setattr("rapidocr.RapidOCR", _FakeRapidOCR)
    rocm_ort_acc = ResolvedAccelerator(
        requested="rocm",
        resolved_device="rocm",
        gpu_id=0,
        onnx_providers=(MIGRAPHX_EP, CPU_EP),
        onnx_primary_provider=MIGRAPHX_EP,
        torch_device="cpu",
    )
    backend_rocm = OpenCVBackend()
    backend_rocm._get_ocr(
        ExtractionConfig(ocr_lang="en"), rocm_ort_acc, resolve_rapidocr_config("en")
    )
    assert ep_patched_during_load == [True, True, True]
    assert ProviderConfig.get_ep_list is orig_get_ep


def test_table_roi_crop_native_text_routing_and_parallel_extract_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import (
        OpenCVBackend,
        _compute_table_union_crop,
        _page_uses_native_text,
        _resolve_ocr_workers,
    )
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.models import PageImage

    # 1. Union crop triggers for small tables (< 65% area) and skips full-page tables (>= 65%).
    small_grid = DetectedGrid(100, 200, 400, 350, (200, 275, 350), (100, 250, 400))
    crop = _compute_table_union_crop([small_grid], 1000, 1000)
    assert crop == (88, 188, 412, 362)

    big_grid = DetectedGrid(50, 50, 950, 900, (50, 450, 900), (50, 500, 950))
    assert _compute_table_union_crop([big_grid], 1000, 1000) is None

    # 2. Cropped OCR passes cropped image dimensions and offsets coordinates back to full page.
    seen_sizes: list[tuple[int, int]] = []

    def _fake_crop_ocr(img: Image.Image) -> Any:
        seen_sizes.append(img.size)
        return SimpleNamespace(
            txts=("Hello",),
            scores=(0.98,),
            boxes=([[10.0, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]],),
        )

    backend = OpenCVBackend()
    monkeypatch.setattr(backend, "_get_ocr", lambda _c, _a, _r: _fake_crop_ocr)
    page = PageImage(1, 0, Image.new("RGB", (1000, 1000), (255, 255, 255)), 1000, 1000, "image")
    toks = backend._run_page_ocr(
        page, ExtractionConfig(), _cpu_acc(), resolve_rapidocr_config("en"), crop_box=crop
    )
    assert seen_sizes == [(412 - 88, 362 - 188)]
    assert len(toks) == 1
    assert toks[0].text == "Hello"
    assert (toks[0].x1, toks[0].y1) == (88.0 + 10.0, 188.0 + 20.0)

    # 3. _page_uses_native_text respects auto / ocr / native modes.
    native_tok = (OcrToken("Cell", 10, 10, 50, 30, 1.0),)
    p_native = PageImage(
        1, 0, page.image, 1000, 1000, "render", native_tokens=native_tok, has_native_text=True
    )
    p_scan = PageImage(2, 0, page.image, 1000, 1000, "embedded")
    assert _page_uses_native_text(p_native, ExtractionConfig(text_source="auto")) is True
    assert _page_uses_native_text(p_native, ExtractionConfig(text_source="ocr")) is False
    assert _page_uses_native_text(p_scan, ExtractionConfig(text_source="auto")) is False
    assert _page_uses_native_text(p_scan, ExtractionConfig(text_source="native")) is True

    # 4. _resolve_page_workers clamps GPU OCR to 1, scales native-text & CPU OCR cleanly,
    #    and honors explicit worker counts.
    from pdf_table_extractor.backends.opencv_backend import _resolve_page_workers

    cuda_acc = ResolvedAccelerator("cuda", "cuda", 0, (CUDA_EP, CPU_EP), CUDA_EP, "cuda:0")
    assert _resolve_ocr_workers(ExtractionConfig(workers=4), cuda_acc, 4) == 1
    assert _resolve_ocr_workers(ExtractionConfig(workers=2), _cpu_acc(), 3) == 2
    assert _resolve_ocr_workers(ExtractionConfig(workers=1), _cpu_acc(), 5) == 1
    # Pure native-text multi-page PDFs parallelize OpenCV grids on GPU ONLY when GPU layout
    # cannot run (`borderless_tables=False, layout="auto"`); `borderless_tables=True` or
    # `layout="always"` clamps GPU workers to 1 to prevent concurrent GPU LayoutDetector calls.
    assert (
        _resolve_page_workers(
            ExtractionConfig(workers=4, text_source="native", borderless_tables=False),
            cuda_acc,
            8,
            0,
        )
        == 4
    )
    assert (
        _resolve_page_workers(
            ExtractionConfig(workers=4, text_source="native", borderless_tables=True),
            cuda_acc,
            8,
            0,
        )
        == 1
    )
    assert (
        _resolve_page_workers(
            ExtractionConfig(
                workers=4, text_source="native", borderless_tables=False, layout="always"
            ),
            cuda_acc,
            8,
            0,
        )
        == 1
    )
    assert _resolve_page_workers(ExtractionConfig(workers=0), _cpu_acc(), 1, 1) == 1

    # 5. Parallel extract_pages preserves exact page order, reports progress for every page,
    #    and guarantees exclusive worker ownership (no two threads ever share one backend).
    import threading

    pages = [
        PageImage(i, 0, Image.new("RGB", (100, 100), (255, 255, 255)), 100, 100, "image")
        for i in (1, 2, 3, 4, 5, 6)
    ]
    progress_hits: list[tuple[int, int, str]] = []
    active_ids: set[int] = set()
    seen_ids: set[int] = set()
    active_lock = threading.Lock()
    concurrent_collision = False
    wave_barrier = threading.Barrier(3)

    def _fake_extract_meta(
        self: OpenCVBackend, pg: PageImage, cfg: ExtractionConfig, acc: ResolvedAccelerator
    ) -> tuple[list[Any], bool]:
        nonlocal concurrent_collision
        _ = (cfg, acc)
        bid = id(self)
        with active_lock:
            if bid in active_ids:
                concurrent_collision = True
            active_ids.add(bid)
            seen_ids.add(bid)
        try:
            if pg.page_number <= 3:
                wave_barrier.wait(timeout=5.0)
        finally:
            with active_lock:
                active_ids.discard(bid)
        return ([pg.page_number], False)

    monkeypatch.setattr(OpenCVBackend, "extract_with_metadata", _fake_extract_meta)
    par_backend = OpenCVBackend()
    out = par_backend.extract_pages(
        pages,
        ExtractionConfig(workers=3, device="cpu"),
        _cpu_acc(),
        on_progress=lambda cur, tot, lbl: progress_hits.append((cur, tot, lbl)),
        preprocess=True,
        keep_debug_images=True,
    )
    assert concurrent_collision is False
    assert len(seen_ids) == 3
    assert [tbls for tbls, _, _ in out] == [[1], [2], [3], [4], [5], [6]]
    assert all(kept is not None for _, _, kept in out)
    assert len(progress_hits) == 6


def test_hybrid_stamped_pdf_auto_falls_back_to_ocr_and_preserves_mixed_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #1: Stamped/hybrid PDFs with native header text + raster table auto-fallback to OCR."""
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.layout import PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from tests.conftest import render_table_page_image

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult((), (), (), ())
        ),
    )

    # 1. Stamped raster table: page has vector "Page 1 of 1" header text at top, plus a
    #    bordered table rendered purely as raster pixels (0 native tokens inside the grid).
    img = render_table_page_image(
        [
            {
                "y_start": 260,
                "col_widths": [300, 320, 300],
                "rows": [
                    ["Item", "Qty", "Price"],
                    ["Widget", "10", "$25.00"],
                    ["Gadget", "4", "$99.00"],
                ],
            }
        ],
        title="Page 1 of 1",
    )
    stamp_tokens = (
        OcrToken("Page", 120, 70, 190, 105, 1.0),
        OcrToken("1", 200, 70, 220, 105, 1.0),
        OcrToken("of", 230, 70, 260, 105, 1.0),
        OcrToken("1", 270, 70, 290, 105, 1.0),
    )
    stamped_page = PageImage(
        1, 0, img, img.width, img.height, "render", native_tokens=stamp_tokens, has_native_text=True
    )

    backend = OpenCVBackend()
    # Under `text_source="auto"`, unpopulated raster grid triggers RapidOCR fallback!
    tables_auto, used_native_auto = backend.extract_with_metadata(
        stamped_page, ExtractionConfig(device="cpu", text_source="auto"), _cpu_acc()
    )
    assert used_native_auto is False
    assert len(tables_auto) == 1
    assert tables_auto[0].rows[0] == ["Item", "Qty", "Price"]
    assert tables_auto[0].rows[1] == ["Widget", "10", "$25.00"]

    # Under strict `text_source="native"`, OCR is never invoked -> 0 tables, used_native=True.
    tables_native, used_native_strict = backend.extract_with_metadata(
        stamped_page, ExtractionConfig(device="cpu", text_source="native"), _cpu_acc()
    )
    assert used_native_strict is True
    assert tables_native == []

    # 2. Mixed page with BOTH a populated native table AND an unpopulated raster table:
    #    OCR must crop strictly to the raster table ROI and keep native tokens for table 1.
    g_native = DetectedGrid(50, 50, 450, 190, (50, 120, 190), (50, 250, 450))
    g_raster = DetectedGrid(50, 300, 450, 440, (300, 370, 440), (50, 250, 450))
    mixed_native_toks = (
        OcrToken("ColA", 80, 70, 160, 100, 1.0),
        OcrToken("ColB", 280, 70, 360, 100, 1.0),
        OcrToken("Val1", 80, 140, 160, 170, 1.0),
        OcrToken("Val2", 280, 140, 360, 170, 1.0),
    )
    mixed_page = PageImage(
        1,
        0,
        Image.new("RGB", (600, 600), (255, 255, 255)),
        600,
        600,
        "render",
        native_tokens=mixed_native_toks,
        has_native_text=True,
    )
    seen_crops: list[tuple[int, int, int, int] | None] = []
    mixed_backend = OpenCVBackend()
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.detect_bordered_tables",
        lambda _p: [g_native, g_raster],
    )

    def _fake_mixed_ocr(
        _pg: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _lang: object,
        *,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> list[OcrToken]:
        seen_crops.append(crop_box)
        return [
            OcrToken("ScanA", 80, 320, 160, 350, 0.99),
            OcrToken("ScanB", 280, 320, 360, 350, 0.99),
            OcrToken("R1", 80, 390, 160, 420, 0.99),
            OcrToken("R2", 280, 390, 360, 420, 0.99),
        ]

    monkeypatch.setattr(mixed_backend, "_run_page_ocr", _fake_mixed_ocr)
    mixed_tables, mixed_used_native = mixed_backend.extract_with_metadata(
        mixed_page,
        ExtractionConfig(device="cpu", borderless_tables=False, text_source="auto"),
        _cpu_acc(),
    )
    assert mixed_used_native is False
    assert seen_crops == [(38, 288, 462, 452)]
    assert len(mixed_tables) == 2
    assert mixed_tables[0].rows == [["ColA", "ColB"], ["Val1", "Val2"]]
    assert mixed_tables[1].rows == [["ScanA", "ScanB"], ["R1", "R2"]]


def test_cold_cache_parallel_ocr_init_is_serialized_and_pool_reuses_warm_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #2 & P1 #6: Serialize RapidOCR init/downloads, skip lang resolution on native,
    and reuse warm worker pool across varying worker counts.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.models import PageImage

    # 1. Cold-cache parallel RapidOCR initialization across 4 fresh backends must serialize
    #    inside _RAPIDOCR_INIT_LOCK so DownloadFile.run() is never raced.
    counter_lock = threading.Lock()
    active_inits = 0
    max_concurrent_inits = 0
    eager_loads = 0
    init_start_barrier = threading.Barrier(4)
    init_entered = threading.Event()
    init_release = threading.Event()

    class _SlowDownloadFakeRapidOCR:
        use_det = True
        use_cls = False
        use_rec = True

        def __init__(self, params: dict[str, Any] | None = None) -> None:
            _ = params

        def _load_det_model(self) -> None:
            nonlocal active_inits, max_concurrent_inits, eager_loads
            assert ob._RAPIDOCR_INIT_LOCK.locked()
            with counter_lock:
                active_inits += 1
                max_concurrent_inits = max(max_concurrent_inits, active_inits)
                eager_loads += 1
                first_hit = eager_loads == 1
            if first_hit:
                init_entered.set()
                assert init_release.wait(timeout=5.0)
            with counter_lock:
                active_inits -= 1

        def _load_rec_model(self) -> None:
            nonlocal active_inits, max_concurrent_inits, eager_loads
            assert ob._RAPIDOCR_INIT_LOCK.locked()
            with counter_lock:
                active_inits += 1
                max_concurrent_inits = max(max_concurrent_inits, active_inits)
                eager_loads += 1
            with counter_lock:
                active_inits -= 1

    monkeypatch.setattr("rapidocr.RapidOCR", _SlowDownloadFakeRapidOCR)
    resolved_en = resolve_rapidocr_config("en")
    backends = [OpenCVBackend() for _ in range(4)]

    def _run_get_ocr(b: OpenCVBackend) -> Any:
        init_start_barrier.wait(timeout=5.0)
        return b._get_ocr(ExtractionConfig(device="cpu"), _cpu_acc(), resolved_en)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_get_ocr, b) for b in backends]
        try:
            assert init_entered.wait(timeout=5.0)
            assert not ob._RAPIDOCR_INIT_LOCK.acquire(blocking=False)
            assert active_inits == 1
        finally:
            init_release.set()
        for f in futs:
            f.result()
    assert max_concurrent_inits == 1
    assert eager_loads == 8  # 4 workers x (det + rec)

    # 2. Worker pool reuses warm sessions when batch sizes vary (4 -> 2 -> 4) without thrashing.
    pool_owner = OpenCVBackend()
    w4_first = pool_owner._checkout_worker_backends(4)
    first_ids = {id(w) for w in w4_first}
    pool_owner._return_worker_backends(w4_first)

    w2 = pool_owner._checkout_worker_backends(2)
    assert len(w2) == 2
    assert {id(w) for w in w2}.issubset(first_ids)
    pool_owner._return_worker_backends(w2)

    w4_second = pool_owner._checkout_worker_backends(4)
    assert {id(w) for w in w4_second} == first_ids
    pool_owner._return_worker_backends(w4_second)

    # 3. Pure native-text pages NEVER call resolve_rapidocr_config().
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.resolve_rapidocr_config",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not resolve RapidOCR")),
    )
    g = DetectedGrid(20, 20, 220, 120, (20, 70, 120), (20, 120, 220))
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.detect_bordered_tables",
        lambda _p: [g],
    )
    toks = (
        OcrToken("H1", 40, 35, 90, 55, 1.0),
        OcrToken("H2", 140, 35, 190, 55, 1.0),
        OcrToken("V1", 40, 85, 90, 105, 1.0),
        OcrToken("V2", 140, 85, 190, 105, 1.0),
    )
    native_pg = PageImage(
        1,
        0,
        Image.new("RGB", (300, 200), (255, 255, 255)),
        300,
        200,
        "render",
        native_tokens=toks,
        has_native_text=True,
    )
    native_backend = OpenCVBackend()
    tbls, used_nat = native_backend.extract_with_metadata(
        native_pg,
        ExtractionConfig(device="cpu", borderless_tables=False, text_source="auto"),
        _cpu_acc(),
    )
    assert used_nat is True
    assert len(tbls) == 1
    assert tbls[0].rows == [["H1", "H2"], ["V1", "V2"]]

    # 4. Round 3 P2 #5: Worker pool retention is capped at _MAX_CACHED_WORKERS, direct shared
    #    _run_page_ocr calls serialize via self._lock, and instance monkeypatches are honored.
    from types import SimpleNamespace

    from pdf_table_extractor.backends.opencv_backend import _MAX_CACHED_WORKERS

    burst_owner = OpenCVBackend()
    burst_workers = burst_owner._checkout_worker_backends(_MAX_CACHED_WORKERS + 4)
    assert len(burst_workers) == _MAX_CACHED_WORKERS + 4
    burst_owner._return_worker_backends(burst_workers)
    assert len(burst_owner._pool_idle) == _MAX_CACHED_WORKERS

    ocr_active = 0
    ocr_max_active = 0
    ocr_calls = 0
    ocr_counter_lock = threading.Lock()
    ocr_start_barrier = threading.Barrier(4)
    ocr_entered = threading.Event()
    ocr_release = threading.Event()

    def _serial_fake_ocr(_img: Any) -> Any:
        nonlocal ocr_active, ocr_max_active, ocr_calls
        with ocr_counter_lock:
            ocr_active += 1
            ocr_max_active = max(ocr_max_active, ocr_active)
            ocr_calls += 1
            first_hit = ocr_calls == 1
        if first_hit:
            ocr_entered.set()
            assert ocr_release.wait(timeout=5.0)
        with ocr_counter_lock:
            ocr_active -= 1
        return SimpleNamespace(txts=(), scores=(), boxes=())

    shared_direct = OpenCVBackend()
    monkeypatch.setattr(shared_direct, "_get_ocr", lambda _c, _a, _r: _serial_fake_ocr)

    def _run_direct_ocr() -> Any:
        ocr_start_barrier.wait(timeout=5.0)
        return shared_direct._run_page_ocr(native_pg, ExtractionConfig(), _cpu_acc(), resolved_en)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_direct_ocr) for _ in range(4)]
        try:
            assert ocr_entered.wait(timeout=5.0)
            assert not shared_direct._lock.acquire(blocking=False)
            assert ocr_active == 1
        finally:
            ocr_release.set()
        for f in futs:
            f.result()
    assert ocr_max_active == 1

    inst_patched = OpenCVBackend()
    inst_calls: list[int] = []

    def _inst_extract(
        pg: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        **_kwargs: Any,
    ) -> tuple[list[Any], bool]:
        inst_calls.append(pg.page_number)
        return [], True

    monkeypatch.setattr(inst_patched, "extract_with_metadata", _inst_extract)
    inst_patched.extract_pages([native_pg], ExtractionConfig(workers=1), _cpu_acc())
    assert inst_calls == [1]


def _build_stamped_scanned_pdf(scan_img: Any, stamp_text: str, dst_path: Path) -> Path:
    """Create a real 1-page hybrid PDF: embedded JPEG scan image + vector PDF text stamp."""
    import io

    jpg_buf = io.BytesIO()
    scan_img.convert("RGB").save(jpg_buf, format="JPEG", quality=92)
    jpg_bytes = jpg_buf.getvalue()
    img_w, img_h = scan_img.size
    page_w, page_h = 612.0, 792.0
    content = (
        f"q {page_w:.1f} 0 0 {page_h:.1f} 0 0 cm /Im0 Do Q\n"
        f"BT /F1 12 Tf 40 {page_h - 32:.1f} Td ({stamp_text}) Tj ET\n"
    ).encode("ascii")

    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.0f} {page_h:.0f}] "
            "/Resources << /Font << /F1 4 0 R >> /XObject << /Im0 5 0 R >> >> "
            "/Contents 6 0 R >>"
        ).encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            f"<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
            f"/Length {len(jpg_bytes)} >>\nstream\n"
        ).encode("ascii")
        + jpg_bytes
        + b"\nendstream",
        f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    dst_path.write_bytes(bytes(out))
    return dst_path


def test_tilted_stamped_hybrid_pdf_auto_deskews_and_extracts(tmp_path: Path) -> None:
    """Round 3 P1 #1: Tilted 3.5-deg raster scan with straight vector stamp extracts under auto."""
    from pdf_table_extractor import extract_tables
    from pdf_table_extractor.pdf_loader import load_pdf_pages
    from tests.conftest import render_table_page_image

    tilted_img = render_table_page_image(
        [
            {
                "y_start": 320,
                "col_widths": [300, 480, 280],
                "rows": [
                    ["Item", "Category", "Price"],
                    ["Keyboard", "Hardware", "$89.00"],
                    ["Monitor", "Display", "$299.00"],
                ],
            }
        ],
        skew_degrees=3.5,
    )
    stamped_pdf = _build_stamped_scanned_pdf(
        tilted_img, "Page 1 of 1", tmp_path / "tilted_stamp.pdf"
    )

    pages, _, _ = load_pdf_pages(stamped_pdf, mode="render", dpi=200)
    assert len(pages) == 1
    assert pages[0].has_native_text is True
    assert pages[0].has_raster_scan is True

    res = extract_tables(
        stamped_pdf,
        ExtractionConfig(device="cpu", text_source="auto", deskew=True),
    )
    assert (res.native_text_pages, res.ocr_pages) == (0, 1)
    assert len(res.groups) == 1
    g = res.groups[0]
    assert g.schema.headers == ("Item", "Category", "Price")
    assert g.rows == [
        ["Keyboard", "Hardware", "$89.00"],
        ["Monitor", "Display", "$299.00"],
    ]


def test_streaming_iterator_total_pages_none_and_crop_before_rgb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2, F6 & F13: Iterator with total_pages=None parallelizes on CPU, GPU clamps auto/ocr,
    and _run_page_ocr crops before converting to RGB.
    """
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend, _resolve_page_workers
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.models import ExtractedTable, PageImage

    cuda_acc = ResolvedAccelerator("cuda", "cuda", 0, (CUDA_EP, CPU_EP), CUDA_EP, "cuda:0")
    assert (
        _resolve_page_workers(
            ExtractionConfig(workers=4, text_source="auto"),
            cuda_acc,
            8,
            0,
            may_fallback_ocr=True,
        )
        == 1
    )
    assert (
        _resolve_page_workers(ExtractionConfig(workers=4, text_source="ocr"), cuda_acc, 8, 0) == 1
    )
    assert _resolve_page_workers(ExtractionConfig(workers=4), _cpu_acc(), None, 4) == 4

    # Iterator with total_pages=None MUST use workers > 1 on CPU (not forced to 1).
    class _RecordingSubclassBackend(OpenCVBackend):
        def extract_with_metadata(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: object = None,
            is_rtl: bool | None = None,
            auto_state: object = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            return [
                ExtractedTable(
                    page_number=page.page_number,
                    table_index_on_page=1,
                    rows=[["V"], [f"{type(self).__name__}:{page.page_number}"]],
                )
            ], True

    backend = _RecordingSubclassBackend()
    checked_out_counts: list[int] = []
    real_checkout = backend._checkout_worker_backends

    def _spy_checkout(n: int) -> list[OpenCVBackend]:
        checked_out_counts.append(n)
        return real_checkout(n)

    monkeypatch.setattr(backend, "_checkout_worker_backends", _spy_checkout)

    def _page_gen() -> Any:
        for i in range(1, 5):
            yield PageImage(i, 0, Image.new("RGB", (100, 100), (255, 255, 255)), 100, 100, "image")

    streamed = backend.extract_pages_streaming(
        _page_gen(),
        ExtractionConfig(device="cpu", workers=3, text_source="native"),
        _cpu_acc(),
        total_pages=None,
    )
    assert checked_out_counts == [3]
    assert [tbls[0].rows[1][0] for _, _, tbls, _, _ in streamed] == [
        "_RecordingSubclassBackend:1",
        "_RecordingSubclassBackend:2",
        "_RecordingSubclassBackend:3",
        "_RecordingSubclassBackend:4",
    ]

    # _run_page_ocr crops before converting non-RGB images and skips convert when already RGB.
    convert_sizes: list[tuple[int, int]] = []
    grayscale = Image.new("L", (400, 400), 255)
    real_convert = grayscale.convert

    def _spy_convert(*args: Any, **kwargs: Any) -> Image.Image:
        convert_sizes.append(grayscale.size)
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(grayscale, "convert", _spy_convert)
    ocr_backend = OpenCVBackend()
    monkeypatch.setattr(
        ocr_backend,
        "_get_ocr",
        lambda _c, _a, _r: lambda _img: SimpleNamespace(txts=(), scores=(), boxes=()),
    )
    l_page = PageImage(1, 0, grayscale, 400, 400, "image")
    ocr_backend._run_page_ocr(
        l_page,
        ExtractionConfig(),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        crop_box=(50, 50, 150, 150),
    )
    # Full-page convert was NOT called on the 400x400 image before cropping!
    assert convert_sizes == []


def test_cgroup_aware_cpu_detection_and_ort_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pdf_table_extractor.backends import opencv_backend as ob

    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    cg_v1_root = tmp_path / "cgroup_v1_cpu"
    cg_v1_root.mkdir()
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/\n", encoding="utf-8")

    # 1. Root cgroup v2 finite quota ("200000 100000" -> 2 CPUs, "150000 100000" -> 1 CPU floor)
    v2 = cg_root / "cpu.max"
    v2.write_text("200000 100000\n", encoding="utf-8")
    assert (
        ob._read_cgroup_cpu_limit(
            cgroup_v2_root=cg_root,
            cgroup_v1_cpu_root=cg_v1_root,
            proc_cgroup_path=proc_cg,
        )
        == 2
    )
    v2.write_text("150000 100000\n", encoding="utf-8")
    assert (
        ob._read_cgroup_cpu_limit(
            cgroup_v2_root=cg_root,
            cgroup_v1_cpu_root=cg_v1_root,
            proc_cgroup_path=proc_cg,
        )
        == 1
    )

    # 1b. Nested cgroup v2 (host cgroupns / systemd slice) picks tightest quota across ancestors
    v2.write_text("max 100000\n", encoding="utf-8")
    slice_dir = cg_root / "system.slice"
    unit_dir = slice_dir / "app.service"
    unit_dir.mkdir(parents=True)
    (slice_dir / "cpu.max").write_text("400000 100000\n", encoding="utf-8")
    (unit_dir / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    proc_cg.write_text("0::/system.slice/app.service\n", encoding="utf-8")
    assert (
        ob._read_cgroup_cpu_limit(
            cgroup_v2_root=cg_root,
            cgroup_v1_cpu_root=cg_v1_root,
            proc_cgroup_path=proc_cg,
        )
        == 2
    )
    # Tighter ancestor quota wins over unlimited leaf
    (unit_dir / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert (
        ob._read_cgroup_cpu_limit(
            cgroup_v2_root=cg_root,
            cgroup_v1_cpu_root=cg_v1_root,
            proc_cgroup_path=proc_cg,
        )
        == 4
    )

    # 2. cgroup v2 "max" falls through to cgroup v1 (including nested cpu,cpuacct subgroup path)
    (slice_dir / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    (cg_v1_root / "cpu.cfs_quota_us").write_text("-1\n", encoding="utf-8")
    (cg_v1_root / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    v1_leaf = cg_v1_root / "docker" / "ctr123"
    v1_leaf.mkdir(parents=True)
    (v1_leaf / "cpu.cfs_quota_us").write_text("300000\n", encoding="utf-8")
    (v1_leaf / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    proc_cg.write_text(
        "0::/system.slice/app.service\n4:cpu,cpuacct:/docker/ctr123\n", encoding="utf-8"
    )
    assert (
        ob._read_cgroup_cpu_limit(
            cgroup_v2_root=cg_root,
            cgroup_v1_cpu_root=cg_v1_root,
            proc_cgroup_path=proc_cg,
        )
        == 3
    )
    (v1_leaf / "cpu.cfs_quota_us").write_text("-1\n", encoding="utf-8")
    assert (
        ob._read_cgroup_cpu_limit(
            cgroup_v2_root=cg_root,
            cgroup_v1_cpu_root=cg_v1_root,
            proc_cgroup_path=proc_cg,
        )
        is None
    )

    # 3. _detect_available_cpus takes the tightest limit across host, affinity, and cgroup
    monkeypatch.setattr(ob.os, "cpu_count", lambda: 24)
    if hasattr(ob.os, "sched_getaffinity"):
        monkeypatch.setattr(ob.os, "sched_getaffinity", lambda _pid: set(range(8)))
    monkeypatch.setattr(ob, "_read_cgroup_cpu_limit", lambda: 2)
    assert ob._detect_available_cpus() == 2
    assert ob._compute_ort_intra_threads(1) == 2
    assert ob._compute_ort_intra_threads(2) == 1
    assert ob._resolve_page_workers(ExtractionConfig(workers=0), _cpu_acc(), 8, 8) == 1

    # 4. 1-vCPU container pins ORT to 1 thread instead of oversubscribing host cores
    monkeypatch.setattr(ob, "_read_cgroup_cpu_limit", lambda: 1)
    assert ob._detect_available_cpus() == 1
    assert ob._compute_ort_intra_threads(1) == 1

    # 5. Unconstrained multi-core desktop preserves half-core SMT cap (max 12)
    monkeypatch.setattr(ob, "_read_cgroup_cpu_limit", lambda: None)
    if hasattr(ob.os, "sched_getaffinity"):
        monkeypatch.setattr(ob.os, "sched_getaffinity", lambda _pid: set(range(24)))
    assert ob._detect_available_cpus() == 24
    assert ob._compute_ort_intra_threads(1) == 12

    # 6. _compute_ort_intra_threads is strictly monotonically non-decreasing across CPU counts
    for workers in (1, 2, 3, 4):
        prev = 0
        for cpus in range(1, 33):
            monkeypatch.setattr(ob, "_detect_available_cpus", lambda c=cpus: c)
            cur = ob._compute_ort_intra_threads(workers)
            assert cur >= prev, f"non-monotonic for workers={workers}, cpus={cpus}: {cur} < {prev}"
            assert cur >= 1
            prev = cur


def test_ocr_cache_key_and_worker_pool_thread_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rapidocr import LangRec
    from rapidocr.utils.typings import ModelType, OCRVersion

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.languages import ResolvedRapidOCRLanguage

    created: list[dict[str, Any]] = []

    def _fake_rapidocr(*, params: dict[str, Any]) -> Any:
        created.append(params)
        return object()

    monkeypatch.setattr("rapidocr.RapidOCR", _fake_rapidocr)
    monkeypatch.setattr(ob, "_eager_load_rapidocr_sessions", lambda _ocr: None)

    backend = ob.OpenCVBackend(ort_intra_threads=2)
    cfg = ExtractionConfig(device="cpu", ocr_lang="en")
    res_a = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        ocr_version=OCRVersion.PPOCRV5,
        model_type=ModelType.MOBILE,
        model_root_dir=tmp_path / "dir_a",
    )
    res_b = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        ocr_version=OCRVersion.PPOCRV5,
        model_type=ModelType.MOBILE,
        model_root_dir=tmp_path / "dir_b",
    )
    res_c = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        ocr_version=OCRVersion.PPOCRV6,
        model_type=ModelType.SMALL,
        model_root_dir=tmp_path / "dir_b",
    )
    o1 = backend._get_ocr(cfg, _cpu_acc(), res_a)
    o2 = backend._get_ocr(cfg, _cpu_acc(), res_b)
    o3 = backend._get_ocr(cfg, _cpu_acc(), res_c)
    assert o1 is not o2 and o2 is not o3 and len(created) == 3

    # Explicit ort_intra_threads is preserved across checked-out pool workers.
    explicit_workers = backend._checkout_worker_backends(3)
    assert [w._ort_intra_threads for w in explicit_workers] == [2, 2, 2]
    backend._return_worker_backends(explicit_workers)

    # Auto pool lowers worker threads when a later batch grows (prevents oversubscription),
    # and does NOT leave cold workers stuck at a lower count when a smaller OCR batch follows.
    monkeypatch.setattr(ob, "_detect_available_cpus", lambda: 12)
    auto_backend = ob.OpenCVBackend()
    small_batch = auto_backend._checkout_worker_backends(2)
    assert [w._ort_intra_threads for w in small_batch] == [4, 4]
    auto_backend._return_worker_backends(small_batch)
    large_batch = auto_backend._checkout_worker_backends(8)
    assert all(w._ort_intra_threads == 1 for w in large_batch)
    auto_backend._return_worker_backends(large_batch)
    # All 8 workers never loaded an OCR session (_ocr is None), so a subsequent 2-worker OCR
    # batch must restore target_threads=4 instead of staying stuck at 1 thread!
    recovered_batch = auto_backend._checkout_worker_backends(2)
    assert [w._ort_intra_threads for w in recovered_batch] == [4, 4]
    auto_backend._return_worker_backends(recovered_batch)


def test_adaptive_det_scale_downscales_normal_pages_and_protects_dense_or_small_text() -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid
    from tests.conftest import _load_font

    # 1. Dense bordered grids: >=10 cols, narrow columns (<110px), or short rows (<26px).
    normal_grid = DetectedGrid(
        100, 200, 1900, 900, (200, 260, 320, 380, 440), (100, 460, 820, 1180, 1540, 1900)
    )
    assert ob._is_dense_bordered_grid([normal_grid]) is False

    wide_cols = tuple(100 + i * 160 for i in range(11))  # 10 cols
    wide_grid = DetectedGrid(100, 200, 1700, 400, (200, 300, 400), wide_cols)
    assert ob._is_dense_bordered_grid([wide_grid]) is True

    narrow_grid = DetectedGrid(100, 200, 500, 400, (200, 300, 400), (100, 180, 340, 500))
    assert ob._is_dense_bordered_grid([narrow_grid]) is True

    short_row_grid = DetectedGrid(100, 200, 1000, 260, (200, 220, 240, 260), (100, 400, 700, 1000))
    assert ob._is_dense_bordered_grid([short_row_grid]) is True

    # 2. Glyph height estimator distinguishes normal ~26px text, small ~12px text, and blank pages.
    normal_img = Image.new("L", (1200, 600), 255)
    ndraw = ImageDraw.Draw(normal_img)
    big_font = _load_font(34)
    for r in range(5):
        ndraw.text(
            (80, 60 + r * 80), "INV-2026-00412 ACME CORP TOTAL $4,250.00", fill=20, font=big_font
        )
    normal_gh = ob._estimate_glyph_height_px(np.asarray(normal_img), [])
    assert normal_gh >= 22.0

    tiny_img = Image.new("L", (1200, 600), 255)
    tdraw = ImageDraw.Draw(tiny_img)
    tiny_font = _load_font(15)
    for r in range(6):
        tdraw.text((80, 60 + r * 40), "ALABAMA 1234 5678 9012 3456 7890", fill=20, font=tiny_font)
    tiny_gh = ob._estimate_glyph_height_px(np.asarray(tiny_img), [])
    assert tiny_gh < 18.0

    blank_gh = ob._estimate_glyph_height_px(np.full((600, 600), 255, dtype=np.uint8), [])
    assert blank_gh < 18.0

    # 3. Scale picker snaps normal 250-DPI pages to fixed GPU-friendly buckets (keeping short>=736),
    #    uses a finer bucket on compact multi-row tables, and returns 1.0 on dense/tiny/cropped.
    scale_norm = ob._pick_adaptive_det_scale(2125, 2750, 2560, glyph_h=26.0, is_dense_grid=False)
    assert round(2750 * scale_norm) == 1600
    assert round(2125 * scale_norm) >= 736

    scale_compact = ob._pick_adaptive_det_scale(
        2750, 2125, 2560, glyph_h=26.0, is_dense_grid=False, is_compact_grid=True
    )
    scale_compact_jitter = ob._pick_adaptive_det_scale(
        2750, 2125, 2560, glyph_h=27.0, is_dense_grid=False, is_compact_grid=True
    )
    assert round(2750 * scale_compact) == 1920
    # Slight page-to-page glyph height jitter snaps to the exact same bucket (zero GPU JIT churn).
    assert scale_compact == scale_compact_jitter

    assert ob._pick_adaptive_det_scale(2750, 2125, 2560, glyph_h=24.0, is_dense_grid=True) == 1.0
    assert ob._pick_adaptive_det_scale(2125, 2750, 2560, glyph_h=15.0, is_dense_grid=False) == 1.0
    # Wide cropped table ROI (short side 454 <= 736) must NEVER downscale before DBNet!
    assert ob._pick_adaptive_det_scale(1336, 454, 2560, glyph_h=26.0, is_dense_grid=False) == 1.0


def test_selective_rec_skips_prose_boxes_restores_use_rec_and_handles_zero_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Sequence
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image, ImageDraw

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.cv_tables import DetectedGrid
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.models import PageImage
    from tests.conftest import _load_font

    # Build a 2125x2750 page with large text (prose + table cells) so Adaptive Det downscales.
    page_img = Image.new("RGB", (2125, 2750), (255, 255, 255))
    draw = ImageDraw.Draw(page_img)
    font = _load_font(36)
    for idx in range(6):
        draw.text(
            (150, 120 + idx * 70),
            f"Header paragraph line {idx} with normal text.",
            fill=(25, 25, 25),
            font=font,
        )
    for ry, rtxt in (
        (950, "Item Description   Price Total"),
        (1150, "Widget Standard    $42.00 USD"),
    ):
        draw.text((200, ry), rtxt, fill=(25, 25, 25), font=font)
    page = PageImage(1, 0, page_img, 2125, 2750, "image")

    grid = DetectedGrid(
        x1=150,
        y1=900,
        x2=1950,
        y2=1300,
        row_bounds=(900, 1100, 1300),
        col_bounds=(150, 1050, 1950),
    )

    class _FakeSelectiveRapidOCR:
        def __init__(
            self,
            det_boxes_full: Sequence[tuple[float, float, float, float]],
            rec_map: dict[int, tuple[str, float]],
        ) -> None:
            self.use_rec = True
            self.det_calls: list[tuple[tuple[int, int], bool | None, bool | None, bool | None]] = []
            self.cropped_shapes: list[tuple[int, int]] = []
            self.cropped_boxes: list[np.ndarray] = []
            self.rec_calls: int = 0
            self._det_boxes_full = det_boxes_full
            self._rec_map = rec_map

        def __call__(
            self,
            img: Image.Image,
            *,
            use_det: bool | None = None,
            use_cls: bool | None = None,
            use_rec: bool | None = None,
        ) -> Any:
            if use_rec is not None:
                self.use_rec = use_rec
            self.det_calls.append((img.size, use_det, use_cls, use_rec))
            sx = img.width / 2125.0
            sy = img.height / 2750.0
            scaled = [
                [
                    [x1 * sx, y1 * sy],
                    [x2 * sx, y1 * sy],
                    [x2 * sx, y2 * sy],
                    [x1 * sx, y2 * sy],
                ]
                for x1, y1, x2, y2 in self._det_boxes_full
            ]
            return SimpleNamespace(boxes=np.array(scaled, dtype=np.float32))

        def crop_text_regions(self, bgr: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
            self.cropped_shapes.append((bgr.shape[1], bgr.shape[0]))
            self.cropped_boxes.append(boxes.copy())
            return [bgr[0:10, 0:10] for _ in range(len(boxes))]

        def recognize_txt(self, crops: list[np.ndarray]) -> Any:
            self.rec_calls += 1
            txts = tuple(self._rec_map[i][0] for i in range(len(crops)))
            scores = tuple(self._rec_map[i][1] for i in range(len(crops)))
            return SimpleNamespace(txts=txts, scores=scores)

    # Case A: 2 prose boxes outside grid + 3 table boxes inside grid (1 below min_confidence).
    fake_a = _FakeSelectiveRapidOCR(
        det_boxes_full=[
            (180, 140, 900, 185),  # prose outside grid -> must be skipped by Rec!
            (180, 220, 950, 265),  # prose outside grid -> must be skipped by Rec!
            (200, 950, 420, 1000),  # inside grid (row 0, col 0)
            (1100, 950, 1320, 1000),  # inside grid (row 0, col 1)
            (200, 1150, 420, 1200),  # inside grid (low confidence -> filtered)
        ],
        rec_map={0: ("Item", 0.98), 1: ("Price", 0.96), 2: ("Noise", 0.12)},
    )
    backend_a = OpenCVBackend()
    monkeypatch.setattr(backend_a, "_get_ocr", lambda _c, _a, _r: fake_a)
    toks_a, used_native_a = backend_a._get_page_tokens(
        page,
        ExtractionConfig(
            device="cpu", text_source="ocr", min_confidence=40, borderless_tables=True
        ),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        [grid],
    )
    assert used_native_a is False
    # Det ran on downscaled image with use_rec=False, and use_rec was restored to True.
    assert len(fake_a.det_calls) == 1
    det_size, u_det, u_cls, u_rec = fake_a.det_calls[0]
    assert (u_det, u_cls, u_rec) == (True, False, False)
    assert det_size[1] < 2750
    assert fake_a.use_rec is True
    # Crops came from FULL-RES original image and ONLY included the 3 table boxes (0 prose boxes)!
    assert fake_a.cropped_shapes == [(2125, 2750)]
    assert len(fake_a.cropped_boxes[0]) == 3
    assert fake_a.rec_calls == 1
    # Low-confidence box was filtered out; kept coordinates match full-res positions.
    assert [t.text for t in toks_a] == ["Item", "Price"]
    assert toks_a[0].x1 == pytest.approx(200.0, abs=3.0)
    assert toks_a[0].y1 == pytest.approx(950.0, abs=3.0)

    # Case B: Prose-only page (no bordered or borderless tables) skips Rec completely (0 calls)!
    fake_b = _FakeSelectiveRapidOCR(
        det_boxes_full=[
            (150, 200, 1800, 240),
            (150, 290, 1750, 330),
            (150, 380, 1820, 420),
            (150, 470, 1700, 510),
        ],
        rec_map={},
    )
    backend_b = OpenCVBackend()
    monkeypatch.setattr(backend_b, "_get_ocr", lambda _c, _a, _r: fake_b)
    toks_b, _ = backend_b._get_page_tokens(
        page,
        ExtractionConfig(device="cpu", text_source="ocr", borderless_tables=True),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        [],
    )
    assert toks_b == []
    assert fake_b.rec_calls == 0
    assert fake_b.use_rec is True

    # Case C: Borderless table (3x3) + prose header -> Rec runs ONLY on the 9 table cells!
    borderless_boxes = [
        (150, 120, 1600, 160),  # prose header outside borderless table -> skipped!
        # Row 1
        (150, 600, 360, 640),
        (700, 600, 960, 640),
        (1350, 600, 1550, 640),
        # Row 2
        (150, 680, 360, 720),
        (700, 680, 960, 720),
        (1350, 680, 1550, 720),
        # Row 3
        (150, 760, 360, 800),
        (700, 760, 960, 800),
        (1350, 760, 1550, 800),
    ]
    fake_c = _FakeSelectiveRapidOCR(
        det_boxes_full=borderless_boxes,
        rec_map={i: (f"C{i}", 0.95) for i in range(9)},
    )
    backend_c = OpenCVBackend()
    monkeypatch.setattr(backend_c, "_get_ocr", lambda _c, _a, _r: fake_c)
    toks_c, _ = backend_c._get_page_tokens(
        page,
        ExtractionConfig(device="cpu", text_source="ocr", borderless_tables=True),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        [],
    )
    assert fake_c.rec_calls == 1
    assert len(fake_c.cropped_boxes[0]) == 9
    assert len(toks_c) == 9


def test_round2_opencv_backend_flanked_native_degenerate_box_mixed_font_nan_and_class_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 2 review regressions: High #1, Medium #3, #4, #5, and Low #2."""
    from collections.abc import Sequence
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image, ImageDraw

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from tests.conftest import _load_font

    # 1. High #1: Flanked native table between two raster tables must NOT be wiped out.
    g_raster_top = DetectedGrid(50, 50, 450, 170, (50, 110, 170), (50, 250, 450))
    g_native_mid = DetectedGrid(50, 230, 450, 350, (230, 290, 350), (50, 250, 450))
    g_raster_bot = DetectedGrid(50, 410, 450, 530, (410, 470, 530), (50, 250, 450))

    native_mid_toks = (
        OcrToken("MidA", 80, 250, 160, 275, 1.0),
        OcrToken("MidB", 280, 250, 360, 275, 1.0),
        OcrToken("MV1", 80, 310, 160, 335, 1.0),
        OcrToken("MV2", 280, 310, 360, 335, 1.0),
    )
    flanked_page = PageImage(
        1,
        0,
        Image.new("RGB", (600, 600), (255, 255, 255)),
        600,
        600,
        "render",
        native_tokens=native_mid_toks,
        has_native_text=True,
    )

    class _FakeSelectiveOCR:
        def __init__(
            self,
            boxes: Sequence[tuple[float, float, float, float]],
            recs: Sequence[tuple[str, float]],
        ) -> None:
            self.use_rec = True
            self.cropped_counts: list[int] = []
            self._boxes = boxes
            self._recs = recs

        def __call__(
            self,
            _img: Image.Image,
            *,
            use_det: bool | None = None,
            use_cls: bool | None = None,
            use_rec: bool | None = None,
        ) -> Any:
            _ = (use_det, use_cls)
            if use_rec is not None:
                self.use_rec = use_rec
            arr = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in self._boxes]
            return SimpleNamespace(boxes=np.array(arr, dtype=np.float32))

        def crop_text_regions(self, bgr: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
            self.cropped_counts.append(len(boxes))
            return [bgr[0:10, 0:10] for _ in range(len(boxes))]

        def recognize_txt(self, crops: list[np.ndarray]) -> Any:
            return SimpleNamespace(
                txts=tuple(self._recs[i][0] for i in range(len(crops))),
                scores=tuple(self._recs[i][1] for i in range(len(crops))),
            )

    # crop_box for [g_raster_top, g_raster_bot] is (38, 38, 462, 542); offsets are (38, 38).
    fake_flanked = _FakeSelectiveOCR(
        boxes=[
            (42, 32, 122, 57),  # top raster r0c0 -> full (80, 70)
            (242, 32, 322, 57),  # top raster r0c1 -> full (280, 70)
            (42, 92, 122, 117),  # top raster r1c0 -> full (80, 130)
            (242, 92, 322, 117),  # top raster r1c1 -> full (280, 130)
            (42, 212, 122, 237),  # middle native region -> discarded by Selective Rec!
            (42, 392, 122, 417),  # bot raster r0c0 -> full (80, 430)
            (242, 392, 322, 417),  # bot raster r0c1 -> full (280, 430)
            (42, 452, 122, 477),  # bot raster r1c0 -> full (80, 490)
            (242, 452, 322, 477),  # bot raster r1c1 -> full (280, 490)
        ],
        recs=[
            ("TopA", 0.99),
            ("TopB", 0.99),
            ("TV1", 0.99),
            ("TV2", 0.99),
            ("BotA", 0.99),
            ("BotB", 0.99),
            ("BV1", 0.99),
            ("BV2", 0.99),
        ],
    )
    backend_flanked = ob.OpenCVBackend()
    monkeypatch.setattr(
        backend_flanked,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult((), (), (), ())
        ),
    )
    monkeypatch.setattr(backend_flanked, "_get_ocr", lambda _c, _a, _r: fake_flanked)
    monkeypatch.setattr(
        ob, "detect_bordered_tables", lambda _p: [g_raster_top, g_native_mid, g_raster_bot]
    )
    flanked_tables, flanked_native = backend_flanked.extract_with_metadata(
        flanked_page,
        ExtractionConfig(device="cpu", borderless_tables=False, text_source="auto"),
        _cpu_acc(),
    )
    assert flanked_native is False
    assert len(flanked_tables) == 3
    assert flanked_tables[0].rows == [["TopA", "TopB"], ["TV1", "TV2"]]
    assert flanked_tables[1].rows == [["MidA", "MidB"], ["MV1", "MV2"]]
    assert flanked_tables[2].rows == [["BotA", "BotB"], ["BV1", "BV2"]]

    # 2. Medium #3 & #5: Degenerate <2px boxes are skipped before crop_text_regions, and NaN
    #    confidence scores are filtered out cleanly.
    small_grid = DetectedGrid(50, 50, 550, 350, (50, 200, 350), (50, 300, 550))
    fake_edge = _FakeSelectiveOCR(
        boxes=[
            (100, 100, 100.5, 140),  # degenerate width=0.5 < 2.0 -> MUST be skipped
            (100, 100, 220, 101.0),  # degenerate height=1.0 < 2.0 -> MUST be skipped
            (100, 100, 220, 140),  # valid box -> NaN score -> MUST be filtered
            (320, 100, 440, 140),  # valid box -> good score -> kept
        ],
        recs=[("NanCell", float("nan")), ("GoodCell", 0.95)],
    )
    backend_edge = ob.OpenCVBackend()
    monkeypatch.setattr(backend_edge, "_get_ocr", lambda _c, _a, _r: fake_edge)
    edge_toks, _ = backend_edge._get_page_tokens(
        PageImage(1, 0, Image.new("RGB", (600, 400), (255, 255, 255)), 600, 400, "image"),
        ExtractionConfig(device="cpu", text_source="ocr", min_confidence=40),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        [small_grid],
    )
    assert fake_edge.cropped_counts == [2]
    assert [t.text for t in edge_toks] == ["GoodCell"]

    # 3. Medium #4: _estimate_glyph_height_px measures each grid individually (ignoring huge
    #    headings between tables) and also checks outside regions when include_outside=True.
    big_f = _load_font(38)
    huge_f = _load_font(52)
    tiny_f = _load_font(15)

    # 3a. Two separated grids: 38px top grid, 52px heading in between, 15px bottom grid.
    mix_img = Image.new("L", (1200, 1000), 255)
    mdraw = ImageDraw.Draw(mix_img)
    for r in range(3):
        mdraw.text((80, 60 + r * 60), "BIG SUMMARY TABLE TOTAL $9,999.00", fill=20, font=big_f)
    for r in range(3):
        mdraw.text((80, 320 + r * 70), "HUGE INTERMEDIATE HEADING SECTION", fill=20, font=huge_f)
    for r in range(4):
        mdraw.text((80, 660 + r * 40), "ALABAMA 1234 5678 9012 3456 7890", fill=20, font=tiny_f)
    g_top = DetectedGrid(40, 40, 1150, 260, (40, 150, 260), (40, 600, 1150))
    g_bot = DetectedGrid(40, 640, 1150, 880, (640, 760, 880), (40, 600, 1150))
    assert ob._estimate_glyph_height_px(np.asarray(mix_img), [g_top, g_bot]) < 18.0

    # 3b. Large bordered grid + tiny borderless text outside: include_outside=True protects it!
    bl_img = Image.new("L", (1200, 1000), 255)
    bdraw = ImageDraw.Draw(bl_img)
    for r in range(3):
        bdraw.text((80, 60 + r * 60), "BIG SUMMARY TABLE TOTAL $9,999.00", fill=20, font=big_f)
    for r in range(5):
        bdraw.text((80, 500 + r * 35), "2026-11-01 CLOUD HOSTING $129.50 USD", fill=20, font=tiny_f)
    assert ob._estimate_glyph_height_px(np.asarray(bl_img), [g_top], include_outside=False) >= 22.0
    assert ob._estimate_glyph_height_px(np.asarray(bl_img), [g_top], include_outside=True) < 18.0

    # 4. Low #2: Class-level monkeypatch of OpenCVBackend._run_page_ocr is honored.
    class_patch_hits: list[int] = []

    def _class_fake_ocr(
        self: ob.OpenCVBackend,
        pg: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _lang: object,
        *,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> list[OcrToken]:
        _ = (self, crop_box)
        class_patch_hits.append(pg.page_number)
        return [OcrToken("Patched", 100, 100, 200, 140, 0.99)]

    monkeypatch.setattr(ob.OpenCVBackend, "_run_page_ocr", _class_fake_ocr)
    cls_toks, _ = ob.OpenCVBackend()._get_page_tokens(
        PageImage(7, 0, Image.new("RGB", (400, 300), (255, 255, 255)), 400, 300, "image"),
        ExtractionConfig(device="cpu", text_source="ocr"),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        [],
    )
    assert class_patch_hits == [7]
    assert [t.text for t in cls_toks] == ["Patched"]


def test_white_padded_ctc_arena_disabled_thread_cap_and_width_ratio_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Hebrew SVTRv2 sets enable_cpu_mem_arena=False, caps threads <= 8,
    uses batch_size=4, and splits batches whenever width ratio exceeds 3.0x.
    """
    from types import SimpleNamespace

    import numpy as np

    from pdf_table_extractor.backends import opencv_backend as ob

    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("א\nב\n3\n", encoding="utf-8")
    model_file = tmp_path / "fake.onnx"
    model_file.write_bytes(b"fake")

    seen_sess_opts: list[Any] = []
    seen_batch_shapes: list[tuple[int, ...]] = []

    class _FakeOrtSession:
        def __init__(self, _path: str, *, sess_options: Any, providers: Any) -> None:
            _ = providers
            seen_sess_opts.append(sess_options)

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="x")]

        def run(self, _out: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["x"]
            seen_batch_shapes.append(tuple(arr.shape))
            # Emit logits selecting index 3 ("3") at timestep 0 and blank (0) elsewhere.
            b = arr.shape[0]
            logits = np.full((b, 4, 5), -5.0, dtype=np.float32)
            logits[:, 0, 3] = 5.0
            logits[:, 1:, 0] = 5.0
            return [logits]

    monkeypatch.setattr("onnxruntime.InferenceSession", _FakeOrtSession)

    rec = ob._WhitePaddedCtcRecognizer(
        model_file, keys_file, accelerator=_cpu_acc(), ort_intra_threads=12
    )
    assert len(seen_sess_opts) == 1
    assert seen_sess_opts[0].enable_cpu_mem_arena is False
    assert seen_sess_opts[0].intra_op_num_threads == 8  # capped <= 8
    assert seen_sess_opts[0].inter_op_num_threads == 1

    # Narrow single-digit crop (pad_w=48) + 5 wide crops (pad_w=384, ratio=8x > 3x):
    # Narrow crop MUST run in its own isolated batch (never padded to 384!), and the 5 wide crops
    # must split into batch_size=4 + 1.
    narrow = np.full((48, 32, 3), 255, dtype=np.uint8)
    wide = np.full((48, 360, 3), 255, dtype=np.uint8)
    txts, scores = rec.recognize_crops([wide, narrow, wide, wide, wide, wide])

    assert len(seen_batch_shapes) == 3
    assert seen_batch_shapes[0][0] == 1 and seen_batch_shapes[0][3] <= 64
    assert seen_batch_shapes[1][0] == 4
    assert seen_batch_shapes[2][0] == 1
    assert txts == ["3"] * 6
    assert all(s > 0.95 for s in scores)
    assert rec._outputs_probs is False


def test_decoupled_det_and_lru_rec_cache_keying_and_rtl_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify decoupled Det + bounded LRU Rec cache separates is_rtl_postproc, ignores
    min_confidence, caps Rec threads <= 8, shares sessions across worker pool, and evicts LRU.
    """
    from rapidocr import LangRec
    from rapidocr.utils.typings import ModelType, OCRVersion

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.languages import ResolvedRapidOCRLanguage

    created_params: list[dict[str, Any]] = []

    def _fake_rapidocr(*, params: dict[str, Any]) -> Any:
        created_params.append(dict(params))
        return object()

    monkeypatch.setattr("rapidocr.RapidOCR", _fake_rapidocr)
    monkeypatch.setattr(ob, "_eager_load_rapidocr_sessions", lambda _o: None)

    backend = ob.OpenCVBackend(ort_intra_threads=12)
    en_res = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        ocr_version=OCRVersion.PPOCRV6,
        model_type=ModelType.SMALL,
        model_root_dir=tmp_path,
    )
    ru_res = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.CYRILLIC,
        ocr_version=OCRVersion.PPOCRV5,
        model_type=ModelType.MOBILE,
        model_root_dir=tmp_path,
    )

    # 1. Det cache is language-agnostic: EN and RU reuse the exact same Det session.
    d1 = backend._get_det_ocr(ExtractionConfig(dpi=250), _cpu_acc(), en_res)
    d2 = backend._get_det_ocr(ExtractionConfig(dpi=250), _cpu_acc(), ru_res)
    assert d1 is d2
    assert created_params[-1]["Global.use_det"] is True
    assert created_params[-1]["Global.use_rec"] is False

    # 2. Rec cache key distinguishes is_rtl_postproc (ARABIC vs non-ARABIC) even with same path!
    shared_model = tmp_path / "shared_rec.onnx"
    shared_keys = tmp_path / "shared_keys.txt"
    non_rtl = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        model_path=shared_model,
        keys_path=shared_keys,
        model_root_dir=tmp_path,
    )
    rtl_ar = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.ARABIC,
        model_path=shared_model,
        keys_path=shared_keys,
        model_root_dir=tmp_path,
    )
    monkeypatch.setattr(ob, "_ensure_rtl_support", lambda _r: None)
    r_en_40 = backend._get_rec_ocr(ExtractionConfig(min_confidence=40), _cpu_acc(), non_rtl)
    r_en_80 = backend._get_rec_ocr(ExtractionConfig(min_confidence=80), _cpu_acc(), non_rtl)
    r_ar = backend._get_rec_ocr(ExtractionConfig(min_confidence=40), _cpu_acc(), rtl_ar)
    assert r_en_40 is r_en_80  # min_confidence does not bust Rec-only cache
    assert r_en_40 is not r_ar  # is_rtl_postproc isolates Arabic BiDi postprocessing!

    # Rec sessions cap intra_op_num_threads <= 8 and default to min_w=160 (except Thai=320).
    rec_calls = [p for p in created_params if p.get("Global.use_rec") is True]
    assert all(p["EngineConfig.onnxruntime.intra_op_num_threads"] == 8 for p in rec_calls)
    assert all(p["Rec.rec_img_shape"] == [3, 48, 160] for p in rec_calls)

    th_params = ob.build_rapidocr_params(ExtractionConfig(ocr_lang="th"), _cpu_acc(), rec_only=True)
    assert th_params["Rec.rec_img_shape"] == [3, 48, 320]

    # 3. Worker pool backends share the parent's _shared_models cache.
    workers = backend._checkout_worker_backends(2)
    assert all(w._shared_models is backend._shared_models for w in workers)
    backend._return_worker_backends(workers)

    # 4. Bounded LRU eviction caps rec_cache at _MAX_CACHED_REC_MODELS.
    for i in range(ob._MAX_CACHED_REC_MODELS + 3):
        extra = ResolvedRapidOCRLanguage(
            lang_rec=LangRec.EN,
            model_path=tmp_path / f"rec_{i}.onnx",
            model_root_dir=tmp_path,
        )
        backend._get_rec_ocr(ExtractionConfig(), _cpu_acc(), extra)
    assert len(backend._shared_models.rec_cache) == ob._MAX_CACHED_REC_MODELS


def test_narrow_box_pad_table_roi_det_guardrails_blank_exit_and_auto_probe_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify +2px narrow-box pad, Table-ROI Det guardrails (area < 0.65, min_side < 736,
    per-grid filter, outside-table borderless CC gate), blank-page exit, direct Det guards,
    single-pass CTC parity, Greek promotion, Hebrew-only short-circuit, and ensure_full_rgb scaling.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image, ImageDraw
    from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import (
        AUTO_PROBE_CORE_SCRIPTS,
        list_installed_auto_probe_candidates,
        resolve_rapidocr_config,
    )
    from pdf_table_extractor.models import PageImage
    from tests.conftest import _load_font

    # 1. +2px narrow-box horizontal pad expands narrow boxes (bw < 1.6 * bh) and leaves wide boxes.
    narrow_box = np.array([[100, 50], [116, 50], [116, 80], [100, 80]], dtype=np.float32)
    padded_narrow = ob._pad_narrow_det_box(narrow_box, 500, 500)
    assert float(padded_narrow[:, 0].min()) == pytest.approx(98.0)
    assert float(padded_narrow[:, 0].max()) == pytest.approx(118.0)

    wide_box = np.array([[100, 50], [220, 50], [220, 80], [100, 80]], dtype=np.float32)
    padded_wide = ob._pad_narrow_det_box(wide_box, 500, 500)
    assert np.array_equal(padded_wide, wide_box)

    # 2. Blank-page early exit skips empty pages but preserves faint text (min <= 170).
    assert ob._is_blank_page_gray(np.full((600, 600), 248, dtype=np.uint8)) is True
    faint = np.full((600, 600), 240, dtype=np.uint8)
    faint[100:130, 100:250] = 150
    assert ob._is_blank_page_gray(faint) is False

    # 3. Outside-table borderless CC gate: prose title -> False; 3-row 3-col borderless -> True.
    grid = DetectedGrid(100, 100, 1100, 500, (100, 300, 500), (100, 600, 1100))
    fnt = _load_font(24)

    prose_img = Image.new("L", (1600, 1400), 255)
    pdraw = ImageDraw.Draw(prose_img)
    pdraw.text((120, 30), "Quarterly Financial Summary Report 2026", fill=20, font=fnt)
    assert ob._outside_has_borderless_candidate(np.asarray(prose_img), [grid]) is False

    bl_img = Image.new("L", (1600, 1400), 255)
    bdraw = ImageDraw.Draw(bl_img)
    for r in range(4):
        ry = 700 + r * 60
        bdraw.text((120, ry), f"Item{r}", fill=20, font=fnt)
        bdraw.text((620, ry), f"Cat{r}", fill=20, font=fnt)
        bdraw.text((1120, ry), f"${100 + r * 50}.00", fill=20, font=fnt)
    assert ob._outside_has_borderless_candidate(np.asarray(bl_img), [grid]) is True

    # 4. Direct Det respects Global.max_side_len, bypass_min_upscale, and custom mean/std.
    seen_blob_shapes: list[tuple[int, ...]] = []
    seen_blob_vals: list[float] = []

    class _FakeTextDet:
        limit_side_len = 736
        limit_type = "min"
        mean = [0.25, 0.25, 0.25]
        std = [0.5, 0.5, 0.5]

        def session(self, blob: np.ndarray) -> np.ndarray:
            seen_blob_shapes.append(tuple(blob.shape))
            seen_blob_vals.append(float(blob.mean()))
            return np.zeros((1, 1, 8, 8), dtype=np.float32)

        def postprocess_op(
            self, _pred: np.ndarray, _ori_shape: tuple[int, int]
        ) -> tuple[np.ndarray, list[float]]:
            return np.empty((0, 4, 2), dtype=np.float32), []

        def sorted_boxes(self, boxes: np.ndarray) -> np.ndarray:
            return boxes

    fake_det_ocr = SimpleNamespace(
        text_det=_FakeTextDet(),
        cfg=SimpleNamespace(
            Global=SimpleNamespace(use_preprocess_img=True, use_vertical_padding=False)
        ),
        max_side_len=1280,
        min_side_len=30,
        min_height=30,
        width_height_ratio=8,
    )
    # 2000x1000 image clamped to max_side_len=1280 (single-step 32-aligned) with custom mean=0.25.
    img_bgr = np.full((1000, 2000, 3), 255, dtype=np.uint8)
    ob._run_direct_text_det(fake_det_ocr, img_bgr, bypass_min_upscale=True, max_side_len=1280)
    assert seen_blob_shapes[-1] == (1, 3, 640, 1280)
    # Custom mean=0.25, std=0.5 on white (1.0) -> (1.0 - 0.25) / 0.5 = 1.5!
    assert seen_blob_vals[-1] == pytest.approx(1.5, abs=1e-4)

    # Short 1200x400 ROI with bypass_min_upscale=True must NOT upscale to 736!
    short_roi = np.full((400, 1200, 3), 255, dtype=np.uint8)
    ob._run_direct_text_det(fake_det_ocr, short_roi, bypass_min_upscale=True, max_side_len=2560)
    assert seen_blob_shapes[-1] == (1, 3, 384, 1216)

    # 5. Single-pass _FastCTCDecoder matches stock CTCLabelDecode identically.
    stock_ctc = CTCLabelDecode(character=["a", "b", "c"])
    fast_ctc = ob._FastCTCDecoder(stock_ctc)
    rng = np.random.default_rng(42)
    probs = rng.random((3, 12, len(stock_ctc.character)), dtype=np.float32)
    assert fast_ctc(probs) == stock_ctc(probs)

    # 6. Auto-probe ordering puts "he" last in AUTO_PROBE_CORE_SCRIPTS; Greek >= 3 chars promotes
    #    "el" to index 0; calibrated he-only short-circuit triggers at 0.82/20ch/+0.50 margin,
    #    while extra_cands (e.g. "te") do NOT short-circuit below 0.90.
    assert AUTO_PROBE_CORE_SCRIPTS[-1] == "he"

    probed_order: list[str] = []
    auto_backend = ob.OpenCVBackend()
    en_cfg = resolve_rapidocr_config("en")
    el_cfg = resolve_rapidocr_config("el")
    he_cfg = resolve_rapidocr_config("he")
    te_cfg = resolve_rapidocr_config("te")
    ka_cfg = resolve_rapidocr_config("ka")
    dummy_crops = [np.full((48, 120, 3), 255, dtype=np.uint8) for _ in range(4)]

    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["cyrillic", "el", "he"], ["te", "ka"]),
    )

    # 6a. Greek promotion: v6 outputs Greek chars -> "el" probed FIRST and short-circuits.
    def _probe_el(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed_order.append(code)
        return (
            0.95,
            18,
            el_cfg,
            "Προϊόντος Τιμή",
            ["Προϊόντος", "Τιμή", "Σύνολο", "100"],
            [0.95] * 4,
            None,
            [0, 1, 2],
        )

    monkeypatch.setattr(auto_backend, "_probe_candidate_rec", _probe_el)
    monkeypatch.setattr(
        auto_backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["Προ", "Τιμ", "Συν", "100"], [0.55, 0.55, 0.55, 0.99]),
    )
    st_el = ob.AutoLangState()
    auto_backend._auto_detect_and_recognize(
        dummy_crops, ExtractionConfig(ocr_lang="auto"), _cpu_acc(), en_cfg, None, st_el
    )
    assert probed_order == ["el"]
    assert st_el.detected_code == "el"

    # 6b. Calibrated Hebrew-only short-circuit skips extra_cands; extra_cands never skip < 0.90.
    probed_he: list[str] = []
    monkeypatch.setattr(
        auto_backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["x", "y", "z", "100"], [0.20, 0.20, 0.20, 0.99]),
    )
    monkeypatch.setattr(
        ob, "list_installed_auto_probe_candidates", lambda **_kw: (["he"], ["te", "ka"])
    )

    def _probe_he(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed_he.append(code)
        return (
            0.82,
            20,
            he_cfg,
            "מחשב נייד משרדי",
            ["מחשב נייד", "משרדי", "כמות", "100"],
            [0.82] * 4,
            None,
            [0, 1, 2],
        )

    monkeypatch.setattr(auto_backend, "_probe_candidate_rec", _probe_he)
    st_he = ob.AutoLangState()
    auto_backend._auto_detect_and_recognize(
        dummy_crops, ExtractionConfig(ocr_lang="auto"), _cpu_acc(), en_cfg, None, st_he
    )
    assert probed_he == ["he"]  # skipped te & ka!
    assert st_he.detected_code == "he"

    probed_extra: list[str] = []
    monkeypatch.setattr(
        ob, "list_installed_auto_probe_candidates", lambda **_kw: ([], ["te", "ka"])
    )

    def _probe_extra(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed_extra.append(code)
        return (
            0.82 if code == "te" else 0.87,
            20,
            te_cfg if code == "te" else ka_cfg,
            "sample",
            ["a", "b", "c", "100"],
            [0.85] * 4,
            None,
            [0, 1, 2],
        )

    monkeypatch.setattr(auto_backend, "_probe_candidate_rec", _probe_extra)
    st_extra = ob.AutoLangState()
    auto_backend._auto_detect_and_recognize(
        dummy_crops, ExtractionConfig(ocr_lang="auto"), _cpu_acc(), en_cfg, None, st_extra
    )
    assert probed_extra == ["te", "ka"]  # te at 0.82 did NOT short-circuit; ka (0.87) won!
    assert st_extra.detected_code == "ka"

    # 7. ensure_full_rgb fallback scales 200-DPI grids/crop_box -> 250-DPI RGB and tokens back.
    fb_called: list[bool] = []
    seen_ocr_page_sizes: list[tuple[int, int]] = []
    seen_ocr_grids: list[list[DetectedGrid]] = []

    def _fake_ensure_rgb() -> Image.Image:
        fb_called.append(True)
        return Image.new("RGB", (1000, 1250), (255, 255, 255))  # 1.25x larger than 800x1000 page

    def _fake_selective(
        pg: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _lang: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: Any = None,
        auto_state: Any = None,
    ) -> list[OcrToken]:
        _ = (detect_borderless, crop_box, auto_state)
        seen_ocr_page_sizes.append((pg.width, pg.height))
        seen_ocr_grids.append(list(bordered_grids))
        # Token in 250-DPI (1000x1250) space -> must scale back by 0.8x to (80..160, 100..120).
        return [OcrToken("Fallback", 100.0, 125.0, 200.0, 150.0, 0.99)]

    fb_page = PageImage(
        1,
        0,
        Image.new("L", (800, 1000), 255),
        800,
        1000,
        "render",
        native_tokens=(OcrToken("Header", 10, 10, 80, 30, 1.0),),
        has_native_text=True,
        ensure_full_rgb=_fake_ensure_rgb,
    )
    fb_grid = DetectedGrid(80, 100, 400, 300, (100, 200, 300), (80, 240, 400))
    fb_backend = ob.OpenCVBackend()
    monkeypatch.setattr(fb_backend, "_run_selective_page_ocr", _fake_selective)
    fb_toks, fb_native = fb_backend._get_page_tokens(
        fb_page,
        ExtractionConfig(device="cpu", text_source="auto", borderless_tables=False),
        _cpu_acc(),
        en_cfg,
        [fb_grid],
    )
    assert fb_native is False
    assert fb_called == [True]
    assert seen_ocr_page_sizes == [(1000, 1250)]
    assert seen_ocr_grids[0][0].x1 == 100 and seen_ocr_grids[0][0].y1 == 125
    assert len(fb_toks) == 1
    assert fb_toks[0].x1 == pytest.approx(80.0) and fb_toks[0].y1 == pytest.approx(100.0)
    assert fb_toks[0].x2 == pytest.approx(160.0) and fb_toks[0].y2 == pytest.approx(120.0)

    # 8. mtime-invalidated list_installed_auto_probe_candidates cache returns fresh copies and
    #    invalidates when a model file is added/removed on disk.
    empty_lang_dir = tmp_path / "mtime_langs"
    (empty_lang_dir / "rapidocr").mkdir(parents=True)
    c1, e1 = list_installed_auto_probe_candidates(lang_dir=empty_lang_dir, engine="onnx")
    assert c1 == [] and e1 == []
    # Add Hebrew external model files -> cache must invalidate immediately!
    (empty_lang_dir / "rapidocr" / "he_svtrv2_ctc_int8.onnx").write_bytes(b"fake")
    (empty_lang_dir / "rapidocr" / "he_charset_v2f.txt").write_text("א\n", encoding="utf-8")
    c2, e2 = list_installed_auto_probe_candidates(lang_dir=empty_lang_dir, engine="onnx")
    assert c2 == ["he"] and e2 == []
    # Mutating returned list must not corrupt cached tuple.
    c2.append("tampered")
    c3, _ = list_installed_auto_probe_candidates(lang_dir=empty_lang_dir, engine="onnx")
    assert c3 == ["he"]


def test_table_roi_det_per_grid_isolation_area_cap_and_cpu_unbucketed_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Smart Table-ROI Det crops < 65% tables individually, isolates adjacent grids
    10px apart, refuses to shrink < 736px ROIs, falls back to full-page Det at >= 65% area,
    and uses exact 32-aligned CPU sizing (`quantize_buckets=False`).
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.models import PageImage

    # 1. CPU exact 32-aligned sizing (quantize_buckets=False, short_floor=512) avoids GPU snap.
    s_gpu = ob._pick_adaptive_det_scale(
        1654, 2339, 2560, glyph_h=26.0, is_dense_grid=False, quantize_buckets=True
    )
    s_cpu = ob._pick_adaptive_det_scale(
        1654,
        2339,
        2560,
        glyph_h=26.0,
        is_dense_grid=False,
        quantize_buckets=False,
        min_short_side=512,
    )
    assert round(2339 * s_gpu) == 1600
    assert round(2339 * s_cpu) == 1344

    # 2. Adjacent bordered tables 10px apart (< 65% page area): each ROI runs separately with
    #    bypass_min_upscale=True, < 736px short side is NOT shrunk, and a box bleeding from the
    #    adjacent table inside the 12px ROI pad is strictly filtered out by originating grid!
    det_calls: list[tuple[tuple[int, int], tuple[int, int] | None, bool]] = []

    def _fake_direct_det(
        _det_ocr: Any,
        bgr: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        bypass_min_upscale: bool = False,
        max_side_len: int = 2560,
    ) -> np.ndarray:
        _ = max_side_len
        h, w = bgr.shape[:2]
        det_calls.append(((w, h), target_size, bypass_min_upscale))
        if len(det_calls) == 1:
            # ROI 1 (g1 y=100..400, padded y=88..412): emit one box inside g1 AND one leaked box
            # at bottom edge (y=320..324 -> page y=408..412, actually inside g2 at y=410!).
            return np.array(
                [
                    [[30, 30], [180, 30], [180, 60], [30, 60]],  # inside g1
                    [[30, 321], [180, 321], [180, 324], [30, 324]],  # inside g2 (outside g1!)
                ],
                dtype=np.float32,
            )
        # ROI 2 (g2 y=410..710, padded y=398..722): emit one box inside g2.
        return np.array([[[30, 30], [180, 30], [180, 60], [30, 60]]], dtype=np.float32)

    fake_det_ocr = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr, boxes: [bgr[0:10, 0:10] for _ in range(len(boxes))],
    )
    fake_rec_ocr = SimpleNamespace(
        recognize_txt=lambda crops: SimpleNamespace(
            txts=tuple(f"Cell{i}" for i in range(len(crops))),
            scores=tuple(0.99 for _ in range(len(crops))),
        )
    )

    backend = ob.OpenCVBackend()
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det_ocr)
    monkeypatch.setattr(backend, "_get_rec_ocr", lambda *_a, **_kw: fake_rec_ocr)
    monkeypatch.setattr(ob, "_run_direct_text_det", _fake_direct_det)

    page = PageImage(1, 0, Image.new("RGB", (2000, 2500), (255, 255, 255)), 2000, 2500, "image")
    g1 = DetectedGrid(100, 100, 1300, 400, (100, 250, 400), (100, 700, 1300))
    g2 = DetectedGrid(100, 410, 1300, 710, (410, 560, 710), (100, 700, 1300))
    toks = backend._run_selective_page_ocr(
        page,
        ExtractionConfig(device="cpu", text_source="ocr", borderless_tables=False),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        bordered_grids=[g1, g2],
        detect_borderless=False,
    )
    # Two per-table ROI calls, both unshrunk (height=324 < 736) with bypass_min_upscale=True.
    assert len(det_calls) == 2
    assert all(ts is None and bypass is True for _wh, ts, bypass in det_calls)
    # Leaked box from g2 inside g1's pad was rejected (only 2 total tokens, 1 per grid!).
    assert len(toks) == 2

    # 3. Full-page table (>= 65% area ratio) MUST fall back to single full-page Det!
    det_calls.clear()
    big_g = DetectedGrid(50, 50, 1950, 2400, (50, 1200, 2400), (50, 1000, 1950))
    backend._run_selective_page_ocr(
        page,
        ExtractionConfig(device="cpu", text_source="ocr", borderless_tables=False),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        bordered_grids=[big_g],
        detect_borderless=False,
    )
    assert len(det_calls) == 1
    assert det_calls[0][0] == (2000, 2500)


def test_rec_cache_deduplicates_ppocrv6_onnx_scripts_and_isolates_distinct_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Important #1: `en`, `ja`, `zh`, `zh_tw` share ONE cached `PP-OCRv6_rec_small.onnx`
    session on ONNX while `ar`/`he`/`ru`/`th`/`el`/`latin` get distinct keys, and Torch or
    `model_path=None` preserves `lang_rec`/`ocr_version`/`model_type` in the cache key.
    """
    from rapidocr import LangRec
    from rapidocr.utils.typings import ModelType, OCRVersion

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.languages import ResolvedRapidOCRLanguage

    created: list[dict[str, Any]] = []

    def _fake_rapidocr(*, params: dict[str, Any]) -> Any:
        created.append(dict(params))
        return object()

    monkeypatch.setattr("rapidocr.RapidOCR", _fake_rapidocr)
    monkeypatch.setattr(ob, "_eager_load_rapidocr_sessions", lambda _o: None)
    monkeypatch.setattr(ob, "_ensure_rtl_support", lambda _r: None)

    v6_model = tmp_path / "PP-OCRv6_rec_small.onnx"
    backend = ob.OpenCVBackend(ort_intra_threads=2)
    cfg = ExtractionConfig(device="cpu")

    v6_sessions: list[Any] = []
    v6_keys: list[tuple[Any, ...]] = []
    for lang_enum in (LangRec.EN, LangRec.JAPAN, LangRec.CH, LangRec.CHINESE_CHT):
        res = ResolvedRapidOCRLanguage(
            lang_rec=lang_enum,
            ocr_version=OCRVersion.PPOCRV6,
            model_type=ModelType.SMALL,
            model_path=v6_model,
            model_root_dir=tmp_path,
        )
        v6_keys.append(
            backend._build_rec_cache_key(
                _cpu_acc(), res, model_path=v6_model, keys_path=None, rec_threads=2
            )
        )
        v6_sessions.append(backend._get_rec_ocr(cfg, _cpu_acc(), res))

    assert len(set(v6_keys)) == 1
    assert all(s is v6_sessions[0] for s in v6_sessions)
    assert len(created) == 1

    # Distinct scripts/models must produce distinct keys.
    distinct_specs = [
        ("ar", LangRec.ARABIC, tmp_path / "arabic.onnx", None, "zero"),
        ("he", LangRec.EN, tmp_path / "he.onnx", tmp_path / "he.txt", "white"),
        ("ru", LangRec.CYRILLIC, tmp_path / "cyrillic.onnx", None, "zero"),
        ("th", LangRec.TH, tmp_path / "th.onnx", None, "zero"),
        ("el", LangRec.EL, tmp_path / "el.onnx", None, "zero"),
        ("latin", LangRec.LATIN, tmp_path / "latin.onnx", None, "zero"),
    ]
    distinct_keys = [v6_keys[0]]
    for _code, lrec, mpath, kpath, pmode in distinct_specs:
        res = ResolvedRapidOCRLanguage(
            lang_rec=lrec,
            ocr_version=OCRVersion.PPOCRV5,
            model_type=ModelType.MOBILE,
            model_path=mpath,
            keys_path=kpath,
            rec_pad_mode=pmode,  # type: ignore[arg-type]
            model_root_dir=tmp_path,
        )
        distinct_keys.append(
            backend._build_rec_cache_key(
                _cpu_acc(), res, model_path=mpath, keys_path=kpath, rec_threads=2
            )
        )
    assert len(set(distinct_keys)) == len(distinct_keys)

    # When `model_path is None` OR Torch GPU routes by `lang_rec`, keys MUST stay distinct.
    en_none = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN, ocr_version=OCRVersion.PPOCRV6, model_type=ModelType.SMALL
    )
    ja_none = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.JAPAN, ocr_version=OCRVersion.PPOCRV6, model_type=ModelType.SMALL
    )
    k_en_none = backend._build_rec_cache_key(
        _cpu_acc(), en_none, model_path=None, keys_path=None, rec_threads=2
    )
    k_ja_none = backend._build_rec_cache_key(
        _cpu_acc(), ja_none, model_path=None, keys_path=None, rec_threads=2
    )
    assert k_en_none != k_ja_none

    torch_acc = ResolvedAccelerator(
        requested="cuda",
        resolved_device="cuda",
        gpu_id=0,
        onnx_providers=(CPU_EP,),
        onnx_primary_provider=CPU_EP,
        torch_device="cuda:0",
    )
    pt_model = tmp_path / "weights.pth"
    k_en_pt = backend._build_rec_cache_key(
        torch_acc, en_none, model_path=pt_model, keys_path=None, rec_threads=None
    )
    k_ja_pt = backend._build_rec_cache_key(
        torch_acc, ja_none, model_path=pt_model, keys_path=None, rec_threads=None
    )
    assert k_en_pt != k_ja_pt


def test_adjacent_grids_6px_boundary_dedup_det_fallback_lock_and_reg_sig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Important #2 & #3 + Minor #1 & #3:
    - Adjacent grids 6px apart (< 12px) assign boundary tokens to a single unique closest grid.
    - Non-direct Det fallback acquires `_shared_models.det_fallback_lock` across workers.
    - `ensure_full_rgb()` rescales `native_tokens` into 250-DPI space alongside grids.
    - Registered language pack cache invalidates when `model_path` appears on disk later.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import (
        list_installed_auto_probe_candidates,
        resolve_rapidocr_config,
    )
    from pdf_table_extractor.models import PageImage

    # 1. Important #2: Two grids 6px apart (g1: y=100..400, g2: y=406..706). Both ROIs emit the
    #    exact same boundary token at y=401..405 (cy=403, equidistant 3px from g1 & g2) plus one
    #    token clearly inside g1 (y=396..400) and one inside g2 (y=406..410). Zero duplicates!
    g1 = DetectedGrid(100, 100, 1300, 400, (100, 250, 400), (100, 700, 1300))
    g2 = DetectedGrid(100, 406, 1300, 706, (406, 556, 706), (100, 700, 1300))
    roi_call_idx = 0

    def _fake_close_det(
        _det_ocr: Any,
        bgr: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        bypass_min_upscale: bool = False,
        max_side_len: int = 2560,
    ) -> np.ndarray:
        nonlocal roi_call_idx
        _ = (bgr, target_size, bypass_min_upscale, max_side_len)
        idx = roi_call_idx
        roi_call_idx += 1
        # ROI 1 starts at (rx1=88, ry1=88); ROI 2 starts at (rx1=88, ry1=394).
        if idx == 0:
            return np.array(
                [
                    [[30, 300], [180, 300], [180, 312], [30, 312]],  # page y=388..400 (inside g1)
                    [[30, 313], [180, 313], [180, 317], [30, 317]],  # page y=401..405 (boundary!)
                    [[30, 318], [180, 318], [180, 324], [30, 324]],  # page y=406..412 (inside g2)
                ],
                dtype=np.float32,
            )
        return np.array(
            [
                [[30, 0], [180, 0], [180, 6], [30, 6]],  # page y=394..400 (inside g1)
                [[30, 7], [180, 7], [180, 11], [30, 11]],  # page y=401..405 (same boundary!)
                [[30, 12], [180, 12], [180, 24], [30, 24]],  # page y=406..418 (inside g2)
            ],
            dtype=np.float32,
        )

    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr, boxes: [bgr[0:10, 0:10] for _ in range(len(boxes))],
    )
    fake_rec = SimpleNamespace(
        recognize_txt=lambda crops: SimpleNamespace(
            txts=tuple(f"T{i}" for i in range(len(crops))),
            scores=tuple(0.99 for _ in range(len(crops))),
        )
    )
    backend = ob.OpenCVBackend()
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(backend, "_get_rec_ocr", lambda *_a, **_kw: fake_rec)
    monkeypatch.setattr(ob, "_run_direct_text_det", _fake_close_det)

    page = PageImage(1, 0, Image.new("RGB", (2000, 2500), (255, 255, 255)), 2000, 2500, "image")
    toks = backend._run_selective_page_ocr(
        page,
        ExtractionConfig(device="cpu", text_source="ocr", borderless_tables=False),
        _cpu_acc(),
        resolve_rapidocr_config("en"),
        bordered_grids=[g1, g2],
        detect_borderless=False,
    )
    # Exactly 3 unique tokens (1 in g1, 1 boundary owned deterministically by g1, 1 in g2).
    assert len(toks) == 3
    boundary_toks = [t for t in toks if 400.5 <= t.cy <= 405.5]
    assert len(boundary_toks) == 1

    # 2. Important #3: Non-direct Det fallback serializes shared `det_ocr` via det_fallback_lock.
    active = 0
    max_active = 0
    det_calls = 0
    cnt_lock = threading.Lock()
    det_start_barrier = threading.Barrier(4)
    det_entered = threading.Event()
    det_release = threading.Event()

    class _NonDirectSharedDet:
        use_rec = True

        def __call__(
            self,
            _img: Any,
            *,
            use_det: bool = True,
            use_cls: bool = False,
            use_rec: bool = False,
        ) -> Any:
            nonlocal active, max_active, det_calls
            _ = (use_det, use_cls)
            self.use_rec = use_rec
            with cnt_lock:
                active += 1
                max_active = max(max_active, active)
                det_calls += 1
                first_hit = det_calls == 1
            if first_hit:
                det_entered.set()
                assert det_release.wait(timeout=5.0)
            assert self.use_rec is False
            with cnt_lock:
                active -= 1
            return SimpleNamespace(boxes=np.empty((0, 4, 2), dtype=np.float32))

        def crop_text_regions(self, bgr: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
            return [bgr[0:4, 0:4] for _ in range(len(boxes))]

    shared_non_direct = _NonDirectSharedDet()
    owner = ob.OpenCVBackend()
    workers = owner._checkout_worker_backends(4)
    for w in workers:
        monkeypatch.setattr(w, "_get_det_ocr", lambda *_a, **_kw: shared_non_direct)

    non_blank_img = Image.new("RGB", (600, 400), (255, 255, 255))
    non_blank_arr = np.asarray(non_blank_img).copy()
    non_blank_arr[50:100, 50:200] = 20
    non_blank_page = PageImage(1, 0, Image.fromarray(non_blank_arr), 600, 400, "image")
    en_cfg = resolve_rapidocr_config("en")

    def _run_worker_det(worker: ob.OpenCVBackend) -> list[OcrToken]:
        det_start_barrier.wait(timeout=5.0)
        return worker._run_selective_page_ocr(
            non_blank_page,
            ExtractionConfig(device="cpu", text_source="ocr"),
            _cpu_acc(),
            en_cfg,
            bordered_grids=[DetectedGrid(20, 20, 300, 200, (20, 110, 200), (20, 160, 300))],
            detect_borderless=False,
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_worker_det, w) for w in workers]
        try:
            assert det_entered.wait(timeout=5.0)
            assert owner._shared_models.det_fallback_lock.locked()
            assert not owner._shared_models.det_fallback_lock.acquire(blocking=False)
            assert active == 1
            assert shared_non_direct.use_rec is False
        finally:
            det_release.set()
        for f in futs:
            f.result()
    assert max_active == 1
    assert shared_non_direct.use_rec is True
    owner._return_worker_backends(workers)

    # 3. Minor #3: `ensure_full_rgb()` rescales `ocr_page.native_tokens` by (sx, sy).
    seen_native: list[tuple[OcrToken, ...]] = []
    fb_backend = ob.OpenCVBackend()

    def _capture_selective(
        pg: PageImage,
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        _lang: Any,
        *,
        bordered_grids: Any,
        detect_borderless: bool,
        crop_box: Any = None,
        auto_state: Any = None,
    ) -> list[OcrToken]:
        _ = (bordered_grids, detect_borderless, crop_box, auto_state)
        seen_native.append(tuple(pg.native_tokens or ()))
        return [OcrToken("Cell", 125.0, 250.0, 250.0, 275.0, 0.99)]

    monkeypatch.setattr(fb_backend, "_run_selective_page_ocr", _capture_selective)
    fb_page = PageImage(
        1,
        0,
        Image.new("L", (800, 1000), 255),
        800,
        1000,
        "render",
        native_tokens=(OcrToken("Stamp", 40.0, 80.0, 120.0, 100.0, 1.0),),
        has_native_text=True,
        ensure_full_rgb=lambda: Image.new("RGB", (1000, 1250), (255, 255, 255)),
    )
    fb_backend._get_page_tokens(
        fb_page,
        ExtractionConfig(device="cpu", text_source="auto", borderless_tables=False),
        _cpu_acc(),
        en_cfg,
        [DetectedGrid(100, 200, 500, 400, (200, 300, 400), (100, 300, 500))],
    )
    assert len(seen_native) == 1 and len(seen_native[0]) == 1
    st_tok = seen_native[0][0]
    assert (st_tok.x1, st_tok.y1, st_tok.x2, st_tok.y2) == pytest.approx(
        (50.0, 100.0, 150.0, 125.0)
    )

    # 4. Minor #1: Registered language pack with missing model_path invalidates cache once created.
    reg_dir = tmp_path / "reg_cache_dir"
    reg_dir.mkdir()
    deferred_onnx = tmp_path / "deferred_ka.onnx"
    register_language(LanguagePack(code="ka", name="Georgian Custom", model_path=deferred_onnx))
    try:
        _c0, e0 = list_installed_auto_probe_candidates(lang_dir=reg_dir, engine="onnx")
        assert "ka" not in e0
        deferred_onnx.write_bytes(b"fake-onnx")
        _c1, e1 = list_installed_auto_probe_candidates(lang_dir=reg_dir, engine="onnx")
        assert "ka" in e1
    finally:
        unregister_language("ka")


def test_multi_worker_concurrency_shared_det_rec_and_ensure_full_rgb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Minor #4: Multi-worker concurrency test exercising shared Det/Rec + ensure_full_rgb."""
    import threading
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.layout import PageLayoutResult
    from pdf_table_extractor.models import PageImage

    det_calls = 0
    rec_calls = 0
    rgb_calls = 0
    cnt_lock = threading.Lock()

    def _fake_direct_det(
        _det_ocr: Any,
        bgr: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        bypass_min_upscale: bool = False,
        max_side_len: int = 2560,
    ) -> np.ndarray:
        nonlocal det_calls
        _ = (bgr, target_size, bypass_min_upscale, max_side_len)
        with cnt_lock:
            det_calls += 1
        # Emit 4 cell boxes inside the scaled 250-DPI grid (100..600, 125..375 -> ROI pad 12px).
        return np.array(
            [
                [[30, 30], [180, 30], [180, 70], [30, 70]],
                [[280, 30], [430, 30], [430, 70], [280, 70]],
                [[30, 155], [180, 155], [180, 195], [30, 195]],
                [[280, 155], [430, 155], [430, 195], [280, 195]],
            ],
            dtype=np.float32,
        )

    fake_det_obj = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr, boxes: [bgr[0:10, 0:10] for _ in range(len(boxes))],
    )

    def _fake_recognize_txt(crops: list[np.ndarray]) -> Any:
        nonlocal rec_calls
        with cnt_lock:
            rec_calls += 1
        labels = ("ColA", "ColB", "Val1", "Val2")
        return SimpleNamespace(
            txts=tuple(labels[i % len(labels)] for i in range(len(crops))),
            scores=tuple(0.98 for _ in range(len(crops))),
        )

    fake_rec_obj = SimpleNamespace(recognize_txt=_fake_recognize_txt)

    def _fake_rapidocr(*, params: dict[str, Any]) -> Any:
        return fake_det_obj if params.get("Global.use_det") else fake_rec_obj

    monkeypatch.setattr("rapidocr.RapidOCR", _fake_rapidocr)
    monkeypatch.setattr(ob, "_eager_load_rapidocr_sessions", lambda _o: None)
    monkeypatch.setattr(ob, "_run_direct_text_det", _fake_direct_det)

    grid_200 = DetectedGrid(80, 100, 480, 300, (100, 200, 300), (80, 280, 480))
    monkeypatch.setattr(ob, "detect_bordered_tables", lambda _p: [grid_200])
    monkeypatch.setattr(
        ob.OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult((), (), (), ())
        ),
    )

    def _make_ensure_rgb() -> Any:
        def _render() -> Image.Image:
            nonlocal rgb_calls
            with cnt_lock:
                rgb_calls += 1
            return Image.new("RGB", (1000, 1250), (255, 255, 255))

        return _render

    pages = [
        PageImage(
            page_number=i,
            image_index=0,
            image=Image.new("L", (800, 1000), 255),
            width=800,
            height=1000,
            source_mode="render",
            native_tokens=(OcrToken(f"P{i}", 10.0, 10.0, 40.0, 30.0, 1.0),),
            has_native_text=True,
            ensure_full_rgb=_make_ensure_rgb(),
        )
        for i in range(1, 9)
    ]

    backend = ob.OpenCVBackend()
    out = backend.extract_pages(
        pages,
        ExtractionConfig(device="cpu", text_source="auto", borderless_tables=False, workers=4),
        _cpu_acc(),
    )
    assert len(out) == 8
    assert rgb_calls == 8
    assert det_calls == 8
    assert rec_calls == 8
    # All 4 workers shared ONE Det session and ONE Rec session in `_shared_models`!
    assert len(backend._shared_models.det_cache) == 1
    assert len(backend._shared_models.rec_cache) == 1
    for tables, used_native, _kept in out:
        assert used_native is False
        assert len(tables) == 1
        assert tables[0].rows == [["ColA", "ColB"], ["Val1", "Val2"]]


def test_signal0_native_hint_skips_loading_default_en_rec_and_packs_dir_mtime_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 Minors #2 & #5:
    - Signal-0 non-v6 `native_text_hint` under `ocr_lang='auto'` locks the hinted script directly
      without eagerly loading the default EN PP-OCRv6 Rec model.
    - `_packs_mtime_signature` tracks pack subdirectory mtime so adding a referenced model file
      inside an existing pack directory invalidates `list_installed_auto_probe_candidates`.
    """
    import json
    import os
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image
    from rapidocr import LangRec

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import (
        list_installed_auto_probe_candidates,
        resolve_rapidocr_config,
    )
    from pdf_table_extractor.models import PageImage

    # 1. Minor #2: Hybrid page with Russian native stamp under `ocr_lang="auto"` -> ONLY CYRILLIC
    #    Rec is loaded; default EN PP-OCRv6 Rec is NEVER requested!
    loaded_rec_langs: list[Any] = []
    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr, boxes: [bgr[0:10, 0:10] for _ in range(len(boxes))],
    )

    def _spy_get_rec_ocr(
        _cfg: ExtractionConfig,
        _acc: ResolvedAccelerator,
        resolved: Any,
        *,
        allow_download: bool = True,
    ) -> Any:
        _ = allow_download
        loaded_rec_langs.append(resolved.lang_rec)
        return SimpleNamespace(
            recognize_txt=lambda crops: SimpleNamespace(
                txts=tuple("Товар" for _ in crops),
                scores=tuple(0.97 for _ in crops),
            )
        )

    def _fake_det(
        _det_ocr: Any,
        bgr: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        bypass_min_upscale: bool = False,
        max_side_len: int = 2560,
    ) -> np.ndarray:
        _ = (bgr, target_size, bypass_min_upscale, max_side_len)
        return np.array([[[30, 30], [180, 30], [180, 70], [30, 70]]], dtype=np.float32)

    backend = ob.OpenCVBackend()
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(backend, "_get_rec_ocr", _spy_get_rec_ocr)
    monkeypatch.setattr(ob, "_run_direct_text_det", _fake_det)
    monkeypatch.setattr(
        ob, "list_installed_auto_probe_candidates", lambda **_kw: (["cyrillic"], [])
    )

    page = PageImage(
        1,
        0,
        Image.new("RGB", (800, 1000), (255, 255, 255)),
        800,
        1000,
        "render",
        native_tokens=(OcrToken("Отчет за квартал", 40.0, 20.0, 300.0, 50.0, 1.0),),
        has_native_text=True,
    )
    grid = DetectedGrid(80, 120, 600, 400, (120, 260, 400), (80, 340, 600))
    auto_state = ob.AutoLangState()
    toks = backend._run_selective_page_ocr(
        page,
        ExtractionConfig(device="cpu", text_source="ocr", ocr_lang="auto", borderless_tables=False),
        _cpu_acc(),
        resolve_rapidocr_config("auto"),
        bordered_grids=[grid],
        detect_borderless=False,
        auto_state=auto_state,
    )
    assert auto_state.locked is True
    assert auto_state.detected_code == "ru"
    assert [t.text for t in toks] == ["Товар"]
    assert loaded_rec_langs == [LangRec.CYRILLIC]

    # 2. Minor #5: Adding a missing model file inside `<lang_dir>/packs/<code/>` invalidates
    #    `list_installed_auto_probe_candidates` even when `language.json` is untouched AND even
    #    when the pack directory's `st_mtime_ns` stays unchanged (Windows NTFS ~15.6 ms tick).
    pack_root = tmp_path / "pack_mtime_langs"
    ka_dir = pack_root / "packs" / "ka"
    ka_dir.mkdir(parents=True)
    (ka_dir / "language.json").write_text(
        json.dumps({"code": "ka", "name": "Georgian", "model_path": "ka_rec.onnx"}),
        encoding="utf-8",
    )
    orig_dir_st = ka_dir.stat()
    _c0, e0 = list_installed_auto_probe_candidates(lang_dir=pack_root, engine="onnx")
    assert "ka" not in e0
    (ka_dir / "ka_rec.onnx").write_bytes(b"fake-onnx")
    os.utime(ka_dir, ns=(orig_dir_st.st_atime_ns, orig_dir_st.st_mtime_ns))
    _c1, e1 = list_installed_auto_probe_candidates(lang_dir=pack_root, engine="onnx")
    assert "ka" in e1


def test_borderless_prose_rejected_in_fallback_and_promoted_roi_but_preserved_in_layout_table_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-page fallback & promoted-text ROIs reject 2-col wrapped prose, while an explicit
    layout-detected Table ROI preserves a genuine 2-col Field/Description borderless table.
    """
    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.layout import LayoutRegion, PageLayoutResult
    from pdf_table_extractor.models import OcrToken, PageImage

    page_w, page_h = 1000, 1200
    prose_rows = [
        ("The quarterly report discusses how", "Recent studies continue to demonstrate"),
        ("market volatility affected regional", "that careful liquidity management helps"),
        ("operating margins across several", "protect portfolios from unexpected"),
        ("industrial sectors during the", "macroeconomic downturns throughout the"),
        ("second half of the fiscal year.", "entire business cycle and beyond."),
    ]
    native_tokens: list[OcrToken] = []
    for r, (left_txt, right_txt) in enumerate(prose_rows):
        y1 = 150.0 + r * 55.0
        native_tokens.append(OcrToken(left_txt, 110.0, y1, 460.0, y1 + 18.0, 1.0))
        native_tokens.append(OcrToken(right_txt, 540.0, y1, 890.0, y1 + 18.0, 1.0))

    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (page_w, page_h), (255, 255, 255)),
        width=page_w,
        height=page_h,
        source_mode="render",
        native_tokens=tuple(native_tokens),
        has_native_text=True,
    )
    gray = np.full((page_h, page_w), 255, dtype=np.uint8)
    backend = OpenCVBackend()
    cfg = ExtractionConfig(device="cpu", borderless_tables=True, text_source="native")

    # 1. Full-page OCR fallback rejects the 2-column wrapped-prose page.
    empty_layout = PageLayoutResult(regions=(), tables=(), pictures=(), captions=())
    monkeypatch.setattr(
        backend,
        "_get_page_tokens",
        lambda *_a, **_kw: (list(native_tokens), False),
    )
    fb_tables, _ = backend._run_ocr_orientation_fallback(
        page,
        cfg,
        _cpu_acc(),
        empty_layout,
        bordered_grids=[],
        resolved_lang=None,
        is_rtl=False,
        effective_auto=None,
        layout_used=[True],
    )
    assert fb_tables == []

    # 2. Promoted-text borderless ROI rejects the 2-column wrapped-prose page.
    promo_roi = LayoutRegion(label="Text", score=0.80, x1=100, y1=140, x2=900, y2=440)
    monkeypatch.setattr(ob, "_find_promoted_borderless_rois", lambda *_a, **_kw: [promo_roi])
    promo_tables, _, _ = backend._extract_layout_regions_and_grids(
        page,
        gray,
        cfg,
        _cpu_acc(),
        empty_layout,
        bordered_grids=[],
        use_native_layer=True,
        allow_ocr=False,
        resolved_lang=None,
        is_rtl=False,
        effective_auto=None,
        orientation_probe=None,
    )
    assert promo_tables == []

    # 3. High-confidence layout-backed Table ROI preserves a 2-column borderless description table.
    monkeypatch.setattr(ob, "_find_promoted_borderless_rois", lambda *_a, **_kw: [])
    table_reg = LayoutRegion(label="Table", score=0.92, x1=100, y1=140, x2=900, y2=440)
    table_layout = PageLayoutResult(
        regions=(table_reg,),
        tables=(table_reg,),
        pictures=(),
        captions=(),
    )
    roi_tables, _, _ = backend._extract_layout_regions_and_grids(
        page,
        gray,
        cfg,
        _cpu_acc(),
        table_layout,
        bordered_grids=[],
        use_native_layer=True,
        allow_ocr=False,
        resolved_lang=None,
        is_rtl=False,
        effective_auto=None,
        orientation_probe=None,
    )
    assert len(roi_tables) == 1
    assert len(roi_tables[0].rows) == 5


def test_auto_lang_ignores_low_conf_ja_hallucinations_and_defers_lock_on_degraded_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low-confidence PP-OCRv6 Hiragana/Katakana hallucinations must not classify as 'ja', and
    when page 1 fails both v6 and all script probes, auto-detect defers locking (capped at 3
    pages) so page 2 can still lock onto Arabic/Persian/Hebrew instead of poisoning the whole PDF.
    """
    import numpy as np

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    v6_cfg = resolve_rapidocr_config("en")
    ar_cfg = resolve_rapidocr_config("ar")
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    crops = [np.full((32, 160, 3), 255, dtype=np.uint8) for _ in range(5)]

    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: (["ar"], []))

    # 1. Confident English crops + low-conf (<0.70) Hiragana hallucinations (2/6 = 0.33 low_ratio
    #    -> enters Case C where ar fails, v6 IS credible at 0.945 med) -> locks 'en', NEVER 'ja'.
    state_halluc = AutoLangState()
    crops_6 = [np.full((32, 160, 3), 255, dtype=np.uint8) for _ in range(6)]
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda _crops, *_a, **_kw: (
            (
                [
                    "Quarterly Report",
                    "Revenue Summary",
                    "Total Sales",
                    "Net Margin",
                    "A33つ",
                    "Rらっっ",
                ],
                [0.96, 0.95, 0.94, 0.93, 0.55, 0.32],
            )
            if len(_crops) == 6
            else (["ok"] * len(_crops), [0.95] * len(_crops))
        ),
    )
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (0.20, 0, ar_cfg, "", [""] * 6, [0.1] * 6, None, []),
    )
    backend._auto_detect_and_recognize(crops_6, cfg, acc, v6_cfg, None, state_halluc)
    assert state_halluc.locked is True
    assert state_halluc.detected_code == "en"

    # 2. Degraded page 1 where v6 hallucinates low-conf Japanese AND ar scores < 0.72 ->
    #    must NOT lock onto v6/'ja'; clean page 2 then probes & locks onto 'ar'.
    state_multi = AutoLangState()
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda _crops, *_a, **_kw: (
            ["A33つ", "Rらっっ", "かう", "100", "こ"],
            [0.55, 0.32, 0.12, 0.85, 0.21],
        ),
    )
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.48,
            8,
            ar_cfg,
            "ي ل ا ع",
            ["ي ل ا ع"] * 5,
            [0.48] * 5,
            None,
            [0, 1, 2],
        ),
    )
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, state_multi)
    assert state_multi.locked is False
    assert state_multi.detected_code is None

    # Page 2 is upright & readable Arabic -> probes and locks 'ar' cleanly.
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.96,
            18,
            ar_cfg,
            "الإجمالي الكمية الفئة",
            ["الإجمالي", "الكمية", "الفئة", "100", "حاسوب"],
            [0.97, 0.98, 0.95, 0.99, 0.96],
            None,
            [0, 1, 2, 4],
        ),
    )
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, state_multi)
    assert state_multi.locked is True
    assert state_multi.detected_code == "ar"

    # 3. Repeatedly degraded pages cap deferred fallback probes at 3 pages (avoiding 15-page
    #    probe loops on blurry faxes) and still never label low-conf garbage as 'ja'.
    state_cap = AutoLangState()
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (0.20, 0, ar_cfg, "", [""] * 5, [0.1] * 5, None, []),
    )
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, state_cap)
    assert state_cap.locked is False
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, state_cap)
    assert state_cap.locked is False
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, state_cap)
    assert state_cap.locked is True
    assert state_cap.detected_code == "en"


def test_moderate_conf_doc_ori_rotation_keeps_orientation_probe_and_undoes_wrong_180_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moderate-confidence (0.70-0.84) non-0 doc_ori rotations keep orientation_probe active so
    OCR can correct a wrong flip; undoing a bogus 180 flip leaves rotated_page capture empty
    (never emitting a '0 deg' rotation warning), while >=0.85 doc_ori skips the probe.
    """
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.layout import OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import ExtractedTable, PageImage

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", auto_rotate=True, deskew=False, ocr_lang="auto")
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.new("RGB", (600, 800), (255, 255, 255)),
        width=600,
        height=800,
        source_mode="image",
    )
    # Add dark ink so the page is not treated as blank.
    px = page.image.load()
    assert px is not None
    for y in range(100, 300, 4):
        for x in range(80, 520, 4):
            px[x, y] = (20, 20, 20)

    empty_layout = PageLayoutResult(regions=(), tables=(), pictures=(), captions=())
    fake_detector = SimpleNamespace(detect=lambda *_a, **_kw: empty_layout)
    monkeypatch.setattr(backend, "_get_layout_detector", lambda *_a, **_kw: fake_detector)

    # 1. Moderate-confidence (0.76) doc_ori 180° flip keeps orientation_probe active; when probe
    #    corrects by another 180° -> net angle 0°, rotated_page holder must be empty!
    seen_probes: list[object] = []
    call_idx = [0]

    def _fake_extract_regions(
        work_page: PageImage,
        *_args: object,
        orientation_probe: object = None,
        **_kwargs: object,
    ) -> tuple[list[object], bool, int | None]:
        seen_probes.append(orientation_probe)
        call_idx[0] += 1
        if call_idx[0] == 1:
            assert work_page.rotation_angle == 180
            return [], True, 180
        assert work_page.rotation_angle == 0
        return [], True, None

    monkeypatch.setattr(backend, "_extract_layout_regions_and_grids", _fake_extract_regions)
    monkeypatch.setattr(
        backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(
                angle_deg=180, rotate_cw_to_upright=180, confidence=0.76
            )
        ),
    )

    with backend._capture_rotated_page() as rot_holder:
        backend._extract_scanned_with_layout(
            page,
            cfg,
            acc,
            allow_ocr=True,
            resolved_lang=None,
            is_rtl=None,
            effective_auto=None,
            preprocess=False,
            layout_used=[False],
        )

    assert len(seen_probes) == 2
    assert seen_probes[0] is not None, "Moderate-conf doc_ori rotation must keep probe enabled"
    assert seen_probes[1] is None
    assert rot_holder == [], "Undoing a bogus 180° flip must clear rotated_page capture"

    # 2. High-confidence (>=0.85) doc_ori 90° flip skips orientation_probe (zero overhead).
    seen_probes.clear()
    call_idx[0] = 0
    monkeypatch.setattr(
        backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(
                angle_deg=90, rotate_cw_to_upright=270, confidence=0.92
            )
        ),
    )

    def _spy_extract_hi(
        _wp: PageImage,
        *_a: object,
        orientation_probe: object = None,
        **_kw: object,
    ) -> tuple[list[object], bool, int | None]:
        seen_probes.append(orientation_probe)
        dummy = ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[["A", "B"], ["1", "2"]],
            bbox=None,
            backend="opencv",
        )
        return [dummy], True, None

    monkeypatch.setattr(backend, "_extract_layout_regions_and_grids", _spy_extract_hi)
    with backend._capture_rotated_page() as rot_holder_hi:
        backend._extract_scanned_with_layout(
            page,
            cfg,
            acc,
            allow_ocr=True,
            resolved_lang=None,
            is_rtl=None,
            effective_auto=None,
            preprocess=False,
            layout_used=[False],
        )
    assert seen_probes == [None]
    assert len(rot_holder_hi) == 1
    assert rot_holder_hi[0].rotation_angle == 270


def test_run_page_ocr_applies_per_word_homoglyph_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_page_ocr normalizes mixed Cyrillic/Latin homoglyphs per word before table assembly."""
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.hardware import CPU_EP, ResolvedAccelerator
    from pdf_table_extractor.languages import ResolvedRapidOCRLanguage
    from pdf_table_extractor.models import PageImage

    backend = OpenCVBackend()
    img = Image.new("RGB", (400, 120), (255, 255, 255))
    page = PageImage(
        page_number=1, image_index=0, image=img, width=400, height=120, source_mode="image"
    )
    acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    resolved = ResolvedRapidOCRLanguage(lang_rec="cyrillic")

    sample_texts = [
        "C\u0443M\u043c\u0430",  # CуMма -> Сумма
        "T\u043etal",  # Tоtal -> Total
        "PDF",
        "A4",
        "C\u0410",  # mixed-script all-lookalike CA -> untouched
        "\u041ai\u043b\u044c\u043ai\u0441\u0442\u044c",  # Кiлькiсть
    ]
    sample_boxes = [
        [
            [10.0, 10.0 + i * 16.0],
            [120.0, 10.0 + i * 16.0],
            [120.0, 24.0 + i * 16.0],
            [10.0, 24.0 + i * 16.0],
        ]
        for i in range(len(sample_texts))
    ]
    sample_scores = [0.95] * len(sample_texts)

    def _fake_ocr(_rgb: object) -> object:
        return SimpleNamespace(txts=sample_texts, boxes=sample_boxes, scores=sample_scores)

    monkeypatch.setattr(backend, "_get_ocr", lambda *_a, **_kw: _fake_ocr)

    toks_ru = backend._run_page_ocr(
        page, ExtractionConfig(device="cpu", ocr_lang="ru"), acc, resolved
    )
    assert [t.text for t in toks_ru] == [
        "\u0421\u0443\u043c\u043c\u0430",  # Сумма
        "Total",
        "PDF",
        "A4",
        "C\u0410",
        "\u041ai\u043b\u044c\u043ai\u0441\u0442\u044c",  # untouched under ru
    ]

    toks_uk = backend._run_page_ocr(
        page, ExtractionConfig(device="cpu", ocr_lang="uk"), acc, resolved
    )
    assert [t.text for t in toks_uk] == [
        "\u0421\u0443\u043c\u043c\u0430",  # Сумма
        "Total",
        "PDF",
        "A4",
        "C\u0410",
        "\u041a\u0456\u043b\u044c\u043a\u0456\u0441\u0442\u044c",  # Кількість under uk
    ]

    # Multi-language spec ("ru+uk") also activates Ukrainian/Belarusian I<->І / i<->і cleanup.
    toks_multi = backend._run_page_ocr(
        page, ExtractionConfig(device="cpu", ocr_lang="ru+uk"), acc, resolved
    )
    assert toks_multi[-1].text == "\u041a\u0456\u043b\u044c\u043a\u0456\u0441\u0442\u044c"


def test_selective_page_ocr_homoglyphs_and_native_pdf_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary `_run_selective_page_ocr` applies homoglyph cleanup (incl. auto_state='uk'),
    while native PDF text (`text_source='native'`) bypasses OCR homoglyph rewriting verbatim.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.hardware import CPU_EP, ResolvedAccelerator
    from pdf_table_extractor.languages import ResolvedRapidOCRLanguage
    from pdf_table_extractor.models import PageImage

    backend = OpenCVBackend()
    img = Image.new("RGB", (400, 140), (255, 255, 255))
    page = PageImage(
        page_number=1, image_index=0, image=img, width=400, height=140, source_mode="image"
    )
    acc = ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")
    resolved = ResolvedRapidOCRLanguage(lang_rec="cyrillic")

    sample_texts = [
        "C\u0443M\u043c\u0430",  # CуMма -> Сумма
        "T\u03b9\u03bc\u03ae",  # Tιμή -> Τιμή
        "\u041ai\u043b\u044c\u043ai\u0441\u0442\u044c",  # Кiлькiсть -> Кількість when uk locked
        "\u03b2OH",  # βOH -> untouched
    ]
    sample_boxes = [
        [
            [10.0, 10.0 + i * 28.0],
            [160.0, 10.0 + i * 28.0],
            [160.0, 32.0 + i * 28.0],
            [10.0, 32.0 + i * 28.0],
        ]
        for i in range(len(sample_texts))
    ]

    class _FakeDetOcr:
        use_rec = True

        def __call__(self, _pil: object, **_kw: object) -> object:
            return SimpleNamespace(boxes=sample_boxes)

        def crop_text_regions(self, _bgr: object, boxes: Any) -> list[np.ndarray]:
            return [np.zeros((24, 120, 3), dtype=np.uint8) for _ in range(len(boxes))]

        def recognize_txt(self, _crops: object) -> object:
            raise AssertionError("Should use monkeypatched _recognize_crops_with_lang")

    monkeypatch.setattr(backend, "_get_ocr", lambda *_a, **_kw: _FakeDetOcr())
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (list(sample_texts[: len(crops)]), [0.95] * len(crops)),
    )

    locked_uk = AutoLangState(locked=True, detected_code="uk", resolved=resolved)
    grid = DetectedGrid(
        x1=0,
        y1=0,
        x2=400,
        y2=140,
        row_bounds=(0, 35, 70, 105, 140),
        col_bounds=(0, 200, 400),
    )
    sel_toks = backend._run_selective_page_ocr(
        page,
        ExtractionConfig(device="cpu", ocr_lang="auto"),
        acc,
        resolved,
        bordered_grids=[grid],
        detect_borderless=False,
        auto_state=locked_uk,
    )
    assert [t.text for t in sel_toks] == [
        "\u0421\u0443\u043c\u043c\u0430",  # Сумма
        "\u03a4\u03b9\u03bc\u03ae",  # Τιμή
        "\u041a\u0456\u043b\u044c\u043a\u0456\u0441\u0442\u044c",  # Кількість
        "\u03b2OH",  # untouched
    ]

    # Native PDF tokens bypass OCR homoglyph rewriting verbatim.
    raw_mixed = "C\u0443M\u043c\u0430"
    native_page = PageImage(
        page_number=1,
        image_index=0,
        image=img,
        width=400,
        height=140,
        source_mode="render",
        native_tokens=(
            OcrToken(text=raw_mixed, x1=10.0, y1=10.0, x2=120.0, y2=30.0, confidence=1.0),
        ),
    )
    native_toks, used_native = backend._get_page_tokens(
        native_page,
        ExtractionConfig(device="cpu", text_source="native"),
        acc,
        None,
        [],
    )
    assert used_native is True
    assert [t.text for t in native_toks] == [raw_mixed]


def test_doc_ori_misrotation_zero_tables_falls_back_to_zero_deg_and_clears_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When doc_ori misrotates a page and layout finds 0 tables, retry upright 0 deg (both
    scanned Category 4 and hybrid Category 3) and clear bogus rotation warnings on recovery.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import OcrToken, PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    def _make_ink_image(w: int, h: int) -> Image.Image:
        img = Image.new("RGB", (w, h), (255, 255, 255))
        px = img.load()
        assert px is not None
        for y in range(100, 320, 4):
            for x in range(80, 520, 4):
                px[x, y] = (20, 20, 20)
        return img

    # 1. Scanned page (Category 4): doc_ori falsely predicts 90° -> rotates 270° (800x600),
    #    where layout finds 0 tables. Fallback retries 0° (600x800), extracts table, clears rot.
    detect_sizes: list[tuple[int, int]] = []

    class _MisrotDetector:
        def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            w, h = rgb.shape[1], rgb.shape[0]
            detect_sizes.append((w, h))
            if (w, h) == (600, 800):
                reg = LayoutRegion("table", 0.93, 60.0, 80.0, 540.0, 360.0)
                return PageLayoutResult((reg,), (reg,), (), ())
            return PageLayoutResult((), (), (), ())

    def _upright_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        *_args: object,
        **_kwargs: object,
    ) -> list[OcrToken]:
        assert (page.width, page.height) == (600, 800)
        return [
            OcrToken("Item", 90, 110, 200, 145, 0.98),
            OcrToken("Total", 340, 110, 460, 145, 0.98),
            OcrToken("Widget", 90, 220, 220, 255, 0.97),
            OcrToken("42.00", 340, 220, 460, 255, 0.97),
        ]

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(90, 270, 0.92)
        ),
    )
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _MisrotDetector())
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _upright_ocr)

    scan_page = PageImage(1, 0, _make_ink_image(600, 800), 600, 800, "image")
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("misrot_scan.pdf"),
            warnings=[],
            pages=iter([scan_page]),
        ),
    )
    res_scan = extract_tables(
        "misrot_scan.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, deskew=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_sizes == [(800, 600), (600, 800)]
    assert res_scan.rotated_pages == {}
    assert not any("auto-rotated" in w for w in res_scan.warnings)
    assert len(res_scan.groups) == 1
    assert res_scan.groups[0].csv_rows() == [["Item", "Total"], ["Widget", "42.00"]]

    # 2. Hybrid Category 3 (sparse native Bates stamp + raster scan): 0° layout already ran
    #    before doc_ori misrotated; recovery reuses 0° layout without a 3rd detector call.
    detect_sizes.clear()
    hybrid_page = PageImage(
        page_number=1,
        image_index=0,
        image=_make_ink_image(600, 800),
        width=600,
        height=800,
        source_mode="render",
        has_native_text=True,
        native_tokens=(OcrToken("BATES-001", 40, 740, 180, 770, 1.0),),
        has_raster_scan=True,
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("misrot_hybrid.pdf"),
            warnings=[],
            pages=iter([hybrid_page]),
        ),
    )
    res_hybrid = extract_tables(
        "misrot_hybrid.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, deskew=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert detect_sizes == [(600, 800), (800, 600)]
    assert res_hybrid.rotated_pages == {}
    assert len(res_hybrid.groups) == 1
    assert res_hybrid.groups[0].csv_rows() == [["Item", "Total"], ["Widget", "42.00"]]

    # 3. Genuinely rotated non-table page (0 tables at BOTH 270° and 0°): keeps 270° rotation.
    empty_det = SimpleNamespace(detect=lambda *_a, **_kw: PageLayoutResult((), (), (), ()))
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: empty_det)
    empty_page = PageImage(1, 0, _make_ink_image(600, 800), 600, 800, "image")
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("rot_prose.pdf"),
            warnings=[],
            pages=iter([empty_page]),
        ),
    )
    res_empty = extract_tables(
        "rot_prose.pdf",
        ExtractionConfig(device="cpu", layout="auto", auto_rotate=True, deskew=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert res_empty.groups == []
    assert res_empty.rotated_pages == {1: 270}


def test_auto_lang_uncertain_flagged_on_failed_detection_and_cleared_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AutoLangState.uncertain and ExtractionResult.ocr_lang_uncertain flag unreadable/unknown
    scripts when auto-detect fails, reset when a later page succeeds, and stay False on clean
    numeric-only tables.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    v6_cfg = resolve_rapidocr_config("en")
    ar_cfg = resolve_rapidocr_config("ar")
    crops = [np.full((32, 120, 3), 255, dtype=np.uint8) for _ in range(4)]

    # 1. Clean pure-numeric page (Case A): deferred, NOT uncertain.
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.list_installed_auto_probe_candidates",
        lambda **_kw: (["ar"], []),
    )
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["100", "200", "300", "400"], [0.97, 0.96, 0.98, 0.95]),
    )
    num_state = AutoLangState()
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, num_state)
    assert num_state.locked is False
    assert num_state.uncertain is False

    # 2. Failed probe with non-credible v6 (unknown/unsupported script): uncertain=True!
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["??", "x", "1", ""], [0.35, 0.30, 0.42, 0.20]),
    )
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (0.40, 1, ar_cfg, "ا", ["", "", "", ""], [0.4] * 4, None, []),
    )
    fail_state = AutoLangState()
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, fail_state)
    assert fail_state.locked is False
    assert fail_state.uncertain is True

    # Exhausting deferred probe pages still locks fallback v6 while keeping uncertain=True.
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, fail_state)
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, fail_state)
    assert fail_state.locked is True
    assert fail_state.uncertain is True

    # 3. Offline / minimal install (no extra script packs) with non-credible Page 1 defers locking
    #    up to _AUTO_MAX_DEFERRED_PROBE_PAGES so a clean Page 2 (e.g. Japanese) can clear uncertain,
    #    while 3 consecutive degraded pages still lock with uncertain=True.
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.list_installed_auto_probe_candidates",
        lambda **_kw: ([], []),
    )
    offline_state = AutoLangState()
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, offline_state)
    assert offline_state.locked is False
    assert offline_state.uncertain is True
    assert offline_state.failed_probe_pages == 1

    # Clean Page 2 (Japanese with Kana) clears uncertain and locks `ja` even with zero extra packs.
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (
            ["合計です", "単価データ", "数量リスト", "備考メモ"],
            [0.96, 0.95, 0.97, 0.95],
        ),
    )
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, offline_state)
    assert offline_state.locked is True
    assert offline_state.uncertain is False
    assert offline_state.detected_code == "ja"

    # Exhausting 3 degraded pages with no extra packs locks fallback v6 with uncertain=True.
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["??", "x", "1", ""], [0.35, 0.30, 0.42, 0.20]),
    )
    offline_exhausted = AutoLangState()
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, offline_exhausted)
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, offline_exhausted)
    assert offline_exhausted.locked is False
    assert offline_exhausted.uncertain is True
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, offline_exhausted)
    assert offline_exhausted.locked is True
    assert offline_exhausted.uncertain is True

    # 4. Page 1 uncertain -> Page 2 confidently detects Arabic -> uncertain resets to False!
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.list_installed_auto_probe_candidates",
        lambda **_kw: (["ar"], []),
    )
    multi_state = AutoLangState(failed_probe_pages=1, uncertain=True)
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.94,
            14,
            ar_cfg,
            "المنتج الكمية السعر",
            ["المنتج", "الكمية", "السعر", "100"],
            [0.95, 0.94, 0.93, 0.97],
            None,
            [0, 1, 2],
        ),
    )
    backend._auto_detect_and_recognize(crops, cfg, acc, v6_cfg, None, multi_state)
    assert multi_state.locked is True
    assert multi_state.detected_code == "ar"
    assert multi_state.uncertain is False

    # 5. End-to-end ExtractionResult surfaces `ocr_lang_uncertain=True` via REAL
    #    `_run_selective_page_ocr` -> `_auto_detect_and_recognize` (mocked only at ONNX boundary).
    from pdf_table_extractor.backends import opencv_backend as ob

    img = Image.new("RGB", (600, 400), (255, 255, 255))
    px = img.load()
    assert px is not None
    for y in range(60, 260, 4):
        for x in range(60, 540, 4):
            px[x, y] = (20, 20, 20)

    e2e_backend = OpenCVBackend()
    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr, boxes: [bgr[0:24, 0:80] for _ in range(len(boxes))],
    )
    det_boxes = np.array(
        [
            [[20, 20], [160, 20], [160, 44], [20, 44]],
            [[220, 20], [360, 20], [360, 44], [220, 44]],
            [[20, 80], [160, 80], [160, 104], [20, 104]],
            [[220, 80], [360, 80], [360, 104], [220, 104]],
        ],
        dtype=np.float32,
    )
    monkeypatch.setattr(
        e2e_backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda *_p: OrientationPrediction(0, 0, 0.99)),
    )
    monkeypatch.setattr(
        e2e_backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult(
                (LayoutRegion("table", 0.9, 50.0, 50.0, 550.0, 300.0),),
                (LayoutRegion("table", 0.9, 50.0, 50.0, 550.0, 300.0),),
                (),
                (),
            )
        ),
    )
    monkeypatch.setattr(e2e_backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(ob, "_run_direct_text_det", lambda *_a, **_kw: det_boxes)
    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: ([], []),
    )
    monkeypatch.setattr(
        e2e_backend,
        "_recognize_crops_with_lang",
        lambda crop_list, *_a, **_kw: (
            ["??", "x", "1", ""][: len(crop_list)],
            [0.32, 0.28, 0.40, 0.15][: len(crop_list)],
        ),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("unknown_script.pdf"),
            warnings=[],
            pages=iter([PageImage(1, 0, img, 600, 400, "image")]),
        ),
    )
    res_uncertain = extract_tables(
        "unknown_script.pdf",
        ExtractionConfig(device="cpu", ocr_lang="auto", deskew=False, workers=1),
        backend=e2e_backend,
    )
    assert res_uncertain.ocr_lang_uncertain is True
    assert res_uncertain.to_dict()["ocr_lang_uncertain"] is True


def test_extract_tables_cancel_check_aborts_mid_page_before_ocr_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`cancel_check` raises mid-page inside OpenCVBackend (e.g. before layout/OCR) instead of
    waiting for an entire dense page to complete.
    """
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    class _AbortNow(RuntimeError):
        pass

    img = Image.new("RGB", (600, 400), (255, 255, 255))
    px = img.load()
    assert px is not None
    for y in range(60, 260, 4):
        for x in range(60, 540, 4):
            px[x, y] = (20, 20, 20)

    ocr_called = [False]
    layout_called = [False]

    def _detect(*_a: object, **_kw: object) -> PageLayoutResult:
        layout_called[0] = True
        reg = LayoutRegion("table", 0.9, 50.0, 50.0, 550.0, 300.0)
        return PageLayoutResult((reg,), (reg,), (), ())

    def _fail_if_ocr_runs(*_a: object, **_kw: object) -> list[object]:
        ocr_called[0] = True
        return []

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda *_p: OrientationPrediction(0, 0, 0.99)),
    )
    monkeypatch.setattr(
        OpenCVBackend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(detect=_detect),
    )
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fail_if_ocr_runs)
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("slow_page.pdf"),
            warnings=[],
            pages=iter([PageImage(1, 0, img, 600, 400, "image")]),
        ),
    )

    def _cancel_after_layout() -> None:
        if layout_called[0]:
            raise _AbortNow("mid-page cancel")

    with pytest.raises(_AbortNow, match="mid-page cancel"):
        extract_tables(
            "slow_page.pdf",
            ExtractionConfig(device="cpu", ocr_lang="en", deskew=False, workers=1),
            backend=OpenCVBackend(),
            cancel_check=_cancel_after_layout,
        )
    assert layout_called[0] is True
    assert ocr_called[0] is False


def test_stage2_win_rec_and_orientation_probe_obey_cancel_check_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage-2 non-v6 RapidOCR (`rec_ocr=win_rec`), `_WhitePaddedCtcRecognizer`, and
    `_score_orientation_crops` must split >48 crops and honor `cancel_check` mid-page.
    """
    from types import SimpleNamespace

    import numpy as np

    from pdf_table_extractor.backends.opencv_backend import (
        OpenCVBackend,
        _WhitePaddedCtcRecognizer,
    )
    from pdf_table_extractor.languages import resolve_rapidocr_config

    class _AbortMidBatch(RuntimeError):
        pass

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    ar_cfg = resolve_rapidocr_config("ar")
    crops = [np.full((32, 120, 3), 255, dtype=np.uint8) for _ in range(100)]

    # 1. Stage-2 RapidOCR reuse (`rec_ocr=win_rec`) with 100 crops must split into <=48 chunks
    #    and invoke `cancel_check` between chunks rather than running one monolithic call.
    rec_batches: list[int] = []

    class _FakeWinRec:
        text_rec = object()

        def recognize_txt(self, batch: list[np.ndarray]) -> SimpleNamespace:
            rec_batches.append(len(batch))
            return SimpleNamespace(txts=["x"] * len(batch), scores=[0.95] * len(batch))

    def _abort_after_first_batch() -> None:
        if rec_batches:
            raise _AbortMidBatch("cancelled between rec batches")

    with (
        backend._extraction_options(cancel_check=_abort_after_first_batch),
        pytest.raises(_AbortMidBatch, match="cancelled between rec batches"),
    ):
        backend._recognize_crops_with_lang(crops, cfg, acc, ar_cfg, rec_ocr=_FakeWinRec())
    assert len(rec_batches) == 1
    assert rec_batches[0] <= 48

    # 2. _WhitePaddedCtcRecognizer.recognize_crops aborts between chunks on cancel_check.
    ctc_chunks = [0]
    white_rec = object.__new__(_WhitePaddedCtcRecognizer)
    white_rec.chars = ["<blank>", "א", " "]
    white_rec._input_name = "x"
    white_rec._outputs_probs = True

    class _FakeSession:
        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            ctc_chunks[0] += 1
            bsz = feed["x"].shape[0]
            probs = np.zeros((bsz, 4, 3), dtype=np.float32)
            probs[:, :, 1] = 1.0
            return [probs]

    white_rec._session = _FakeSession()
    white_crops = [np.full((32, 80, 3), 255, dtype=np.uint8) for _ in range(10)]
    with pytest.raises(_AbortMidBatch, match="ctc cancel"):
        white_rec.recognize_crops(
            white_crops,
            cancel_check=lambda: (
                (_ for _ in ()).throw(_AbortMidBatch("ctc cancel")) if ctc_chunks[0] >= 1 else None
            ),
        )
    assert ctc_chunks[0] == 1

    # 3. _score_orientation_crops checks cancel_check inside candidate loop.
    probed: list[str] = []
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["??"], [0.2]),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.backends.opencv_backend.list_installed_auto_probe_candidates",
        lambda **_kw: (["ar", "cyrillic", "he"], []),
    )

    def _fake_ori_probe(
        _crops: object, cand_code: str, *_a: object, **_kw: object
    ) -> tuple[float, int, object, str, list[str], list[float], object, list[int]]:
        probed.append(cand_code)
        return 0.2, 0, ar_cfg, "", [""], [0.2], None, []

    monkeypatch.setattr(backend, "_probe_candidate_rec", _fake_ori_probe)
    with (
        backend._extraction_options(
            cancel_check=lambda: (
                (_ for _ in ()).throw(_AbortMidBatch("ori cancel")) if probed else None
            )
        ),
        pytest.raises(_AbortMidBatch, match="ori cancel"),
    ):
        backend._score_orientation_crops(crops[:2], cfg, acc, ar_cfg, None, allow_auto_probe=True)
    assert probed == ["ar"]


def test_doc_ori_misrotation_fallback_isolates_auto_lang_state_from_sideways_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When doc_ori misrotates a page and OCR fails on the discarded sideways pass (tainting or
    locking AutoLangState), the upright 0° fallback must run with an untainted AutoLangState.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import OcrToken, PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    img = Image.new("RGB", (600, 800), (255, 255, 255))
    px = img.load()
    assert px is not None
    for y in range(100, 320, 4):
        for x in range(80, 520, 4):
            px[x, y] = (20, 20, 20)

    class _BothLayout:
        def detect(self, rgb: np.ndarray, *, score_threshold: float = 0.45) -> PageLayoutResult:
            _ = score_threshold
            w, h = rgb.shape[1], rgb.shape[0]
            reg = LayoutRegion("table", 0.9, 50.0, 60.0, float(w - 50), float(h - 60))
            return PageLayoutResult((reg,), (reg,), (), ())

    en_cfg = resolve_rapidocr_config("en")
    ar_cfg = resolve_rapidocr_config("ar")

    def _fake_ocr(
        _self: OpenCVBackend,
        page: PageImage,
        *_args: object,
        auto_state: AutoLangState | None = None,
        **_kwargs: object,
    ) -> list[OcrToken]:
        assert auto_state is not None
        if (page.width, page.height) == (800, 600):
            # Sideways pass fails and locks fallback English with uncertain=True, yielding 0 tables.
            auto_state.resolved = en_cfg
            auto_state.detected_code = "en"
            auto_state.locked = True
            auto_state.uncertain = True
            auto_state.failed_probe_pages += 3
            return []
        # Upright 0° pass must NOT see the locked/uncertain state from the discarded sideways pass!
        assert auto_state.locked is False
        assert auto_state.uncertain is False
        assert auto_state.failed_probe_pages == 0
        auto_state.resolved = ar_cfg
        auto_state.detected_code = "ar"
        auto_state.locked = True
        auto_state.uncertain = False
        return [
            OcrToken("المنتج", 90, 110, 200, 145, 0.98),
            OcrToken("السعر", 340, 110, 460, 145, 0.98),
            OcrToken("حاسوب", 90, 220, 220, 255, 0.97),
            OcrToken("1200", 340, 220, 460, 255, 0.97),
        ]

    monkeypatch.setattr(
        OpenCVBackend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(90, 270, 0.92)
        ),
    )
    monkeypatch.setattr(OpenCVBackend, "_get_layout_detector", lambda *_a, **_kw: _BothLayout())
    monkeypatch.setattr(OpenCVBackend, "_run_selective_page_ocr", _fake_ocr)
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("sideways_taint.pdf"),
            warnings=[],
            pages=iter([PageImage(1, 0, img, 600, 800, "image")]),
        ),
    )
    res = extract_tables(
        "sideways_taint.pdf",
        ExtractionConfig(device="cpu", ocr_lang="auto", auto_rotate=True, deskew=False, workers=1),
        backend=OpenCVBackend(),
    )
    assert res.rotated_pages == {}
    assert res.detected_ocr_lang == "ar"
    assert res.ocr_lang_uncertain is False
    assert len(res.groups) == 1


def test_post_probe_non_zero_empty_fallthrough_isolates_auto_lang_state_and_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When moderate-conf doc_ori rotates (270°) and orientation_probe flips to non-0° (90°)
    yielding 0 tables, `_finish_after_probe_rotation` must NOT taint `effective_auto` before the
    0° fallback runs, and `build_manifest` must serialize `ocr_lang_uncertain` when True.
    """
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.exporter import build_manifest
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import ExtractedTable, PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    img = Image.new("RGB", (600, 800), (255, 255, 255))
    px = img.load()
    assert px is not None
    for y in range(100, 320, 4):
        for x in range(80, 520, 4):
            px[x, y] = (20, 20, 20)

    en_cfg = resolve_rapidocr_config("en")
    ar_cfg = resolve_rapidocr_config("ar")
    backend = OpenCVBackend()

    monkeypatch.setattr(
        backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(90, 270, 0.76)
        ),
    )
    monkeypatch.setattr(
        backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda rgb, **_kw: PageLayoutResult(
                (LayoutRegion("table", 0.9, 50.0, 60.0, float(rgb.shape[1] - 50), 340.0),),
                (LayoutRegion("table", 0.9, 50.0, 60.0, float(rgb.shape[1] - 50), 340.0),),
                (),
                (),
            )
        ),
    )

    def _fake_extract_regions(
        work_page: PageImage,
        *_args: object,
        effective_auto: AutoLangState | None = None,
        **_kwargs: object,
    ) -> tuple[list[ExtractedTable], bool, int | None]:
        assert effective_auto is not None
        if work_page.rotation_angle == 270:
            # Moderate-conf rotated pass triggers 180° probe flip -> lands at 90° (non-0°).
            return [], True, 180
        if work_page.rotation_angle == 90:
            # Probe-rotated 90° pass fails and taints/locks its AutoLangState, yielding 0 tables.
            effective_auto.resolved = en_cfg
            effective_auto.detected_code = "en"
            effective_auto.locked = True
            effective_auto.uncertain = True
            effective_auto.failed_probe_pages += 3
            return [], True, None
        # 0° recovery pass must receive a completely untainted AutoLangState!
        assert work_page.rotation_angle == 0
        assert effective_auto.locked is False
        assert effective_auto.uncertain is False
        assert effective_auto.failed_probe_pages == 0
        effective_auto.resolved = ar_cfg
        effective_auto.detected_code = "ar"
        effective_auto.locked = True
        effective_auto.uncertain = False
        tbl = ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[["المنتج", "السعر"], ["حاسوب", "1200"]],
            bbox=None,
            backend="opencv",
        )
        return [tbl], True, None

    monkeypatch.setattr(backend, "_extract_layout_regions_and_grids", _fake_extract_regions)
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("post_probe_fallthrough.pdf"),
            warnings=[],
            pages=iter([PageImage(1, 0, img, 600, 800, "image")]),
        ),
    )
    res = extract_tables(
        "post_probe_fallthrough.pdf",
        ExtractionConfig(device="cpu", ocr_lang="auto", auto_rotate=True, deskew=False, workers=1),
        backend=backend,
    )
    assert res.rotated_pages == {}
    assert res.detected_ocr_lang == "ar"
    assert res.ocr_lang_uncertain is False
    assert len(res.groups) == 1
    assert "ocr_lang_uncertain" not in build_manifest(res)

    # Manifest parity when ocr_lang_uncertain is True.
    res.ocr_lang_uncertain = True
    assert build_manifest(res)["ocr_lang_uncertain"] is True


def test_auto_lang_rejects_sparse_candidate_hallucination_on_degraded_crops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse non-Latin hallucinations on severely degraded low-v6 crops must not lock or
    short-circuit AutoLangState, while mixed bilingual pages with <=3 low-v6 crops still lock.
    """
    import numpy as np

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    v6_cfg = resolve_rapidocr_config("en")
    he_cfg = resolve_rapidocr_config("he")
    ar_cfg = resolve_rapidocr_config("ar")
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    crops10 = [np.full((32, 160, 3), 255, dtype=np.uint8) for _ in range(10)]

    # 1. 10 degraded low-v6 crops where Hebrew only matches 3 noisy crops (median=0.75)
    #    while returning empty/low-conf noise on the other 7 crops (low-v6 median ~0.36 < 0.55).
    state = AutoLangState()
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: (["he"], []))
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda _crops, *_a, **_kw: (
            ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"][: len(_crops)],
            [0.30, 0.32, 0.34, 0.35, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48][: len(_crops)],
        ),
    )
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.75,
            10,
            he_cfg,
            "ן ן סי לייו ן ן",
            ["ן ן סי", "v", "", "", "לייו", "o", "", "7", "", "ן ן"],
            [0.52, 0.71, 0.0, 0.0, 0.75, 0.35, 0.0, 0.37, 0.45, 0.75],
            None,
            [0, 4, 9],
        ),
    )
    backend._auto_detect_and_recognize(crops10, cfg, acc, v6_cfg, None, state)
    assert state.locked is False
    assert state.uncertain is True
    assert state.detected_code is None

    # Clean Arabic page 2 can still probe and lock 'ar' cleanly.
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: (["ar"], []))
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda _crops, *_a, **_kw: (
            ["??", "??", "??", "100", "200"][: len(_crops)],
            [0.30, 0.32, 0.35, 0.96, 0.97][: len(_crops)],
        ),
    )
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.97,
            18,
            ar_cfg,
            "الإجمالي الكمية الفئة",
            ["الإجمالي", "الكمية", "الفئة", "100", "200"],
            [0.97, 0.98, 0.96, 0.99, 0.99],
            None,
            [0, 1, 2],
        ),
    )
    backend._auto_detect_and_recognize(crops10[:5], cfg, acc, v6_cfg, None, state)
    assert state.locked is True
    assert state.uncertain is False
    assert state.detected_code == "ar"

    # 2. Mixed bilingual table (3 low-v6 Hebrew headers + 7 numeric crops) still locks 'he'.
    mixed_state = AutoLangState()
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: (["he"], []))
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda _crops, *_a, **_kw: (
            ["??", "??", "??", "100", "200", "300", "400", "500", "600", "700"][: len(_crops)],
            [0.35, 0.40, 0.42, 0.96, 0.97, 0.98, 0.95, 0.96, 0.97, 0.98][: len(_crops)],
        ),
    )
    monkeypatch.setattr(
        backend,
        "_probe_candidate_rec",
        lambda *_a, **_kw: (
            0.95,
            11,
            he_cfg,
            "סהכ מחיר כמות",
            ["סהכ", "מחיר", "כמות", "100", "200", "300", "400", "500", "600", "700"],
            [0.95, 0.94, 0.96, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98],
            None,
            [0, 1, 2],
        ),
    )
    backend._auto_detect_and_recognize(crops10, cfg, acc, v6_cfg, None, mixed_state)
    assert mixed_state.locked is True
    assert mixed_state.uncertain is False
    assert mixed_state.detected_code == "he"

    # 3. High-conf sparse hallucination on an earlier candidate ('he' with score=0.92, chars=16
    #    on 3 lucky crops but empty on 7 low-v6 crops) must NOT short-circuit before 'ar' probes.
    sc_state = AutoLangState()
    probed_order: list[str] = []
    monkeypatch.setattr(
        ob, "list_installed_auto_probe_candidates", lambda **_kw: (["he", "ar"], [])
    )
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda _crops, *_a, **_kw: (
            ["??"] * len(_crops),
            [0.35] * len(_crops),
        ),
    )

    def _probe_sc(_crops: object, cand_code: str, *_a: object, **_kw: object) -> tuple[object, ...]:
        probed_order.append(cand_code)
        if cand_code == "he":
            return (
                0.92,
                16,
                he_cfg,
                "שלום עולם בדיקה",
                ["שלום עולם", "", "", "", "בדיקה", "", "", "", "", "שלום"],
                [0.92, 0.0, 0.0, 0.0, 0.91, 0.0, 0.0, 0.0, 0.0, 0.93],
                None,
                [0, 4, 9],
            )
        return (
            0.96,
            40,
            ar_cfg,
            "الإجمالي الكمية الفئة",
            ["الإجمالي"] * 10,
            [0.96] * 10,
            None,
            list(range(10)),
        )

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_sc)
    backend._auto_detect_and_recognize(crops10, cfg, acc, v6_cfg, None, sc_state)
    assert probed_order == ["he", "ar"]
    assert sc_state.locked is True
    assert sc_state.uncertain is False
    assert sc_state.detected_code == "ar"


def test_probe_can_fallback_zero_tables_does_not_rerun_superseded_orientation_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When moderate-confidence doc_ori (90°) triggers real probe_can_fallback (180°) yielding 0
    tables and upright 0° also yields 0 tables, zero-table fallback must NOT re-run on the
    superseded 90° orientation or double-count real OCR diagnostics.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    backend = OpenCVBackend()
    img = Image.new("RGB", (600, 800), (255, 255, 255))
    px = img.load()
    assert px is not None
    # Draw asymmetric ink markers so 90° (landscape 800x600) vs 180°/0° (portrait 600x800) are
    # non-blank and have distinct crop pixel values for boundary-level recognition.
    for y in range(100, 320, 4):
        for x in range(80, 520, 4):
            px[x, y] = (20, 20, 20)

    fallback_angles: list[int] = []
    orig_zero_fb = backend._extract_zero_table_borderless_fallback

    def _spy_zero_fb(work_page: PageImage, *args: Any, **kwargs: Any) -> list[Any]:
        fallback_angles.append(work_page.rotation_angle)
        return orig_zero_fb(work_page, *args, **kwargs)

    monkeypatch.setattr(backend, "_extract_zero_table_borderless_fallback", _spy_zero_fb)
    monkeypatch.setattr(
        backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(270, 90, 0.72)
        ),
    )

    # Landscape (800x600, i.e. 90° CW): emit a Table ROI so real `_extract_layout_regions_and_grids`
    # -> real `_dispatch_selective_ocr` -> real `_run_selective_page_ocr` -> real sideways probe
    # detects another 90° CW rotation (total 180°, `probe_can_fallback=True`).
    # Portrait (600x800, i.e. 180° and 0°): emit a large `code` ROI so zero-table fallback runs.
    def _fake_layout_detect(rgb: np.ndarray, **_kw: Any) -> PageLayoutResult:
        h, w = rgb.shape[:2]
        if w > h:
            reg = LayoutRegion("table", 0.85, 40.0, 40.0, float(w - 40), float(h - 40))
            return PageLayoutResult((reg,), (reg,), (), ())
        reg = LayoutRegion("code", 0.85, 40.0, 40.0, float(w - 40), float(h - 40))
        return PageLayoutResult((reg,), (), (), ())

    monkeypatch.setattr(
        backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(detect=_fake_layout_detect),
    )

    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr, boxes: [
            bgr[
                int(min(pt[1] for pt in bx)) : int(max(pt[1] for pt in bx)),
                int(min(pt[0] for pt in bx)) : int(max(pt[0] for pt in bx)),
            ]
            for bx in boxes
        ],
    )
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)

    def _fake_direct_det(_det_ocr: Any, bgr: np.ndarray, **_kw: Any) -> np.ndarray:
        rh, rw = bgr.shape[:2]
        if rw > rh:
            # 4 vertical boxes (bh > 1.35 * bw) on landscape 90° -> triggers sideways probe!
            return np.array(
                [
                    [[40, 30], [70, 30], [70, 210], [40, 210]],
                    [[110, 30], [140, 30], [140, 210], [110, 210]],
                    [[180, 30], [210, 30], [210, 210], [180, 210]],
                    [[250, 30], [280, 30], [280, 210], [250, 210]],
                ],
                dtype=np.float32,
            )
        # 3 horizontal boxes on portrait 180° / 0° -> < 4 tokens so zero-table fallback yields [].
        return np.array(
            [
                [[40, 40], [120, 40], [120, 68], [40, 68]],
                [[160, 40], [240, 40], [240, 68], [160, 68]],
                [[280, 40], [360, 40], [360, 68], [280, 68]],
            ],
            dtype=np.float32,
        )

    monkeypatch.setattr(ob, "_run_direct_text_det", _fake_direct_det)

    sideways_calls = [0]

    def _fake_rec(
        crop_list: list[np.ndarray], *_a: Any, **_kw: Any
    ) -> tuple[list[str], list[float]]:
        if len(crop_list) == 4:
            sideways_calls[0] += 1
            # First call is crops_90 (high score -> picks rotate_cw=90), second is crops_270 (low).
            if sideways_calls[0] == 1:
                return ["Header", "Amount", "Widget", "42.00"], [0.95, 0.94, 0.93, 0.96]
            return ["x", "?", "", ""], [0.20, 0.25, 0.0, 0.0]
        return ["A", "B", "C"][: len(crop_list)], [0.99, 0.99, 0.99][: len(crop_list)]

    monkeypatch.setattr(backend, "_recognize_crops_with_lang", _fake_rec)
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("probe_zero_fb.pdf"),
            warnings=[],
            pages=iter([PageImage(1, 0, img, 600, 800, "image")]),
        ),
    )
    res = extract_tables(
        "probe_zero_fb.pdf",
        ExtractionConfig(
            device="cpu",
            ocr_lang="en",
            layout="auto",
            borderless_tables=True,
            auto_rotate=True,
            deskew=False,
            workers=1,
        ),
        backend=backend,
    )
    assert res.groups == []
    assert fallback_angles == [180, 0]
    assert res.rotated_pages == {}
    assert res.ocr_invoked_pages == 1
    assert res.ocr_token_count == 3
    assert res.zero_table_fallback_pages == 1
    assert res.layout_label_counts == {"code": 1}


def test_real_orientation_probing_sideways_180_auto_probe_and_hybrid_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real `_maybe_detect_sideways_rotation`, `_score_orientation_crops` auto-probe,
    `_weighted_rec_score` empty-crop penalty (Medium #20), `_run_selective_page_ocr` 180° probe
    (both inside and outside `auto_state.lock`), and Category 3 hybrid `probe_can_fallback`.
    """
    from types import SimpleNamespace

    import cv2
    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import (
        AutoLangState,
        OpenCVBackend,
        _weighted_rec_score,
    )
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    backend = OpenCVBackend()
    acc = _cpu_acc()
    v6_cfg = resolve_rapidocr_config("en")
    ar_cfg = resolve_rapidocr_config("ar")
    cfg_auto = ExtractionConfig(device="cpu", ocr_lang="auto", auto_rotate=True, deskew=False)
    cfg_en = ExtractionConfig(device="cpu", ocr_lang="en", auto_rotate=True, deskew=False)

    # 1. Medium #20: `_weighted_rec_score` penalizes empty crops so 2 symmetric numeric tokens +
    #    10 dropped crops CANNOT outscore 12 readable upright crops.
    upright_score = _weighted_rec_score(["Amount"] * 12, [0.783] * 12)
    inverted_sparse = _weighted_rec_score(
        ["8008", "1001", *([""] * 10)],
        [0.95, 0.94, *([0.0] * 10)],
    )
    assert upright_score == pytest.approx(0.783, abs=1e-4)
    assert inverted_sparse < 0.35
    assert inverted_sparse < upright_score

    # 2. Real `_maybe_detect_sideways_rotation`: 90° vs 270°, min-score rejection, horizontal veto,
    #    and `_score_orientation_crops` auto-probe winner branch (candidate breaks at >= 0.90).
    work_rgb = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Paint distinctive marker at top of each vertical box so 90° CW vs 270° CW crops differ!
    vert_boxes = [
        np.array([[40, 30], [70, 30], [70, 210], [40, 210]], dtype=np.float32),
        np.array([[120, 30], [150, 30], [150, 210], [120, 210]], dtype=np.float32),
        np.array([[200, 30], [230, 30], [230, 210], [200, 210]], dtype=np.float32),
        np.array([[280, 30], [310, 30], [310, 210], [280, 210]], dtype=np.float32),
    ]
    for x1 in (40, 120, 200, 280):
        work_rgb[30:55, x1 : x1 + 30] = (10, 10, 10)  # dark band at top (y=30..55)
    bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)

    # After ROTATE_90_CLOCKWISE, top band moves to right edge (col >= -25);
    # after ROTATE_90_COUNTERCLOCKWISE, top band moves to left edge (col < 25).
    def _is_90_cw(crop: np.ndarray) -> bool:
        return float(crop[:, -20:].mean()) < float(crop[:, :20].mean())

    # 2a. 90° wins over 270°.
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            (["Header"] * len(crops), [0.91] * len(crops))
            if _is_90_cw(crops[0])
            else (["?"] * len(crops), [0.22] * len(crops))
        ),
    )
    probe_90: dict[str, Any] = {}
    assert (
        backend._maybe_detect_sideways_rotation(
            vert_boxes, work_rgb, bgr, cfg_en, acc, v6_cfg, None, probe_90
        )
        is True
    )
    assert probe_90 == {"rotate_cw": 90}

    # 2b. 270° wins over 90° (including auto-probe candidate branch breaking at >= 0.90!).
    probed_cands: list[str] = []
    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["ar", "cyrillic"], []),
    )
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (["?"] * len(crops), [0.20] * len(crops)),
    )

    def _fake_cand_probe(
        crops: list[np.ndarray], cand_code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed_cands.append(cand_code)
        if cand_code == "ar" and not _is_90_cw(crops[0]):
            return (
                0.94,
                20,
                ar_cfg,
                "المنتج",
                ["المنتج"] * len(crops),
                [0.94] * len(crops),
                None,
                list(range(len(crops))),
            )
        return 0.15, 0, ar_cfg, "", [""] * len(crops), [0.15] * len(crops), None, []

    monkeypatch.setattr(backend, "_probe_candidate_rec", _fake_cand_probe)
    probe_270: dict[str, Any] = {}
    auto_unlocked = AutoLangState()
    assert (
        backend._maybe_detect_sideways_rotation(
            vert_boxes, work_rgb, bgr, cfg_auto, acc, v6_cfg, auto_unlocked, probe_270
        )
        is True
    )
    assert probe_270 == {"rotate_cw": 270}
    # Interleaved paired probing tests "ar" on (90°, 270°) first -> 270° scores 0.94 >= 0.90
    # and breaks immediately without ever probing "cyrillic"; auto_state stays unlocked while
    # recording `probe_hint_script="ar"` to prioritize Arabic first on the next call.
    assert probed_cands == ["ar", "ar"]
    assert auto_unlocked.locked is False
    assert auto_unlocked.detected_code is None
    assert auto_unlocked.probe_hint_script == "ar"

    # 2c. Min-score rejection when both 90° and 270° are < _ORIENT_SIDEWAYS_MIN_SCORE (0.45).
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (["x"] * len(crops), [0.30] * len(crops)),
    )
    probe_reject: dict[str, Any] = {}
    assert (
        backend._maybe_detect_sideways_rotation(
            vert_boxes, work_rgb, bgr, cfg_en, acc, v6_cfg, None, probe_reject
        )
        is False
    )
    assert probe_reject == {}

    # 2d. Horizontal-dominant boxes veto sideways detection immediately.
    horiz_boxes = [
        np.array(
            [[40, 40 + i * 60], [260, 40 + i * 60], [260, 72 + i * 60], [40, 72 + i * 60]],
            dtype=np.float32,
        )
        for i in range(4)
    ]
    probe_horiz: dict[str, Any] = {}
    assert (
        backend._maybe_detect_sideways_rotation(
            horiz_boxes, work_rgb, bgr, cfg_en, acc, v6_cfg, None, probe_horiz
        )
        is False
    )
    assert probe_horiz == {}

    # 3. Real `_run_selective_page_ocr(..., orientation_probe={})` 180° probe:
    #    paint dark band at bottom of each horizontal box so upright vs 180°-rotated crops differ!
    h_img = np.full((600, 800, 3), 255, dtype=np.uint8)
    for i in range(4):
        y1 = 40 + i * 60
        h_img[y1 + 20 : y1 + 32, 40:260] = (15, 15, 15)  # dark strip along bottom edge
    h_page = PageImage(1, 0, Image.fromarray(h_img), 800, 600, "image")
    grid = DetectedGrid(20, 20, 400, 340, (20, 100, 180, 260, 340), (20, 400))

    def _is_rotated_180(crop: np.ndarray) -> bool:
        return float(crop[:10, :].mean()) < float(crop[-10:, :].mean())

    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr_arr, boxes: [
            bgr_arr[
                int(min(pt[1] for pt in bx)) : int(max(pt[1] for pt in bx)),
                int(min(pt[0] for pt in bx)) : int(max(pt[0] for pt in bx)),
            ]
            for bx in boxes
        ],
    )
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(
        ob,
        "_run_direct_text_det",
        lambda *_a, **_kw: np.array(horiz_boxes, dtype=np.float32),
    )
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: ([], []))

    # 3a. Inside `auto_state.lock`: upside-down crops score low, 180° scores 0.94 -> sets 180 and
    #     returns [] WITHOUT tainting `auto_state`!
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            (["Invoice", "Amount", "Widget", "42.00"][: len(crops)], [0.94] * len(crops))
            if _is_rotated_180(crops[0])
            else (["?x", "??", "", ""][: len(crops)], [0.35, 0.30, 0.0, 0.0][: len(crops)])
        ),
    )
    probe_180_lock: dict[str, Any] = {}
    untainted_auto = AutoLangState()
    toks_180_lock = backend._run_selective_page_ocr(
        h_page,
        cfg_auto,
        acc,
        v6_cfg,
        bordered_grids=[grid],
        detect_borderless=False,
        auto_state=untainted_auto,
        orientation_probe=probe_180_lock,
    )
    assert toks_180_lock == []
    assert probe_180_lock == {"rotate_cw": 180}
    assert untainted_auto.locked is False
    assert untainted_auto.uncertain is False
    assert untainted_auto.failed_probe_pages == 0
    assert untainted_auto.detected_code is None

    # 3b. Outside `auto_state.lock` (locked `auto_state`): enforces 180° margin & min-score AND
    #     rejects sparse numeric flips (Medium #20).
    locked_auto = AutoLangState(resolved=v6_cfg, detected_code="en", locked=True, uncertain=False)
    # Margin too narrow (sa=0.72, sb=0.80 -> diff 0.08 <= 0.10): must NOT flip.
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            (["Invoice"] * len(crops), [0.80] * len(crops))
            if _is_rotated_180(crops[0])
            else (["Invoice"] * len(crops), [0.72] * len(crops))
        ),
    )
    probe_narrow: dict[str, Any] = {}
    toks_narrow = backend._run_selective_page_ocr(
        h_page,
        cfg_auto,
        acc,
        v6_cfg,
        bordered_grids=[grid],
        detect_borderless=False,
        auto_state=locked_auto,
        orientation_probe=probe_narrow,
    )
    assert probe_narrow == {}
    assert len(toks_narrow) == 4

    # Medium #20 live through `_run_selective_page_ocr`: upright reads 4/4 @ 0.78 while 180° reads
    # only 1/4 symmetric token ("8008") @ 0.96 + 3 empty crops -> must NOT flip!
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            (["8008", "", "", ""][: len(crops)], [0.96, 0.0, 0.0, 0.0][: len(crops)])
            if _is_rotated_180(crops[0])
            else (["Invoice", "Amount", "Widget", "42.00"][: len(crops)], [0.78] * len(crops))
        ),
    )
    probe_sparse_reject: dict[str, Any] = {}
    toks_sparse = backend._run_selective_page_ocr(
        h_page,
        cfg_auto,
        acc,
        v6_cfg,
        bordered_grids=[grid],
        detect_borderless=False,
        auto_state=locked_auto,
        orientation_probe=probe_sparse_reject,
    )
    assert probe_sparse_reject == {}
    assert len(toks_sparse) == 4

    # Clear margin outside lock (sa=0.35, sb=0.93): flips 180° cleanly.
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            (["Invoice"] * len(crops), [0.93] * len(crops))
            if _is_rotated_180(crops[0])
            else (["??"] * len(crops), [0.35] * len(crops))
        ),
    )
    probe_180_out: dict[str, Any] = {}
    toks_180_out = backend._run_selective_page_ocr(
        h_page,
        cfg_auto,
        acc,
        v6_cfg,
        bordered_grids=[grid],
        detect_borderless=False,
        auto_state=locked_auto,
        orientation_probe=probe_180_out,
    )
    assert toks_180_out == []
    assert probe_180_out == {"rotate_cw": 180}

    # 4. Hybrid Category 3 `probe_can_fallback`: moderate doc_ori rotates 90°, OCR probe rotates
    #    another 90° (-> 180°, 0 tables), then 0° verification recovers the original hybrid table.
    hyb_backend = OpenCVBackend()
    hyb_img = Image.new("RGB", (600, 800), (255, 255, 255))
    hpx = hyb_img.load()
    assert hpx is not None
    for y in range(100, 320, 4):
        for x in range(80, 520, 4):
            hpx[x, y] = (20, 20, 20)
    hyb_page = PageImage(
        page_number=1,
        image_index=0,
        image=hyb_img,
        width=600,
        height=800,
        source_mode="render",
        has_native_text=True,
        native_tokens=(OcrToken("BATES-001", 40.0, 740.0, 160.0, 765.0, 1.0),),
        has_raster_scan=True,
    )
    monkeypatch.setattr(
        hyb_backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(270, 90, 0.72)
        ),
    )

    def _hyb_layout_detect(rgb: np.ndarray, **_kw: Any) -> PageLayoutResult:
        rh, rw = rgb.shape[:2]
        if rw > rh:
            # 90° landscape: table ROI triggers sideways probe -> +90° (total 180°).
            reg = LayoutRegion("table", 0.85, 50.0, 50.0, float(rw - 50), float(rh - 50))
            return PageLayoutResult((reg,), (reg,), (), ())
        # Initial 0° & rotated 180°: table ROI; 0° succeeds on fallback while 180° yields 0 tables.
        reg = LayoutRegion("table", 0.90, 60.0, 90.0, 520.0, 320.0)
        return PageLayoutResult((reg,), (reg,), (), ())

    monkeypatch.setattr(
        hyb_backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(detect=_hyb_layout_detect),
    )
    monkeypatch.setattr(hyb_backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)

    det_calls_hyb = [0]

    def _hyb_direct_det(_det: Any, bgr_arr: np.ndarray, **_kw: Any) -> np.ndarray:
        _ = bgr_arr
        det_calls_hyb[0] += 1
        if det_calls_hyb[0] == 1:
            # 90° rotated pass: 4 vertical boxes -> sideways probe chooses +90° (total 180°).
            return np.array(
                [
                    [[40, 30], [70, 30], [70, 210], [40, 210]],
                    [[110, 30], [140, 30], [140, 210], [110, 210]],
                    [[180, 30], [210, 30], [210, 210], [180, 210]],
                    [[250, 30], [280, 30], [280, 210], [250, 210]],
                ],
                dtype=np.float32,
            )
        if det_calls_hyb[0] == 2:
            # 180° post-probe pass yields 0 boxes -> triggers `probe_can_fallback` to 0°!
            return np.empty((0, 4, 2), dtype=np.float32)
        # 0° verification pass extracts a clean 2x2 table inside the padded ROI.
        return np.array(
            [
                [[30, 20], [140, 20], [140, 50], [30, 50]],
                [[260, 20], [380, 20], [380, 50], [260, 50]],
                [[30, 120], [150, 120], [150, 150], [30, 150]],
                [[260, 120], [380, 120], [380, 150], [260, 150]],
            ],
            dtype=np.float32,
        )

    monkeypatch.setattr(ob, "_run_direct_text_det", _hyb_direct_det)

    hyb_rec_calls = [0]

    def _hyb_rec(
        crop_list: list[np.ndarray], *_a: Any, **_kw: Any
    ) -> tuple[list[str], list[float]]:
        hyb_rec_calls[0] += 1
        if hyb_rec_calls[0] == 1:
            return ["Header", "Total", "Item", "99.00"], [0.95, 0.94, 0.93, 0.96]
        if hyb_rec_calls[0] == 2:
            return ["?", "", "", ""], [0.15, 0.0, 0.0, 0.0]
        return ["Item", "Total", "Widget", "42.00"][: len(crop_list)], [0.98] * len(crop_list)

    monkeypatch.setattr(hyb_backend, "_recognize_crops_with_lang", _hyb_rec)
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("hybrid_probe_fb.pdf"),
            warnings=[],
            pages=iter([hyb_page]),
        ),
    )
    res_hyb = extract_tables(
        "hybrid_probe_fb.pdf",
        ExtractionConfig(
            device="cpu",
            ocr_lang="en",
            layout="auto",
            auto_rotate=True,
            deskew=False,
            workers=1,
        ),
        backend=hyb_backend,
    )
    assert res_hyb.rotated_pages == {}
    assert len(res_hyb.groups) == 1
    assert res_hyb.groups[0].csv_rows() == [["Item", "Total"], ["Widget", "42.00"]]


def test_uncertain_orientation_180_probe_on_empty_borderless_and_upright_zero_table_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #12:
    (a) `_run_selective_page_ocr` runs the 180° probe on `all_det_boxes` (>= 3 horizontal boxes)
        BEFORE returning `[]` when uncropped `detect_borderless_tables` returns `[]`.
    (b) `_run_ocr_orientation_fallback` invokes `_extract_zero_table_borderless_fallback` when
        `doc_ori < 0.70`, `rot_cw is None`, and full-page borderless detection yields `[]`.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    # Part (a): Upside-down borderless scan where uncropped `detect_borderless_tables` returns [].
    backend = OpenCVBackend()
    h_img = np.full((600, 800, 3), 255, dtype=np.uint8)
    for i in range(4):
        y1 = 40 + i * 70
        h_img[y1 + 20 : y1 + 32, 60:320] = (15, 15, 15)
    page = PageImage(1, 0, Image.fromarray(h_img), 800, 600, "image")
    horiz_boxes = np.array(
        [
            [[60, 40 + i * 70], [320, 40 + i * 70], [320, 72 + i * 70], [60, 72 + i * 70]]
            for i in range(4)
        ],
        dtype=np.float32,
    )

    def _is_rot180(crop: np.ndarray) -> bool:
        return float(crop[:10, :].mean()) < float(crop[-10:, :].mean())

    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr_arr, boxes: [
            bgr_arr[
                int(min(pt[1] for pt in bx)) : int(max(pt[1] for pt in bx)),
                int(min(pt[0] for pt in bx)) : int(max(pt[0] for pt in bx)),
            ]
            for bx in boxes
        ],
    )
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(ob, "_run_direct_text_det", lambda *_a, **_kw: horiz_boxes)
    monkeypatch.setattr(ob, "detect_borderless_tables", lambda *_a, **_kw: [])
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: ([], []))
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            (["Receipt", "Coffee", "Total", "$12.50"][: len(crops)], [0.95] * len(crops))
            if _is_rot180(crops[0])
            else (["?x", "", "?", ""][: len(crops)], [0.30, 0.0, 0.25, 0.0][: len(crops)])
        ),
    )

    probe_a: dict[str, Any] = {}
    auto_a = AutoLangState()
    toks_a = backend._run_selective_page_ocr(
        page,
        ExtractionConfig(device="cpu", ocr_lang="auto", borderless_tables=True, auto_rotate=True),
        _cpu_acc(),
        resolve_rapidocr_config("auto"),
        bordered_grids=[],
        detect_borderless=True,
        auto_state=auto_a,
        orientation_probe=probe_a,
    )
    assert toks_a == []
    assert probe_a == {"rotate_cw": 180}
    assert auto_a.locked is False

    # Upright page where uncropped `detect_borderless_tables` returns [] short-circuits cleanly.
    rec_calls_upright = [0]

    def _upright_rec(
        crops: list[np.ndarray], *_a: Any, **_kw: Any
    ) -> tuple[list[str], list[float]]:
        rec_calls_upright[0] += 1
        return ["Receipt", "Coffee", "Total", "$12.50"][: len(crops)], [0.95] * len(crops)

    monkeypatch.setattr(backend, "_recognize_crops_with_lang", _upright_rec)
    probe_upright: dict[str, Any] = {}
    assert (
        backend._run_selective_page_ocr(
            page,
            ExtractionConfig(device="cpu", ocr_lang="en", borderless_tables=True, auto_rotate=True),
            _cpu_acc(),
            resolve_rapidocr_config("en"),
            bordered_grids=[],
            detect_borderless=True,
            orientation_probe=probe_upright,
        )
        == []
    )
    assert probe_upright == {}
    assert rec_calls_upright[0] == 1  # short-circuited after sa >= 0.82 without scoring 180°

    # Part (b): Upright 0° borderless receipt with doc_ori confidence 0.69 (< 0.70) and
    #           layout_res.tables == [] extracts via `_extract_zero_table_borderless_fallback`.
    fb_backend = OpenCVBackend()
    # Restore real detect_borderless_tables from cv_tables for Part (b).
    from pdf_table_extractor.cv_tables import detect_borderless_tables as real_detect_borderless

    monkeypatch.setattr(ob, "detect_borderless_tables", real_detect_borderless)
    receipt_img = Image.new("RGB", (600, 800), (255, 255, 255))
    rpx = receipt_img.load()
    assert rpx is not None
    for y in range(100, 420, 4):
        for x in range(80, 520, 4):
            rpx[x, y] = (20, 20, 20)
    receipt_page = PageImage(1, 0, receipt_img, 600, 800, "image")

    monkeypatch.setattr(
        fb_backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda *_p: OrientationPrediction(0, 0, 0.69)),
    )
    monkeypatch.setattr(
        fb_backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult(
                (LayoutRegion("code", 0.88, 50.0, 80.0, 550.0, 480.0),),
                (),
                (),
                (),
            )
        ),
    )
    monkeypatch.setattr(fb_backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)

    # Full-page OCR (crop_box=None, shape 800x600) finds 3 horizontal non-tabular boxes (no
    # full-page borderless table, upright sa=0.95 -> rot_cw=None), whereas zero-table fallback's
    # cropped ROI (crop_box around `code` block) extracts a clean 4-row 2-col receipt!
    def _receipt_det(_det: Any, bgr_arr: np.ndarray, **_kw: Any) -> np.ndarray:
        rh, rw = bgr_arr.shape[:2]
        if rw == 600 and rh == 800:
            return np.array(
                [
                    [[60, 40], [320, 40], [320, 70], [60, 70]],
                    [[60, 120], [320, 120], [320, 150], [60, 150]],
                    [[60, 200], [320, 200], [320, 230], [60, 230]],
                ],
                dtype=np.float32,
            )
        return np.array(
            [
                [[30, 30], [180, 30], [180, 55], [30, 55]],
                [[340, 30], [450, 30], [450, 55], [340, 55]],
                [[30, 100], [190, 100], [190, 125], [30, 125]],
                [[340, 100], [450, 100], [450, 125], [340, 125]],
                [[30, 170], [180, 170], [180, 195], [30, 195]],
                [[340, 170], [450, 170], [450, 195], [340, 195]],
                [[30, 240], [170, 240], [170, 265], [30, 265]],
                [[340, 240], [450, 240], [450, 265], [340, 265]],
            ],
            dtype=np.float32,
        )

    monkeypatch.setattr(ob, "_run_direct_text_det", _receipt_det)
    monkeypatch.setattr(
        fb_backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            ["Item", "Price", "Coffee", "$4.50", "Muffin", "$3.25", "Total", "$7.75"][: len(crops)],
            [0.97] * len(crops),
        ),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("low_ori_receipt.pdf"),
            warnings=[],
            pages=iter([receipt_page]),
        ),
    )
    res_fb = extract_tables(
        "low_ori_receipt.pdf",
        ExtractionConfig(
            device="cpu",
            ocr_lang="en",
            layout="auto",
            borderless_tables=True,
            auto_rotate=True,
            deskew=False,
            workers=1,
        ),
        backend=fb_backend,
    )
    assert res_fb.rotated_pages == {}
    assert res_fb.zero_table_fallback_pages == 1
    assert len(res_fb.groups) == 1
    assert res_fb.groups[0].csv_rows() == [
        ["Item", "Price"],
        ["Coffee", "$4.50"],
        ["Muffin", "$3.25"],
        ["Total", "$7.75"],
    ]


def test_signal0_native_text_hint_requires_dominant_ratio_and_prioritizes_low_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #13: Signal 0 (`native_text_hint`) requires dominant non-v6 alpha ratio >= 0.35
    before hard-locking; low-ratio hits (4 Greek SI symbols or BOMs or a short foreign name)
    never hard-lock English/European/CJK pages and instead only prioritize `core_cands`.
    """
    import numpy as np

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    v6_cfg = resolve_rapidocr_config("en")
    el_cfg = resolve_rapidocr_config("el")
    ru_cfg = resolve_rapidocr_config("ru")
    crops = [np.full((32, 120, 3), 255, dtype=np.uint8) for _ in range(4)]

    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["ar", "cyrillic", "el"], []),
    )

    # 1. English engineering text with 4 Greek SI symbols must NOT hard-lock "el"!
    used_langs: list[Any] = []

    def _rec_en_v6(
        crop_list: list[np.ndarray], _c: Any, _a: Any, resolved: Any, **_kw: Any
    ) -> tuple[list[str], list[float]]:
        used_langs.append(resolved.lang_rec)
        return ["Voltage", "Current", "Power", "42.5 W"][: len(crop_list)], [0.96] * len(crop_list)

    monkeypatch.setattr(backend, "_recognize_crops_with_lang", _rec_en_v6)
    st_si = AutoLangState()
    backend._auto_detect_and_recognize(
        crops,
        cfg,
        acc,
        v6_cfg,
        None,
        st_si,
        native_text_hint=(
            "Voltage drop ΔV across load R1 = 4.7 MΩ with leakage current 12 μA "
            "and total sum ΣP = 42.5 W"
        ),
    )
    assert st_si.locked is True
    assert st_si.detected_code == "en"
    assert used_langs == [v6_cfg.lang_rec]

    # 2. Text containing 4 UTF-8 BOMs (`\ufeff`) must NOT lock "ar"!
    st_bom = AutoLangState()
    backend._auto_detect_and_recognize(
        crops,
        cfg,
        acc,
        v6_cfg,
        None,
        st_bom,
        native_text_hint="AB \ufeff\ufeff\ufeff\ufeff",
    )
    assert st_bom.locked is True
    assert st_bom.detected_code == "en"

    # 3. Low-ratio non-v6 name in English boilerplate promotes that script to core_cands[0] when
    #    v6 scores low on the actual raster table crops (Case C probing).
    probed_order: list[str] = []
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crop_list, _c, _a, _r, **_kw: (
            ["?", "x", "", "1"][: len(crop_list)],
            [0.30, 0.25, 0.0, 0.40][: len(crop_list)],
        ),
    )

    def _probe_order(
        crop_list: list[np.ndarray], cand_code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed_order.append(cand_code)
        if cand_code == "el":
            return (
                0.95,
                20,
                el_cfg,
                "Τιμή Ποσότητα Σύνολο",
                ["Τιμή", "Ποσότητα", "Σύνολο", "100"][: len(crop_list)],
                [0.95] * len(crop_list),
                None,
                [0, 1, 2],
            )
        return 0.20, 0, ru_cfg, "", [""] * len(crop_list), [0.2] * len(crop_list), None, []

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_order)
    st_prio = AutoLangState()
    backend._auto_detect_and_recognize(
        crops,
        cfg,
        acc,
        v6_cfg,
        None,
        st_prio,
        native_text_hint="Quarterly Financial Report Prepared By Νίκος For Board Review",
    )
    assert probed_order == ["el"]  # promoted ahead of "ar" and "cyrillic" and short-circuited!
    assert st_prio.locked is True
    assert st_prio.detected_code == "el"

    # 4. Dominant non-v6 native text (>= 35% alpha ratio, ignoring digits) STILL hard-locks at 0 ms!
    s0_langs: list[Any] = []

    def _rec_dom(
        crop_list: list[np.ndarray], _c: Any, _a: Any, resolved: Any, **_kw: Any
    ) -> tuple[list[str], list[float]]:
        s0_langs.append(resolved.lang_rec)
        return ["Сумма"] * len(crop_list), [0.96] * len(crop_list)

    monkeypatch.setattr(backend, "_recognize_crops_with_lang", _rec_dom)
    st_dom = AutoLangState()
    backend._auto_detect_and_recognize(
        crops,
        cfg,
        acc,
        v6_cfg,
        None,
        st_dom,
        native_text_hint="2026-01-01 100.00 200.00 Сумма Итого",
    )
    assert st_dom.locked is True
    assert st_dom.detected_code == "ru"
    assert s0_langs == [ru_cfg.lang_rec]


def test_orig_page_verification_clones_auto_state_and_cannot_poison_rot_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #14: 0° verification of a `doc_ori`-rotated page clones `effective_auto` so OCR on
    mis-oriented `orig_page` can never poison or override `rot_fallback`'s true script lock.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import ExtractedTable, PageImage

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(
        device="cpu",
        ocr_lang="auto",
        auto_rotate=True,
        borderless_tables=True,
        deskew=False,
    )
    en_cfg = resolve_rapidocr_config("en")
    he_cfg = resolve_rapidocr_config("he")

    img = Image.new("RGB", (600, 800), (255, 255, 255))
    px = img.load()
    assert px is not None
    for y in range(100, 320, 4):
        for x in range(80, 520, 4):
            px[x, y] = (20, 20, 20)
    page = PageImage(1, 0, img, 600, 800, "image")

    monkeypatch.setattr(
        backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(90, 270, 0.92)
        ),
    )
    monkeypatch.setattr(
        backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda rgb, **_kw: PageLayoutResult(
                (
                    LayoutRegion(
                        "text", 0.85, 40.0, 40.0, float(rgb.shape[1] - 40), float(rgb.shape[0] - 40)
                    ),
                ),
                (),
                (),
                (),
            )
        ),
    )

    # Mis-oriented `orig_page` (angle 0) locks its passed `effective_auto` to "en" (uncertain=True)
    # and returns [] (0 tables). Upright `work_page` (angle 270) then runs `rot_fallback` and
    # locks its tentative auto_state to "he" (uncertain=False) while extracting the real table!
    def _fake_extract_regions(
        work_page: PageImage,
        *_a: Any,
        effective_auto: AutoLangState | None = None,
        **_kw: Any,
    ) -> tuple[list[ExtractedTable], bool, int | None]:
        if work_page.rotation_angle == 0 and effective_auto is not None:
            effective_auto.resolved = en_cfg
            effective_auto.detected_code = "en"
            effective_auto.locked = True
            effective_auto.uncertain = True
            effective_auto.failed_probe_pages = 3
            return [], True, None
        return [], False, None

    def _fake_zero_fallback(
        work_page: PageImage,
        *_a: Any,
        effective_auto: AutoLangState | None = None,
        **_kw: Any,
    ) -> list[ExtractedTable]:
        if work_page.rotation_angle == 270:
            assert effective_auto is not None
            assert effective_auto.locked is False
            effective_auto.resolved = he_cfg
            effective_auto.detected_code = "he"
            effective_auto.locked = True
            effective_auto.uncertain = False
            return [
                ExtractedTable(
                    page_number=1,
                    table_index_on_page=1,
                    rows=[["פריט", "סכום"], ["מחשב", "1200"]],
                )
            ]
        return []

    monkeypatch.setattr(backend, "_extract_layout_regions_and_grids", _fake_extract_regions)
    monkeypatch.setattr(backend, "_extract_zero_table_borderless_fallback", _fake_zero_fallback)

    shared_auto = AutoLangState()
    tables, used_native = backend._extract_scanned_with_layout(
        page,
        cfg,
        acc,
        allow_ocr=True,
        resolved_lang=None,
        is_rtl=None,
        effective_auto=shared_auto,
        preprocess=False,
        layout_used=[False],
    )
    assert used_native is False
    assert len(tables) == 1
    assert tables[0].rows == [["פריט", "סכום"], ["מחשב", "1200"]]
    assert shared_auto.locked is True
    assert shared_auto.detected_code == "he"
    assert shared_auto.uncertain is False

    # Mirror check: when `orig_page` DOES extract a table, its cloned `orig_auto` IS committed.
    def _fake_extract_orig_wins(
        work_page: PageImage,
        *_a: Any,
        effective_auto: AutoLangState | None = None,
        **_kw: Any,
    ) -> tuple[list[ExtractedTable], bool, int | None]:
        if work_page.rotation_angle == 0 and effective_auto is not None:
            effective_auto.resolved = he_cfg
            effective_auto.detected_code = "he"
            effective_auto.locked = True
            effective_auto.uncertain = False
            return (
                [
                    ExtractedTable(
                        page_number=1, table_index_on_page=1, rows=[["א", "ב"], ["1", "2"]]
                    )
                ],
                True,
                None,
            )
        return [], False, None

    monkeypatch.setattr(backend, "_extract_layout_regions_and_grids", _fake_extract_orig_wins)
    shared_auto_orig = AutoLangState()
    orig_tables, _ = backend._extract_scanned_with_layout(
        page,
        cfg,
        acc,
        allow_ocr=True,
        resolved_lang=None,
        is_rtl=None,
        effective_auto=shared_auto_orig,
        preprocess=False,
        layout_used=[False],
    )
    assert len(orig_tables) == 1
    assert shared_auto_orig.locked is True
    assert shared_auto_orig.detected_code == "he"
    assert shared_auto_orig.uncertain is False
    _ = np  # keep import symmetry explicit


def test_category3_hybrid_zero_table_fallback_diagnostics_and_native_deskew_shortcircuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #15 & Low #14:
    - (a) Category 3 hybrid page with sparse native Bates stamp + scanned borderless receipt runs
          `_extract_zero_table_borderless_fallback` and reports `ocr_pages == 1`.
    - (b) Category 3 0° fallback succeeding via native text restores `orig_layout` diagnostics,
          clears discarded rotated `ocr_invoked`/`ocr_token_count`/`rotated_pages`, and counts as
          `native_text_pages == 1`.
    - (c) Category 3 0° fallback running OCR with 0 tables clears stale `rotated_pages`.
    - (d) Low #14: `text_source="native"` on a deskewed hybrid scan short-circuits without calling
          `doc_ori` or `LayoutDetector` and reports `native_text_pages == 1`, `ocr_pages == 0`.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.cv_tables import OcrToken
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    def _make_ink_img(w: int = 600, h: int = 800) -> Image.Image:
        im = Image.new("RGB", (w, h), (255, 255, 255))
        p = im.load()
        assert p is not None
        for y in range(100, 320, 4):
            for x in range(80, 520, 4):
                p[x, y] = (20, 20, 20)
        return im

    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr_arr, boxes: [bgr_arr[0:24, 0:80] for _ in range(len(boxes))],
    )

    # (a) Category 3 hybrid page with 1 Bates stamp + scanned 2-col receipt (layout_res.tables==[])
    #     invokes `_extract_zero_table_borderless_fallback` and sets `used_native=False`.
    b_a = OpenCVBackend()
    hyb_receipt = PageImage(
        page_number=1,
        image_index=0,
        image=_make_ink_img(600, 800),
        width=600,
        height=800,
        source_mode="render",
        has_native_text=True,
        native_tokens=(OcrToken("BATES-0042", 20.0, 750.0, 140.0, 775.0, 1.0),),
        has_raster_scan=True,
    )
    monkeypatch.setattr(
        b_a,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda *_p: OrientationPrediction(0, 0, 0.96)),
    )
    monkeypatch.setattr(
        b_a,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult(
                (LayoutRegion("code", 0.90, 50.0, 80.0, 550.0, 460.0),),
                (),
                (),
                (),
            )
        ),
    )
    monkeypatch.setattr(b_a, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(
        ob,
        "_run_direct_text_det",
        lambda *_a, **_kw: np.array(
            [
                [[30, 30], [180, 30], [180, 55], [30, 55]],
                [[340, 30], [450, 30], [450, 55], [340, 55]],
                [[30, 100], [190, 100], [190, 125], [30, 125]],
                [[340, 100], [450, 100], [450, 125], [340, 125]],
                [[30, 170], [180, 170], [180, 195], [30, 195]],
                [[340, 170], [450, 170], [450, 195], [340, 195]],
            ],
            dtype=np.float32,
        ),
    )
    monkeypatch.setattr(
        b_a,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (
            ["Item", "Price", "Tea", "$3.00", "Cake", "$5.50"][: len(crops)],
            [0.97] * len(crops),
        ),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("cat3_receipt.pdf"),
            warnings=[],
            pages=iter([hyb_receipt]),
        ),
    )
    res_a = extract_tables(
        "cat3_receipt.pdf",
        ExtractionConfig(
            device="cpu",
            ocr_lang="en",
            layout="auto",
            borderless_tables=True,
            deskew=False,
            workers=1,
        ),
        backend=b_a,
    )
    assert len(res_a.groups) == 1
    assert res_a.groups[0].csv_rows() == [["Item", "Price"], ["Tea", "$3.00"], ["Cake", "$5.50"]]
    assert res_a.ocr_pages == 1
    assert res_a.native_text_pages == 0
    assert res_a.zero_table_fallback_pages == 1
    assert res_a.ocr_invoked_pages == 1

    # (b) Category 3 misrotated by doc_ori where rotated pass ran OCR (0 tables) and 0° fallback
    #     succeeds via native text: diagnostics & layout_label_counts reflect ONLY orig_page!
    b_b = OpenCVBackend()
    # Native tokens form a 3-col 2-row table inside orig_layout's `table` region, while we make
    # `_roi_has_native_population` False only for initial check? Even cleaner: 2x2 table with 4
    # native tokens inside a promoted text ROI (`layout_res.tables == ()` on 0° -> so
    # `has_native_populated_table=False`, doc_ori rotates 270°, rotated pass runs OCR on a `table`
    # region returning 0 tables, then 0° verification extracts via native text on promoted ROI!).
    native_tbl_tokens = (
        OcrToken("Col1", 80.0, 120.0, 160.0, 145.0, 1.0),
        OcrToken("Col2", 260.0, 120.0, 340.0, 145.0, 1.0),
        OcrToken("Col3", 440.0, 120.0, 520.0, 145.0, 1.0),
        OcrToken("A1", 80.0, 190.0, 160.0, 215.0, 1.0),
        OcrToken("B1", 260.0, 190.0, 340.0, 215.0, 1.0),
        OcrToken("C1", 440.0, 190.0, 520.0, 215.0, 1.0),
        OcrToken("A2", 80.0, 260.0, 160.0, 285.0, 1.0),
        OcrToken("B2", 260.0, 260.0, 340.0, 285.0, 1.0),
        OcrToken("C2", 440.0, 260.0, 520.0, 285.0, 1.0),
    )
    hyb_native_recover = PageImage(
        page_number=1,
        image_index=0,
        image=_make_ink_img(600, 800),
        width=600,
        height=800,
        source_mode="render",
        has_native_text=True,
        native_tokens=native_tbl_tokens,
        has_raster_scan=True,
    )
    monkeypatch.setattr(
        b_b,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(90, 270, 0.92)
        ),
    )
    orig_text_reg = LayoutRegion("text", 0.85, 60.0, 100.0, 540.0, 310.0)
    rot_table_reg = LayoutRegion("table", 0.88, 60.0, 60.0, 740.0, 540.0)
    monkeypatch.setattr(
        b_b,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda rgb, **_kw: (
                PageLayoutResult((rot_table_reg,), (rot_table_reg,), (), ())
                if rgb.shape[1] > rgb.shape[0]
                else PageLayoutResult((orig_text_reg,), (), (), ())
            )
        ),
    )
    monkeypatch.setattr(
        ob,
        "_find_promoted_borderless_rois",
        lambda gray, lres, _pics: [orig_text_reg] if not lres.tables else [],
    )
    monkeypatch.setattr(b_b, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(
        ob,
        "_run_direct_text_det",
        lambda *_a, **_kw: np.array([[[30, 30], [100, 30], [100, 55], [30, 55]]], dtype=np.float32),
    )
    monkeypatch.setattr(
        b_b,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (["Noise"][: len(crops)], [0.90] * len(crops)),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("cat3_diag_reset.pdf"),
            warnings=[],
            pages=iter([hyb_native_recover]),
        ),
    )
    res_b = extract_tables(
        "cat3_diag_reset.pdf",
        ExtractionConfig(
            device="cpu",
            ocr_lang="en",
            layout="auto",
            borderless_tables=True,
            auto_rotate=True,
            deskew=False,
            workers=1,
        ),
        backend=b_b,
    )
    assert len(res_b.groups) == 1
    assert res_b.groups[0].csv_rows() == [
        ["Col1", "Col2", "Col3"],
        ["A1", "B1", "C1"],
        ["A2", "B2", "C2"],
    ]
    assert res_b.rotated_pages == {}
    assert res_b.native_text_pages == 1
    assert res_b.ocr_pages == 0
    assert res_b.ocr_invoked_pages == 0
    assert res_b.ocr_token_count == 0
    assert res_b.layout_label_counts == {"text": 1}

    # (c) Category 3 misrotated by doc_ori where orig_page runs OCR and returns 0 tables must
    #     reset `rotated_pages == {}` (never leaving stale 270° rotation metadata).
    b_c = OpenCVBackend()
    hyb_empty_ocr = PageImage(
        page_number=1,
        image_index=0,
        image=_make_ink_img(600, 800),
        width=600,
        height=800,
        source_mode="render",
        has_native_text=True,
        native_tokens=(OcrToken("STAMP", 20.0, 750.0, 90.0, 775.0, 1.0),),
        has_raster_scan=True,
    )
    monkeypatch.setattr(
        b_c,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(90, 270, 0.92)
        ),
    )
    monkeypatch.setattr(
        b_c,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda rgb, **_kw: PageLayoutResult(
                (LayoutRegion("table", 0.85, 50.0, 50.0, float(rgb.shape[1] - 50), 250.0),),
                (LayoutRegion("table", 0.85, 50.0, 50.0, float(rgb.shape[1] - 50), 250.0),),
                (),
                (),
            )
        ),
    )
    monkeypatch.setattr(b_c, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(
        ob,
        "_run_direct_text_det",
        lambda *_a, **_kw: np.array([[[30, 30], [100, 30], [100, 55], [30, 55]]], dtype=np.float32),
    )
    monkeypatch.setattr(
        b_c,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (["OnlyOne"][: len(crops)], [0.95] * len(crops)),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("cat3_stale_rot.pdf"),
            warnings=[],
            pages=iter([hyb_empty_ocr]),
        ),
    )
    res_c = extract_tables(
        "cat3_stale_rot.pdf",
        ExtractionConfig(
            device="cpu", ocr_lang="en", layout="auto", auto_rotate=True, deskew=False, workers=1
        ),
        backend=b_c,
    )
    assert res_c.groups == []
    assert res_c.rotated_pages == {}
    assert res_c.ocr_pages == 1

    # (d) Low #14: `text_source="native"` on a deskewed hybrid scan (deskew clears native_tokens)
    #     short-circuits without calling doc_ori/LayoutDetector and reports native_text_pages=1.
    b_d = OpenCVBackend()
    monkeypatch.setattr(
        ob,
        "preprocess_page",
        lambda pg, **_kw: PageImage(
            page_number=pg.page_number,
            image_index=pg.image_index,
            image=pg.image,
            width=pg.width,
            height=pg.height,
            source_mode=pg.source_mode,
            skew_angle=1.8,
            has_native_text=False,
            native_tokens=None,
            has_raster_scan=True,
        ),
    )
    monkeypatch.setattr(
        b_d,
        "_get_orientation_classifier",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("doc_ori must not run")),
    )
    monkeypatch.setattr(
        b_d,
        "_get_layout_detector",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("layout must not run")),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=0,
            source_path=Path("deskew_native_hyb.pdf"),
            warnings=[],
            pages=iter([hyb_empty_ocr]),
        ),
    )
    res_d = extract_tables(
        "deskew_native_hyb.pdf",
        ExtractionConfig(
            device="cpu", text_source="native", auto_rotate=True, deskew=True, workers=1
        ),
        backend=b_d,
    )
    assert res_d.groups == []
    assert res_d.native_text_pages == 1
    assert res_d.ocr_pages == 0
    assert res_d.layout_pages == 0
    assert res_d.rotated_pages == {}


def test_get_rec_ocr_respects_allow_download_false_offline_mode_and_white_ctc_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium #23, Low #16, Low #17, and Torch Det seam #21."""
    import numpy as np
    from rapidocr import EngineType, LangRec

    from pdf_table_extractor.backends.opencv_backend import (
        OpenCVBackend,
        _WhitePaddedCtcRecognizer,
        build_rapidocr_params,
    )
    from pdf_table_extractor.languages import LanguagePack, ResolvedRapidOCRLanguage

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="ru")

    # Low #16: dead write-only `_white_ctc` / `_white_ctc_key` attributes are removed.
    assert not hasattr(backend, "_white_ctc")
    assert not hasattr(backend, "_white_ctc_key")

    # Medium #23: `_get_rec_ocr(..., allow_download=False)` returns None when model_path is None
    # or points to a missing file, without ever invoking RapidOCR(...).
    monkeypatch.setattr(
        "rapidocr.RapidOCR",
        lambda **_kw: (_ for _ in ()).throw(AssertionError("RapidOCR must not be constructed")),
    )
    missing_none = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.CYRILLIC,
        model_path=None,
        model_root_dir=tmp_path / "rapidocr",
    )
    missing_file = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.CYRILLIC,
        model_path=tmp_path / "missing_cyrillic_rec.onnx",
        model_root_dir=tmp_path / "rapidocr",
    )
    assert backend._get_rec_ocr(cfg, acc, missing_none, allow_download=False) is None
    assert backend._get_rec_ocr(cfg, acc, missing_file, allow_download=False) is None

    # Medium #23 (offline): PDF2CSV_OFFLINE=1 also blocks downloads even when allow_download=True,
    # and `_recognize_crops_with_lang` raises an actionable RuntimeError instead of AttributeError.
    monkeypatch.setenv("PDF2CSV_OFFLINE", "1")
    assert backend._get_rec_ocr(cfg, acc, missing_none, allow_download=True) is None
    assert backend._get_rec_ocr(cfg, acc, missing_file, allow_download=True) is None
    with pytest.raises(RuntimeError, match="PDF2CSV_OFFLINE"):
        backend._recognize_crops_with_lang(
            [np.full((32, 80, 3), 255, dtype=np.uint8)], cfg, acc, missing_file
        )
    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)

    # Low #17: `_WhitePaddedCtcRecognizer.recognize_crops` skips None/empty crop slots BEFORE
    # ONNX inference & CTC decoding.
    seen_batch_sizes: list[int] = []
    white_rec = object.__new__(_WhitePaddedCtcRecognizer)
    white_rec.chars = ["<blank>", "א", " "]
    white_rec._input_name = "x"
    white_rec._outputs_probs = True

    class _CountingSession:
        def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            bsz = int(feed["x"].shape[0])
            seen_batch_sizes.append(bsz)
            probs = np.zeros((bsz, 4, 3), dtype=np.float32)
            probs[:, 1, 1] = 1.0
            probs[:, 0, 0] = 1.0
            probs[:, 2, 0] = 1.0
            probs[:, 3, 0] = 1.0
            return [probs]

    white_rec._session = _CountingSession()
    empty_crop = np.empty((0, 10, 3), dtype=np.uint8)
    txts_empty, scores_empty = white_rec.recognize_crops([None, empty_crop])  # type: ignore[list-item]
    assert seen_batch_sizes == []
    assert txts_empty == ["", ""]
    assert scores_empty == [0.0, 0.0]

    valid_crop = np.full((32, 80, 3), 200, dtype=np.uint8)
    txts_mix, scores_mix = white_rec.recognize_crops(
        [None, valid_crop, empty_crop, valid_crop]  # type: ignore[list-item]
    )
    assert seen_batch_sizes == [2]
    assert txts_mix == ["", "א", "", "א"]
    assert scores_mix == [0.0, 1.0, 0.0, 1.0]

    # Seam #21: Cached built-in `.onnx` `det_model_path` on a non-custom pack must NOT override
    # `Det.engine_type = EngineType.TORCH` on ROCm Torch, while CPU/ONNX keeps `Det.model_path`.
    rocm_torch_acc = ResolvedAccelerator(
        requested="rocm",
        resolved_device="rocm",
        gpu_id=0,
        onnx_providers=(CPU_EP,),
        onnx_primary_provider=CPU_EP,
        torch_device="cuda:0",
    )
    cached_det = tmp_path / "PP-OCRv6_det_small.onnx"
    cached_det.write_bytes(b"det")
    builtin_with_cached_det = ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        det_model_path=cached_det,
        pack=LanguagePack(code="en", name="English", rapidocr_lang="EN"),
    )
    torch_params = build_rapidocr_params(
        ExtractionConfig(ocr_lang="en"), rocm_torch_acc, resolved=builtin_with_cached_det
    )
    assert torch_params["Det.engine_type"] == EngineType.TORCH
    assert "Det.model_path" not in torch_params
    cpu_params = build_rapidocr_params(
        ExtractionConfig(ocr_lang="en"), acc, resolved=builtin_with_cached_det
    )
    assert cpu_params["Det.model_path"] == str(cached_det)


def test_parallel_streaming_cancel_check_auto_prefetch_cancel_and_deterministic_rotated_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #16b & Low #15:
    - Barrier-synchronized `extract_tables(..., workers=2, cancel_check=...)` aborts cleanly,
      restores worker pool (`len(backend._pool_idle) == 2`), closes `OpenedInputPages`, leaves
      `rotated_pages_out` untainted, and leaves the shared backend reusable.
    - `ocr_lang="auto"` sequential prefetch (`workers=2`, `ocr_candidate_count > 0`) honors
      `cancel_check` before fetching later pages or entering streaming.
    - Multi-image `page_number` rotated pages commit deterministically in `seq_idx` order.
    """
    import threading

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.models import ExtractedTable, PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    class _AbortParallel(RuntimeError):
        pass

    # 1. Parallel workers=2 streaming cancellation with barrier synchronization.
    started_pages: list[int] = []
    started_lock = threading.Lock()
    wave_barrier = threading.Barrier(2)
    cancelled = threading.Event()
    closed_flags: list[bool] = [False]

    class _BarrierCancelBackend(OpenCVBackend):
        def _extract_with_context(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: Any = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            with started_lock:
                started_pages.append(page.page_number)
            rot_pg = PageImage(
                page.page_number,
                page.image_index,
                page.image,
                page.width,
                page.height,
                page.source_mode,
                rotation_angle=90,
            )
            self._record_rotated_page(rot_pg)
            if page.page_number in (1, 2):
                wave_barrier.wait(timeout=5.0)
                cancelled.set()
            self._check_cancelled()
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        table_index_on_page=1,
                        rows=[["Item", "Value"], [f"R{page.page_number}", str(page.page_number)]],
                    )
                ],
                False,
            )

    def _make_pages(n: int) -> list[PageImage]:
        return [
            PageImage(i, 0, Image.new("RGB", (120, 120), (255, 255, 255)), 120, 120, "image")
            for i in range(1, n + 1)
        ]

    shared_backend = _BarrierCancelBackend()
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=4,
            selected_count=4,
            estimated_ocr_pages=4,
            source_path=Path("par_cancel.pdf"),
            warnings=[],
            pages=iter(_make_pages(4)),
            on_close=lambda: closed_flags.__setitem__(0, True),
        ),
    )

    def _cancel_cb() -> None:
        if cancelled.is_set():
            raise _AbortParallel("parallel abort")

    with pytest.raises(_AbortParallel, match="parallel abort"):
        extract_tables(
            "par_cancel.pdf",
            ExtractionConfig(device="cpu", ocr_lang="en", workers=2, deskew=False),
            backend=shared_backend,
            cancel_check=_cancel_cb,
        )
    assert closed_flags[0] is True
    assert 4 not in started_pages
    assert len(shared_backend._pool_idle) == 2

    # Clean follow-up extraction on the exact same backend succeeds!
    cancelled.clear()
    wave_barrier = threading.Barrier(2)
    started_pages.clear()
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=2,
            selected_count=2,
            estimated_ocr_pages=2,
            source_path=Path("par_reuse.pdf"),
            warnings=[],
            pages=iter(_make_pages(2)),
        ),
    )

    class _CleanBackend(OpenCVBackend):
        def _extract_with_context(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: Any = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        table_index_on_page=1,
                        rows=[["H"], [f"V{page.page_number}"]],
                    )
                ],
                False,
            )

    # Also prove `shared_backend` itself runs cleanly when cancel_check is None.
    res_reuse = extract_tables(
        "par_reuse.pdf",
        ExtractionConfig(device="cpu", ocr_lang="en", workers=2, deskew=False),
        backend=shared_backend,
    )
    assert len(res_reuse.groups) == 1
    assert res_reuse.groups[0].rows == [["R1", "1"], ["R2", "2"]]
    assert res_reuse.rotated_pages == {1: 90, 2: 90}

    # 2. `ocr_lang="auto"` sequential prefetch cancellation (workers=2, ocr_candidate_count > 0).
    prefetch_pulled: list[int] = []
    prefetch_closed = [False]
    stream_called = [False]

    def _prefetch_iter() -> Any:
        for pg in _make_pages(4):
            prefetch_pulled.append(pg.page_number)
            yield pg

    prefetch_backend = _CleanBackend()
    monkeypatch.setattr(
        prefetch_backend,
        "extract_pages_streaming",
        lambda *_a, **_kw: stream_called.__setitem__(0, True) or [],
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=4,
            selected_count=4,
            estimated_ocr_pages=4,
            source_path=Path("auto_prefetch_cancel.pdf"),
            warnings=[],
            pages=_prefetch_iter(),
            on_close=lambda: prefetch_closed.__setitem__(0, True),
        ),
    )

    def _cancel_after_page1_prefetch() -> None:
        if len(prefetch_pulled) >= 1:
            raise _AbortParallel("prefetch abort")

    with pytest.raises(_AbortParallel, match="prefetch abort"):
        extract_tables(
            "auto_prefetch_cancel.pdf",
            ExtractionConfig(device="cpu", ocr_lang="auto", workers=2, deskew=False),
            backend=prefetch_backend,
            cancel_check=_cancel_after_page1_prefetch,
        )
    assert prefetch_pulled == [1]
    assert stream_called[0] is False
    assert prefetch_closed[0] is True

    # 3. Low #15: `rotated_pages_out` commits deterministically in `seq_idx` order AND stays
    #    untainted on mid-batch cancellation.
    img1_done = threading.Event()

    class _OrderRotBackend(OpenCVBackend):
        def _extract_with_context(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: Any = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            if page.image_index == 0:
                # Wait until image_index=1 finishes FIRST so worker completion order is reversed!
                assert img1_done.wait(timeout=5.0)
                angle = 90
            else:
                angle = 180
                img1_done.set()
            self._record_rotated_page(
                PageImage(
                    page.page_number,
                    page.image_index,
                    page.image,
                    page.width,
                    page.height,
                    page.source_mode,
                    rotation_angle=angle,
                )
            )
            return [], False

    multi_img_pages = [
        PageImage(1, 0, Image.new("RGB", (80, 80), (255, 255, 255)), 80, 80, "embedded"),
        PageImage(1, 1, Image.new("RGB", (80, 80), (255, 255, 255)), 80, 80, "embedded"),
    ]
    rot_out: dict[int, int] = {}
    _OrderRotBackend().extract_pages_streaming(
        multi_img_pages,
        ExtractionConfig(device="cpu", ocr_lang="en", workers=2),
        _cpu_acc(),
        rotated_pages_out=rot_out,
    )
    # seq_idx=1 (angle 180) wins deterministically over seq_idx=0 (angle 90) even though
    # seq_idx=0 finished last!
    assert rot_out == {1: 180}

    # Mid-batch error leaves `rotated_pages_out` completely untainted.
    class _FailOnPage2RotBackend(OpenCVBackend):
        def _extract_with_context(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: Any = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            if page.page_number == 1:
                self._record_rotated_page(
                    PageImage(
                        1,
                        0,
                        page.image,
                        page.width,
                        page.height,
                        page.source_mode,
                        rotation_angle=90,
                    )
                )
                return [], False
            raise _AbortParallel("boom on page 2")

    aborted_rot_out: dict[int, int] = {}
    with pytest.raises(_AbortParallel, match="boom on page 2"):
        _FailOnPage2RotBackend().extract_pages_streaming(
            _make_pages(2),
            ExtractionConfig(device="cpu", ocr_lang="en", workers=2),
            _cpu_acc(),
            rotated_pages_out=aborted_rot_out,
        )
    assert aborted_rot_out == {}


def test_zero_table_fallback_live_borderless_prose_rejected_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Medium #25: Real execution through `_extract_zero_table_borderless_fallback` on 2-column
    wrapped prose returns 0 tables and records `borderless_prose_rejected >= 1`.
    """
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import PageImage
    from pdf_table_extractor.pdf_loader import OpenedInputPages
    from pdf_table_extractor.pipeline import extract_tables

    page_w, page_h = 1000, 1200
    img = Image.new("RGB", (page_w, page_h), (255, 255, 255))
    px = img.load()
    assert px is not None
    for y in range(140, 440, 4):
        for x in range(100, 900, 4):
            px[x, y] = (20, 20, 20)
    page = PageImage(1, 0, img, page_w, page_h, "image")

    prose_rows = [
        ("The quarterly report discusses how", "Recent studies continue to demonstrate"),
        ("market volatility affected regional", "that careful liquidity management helps"),
        ("operating margins across several", "protect portfolios from unexpected"),
        ("industrial sectors during the", "macroeconomic downturns throughout the"),
        ("second half of the fiscal year.", "entire business cycle and beyond."),
    ]
    # ROI crop box starts at (rx1=65, ry1=105) after padding; build relative Det boxes inside ROI.
    det_boxes_list: list[list[list[float]]] = []
    det_texts: list[str] = []
    for r, (left_txt, right_txt) in enumerate(prose_rows):
        y1 = 45.0 + r * 55.0
        det_boxes_list.append([[45.0, y1], [395.0, y1], [395.0, y1 + 18.0], [45.0, y1 + 18.0]])
        det_texts.append(left_txt)
        det_boxes_list.append([[475.0, y1], [825.0, y1], [825.0, y1 + 18.0], [475.0, y1 + 18.0]])
        det_texts.append(right_txt)
    det_boxes = np.array(det_boxes_list, dtype=np.float32)

    backend = OpenCVBackend()
    fake_det = SimpleNamespace(
        text_det=SimpleNamespace(
            session=lambda _b: None,
            postprocess_op=lambda _p, _s: (np.empty((0, 4, 2)), []),
            sorted_boxes=lambda b: b,
        ),
        crop_text_regions=lambda bgr_arr, boxes: [bgr_arr[0:18, 0:80] for _ in range(len(boxes))],
    )
    monkeypatch.setattr(
        backend,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(predict=lambda *_p: OrientationPrediction(0, 0, 0.99)),
    )
    monkeypatch.setattr(
        backend,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(
            detect=lambda *_a, **_kw: PageLayoutResult(
                (LayoutRegion("code", 0.85, 80.0, 120.0, 920.0, 500.0),),
                (),
                (),
                (),
            )
        ),
    )
    monkeypatch.setattr(backend, "_get_det_ocr", lambda *_a, **_kw: fake_det)
    monkeypatch.setattr(ob, "_run_direct_text_det", lambda *_a, **_kw: det_boxes)
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda crops, *_a, **_kw: (det_texts[: len(crops)], [0.96] * len(crops)),
    )
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages",
        lambda *_a, **_kw: OpenedInputPages(
            total_pages=1,
            selected_count=1,
            estimated_ocr_pages=1,
            source_path=Path("two_col_prose.pdf"),
            warnings=[],
            pages=iter([page]),
        ),
    )

    res = extract_tables(
        "two_col_prose.pdf",
        ExtractionConfig(
            device="cpu",
            ocr_lang="en",
            layout="auto",
            borderless_tables=True,
            auto_rotate=True,
            deskew=False,
            workers=1,
        ),
        backend=backend,
    )
    assert res.groups == []
    assert res.zero_table_fallback_pages == 1
    assert res.borderless_prose_rejected >= 1


def test_auto_lang_sparse_crop_skips_probe_without_uncertain_while_tiny_foreign_table_still_detects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Problem #1 regression: 1 stray logo/footer crop skips non-v6 probing and defers without
    setting `uncertain=True`, while legitimate tiny 2-cell / 2x2 foreign-script tables still probe.
    """
    import numpy as np

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    v6_cfg = resolve_rapidocr_config("en")
    ru_cfg = resolve_rapidocr_config("ru")
    he_cfg = resolve_rapidocr_config("he")
    ar_cfg = resolve_rapidocr_config("ar")

    probed: list[str] = []
    monkeypatch.setattr(
        ob, "list_installed_auto_probe_candidates", lambda **_kw: (["cyrillic", "ar", "he"], ["ka"])
    )

    def _probe_empty(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        return (0.0, 0, ru_cfg, "", [""], [0.0], None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_empty)

    # 1. Lone low-conf cover/footer logo crop (len == 1) -> 0 probes, unlocked, uncertain=False!
    monkeypatch.setattr(backend, "_recognize_crops_with_lang", lambda *_a, **_kw: (["X"], [0.42]))
    st_one = AutoLangState()
    txts, scores = backend._auto_detect_and_recognize(
        [np.full((32, 90, 3), 255, dtype=np.uint8)], cfg, acc, v6_cfg, None, st_one
    )
    assert txts == ["X"] and scores == [0.42]
    assert probed == []
    assert st_one.locked is False
    assert st_one.uncertain is False
    assert st_one.failed_probe_pages == 0

    # 2. Empty crops list -> clean no-op without uncertain.
    st_empty = AutoLangState()
    assert backend._auto_detect_and_recognize([], cfg, acc, v6_cfg, None, st_empty) == ([], [])
    assert st_empty.uncertain is False

    # 3. 2 crops: 1 clean page number ("1") + 1 tiny square logo (24x24) -> 0 probes, not uncertain.
    monkeypatch.setattr(
        backend, "_recognize_crops_with_lang", lambda *_a, **_kw: (["1", "?"], [0.98, 0.30])
    )
    st_logo = AutoLangState()
    backend._auto_detect_and_recognize(
        [
            np.full((24, 30, 3), 255, dtype=np.uint8),
            np.full((24, 24, 3), 255, dtype=np.uint8),
        ],
        cfg,
        acc,
        v6_cfg,
        None,
        st_logo,
    )
    assert probed == []
    assert st_logo.locked is False
    assert st_logo.uncertain is False

    # 4a. Tiny 2x2 Russian table (2 headers + 2 numbers -> 4 crops) MUST still probe & lock "ru".
    probed.clear()
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda *_a, **_kw: (["??", "??", "10", "20"], [0.25, 0.30, 0.98, 0.99]),
    )

    def _probe_ru_2x2(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "cyrillic":
            return (
                0.95,
                9,
                ru_cfg,
                "Товар Цена",
                ["Товар", "Цена", "10", "20"],
                [0.96, 0.94, 0.98, 0.99],
                None,
                [0, 1],
            )
        return (0.0, 0, ru_cfg, "", [""] * 4, [0.0] * 4, None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_ru_2x2)
    st_ru_2x2 = AutoLangState()
    backend._auto_detect_and_recognize(
        [np.full((28, 100, 3), 255, dtype=np.uint8) for _ in range(4)],
        cfg,
        acc,
        v6_cfg,
        None,
        st_ru_2x2,
    )
    assert probed == ["cyrillic"]
    assert st_ru_2x2.locked is True
    assert st_ru_2x2.detected_code == "ru"
    assert st_ru_2x2.uncertain is False

    # 4b. Tiny 2-cell Hebrew header (only 2 wide crops) MUST still probe & lock "he".
    probed.clear()
    monkeypatch.setattr(
        backend, "_recognize_crops_with_lang", lambda *_a, **_kw: (["", ""], [0.10, 0.12])
    )

    def _probe_he_2(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "he":
            return (
                0.86,
                11,
                he_cfg,
                "שם המוצר מחיר",
                ["שם המוצר", "מחיר"],
                [0.87, 0.85],
                None,
                [0, 1],
            )
        return (0.0, 0, ru_cfg, "", ["", ""], [0.0, 0.0], None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_he_2)
    st_he_2 = AutoLangState()
    backend._auto_detect_and_recognize(
        [
            np.full((28, 120, 3), 255, dtype=np.uint8),
            np.full((28, 90, 3), 255, dtype=np.uint8),
        ],
        cfg,
        acc,
        v6_cfg,
        None,
        st_he_2,
    )
    assert "he" in probed
    assert st_he_2.locked is True
    assert st_he_2.detected_code == "he"
    assert st_he_2.uncertain is False

    # 4c. 2 crops: 1 numeric ("100") + 1 wide Arabic header ("اسم المنتج") MUST probe & lock "ar".
    probed.clear()
    monkeypatch.setattr(
        backend, "_recognize_crops_with_lang", lambda *_a, **_kw: (["100", "??"], [0.98, 0.25])
    )

    def _probe_ar_2(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        # cand_probe_crops is sorted lowest-v6-score first: index 0 is the Arabic header (v6=0.25).
        if code == "ar":
            return (0.95, 9, ar_cfg, "اسم المنتج", ["اسم المنتج", "100"], [0.95, 0.98], None, [0])
        return (0.0, 0, ru_cfg, "", ["", ""], [0.0, 0.0], None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_ar_2)
    st_ar_2 = AutoLangState()
    backend._auto_detect_and_recognize(
        [
            np.full((28, 50, 3), 255, dtype=np.uint8),
            np.full((28, 140, 3), 255, dtype=np.uint8),
        ],
        cfg,
        acc,
        v6_cfg,
        None,
        st_ar_2,
    )
    assert "ar" in probed
    assert st_ar_2.locked is True
    assert st_ar_2.detected_code == "ar"
    assert st_ar_2.uncertain is False


def test_auto_lang_rotated_180_interleaving_core_shortcircuit_and_degraded_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Problem #4 regression: interleaved 180° check stops immediately without probing all packs,
    core scripts short-circuit & skip extra_cands, noisy non-v6 scans (0.64-0.71) lock cleanly
    when credible, and cloned tentative AutoLangState inherits parent lock.
    """
    import numpy as np

    from pdf_table_extractor.backends import opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import (
        AutoLangState,
        OpenCVBackend,
        _clone_tentative_auto_state,
    )
    from pdf_table_extractor.languages import resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    v6_cfg = resolve_rapidocr_config("en")
    ar_cfg = resolve_rapidocr_config("ar")
    crops6 = [np.full((32, 140, 3), 255, dtype=np.uint8) for _ in range(6)]
    raw_h = [np.full((32, 140, 3), 200, dtype=np.uint8) for _ in range(4)]
    rot_180 = [np.full((32, 140, 3), 100, dtype=np.uint8) for _ in range(4)]

    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["cyrillic", "ar", "ko", "he"], ["ta", "te", "ka"]),
    )

    # 1. Upside-down English detected by v6 on crops_180 with ZERO non-v6 probes!
    probed: list[str] = []
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (
            (["Product", "Category", "Qty", "Total"][: len(c)], [0.95] * len(c))
            if int(c[0][0, 0, 0]) == 100
            else (["?"] * len(c), [0.30] * len(c))
        ),
    )

    def _probe_zero(
        _c: Any, code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        return (0.0, 0, ar_cfg, "", [""], [0.0], None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_zero)
    ori_en: dict[str, Any] = {}
    st_en = AutoLangState()
    backend._auto_detect_and_recognize(
        crops6,
        cfg,
        acc,
        v6_cfg,
        None,
        st_en,
        orientation_probe=ori_en,
        orientation_180_crops=(raw_h, rot_180),
    )
    assert ori_en.get("rotate_cw") == 180
    assert probed == []
    assert st_en.locked is False

    # 2. Upside-down Arabic stops on `ar` 180° (skips ko, he, ta, te, ka) & records probe hint.
    probed.clear()
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (["?"] * len(c), [0.30] * len(c)),
    )

    def _probe_ar_180(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "ar" and int(c[0][0, 0, 0]) == 100:
            return (
                0.95,
                24,
                ar_cfg,
                "اسم المنتج الفئة الكمية",
                ["اسم المنتج", "الفئة", "الكمية", "السعر"][: len(c)],
                [0.95] * len(c),
                None,
                list(range(len(c))),
            )
        return 0.0, 0, ar_cfg, "", [""] * len(c), [0.0] * len(c), None, []

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_ar_180)
    ori_ar: dict[str, Any] = {}
    st_ar180 = AutoLangState()
    backend._auto_detect_and_recognize(
        crops6,
        cfg,
        acc,
        v6_cfg,
        None,
        st_ar180,
        orientation_probe=ori_ar,
        orientation_180_crops=(raw_h, rot_180),
    )
    assert ori_ar.get("rotate_cw") == 180
    assert st_ar180.probe_hint_script == "ar"
    assert probed == ["cyrillic", "cyrillic", "ar", "ar"]  # never probed ko/he/ta/te/ka!

    # 3. Core short-circuit (>= 0.80, chars >= 15, margin >= 0.30) stops on `ar`, skipping rest.
    probed.clear()

    def _probe_core_sc(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "ar":
            return (
                0.83,
                20,
                ar_cfg,
                "اسم المنتج الفئة الكمية",
                ["اسم المنتج"] * len(c),
                [0.83] * len(c),
                None,
                list(range(len(c))),
            )
        return (0.0, 0, ar_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_core_sc)
    st_core_sc = AutoLangState()
    backend._auto_detect_and_recognize(crops6, cfg, acc, v6_cfg, None, st_core_sc)
    assert probed == ["cyrillic", "ar"]
    assert st_core_sc.locked is True
    assert st_core_sc.detected_code == "ar"

    # 4. Degraded noisy Arabic (score=0.67, chars=16, margin=+0.37, low-v6 median=0.67>=0.55) locks.
    probed.clear()

    def _probe_deg(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "ar":
            return (
                0.67,
                16,
                ar_cfg,
                "اسم المنتج الفئة الكمية",
                ["اسم المنتج"] * len(c),
                [0.67] * len(c),
                None,
                list(range(len(c))),
            )
        return (0.0, 0, ar_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_deg)
    st_deg = AutoLangState()
    backend._auto_detect_and_recognize(crops6, cfg, acc, v6_cfg, None, st_deg)
    assert st_deg.locked is True
    assert st_deg.detected_code == "ar"
    assert st_deg.uncertain is False

    # 5. Cloned tentative AutoLangState preserves root parent reference & probe hint.
    root = AutoLangState(probe_hint_script="ar")
    clone = _clone_tentative_auto_state(root)
    assert clone is not None and clone.parent is root and clone.probe_hint_script == "ar"
    root.locked = True
    root.detected_code = "ar"
    root.resolved = ar_cfg
    assert _clone_tentative_auto_state(root) is root

    # 6. Promoted extra scripts (te/ka moved into core_cands[0] via hint) MUST NOT trigger <0.90
    #    core short-circuit or `core_clearly_won` skipping remaining extra_cands!
    te_cfg = resolve_rapidocr_config("te")
    ka_cfg = resolve_rapidocr_config("ka")

    # 6a. Promoted `te` (0.85) on a Kannada page must still probe `ka` (0.96) in extra_cands.
    probed.clear()
    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["te", "cyrillic"], ["ta", "ka"]),
    )

    def _probe_promoted_te(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "te":
            return (
                0.85,
                24,
                te_cfg,
                "తెలుగు",
                ["తెలుగు"] * len(c),
                [0.85] * len(c),
                None,
                list(range(len(c))),
            )
        if code == "ka":
            return (
                0.96,
                24,
                ka_cfg,
                "ಕನ್ನಡ",
                ["ಕನ್ನಡ"] * len(c),
                [0.96] * len(c),
                None,
                list(range(len(c))),
            )
        return (0.0, 0, ar_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_promoted_te)
    st_prom_te = AutoLangState()
    backend._auto_detect_and_recognize(crops6, cfg, acc, v6_cfg, None, st_prom_te)
    assert "ka" in probed
    assert st_prom_te.locked is True
    assert st_prom_te.detected_code == "ka"

    # 6b. Promoted `ka` (0.79) on a Telugu page must NOT skip `extra_cands` (`te` at 0.99 wins).
    probed.clear()
    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["ka", "cyrillic"], ["ta", "te"]),
    )

    def _probe_promoted_ka(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if code == "ka":
            return (
                0.79,
                22,
                ka_cfg,
                "ಕನ್ನಡ",
                ["ಕನ್ನಡ"] * len(c),
                [0.79] * len(c),
                None,
                list(range(len(c))),
            )
        if code == "te":
            return (
                0.99,
                24,
                te_cfg,
                "తెలుగు",
                ["తెలుగు"] * len(c),
                [0.99] * len(c),
                None,
                list(range(len(c))),
            )
        return (0.0, 0, ar_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_promoted_ka)
    st_prom_ka = AutoLangState()
    backend._auto_detect_and_recognize(crops6, cfg, acc, v6_cfg, None, st_prom_ka)
    assert "te" in probed
    assert st_prom_ka.locked is True
    assert st_prom_ka.detected_code == "te"

    # 7. Post-loop 180° fallback must compare against best upright candidate weighted score (not
    #    just v6): upright non-qualifying candidate at sa_cand=0.72 + wb_180=0.76 (margin 0.04 <
    #    0.10) MUST NOT falsely trigger rotate_cw=180!
    probed.clear()
    monkeypatch.setattr(ob, "list_installed_auto_probe_candidates", lambda **_kw: (["ar"], []))
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (["?"] * len(c), [0.15] * len(c)),
    )

    def _probe_post_loop_guard(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        if int(c[0][0, 0, 0]) == 100:
            # 180° batch scores 0.76 (>= 0.75 min, < 0.78 core short-circuit -> reaches post-loop).
            return (
                0.76,
                16,
                ar_cfg,
                "اسم المنتج",
                ["اسم المنتج"] * len(c),
                [0.76] * len(c),
                None,
                list(range(len(c))),
            )
        # Upright batch has weighted score 0.72, but fails `qualifies` (e.g. score=0.63 < 0.64).
        return (
            0.63,
            16,
            ar_cfg,
            "اسم المنتج",
            ["اسم المنتج"] * len(c),
            [0.72] * len(c),
            None,
            list(range(len(c))),
        )

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_post_loop_guard)
    ori_guard: dict[str, Any] = {}
    st_guard = AutoLangState()
    backend._auto_detect_and_recognize(
        crops6,
        cfg,
        acc,
        v6_cfg,
        None,
        st_guard,
        orientation_probe=ori_guard,
        orientation_180_crops=(raw_h, rot_180),
    )
    assert "rotate_cw" not in ori_guard
    assert ori_guard.get("_checked_180") is True

    # 8. `_score_orientation_pair` core short-circuit MUST check `abs(best_a - best_b)` (not just
    #    the single candidate's `win_w - lose_w`): when v6 scores `best_a=0.78, best_b=0.20`, a
    #    core candidate scoring `(0.50, 0.80)` has only a `0.02` overall margin (`0.78` vs `0.80`)
    #    and must NOT prematurely short-circuit before probing the true script (`ar` at `0.97`).
    probed.clear()
    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["cyrillic", "ar"], []),
    )
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (
            (["Product", "Category", "Qty", "Total"][: len(c)], [0.78] * len(c))
            if int(c[0][0, 0, 0]) == 200
            else (["?"] * len(c), [0.20] * len(c))
        ),
    )

    def _probe_opposite_orient_guard(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        probed.append(code)
        is_b = int(c[0][0, 0, 0]) == 100
        if code == "cyrillic":
            sc = 0.80 if is_b else 0.50
            return (
                sc,
                20,
                v6_cfg,
                "Наименование товара",
                ["Наименование", "Категория", "Кол-во", "Итого"][: len(c)],
                [sc] * len(c),
                None,
                list(range(len(c))),
            )
        if code == "ar":
            sc = 0.97 if is_b else 0.20
            return (
                sc,
                24,
                ar_cfg,
                "اسم المنتج الفئة الكمية",
                ["اسم المنتج", "الفئة", "الكمية", "السعر"][: len(c)],
                [sc] * len(c),
                None,
                list(range(len(c))),
            )
        return (0.0, 0, ar_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_opposite_orient_guard)
    st_pair = AutoLangState()
    sa_pair, sb_pair = backend._score_orientation_pair(
        raw_h,
        rot_180,
        cfg,
        acc,
        v6_cfg,
        st_pair,
        allow_auto_probe=True,
    )
    assert probed == ["cyrillic", "cyrillic", "ar", "ar"]
    assert sa_pair == pytest.approx(0.78)
    assert sb_pair == pytest.approx(0.97)
    assert st_pair.probe_hint_script == "ar"


def test_auto_lang_core_shortcircuit_requires_credible_native_script_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rust v0.2.2: `< 0.90` core short-circuit requires >=70% alpha & >=45% alnum native share."""
    import numpy as np

    import pdf_table_extractor.backends.opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import count_script_chars, resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    en_cfg = resolve_rapidocr_config("en")
    th_cfg = resolve_rapidocr_config("th")
    he_cfg = resolve_rapidocr_config("he")
    crops4 = [np.full((32, 120, 3), 255, dtype=np.uint8) for _ in range(4)]

    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["th", "he"], []),
    )
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (["??"] * len(c), [0.22] * len(c)),
    )

    def _run_case(th_sample: str, th_score: float = 0.83) -> tuple[str | None, list[str]]:
        th_native_chars = count_script_chars(th_sample, "th")
        probed: list[str] = []

        def _probe(
            c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
        ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
            probed.append(code)
            if code == "th":
                return (
                    th_score,
                    th_native_chars,
                    th_cfg,
                    th_sample,
                    [th_sample] * len(c),
                    [th_score] * len(c),
                    None,
                    list(range(len(c))),
                )
            if code == "he":
                return (
                    0.97,
                    28,
                    he_cfg,
                    "חשבונית מס קבלה פריט כמות מחיר סהכ",
                    ["חשבונית"] * len(c),
                    [0.97] * len(c),
                    None,
                    list(range(len(c))),
                )
            return (0.0, 0, en_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

        monkeypatch.setattr(backend, "_probe_candidate_rec", _probe)
        st = AutoLangState()
        backend._auto_detect_and_recognize(crops4, cfg, acc, en_cfg, None, st)
        return st.detected_code, probed

    # Case A: sparse Thai glyphs mixed with ASCII Latin (18 / 43 alpha = 0.42 < 0.70)
    # must NOT short-circuit < 0.90 before `he` is probed.
    sample_alpha = "Invoice Item Total Amount Tax กขคงจฉชซฌญฎฏฐฑฒณดต"
    assert count_script_chars(sample_alpha, "th") == 18
    code_alpha, probed_alpha = _run_case(sample_alpha)
    assert code_alpha == "he"
    assert probed_alpha == ["th", "he"]

    # Case B: sparse Thai glyphs overwhelmed by ASCII digits (16 / 46 alnum = 0.35 < 0.45)
    # must NOT short-circuit < 0.90 before `he` is probed.
    sample_alnum = "123456789012345678901234567890 กขคงจฉชซฌญฎฏฐฑฒณ"
    assert count_script_chars(sample_alnum, "th") == 16
    code_alnum, probed_alnum = _run_case(sample_alnum)
    assert code_alnum == "he"
    assert probed_alnum == ["th", "he"]

    # Case C (control): genuine Thai text (20/20 alpha = 1.0, 20/24 alnum = 0.83)
    # still short-circuits cleanly without probing `he`.
    sample_ctrl = "กขคงจฉชซฌญฎฏฐฑฒณดตถท 1234"
    assert count_script_chars(sample_ctrl, "th") == 20
    code_ctrl, probed_ctrl = _run_case(sample_ctrl)
    assert code_ctrl == "th"
    assert probed_ctrl == ["th"]

    # Case D: score >= 0.90 still short-circuits via _AUTO_SHORT_CIRCUIT_CONF even when
    # core_ratio_credible is False (guard applies strictly to < 0.90 core short-circuits).
    code_hi, probed_hi = _run_case(sample_alpha, th_score=0.92)
    assert code_hi == "th"
    assert probed_hi == ["th"]


def test_starved_wide_non_latin_crops_bypass_v6_fast_path_and_lock_cyrillic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rust v0.2.3: starved wide non-Latin crops bypass v6 fast path, guard CJK, and lock script."""
    import numpy as np

    import pdf_table_extractor.backends.opencv_backend as ob
    from pdf_table_extractor.backends.opencv_backend import (
        AutoLangState,
        OpenCVBackend,
        _find_starved_wide_crop_indices,
        _is_starved_wide_probe,
    )
    from pdf_table_extractor.languages import count_script_chars, resolve_rapidocr_config

    backend = OpenCVBackend()
    acc = _cpu_acc()
    cfg = ExtractionConfig(device="cpu", ocr_lang="auto")
    en_cfg = resolve_rapidocr_config("en")
    ru_cfg = resolve_rapidocr_config("ru")
    wide_crops = [np.full((24, 300, 3), 255, dtype=np.uint8) for _ in range(6)]

    monkeypatch.setattr(
        ob,
        "list_installed_auto_probe_candidates",
        lambda **_kw: (["cyrillic"], []),
    )

    def _make_probe(ru_txts: list[str], ru_scores: list[float], probed_counter: list[int]) -> Any:
        def _probe(
            c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
        ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
            probed_counter[0] += 1
            if code != "cyrillic" or not ru_txts:
                return (0.0, 0, en_cfg, "", [""] * len(c), [0.0] * len(c), None, [])
            tx = ru_txts[: len(c)]
            sc = ru_scores[: len(c)]
            nat_chars = sum(count_script_chars(t, code) for t in tx)
            nat_idx = [i for i, t in enumerate(tx) if count_script_chars(t, code) >= 2]
            med = float(np.median([sc[i] for i in nat_idx])) if nat_idx else 0.0
            return (med, nat_chars, ru_cfg, " ".join(tx), tx, sc, None, nat_idx)

        return _probe

    # 1. PP-OCRv6 emits high-conf 1-2 char homoglyphs on wide 300x24 Cyrillic lines ->
    #    must be flagged starved, skip Case B fast-path, probe Cyrillic, and lock "ru".
    v6_starved_txts = ["12", "AH", "OM", "", "P", "X"]
    v6_starved_scores = [0.93, 0.91, 0.90, 0.0, 0.89, 0.88]
    ru_txts = [
        "Поред наше Дивизије",
        "Вардарска Дивизија",
        "Драгутин Милутиновић",
        "у Ђаковици је било",
        "пуно других јединица",
        "главна јединица била",
    ]
    ru_scores = [0.92, 0.91, 0.90, 0.91, 0.92, 0.90]
    probed_count = [0]
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (v6_starved_txts[: len(c)], v6_starved_scores[: len(c)]),
    )
    monkeypatch.setattr(
        backend, "_probe_candidate_rec", _make_probe(ru_txts, ru_scores, probed_count)
    )
    st_ru = AutoLangState()
    backend._auto_detect_and_recognize(wide_crops, cfg, acc, en_cfg, None, st_ru)
    assert st_ru.detected_code == "ru"
    assert st_ru.locked is True
    assert probed_count[0] == 1

    # 2. Normal wide English lines must NOT be flagged starved -> Case B fast-path with 0 probes.
    en_txts = [
        "Quarterly Revenue Summary",
        "Operating Expenses Total",
        "North America Commercial",
        "Gross Operating Margin",
        "Customer Support Costs",
        "Consolidated Net Income",
    ]
    en_scores = [0.96, 0.95, 0.94, 0.95, 0.93, 0.96]
    probed_en = [0]
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (en_txts[: len(c)], en_scores[: len(c)]),
    )
    monkeypatch.setattr(backend, "_probe_candidate_rec", _make_probe([], [], probed_en))
    st_en = AutoLangState()
    backend._auto_detect_and_recognize(wide_crops, cfg, acc, en_cfg, None, st_en)
    assert st_en.detected_code == "en"
    assert st_en.locked is True
    assert probed_en[0] == 0

    # 3. Credible multi-char Japanese/Chinese text in wide crops must NOT be flagged starved,
    #    whereas low-confidence CJK, single-glyph CJK hallucinations, non-finite conf, and
    #    Korean Hangul MUST be.
    _, cjk_starved = _find_starved_wide_crop_indices(
        wide_crops,
        ["売上高", "営業利益", "経常利益", "当期純利益", "総資産", "純資産"],
        [0.95, 0.94, 0.93, 0.96, 0.94, 0.95],
    )
    assert cjk_starved == []

    _, cjk_halluc_starved = _find_starved_wide_crop_indices(
        wide_crops,
        ["一", "売上高", "합계", "口", "金額", "총액"],
        [0.89, 0.45, 0.92, 0.86, float("nan"), 0.91],
    )
    assert cjk_halluc_starved == [0, 1, 2, 3, 4, 5]

    # 4. Mixed bilingual/numeric table (4 starved wide Cyrillic headers + 6 non-starved
    #    numeric/English cells): the 2.0x alnum gate evaluates strictly over starved crops so
    #    non-starved numeric cells never drown out Cyrillic recovery.
    mixed_crops = [np.full((24, 300, 3), 255, dtype=np.uint8) for _ in range(4)] + [
        np.full((24, 90, 3), 255, dtype=np.uint8) for _ in range(6)
    ]
    mixed_v6_txts = [
        "12",
        "AH",
        "OM",
        "P",
        "2026-01-15",
        "INV-004821",
        "USD 14,500",
        "SKU-998812",
        "QTY 12,340",
        "TAX 08.50%",
    ]
    mixed_v6_scores = [0.92, 0.91, 0.90, 0.89, 0.98, 0.97, 0.98, 0.96, 0.97, 0.96]
    mixed_ru_txts = [
        "Поред наше Дивизије",
        "Вардарска Дивизија",
        "Драгутин Милутиновић",
        "главна јединица била",
        "2026-01",
        "004821",
        "14,500",
        "998812",
        "12,340",
        "08.50%",
    ]
    mixed_ru_scores = [0.92, 0.91, 0.90, 0.91, 0.95, 0.94, 0.96, 0.95, 0.95, 0.94]
    probed_mixed = [0]
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (mixed_v6_txts[: len(c)], mixed_v6_scores[: len(c)]),
    )
    monkeypatch.setattr(
        backend, "_probe_candidate_rec", _make_probe(mixed_ru_txts, mixed_ru_scores, probed_mixed)
    )
    st_mixed = AutoLangState()
    backend._auto_detect_and_recognize(mixed_crops, cfg, acc, en_cfg, None, st_mixed)
    assert st_mixed.detected_code == "ru"
    assert st_mixed.locked is True

    # 5. Upside-down starved wide non-Latin crops still trigger 180° recovery even when upright
    #    v6 emitted high-conf 1-2 char homoglyphs (sa_v6_on_h and sb_v6 drop to 0.0 when starved).
    raw_h_starved = [np.full((24, 300, 3), 200, dtype=np.uint8) for _ in range(6)]
    rot180_starved = [np.full((24, 300, 3), 100, dtype=np.uint8) for _ in range(6)]
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (
            (["AH", "OM", "P", "X", "12", "H"][: len(c)], [0.92] * len(c))
            if int(c[0][0, 0, 0]) in (200, 255)
            else (["AH", "OM", "P", "X", "12", "H"][: len(c)], [0.91] * len(c))
        ),
    )

    def _probe_180_ru(
        c: list[np.ndarray], code: str, *_a: Any, **_kw: Any
    ) -> tuple[float, int, Any, str, list[str], list[float], Any, list[int]]:
        if code == "cyrillic" and int(c[0][0, 0, 0]) == 100:
            return (
                0.94,
                48,
                ru_cfg,
                " ".join(ru_txts),
                ru_txts[: len(c)],
                [0.94] * len(c),
                None,
                list(range(len(c))),
            )
        return (0.0, 0, ru_cfg, "", [""] * len(c), [0.0] * len(c), None, [])

    monkeypatch.setattr(backend, "_probe_candidate_rec", _probe_180_ru)
    ori_180: dict[str, Any] = {}
    st_180 = AutoLangState()
    backend._auto_detect_and_recognize(
        wide_crops,
        cfg,
        acc,
        en_cfg,
        None,
        st_180,
        orientation_probe=ori_180,
        orientation_180_crops=(raw_h_starved, rot180_starved),
    )
    assert ori_180.get("rotate_cw") == 180
    assert st_180.probe_hint_script == "cyrillic"

    # 6. Boundary checks on `_is_starved_wide_probe`, ultra-wide sparse CJK, and Case A bypass:
    #    - Below wide_count (3), starved_count (2), or ratio (3/9 = 0.333 < 0.35) -> False.
    #    - At exact threshold (4, 3) and (9, 4) -> True.
    assert _is_starved_wide_probe(3, 3) is False
    assert _is_starved_wide_probe(4, 2) is False
    assert _is_starved_wide_probe(9, 3) is False
    assert _is_starved_wide_probe(4, 3) is True
    assert _is_starved_wide_probe(9, 4) is True

    # Ultra-wide crop (aspect=25 -> est_latin=35, threshold=8.75): 2 CJK chars give 2+3=5 < 8.75
    # so sparse CJK hallucination on an ultra-wide crop is still flagged starved.
    ultra_wide = [np.full((24, 600, 3), 255, dtype=np.uint8)]
    _, ultra_starved = _find_starved_wide_crop_indices(ultra_wide, ["金額"], [0.92])
    assert ultra_starved == [0]

    # Case A bypass: wide crops with only high-conf 2-digit fragments (len(v6_alpha_scores)==0,
    # v6_med_all=0.95 >= 0.90, v6_low_count=0) must bypass Case A numeric deferral and lock "ru".
    probed_case_a = [0]
    monkeypatch.setattr(
        backend,
        "_recognize_crops_with_lang",
        lambda c, *_a, **_kw: (["12", "34", "56", "78", "90", "11"][: len(c)], [0.95] * len(c)),
    )
    monkeypatch.setattr(
        backend, "_probe_candidate_rec", _make_probe(ru_txts, ru_scores, probed_case_a)
    )
    st_case_a = AutoLangState()
    backend._auto_detect_and_recognize(wide_crops, cfg, acc, en_cfg, None, st_case_a)
    assert st_case_a.detected_code == "ru"
    assert st_case_a.locked is True
    assert probed_case_a[0] == 1


def test_sideways_90_270_rollback_diagnostics_backup_and_auto_lang_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rust v0.2.3: sideways 90°/270° rollback on predominantly vertical OCR tokens."""
    from types import SimpleNamespace

    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import (
        AutoLangState,
        OpenCVBackend,
        _OcrOrientationStats,
    )
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.layout import LayoutRegion, OrientationPrediction, PageLayoutResult
    from pdf_table_extractor.models import ExtractedTable, OcrToken, PageImage

    # 1. Token orientation accounting ignores NaN/Inf, tiny (<=6px), and 1-char punctuation,
    #    and does NOT flag a valid rotated matrix table with vertical headers + horizontal cells.
    stats = _OcrOrientationStats()
    stats.record(
        [
            OcrToken("|", 10.0, 10.0, 22.0, 120.0, 0.99),
            OcrToken("AB", 10.0, 10.0, 15.0, 80.0, 0.99),  # w=5 <= 6 ignored
            OcrToken("CD", float("nan"), 10.0, 40.0, 120.0, 0.99),
            OcrToken("EF", 10.0, 10.0, 30.0, float("inf"), 0.99),
        ]
    )
    assert stats.vert_count == 0
    assert stats.horiz_count == 0
    assert stats.predominantly_vertical() is False

    matrix_stats = _OcrOrientationStats()
    matrix_stats.record(
        [OcrToken("Header", 20.0 + i * 30.0, 10.0, 38.0 + i * 30.0, 100.0, 0.95) for i in range(6)]
    )
    matrix_stats.record(
        [OcrToken("Q1", 20.0, 120.0 + i * 25.0, 44.0, 138.0 + i * 25.0, 0.95) for i in range(4)]
    )
    assert matrix_stats.vert_count == 6
    assert matrix_stats.horiz_count == 4
    assert matrix_stats.predominantly_vertical() is False

    def _make_non_blank_page() -> PageImage:
        img = Image.new("RGB", (600, 800), (255, 255, 255))
        px = img.load()
        assert px is not None
        for y in range(100, 300, 4):
            for x in range(80, 520, 4):
                px[x, y] = (20, 20, 20)
        return PageImage(
            page_number=1,
            image_index=0,
            image=img,
            width=600,
            height=800,
            source_mode="image",
        )

    acc = _cpu_acc()
    cfg = ExtractionConfig(
        device="cpu",
        ocr_lang="auto",
        layout="auto",
        borderless_tables=True,
        auto_rotate=True,
        deskew=False,
        workers=1,
    )
    en_cfg = resolve_rapidocr_config("en")
    ru_cfg = resolve_rapidocr_config("ru")
    empty_layout = PageLayoutResult(regions=(), tables=(), pictures=(), captions=())

    # 2. High-confidence (0.94) mistaken 90°/270° doc_ori turn whose OCR tokens come out
    #    predominantly vertical must roll back to upright 0° (rot_holder == []) without
    #    enabling expensive orientation_probe.
    backend_sw = OpenCVBackend()
    monkeypatch.setattr(
        backend_sw,
        "_get_orientation_classifier",
        lambda *_a, **_kw: SimpleNamespace(
            predict=lambda *_p: OrientationPrediction(
                angle_deg=270, rotate_cw_to_upright=90, confidence=0.94
            )
        ),
    )
    monkeypatch.setattr(
        backend_sw,
        "_get_layout_detector",
        lambda *_a, **_kw: SimpleNamespace(detect=lambda *_a, **_kw: empty_layout),
    )
    seen_angles: list[int] = []
    seen_probe_enabled: list[bool] = []

    def _fake_extract_sw(
        work_page: PageImage,
        *_args: Any,
        orientation_probe: Any = None,
        **_kwargs: Any,
    ) -> tuple[list[ExtractedTable], bool, int | None]:
        seen_angles.append(work_page.rotation_angle)
        seen_probe_enabled.append(orientation_probe is not None)
        backend_sw._record_ocr_invoked()
        if work_page.rotation_angle == 90:
            backend_sw._record_ocr_token_orientations(
                [
                    OcrToken("McDonald's", 40.0 + i * 40.0, 40.0, 60.0 + i * 40.0, 220.0, 0.92)
                    for i in range(5)
                ]
            )
            bad = ExtractedTable(
                page_number=1,
                table_index_on_page=1,
                rows=[["sideways", "noise"]],
                bbox=None,
                backend="opencv",
            )
            return [bad], True, None
        backend_sw._record_ocr_token_orientations(
            [
                OcrToken("McDonald's", 40.0, 40.0 + i * 40.0, 220.0, 60.0 + i * 40.0, 0.95)
                for i in range(5)
            ]
        )
        good = ExtractedTable(
            page_number=1,
            table_index_on_page=1,
            rows=[["QTY", "ITEM"]],
            bbox=None,
            backend="opencv",
        )
        return [good], True, None

    monkeypatch.setattr(backend_sw, "_extract_layout_regions_and_grids", _fake_extract_sw)
    with backend_sw._capture_rotated_page() as rot_sw:
        tables_sw, _ = backend_sw.extract_with_metadata(_make_non_blank_page(), cfg, acc)
    assert seen_angles == [90, 0]
    assert seen_probe_enabled == [False, False]
    assert rot_sw == []
    assert len(tables_sw) == 1
    assert tables_sw[0].rows[0] == ["QTY", "ITEM"]

    # 3. Zero-table borderless fallback sideways rollback (`fb_sideways`), zero-table isolation,
    #    and rotated backup preservation when upright 0° yields 0 tables.
    def _run_fb_case(
        *, orig_extracts_table: bool, orig_runs_ocr: bool, extract_returns_backup: bool
    ) -> tuple[list[ExtractedTable], list[PageImage], AutoLangState]:
        be = OpenCVBackend()
        monkeypatch.setattr(
            be,
            "_get_orientation_classifier",
            lambda *_a, **_kw: SimpleNamespace(
                predict=lambda *_p: OrientationPrediction(
                    angle_deg=270, rotate_cw_to_upright=90, confidence=0.95
                )
            ),
        )

        def _detect(rgb: Any, **_kw: Any) -> PageLayoutResult:
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            if not orig_runs_ocr and w < h:
                # Upright 0° looks like a prose page (tall text block) -> skips fallback OCR.
                return PageLayoutResult(
                    regions=(LayoutRegion("text", 0.95, 20.0, 20.0, float(w - 20), float(h - 20)),),
                    tables=(),
                    pictures=(),
                    captions=(),
                )
            pic = LayoutRegion("picture", 0.92, 0.0, 0.0, float(w), float(h))
            return PageLayoutResult(regions=(pic,), tables=(), pictures=(pic,), captions=())

        monkeypatch.setattr(
            be, "_get_layout_detector", lambda *_a, **_kw: SimpleNamespace(detect=_detect)
        )

        def _fake_extract_reg(
            work_page: PageImage,
            *_args: Any,
            effective_auto: AutoLangState | None = None,
            **_kwargs: Any,
        ) -> tuple[list[ExtractedTable], bool, int | None]:
            if extract_returns_backup and work_page.rotation_angle == 90:
                assert effective_auto is not None
                effective_auto.resolved = ru_cfg
                effective_auto.detected_code = "ru"
                effective_auto.locked = True
                effective_auto.uncertain = False
                be._record_ocr_invoked()
                be._record_ocr_token_orientations(
                    [
                        OcrToken("Backup", 40.0 + i * 40.0, 40.0, 60.0 + i * 40.0, 180.0, 0.92)
                        for i in range(5)
                    ]
                )
                tbl = ExtractedTable(
                    page_number=1,
                    table_index_on_page=1,
                    rows=[["ColA", "ColB"]],
                    bbox=None,
                    backend="opencv",
                )
                return [tbl], True, None
            return [], False, None

        def _fake_dispatch_ocr(
            work_page: PageImage,
            *_args: Any,
            auto_state: AutoLangState | None = None,
            **_kwargs: Any,
        ) -> list[OcrToken]:
            be._record_ocr_invoked()
            assert auto_state is not None
            if work_page.rotation_angle == 90:
                auto_state.resolved = ru_cfg
                auto_state.detected_code = "ru"
                auto_state.locked = True
                auto_state.uncertain = True
                auto_state.failed_probe_pages = 2
                toks = [
                    OcrToken("Vertical", 40.0 + i * 50.0, 40.0, 60.0 + i * 50.0, 200.0, 0.90)
                    for i in range(6)
                ]
                be._record_ocr_token_orientations(toks)
                return toks
            auto_state.resolved = en_cfg
            auto_state.detected_code = "en"
            auto_state.locked = True
            auto_state.uncertain = False
            auto_state.failed_probe_pages = 0
            if not orig_extracts_table:
                return []
            toks = [
                OcrToken("Item", 60.0, 80.0, 180.0, 110.0, 0.96),
                OcrToken("Price", 380.0, 80.0, 500.0, 110.0, 0.96),
                OcrToken("Burger", 60.0, 140.0, 200.0, 170.0, 0.95),
                OcrToken("12.50", 380.0, 140.0, 500.0, 170.0, 0.97),
                OcrToken("Fries", 60.0, 200.0, 180.0, 230.0, 0.95),
                OcrToken("4.50", 380.0, 200.0, 500.0, 230.0, 0.97),
                OcrToken("Drink", 60.0, 260.0, 180.0, 290.0, 0.95),
                OcrToken("3.00", 380.0, 260.0, 500.0, 290.0, 0.97),
            ]
            be._record_ocr_token_orientations(toks)
            return toks

        monkeypatch.setattr(be, "_extract_layout_regions_and_grids", _fake_extract_reg)
        monkeypatch.setattr(be, "_dispatch_selective_ocr", _fake_dispatch_ocr)
        auto = AutoLangState()
        with be._capture_rotated_page() as rot_h:
            tbls, _ = be.extract_with_metadata(_make_non_blank_page(), cfg, acc, auto_state=auto)
        return tbls, list(rot_h), auto

    # Case 2a: fb_sideways rolls back to 0° fallback and commits orig_auto ("en", !uncertain).
    tbls_fb, rot_fb, auto_fb = _run_fb_case(
        orig_extracts_table=True, orig_runs_ocr=True, extract_returns_backup=False
    )
    assert rot_fb == []
    assert len(tbls_fb) == 1
    assert auto_fb.detected_code == "en"
    assert auto_fb.uncertain is False

    # Case 2b: Zero-table sideways 90° with vertical tokens while upright 0° cleanly skips OCR
    #          must discard sideways tentative_auto and return rotated_angle == None.
    tbls_zero, rot_zero, auto_zero = _run_fb_case(
        orig_extracts_table=False, orig_runs_ocr=False, extract_returns_backup=False
    )
    assert rot_zero == []
    assert tbls_zero == []
    assert auto_zero.locked is False
    assert auto_zero.detected_code is None
    assert auto_zero.uncertain is False

    # Case 2c: If sideways 90° extracted a table and upright 0° finds 0 tables, keep rotated backup.
    tbls_bak, rot_bak, _auto_bak = _run_fb_case(
        orig_extracts_table=False, orig_runs_ocr=True, extract_returns_backup=True
    )
    assert len(rot_bak) == 1
    assert rot_bak[0].rotation_angle == 90
    assert len(tbls_bak) == 1
    assert tbls_bak[0].rows[0] == ["ColA", "ColB"]

    # 4. Real `_dispatch_selective_ocr` wiring records OCR token orientations into TLS both at
    #    1:1 scale and after anisotropic `inv_sx != inv_sy` coordinate rescaling.
    be_disp = OpenCVBackend()
    disp_orient = _OcrOrientationStats()
    be_disp._tls.page_ocr_orient = disp_orient
    try:
        # 4a. 1:1 scale: 1 horizontal token (120x20) + 1 vertical token (20x120).
        monkeypatch.setattr(
            be_disp,
            "_run_selective_page_ocr",
            lambda *_a, **_kw: [
                OcrToken("Header", 10.0, 10.0, 130.0, 30.0, 0.95),
                OcrToken("Sideways", 200.0, 10.0, 220.0, 130.0, 0.95),
            ],
        )
        be_disp._dispatch_selective_ocr(
            _make_non_blank_page(),
            cfg,
            acc,
            en_cfg,
            [],
            detect_borderless=False,
            crop_box=None,
        )
        assert (disp_orient.horiz_count, disp_orient.vert_count) == (1, 1)

        # 4b. Anisotropic upgrade (600x800 page -> 1200x800 full RGB, inv_sx=0.5, inv_sy=1.0):
        #     OCR-space box 40x30 (horizontal) rescales to 20x30 in page space (h >= 1.35 * w)
        #     so it must be classified as vertical, NOT horizontal!
        disp_orient.reset()
        aniso_page = PageImage(
            page_number=1,
            image_index=0,
            image=Image.new("L", (600, 800), 255),
            width=600,
            height=800,
            source_mode="render",
            ensure_full_rgb=lambda: Image.new("RGB", (1200, 800), (255, 255, 255)),
        )
        monkeypatch.setattr(
            be_disp,
            "_run_selective_page_ocr",
            lambda *_a, **_kw: [OcrToken("Item", 100.0, 100.0, 140.0, 130.0, 0.95)],
        )
        rescaled = be_disp._dispatch_selective_ocr(
            aniso_page,
            cfg,
            acc,
            en_cfg,
            [],
            detect_borderless=False,
            crop_box=None,
        )
        assert rescaled[0].width == pytest.approx(20.0)
        assert rescaled[0].height == pytest.approx(30.0)
        assert (disp_orient.horiz_count, disp_orient.vert_count) == (0, 1)
    finally:
        be_disp._tls.page_ocr_orient = None

    # 5. `probe_ran_fallback=True` checks the effective probe-rotated angle `(work + rot_cw) % 360`:
    #    - 5a: doc_ori=90° (0.76) + probe rot_cw=90° -> effective 180° (not sideways) keeps 180°.
    #    - 5b: doc_ori=180° (0.76) + probe rot_cw=90° -> effective 270° (sideways) rolls back to 0°.
    def _run_probe_fallback_case(
        initial_angle_deg: int, initial_rot_cw: int, probe_rot_cw: int
    ) -> tuple[list[PageImage], AutoLangState]:
        be_pf = OpenCVBackend()
        monkeypatch.setattr(
            be_pf,
            "_get_orientation_classifier",
            lambda *_a, **_kw: SimpleNamespace(
                predict=lambda *_p: OrientationPrediction(
                    angle_deg=initial_angle_deg,
                    rotate_cw_to_upright=initial_rot_cw,
                    confidence=0.76,
                )
            ),
        )

        def _detect_pf(rgb: Any, **_kw: Any) -> PageLayoutResult:
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            return PageLayoutResult(
                regions=(LayoutRegion("text", 0.95, 20.0, 20.0, float(w - 20), float(h - 20)),),
                tables=(),
                pictures=(),
                captions=(),
            )

        monkeypatch.setattr(
            be_pf, "_get_layout_detector", lambda *_a, **_kw: SimpleNamespace(detect=_detect_pf)
        )
        first_call = [True]

        def _extract_pf(
            work_page: PageImage,
            *_args: Any,
            effective_auto: AutoLangState | None = None,
            **_kwargs: Any,
        ) -> tuple[list[ExtractedTable], bool, int | None]:
            if first_call[0]:
                first_call[0] = False
                return [], True, probe_rot_cw
            if work_page.rotation_angle != 0:
                assert effective_auto is not None
                effective_auto.resolved = ru_cfg
                effective_auto.detected_code = "ru"
                effective_auto.locked = True
                effective_auto.uncertain = False
                be_pf._record_ocr_invoked()
                be_pf._record_ocr_token_orientations(
                    [
                        OcrToken("Vert", 40.0 + i * 40.0, 40.0, 60.0 + i * 40.0, 180.0, 0.90)
                        for i in range(5)
                    ]
                )
                return [], True, None
            # Upright 0° skips OCR (tall prose page, orig_ocr=False).
            return [], False, None

        monkeypatch.setattr(be_pf, "_extract_layout_regions_and_grids", _extract_pf)
        auto_pf = AutoLangState()
        with be_pf._capture_rotated_page() as rot_pf:
            be_pf.extract_with_metadata(_make_non_blank_page(), cfg, acc, auto_state=auto_pf)
        return list(rot_pf), auto_pf

    rot_180_eff, auto_180_eff = _run_probe_fallback_case(270, 90, 90)
    assert len(rot_180_eff) == 1
    assert rot_180_eff[0].rotation_angle == 180
    assert auto_180_eff.detected_code == "ru"

    rot_270_eff, auto_270_eff = _run_probe_fallback_case(180, 180, 90)
    assert rot_270_eff == []
    assert auto_270_eff.locked is False
    assert auto_270_eff.detected_code is None
