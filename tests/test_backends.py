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

    # 2. Non-English Latin/Cyrillic on PyTorch ROCm picks PP-OCRv4/mobile (valid Torch weights!)
    #    and omits unused Cls.engine_type since Global.use_cls=False.
    de_torch = build_rapidocr_params(ExtractionConfig(ocr_lang="de"), rocm_torch_acc)
    assert de_torch["Det.engine_type"] == EngineType.TORCH
    assert de_torch["Rec.engine_type"] == EngineType.TORCH
    assert de_torch["Rec.ocr_version"] == OCRVersion.PPOCRV4
    assert de_torch["Rec.model_type"] == ModelType.MOBILE
    assert "Rec.model_path" not in de_torch
    assert "Cls.engine_type" not in de_torch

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
    # Pure native-text multi-page PDFs parallelize OpenCV grids even when GPU is configured.
    assert _resolve_page_workers(ExtractionConfig(workers=4), cuda_acc, 8, 0) == 4
    assert _resolve_page_workers(ExtractionConfig(workers=0), _cpu_acc(), 1, 1) == 1

    # 5. Parallel extract_pages preserves exact page order, reports progress for every page,
    #    and guarantees exclusive worker ownership (no two threads ever share one backend).
    import threading
    import time

    pages = [
        PageImage(i, 0, Image.new("RGB", (100, 100), (255, 255, 255)), 100, 100, "image")
        for i in (1, 2, 3, 4, 5, 6)
    ]
    progress_hits: list[tuple[int, int, str]] = []
    active_ids: set[int] = set()
    active_lock = threading.Lock()
    concurrent_collision = False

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
        time.sleep(0.01)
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
    assert [tbls for tbls, _, _ in out] == [[1], [2], [3], [4], [5], [6]]
    assert all(kept is not None for _, _, kept in out)
    assert len(progress_hits) == 6


def test_hybrid_stamped_pdf_auto_falls_back_to_ocr_and_preserves_mixed_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 #1: Stamped/hybrid PDFs with native header text + raster table auto-fallback to OCR."""
    from PIL import Image

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.cv_tables import DetectedGrid, OcrToken
    from pdf_table_extractor.models import PageImage
    from tests.conftest import render_table_page_image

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
    import time
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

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

    class _SlowDownloadFakeRapidOCR:
        use_det = True
        use_cls = False
        use_rec = True

        def __init__(self, params: dict[str, Any] | None = None) -> None:
            _ = params

        def _load_det_model(self) -> None:
            nonlocal active_inits, max_concurrent_inits, eager_loads
            with counter_lock:
                active_inits += 1
                max_concurrent_inits = max(max_concurrent_inits, active_inits)
                eager_loads += 1
            time.sleep(0.02)
            with counter_lock:
                active_inits -= 1

        def _load_rec_model(self) -> None:
            nonlocal active_inits, max_concurrent_inits, eager_loads
            with counter_lock:
                active_inits += 1
                max_concurrent_inits = max(max_concurrent_inits, active_inits)
                eager_loads += 1
            time.sleep(0.02)
            with counter_lock:
                active_inits -= 1

    monkeypatch.setattr("rapidocr.RapidOCR", _SlowDownloadFakeRapidOCR)
    resolved_en = resolve_rapidocr_config("en")
    backends = [OpenCVBackend() for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(b._get_ocr, ExtractionConfig(device="cpu"), _cpu_acc(), resolved_en)
            for b in backends
        ]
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
    ocr_counter_lock = threading.Lock()

    def _serial_fake_ocr(_img: Any) -> Any:
        nonlocal ocr_active, ocr_max_active
        with ocr_counter_lock:
            ocr_active += 1
            ocr_max_active = max(ocr_max_active, ocr_active)
        time.sleep(0.015)
        with ocr_counter_lock:
            ocr_active -= 1
        return SimpleNamespace(txts=(), scores=(), boxes=())

    shared_direct = OpenCVBackend()
    monkeypatch.setattr(shared_direct, "_get_ocr", lambda _c, _a, _r: _serial_fake_ocr)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                shared_direct._run_page_ocr, native_pg, ExtractionConfig(), _cpu_acc(), resolved_en
            )
            for _ in range(4)
        ]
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
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl)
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

    # Auto pool lowers worker threads when a later batch grows (prevents CPU oversubscription).
    monkeypatch.setattr(ob, "_detect_available_cpus", lambda: 12)
    auto_backend = ob.OpenCVBackend()
    small_batch = auto_backend._checkout_worker_backends(2)
    assert [w._ort_intra_threads for w in small_batch] == [4, 4]
    auto_backend._return_worker_backends(small_batch)
    large_batch = auto_backend._checkout_worker_backends(8)
    assert all(w._ort_intra_threads == 1 for w in large_batch)
    auto_backend._return_worker_backends(large_batch)
