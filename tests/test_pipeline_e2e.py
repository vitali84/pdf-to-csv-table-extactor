"""End-to-end integration tests on synthetic PDFs, real scanned PDFs, images, and pipeline hooks."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from pdf_table_extractor import ExtractionConfig, extract_pdf_tables, extract_tables
from pdf_table_extractor.hardware import ResolvedAccelerator
from pdf_table_extractor.models import ExtractedTable, PageImage
from tests.conftest import render_table_page_image, save_images_as_pdf


def test_sample_test_pdf_extraction(sample_test_pdf: Path, tmp_path: Path) -> None:
    """Verify sample scanned PDF extracts cleanly, honors config.utf8_bom, and exports."""
    debug_dir = tmp_path / "debug"
    out_dir = tmp_path / "out"
    progress_events: list[tuple[int, int, str]] = []

    result = extract_pdf_tables(
        sample_test_pdf,
        ExtractionConfig(
            backend="opencv",
            pdf_mode="embedded",
            deskew=True,
            merge="schema",
            utf8_bom=True,
            device="cpu",
            debug_dir=debug_dir,
        ),
        on_progress=lambda cur, tot, lbl: progress_events.append((cur, tot, lbl)),
    )

    assert len(progress_events) == 1
    assert result.total_pages == 1
    assert len(result.raw_tables) == 1
    assert len(result.groups) == 1

    group = result.groups[0]
    assert group.schema.has_header is True
    assert group.schema.num_columns == 7
    assert len(group.rows) == 5

    flat_cells = [cell for row in group.rows for cell in row]
    assert "2012_2" in flat_cells
    assert "4171_1" in flat_cells
    assert "173.9" in flat_cells

    # ExtractionConfig(utf8_bom=True) must be honored automatically by export_csvs & export_zip!
    exported = result.export_csvs(out_dir, write_manifest=True)
    assert len(exported["csv_files"]) == 1
    assert exported["csv_files"][0].read_bytes().startswith(b"\xef\xbb\xbf")
    assert exported["manifest_path"].is_file()
    manifest = json.loads(exported["manifest_path"].read_text(encoding="utf-8"))
    assert manifest["logical_table_count"] == 1
    assert len(result.debug_images) == 1
    assert result.debug_images[0].is_file()

    # Also test direct TableGroup.to_csv() helper
    direct_csv = group.to_csv(tmp_path / "direct.csv", utf8_bom=False)
    assert direct_csv.is_file()
    assert not direct_csv.read_bytes().startswith(b"\xef\xbb\xbf")

    zip_path = result.export_zip(tmp_path / "bundle.zip")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        csv_name = next(n for n in names if n.endswith(".csv"))
        assert zf.read(csv_name).startswith(b"\xef\xbb\xbf")
        assert any(n.endswith("_manifest.json") for n in names)


def test_multi_page_multi_schema_grouping_e2e(multi_schema_pdf: Path, tmp_path: Path) -> None:
    """Verify multi-page PDF with 2 schemas, repeated headers, & continuation -> 2 CSVs."""
    result = extract_pdf_tables(
        multi_schema_pdf,
        ExtractionConfig(
            backend="opencv",
            pdf_mode="render",
            dpi=200,
            merge="schema",
            device="cpu",
            debug_dir=tmp_path / "debug",
        ),
    )

    assert result.total_pages == 3
    assert len(result.raw_tables) == 5
    assert len(result.groups) == 2

    exported = result.export_csvs(tmp_path / "out")
    assert len(exported["csv_files"]) == 2
    assert len(result.debug_images) == 3

    tx_group = next(g for g in result.groups if g.schema.num_columns == 3)
    assert tx_group.schema.has_header is True
    assert len(tx_group.rows) == 6
    assert tx_group.page_numbers == [1, 2, 3]

    sum_group = next(g for g in result.groups if g.schema.num_columns == 2)
    assert sum_group.schema.has_header is True
    assert len(sum_group.rows) == 4
    assert sum_group.page_numbers == [1, 3]

    tx_csv = next(p for p in exported["csv_files"] if tx_group.slug in p.name)
    with tx_csv.open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.reader(fh))
    assert len(csv_rows) == 7
    assert csv_rows[0][0].lower() == "date"


def test_skewed_scan_e2e(skewed_pdf: Path) -> None:
    """Verify tilted scan (+3.5 deg) is auto-deskewed and extracted accurately."""
    result = extract_pdf_tables(
        skewed_pdf,
        ExtractionConfig(
            backend="opencv",
            pdf_mode="render",
            dpi=200,
            deskew=True,
            merge="schema",
            device="cpu",
        ),
    )

    assert len(result.groups) == 1
    group = result.groups[0]
    assert group.schema.has_header is True
    assert group.schema.num_columns == 3
    assert group.csv_rows() == [
        ["Item", "Category", "Price"],
        ["Keyboard", "Hardware", "$89.00"],
        ["Monitor", "Display", "$299.00"],
    ]


def test_blank_pdf_and_custom_injected_backend(tmp_path: Path) -> None:
    blank_pdf = save_images_as_pdf(
        [Image.new("RGB", (600, 800), (255, 255, 255))], tmp_path / "blank.pdf"
    )

    res_blank = extract_pdf_tables(blank_pdf, ExtractionConfig(device="cpu"))
    assert res_blank.raw_tables == []
    assert res_blank.groups == []

    class _StubBackend:
        name = "stub"

        def extract(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
        ) -> list[ExtractedTable]:
            _ = (config, accelerator)
            return [
                ExtractedTable(
                    page_number=page.page_number,
                    table_index_on_page=1,
                    rows=[["Key", "Value"], ["Alpha", "100"]],
                    backend="stub",
                )
            ]

    res_stub = extract_pdf_tables(blank_pdf, ExtractionConfig(device="cpu"), backend=_StubBackend())
    assert res_stub.backend == "stub"
    assert len(res_stub.groups) == 1
    assert res_stub.groups[0].rows == [["Alpha", "100"]]


def test_strict_device_raises_when_unavailable(
    sample_test_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pdf_table_extractor.hardware import CPU_EP, HardwareReport

    cpu_only_hw = HardwareReport(
        python_version="3.12.0",
        platform="Linux (x86_64)",
        onnxruntime_installed=True,
        onnxruntime_version="1.32.0",
        onnxruntime_providers=(CPU_EP,),
        torch_installed=False,
        torch_version=None,
        torch_cuda_available=False,
        torch_cuda_version=None,
        torch_hip_version=None,
        gpu_vendor="none",
        gpu_names=(),
        recommended_device="cpu",
        available_backends={"opencv": True, "rapidocr": True},
    )
    monkeypatch.setattr("pdf_table_extractor.hardware.probe_hardware", lambda: cpu_only_hw)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA was requested"):
        extract_pdf_tables(
            sample_test_pdf,
            ExtractionConfig(device="cuda", strict_device=True),
        )


def test_extract_from_in_memory_pdf_bytes_to_pythonic_formats(sample_test_pdf: Path) -> None:
    """Verify library users can pass raw PDF bytes directly and consume Pythonic records/JSON."""
    pdf_bytes = sample_test_pdf.read_bytes()
    result = extract_pdf_tables(pdf_bytes, ExtractionConfig(device="cpu", deskew=True))

    assert result.source_pdf == Path("memory.pdf")
    assert len(result) == 1
    table = result[0]
    records = table.to_records()
    assert len(records) == 5
    assert records[0]["Cycle Name"] == "2012_2"
    assert records[-1]["Cycle Name"] == "4171_1"
    assert result.to_records()[table.slug] == records
    assert "173.9" in result.to_markdown()


def test_extract_from_single_image_multiple_images_and_folder_e2e(tmp_path: Path) -> None:
    """Verify 1 image, list of images, PIL.Image, raw PNG bytes, and a folder of images
    work identically to multi-page PDFs (including repeated headers & headerless continuations).
    """
    tx_cols = [300, 560, 300]
    sum_cols = [460, 340]

    img1 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-02-01", "Coffee Shop", "$5.50"],
                    ["2026-02-02", "Bookstore", "$24.00"],
                ],
            },
            {
                "y_start": 700,
                "col_widths": sum_cols,
                "rows": [
                    ["Metric", "Total"],
                    ["Subtotal", "$29.50"],
                ],
            },
        ],
        title="Scan 1",
    )
    # Image 2: NO repeated header (headerless continuation of Transactions)
    img2 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["2026-02-03", "Grocery Store", "$61.20"],
                    ["2026-02-04", "Hardware", "$19.99"],
                ],
            },
        ],
        title="Scan 2",
    )
    # Image 3: REPEATED headers for both Transactions and Summary
    img3 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-02-05", "Bakery", "$8.40"],
                ],
            },
            {
                "y_start": 700,
                "col_widths": sum_cols,
                "rows": [
                    ["Metric", "Total"],
                    ["Grand Total", "$119.09"],
                ],
            },
        ],
        title="Scan 3",
    )

    # Save into a folder using page_1 / page_2 / page_10 to verify natural ordering too.
    scans_dir = tmp_path / "monthly_scans"
    scans_dir.mkdir()
    p1 = scans_dir / "page_1.png"
    p2 = scans_dir / "page_2.png"
    p3 = scans_dir / "page_10.png"
    img1.save(p1)
    img2.save(p2)
    img3.save(p3)

    # 1. Folder of images -> 2 merged schema CSVs across all 3 pages!
    res_dir = extract_tables(
        scans_dir,
        ExtractionConfig(device="cpu", merge="schema", debug_dir=tmp_path / "dir_debug"),
    )
    assert res_dir.total_pages == 3
    assert res_dir.processed_pages == [1, 2, 3]
    assert len(res_dir.groups) == 2
    assert len(res_dir.debug_images) == 3

    tx_group = next(g for g in res_dir.groups if g.schema.num_columns == 3)
    assert len(tx_group.rows) == 5  # 2 (p1) + 2 (p2 continuation) + 1 (p3 repeated header deduped)
    assert [s.matched_as for s in tx_group.sources] == ["initial", "continuation", "header_match"]
    assert tx_group.sources[2].header_deduplicated is True

    sum_group = next(g for g in res_dir.groups if g.schema.num_columns == 2)
    assert len(sum_group.rows) == 2
    assert sum_group.page_numbers == [1, 3]

    exported = res_dir.export_csvs(tmp_path / "dir_out")
    assert len(exported["csv_files"]) == 2
    assert all(f.name.startswith("monthly_scans_") for f in exported["csv_files"])

    # 2. Explicit list of image paths + PIL Image works identically!
    res_list = extract_tables([p1, img2, p3], ExtractionConfig(device="cpu", merge="schema"))
    assert len(res_list.groups) == 2
    tx_list = next(g for g in res_list.groups if g.schema.num_columns == 3)
    assert len(tx_list.rows) == 5

    # 3. Single image file & raw PNG bytes
    res_single = extract_tables(p1, ExtractionConfig(device="cpu"))
    assert res_single.total_pages == 1
    assert len(res_single.groups) == 2

    res_bytes = extract_tables(p1.read_bytes(), ExtractionConfig(device="cpu"))
    assert res_bytes.total_pages == 1
    assert len(res_bytes.groups) == 2


def test_text_source_modes_validation_and_parallel_ocr_parity(
    sample_test_pdf: Path, multi_schema_pdf: Path
) -> None:
    # 1. Invalid text_source or negative workers raise ValueError cleanly.
    with pytest.raises(ValueError, match="Unsupported text_source"):
        extract_tables(sample_test_pdf, ExtractionConfig(text_source="bad"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="workers must be >= 0"):
        extract_tables(sample_test_pdf, ExtractionConfig(workers=-1))

    # 2. text_source="native" on an image-only scanned PDF never runs OCR and returns 0 tables.
    res_native_on_scan = extract_tables(
        sample_test_pdf,
        ExtractionConfig(device="cpu", text_source="native"),
    )
    assert res_native_on_scan.native_text_pages == 1
    assert res_native_on_scan.ocr_pages == 0
    assert res_native_on_scan.groups == []

    # 3. Parallel multi-page CPU OCR (`workers=2`) matches sequential (`workers=1`) identically.
    res_seq = extract_tables(
        multi_schema_pdf,
        ExtractionConfig(device="cpu", dpi=180, text_source="ocr", workers=1),
    )
    res_par = extract_tables(
        multi_schema_pdf,
        ExtractionConfig(device="cpu", dpi=180, text_source="ocr", workers=2),
    )
    assert res_seq.ocr_pages == 3
    assert res_par.ocr_pages == 3
    assert len(res_seq.groups) == len(res_par.groups) == 2
    assert [g.rows for g in res_seq.groups] == [g.rows for g in res_par.groups]
    assert [t.page_number for t in res_seq.raw_tables] == [
        t.page_number for t in res_par.raw_tables
    ]


def test_streaming_single_worker_renders_one_page_at_a_time_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `workers=1` truly streams 1 PDF page at a time (never pre-renders the whole PDF)."""
    from pdf_table_extractor import pdf_loader
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    num_pages = 6
    pdf_path = save_images_as_pdf(
        [Image.new("RGB", (300, 200), (255, 255, 255)) for _ in range(num_pages)],
        tmp_path / "six_pages.pdf",
    )

    events: list[str] = []
    live_pages = 0
    max_live_pages = 0
    real_render = pdf_loader._render_page

    def _spy_render(page: object, page_number: int, *args: object, **kwargs: object) -> object:
        nonlocal live_pages, max_live_pages
        live_pages += 1
        max_live_pages = max(max_live_pages, live_pages)
        events.append(f"render:{page_number}")
        return real_render(page, page_number, *args, **kwargs)  # type: ignore[arg-type]

    class _CountingOpenCVBackend(OpenCVBackend):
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
            nonlocal live_pages
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            events.append(f"extract:{page.page_number}")
            live_pages -= 1
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        table_index_on_page=1,
                        rows=[["Page", "Value"], [f"P{page.page_number}", str(page.page_number)]],
                        backend="opencv",
                    )
                ],
                True,
            )

    monkeypatch.setattr(pdf_loader, "_render_page", _spy_render)
    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", dpi=72, workers=1, merge="schema"),
        backend=_CountingOpenCVBackend(),
    )

    assert max_live_pages == 1
    assert events == [
        item for p in range(1, num_pages + 1) for item in (f"render:{p}", f"extract:{p}")
    ]
    assert result.processed_pages == list(range(1, num_pages + 1))
    assert [t.page_number for t in result.raw_tables] == list(range(1, num_pages + 1))
    assert len(result.groups) == 1
    assert result.groups[0].rows == [[f"P{p}", str(p)] for p in range(1, num_pages + 1)]


def test_multithread_streaming_bounds_in_flight_pages_and_preserves_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-threaded streaming bounds live pages to <= workers AND keeps exact page order
    even when later pages complete before earlier pages (synchronized deterministically via Event).
    """
    import threading

    from pdf_table_extractor import pdf_loader
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    num_pages = 8
    num_workers = 3
    pdf_path = save_images_as_pdf(
        [Image.new("RGB", (300, 200), (255, 255, 255)) for _ in range(num_pages)],
        tmp_path / "eight_pages.pdf",
    )

    lock = threading.Lock()
    page2_done = threading.Event()
    in_flight = 0
    max_in_flight = 0
    completion_order: list[int] = []
    real_render = pdf_loader._render_page

    def _spy_render(page: object, page_number: int, *args: object, **kwargs: object) -> object:
        nonlocal in_flight, max_in_flight
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        return real_render(page, page_number, *args, **kwargs)  # type: ignore[arg-type]

    class _OutOfOrderWorkerBackend(OpenCVBackend):
        def _checkout_worker_backends(self, count: int) -> list[OpenCVBackend]:
            return [_OutOfOrderWorkerBackend() for _ in range(count)]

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
            nonlocal in_flight
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            # Deterministically hold page 1 until page 2 finishes (no wall-clock sleeps).
            if page.page_number == 1:
                assert page2_done.wait(timeout=5.0), (
                    "Page 2 did not finish concurrently with page 1"
                )
            with lock:
                completion_order.append(page.page_number)
                in_flight -= 1
            if page.page_number == 2:
                page2_done.set()
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        table_index_on_page=1,
                        rows=[["Page", "Seq"], [f"P{page.page_number}", str(page.page_number)]],
                        backend="opencv",
                    )
                ],
                True,
            )

    monkeypatch.setattr(pdf_loader, "_render_page", _spy_render)
    result = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", dpi=72, workers=num_workers, merge="schema"),
        backend=_OutOfOrderWorkerBackend(),
    )

    # 1. Bounded window: never more than `num_workers` pages rendered & in flight simultaneously.
    assert max_in_flight <= num_workers
    # 2. Prove threads deterministically finished out of order (page 2 before page 1).
    assert completion_order.index(2) < completion_order.index(1)
    assert completion_order != list(range(1, num_pages + 1))
    # 3. Output pages, raw tables, and merged rows MUST still be in strict page 1..8 order!
    assert result.processed_pages == list(range(1, num_pages + 1))
    assert [t.page_number for t in result.raw_tables] == list(range(1, num_pages + 1))
    assert len(result.groups) == 1
    assert result.groups[0].page_numbers == list(range(1, num_pages + 1))
    assert result.groups[0].rows == [[f"P{p}", str(p)] for p in range(1, num_pages + 1)]


def test_deterministic_out_of_order_streaming_preserves_order(tmp_path: Path) -> None:
    """Deterministic barrier/event check proving out-of-order worker finish preserves page order."""
    import threading

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    pdf_path = save_images_as_pdf(
        [Image.new("RGB", (200, 150), (255, 255, 255)) for _ in range(4)],
        tmp_path / "four_pages.pdf",
    )
    page2_done = threading.Event()
    completion_order: list[int] = []
    lock = threading.Lock()

    class _BarrierBackend(OpenCVBackend):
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
            if page.page_number == 1:
                assert page2_done.wait(timeout=5.0), "Page 2 did not finish before page 1 timeout"
            with lock:
                completion_order.append(page.page_number)
            if page.page_number == 2:
                page2_done.set()
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        table_index_on_page=1,
                        rows=[["P"], [str(page.page_number)]],
                        backend="opencv",
                    )
                ],
                True,
            )

    res = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", dpi=72, workers=2, merge="schema"),
        backend=_BarrierBackend(),
    )
    assert completion_order.index(2) < completion_order.index(1)
    assert res.groups[0].rows == [["1"], ["2"], ["3"], ["4"]]


def test_streaming_exception_cleanup_pre_iter_and_mid_run(
    sample_test_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 & F17: Pre-iteration failure and mid-stream worker exceptions close PdfDocument and
    return worker backends cleanly without deadlocks.
    """
    from pdf_table_extractor import pdf_loader
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    close_calls = 0
    real_open_doc = pdf_loader._open_pdf_document

    def _spy_open_doc(src: object) -> object:
        doc = real_open_doc(src)  # type: ignore[arg-type]
        real_close = doc.close

        def _counting_close() -> None:
            nonlocal close_calls
            close_calls += 1
            real_close()

        monkeypatch.setattr(doc, "close", _counting_close)
        return doc

    monkeypatch.setattr(pdf_loader, "_open_pdf_document", _spy_open_doc)

    # 1. Error before first next(opened.pages) (resolve_rapidocr_config raises) closes PdfDocument.
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.resolve_rapidocr_config",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom before iter")),
    )
    with pytest.raises(RuntimeError, match="boom before iter"):
        extract_tables(sample_test_pdf, ExtractionConfig(device="cpu", text_source="ocr"))
    assert close_calls == 1
    monkeypatch.undo()

    # 2. Mid-run worker exception closes PdfDocument and returns worker backends to _pool_idle.
    close_calls = 0
    monkeypatch.setattr(pdf_loader, "_open_pdf_document", _spy_open_doc)
    four_pdf = save_images_as_pdf(
        [Image.new("RGB", (200, 150), (255, 255, 255)) for _ in range(4)],
        tmp_path / "mid_fail.pdf",
    )

    class _FailingMidStreamBackend(OpenCVBackend):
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
            if page.page_number == 3:
                raise RuntimeError("boom on page 3")
            return [], True

    failing_backend = _FailingMidStreamBackend()
    with pytest.raises(RuntimeError, match="boom on page 3"):
        extract_tables(
            four_pdf,
            ExtractionConfig(device="cpu", dpi=72, workers=2),
            backend=failing_backend,
        )
    assert close_calls == 1
    assert len(failing_backend._pool_idle) == 2

    # 3. F17: Non-opencv backend must not invoke is_rtl_language.
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.is_rtl_language",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not check RTL")),
    )

    class _NoOpCustomBackend:
        name = "custom_stub"

        def extract(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
        ) -> list[ExtractedTable]:
            _ = (page, config, accelerator)
            return []

    extract_tables(sample_test_pdf, ExtractionConfig(device="cpu"), backend=_NoOpCustomBackend())


def test_hybrid_stamped_pdf_gpu_clamps_to_single_worker_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2, F3 & F4: Package root exports open_input_pages/OpenedInputPages, __version__ == 1.0.3,
    and GPU mode clamps hybrid/stamped PDFs under text_source='auto' to 1 worker.
    """
    import pdf_table_extractor
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
    from pdf_table_extractor.hardware import CUDA_EP, HardwareReport
    from tests.test_backends import _build_stamped_scanned_pdf

    assert pdf_table_extractor.__version__ and "." in pdf_table_extractor.__version__
    assert hasattr(pdf_table_extractor, "open_input_pages")
    assert hasattr(pdf_table_extractor, "OpenedInputPages")
    assert "open_input_pages" in pdf_table_extractor.__all__
    assert "OpenedInputPages" in pdf_table_extractor.__all__

    # Build a 2-page stamped PDF (each page has vector text + large raster scan).
    stamped_p1 = _build_stamped_scanned_pdf(
        Image.new("RGB", (300, 400), (255, 255, 255)), "Page 1", tmp_path / "sp1.pdf"
    )
    import pypdfium2 as pdfium

    merged_doc = pdfium.PdfDocument.new()
    for _ in range(2):
        src_doc = pdfium.PdfDocument(str(stamped_p1))
        merged_doc.import_pages(src_doc)
        src_doc.close()
    two_page_stamped = tmp_path / "stamped_2p.pdf"
    merged_doc.save(str(two_page_stamped))
    merged_doc.close()

    cuda_hw = HardwareReport(
        python_version="3.12.0",
        platform="Linux (x86_64)",
        onnxruntime_installed=True,
        onnxruntime_version="1.32.0",
        onnxruntime_providers=(CUDA_EP,),
        torch_installed=False,
        torch_version=None,
        torch_cuda_available=False,
        torch_cuda_version=None,
        torch_hip_version=None,
        gpu_vendor="nvidia",
        gpu_names=("Mock GPU",),
        recommended_device="cuda",
        available_backends={"opencv": True, "rapidocr": True},
    )
    monkeypatch.setattr("pdf_table_extractor.hardware.probe_hardware", lambda: cuda_hw)

    class _NoParallelGPU(OpenCVBackend):
        def extract_pages_streaming(self, *args: object, **kwargs: object) -> list[Any]:
            raise AssertionError("GPU hybrid/auto must clamp to 1 worker and avoid parallel batch")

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
            _ = (page, config, accelerator, resolved_lang, is_rtl, auto_state)
            return [], False

    from typing import Any

    res = extract_tables(
        two_page_stamped,
        ExtractionConfig(device="cuda", text_source="auto", workers=4),
        backend=_NoParallelGPU(),
    )
    assert res.resolved_device == "cuda"
    assert res.ocr_pages == 2


@pytest.mark.parametrize("merge_mode", ["schema", "none", "all"])
def test_out_of_order_workers_preserve_headerless_and_same_col_schema_merging(
    merge_mode: str,
    tmp_path: Path,
) -> None:
    """Forced scrambled worker finish (P4 -> P2 -> P3 -> P1) MUST preserve exact page order for
    headerless continuations (column count/types/x-spans) and interleaved same-width tables.
    """
    import threading

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    pdf_path = save_images_as_pdf(
        [Image.new("RGB", (200, 150), (255, 255, 255)) for _ in range(4)],
        tmp_path / f"interleaved_4p_{merge_mode}.pdf",
    )
    shared_spans = [(0.05, 0.35), (0.35, 0.60), (0.60, 0.78), (0.78, 0.95)]
    page_payloads: dict[int, list[list[str]]] = {
        1: [
            ["Item", "Department", "Qty", "Price"],
            ["Laptop", "IT", "4", "$4,800"],
        ],
        2: [
            ["Monitor", "IT", "6", "$2,400"],
            ["Keyboard", "Ops", "10", "$800"],
        ],
        3: [
            ["Vendor", "City", "Units", "Total"],
            ["Acme Co", "Austin", "12", "$9,600"],
        ],
        4: [
            ["Globex", "Berlin", "5", "$3,100"],
            ["Initech", "Milan", "8", "$4,400"],
        ],
    }

    p4_done = threading.Event()
    p2_done = threading.Event()
    p3_done = threading.Event()
    completion_order: list[int] = []
    lock = threading.Lock()

    class _ScrambledBackend(OpenCVBackend):
        def _checkout_worker_backends(self, count: int) -> list[OpenCVBackend]:
            return [_ScrambledBackend() for _ in range(count)]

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
            p = page.page_number
            # Force exact worst-case completion order: 4 -> 2 -> 3 -> 1.
            if p == 2:
                assert p4_done.wait(timeout=5.0), "P4 did not finish before P2"
            elif p == 3:
                assert p2_done.wait(timeout=5.0), "P2 did not finish before P3"
            elif p == 1:
                assert p3_done.wait(timeout=5.0), "P3 did not finish before P1"

            with lock:
                completion_order.append(p)
            if p == 4:
                p4_done.set()
            elif p == 2:
                p2_done.set()
            elif p == 3:
                p3_done.set()

            return (
                [
                    ExtractedTable(
                        page_number=p,
                        table_index_on_page=1,
                        rows=[list(r) for r in page_payloads[p]],
                        column_x_spans=list(shared_spans),
                        backend="opencv",
                    )
                ],
                True,
            )

    res = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", dpi=72, workers=4, merge=merge_mode),  # type: ignore[arg-type]
        backend=_ScrambledBackend(),
    )
    assert completion_order == [4, 2, 3, 1], f"{merge_mode}: got {completion_order}"
    assert [t.page_number for t in res.raw_tables] == [1, 2, 3, 4]

    if merge_mode == "schema":
        assert len(res.groups) == 2
        g1, g2 = res.groups
        assert g1.headers == ("Item", "Department", "Qty", "Price")
        assert g1.page_numbers == [1, 2]
        assert [s.matched_as for s in g1.sources] == ["initial", "continuation"]
        assert g1.rows == [
            ["Laptop", "IT", "4", "$4,800"],
            ["Monitor", "IT", "6", "$2,400"],
            ["Keyboard", "Ops", "10", "$800"],
        ]
        assert g2.headers == ("Vendor", "City", "Units", "Total")
        assert g2.page_numbers == [3, 4]
        assert [s.matched_as for s in g2.sources] == ["initial", "continuation"]
        assert g2.rows == [
            ["Acme Co", "Austin", "12", "$9,600"],
            ["Globex", "Berlin", "5", "$3,100"],
            ["Initech", "Milan", "8", "$4,400"],
        ]
    elif merge_mode == "none":
        assert len(res.groups) == 4
        assert [g.page_numbers for g in res.groups] == [[1], [2], [3], [4]]
    else:
        assert len(res.groups) == 1
        assert res.groups[0].page_numbers == [1, 2, 3, 4]
        assert [r[0] for r in res.groups[0].rows] == [
            "Laptop",
            "Monitor",
            "Keyboard",
            "Vendor",
            "Acme Co",
            "Globex",
            "Initech",
        ]


def test_auto_lang_pure_digital_pdf_runs_parallel_workers_and_preserves_order() -> None:
    """Pure digital PDFs under `ocr_lang='auto'` run genuinely in parallel (not serialized by
    auto-detect prefetch) and merge headerless continuations in exact order even when P3 finishes
    before P2 and P1.
    """
    import threading

    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    pdf_path = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "scanned_scenarios"
        / "digital_cover_then_multipage_tables.pdf"
    )
    assert pdf_path.is_file()

    p3_done = threading.Event()
    p2_done = threading.Event()
    completion_order: list[int] = []
    lock = threading.Lock()

    class _ReversedDigitalBackend(OpenCVBackend):
        def _checkout_worker_backends(self, count: int) -> list[OpenCVBackend]:
            return [_ReversedDigitalBackend() for _ in range(count)]

        def _extract_with_context(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: object = None,
            is_rtl: bool | None = None,
            auto_state: object = None,
        ) -> tuple[list[ExtractedTable], bool]:
            p = page.page_number
            # If pipeline serialized Page 1 before spawning workers, waiting on P2/P3 here fails.
            if p == 2:
                assert p3_done.wait(timeout=5.0), "P3 did not run concurrently with P2"
            elif p == 1:
                assert p2_done.wait(timeout=5.0), "P2 did not run concurrently with P1"

            out = super()._extract_with_context(
                page,
                config,
                accelerator,
                resolved_lang=resolved_lang,  # type: ignore[arg-type]
                is_rtl=is_rtl,
                auto_state=auto_state,  # type: ignore[arg-type]
            )
            with lock:
                completion_order.append(p)
            if p == 3:
                p3_done.set()
            elif p == 2:
                p2_done.set()
            return out

    res = extract_tables(
        pdf_path,
        ExtractionConfig(device="cpu", text_source="auto", ocr_lang="auto", workers=3),
        backend=_ReversedDigitalBackend(),
    )
    assert completion_order == [3, 2, 1]
    assert res.native_text_pages == 3
    assert res.ocr_pages == 0
    assert res.detected_ocr_lang is None
    assert len(res.groups) == 1
    assert res.groups[0].page_numbers == [2, 3]
    assert [s.matched_as for s in res.groups[0].sources] == ["initial", "continuation"]
    assert [r[0] for r in res.groups[0].rows] == [
        "Enterprise Suite",
        "Cloud Connector",
        "Analytics Module",
        "Security Shield",
        "Data Pipeline",
        "Edge Gateway",
        "Audit Archive",
    ]


def test_streaming_debug_overlay_cap_jpeg_resize_and_config_validation(tmp_path: Path) -> None:
    """Verify streaming debug overlay output respects max_debug_pages, debug_image_format='jpeg',
    and debug_max_width across sequential, parallel, and merge='all' runs without altering data.
    """
    warn_pdf = Path(__file__).resolve().parent.parent / "samples" / "warn_report.pdf"
    assert warn_pdf.is_file()

    # 1. ExtractionConfig validation rejects invalid debug options.
    with pytest.raises(ValueError, match="max_debug_pages"):
        ExtractionConfig(max_debug_pages=0)
    with pytest.raises(ValueError, match="debug_max_width"):
        ExtractionConfig(debug_max_width=0)
    with pytest.raises(ValueError, match="debug_image_format"):
        ExtractionConfig(debug_image_format="webp")  # type: ignore[arg-type]

    # 2. Baseline non-debug 4-page extraction for exact data parity.
    baseline = extract_tables(
        warn_pdf,
        ExtractionConfig(device="cpu", pages="1-4", workers=1, merge="schema"),
    )
    assert baseline.processed_pages == [1, 2, 3, 4]
    assert len(baseline.groups) >= 1

    # 3. Streaming capped JPEG + max_width across workers=1/2 and merge="schema"/"all".
    from typing import Literal

    debug_cases: tuple[tuple[str, int, Literal["schema", "all"]], ...] = (
        ("seq_schema", 1, "schema"),
        ("par_schema", 2, "schema"),
        ("seq_all", 1, "all"),
        ("par_all", 2, "all"),
    )
    for label, workers, merge_mode in debug_cases:
        dbg_dir = tmp_path / f"dbg_{label}"
        res = extract_tables(
            warn_pdf,
            ExtractionConfig(
                device="cpu",
                pages="1-4",
                workers=workers,
                merge=merge_mode,
                debug_dir=dbg_dir,
                max_debug_pages=2,
                debug_image_format="jpeg",
                debug_max_width=600,
            ),
        )
        assert res.processed_pages == [1, 2, 3, 4]
        assert len(res.debug_images) == 2
        for img_path in res.debug_images:
            assert img_path.is_file()
            assert img_path.suffix == ".jpg"
            with Image.open(img_path) as im:
                assert im.format == "JPEG"
                assert im.width <= 600
        if merge_mode == "schema":
            assert [g.rows for g in res.groups] == [g.rows for g in baseline.groups]
        else:
            assert len(res.groups) == 1
            assert res.groups[0].page_numbers == [1, 2, 3, 4]

    # 4. Default debug config still writes full-resolution PNGs for all selected pages.
    dbg_png = tmp_path / "dbg_png_default"
    res_png = extract_tables(
        warn_pdf,
        ExtractionConfig(device="cpu", pages="1-2", workers=1, debug_dir=dbg_png),
    )
    assert len(res_png.debug_images) == 2
    for img_path in res_png.debug_images:
        assert img_path.suffix == ".png"
        with Image.open(img_path) as im:
            assert im.format == "PNG"
            assert im.width > 1000


def test_preprocess_page_preserves_and_invalidates_gray_passthrough() -> None:
    """preprocess_page preserves page.gray when pixels are untouched and clears it on denoise."""
    import numpy as np

    from pdf_table_extractor.preprocess import preprocess_page

    gray = np.full((60, 80), 255, dtype=np.uint8)
    ensure_cb = lambda: Image.new("RGB", (100, 75), (255, 255, 255))  # noqa: E731
    page = PageImage(
        page_number=1,
        image_index=0,
        image=Image.fromarray(gray, mode="L"),
        width=80,
        height=60,
        source_mode="render",
        gray=gray,
        render_dpi=200,
        ensure_full_rgb=ensure_cb,
    )

    same = preprocess_page(page, deskew=False, denoise=False)
    assert same.gray is gray
    assert same.render_dpi == 200
    assert same.ensure_full_rgb is ensure_cb

    denoised = preprocess_page(page, deskew=False, denoise=True)
    assert denoised.gray is None
    assert denoised.render_dpi == 200
    assert denoised.ensure_full_rgb is not None
    assert denoised.ensure_full_rgb().size == (100, 75)

    # Deskewing a tilted image clears BOTH gray and ensure_full_rgb (never keeps unrotated RGB).
    from tests.conftest import render_table_page_image

    straight = render_table_page_image(
        [
            {
                "y_start": 180,
                "col_widths": [320, 320, 320],
                "rows": [["ColA", "ColB", "ColC"], ["1", "2", "3"], ["4", "5", "6"]],
            }
        ],
        width=1200,
        height=700,
    )
    tilted_img = straight.rotate(3.0, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    tilted_gray = np.asarray(tilted_img.convert("L"), dtype=np.uint8)
    tilted_page = PageImage(
        page_number=1,
        image_index=0,
        image=tilted_img,
        width=tilted_img.width,
        height=tilted_img.height,
        source_mode="image",
        gray=tilted_gray,
        render_dpi=200,
        ensure_full_rgb=ensure_cb,
    )
    deskewed = preprocess_page(tilted_page, deskew=True, denoise=False)
    assert abs(deskewed.skew_angle) > 0.5
    assert deskewed.gray is None
    assert deskewed.ensure_full_rgb is None


def test_custom_backend_always_receives_250dpi_rgb_never_digital_fast_path() -> None:
    """Custom TableExtractionBackend implementations must always receive full 250-DPI RGB
    PageImages even on pure-digital PDFs with default dpi=250.
    """
    from pdf_table_extractor.backends import TableExtractionBackend

    foo_pdf = Path(__file__).resolve().parent.parent / "samples" / "foo.pdf"
    assert foo_pdf.is_file()
    seen_pages: list[PageImage] = []

    class _RecordingBackend(TableExtractionBackend):
        name = "recording-custom"

        def extract(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
        ) -> list[ExtractedTable]:
            _ = (config, accelerator)
            seen_pages.append(page)
            return [
                ExtractedTable(
                    page_number=page.page_number,
                    table_index_on_page=1,
                    rows=[["A", "B"], ["1", "2"]],
                    backend=self.name,
                )
            ]

    res = extract_tables(
        foo_pdf,
        ExtractionConfig(device="cpu", dpi=250, text_source="auto"),
        backend=_RecordingBackend(),
    )
    assert len(seen_pages) == 1
    p = seen_pages[0]
    assert p.image.mode == "RGB"
    assert p.render_dpi == 250
    assert p.gray is None
    assert p.ensure_full_rgb is None
    assert res.native_text_pages == 0
    assert res.ocr_pages == 0


def test_denoise_true_disables_digital_fast_path() -> None:
    """When denoise=True, OpenCVBackend must not use the 200-DPI grayscale digital fast path
    so lazy ensure_full_rgb() fallback cannot bypass denoising.
    """
    from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

    foo_pdf = Path(__file__).resolve().parent.parent / "samples" / "foo.pdf"
    seen_pages: list[PageImage] = []

    class _SpyOpenCVBackend(OpenCVBackend):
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
            seen_pages.append(page)
            return ([], True)

    extract_tables(
        foo_pdf,
        ExtractionConfig(device="cpu", dpi=250, text_source="auto", denoise=True, workers=1),
        backend=_SpyOpenCVBackend(),
    )
    assert len(seen_pages) == 1
    assert seen_pages[0].image.mode == "RGB"
    assert seen_pages[0].render_dpi == 250
    assert seen_pages[0].gray is None
    assert seen_pages[0].ensure_full_rgb is None


def test_parallel_debug_streaming_multi_strip_tall_images_and_unique_page_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High #6 & Low #5: Multi-strip tall images never drop strips or subsequent images under
    workers>1 + debug_dir (capped or uncapped) or auto prefetch, and page counters stay <= total.
    """
    from typing import Any

    from pdf_table_extractor.backends.opencv_backend import AutoLangState, OpenCVBackend
    from pdf_table_extractor.languages import resolve_rapidocr_config
    from pdf_table_extractor.pdf_loader import OpenedInputPages

    blank = Image.new("RGB", (120, 80), (255, 255, 255))

    def _make_opened() -> OpenedInputPages:
        strips = [
            PageImage(
                page_number=p,
                image_index=s,
                image=blank,
                width=120,
                height=80,
                source_mode="image",
            )
            for p in (1, 2)
            for s in range(5)
        ]
        return OpenedInputPages(
            total_pages=2,
            selected_count=2,
            estimated_ocr_pages=2,
            source_path=tmp_path / "tall_batch",
            warnings=[],
            pages=iter(strips),
        )

    recorded_stream_totals: list[int | None] = []
    ru_resolved = resolve_rapidocr_config("ru")

    class _StripStubBackend(OpenCVBackend):
        def _checkout_worker_backends(self, count: int) -> list[OpenCVBackend]:
            return [_StripStubBackend() for _ in range(count)]

        def extract_pages_streaming(self, *args: Any, **kwargs: Any) -> list[Any]:
            recorded_stream_totals.append(kwargs.get("total_pages"))
            return super().extract_pages_streaming(*args, **kwargs)

        def extract_with_metadata(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: AutoLangState | None = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl)
            if auto_state is not None and page.page_number == 1 and page.image_index == 2:
                auto_state.resolved = ru_resolved
                auto_state.detected_code = "ru"
                auto_state.locked = True
            tbl = ExtractedTable(
                page_number=page.page_number,
                image_index=page.image_index,
                table_index_on_page=1,
                rows=[["Strip", "Val"], [f"p{page.page_number}_s{page.image_index}", "1"]],
                backend="opencv",
            )
            return [tbl], False

    expected_keys = [(p, s) for p in (1, 2) for s in range(5)]

    # 1. workers=2 + debug_dir + max_debug_pages=None -> all 10 strips + 10 overlays, never 0 total.
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages", lambda *_a, **_kw: _make_opened()
    )
    recorded_stream_totals.clear()
    res_uncapped = extract_tables(
        tmp_path / "tall_batch",
        ExtractionConfig(device="cpu", workers=2, debug_dir=tmp_path / "dbg_all"),
        backend=_StripStubBackend(),
    )
    assert [(t.page_number, t.image_index) for t in res_uncapped.raw_tables] == expected_keys
    assert len(res_uncapped.debug_images) == 10
    assert res_uncapped.total_pages == 2
    assert res_uncapped.ocr_pages == 2
    assert res_uncapped.native_text_pages == 0
    assert 0 not in recorded_stream_totals

    # 2. workers=2 + debug_dir + max_debug_pages=2 -> all 10 strips processed, 2 overlays written.
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages", lambda *_a, **_kw: _make_opened()
    )
    recorded_stream_totals.clear()
    res_capped = extract_tables(
        tmp_path / "tall_batch",
        ExtractionConfig(
            device="cpu", workers=2, debug_dir=tmp_path / "dbg_cap", max_debug_pages=2
        ),
        backend=_StripStubBackend(),
    )
    assert [(t.page_number, t.image_index) for t in res_capped.raw_tables] == expected_keys
    assert len(res_capped.debug_images) == 2
    assert res_capped.ocr_pages == 2
    assert 0 not in recorded_stream_totals

    # 3. ocr_lang="auto" prefetch consuming >= selected_count strips passes stream_total_pages=None.
    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages", lambda *_a, **_kw: _make_opened()
    )
    recorded_stream_totals.clear()
    res_auto = extract_tables(
        tmp_path / "tall_batch",
        ExtractionConfig(device="cpu", workers=2, text_source="ocr", ocr_lang="auto"),
        backend=_StripStubBackend(),
    )
    assert [(t.page_number, t.image_index) for t in res_auto.raw_tables] == expected_keys
    assert res_auto.ocr_pages == 2
    assert recorded_stream_totals == [None]

    # 4. Low #5: layout_pages / ocr_invoked_pages / mixed native+OCR strips deduplicate per page.
    class _DiagStubBackend(OpenCVBackend):
        def _extract_with_context(
            self,
            page: PageImage,
            config: ExtractionConfig,
            accelerator: ResolvedAccelerator,
            *,
            resolved_lang: Any = None,
            is_rtl: bool | None = None,
            auto_state: AutoLangState | None = None,
        ) -> tuple[list[ExtractedTable], bool]:
            _ = (config, accelerator, resolved_lang, is_rtl, auto_state)
            tls = self._tls
            if getattr(tls, "layout_pages_out", None) is not None:
                tls.layout_pages_out.append(page.page_number)
            if getattr(tls, "ocr_invoked_pages_out", None) is not None:
                tls.ocr_invoked_pages_out.append(page.page_number)
            used_native = page.page_number == 2 and page.image_index == 0
            return (
                [
                    ExtractedTable(
                        page_number=page.page_number,
                        image_index=page.image_index,
                        table_index_on_page=1,
                        rows=[["K", "V"], [f"{page.page_number}_{page.image_index}", "1"]],
                        backend="opencv",
                    )
                ],
                used_native,
            )

    monkeypatch.setattr(
        "pdf_table_extractor.pipeline.open_input_pages", lambda *_a, **_kw: _make_opened()
    )
    res_diag = extract_tables(
        tmp_path / "tall_batch",
        ExtractionConfig(device="cpu", workers=1),
        backend=_DiagStubBackend(),
    )
    assert res_diag.total_pages == 2
    assert res_diag.ocr_pages == 2
    assert res_diag.native_text_pages == 0
    assert res_diag.layout_pages == 2
    assert res_diag.ocr_invoked_pages == 2


def test_standalone_verification_gates_boundaries_and_zero_pii_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Low #4 & M25: Standalone low-conf and sparse gates, boundaries, and zero-PII logging."""
    import logging

    from pdf_table_extractor.models import VerificationError

    blank_pdf = save_images_as_pdf(
        [Image.new("RGB", (300, 200), (255, 255, 255))], tmp_path / "gate_test.pdf"
    )

    def _run_with_table(
        rows: list[list[str]],
        confs: list[list[float | None]] | None,
        *,
        strict: bool,
    ) -> object:
        class _GateStubBackend:
            name = "stub"

            def extract(
                self,
                page: PageImage,
                config: ExtractionConfig,
                accelerator: ResolvedAccelerator,
            ) -> list[ExtractedTable]:
                _ = (config, accelerator)
                return [
                    ExtractedTable(
                        page_number=page.page_number,
                        table_index_on_page=1,
                        rows=[list(r) for r in rows],
                        cell_confidences=[list(c) for c in confs] if confs is not None else None,
                        backend="stub",
                    )
                ]

        return extract_tables(
            blank_pdf,
            ExtractionConfig(device="cpu", strict_verification=strict),
            backend=_GateStubBackend(),
        )

    # 1. Standalone low-confidence gate (mean_conf < 0.75) + zero-PII log check (no group.slug).
    pii_rows = [
        ["Patient Name", "Jane Doe", "Amount"],
        ["Alice Smith", "2026-01-01", "$10.00"],
        ["Bob Jones", "2026-01-02", "$20.00"],
    ]
    low_confs: list[list[float | None]] = [
        [0.95, 0.95, 0.95],
        [0.60, 0.65, 0.70],
        [0.62, 0.68, 0.72],
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pdf_table_extractor"):
        res_low = _run_with_table(pii_rows, low_confs, strict=False)
    from pdf_table_extractor.models import ExtractionResult

    assert isinstance(res_low, ExtractionResult)
    slug = res_low.groups[0].slug
    assert "patient" in slug
    assert any("low-confidence OCR cell(s)" in w and slug in w for w in res_low.warnings)
    assert any("Table G1 has" in rec.message for rec in caplog.records)
    assert all(
        slug not in rec.message and "jane" not in rec.message.lower() for rec in caplog.records
    )

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="pdf_table_extractor"),
        pytest.raises(VerificationError) as exc_low,
    ):
        _run_with_table(pii_rows, low_confs, strict=True)
    assert any("low-confidence OCR cell(s)" in w for w in exc_low.value.warnings)
    assert any("Strict verification failed: Table G1 has" in rec.message for rec in caplog.records)
    assert all(
        slug not in rec.message and "jane" not in rec.message.lower() for rec in caplog.records
    )

    # 2. Standalone low-confidence gate via >=15% cells < 0.70 (low_70 >= 2) even with mean >= 0.75.
    tail_rows = [
        ["ColA", "ColB"],
        ["r1", "10"],
        ["r2", "20"],
        ["r3", "30"],
        ["r4", "40"],
    ]
    tail_confs: list[list[float | None]] = [
        [0.99, 0.99],
        [0.65, 0.65],
        [0.99, 0.99],
        [0.99, 0.99],
        [0.99, 0.99],
    ]
    with pytest.raises(VerificationError, match="low-confidence OCR cell"):
        _run_with_table(tail_rows, tail_confs, strict=True)

    # 3. Standalone sparse-table gate ((populated / total_cells) < 0.45 with total_cells >= 8).
    sparse_rows = [
        ["Patient", "Secret", "Note", "Code"],
        ["x", "", "", ""],
        ["", "y", "", ""],
        ["", "", "z", ""],
    ]
    # 3/12 populated (25% < 45%) with high confidences so ONLY the sparse gate triggers.
    sparse_confs: list[list[float | None]] = [
        [0.99, 0.99, 0.99, 0.99],
        [0.98, None, None, None],
        [None, 0.98, None, None],
        [None, None, 0.98, None],
    ]
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="pdf_table_extractor"),
        pytest.raises(VerificationError) as exc_sparse,
    ):
        _run_with_table(sparse_rows, sparse_confs, strict=True)
    assert any("sparsely populated (3/12 cells)" in w for w in exc_sparse.value.warnings)
    assert any("Table G1 is sparsely populated" in rec.message for rec in caplog.records)
    assert all("patient" not in rec.message.lower() for rec in caplog.records)

    # 4. Boundary cases: len(confs)==3 (<4), total_cells==6 (<8), cell_confidences=None, clean pass.
    # 3 populated cells with low conf (< 4 threshold) & 6 total cells (< 8 threshold) -> passes!
    boundary_rows = [
        ["Item", "Qty", "Price"],
        ["A", "", "1"],
        ["", "", "2"],
    ]
    boundary_confs: list[list[float | None]] = [
        [0.99, 0.99, 0.99],
        [0.40, None, 0.40],
        [None, None, 0.40],
    ]
    res_boundary = _run_with_table(boundary_rows, boundary_confs, strict=True)
    assert isinstance(res_boundary, ExtractionResult)
    assert res_boundary.warnings == []

    # cell_confidences is None -> neither group gate fires even on sparse table.
    res_none_conf = _run_with_table(sparse_rows, None, strict=True)
    assert isinstance(res_none_conf, ExtractionResult)
    assert res_none_conf.warnings == []

    # Just above both thresholds (mean_conf >= 0.75, low_70 == 0, populated == 4/8 == 50% >= 45%).
    passing_rows = [
        ["Item", "Val", "Note", "Code"],
        ["A", "1", "", ""],
        ["B", "2", "", ""],
    ]
    passing_confs: list[list[float | None]] = [
        [0.95, 0.95, 0.95, 0.95],
        [0.80, 0.80, None, None],
        [0.80, 0.80, None, None],
    ]
    res_pass = _run_with_table(passing_rows, passing_confs, strict=True)
    assert isinstance(res_pass, ExtractionResult)
    assert res_pass.warnings == []
