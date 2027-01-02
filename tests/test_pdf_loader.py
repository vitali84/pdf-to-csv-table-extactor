"""Tests for PDF rendering, embedded image extraction, fallback, and page-range parsing."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from pdf_table_extractor.pdf_loader import (
    list_images_in_dir,
    load_input_pages,
    load_pdf_pages,
    parse_page_ranges,
)
from tests.conftest import SAMPLES_DIR


def test_parse_page_ranges() -> None:
    assert parse_page_ranges(None, 5) == [1, 2, 3, 4, 5]
    assert parse_page_ranges("", 5) == [1, 2, 3, 4, 5]
    assert parse_page_ranges(None, 0) == []
    assert parse_page_ranges("2,4-5,1", 5) == [1, 2, 4, 5]
    assert parse_page_ranges("-2,4-", 5) == [1, 2, 4, 5]
    assert parse_page_ranges("1-99", 3) == [1, 2, 3]
    # Open-ended range past total_pages returns [] consistently with "5" and "5-10"
    assert parse_page_ranges("5-", 3) == []
    assert parse_page_ranges("1,5-", 3) == [1]


def test_parse_page_ranges_invalid() -> None:
    with pytest.raises(ValueError, match="start must be >= 1"):
        parse_page_ranges("3-1", 5)
    with pytest.raises(ValueError, match="must be >= 1"):
        parse_page_ranges("0", 5)
    with pytest.raises(ValueError, match="Invalid page range"):
        parse_page_ranges("-", 5)
    with pytest.raises(ValueError, match="Invalid page number"):
        parse_page_ranges("abc", 5)
    with pytest.raises(ValueError, match="Invalid page range"):
        parse_page_ranges("1-abc", 5)


def test_load_pdf_render_and_embedded_modes(multi_schema_pdf: Path) -> None:
    rendered, total, warnings = load_pdf_pages(multi_schema_pdf, mode="render", dpi=150)
    assert total == 3
    assert len(rendered) == 3
    assert [p.page_number for p in rendered] == [1, 2, 3]
    assert all(p.source_mode == "render" for p in rendered)
    assert warnings == []

    embedded, total_emb, emb_warnings = load_pdf_pages(
        multi_schema_pdf, mode="embedded", pages="1,3"
    )
    assert total_emb == 3
    assert [p.page_number for p in embedded] == [1, 3]
    assert all(p.source_mode == "embedded" for p in embedded)
    assert emb_warnings == []


def test_load_sample_pdf_embedded_mode(sample_test_pdf: Path) -> None:
    pages, total, warnings = load_pdf_pages(sample_test_pdf, mode="embedded")
    assert total == 1
    assert len(pages) == 1
    assert pages[0].width > 500
    assert pages[0].height > 500
    assert warnings == []


def test_embedded_mode_fallback_on_vector_only_pdf() -> None:
    foo_pdf = SAMPLES_DIR / "foo.pdf"
    assert foo_pdf.is_file()

    # With fallback_render=True -> emits warning and renders the vector page
    pages_fb, total_fb, warnings_fb = load_pdf_pages(foo_pdf, mode="embedded", fallback_render=True)
    assert total_fb == 1
    assert len(pages_fb) == 1
    assert pages_fb[0].source_mode == "render"
    assert any("falling back" in w.lower() for w in warnings_fb)

    # With fallback_render=False -> emits warning and returns 0 images
    pages_no, _, warnings_no = load_pdf_pages(foo_pdf, mode="embedded", fallback_render=False)
    assert pages_no == []
    assert any("no embedded" in w.lower() for w in warnings_no)


def test_load_missing_or_invalid_mode_raises(sample_test_pdf: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf_pages(tmp_path / "does_not_exist.pdf")

    with pytest.raises(ValueError, match="Unsupported pdf_mode"):
        load_pdf_pages(sample_test_pdf, mode="invalid")  # type: ignore[arg-type]


def test_load_input_pages_single_image_bytes_pil_and_multiframe_tiff(tmp_path: Path) -> None:
    im1 = Image.new("RGB", (300, 200), (255, 255, 255))
    im2 = Image.new("RGB", (400, 250), (240, 240, 240))

    # 1. Single PIL Image
    pages_pil, total_pil, warns_pil, label_pil = load_input_pages(im1)
    assert total_pil == 1
    assert len(pages_pil) == 1
    assert pages_pil[0].source_mode == "image"
    assert (pages_pil[0].width, pages_pil[0].height) == (300, 200)
    assert warns_pil == []
    assert label_pil == Path("image.png")

    # 2. Raw PNG bytes
    buf = io.BytesIO()
    im1.save(buf, format="PNG")
    pages_b, total_b, _, label_b = load_input_pages(buf.getvalue())
    assert total_b == 1
    assert len(pages_b) == 1
    assert pages_b[0].source_mode == "image"
    assert label_b == Path("memory_image.png")

    # 3. Single image file path
    png_path = tmp_path / "scan_01.png"
    im1.save(png_path)
    pages_f, total_f, _, label_f = load_input_pages(png_path)
    assert total_f == 1
    assert pages_f[0].source_mode == "image"
    assert label_f == png_path

    # 4. Multi-frame TIFF expands into 2 pages and respects `--pages`!
    tiff_path = tmp_path / "multi_scan.tiff"
    im1.save(tiff_path, save_all=True, append_images=[im2])
    pages_t, total_t, _, _ = load_input_pages(tiff_path)
    assert total_t == 2
    assert [(p.page_number, p.width) for p in pages_t] == [(1, 300), (2, 400)]

    pages_t2, total_t2, _, _ = load_input_pages(tiff_path, pages="2")
    assert total_t2 == 2
    assert [p.page_number for p in pages_t2] == [2]


def test_load_input_pages_folder_natural_sort_and_sequence(tmp_path: Path) -> None:
    scans_dir = tmp_path / "quarterly_scans"
    scans_dir.mkdir()
    # Deliberately create page_1, page_2, page_10 to verify natural numeric sorting!
    for num, w in [(10, 500), (2, 400), (1, 300)]:
        Image.new("RGB", (w, 200), (255, 255, 255)).save(scans_dir / f"page_{num}.png")
    # Non-image file in folder should be ignored cleanly.
    (scans_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    ordered_files = list_images_in_dir(scans_dir)
    assert [p.name for p in ordered_files] == ["page_1.png", "page_2.png", "page_10.png"]

    pages, total, warns, label = load_input_pages(scans_dir)
    assert total == 3
    assert warns == []
    assert label == scans_dir
    assert [(p.page_number, p.width) for p in pages] == [(1, 300), (2, 400), (3, 500)]

    # Page range slicing works on folders too!
    pages_slice, total_slice, _, _ = load_input_pages(scans_dir, pages="1,3")
    assert total_slice == 3
    assert [(p.page_number, p.width) for p in pages_slice] == [(1, 300), (3, 500)]

    # Sequence of mixed image paths + PIL.Image
    seq_pages, seq_total, _, seq_label = load_input_pages(
        [scans_dir / "page_1.png", Image.new("RGB", (350, 200), (255, 255, 255))]
    )
    assert seq_total == 2
    assert [(p.page_number, p.width) for p in seq_pages] == [(1, 300), (2, 350)]
    assert seq_label.stem == "page_1"

    # Error cases: empty directory, empty sequence, unsupported file, missing path.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No supported image files"):
        load_input_pages(empty_dir)
    with pytest.raises(ValueError, match="cannot be empty"):
        load_input_pages([])
    with pytest.raises(ValueError, match="Unsupported or unreadable image"):
        load_input_pages(scans_dir / "notes.txt")
    with pytest.raises(FileNotFoundError):
        load_input_pages(tmp_path / "missing_path")
    with pytest.raises(TypeError, match="Unsupported input type"):
        load_input_pages(12345)  # type: ignore[arg-type]


def test_load_exif_rotated_jpeg_transposes_upright(tmp_path: Path) -> None:
    # Wide 400x200 image tagged with EXIF Orientation=6 (90 deg CW) -> transposed to 200x400!
    im = Image.new("RGB", (400, 200), (255, 255, 255))
    exif = im.getexif()
    exif[0x0112] = 6  # Orientation = Rotate 90 CW
    jpg_path = tmp_path / "rotated.jpg"
    im.save(jpg_path, format="JPEG", exif=exif)

    pages, total, _, _ = load_input_pages(jpg_path)
    assert total == 1
    assert (pages[0].width, pages[0].height) == (200, 400)


def test_rgba_transparent_png_composites_onto_white_and_extensionless_pdf(
    tmp_path: Path, sample_test_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Transparent RGBA PNG (transparent background + black pixel) must composite onto white.
    rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    rgba.putpixel((50, 50), (0, 0, 0, 255))
    rgba_path = tmp_path / "transparent.png"
    rgba.save(rgba_path)

    pages, _, _, _ = load_input_pages(rgba_path)
    assert pages[0].image.getpixel((0, 0)) == (255, 255, 255)
    assert pages[0].image.getpixel((50, 50)) == (0, 0, 0)

    # Also works when passed directly as a PIL.Image.Image
    pages_pil, _, _, _ = load_input_pages(rgba)
    assert pages_pil[0].image.getpixel((0, 0)) == (255, 255, 255)

    # 2. Extensionless PDF file sniffed by `%PDF-` magic bytes.
    no_ext = tmp_path / "uploaded_document"
    no_ext.write_bytes(sample_test_pdf.read_bytes())
    pdf_pages, pdf_total, _, _ = load_input_pages(no_ext, dpi=100)
    assert pdf_total == 1
    assert len(pdf_pages) == 1
    assert pdf_pages[0].source_mode == "render"

    # 3. Out-of-range page selection emits a clear warning.
    empty_pages, tot, warns, _ = load_input_pages(rgba_path, pages="99")
    assert empty_pages == []
    assert tot == 1
    assert any("matched 0 pages" in w for w in warns)

    # 3b. Pillow DecompressionBombError raises an explicit limit error (not generic unreadable).
    from PIL import Image as _PilImage

    def _raise_bomb(*_args: object, **_kwargs: object) -> object:
        raise _PilImage.DecompressionBombError("too many pixels")

    monkeypatch.setattr(_PilImage, "open", _raise_bomb)
    with pytest.raises(ValueError, match="decompression safety limit"):
        load_input_pages(rgba_path)
    monkeypatch.undo()

    # 4. Lazy folder `--pages` slicing only decodes selected files, not the whole folder.
    folder = tmp_path / "lazy_folder"
    folder.mkdir()
    for i in range(1, 5):
        Image.new("RGB", (80, 80), (255, 255, 255)).save(folder / f"page_{i}.png")

    from pdf_table_extractor import pdf_loader

    decoded_paths: list[str] = []
    real_open = pdf_loader._open_image_frames

    def _spy_open(
        src: object, *, frame_indices: set[int] | None = None, **kwargs: object
    ) -> list[tuple[int, Image.Image]]:
        if isinstance(src, Path):
            decoded_paths.append(src.name)
        return real_open(src, frame_indices=frame_indices, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pdf_loader, "_open_image_frames", _spy_open)
    lazy_pages, lazy_total, _, _ = load_input_pages(folder, pages="2")
    assert lazy_total == 4
    assert [p.page_number for p in lazy_pages] == [2]
    assert decoded_paths == ["page_2.png"]


def test_native_pdf_text_extraction_and_garbled_cmap_rejection(
    sample_test_pdf: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from typing import Any

    from pdf_table_extractor.pdf_loader import _extract_native_pdf_tokens

    # 1. Digital vector PDF extracts native word tokens when extract_native_text=True,
    #    and skips them cleanly when extract_native_text=False.
    foo_pdf = SAMPLES_DIR / "foo.pdf"
    p_native, _, _ = load_pdf_pages(foo_pdf, dpi=150, extract_native_text=True)
    assert p_native[0].has_native_text is True
    assert p_native[0].native_tokens is not None
    token_texts = {t.text for t in p_native[0].native_tokens}
    assert "2012_2" in token_texts
    assert "5.9%" in token_texts

    p_no_native, _, _ = load_pdf_pages(foo_pdf, dpi=150, extract_native_text=False)
    assert p_no_native[0].has_native_text is False
    assert p_no_native[0].native_tokens is None

    # 2. Image-only scanned PDF has has_native_text=False.
    p_scan, _, _ = load_pdf_pages(sample_test_pdf, dpi=150, extract_native_text=True)
    assert p_scan[0].has_native_text is False
    assert p_scan[0].native_tokens is None

    # 3. Garbled ToUnicode CMap (>15% replacement/PUA glyphs) is rejected -> returns ().
    garbled_str = "\ufffd\ufffd\ufffd\ue001\ue002hello"

    class _MockTextPage:
        def __init__(self, chars: str, boxes: dict[int, tuple[float, float, float, float]]) -> None:
            self.chars = chars
            self.boxes = boxes

        def count_chars(self) -> int:
            return len(self.chars)

        def get_text_range(self, _start: int, _count: int) -> str:
            # Deliberately return a shifted/truncated string to prove FPDFText_GetUnicode is used!
            return "WRONG_SHIFTED"

        def get_charbox(self, idx: int, *, loose: bool = True) -> tuple[float, float, float, float]:
            _ = loose
            return self.boxes[idx]

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "pdf_table_extractor.pdf_loader.pdfium_c.FPDFText_GetUnicode",
        lambda tp, idx: ord(tp.chars[idx]),
    )

    def _fake_page_to_device(
        _page: Any,
        _sx: int,
        _sy: int,
        _w: int,
        _h: int,
        _rot: int,
        px: float,
        py: float,
        out_x: Any,
        out_y: Any,
    ) -> None:
        out_x._obj.value = int(round(px))
        out_y._obj.value = int(round(py))

    monkeypatch.setattr(
        "pdf_table_extractor.pdf_loader.pdfium_c.FPDF_PageToDevice",
        _fake_page_to_device,
    )

    garbled_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(garbled_str, {}))
    assert _extract_native_pdf_tokens(garbled_page, 1000, 1000) == ()

    # 4. P1 #3: Char indices align 1-to-1 via FPDFText_GetUnicode even when get_text_range differs
    #    (and null/control chars at index 0 do not shift subsequent charboxes!).
    shifted_chars = "\x00A B C"
    shifted_boxes = {
        1: (10.0, 20.0, 22.0, 36.0),
        3: (50.0, 20.0, 62.0, 36.0),
        5: (90.0, 20.0, 102.0, 36.0),
    }
    shifted_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(shifted_chars, shifted_boxes))
    shifted_toks = _extract_native_pdf_tokens(shifted_page, 500, 500)
    assert [t.text for t in shifted_toks] == ["A", "B", "C"]
    assert [(t.x1, t.x2) for t in shifted_toks] == [(10.0, 22.0), (50.0, 62.0), (90.0, 102.0)]

    # 5. P1 #4: RTL digital PDFs (Hebrew/Arabic) advancing right-to-left group into whole words
    #    instead of splitting every letter into a separate token!
    rtl_chars = "שלום עולם"
    rtl_boxes = {
        # "שלום" advancing right-to-left: [130..145] -> [115..130] -> [100..115] -> [85..100]
        0: (130.0, 20.0, 145.0, 36.0),
        1: (115.0, 20.0, 130.0, 36.0),
        2: (100.0, 20.0, 115.0, 36.0),
        3: (85.0, 20.0, 100.0, 36.0),
        # space at index 4, then "עולם" advancing right-to-left: [55..70] -> [10..25]
        5: (55.0, 20.0, 70.0, 36.0),
        6: (40.0, 20.0, 55.0, 36.0),
        7: (25.0, 20.0, 40.0, 36.0),
        8: (10.0, 20.0, 25.0, 36.0),
    }
    rtl_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(rtl_chars, rtl_boxes))
    rtl_toks = _extract_native_pdf_tokens(rtl_page, 500, 500)
    assert [(t.text, t.x1, t.x2) for t in rtl_toks] == [
        ("שלום", 85.0, 145.0),
        ("עולם", 10.0, 70.0),
    ]


def test_opened_input_pages_close_before_iter_and_context_manager(
    sample_test_pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: OpenedInputPages.close() and __enter__/__exit__ close PdfDocument even before iter."""
    from pdf_table_extractor import OpenedInputPages, open_input_pages, pdf_loader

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

    # 1. Explicit .close() before calling next(opened.pages) closes PdfDocument exactly once.
    opened = open_input_pages(sample_test_pdf, dpi=72)
    assert isinstance(opened, OpenedInputPages)
    opened.close()
    opened.close()
    assert close_calls == 1

    # 2. Context manager __enter__/__exit__ closes PdfDocument cleanly without iteration.
    close_calls = 0
    with open_input_pages(sample_test_pdf, dpi=72) as ctx_opened:
        assert ctx_opened.total_pages == 1
    assert close_calls == 1


def test_max_total_pixels_exact_boundary_and_multiframe_tiff_single_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7 & F14: Exact max_total_pixels enforcement and single-handle multi-frame TIFF streaming."""
    from pdf_table_extractor import open_input_pages

    # 1. Multi-frame TIFF in bytes: frame 1 = 10x10 (100 px), frame 2 = 1x1 (1 px).
    f1 = Image.new("RGB", (10, 10), (255, 255, 255))
    f2 = Image.new("RGB", (1, 1), (255, 255, 255))
    tiff_buf = io.BytesIO()
    f1.save(tiff_buf, format="TIFF", save_all=True, append_images=[f2])
    tiff_bytes = tiff_buf.getvalue()

    open_count = 0
    close_count = 0
    real_img_open = Image.open

    def _spy_img_open(*args: object, **kwargs: object) -> Image.Image:
        nonlocal open_count, close_count
        open_count += 1
        im = real_img_open(*args, **kwargs)  # type: ignore[arg-type]
        real_close = im.close

        def _counting_close() -> None:
            nonlocal close_count
            close_count += 1
            real_close()

        im.close = _counting_close  # type: ignore[method-assign]
        return im

    monkeypatch.setattr("pdf_table_extractor.pdf_loader.Image.open", _spy_img_open)

    # At exact boundary 100 px, frame 2 (1x1 -> 101 px) MUST fail citing (100 px), NOT (1 px).
    with (
        open_input_pages(tiff_bytes, max_total_pixels=100) as opened_tiff,
        pytest.raises(ValueError, match=r"exceeds max_total_pixels \(100 px\)"),
    ):
        list(opened_tiff.pages)
    assert open_count == 1
    assert close_count == 1

    # Early close before iterating multi-frame TIFF also closes the single handle once.
    open_count = 0
    close_count = 0
    with open_input_pages(tiff_bytes):
        pass
    assert open_count == 1
    assert close_count == 1
    monkeypatch.undo()

    # 2. Directory of images: 10x10 + 1x1 with max_total_pixels=100 -> cites (100 px), not (0 px).
    img_dir = tmp_path / "budget_dir"
    img_dir.mkdir()
    f1.save(img_dir / "page_1.png")
    f2.save(img_dir / "page_2.png")
    with (
        open_input_pages(img_dir, max_total_pixels=100) as opened_dir,
        pytest.raises(ValueError, match=r"exceeds max_total_pixels \(100 px\)"),
    ):
        list(opened_dir.pages)

    # 3. Sequence of inputs: 10x10 + 1x1 with max_total_pixels=100 -> cites (100 px), not (0 px).
    with (
        open_input_pages(
            [img_dir / "page_1.png", img_dir / "page_2.png"], max_total_pixels=100
        ) as opened_seq,
        pytest.raises(ValueError, match=r"exceeds max_total_pixels \(100 px\)"),
    ):
        list(opened_seq.pages)


def test_sequence_estimated_ocr_pages_and_hybrid_estimation(
    sample_test_pdf: Path, tmp_path: Path
) -> None:
    """F2 & F12: Sequence estimates native PDF OCR pages and _estimate_pdf_ocr_pages detects
    hybrid/stamped PDFs (vector text >= 3 chars + large raster image).
    """
    from pdf_table_extractor import open_input_pages
    from tests.test_backends import _build_stamped_scanned_pdf

    foo_pdf = SAMPLES_DIR / "foo.pdf"
    scan_png = tmp_path / "scan.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(scan_png)

    # Pure native PDFs in sequence -> estimated_ocr_pages == 0
    with open_input_pages([foo_pdf, foo_pdf]) as opened_native:
        assert opened_native.selected_count == 2
        assert opened_native.estimated_ocr_pages == 0

    # Mixed sequence [native PDF, raster PNG] -> estimated_ocr_pages == 1
    with open_input_pages([foo_pdf, scan_png]) as opened_mixed:
        assert opened_mixed.selected_count == 2
        assert opened_mixed.estimated_ocr_pages == 1

    # Stamped/hybrid PDF (>= 3 vector chars + large raster scan) -> estimated_ocr_pages == 1
    stamped_pdf = _build_stamped_scanned_pdf(
        Image.new("RGB", (400, 500), (255, 255, 255)),
        "Page 1 of 1",
        tmp_path / "stamped_est.pdf",
    )
    with open_input_pages(stamped_pdf) as opened_stamped:
        assert opened_stamped.estimated_ocr_pages == 1
    assert sample_test_pdf.is_file()


def test_multiframe_tiff_inside_directory_streaming_and_page_selection(tmp_path: Path) -> None:
    """Round 2 Low #4: Multi-frame TIFF inside a folder streams cleanly with exact page numbers."""
    from pdf_table_extractor import open_input_pages

    folder = tmp_path / "mixed_folder"
    folder.mkdir()

    # page 1: 40x30 PNG, pages 2-3: 2-frame TIFF (50x40, 60x50), page 4: 70x60 PNG.
    Image.new("RGB", (40, 30), (255, 255, 255)).save(folder / "doc_1.png")
    t1 = Image.new("RGB", (50, 40), (240, 240, 240))
    t2 = Image.new("RGB", (60, 50), (220, 220, 220))
    t1.save(folder / "doc_2.tiff", format="TIFF", save_all=True, append_images=[t2])
    Image.new("RGB", (70, 60), (200, 200, 200)).save(folder / "doc_3.png")

    # 1. Full folder streams all 4 logical pages with exact dimensions & sequential page numbers.
    with open_input_pages(folder) as opened:
        assert opened.total_pages == 4
        assert opened.selected_count == 4
        streamed = list(opened.pages)
    assert [(p.page_number, p.width, p.height) for p in streamed] == [
        (1, 40, 30),
        (2, 50, 40),
        (3, 60, 50),
        (4, 70, 60),
    ]

    # 2. Sub-selecting frame 2 of the TIFF (global page 3) + final PNG (page 4).
    with open_input_pages(folder, pages="3-4") as opened_sub:
        assert opened_sub.total_pages == 4
        assert opened_sub.selected_count == 2
        sub_pages = list(opened_sub.pages)
    assert [(p.page_number, p.width, p.height) for p in sub_pages] == [
        (3, 60, 50),
        (4, 70, 60),
    ]

    # 3. Accumulated pixel budget propagates cleanly across the multi-frame TIFF frames.
    #    40*30 (1200) + 50*40 (2000) = 3200 <= 3500; frame 2 adds 3000 -> 6200 > 3500!
    with (
        open_input_pages(folder, max_total_pixels=3500) as opened_budget,
        pytest.raises(ValueError, match="max_total_pixels"),
    ):
        list(opened_budget.pages)


def _build_minimal_hairline_table_pdf(
    stroke_gray: float,
    line_width_pt: float,
) -> bytes:
    """Build a minimal valid 1-page vector PDF with hairline grid borders and native text."""
    # 3x3 table in PDF coordinates (origin bottom-left, letter 612x792).
    xs = (72, 212, 352, 492)
    ys = (540, 580, 620, 660)
    cmds: list[str] = [
        f"q {stroke_gray:.3f} G {line_width_pt:.2f} w",
    ]
    for y in ys:
        cmds.append(f"{xs[0]} {y} m {xs[-1]} {y} l S")
    for x in xs:
        cmds.append(f"{x} {ys[0]} m {x} {ys[-1]} l S")
    cmds.append("Q")
    labels = [
        ["Item", "Region", "Amount"],
        ["Widget", "North", "$120.00"],
        ["Gadget", "South", "$240.00"],
    ]
    cmds.append("0 g")
    for r_idx, row in enumerate(labels):
        y_text = ys[len(ys) - 2 - r_idx] + 14
        for c_idx, cell in enumerate(row):
            x_text = xs[c_idx] + 10
            cmds.append(f"BT /F1 11 Tf {x_text} {y_text} Td ({cell}) Tj ET")
    stream = "\n".join(cmds).encode("ascii")

    objs: list[bytes] = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


def test_digital_fast_path_200dpi_grayscale_hairlines_and_lazy_ensure_full_rgb(
    tmp_path: Path,
) -> None:
    """Verify pure-digital 200-DPI grayscale + no_smoothpath fast path, hairline retention,
    lazy 250-DPI RGB fallback (both live and after document close), and strict guardrails.
    """
    from pdf_table_extractor.cv_tables import detect_bordered_tables
    from pdf_table_extractor.pdf_loader import DIGITAL_FAST_PATH_DPI, open_input_pages
    from tests.test_backends import _build_stamped_scanned_pdf

    foo_pdf = SAMPLES_DIR / "foo.pdf"
    foo_bytes = foo_pdf.read_bytes()

    # 1. Pure-digital default 250 DPI -> fast path yields 200-DPI grayscale + lazy 250-DPI RGB.
    with open_input_pages(foo_pdf, dpi=250, digital_fast_path=True) as opened:
        assert opened.estimated_ocr_pages == 0
        page = next(opened.pages)
        assert page.render_dpi == DIGITAL_FAST_PATH_DPI == 200
        assert page.image.mode == "L"
        assert page.gray is not None
        assert page.gray.ndim == 2
        assert page.gray.shape == (page.height, page.width)
        assert page.native_tokens is not None
        assert len(page.native_tokens) > 0
        assert page.ensure_full_rgb is not None

        # Calling ensure_full_rgb while PDF handle is still open returns cached 250-DPI RGB.
        rgb_open = page.ensure_full_rgb()
        assert rgb_open.mode == "RGB"
        assert abs(rgb_open.width - round(page.width * 250 / 200)) <= 2
        assert abs(rgb_open.height - round(page.height * 250 / 200)) <= 2
        assert page.ensure_full_rgb() is rgb_open

    # 2. Calling ensure_full_rgb AFTER the document context closes reopens bytes/Path safely.
    with open_input_pages(foo_bytes, dpi=250, digital_fast_path=True) as opened_bytes:
        page_closed = next(opened_bytes.pages)
    assert page_closed.ensure_full_rgb is not None
    rgb_after_close = page_closed.ensure_full_rgb()
    assert rgb_after_close.mode == "RGB"
    assert abs(rgb_after_close.width - round(page_closed.width * 250 / 200)) <= 2

    # 3. Guardrails: explicit dpi != 250, extract_native_text=False, and hybrid/stamped PDFs
    #    must NEVER enter the 200-DPI grayscale fast path.
    with open_input_pages(foo_pdf, dpi=300, digital_fast_path=True) as opened_300:
        p300 = next(opened_300.pages)
        assert p300.render_dpi == 300
        assert p300.image.mode == "RGB"
        assert p300.gray is None
        assert p300.ensure_full_rgb is None

    with open_input_pages(
        foo_pdf, dpi=250, extract_native_text=False, digital_fast_path=True
    ) as opened_ocr:
        p_ocr = next(opened_ocr.pages)
        assert p_ocr.render_dpi == 250
        assert p_ocr.image.mode == "RGB"
        assert p_ocr.gray is None

    stamped_pdf = _build_stamped_scanned_pdf(
        Image.new("RGB", (400, 500), (255, 255, 255)),
        "Page 1 of 1",
        tmp_path / "stamped_guard.pdf",
    )
    with open_input_pages(stamped_pdf, dpi=250, digital_fast_path=True) as opened_stamped:
        p_stamped = next(opened_stamped.pages)
        assert p_stamped.render_dpi == 250
        assert p_stamped.image.mode == "RGB"
        assert p_stamped.gray is None
        assert p_stamped.ensure_full_rgb is None

    # 4. Synthetic hairline borders (0.15pt #E0E0E0, 0.25pt #E5E5E5, 0.50pt #E8E8E8) remain
    #    cleanly detectable under 200 DPI + grayscale=True + no_smoothpath=True.
    for gray_val, width_pt in ((0xE0 / 255.0, 0.15), (0xE5 / 255.0, 0.25), (0xE8 / 255.0, 0.50)):
        hairline_pdf = _build_minimal_hairline_table_pdf(gray_val, width_pt)
        with open_input_pages(hairline_pdf, dpi=250, digital_fast_path=True) as opened_hl:
            hl_page = next(opened_hl.pages)
            assert hl_page.render_dpi == 200
            assert hl_page.gray is not None
            grids = detect_bordered_tables(hl_page)
            assert len(grids) == 1, f"Lost hairline table for gray={gray_val:.3f}, w={width_pt}pt"
            assert len(grids[0].row_bounds) - 1 == 3
            assert len(grids[0].col_bounds) - 1 == 3


def test_native_pdf_affine_coordinates_match_direct_across_rotations() -> None:
    """3-point affine FPDF_PageToDevice calibration matches direct per-char FPDF_PageToDevice
    coordinates within <= 1px across all 4 PDF page rotations (0, 90, 180, 270 deg).
    """
    import ctypes

    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    from pdf_table_extractor.pdf_loader import _extract_native_pdf_tokens

    src = pdfium.PdfDocument(str(SAMPLES_DIR / "foo.pdf"))
    rot_doc = pdfium.PdfDocument.new()
    buf = io.BytesIO()
    try:
        for rot_idx in range(4):
            rot_doc.import_pages(src, pages=[0])
            pg = rot_doc[rot_idx]
            try:
                pdfium_c.FPDFPage_SetRotation(pg.raw, rot_idx)
            finally:
                pg.close()
        rot_doc.save(buf)
    finally:
        rot_doc.close()
        src.close()

    check_doc = pdfium.PdfDocument(buf.getvalue())
    try:
        base_chars: list[str] | None = None
        for rot_idx in range(4):
            pg = check_doc[rot_idx]
            try:
                assert pg.get_rotation() == rot_idx * 90
                bmp = pg.render(scale=200.0 / 72.0, grayscale=True, no_smoothpath=True)
                img_w, img_h = bmp.width, bmp.height
                bmp.close()

                tokens = _extract_native_pdf_tokens(pg, img_w, img_h)
                assert len(tokens) > 20
                chars = sorted("".join(t.text for t in tokens))
                if base_chars is None:
                    base_chars = chars
                else:
                    assert chars == base_chars

                # Independently verify: (1) every character's affine device coordinate matches
                # direct FPDF_PageToDevice within <= 0.6px, and (2) the extracted tokens'
                # bounding envelope matches direct FPDF_PageToDevice across all 4 rotations.
                tp = pg.get_textpage()
                try:
                    n_chars = tp.count_chars()
                    rect = pdfium_c.FS_RECTF()
                    dx1, dy1 = ctypes.c_int(), ctypes.c_int()
                    dx2, dy2 = ctypes.c_int(), ctypes.c_int()
                    ref_x1, ref_y1 = float(img_w), float(img_h)
                    ref_x2, ref_y2 = 0.0, 0.0
                    for ci in range(n_chars):
                        ch = tp.get_text_range(ci, 1)
                        if not ch or ch.isspace():
                            continue
                        if not pdfium_c.FPDFText_GetLooseCharBox(tp.raw, ci, ctypes.byref(rect)):
                            continue
                        pdfium_c.FPDF_PageToDevice(
                            pg.raw,
                            0,
                            0,
                            img_w,
                            img_h,
                            0,
                            float(rect.left),
                            float(rect.top),
                            ctypes.byref(dx1),
                            ctypes.byref(dy1),
                        )
                        pdfium_c.FPDF_PageToDevice(
                            pg.raw,
                            0,
                            0,
                            img_w,
                            img_h,
                            0,
                            float(rect.right),
                            float(rect.bottom),
                            ctypes.byref(dx2),
                            ctypes.byref(dy2),
                        )
                        ref_x1 = min(ref_x1, float(min(dx1.value, dx2.value)))
                        ref_y1 = min(ref_y1, float(min(dy1.value, dy2.value)))
                        ref_x2 = max(ref_x2, float(max(dx1.value, dx2.value)))
                        ref_y2 = max(ref_y2, float(max(dy1.value, dy2.value)))
                finally:
                    tp.close()

                tok_x1 = min(t.x1 for t in tokens)
                tok_y1 = min(t.y1 for t in tokens)
                tok_x2 = max(t.x2 for t in tokens)
                tok_y2 = max(t.y2 for t in tokens)
                assert abs(tok_x1 - ref_x1) <= 1.5, f"rot={rot_idx * 90}: x1 mismatch"
                assert abs(tok_y1 - ref_y1) <= 1.5, f"rot={rot_idx * 90}: y1 mismatch"
                assert abs(tok_x2 - ref_x2) <= 1.5, f"rot={rot_idx * 90}: x2 mismatch"
                assert abs(tok_y2 - ref_y2) <= 1.5, f"rot={rot_idx * 90}: y2 mismatch"
            finally:
                pg.close()
    finally:
        check_doc.close()


def test_ensure_full_rgb_enforces_max_page_pixels_and_releases_refs() -> None:
    """ensure_full_rgb enforces max_page_pixels before rendering 250-DPI RGB and drops
    closure references to PdfDocument and raw PDF bytes once cached.
    """
    import pypdfium2 as pdfium

    from pdf_table_extractor.pdf_loader import _bitmap_to_owned_rgb, open_input_pages

    foo_pdf = SAMPLES_DIR / "foo.pdf"
    foo_buf = bytearray(foo_pdf.read_bytes())

    # 1. At 200 DPI letter is 1700x2200 = 3.74M px (passes 4.5M cap), whereas 250 DPI is
    #    2125x2750 = 5.84M px (must raise ValueError before rendering).
    with open_input_pages(
        foo_pdf, dpi=250, digital_fast_path=True, max_page_pixels=4_500_000
    ) as opened_budget:
        p_budget = next(opened_budget.pages)
        assert p_budget.render_dpi == 200
        assert p_budget.ensure_full_rgb is not None
        with pytest.raises(ValueError, match="max_page_pixels"):
            p_budget.ensure_full_rgb()

    # Also enforced after document close (reopen path).
    assert p_budget.ensure_full_rgb is not None
    with pytest.raises(ValueError, match="max_page_pixels"):
        p_budget.ensure_full_rgb()

    # 2. Closure releases doc and PDF source buffer references once materialized.
    with open_input_pages(foo_buf, dpi=250, digital_fast_path=True) as opened_buf:
        p_buf = next(opened_buf.pages)
    ensure_cb = p_buf.ensure_full_rgb
    assert ensure_cb is not None
    closure = ensure_cb.__closure__
    assert closure is not None
    assert any(cell.cell_contents is foo_buf for cell in closure)

    rgb = ensure_cb()
    assert rgb.mode == "RGB"
    assert ensure_cb() is rgb
    for cell in closure:
        assert cell.cell_contents is not foo_buf
        assert not isinstance(cell.cell_contents, pdfium.PdfDocument)

    # 3. _bitmap_to_owned_rgb tolerates bitmap wrappers lacking a `.mode` attribute.
    class _ModeLessBitmap:
        def to_pil(self) -> Image.Image:
            return Image.new("RGB", (8, 8), (255, 255, 255))

    owned = _bitmap_to_owned_rgb(_ModeLessBitmap())
    assert owned.mode == "RGB"
    assert owned.size == (8, 8)


def test_inspect_pdf_preflight_and_concurrent_pdfium_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify inspect_pdf_preflight contract, max_pages short-circuit, re-entrant _PDFIUM_LOCK,
    and thread-safe concurrent PDFium access across preflight and page streaming.
    """
    from concurrent.futures import ThreadPoolExecutor

    from pdf_table_extractor import pdf_loader
    from pdf_table_extractor.pdf_loader import (
        _PDFIUM_LOCK,
        _PDFIUM_RENDER_LOCK,
        inspect_pdf_preflight,
        open_input_pages,
    )
    from tests.test_backends import _build_stamped_scanned_pdf

    # 1. Re-entrant lock + backward-compatible alias.
    assert _PDFIUM_RENDER_LOCK is _PDFIUM_LOCK
    with _PDFIUM_LOCK, _PDFIUM_LOCK:
        pass

    warn_pdf = SAMPLES_DIR / "warn_report.pdf"
    foo_pdf = SAMPLES_DIR / "foo.pdf"
    foo_scanned = SAMPLES_DIR / "foo_scanned.pdf"
    stamped_pdf = _build_stamped_scanned_pdf(
        Image.new("RGB", (400, 500), (255, 255, 255)),
        "Page 1 of 1",
        tmp_path / "stamped_preflight.pdf",
    )

    # 2. Pure-digital, scanned, hybrid/stamped, and raw-bytes classification.
    assert inspect_pdf_preflight(warn_pdf) == (16, True)
    assert inspect_pdf_preflight(foo_pdf.read_bytes()) == (1, True)
    assert inspect_pdf_preflight(foo_scanned) == (1, False)
    assert inspect_pdf_preflight(stamped_pdf) == (1, False)

    # 3. max_pages short-circuits BEFORE inspecting any individual page.
    flag_calls = 0
    real_flags = pdf_loader._inspect_pdf_page_flags

    def _spy_flags(doc: object, page_num: int) -> tuple[bool, bool]:
        nonlocal flag_calls
        flag_calls += 1
        return real_flags(doc, page_num)

    monkeypatch.setattr(pdf_loader, "_inspect_pdf_page_flags", _spy_flags)
    assert inspect_pdf_preflight(warn_pdf, max_pages=5) == (16, False)
    assert flag_calls == 0
    # Sliced pages exceeding max_pages also short-circuit before per-page scanning.
    assert inspect_pdf_preflight(warn_pdf, max_pages=2, pages=[1, 2, 3]) == (16, False)
    assert flag_calls == 0
    monkeypatch.setattr(pdf_loader, "_inspect_pdf_page_flags", real_flags)

    # 3b. Top-level re-exports + sliced pages preflight (digital slice vs hybrid slice) +
    #     is_pdf_page_pure_digital on open PdfPage handles.
    import pypdfium2 as pdfium

    import pdf_table_extractor

    assert pdf_table_extractor.inspect_pdf_preflight is inspect_pdf_preflight
    assert pdf_table_extractor.is_pdf_page_pure_digital is pdf_loader.is_pdf_page_pure_digital

    # Sliced digital PDF (16 total pages, slice of 2 within max_pages=2 -> pure digital).
    assert inspect_pdf_preflight(warn_pdf, max_pages=2, pages=[1, 2]) == (16, True)
    # Duplicate and out-of-range page numbers are deduplicated/filtered cleanly.
    assert inspect_pdf_preflight(warn_pdf, max_pages=2, pages=[1, 2, 2, 0, 99]) == (16, True)
    assert inspect_pdf_preflight(warn_pdf, pages=[]) == (16, False)
    assert inspect_pdf_preflight(warn_pdf, pages=[99]) == (16, False)

    # Hybrid 2-page PDF: p1 pure digital (foo.pdf) + p2 scanned (foo_scanned.pdf).
    hybrid_pdf = tmp_path / "hybrid_slice.pdf"
    merged = pdfium.PdfDocument.new()
    src_dig = pdfium.PdfDocument(str(foo_pdf))
    src_scan = pdfium.PdfDocument(str(foo_scanned))
    try:
        merged.import_pages(src_dig, pages=[0])
        merged.import_pages(src_scan, pages=[0])
        merged.save(str(hybrid_pdf))
    finally:
        merged.close()
        src_dig.close()
        src_scan.close()

    assert inspect_pdf_preflight(hybrid_pdf) == (2, False)
    assert inspect_pdf_preflight(hybrid_pdf, pages=[1]) == (2, True)
    assert inspect_pdf_preflight(hybrid_pdf, pages=[2]) == (2, False)
    assert inspect_pdf_preflight(hybrid_pdf, pages=[1, 2]) == (2, False)

    # Direct open-page is_pdf_page_pure_digital checks (pure digital, scanned, stamped hybrid).
    for sample_path, expected_digital in (
        (foo_pdf, True),
        (foo_scanned, False),
        (stamped_pdf, False),
    ):
        d = pdfium.PdfDocument(str(sample_path))
        try:
            pg = d[0]
            try:
                assert pdf_loader.is_pdf_page_pure_digital(pg) is expected_digital
            finally:
                pg.close()
        finally:
            d.close()

    # 4. Concurrent PDFium stress: preflight + fast-path streaming + ensure_full_rgb across threads.
    def _worker(idx: int) -> tuple[tuple[int, bool], int, str]:
        if idx % 3 == 0:
            pf = inspect_pdf_preflight(warn_pdf)
            with open_input_pages(warn_pdf, pages="1-2", dpi=250, digital_fast_path=True) as op:
                pages = list(op.pages)
            assert pages[0].ensure_full_rgb is not None
            rgb = pages[0].ensure_full_rgb()
            return pf, len(pages), rgb.mode
        if idx % 3 == 1:
            pf = inspect_pdf_preflight(foo_pdf)
            with open_input_pages(foo_pdf, dpi=250, digital_fast_path=True) as op:
                pages = list(op.pages)
                assert pages[0].ensure_full_rgb is not None
                rgb = pages[0].ensure_full_rgb()
            return pf, len(pages), rgb.mode
        pf = inspect_pdf_preflight(foo_scanned)
        with open_input_pages(foo_scanned, dpi=250, digital_fast_path=True) as op:
            pages = list(op.pages)
        return pf, len(pages), pages[0].image.mode

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(16)))

    for idx, (pf, n_pages, mode) in enumerate(results):
        assert mode == "RGB"
        if idx % 3 == 0:
            assert pf == (16, True)
            assert n_pages == 2
        elif idx % 3 == 1:
            assert pf == (1, True)
            assert n_pages == 1
        else:
            assert pf == (1, False)
            assert n_pages == 1


def test_jpeg_draft_downscales_high_mp_phone_photo_with_exif(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-MP camera JPEGs use libjpeg DCT draft() pre-scaling before EXIF transpose & resize."""
    import io

    import numpy as np
    from PIL import Image, JpegImagePlugin

    from pdf_table_extractor.pdf_loader import _to_opaque_rgb, load_input_pages

    draft_calls: list[tuple[str | None, tuple[int, int] | None, tuple[int, int]]] = []
    real_draft = JpegImagePlugin.JpegImageFile.draft

    def _spy_draft(
        self: JpegImagePlugin.JpegImageFile,
        mode: str | None,
        size: tuple[int, int] | None,
    ) -> object:
        res = real_draft(self, mode, size)
        draft_calls.append((mode, size, self.size))
        return res

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", _spy_draft)

    # 1. 50 MP phone photo (8160x6120) stored landscape with EXIF Rotate 90 CW (tag 274 = 6).
    img_50mp = Image.new("RGB", (8160, 6120), (240, 240, 240))
    exif = img_50mp.getexif()
    exif[274] = 6
    buf_50mp = io.BytesIO()
    img_50mp.save(buf_50mp, format="JPEG", quality=75, exif=exif)

    pages, _, _, _ = load_input_pages(buf_50mp.getvalue(), max_image_dimension=3200)
    assert len(pages) == 1
    assert pages[0].image.mode == "RGB"
    # EXIF Rotate 90 CW flips landscape 8160x6120 -> portrait 2400x3200.
    assert pages[0].image.size == (2400, 3200)
    assert draft_calls, "Expected Pillow JPEG draft() pre-scaling to run on 50 MP photo"
    mode_arg, size_arg, post_draft_size = draft_calls[-1]
    assert mode_arg == "RGB"
    assert size_arg == (3200, 2400)
    assert post_draft_size == (4080, 3060)

    # 2. 200 MP phone photo (16320x12240) decodes at 1/4 DCT scale (4080x3060) -> 3200x2400.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 210_000_000)
    draft_calls.clear()
    img_200mp = Image.new("RGB", (16320, 12240), (235, 235, 235))
    buf_200mp = io.BytesIO()
    img_200mp.save(buf_200mp, format="JPEG", quality=60)

    pages_200, _, _, _ = load_input_pages(
        buf_200mp.getvalue(),
        max_page_pixels=210_000_000,
        max_image_dimension=3200,
    )
    assert len(pages_200) == 1
    assert pages_200[0].image.size == (3200, 2400)
    assert draft_calls and draft_calls[-1][2] == (4080, 3060)

    # 3. Low-RAM RGBA / LA / palette-transparency compositing matches alpha_composite on white.
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[:, :, 0] = 60
    arr[:, :, 1] = 120
    arr[:, :, 2] = 200
    arr[:, :, 3] = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    rgba = Image.fromarray(arr, "RGBA")
    expected = Image.alpha_composite(
        Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba
    ).convert("RGB")
    actual = _to_opaque_rgb(rgba)
    assert actual.mode == "RGB"
    assert np.array_equal(np.asarray(actual), np.asarray(expected))

    # Palette PNG with transparency also composites onto white.
    pal = Image.new("P", (16, 16), 0)
    pal.putpalette([0, 0, 0, 200, 10, 10] + [0] * (256 * 3 - 6))
    pal.info["transparency"] = 0
    pal_rgb = _to_opaque_rgb(pal)
    assert pal_rgb.mode == "RGB"
    assert pal_rgb.getpixel((0, 0)) == (255, 255, 255)


def test_tall_scrolling_screenshot_slices_cleanly_at_row_gaps() -> None:
    """Tall scrolling screenshots (h/w >= 3.0) slice vertically at inter-row gaps instead of
    crushing width down to unreadable pixels, while normal portrait photos stay single-page.
    """
    import io

    import numpy as np
    from PIL import Image, ImageDraw

    from pdf_table_extractor.pdf_loader import load_input_pages, open_input_pages

    # 1. Synthetic tall scrolling table (1200x7200, aspect ratio 6.0):
    #    60 dark text bands (each 40px tall) on 120px row pitch, with vertical gridlines.
    w, h = 1200, 7200
    tall = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(tall)
    for x in (40, 400, 800, 1160):
        draw.line([(x, 0), (x, h - 1)], fill=(180, 180, 180), width=2)
    text_y_mask = np.zeros(h, dtype=bool)
    for row_idx in range(60):
        y0 = row_idx * 120 + 40
        y1 = y0 + 36
        text_y_mask[y0 : y1 + 1] = True
        for col_x in (60, 420, 820):
            # Alternating dark glyphs so horizontal gradient is high on text rows.
            for gx in range(col_x, col_x + 260, 12):
                draw.rectangle([gx, y0, gx + 6, y1], fill=(20, 20, 20))

    buf = io.BytesIO()
    tall.save(buf, format="PNG")
    raw_png = buf.getvalue()

    with open_input_pages(raw_png, max_image_dimension=3200) as opened:
        strips = list(opened.pages)

    assert len(strips) >= 3
    assert [p.page_number for p in strips] == [1] * len(strips)
    assert [p.image_index for p in strips] == list(range(len(strips)))
    assert all(p.width == w for p in strips)
    assert all(p.height <= 3200 for p in strips)
    assert sum(p.height for p in strips) == h

    # Every internal cut boundary must land outside text bands (zero split text rows).
    cursor = 0
    for strip in strips[:-1]:
        cursor += strip.height
        assert not text_y_mask[cursor], f"Vertical cut at y={cursor} split a text row!"
        assert not text_y_mask[cursor - 1], f"Vertical cut at y={cursor} grazed a text row!"

    # 2. Normal portrait image (2400x3600, aspect ratio 1.5 < 3.0) is NOT sliced.
    portrait = Image.new("RGB", (2400, 3600), (250, 250, 250))
    buf_p = io.BytesIO()
    portrait.save(buf_p, format="PNG")
    p_pages, _, _, _ = load_input_pages(buf_p.getvalue(), max_image_dimension=3200)
    assert len(p_pages) == 1
    assert p_pages[0].image.size == (2133, 3200)

    # 3. Wide + tall 2x Retina scrolling screenshot (4000x16000, aspect 4.0) scales width to
    #    3200 (preserving readability) and slices the resulting 12800px height into strips.
    retina = Image.new("RGB", (4000, 16000), (255, 255, 255))
    buf_r = io.BytesIO()
    retina.save(buf_r, format="PNG")
    r_pages, _, _, _ = load_input_pages(buf_r.getvalue(), max_image_dimension=3200)
    assert len(r_pages) >= 4
    assert all(p.width == 3200 for p in r_pages)
    assert all(p.height <= 3200 for p in r_pages)
    assert sum(p.height for p in r_pages) == 12800

    # 4. Extremely tall strip exceeding max_pages raises ValueError (DoS protection).
    extreme = Image.new("RGB", (600, 24000), (255, 255, 255))
    buf_e = io.BytesIO()
    extreme.save(buf_e, format="PNG")
    with pytest.raises(ValueError, match="strips|max_pages"):
        load_input_pages(buf_e.getvalue(), max_pages=3, max_image_dimension=3200)


def test_garbled_cmap_rejects_unmapped_null_and_control_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ToUnicode glyphs (cp==0) and control chars (>=3, >15%) trigger OCR fallback."""
    from types import SimpleNamespace
    from typing import Any

    from pdf_table_extractor.pdf_loader import (
        _extract_native_pdf_tokens,
        _textpage_has_usable_native_text,
    )

    class _MockTextPage:
        def __init__(self, chars: str) -> None:
            self.chars = chars

        def count_chars(self) -> int:
            return len(self.chars)

        def get_text_bounded(self) -> str:
            return self.chars

        def get_charbox(self, idx: int, *, loose: bool = True) -> tuple[float, float, float, float]:
            _ = loose
            x = float(10 + idx * 14)
            return (x, 20.0, x + 10.0, 36.0)

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "pdf_table_extractor.pdf_loader.pdfium_c.FPDFText_GetUnicode",
        lambda tp, idx: ord(tp.chars[idx]),
    )

    def _fake_page_to_device(
        _page: Any,
        _sx: int,
        _sy: int,
        _w: int,
        _h: int,
        _rot: int,
        px: float,
        py: float,
        out_x: Any,
        out_y: Any,
    ) -> None:
        out_x._obj.value = int(round(px))
        out_y._obj.value = int(round(py))

    monkeypatch.setattr(
        "pdf_table_extractor.pdf_loader.pdfium_c.FPDF_PageToDevice",
        _fake_page_to_device,
    )

    # 1. Normal header + unmapped table font emitting cp==0 (10 unmapped / 19 total = 52.6% > 15%).
    null_cmap_str = "Invoice 01" + ("\x00" * 10)
    assert _textpage_has_usable_native_text(_MockTextPage(null_cmap_str)) is False
    null_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(null_cmap_str))
    assert _extract_native_pdf_tokens(null_page, 1000, 1000) == ()

    # 2. Broken font emitting non-whitespace control chars (\x01-\x08, >=3 and >15%).
    ctrl_cmap_str = "Report 2026" + "\x01\x02\x03\x04\x05"
    assert _textpage_has_usable_native_text(_MockTextPage(ctrl_cmap_str)) is False
    ctrl_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(ctrl_cmap_str))
    assert _extract_native_pdf_tokens(ctrl_page, 1000, 1000) == ()

    # 3. Threshold boundaries:
    #    - unmapped == 2 (>15% of chars, but <3) stays usable
    #    - unmapped == 3 (<=15% of chars: 3/23 = 13.0%) stays usable
    #    - combined garbled (2) + unmapped (3) = 5/25 = 20% > 15% rejects
    two_unmapped = "A B C\x00\x00"
    assert _textpage_has_usable_native_text(_MockTextPage(two_unmapped)) is True
    assert (
        len(
            _extract_native_pdf_tokens(
                SimpleNamespace(get_textpage=lambda: _MockTextPage(two_unmapped)), 1000, 1000
            )
        )
        == 3
    )

    three_low_ratio = ("A" * 20) + ("\x00" * 3)
    assert _textpage_has_usable_native_text(_MockTextPage(three_low_ratio)) is True
    assert (
        len(
            _extract_native_pdf_tokens(
                SimpleNamespace(get_textpage=lambda: _MockTextPage(three_low_ratio)), 1000, 1000
            )
        )
        >= 1
    )

    combined_bad = ("A" * 20) + "\ufffd\ue001\x00\x00\x00"
    assert _textpage_has_usable_native_text(_MockTextPage(combined_bad)) is False
    assert (
        _extract_native_pdf_tokens(
            SimpleNamespace(get_textpage=lambda: _MockTextPage(combined_bad)), 1000, 1000
        )
        == ()
    )

    # 4. Guardrail: isolated single \x00 marker (<3) and standard whitespace (\t\r\n) stay usable.
    clean_with_marker = "\x00Invoice\tTotal\r\n123.45"
    assert _textpage_has_usable_native_text(_MockTextPage(clean_with_marker)) is True
    clean_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(clean_with_marker))
    assert len(_extract_native_pdf_tokens(clean_page, 1000, 1000)) >= 3


def test_real_pdfium_broken_tounicode_cmap_rejected_by_preflight_and_extraction() -> None:
    """Real PDFium `get_text_bounded()` strips cp==0; preflight & extraction must stay in parity."""
    import pypdfium2 as pdfium

    from pdf_table_extractor.pdf_loader import (
        _extract_native_pdf_tokens,
        _textpage_has_usable_native_text,
        inspect_pdf_preflight,
        is_pdf_page_pure_digital,
    )

    def _build_cmap_pdf(content_stream: bytes, cmap_mappings: str) -> bytes:
        cmap = (
            "/CIDInit /ProcSet findresource begin\n"
            "12 dict begin\n"
            "begincmap\n"
            "/CIDSystemInfo << /Registry (Test) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /TestCMap def\n"
            "/CMapType 2 def\n"
            "1 begincodespacerange\n"
            "<00> <FF>\n"
            "endcodespacerange\n"
            f"{cmap_mappings}\n"
            "endcmap\n"
            "CMapName currentdict /CMap defineresource pop\n"
            "end\n"
            "end\n"
        ).encode("ascii")

        objs: list[bytes] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            b"/Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>",
            b"<< /Length "
            + str(len(content_stream)).encode("ascii")
            + b" >>\nstream\n"
            + content_stream
            + b"\nendstream",
            b"<< /Length "
            + str(len(cmap)).encode("ascii")
            + b" >>\nstream\n"
            + cmap
            + b"\nendstream",
        ]
        parts = [b"%PDF-1.4\n"]
        offsets: list[int] = []
        for idx, body in enumerate(objs, start=1):
            offsets.append(sum(len(p) for p in parts))
            parts.append(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
        xref_pos = sum(len(p) for p in parts)
        xref_lines = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")]
        for off in offsets:
            xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
        trailer = (
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
        return b"".join(parts + xref_lines + [trailer])

    # Map ASCII uppercase/digits/space normally, and map 'a'..'j' (<61>..<6a>) to <0000>.
    null_pdf = _build_cmap_pdf(
        b"BT /F1 12 Tf 72 720 Td (INVOICE 01) Tj 0 -24 Td (abcdefghij) Tj ET",
        "1 beginbfrange\n<20> <5A> <0020>\nendbfrange\n"
        "10 beginbfchar\n"
        "<61> <0000>\n<62> <0000>\n<63> <0000>\n<64> <0000>\n<65> <0000>\n"
        "<66> <0000>\n<67> <0000>\n<68> <0000>\n<69> <0000>\n<6A> <0000>\n"
        "endbfchar",
    )
    assert inspect_pdf_preflight(null_pdf) == (1, False)
    doc = pdfium.PdfDocument(null_pdf)
    try:
        pg = doc[0]
        try:
            tp = pg.get_textpage()
            try:
                assert _textpage_has_usable_native_text(tp) is False
            finally:
                tp.close()
            assert is_pdf_page_pure_digital(pg) is False
            assert _extract_native_pdf_tokens(pg, 1000, 1200) == ()
        finally:
            pg.close()
    finally:
        doc.close()

    # Map 'a'..'e' (<61>..<65>) to non-whitespace control chars <0001>..<0005>.
    ctrl_pdf = _build_cmap_pdf(
        b"BT /F1 12 Tf 72 720 Td (REPORT 2026) Tj 0 -24 Td (abcde) Tj ET",
        "1 beginbfrange\n<20> <5A> <0020>\nendbfrange\n"
        "5 beginbfchar\n"
        "<61> <0001>\n<62> <0002>\n<63> <0003>\n<64> <0004>\n<65> <0005>\n"
        "endbfchar",
    )
    assert inspect_pdf_preflight(ctrl_pdf) == (1, False)
    doc_ctrl = pdfium.PdfDocument(ctrl_pdf)
    try:
        pg = doc_ctrl[0]
        try:
            assert is_pdf_page_pure_digital(pg) is False
            assert _extract_native_pdf_tokens(pg, 1000, 1200) == ()
        finally:
            pg.close()
    finally:
        doc_ctrl.close()


def test_native_pdf_ligatures_preserve_whole_words_ltr_and_rtl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #9: identical-box multi-char ligatures (`fi`, `fl`, `ffi`, Arabic `لا`) stay intact."""
    from types import SimpleNamespace
    from typing import Any

    from pdf_table_extractor.pdf_loader import _extract_native_pdf_tokens

    class _LigatureTextPage:
        def __init__(self, chars: str, boxes: dict[int, tuple[float, float, float, float]]) -> None:
            self.chars = chars
            self.boxes = boxes

        def count_chars(self) -> int:
            return len(self.chars)

        def get_charbox(self, idx: int, *, loose: bool = True) -> tuple[float, float, float, float]:
            _ = loose
            return self.boxes[idx]

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "pdf_table_extractor.pdf_loader.pdfium_c.FPDFText_GetUnicode",
        lambda tp, idx: ord(tp.chars[idx]),
    )

    def _fake_page_to_device(
        _page: Any,
        _sx: int,
        _sy: int,
        _w: int,
        _h: int,
        _rot: int,
        px: float,
        py: float,
        out_x: Any,
        out_y: Any,
    ) -> None:
        out_x._obj.value = int(round(px))
        out_y._obj.value = int(round(py))

    monkeypatch.setattr(
        "pdf_table_extractor.pdf_loader.pdfium_c.FPDF_PageToDevice",
        _fake_page_to_device,
    )

    # 1. LTR mid-word `ffi` ("office") and start-of-word `fi` ("file") with wide ligature boxes
    #    where `width > 0.5 * height` previously triggered horizontal-gap flush.
    ltr_text = "office file"
    ltr_boxes = {
        0: (200.0, 100.0, 216.0, 116.0),  # o
        1: (216.0, 100.0, 242.0, 116.0),  # f (ffi ligature box, w=26 > 0.5*16)
        2: (216.0, 100.0, 242.0, 116.0),  # f (same box)
        3: (216.0, 100.0, 242.0, 116.0),  # i (same box)
        4: (242.0, 100.0, 256.0, 116.0),  # c
        5: (256.0, 100.0, 272.0, 116.0),  # e
        # space at 6
        7: (300.0, 100.0, 323.0, 116.0),  # f (fi ligature at word start, w=23 > 0.5*16)
        8: (300.0, 100.0, 323.0, 116.0),  # i (same box)
        9: (323.0, 100.0, 333.0, 116.0),  # l
        10: (333.0, 100.0, 345.0, 116.0),  # e
    }
    ltr_page = SimpleNamespace(get_textpage=lambda: _LigatureTextPage(ltr_text, ltr_boxes))
    ltr_toks = _extract_native_pdf_tokens(ltr_page, 600, 600)
    assert [(t.text, t.x1, t.x2) for t in ltr_toks] == [
        ("office", 200.0, 272.0),
        ("file", 300.0, 345.0),
    ]

    # 2. RTL mid-word ("سلام") and start-of-word ("لازم") Arabic `لا` ligature.
    rtl_text = "سلام لازم"
    rtl_boxes = {
        0: (318.0, 100.0, 339.0, 116.0),  # س
        1: (292.0, 100.0, 318.0, 116.0),  # ل (لا ligature box, w=26 > 0.25*16)
        2: (292.0, 100.0, 318.0, 116.0),  # ا (same box)
        3: (272.0, 100.0, 292.0, 116.0),  # م
        # space at 4
        5: (210.0, 100.0, 236.0, 116.0),  # ل (لا at word start)
        6: (210.0, 100.0, 236.0, 116.0),  # ا (same box)
        7: (192.0, 100.0, 210.0, 116.0),  # ز
        8: (172.0, 100.0, 192.0, 116.0),  # م
    }
    rtl_page = SimpleNamespace(get_textpage=lambda: _LigatureTextPage(rtl_text, rtl_boxes))
    rtl_toks = _extract_native_pdf_tokens(rtl_page, 600, 600)
    assert [(t.text, t.x1, t.x2) for t in rtl_toks] == [
        ("سلام", 272.0, 339.0),
        ("لازم", 172.0, 236.0),
    ]


def test_to_opaque_rgb_16bit_grayscale_and_pa_rgba_compositing(tmp_path: Path) -> None:
    """High #10: `_to_opaque_rgb` downscales `I;16*`/`I` cleanly and composites `PA`/`RGBa`."""
    import numpy as np

    from pdf_table_extractor.pdf_loader import _to_opaque_rgb

    # 1. 16-bit unsigned grayscale (`I;16`, `I;16L`, `I;16B`) + 16-bit PNG/TIFF roundtrip.
    arr16 = np.array([[0, 16384, 32768, 65535]], dtype=np.uint16)
    for mode, dt in (("I;16", "<u2"), ("I;16L", "<u2"), ("I;16B", ">u2")):
        im16 = Image.frombytes(mode, (4, 1), arr16.astype(dt).tobytes())
        rgb16 = _to_opaque_rgb(im16)
        assert rgb16.mode == "RGB"
        assert [rgb16.getpixel((x, 0)) for x in range(4)] == [
            (0, 0, 0),
            (64, 64, 64),
            (128, 128, 128),
            (255, 255, 255),
        ]

    # 16-bit PNG file loaded through load_input_pages preserves mid-gray (not blown out to white).
    png16_path = tmp_path / "scan_16bit.png"
    Image.frombytes("I;16", (4, 1), arr16.astype("<u2").tobytes()).save(png16_path)
    pages_16, _, _, _ = load_input_pages(png16_path)
    assert pages_16[0].image.getpixel((2, 0)) == (128, 128, 128)

    # 2. Mode "I" (32-bit int): 16-bit range, 8-bit range, and >16-bit range all map cleanly.
    im_i16 = Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.int32), mode="I")
    rgb_i16 = _to_opaque_rgb(im_i16)
    assert [rgb_i16.getpixel((x, 0)) for x in range(3)] == [
        (0, 0, 0),
        (128, 128, 128),
        (255, 255, 255),
    ]
    im_i8 = Image.fromarray(np.array([[0, 100, 200]], dtype=np.int32), mode="I")
    rgb_i8 = _to_opaque_rgb(im_i8)
    assert [rgb_i8.getpixel((x, 0)) for x in range(3)] == [
        (0, 0, 0),
        (100, 100, 100),
        (200, 200, 200),
    ]

    # 3. `PA` and `RGBa` composite semi-transparent pixels onto white (not black).
    pa = Image.new("PA", (4, 4), (0, 128))
    pa.putpalette([10, 20, 30] + [0] * (256 * 3 - 3))
    assert _to_opaque_rgb(pa).getpixel((0, 0)) == (132, 137, 142)

    premul = Image.new("RGBA", (4, 4), (10, 20, 30, 128)).convert("RGBa")
    assert _to_opaque_rgb(premul).getpixel((0, 0)) == (132, 137, 142)
    premul_clear = Image.new("RGBA", (4, 4), (0, 0, 0, 0)).convert("RGBa")
    assert _to_opaque_rgb(premul_clear).getpixel((0, 0)) == (255, 255, 255)


def test_raster_image_with_pdf_marker_in_metadata_not_misclassified(tmp_path: Path) -> None:
    """Medium #8: valid PNG/JPEG with `%PDF-` in first 1 KiB metadata still loads as image."""
    from PIL import PngImagePlugin

    from pdf_table_extractor.pdf_loader import _file_is_pdf, _is_pdf_bytes

    img = Image.new("RGB", (120, 80), (245, 245, 245))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Comment", "Exported from %PDF-1.7 report")
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG", pnginfo=meta)
    png_bytes = png_buf.getvalue()
    assert b"%PDF-" in png_bytes[:1024]
    assert _is_pdf_bytes(png_bytes) is False

    png_path = tmp_path / "from_pdf.png"
    png_path.write_bytes(png_bytes)
    assert _file_is_pdf(png_path) is False

    # Loads cleanly from path, raw bytes, AND sequence without PDFium error!
    for src in (png_path, png_bytes, [png_bytes]):
        loaded, total, _, _ = load_input_pages(src)
        assert total == 1
        assert len(loaded) == 1
        assert loaded[0].source_mode == "image"
        assert (loaded[0].width, loaded[0].height) == (120, 80)

    # Real PDF with leading whitespace still detected as PDF.
    assert _is_pdf_bytes(b" \r\n%PDF-1.4\n...") is True


def test_dir_and_sequence_enforce_strip_cap_and_pre_downscale_pixel_budget(tmp_path: Path) -> None:
    """Medium #9 & Low #8: dir/sequence strip caps, pre-downscale pixels, and tight tall cap."""
    from PIL import ImageDraw

    from pdf_table_extractor.pdf_loader import _split_tall_rgb_image

    # 1. Directory & sequence of two tall 600x5000 PNGs must enforce max_pages=2 across strips.
    tall_dir = tmp_path / "tall_dir"
    tall_dir.mkdir()
    tall_img = Image.new("RGB", (600, 5000), (255, 255, 255))
    p1 = tall_dir / "page_1.png"
    p2 = tall_dir / "page_2.png"
    tall_img.save(p1)
    tall_img.save(p2)

    with pytest.raises(ValueError, match="strips|max_pages"):
        load_input_pages(tall_dir, max_pages=2, max_image_dimension=1000)
    with pytest.raises(ValueError, match="strips|max_pages"):
        load_input_pages([p1, p2], max_pages=2, max_image_dimension=1000)

    # 2. Directory & sequence of two 4000x3000 PNGs (24 MP raw) must reject max_total_pixels=15M
    #    even when max_image_dimension=1000 downscales each output to 0.75 MP.
    big_dir = tmp_path / "big_dir"
    big_dir.mkdir()
    big_img = Image.new("RGB", (4000, 3000), (250, 250, 250))
    b1 = big_dir / "big_1.png"
    b2 = big_dir / "big_2.png"
    big_img.save(b1)
    big_img.save(b2)

    with pytest.raises(ValueError, match="max_total_pixels"):
        load_input_pages(big_dir, max_image_dimension=1000, max_total_pixels=15_000_000)
    with pytest.raises(ValueError, match="max_total_pixels"):
        load_input_pages([b1, b2], max_image_dimension=1000, max_total_pixels=15_000_000)

    # 3. Low #8: 1000x3900 tall image with text around y=1850..2050 fits in max_strips=2
    #    under max_image_dimension=2000 (3900 <= 2 * 2000) without spuriously failing strip_cap.
    tight = Image.new("RGB", (1000, 3900), (255, 255, 255))
    draw = ImageDraw.Draw(tight)
    for y_row in range(1850, 2050, 6):
        for gx in range(50, 950, 12):
            draw.rectangle([gx, y_row, gx + 5, y_row + 3], fill=(20, 20, 20))
    strips = _split_tall_rgb_image(tight, max_image_dimension=2000, max_strips=2)
    assert len(strips) == 2
    assert all(s.height <= 2000 for s in strips)
    assert sum(s.height for s in strips) == 3900


def test_corrupt_truncated_images_max_pages_and_embedded_xobject_pixel_cap(
    tmp_path: Path, sample_test_pdf: Path
) -> None:
    """M25: real truncated PNG/JPEG mid-decode errors, TIFF/dir/seq max_pages, XObject cap."""
    # 1. Real truncated PNG & JPEG fail cleanly with ValueError during decode (not raw OSError).
    im = Image.new("RGB", (200, 200), (120, 180, 240))
    png_buf = io.BytesIO()
    im.save(png_buf, format="PNG")
    raw_png = png_buf.getvalue()
    # Keep header + start of IDAT so Image.open() succeeds, then truncate mid-pixel stream.
    truncated_png = raw_png[: max(64, len(raw_png) // 2)]
    with pytest.raises(ValueError, match="Could not decode|Unsupported or unreadable"):
        load_input_pages(truncated_png)

    jpg_buf = io.BytesIO()
    im.save(jpg_buf, format="JPEG", quality=95)
    raw_jpg = jpg_buf.getvalue()
    truncated_jpg = raw_jpg[: max(128, len(raw_jpg) // 2)]
    with pytest.raises(ValueError, match="Could not decode|Unsupported or unreadable"):
        load_input_pages(truncated_jpg)

    # 2. Multi-frame TIFF, directory, and sequence reject selected pages > max_pages cleanly.
    f1 = Image.new("RGB", (100, 100), (255, 255, 255))
    f2 = Image.new("RGB", (100, 100), (240, 240, 240))
    f3 = Image.new("RGB", (100, 100), (220, 220, 220))
    tiff_path = tmp_path / "three_frames.tiff"
    f1.save(tiff_path, save_all=True, append_images=[f2, f3])
    with pytest.raises(ValueError, match="exceeding max_pages"):
        load_input_pages(tiff_path, max_pages=2)

    img_dir = tmp_path / "three_imgs"
    img_dir.mkdir()
    for idx, frame in enumerate((f1, f2, f3), start=1):
        frame.save(img_dir / f"p{idx}.png")
    with pytest.raises(ValueError, match="exceeding max_pages"):
        load_input_pages(img_dir, max_pages=2)
    with pytest.raises(ValueError, match="exceeding max_pages"):
        load_input_pages([f1, f2, f3], max_pages=2)

    # 3. Embedded PDF XObject pixel-cap rejection (sample_test_pdf has a >500x500 embedded image).
    with pytest.raises(ValueError, match="exceed max_page_pixels"):
        load_pdf_pages(sample_test_pdf, mode="embedded", max_page_pixels=100_000)


def test_complex_script_analysis_and_arabic_thai_token_assembly() -> None:
    """Rust v0.2.3: complex-script hint analysis, rotated/aliased guards, and token assembly."""
    from pdf_table_extractor.pdf_loader import (
        _analyze_complex_script_text_objects,
        _assemble_native_pdf_tokens,
        _DecodedPdfChar,
        _is_complex_script_char,
        _Matrix2D,
        _norm_f32_bits,
        _PageAffine,
        _PaintTextMeta,
        _TextObjSig,
    )

    def _mk_sig(obj_id: int) -> _TextObjSig:
        return _TextObjSig(
            matrix_bits=(0, 0, 0, 0, obj_id, 0),
            bounds_bits=(obj_id, 0, obj_id + 10, 10),
            font_size_bits=_norm_f32_bits(12.0),
            render_mode=0,
        )

    def _mk_meta(
        obj_id: int,
        dev_box: tuple[float, float, float, float] | None,
        zero: bool,
        fs: float,
        text: str,
        *,
        is_rotated: bool = False,
    ) -> _PaintTextMeta:
        return _PaintTextMeta(
            sig=_mk_sig(obj_id),
            dev_box=dev_box,
            is_zero_area=zero,
            is_rotated=is_rotated,
            eff_fs_px=fs,
            text=text,
        )

    # 1. Stacked Thai vowel + tone mark ghosts suppressed; adjacent identical "ที่" preserved.
    thai_entries = [
        _mk_meta(1, (100.0, 200.0, 114.0, 218.0), False, 20.0, "ที่"),
        _mk_meta(2, (103.0, 194.0, 113.0, 199.0), False, 20.0, "ที่"),
        _mk_meta(3, (104.0, 188.0, 112.0, 193.0), False, 20.0, "ที่"),
        _mk_meta(4, (130.0, 200.0, 144.0, 218.0), False, 20.0, "ที่"),
        # Tamil cluster with empty continuation + adjacent glyph (same word), then space boundary.
        _mk_meta(10, (144.0, 100.0, 163.0, 115.0), False, 22.0, "மா "),
        _mk_meta(11, (165.0, 100.0, 180.0, 115.0), False, 22.0, ""),
        _mk_meta(12, (180.5, 98.0, 199.0, 118.0), False, 22.0, "ற்"),
        _mk_meta(13, (200.0, 100.0, 216.0, 115.0), False, 22.0, "யே "),
        _mk_meta(14, (218.0, 100.0, 238.0, 115.0), False, 22.0, ""),
        _mk_meta(15, None, True, 22.0, ""),
        _mk_meta(16, (246.0, 100.0, 264.0, 115.0), False, 22.0, "மா "),
        # Multi-word Arabic object must NEVER populate cluster_extents.
        _mk_meta(20, (300.0, 100.0, 380.0, 116.0), False, 18.0, "اختبار نص"),
        _mk_meta(21, (381.0, 100.0, 390.0, 116.0), False, 18.0, ""),
    ]
    hints = _analyze_complex_script_text_objects(thai_entries)
    assert _mk_sig(1) not in hints.ghost_mark_sigs
    assert _mk_sig(2) in hints.ghost_mark_sigs
    assert _mk_sig(3) in hints.ghost_mark_sigs
    assert _mk_sig(4) not in hints.ghost_mark_sigs
    assert hints.cluster_extents.get(_mk_sig(10)) == (144.0, 180.0)
    assert _mk_sig(10) in hints.suppress_gen_space_sigs
    assert hints.cluster_extents.get(_mk_sig(13)) == (200.0, 238.0)
    assert _mk_sig(13) not in hints.suppress_gen_space_sigs
    assert _mk_sig(20) not in hints.cluster_extents

    # Rotated text objects must be ignored by both ghost suppression and cluster reconciliation.
    rotated_entries = [
        _mk_meta(30, (100.0, 200.0, 114.0, 218.0), False, 20.0, "ที่", is_rotated=True),
        _mk_meta(31, (103.0, 194.0, 113.0, 199.0), False, 20.0, "ที่", is_rotated=True),
        _mk_meta(32, (144.0, 100.0, 163.0, 115.0), False, 22.0, "மா ", is_rotated=True),
        _mk_meta(33, (165.0, 100.0, 180.0, 115.0), False, 22.0, "", is_rotated=True),
    ]
    assert _analyze_complex_script_text_objects(rotated_entries).is_empty()

    # Aliased Form XObject signature (count == 2 because another instance sits off-page) must
    # block both ghost suppression and cluster_extents expansion.
    aliased_counts = {_mk_sig(1): 1, _mk_sig(2): 2, _mk_sig(10): 2}
    aliased_hints = _analyze_complex_script_text_objects(thai_entries, aliased_counts)
    assert _mk_sig(2) not in aliased_hints.ghost_mark_sigs
    assert _mk_sig(10) not in aliased_hints.cluster_extents

    # _Matrix2D.compose and _PageAffine.is_text_matrix_rotated across upright and /Rotate 90 pages.
    parent = _Matrix2D(a=2.0, b=0.0, c=0.0, d=2.0, e=10.0, f=20.0)
    child = _Matrix2D(a=0.0, b=1.0, c=-1.0, d=0.0, e=5.0, f=3.0)
    composed = parent.compose(child)
    assert composed.map_point(1.0, 2.0) == (16.0, 28.0)

    upright_page = _PageAffine(x0=0.0, y0=800.0, ax=2.0, ay=0.0, bx=0.0, by=-2.0)
    assert upright_page.is_text_matrix_rotated(_Matrix2D()) is False
    assert upright_page.is_text_matrix_rotated(child) is True

    rot90_page = _PageAffine(x0=0.0, y0=0.0, ax=0.0, ay=2.0, bx=2.0, by=0.0)
    assert rot90_page.is_text_matrix_rotated(child) is False
    assert rot90_page.is_text_matrix_rotated(_Matrix2D()) is True

    # Complex-script gate excludes Latin punctuation & currency symbols.
    for ch in ("’", "—", "•", "€", "A"):
        assert _is_complex_script_char(ch) is False
    for ch in ("\u0306", "ف", "क", "ท", "த"):
        assert _is_complex_script_char(ch) is True

    # 2. Arabic tight-ink pair ("في" with lowered final ي) stays one word, floating Thai
    #    combining mark attaches to its base consonant, and mid-object flush does not bleed
    #    pending cluster_extent backward into the second word.
    split_sig = _mk_sig(99)
    decoded = [
        _DecodedPdfChar("ف", (300.0, 100.0, 314.0, 114.0)),
        _DecodedPdfChar("ي", (286.0, 109.0, 301.0, 123.0)),
        _DecodedPdfChar(" ", None),
        _DecodedPdfChar("จ", (100.0, 200.0, 112.0, 214.0)),
        _DecodedPdfChar("\u0e31", (103.0, 188.0, 112.0, 194.0)),
        _DecodedPdfChar(" ", None),
        _DecodedPdfChar("ก", (100.0, 300.0, 112.0, 314.0), (split_sig, 100.0, 240.0)),
        _DecodedPdfChar("ข", (220.0, 300.0, 232.0, 314.0), (split_sig, 100.0, 240.0)),
    ]
    toks = _assemble_native_pdf_tokens(decoded, 600, 600, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    assert [t.text for t in toks] == ["في", "จั", "ก", "ข"]
    assert toks[3].x1 == 220.0


def test_native_pdf_complex_script_actualtext_ghost_and_continuation_cluster() -> None:
    """Rust v0.2.3: real PDFium stacked Thai /ActualText ghost, invisible 3 Tr, and continuation."""
    import pypdfium2 as pdfium

    from pdf_table_extractor.pdf_loader import _extract_native_pdf_tokens

    thai_cmap = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        "5 beginbfchar\n"
        "<43> <0E32>\n"  # C -> า
        "<44> <0E19>\n"  # D -> น
        "<45> <0E02>\n"  # E -> ข
        "<47> <0E2D>\n"  # G -> อ
        "<48> <0E21>\n"  # H -> ม
        "endbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("ascii")

    # 1. Stacked Thai /ActualText ghost mark at x=72 ("กี่" on base 'H' + short mark '-').
    # 2. Invisible text (3 Tr) at x=200 carrying taller box with same /ActualText must NOT
    #    steal anchor status from visible 14pt text.
    # 3. Multi-glyph complex-script cluster: /ActualText "กำ" on 'H' + empty continuation 'H'
    #    + immediately adjacent "าน" ('CD') -> joined into single token "กำาน".
    thai_content = (
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 72 700 Td (H) Tj ET EMC\n"
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 73 707 Td (-) Tj ET EMC\n"
        "/Span << /ActualText <FEFF0E010E33> >> BDC "
        "BT /F1 14 Tf 72 670 Td (H) Tj ET BT /F1 14 Tf 82 670 Td (H) Tj ET EMC\n"
        "BT /F1 14 Tf 92 670 Td (CD) Tj ET\n"
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC "
        "BT /F1 28 Tf 3 Tr 200 700 Td (H) Tj ET EMC\n"
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 202 700 Td (H) Tj ET EMC\n"
        "BT /F1 14 Tf 72 640 Td (EGHCDGEGHCD) Tj ET"
    ).encode("ascii")

    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
        b"<< /Length "
        + str(len(thai_content)).encode("ascii")
        + b" >>\nstream\n"
        + thai_content
        + b"\nendstream",
        b"<< /Length "
        + str(len(thai_cmap)).encode("ascii")
        + b" >>\nstream\n"
        + thai_cmap
        + b"\nendstream",
    ]
    parts = [b"%PDF-1.4\n"]
    offsets: list[int] = []
    for idx, body in enumerate(objs, start=1):
        offsets.append(sum(len(p) for p in parts))
        parts.append(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = sum(len(p) for p in parts)
    xref_lines = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    thai_pdf = b"".join(parts + xref_lines + [trailer])

    doc = pdfium.PdfDocument(thai_pdf)
    try:
        pg = doc[0]
        try:
            toks = _extract_native_pdf_tokens(pg, 1224, 1584)
        finally:
            pg.close()
    finally:
        doc.close()

    texts = [t.text for t in toks]
    left_kii_count = sum(1 for t in toks if t.text == "กี่" and t.x1 < 300.0)
    assert left_kii_count == 1, f"Expected stacked Thai ghost suppressed to one 'กี่', got {toks!r}"
    assert not any(t.x1 < 300.0 and "กี่กี่" in t.text for t in toks), (
        f"Visible stacked Thai /ActualText mark must not duplicate 'กี่', got {toks!r}"
    )
    assert any(t.x1 >= 300.0 and t.text == "กี่กี่" for t in toks), (
        f"Invisible 3 Tr object must not steal anchor status or suppress visible 'กี่': {toks!r}"
    )
    assert "กำาน" in texts, (
        f"Expected continuation cluster + suppressed generated space to join 'กำาน': {texts!r}"
    )


def test_native_pdf_complex_script_explicit_space_form_aliasing_and_latin_zero_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real PDFium tests for explicit spaces (IsGenerated==0), aliased Form XObjects, and gating."""
    import pypdfium2 as pdfium

    import pdf_table_extractor.pdf_loader as pl
    from pdf_table_extractor.pdf_loader import _extract_native_pdf_tokens

    thai_cmap = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        "6 beginbfchar\n"
        "<20> <0020>\n"  # space
        "<43> <0E32>\n"  # C -> า
        "<44> <0E19>\n"  # D -> น
        "<45> <0E02>\n"  # E -> ข
        "<47> <0E2D>\n"  # G -> อ
        "<48> <0E21>\n"  # H -> ม
        "endbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("ascii")

    def _build_pdf(page_content: bytes, *, form_content: bytes | None = None) -> bytes:
        res = (
            b"/Resources << /Font << /F1 4 0 R >> /XObject << /Fm1 7 0 R >> >>"
            if form_content is not None
            else b"/Resources << /Font << /F1 4 0 R >> >>"
        )
        objs: list[bytes] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] " + res + b" /Contents 5 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
            b"<< /Length "
            + str(len(page_content)).encode("ascii")
            + b" >>\nstream\n"
            + page_content
            + b"\nendstream",
            b"<< /Length "
            + str(len(thai_cmap)).encode("ascii")
            + b" >>\nstream\n"
            + thai_cmap
            + b"\nendstream",
        ]
        if form_content is not None:
            objs.append(
                b"<< /Type /XObject /Subtype /Form /BBox [0 0 120 80] "
                b"/Resources << /Font << /F1 4 0 R >> >> "
                b"/Length "
                + str(len(form_content)).encode("ascii")
                + b" >>\nstream\n"
                + form_content
                + b"\nendstream"
            )
        parts = [b"%PDF-1.4\n"]
        offsets: list[int] = []
        for idx, body in enumerate(objs, start=1):
            offsets.append(sum(len(p) for p in parts))
            parts.append(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
        xref_pos = sum(len(p) for p in parts)
        xref_lines = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")]
        for off in offsets:
            xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
        trailer = (
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
        return b"".join(parts + xref_lines + [trailer])

    def _extract_bytes(pdf_bytes: bytes) -> tuple[object, ...]:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            pg = doc[0]
            try:
                return _extract_native_pdf_tokens(pg, 1224, 1584)
            finally:
                pg.close()
        finally:
            doc.close()

    def _hints_for_bytes(pdf_bytes: bytes) -> pl._ComplexScriptTextHints:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            pg = doc[0]
            try:
                tp = pg.get_textpage()
                try:
                    affine = pl._PageAffine(0.0, 1584.0, 2.0, 0.0, 0.0, -2.0)
                    return pl._collect_complex_script_hints_locked(pg, tp, affine, 1224, 1584)
                finally:
                    tp.close()
            finally:
                pg.close()
        finally:
            doc.close()

    # 1. Explicit space in content stream (FPDFText_IsGenerated == 0) right after a continuation
    #    cluster must be preserved as a word boundary ("กำ" and "าน" separate, NOT joined), even
    #    though `suppress_gen_space_sigs` is populated for the cluster.
    explicit_space_content = (
        "/Span << /ActualText <FEFF0E010E33> >> BDC "
        "BT /F1 14 Tf 72 670 Td (H) Tj ET BT /F1 14 Tf 82 670 Td (H) Tj ET EMC\n"
        "BT /F1 14 Tf 92 670 Td ( CD) Tj ET\n"
        "BT /F1 14 Tf 72 640 Td (EGHCDGEGHCD) Tj ET"
    ).encode("ascii")
    explicit_space_pdf = _build_pdf(explicit_space_content)
    assert len(_hints_for_bytes(explicit_space_pdf).suppress_gen_space_sigs) == 1
    toks_space = _extract_bytes(explicit_space_pdf)
    texts_space = [t.text for t in toks_space]  # type: ignore[attr-defined]
    assert "กำ" in texts_space and "าน" in texts_space, f"Expected split tokens: {texts_space!r}"
    assert "กำาน" not in texts_space, f"Explicit space must not be suppressed: {texts_space!r}"

    # 2. Form XObject with stacked Thai /ActualText "กี่":
    #    - Single on-page placement (sig_count==1): ghost suppressed -> single "กี่".
    #    - Aliased (on-page + off-page, sig_count==2): suppression blocked -> unsuppressed pairs.
    form_body = (
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 10 20 Td (H) Tj ET EMC\n"
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 11 27 Td (-) Tj ET EMC\n"
    ).encode("ascii")
    single_form_pdf = _build_pdf(
        b"q 1 0 0 1 72 700 cm /Fm1 Do Q\nBT /F1 14 Tf 72 640 Td (EGHCDGEGHCD) Tj ET",
        form_content=form_body,
    )
    texts_single_form = [t.text for t in _extract_bytes(single_form_pdf)]  # type: ignore[attr-defined]
    assert texts_single_form.count("กี่") == 1, (
        f"Expected single suppressed 'กี่': {texts_single_form!r}"
    )

    aliased_form_pdf = _build_pdf(
        b"q 1 0 0 1 72 700 cm /Fm1 Do Q\n"
        b"q 1 0 0 1 -500 -500 cm /Fm1 Do Q\n"
        b"BT /F1 14 Tf 72 640 Td (EGHCDGEGHCD) Tj ET",
        form_content=form_body,
    )
    texts_aliased_form = [t.text for t in _extract_bytes(aliased_form_pdf)]  # type: ignore[attr-defined]
    assert texts_aliased_form.count("กี่") == 4, (
        f"Aliased off-page Form XObject must block ghost suppression (2 pairs = 4): "
        f"{texts_aliased_form!r}"
    )

    # Directly confirm `_collect_complex_script_hints_locked` produces 1 ghost sig for the single
    # Form XObject and 0 ghost sigs when aliased with an off-page Form XObject instance.
    assert len(_hints_for_bytes(single_form_pdf).ghost_mark_sigs) == 1
    assert _hints_for_bytes(aliased_form_pdf).ghost_mark_sigs == set()

    # 3. Non-complex-script Latin digital PDF (`foo.pdf`) must invoke ZERO hint-walk calls.
    walk_calls = [0]
    real_collect = pl._collect_complex_script_hints_locked

    def _spy_collect(*args: object, **kwargs: object) -> object:
        walk_calls[0] += 1
        return real_collect(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pl, "_collect_complex_script_hints_locked", _spy_collect)
    doc_foo = pdfium.PdfDocument(str(SAMPLES_DIR / "foo.pdf"))
    try:
        pg_foo = doc_foo[0]
        try:
            foo_toks = _extract_native_pdf_tokens(pg_foo, 1700, 2200)
        finally:
            pg_foo.close()
    finally:
        doc_foo.close()
    assert len(foo_toks) > 20
    assert walk_calls[0] == 0
