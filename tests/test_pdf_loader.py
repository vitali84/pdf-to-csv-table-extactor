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
    assert _extract_native_pdf_tokens(garbled_page, 1000, 1000) == ()  # type: ignore[arg-type]

    # 4. P1 #3: Char indices align 1-to-1 via FPDFText_GetUnicode even when get_text_range differs
    #    (and null/control chars at index 0 do not shift subsequent charboxes!).
    shifted_chars = "\x00A B C"
    shifted_boxes = {
        1: (10.0, 20.0, 22.0, 36.0),
        3: (50.0, 20.0, 62.0, 36.0),
        5: (90.0, 20.0, 102.0, 36.0),
    }
    shifted_page = SimpleNamespace(get_textpage=lambda: _MockTextPage(shifted_chars, shifted_boxes))
    shifted_toks = _extract_native_pdf_tokens(shifted_page, 500, 500)  # type: ignore[arg-type]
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
    rtl_toks = _extract_native_pdf_tokens(rtl_page, 500, 500)  # type: ignore[arg-type]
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
