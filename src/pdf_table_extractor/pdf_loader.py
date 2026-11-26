"""Unified document loader for PDFs, single/multiple images, and image folders."""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from pdf_table_extractor.models import OcrToken, PageImage, PdfMode
from pdf_table_extractor.preprocess import clean_cell_text

MIN_EMBEDDED_IMAGE_PX = 64
MIN_EMBEDDED_PAGE_COVERAGE = 0.08  # Ignore tiny logos/icons (< 8% of page area) on vector pages.

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
)

SingleInput = str | Path | bytes | bytearray | Image.Image
InputSource = SingleInput | Sequence[SingleInput]

_NAT_SORT_RE = re.compile(r"(\d+)")


def _natural_sort_key(path: Path) -> list[int | str]:
    """Natural sort key so `page_2.png` comes before `page_10.png`."""
    parts = _NAT_SORT_RE.split(path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def is_image_file(path: Path) -> bool:
    """Return True if `path` has a supported raster image file extension."""
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def list_images_in_dir(directory: Path) -> list[Path]:
    """List supported raster image files in `directory` in natural filename order."""
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and is_image_file(p)),
        key=_natural_sort_key,
    )


def _is_pdf_bytes(data: bytes | bytearray) -> bool:
    return b"%PDF-" in bytes(data[:1024])


def _file_is_pdf(path: Path) -> bool:
    """Detect PDFs by extension or `%PDF-` magic header bytes (handles extensionless paths)."""
    if path.suffix.lower() == ".pdf":
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(1024)
        return _is_pdf_bytes(head)
    except OSError:
        return False


def _to_opaque_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image to opaque RGB, compositing transparency onto white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


def _count_image_frames(source: Path | bytes | bytearray | Image.Image) -> int:
    """Count frames in an image source cheaply without decoding all pixel buffers."""
    if isinstance(source, Image.Image):
        return 1
    try:
        cm = (
            Image.open(io.BytesIO(bytes(source)))
            if isinstance(source, (bytes, bytearray))
            else Image.open(source)
        )
    except (UnidentifiedImageError, OSError) as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(f"Unsupported or unreadable image input: {label}") from exc

    with cm as im:
        return max(1, int(getattr(im, "n_frames", 1)))


def _open_image_frames(
    source: Path | bytes | bytearray | Image.Image,
    *,
    frame_indices: set[int] | None = None,
) -> list[tuple[int, Image.Image]]:
    """Load opaque RGB frame(s) from an image path, raw bytes, or PIL Image (handles EXIF & TIFF).

    When `frame_indices` (0-based) is provided, only matching frames are decoded into memory.
    Returns `(zero_based_frame_index, rgb_image)` pairs.
    """
    if isinstance(source, Image.Image):
        if frame_indices is not None and 0 not in frame_indices:
            return []
        return [(0, _to_opaque_rgb(ImageOps.exif_transpose(source)).copy())]

    try:
        cm = (
            Image.open(io.BytesIO(bytes(source)))
            if isinstance(source, (bytes, bytearray))
            else Image.open(source)
        )
    except (UnidentifiedImageError, OSError) as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(f"Unsupported or unreadable image input: {label}") from exc

    frames: list[tuple[int, Image.Image]] = []
    with cm as im:
        n_frames = max(1, int(getattr(im, "n_frames", 1)))
        if frame_indices is not None and n_frames > 1:
            for idx in sorted(i for i in frame_indices if 0 <= i < n_frames):
                im.seek(idx)
                rgb = _to_opaque_rgb(ImageOps.exif_transpose(im)).copy()
                frames.append((idx, rgb))
        else:
            for idx, frame in enumerate(ImageSequence.Iterator(im)):
                if frame_indices is not None and idx not in frame_indices:
                    continue
                # Copy pixels before closing the underlying file handle.
                rgb = _to_opaque_rgb(ImageOps.exif_transpose(frame)).copy()
                frames.append((idx, rgb))
    return frames


def _empty_selection_warning(pages_spec: str | None, total_pages: int) -> list[str]:
    if pages_spec and pages_spec.strip() and total_pages > 0:
        return [
            f"Page selection {pages_spec!r} matched 0 pages (document has {total_pages} page(s))."
        ]
    return []


def parse_page_ranges(pages_spec: str | None, total_pages: int) -> list[int]:
    """Parse a 1-indexed page selection like '1-3,5,8-10' into sorted page numbers."""
    if total_pages <= 0:
        return []
    if not pages_spec or not pages_spec.strip():
        return list(range(1, total_pages + 1))

    selected: set[int] = set()
    for raw_part in pages_spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", maxsplit=1)
            try:
                start = int(bounds[0].strip()) if bounds[0].strip() else 1
                end = int(bounds[1].strip()) if bounds[1].strip() else total_pages
            except ValueError as exc:
                raise ValueError(f"Invalid page range {part!r} in {pages_spec!r}") from exc
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range {part!r}: start must be >= 1 and <= end")
            for page_num in range(start, min(end, total_pages) + 1):
                selected.add(page_num)
        else:
            try:
                page_num = int(part)
            except ValueError as exc:
                raise ValueError(f"Invalid page number {part!r} in {pages_spec!r}") from exc
            if page_num < 1:
                raise ValueError(f"Page numbers must be >= 1, got {page_num}")
            if page_num <= total_pages:
                selected.add(page_num)

    return sorted(selected)


def _extract_native_pdf_tokens(
    page: pdfium.PdfPage,
    img_w: int,
    img_h: int,
) -> tuple[OcrToken, ...]:
    """Extract word-level text tokens with pixel bounding boxes from a PDF's native text layer.

    Uses PDFium's font-metric `loose=True` character boxes mapped through `FPDF_PageToDevice`
    so rotated pages, non-zero CropBoxes, underscores, and tight kerning align pixel-for-pixel
    with the rendered bitmap. Returns an empty tuple for scanned/image-only pages or pages
    whose font ToUnicode CMap produces garbled replacement/private-use glyphs.
    """
    textpage = None
    try:
        textpage = page.get_textpage()
        n_chars = int(textpage.count_chars())
        if n_chars < 3:
            return ()

        # Read each character directly by its PDFium char index via FPDFText_GetUnicode so
        # indices stay strictly 1-to-1 with textpage.get_charbox(idx, loose=True) (unlike
        # get_text_range(), whose string length can diverge from count_chars()).
        indexed_chars: list[tuple[int, str]] = []
        raw_idx = 0
        while raw_idx < n_chars:
            cp = int(pdfium_c.FPDFText_GetUnicode(textpage, raw_idx))
            if cp == 0 or cp > 0x10FFFF:
                indexed_chars.append((raw_idx, "\x00"))
                raw_idx += 1
                continue
            if 0xD800 <= cp <= 0xDBFF and raw_idx + 1 < n_chars:
                cp2 = int(pdfium_c.FPDFText_GetUnicode(textpage, raw_idx + 1))
                if 0xDC00 <= cp2 <= 0xDFFF:
                    combined = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00)
                    indexed_chars.append((raw_idx, chr(combined)))
                    raw_idx += 2
                    continue
            if 0xD800 <= cp <= 0xDFFF:
                raw_idx += 1
                continue
            indexed_chars.append((raw_idx, chr(cp)))
            raw_idx += 1

        non_ws = [ch for _, ch in indexed_chars if not ch.isspace() and ch != "\x00"]
        if len(non_ws) < 3:
            return ()

        # Reject broken/garbled ToUnicode font maps so `text_source="auto"` falls back to OCR.
        garbled = sum(1 for ch in non_ws if ch == "\ufffd" or 0xE000 <= ord(ch) <= 0xF8FF)
        if (garbled / len(non_ws)) > 0.15:
            return ()

        c_x = pdfium_c.c_int()
        c_y = pdfium_c.c_int()

        def _to_device(px: float, py: float) -> tuple[float, float]:
            pdfium_c.FPDF_PageToDevice(
                page,
                0,
                0,
                img_w,
                img_h,
                0,
                px,
                py,
                pdfium_c.byref(c_x),
                pdfium_c.byref(c_y),
            )
            return float(c_x.value), float(c_y.value)

        words: list[OcrToken] = []
        cur_chars: list[str] = []
        cur_box: list[float] | None = None
        cur_dir = 0  # 0 = undecided, +1 = LTR, -1 = RTL

        def _flush() -> None:
            nonlocal cur_chars, cur_box, cur_dir
            if cur_chars and cur_box is not None:
                txt = clean_cell_text("".join(cur_chars))
                if (
                    txt
                    and cur_box[2] > 0
                    and cur_box[3] > 0
                    and cur_box[0] < img_w
                    and cur_box[1] < img_h
                ):
                    words.append(
                        OcrToken(
                            text=txt,
                            x1=max(0.0, cur_box[0]),
                            y1=max(0.0, cur_box[1]),
                            x2=min(float(img_w), cur_box[2]),
                            y2=min(float(img_h), cur_box[3]),
                            confidence=1.0,
                        )
                    )
            cur_chars = []
            cur_box = None
            cur_dir = 0

        for idx, ch in indexed_chars:
            if ch.isspace() or ch in ("\r", "\n", "\x00"):
                _flush()
                continue
            try:
                left, bottom, right, top = textpage.get_charbox(idx, loose=True)
            except Exception:
                continue
            if right <= left and top <= bottom:
                continue

            dx1, dy1 = _to_device(left, top)
            dx2, dy2 = _to_device(right, bottom)
            x1, x2 = (dx1, dx2) if dx1 <= dx2 else (dx2, dx1)
            y1, y2 = (dy1, dy2) if dy1 <= dy2 else (dy2, dy1)
            ch_h = max(2.0, y2 - y1)

            if cur_box is not None:
                prev_h = max(2.0, cur_box[3] - cur_box[1])
                max_h = max(prev_h, ch_h)
                same_line = abs(0.5 * (y1 + y2) - 0.5 * (cur_box[1] + cur_box[3])) <= 0.5 * max_h
                is_combining = unicodedata.category(ch).startswith("M")
                if not same_line:
                    _flush()
                elif is_combining and (
                    x1 >= cur_box[0] - 0.35 * max_h and x2 <= cur_box[2] + 0.35 * max_h
                ):
                    pass
                else:
                    ltr_gap = x1 - cur_box[2]
                    rtl_gap = cur_box[0] - x2
                    if cur_dir == 1:
                        if ltr_gap > 0.35 * max_h or ltr_gap < -0.5 * max_h:
                            _flush()
                    elif cur_dir == -1:
                        if (
                            rtl_gap > 0.35 * max_h
                            or rtl_gap < -0.25 * max_h
                            or x2 > cur_box[2] + 0.25 * max_h
                        ):
                            _flush()
                    else:
                        ltr_ok = (
                            -0.5 * max_h <= ltr_gap <= 0.35 * max_h
                            and x1 >= cur_box[0] - 0.15 * max_h
                            and x2 >= cur_box[2] - 0.15 * max_h
                        )
                        rtl_ok = (
                            -0.25 * max_h <= rtl_gap <= 0.35 * max_h
                            and x1 <= cur_box[0] + 0.15 * max_h
                            and x2 <= cur_box[2] + 0.15 * max_h
                        )
                        if ltr_ok and rtl_ok:
                            cur_dir = 1 if abs(ltr_gap) <= abs(rtl_gap) else -1
                        elif ltr_ok:
                            cur_dir = 1
                        elif rtl_ok:
                            cur_dir = -1
                        else:
                            _flush()

            if cur_box is None:
                cur_chars = [ch]
                cur_box = [x1, y1, x2, y2]
                cur_dir = 0
            else:
                cur_chars.append(ch)
                cur_box[0] = min(cur_box[0], x1)
                cur_box[1] = min(cur_box[1], y1)
                cur_box[2] = max(cur_box[2], x2)
                cur_box[3] = max(cur_box[3], y2)

        _flush()
        return tuple(words)
    except Exception:
        return ()
    finally:
        if textpage is not None:
            textpage.close()


def _page_has_large_raster_image(page: pdfium.PdfPage) -> bool:
    """Return True if `page` contains an embedded raster image covering >= 8% of page area.

    Uses PDFium page-object bounding boxes only (no bitmap decoding), so pure vector digital
    PDFs pay negligible overhead while stamped/hybrid scanned PDFs are detected for deskewing.
    """
    try:
        page_w, page_h = page.get_size()
        page_area = max(1.0, float(page_w) * float(page_h))
        for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
            try:
                left, bottom, right, top = obj.get_bounds()
                obj_area = max(0.0, float(right - left)) * max(0.0, float(top - bottom))
                if (obj_area / page_area) >= MIN_EMBEDDED_PAGE_COVERAGE:
                    return True
            except Exception:
                continue
    except Exception:
        return False
    return False


def _render_page(
    page: pdfium.PdfPage,
    page_number: int,
    dpi: int,
    *,
    extract_native_text: bool = True,
) -> PageImage:
    scale = max(72, dpi) / 72.0
    bitmap = page.render(scale=scale)
    try:
        pil_image = _to_opaque_rgb(bitmap.to_pil()).copy()
    finally:
        bitmap.close()

    native_tokens: tuple[OcrToken, ...] = ()
    if extract_native_text:
        native_tokens = _extract_native_pdf_tokens(page, pil_image.width, pil_image.height)
    has_raster_scan = _page_has_large_raster_image(page)

    return PageImage(
        page_number=page_number,
        image_index=0,
        image=pil_image,
        width=pil_image.width,
        height=pil_image.height,
        source_mode="render",
        native_tokens=native_tokens if native_tokens else None,
        has_native_text=bool(native_tokens),
        has_raster_scan=has_raster_scan,
    )


def _extract_embedded_images(page: pdfium.PdfPage, page_number: int) -> list[PageImage]:
    """Extract substantial embedded raster images from a PDF page via PDFium page objects."""
    extracted: list[PageImage] = []
    small_fallback: list[PageImage] = []
    img_idx = 0

    page_w, page_h = page.get_size()
    page_area = max(1.0, float(page_w) * float(page_h))

    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        bitmap = None
        try:
            try:
                bitmap = obj.get_bitmap(render=True, scale_to_original=True)
            except Exception:
                bitmap = obj.get_bitmap(render=False)
            # Copy pixels into an independent PIL buffer before releasing the PDFium bitmap.
            pil_image = _to_opaque_rgb(bitmap.to_pil()).copy()
        except Exception:
            continue
        finally:
            if bitmap is not None:
                # Safe to close because pixels were copied out into `pil_image`.
                if hasattr(bitmap, "warn_on_close"):
                    bitmap.warn_on_close = False
                bitmap.close()

        coverage = 1.0
        try:
            left, bottom, right, top = obj.get_bounds()
            obj_area = max(0.0, float(right - left)) * max(0.0, float(top - bottom))
            coverage = obj_area / page_area
        except Exception:
            coverage = 1.0

        item = PageImage(
            page_number=page_number,
            image_index=img_idx,
            image=pil_image,
            width=pil_image.width,
            height=pil_image.height,
            source_mode="embedded",
        )
        img_idx += 1
        if (
            pil_image.width >= MIN_EMBEDDED_IMAGE_PX
            and pil_image.height >= MIN_EMBEDDED_IMAGE_PX
            and coverage >= MIN_EMBEDDED_PAGE_COVERAGE
        ):
            extracted.append(item)
        else:
            small_fallback.append(item)

    if extracted:
        return extracted

    # Only fall back to tiny embedded images if the page has no vector text layer
    # (avoids mistaking a company logo on a native vector PDF for the entire page).
    if small_fallback:
        text_chars = 0
        textpage = None
        try:
            textpage = page.get_textpage()
            text_chars = len(textpage.get_text_bounded().strip())
        except Exception:
            text_chars = 0
        finally:
            if textpage is not None:
                textpage.close()
        if text_chars == 0:
            return small_fallback
    return []


def load_pdf_pages(
    pdf_source: str | Path | bytes | bytearray,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
) -> tuple[list[PageImage], int, list[str]]:
    """Load raster images from a PDF file path or raw in-memory PDF bytes.

    Returns:
        Tuple of (page_images, total_pages_in_pdf, warnings).
    """
    if isinstance(pdf_source, (bytes, bytearray)):
        doc = pdfium.PdfDocument(bytes(pdf_source))
    else:
        path = Path(pdf_source)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        doc = pdfium.PdfDocument(str(path))

    warnings: list[str] = []
    images: list[PageImage] = []

    try:
        total_pages = len(doc)
        target_pages = parse_page_ranges(pages, total_pages)
        if not target_pages:
            warnings.extend(_empty_selection_warning(pages, total_pages))
        for page_num in target_pages:
            page = doc[page_num - 1]
            try:
                if mode == "render":
                    images.append(
                        _render_page(page, page_num, dpi, extract_native_text=extract_native_text)
                    )
                elif mode == "embedded":
                    embedded = _extract_embedded_images(page, page_num)
                    if embedded:
                        images.extend(embedded)
                    elif fallback_render:
                        warnings.append(
                            f"Page {page_num}: no embedded raster images found; "
                            "falling back to full-page rendering."
                        )
                        images.append(
                            _render_page(
                                page, page_num, dpi, extract_native_text=extract_native_text
                            )
                        )
                    else:
                        warnings.append(f"Page {page_num}: no embedded raster images found.")
                else:
                    raise ValueError(f"Unsupported pdf_mode: {mode!r}")
            finally:
                page.close()
    finally:
        doc.close()

    return images, total_pages, warnings


def _load_image_source_pages(
    source: Path | bytes | bytearray | Image.Image,
    *,
    pages: str | None = None,
) -> tuple[list[PageImage], int, list[str]]:
    """Load only the requested `--pages` frames from an image path, bytes, or PIL Image."""
    total = _count_image_frames(source)
    selected = parse_page_ranges(pages, total)
    warnings = _empty_selection_warning(pages, total) if not selected else []
    if not selected:
        return [], total, warnings

    selected_zero = {p - 1 for p in selected}
    loaded = _open_image_frames(source, frame_indices=selected_zero)
    page_images = [
        PageImage(
            page_number=idx + 1,
            image_index=0,
            image=img,
            width=img.width,
            height=img.height,
            source_mode="image",
        )
        for idx, img in loaded
    ]
    return page_images, total, warnings


def _count_input_pages(item: SingleInput) -> int:
    """Count logical pages in a single input item cheaply without full raster decoding."""
    if isinstance(item, Image.Image):
        return 1
    if isinstance(item, (bytes, bytearray)):
        if _is_pdf_bytes(item):
            doc = pdfium.PdfDocument(bytes(item))
            try:
                return len(doc)
            finally:
                doc.close()
        return _count_image_frames(item)
    if isinstance(item, (str, Path)):
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")
        if path.is_dir():
            img_files = list_images_in_dir(path)
            if not img_files:
                exts = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
                raise ValueError(f"No supported image files ({exts}) found in directory: {path}")
            return sum(_count_image_frames(p) for p in img_files)
        if _file_is_pdf(path):
            doc = pdfium.PdfDocument(str(path))
            try:
                return len(doc)
            finally:
                doc.close()
        return _count_image_frames(path)
    raise TypeError(
        f"Unsupported input type {type(item).__name__!r}. Expected a PDF/image path, "
        "folder of images, PIL.Image, bytes, or sequence of inputs."
    )


def load_input_pages(
    source: InputSource,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
) -> tuple[list[PageImage], int, list[str], Path]:
    """Load pages uniformly from a PDF, image, folder of images, or sequence of inputs.

    Supported inputs:
    - PDF file path (`str | Path`) or raw PDF `bytes`
    - Single image file (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`),
      raw image `bytes`, or `PIL.Image.Image` (including multi-frame TIFFs)
    - Directory path containing images (loaded in natural filename order as pages 1..N)
    - Sequence/list of image paths, `PIL.Image.Image` objects, raw bytes, PDFs, or folders
      (merged sequentially as pages 1..N of one logical document)

    Returns:
        Tuple of `(page_images, total_pages, warnings, source_label_path)`.
    """
    # 1. Single PIL Image object
    if isinstance(source, Image.Image):
        page_images, total, warnings = _load_image_source_pages(source, pages=pages)
        return page_images, total, warnings, Path("image.png")

    # 2. Raw in-memory PDF bytes OR image bytes
    if isinstance(source, (bytes, bytearray)):
        if _is_pdf_bytes(source):
            page_images, total, warnings = load_pdf_pages(
                source,
                mode=mode,
                dpi=dpi,
                pages=pages,
                fallback_render=fallback_render,
                extract_native_text=extract_native_text,
            )
            return page_images, total, warnings, Path("memory.pdf")
        page_images, total, warnings = _load_image_source_pages(source, pages=pages)
        return page_images, total, warnings, Path("memory_image.png")

    # 3. Single filesystem path (PDF file, image file, or directory of images)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")

        if path.is_dir():
            img_files = list_images_in_dir(path)
            if not img_files:
                exts = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
                raise ValueError(f"No supported image files ({exts}) found in directory: {path}")
            # Count frames lazily first so `--pages` only decodes the requested files/frames!
            file_counts = [(img_path, _count_image_frames(img_path)) for img_path in img_files]
            total = sum(cnt for _, cnt in file_counts)
            selected = parse_page_ranges(pages, total)
            warnings = _empty_selection_warning(pages, total) if not selected else []
            selected_set = set(selected)
            page_images = []
            cursor = 1
            for img_path, cnt in file_counts:
                wanted_frames = {
                    local_idx for local_idx in range(cnt) if (cursor + local_idx) in selected_set
                }
                if wanted_frames:
                    for local_idx, rgb in _open_image_frames(img_path, frame_indices=wanted_frames):
                        page_images.append(
                            PageImage(
                                page_number=cursor + local_idx,
                                image_index=0,
                                image=rgb,
                                width=rgb.width,
                                height=rgb.height,
                                source_mode="image",
                            )
                        )
                cursor += cnt
            resolved_dir = path.resolve() if not path.stem else path
            return page_images, total, warnings, resolved_dir

        if _file_is_pdf(path):
            page_images, total, warnings = load_pdf_pages(
                path,
                mode=mode,
                dpi=dpi,
                pages=pages,
                fallback_render=fallback_render,
                extract_native_text=extract_native_text,
            )
            return page_images, total, warnings, path

        page_images, total, warnings = _load_image_source_pages(path, pages=pages)
        return page_images, total, warnings, path

    # 4. Sequence of inputs (e.g. list of image paths, PIL images, or bytes -> 1 multi-page doc)
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
        if len(source) == 0:
            raise ValueError("Input sequence cannot be empty.")

        item_counts = [_count_input_pages(item) for item in source]
        total_pages = sum(item_counts)
        selected = parse_page_ranges(pages, total_pages)
        all_warnings = _empty_selection_warning(pages, total_pages) if not selected else []
        selected_set = set(selected)

        first_path_label: Path | None = None
        for item in source:
            if isinstance(item, (str, Path)):
                p = Path(item)
                first_path_label = p.resolve() if (p.is_dir() and not p.stem) else p
                break

        all_pages: list[PageImage] = []
        cursor = 1
        for item, item_total in zip(source, item_counts, strict=True):
            wanted_local = [
                local_p
                for local_p in range(1, item_total + 1)
                if (cursor + local_p - 1) in selected_set
            ]
            if wanted_local:
                sub_spec = (
                    None
                    if len(wanted_local) == item_total
                    else ",".join(str(p) for p in wanted_local)
                )
                sub_pages, _, sub_warnings, _ = load_input_pages(
                    item,
                    mode=mode,
                    dpi=dpi,
                    pages=sub_spec,
                    fallback_render=fallback_render,
                    extract_native_text=extract_native_text,
                )
                all_warnings.extend(sub_warnings)
                for sp in sub_pages:
                    global_page = cursor + sp.page_number - 1
                    all_pages.append(
                        PageImage(
                            page_number=global_page,
                            image_index=sp.image_index,
                            image=sp.image,
                            width=sp.width,
                            height=sp.height,
                            source_mode=sp.source_mode,
                            skew_angle=sp.skew_angle,
                            native_tokens=sp.native_tokens,
                            has_native_text=sp.has_native_text,
                            has_raster_scan=sp.has_raster_scan,
                        )
                    )
            cursor += item_total

        source_label = first_path_label if first_path_label is not None else Path("images_batch")
        return all_pages, total_pages, all_warnings, source_label

    raise TypeError(
        f"Unsupported input type {type(source).__name__!r}. Expected a PDF/image path, "
        "folder of images, PIL.Image, bytes, or sequence of inputs."
    )
