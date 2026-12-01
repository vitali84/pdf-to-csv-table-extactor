"""Unified document loader for PDFs, single/multiple images, and image folders."""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from pdf_table_extractor.models import OcrToken, PageImage, PdfMode
from pdf_table_extractor.preprocess import clean_cell_text

MIN_EMBEDDED_IMAGE_PX = 64
MIN_EMBEDDED_PAGE_COVERAGE = 0.08  # Ignore tiny logos/icons (< 8% of page area) on vector pages.
DEFAULT_MAX_PAGE_PIXELS = 85_000_000

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
)

_IMAGE_MAGIC_PREFIXES: tuple[bytes, ...] = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"II*\x00",
    b"MM\x00*",
    b"BM",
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


def _looks_like_image_bytes(head: bytes) -> bool:
    if head.startswith(_IMAGE_MAGIC_PREFIXES):
        return True
    return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP"


def _file_is_pdf(path: Path) -> bool:
    """Detect PDFs by magic header bytes (falling back to `.pdf` suffix only if non-image)."""
    try:
        with path.open("rb") as fh:
            head = fh.read(1024)
        if _is_pdf_bytes(head):
            return True
        if _looks_like_image_bytes(head):
            return False
    except OSError:
        pass
    return path.suffix.lower() == ".pdf"


def _open_pdf_document(pdf_source: str | Path | bytes | bytearray) -> pdfium.PdfDocument:
    """Open a PDF document via PDFium, raising clean ValueError on corrupt/encrypted files."""
    try:
        if isinstance(pdf_source, (bytes, bytearray)):
            return pdfium.PdfDocument(bytes(pdf_source))
        path = Path(pdf_source)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        return pdfium.PdfDocument(str(path))
    except FileNotFoundError:
        raise
    except pdfium.PdfiumError as exc:
        raise ValueError(f"Could not open PDF document: {exc}") from exc


def _check_pixel_budget(
    width: int,
    height: int,
    *,
    page_number: int,
    max_page_pixels: int | None,
    accumulated_pixels: int,
    max_total_pixels: int | None,
) -> int:
    """Validate per-page and cumulative rendered pixel budgets before allocating bitmaps."""
    pixels = max(0, int(width)) * max(0, int(height))
    if max_page_pixels is not None and pixels > max_page_pixels:
        raise ValueError(
            f"Page {page_number} dimensions ({width}×{height} = {pixels:,} px) exceed "
            f"max_page_pixels ({max_page_pixels:,} px)."
        )
    new_total = accumulated_pixels + pixels
    if max_total_pixels is not None and new_total > max_total_pixels:
        raise ValueError(
            f"Cumulative rendered pixel count ({new_total:,} px) exceeds "
            f"max_total_pixels ({max_total_pixels:,} px)."
        )
    return new_total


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
    except Image.DecompressionBombError as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(
            f"Image exceeds Pillow's decompression safety limit "
            f"(Image.MAX_IMAGE_PIXELS={Image.MAX_IMAGE_PIXELS}): {label}"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(f"Unsupported or unreadable image input: {label}") from exc

    with cm as im:
        return max(1, int(getattr(im, "n_frames", 1)))


def _open_image_frames(
    source: Path | bytes | bytearray | Image.Image,
    *,
    frame_indices: set[int] | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
) -> list[tuple[int, Image.Image]]:
    """Load opaque RGB frame(s) from an image path, raw bytes, or PIL Image (handles EXIF & TIFF).

    When `frame_indices` (0-based) is provided, only matching frames are decoded into memory.
    Returns `(zero_based_frame_index, rgb_image)` pairs.
    """
    if isinstance(source, Image.Image):
        if frame_indices is not None and 0 not in frame_indices:
            return []
        _check_pixel_budget(
            source.width,
            source.height,
            page_number=1,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
        )
        return [(0, _to_opaque_rgb(ImageOps.exif_transpose(source)).copy())]

    try:
        cm = (
            Image.open(io.BytesIO(bytes(source)))
            if isinstance(source, (bytes, bytearray))
            else Image.open(source)
        )
    except Image.DecompressionBombError as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(
            f"Image exceeds Pillow's decompression safety limit "
            f"(Image.MAX_IMAGE_PIXELS={Image.MAX_IMAGE_PIXELS}): {label}"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(f"Unsupported or unreadable image input: {label}") from exc

    frames: list[tuple[int, Image.Image]] = []
    acc_pixels = accumulated_pixels
    try:
        with cm as im:
            n_frames = max(1, int(getattr(im, "n_frames", 1)))
            if frame_indices is not None and n_frames > 1:
                for idx in sorted(i for i in frame_indices if 0 <= i < n_frames):
                    im.seek(idx)
                    acc_pixels = _check_pixel_budget(
                        im.width,
                        im.height,
                        page_number=idx + 1,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=acc_pixels,
                        max_total_pixels=max_total_pixels,
                    )
                    rgb = _to_opaque_rgb(ImageOps.exif_transpose(im)).copy()
                    frames.append((idx, rgb))
            else:
                for idx, frame in enumerate(ImageSequence.Iterator(im)):
                    if frame_indices is not None and idx not in frame_indices:
                        continue
                    acc_pixels = _check_pixel_budget(
                        frame.width,
                        frame.height,
                        page_number=idx + 1,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=acc_pixels,
                        max_total_pixels=max_total_pixels,
                    )
                    # Copy pixels before closing the underlying file handle.
                    rgb = _to_opaque_rgb(ImageOps.exif_transpose(frame)).copy()
                    frames.append((idx, rgb))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(f"Could not decode image input: {label} ({exc})") from exc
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
            raw_start = bounds[0].strip()
            raw_end = bounds[1].strip()
            if not raw_start and not raw_end:
                raise ValueError(f"Invalid page range {part!r} in {pages_spec!r}")
            try:
                start = int(raw_start) if raw_start else 1
                end = int(raw_end) if raw_end else total_pages
            except ValueError as exc:
                raise ValueError(f"Invalid page range {part!r} in {pages_spec!r}") from exc
            if start < 1:
                raise ValueError(f"Invalid page range {part!r}: start must be >= 1 and <= end")
            if not raw_end and start > total_pages:
                continue
            if end < start:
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
                txt = clean_cell_text("".join(cur_chars), strip_pipes=False)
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
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
) -> tuple[PageImage, int]:
    scale = max(72, min(600, dpi)) / 72.0
    page_w_pt, page_h_pt = page.get_size()
    est_w = max(1, round(float(page_w_pt) * scale))
    est_h = max(1, round(float(page_h_pt) * scale))
    new_total = _check_pixel_budget(
        est_w,
        est_h,
        page_number=page_number,
        max_page_pixels=max_page_pixels,
        accumulated_pixels=accumulated_pixels,
        max_total_pixels=max_total_pixels,
    )
    bitmap = page.render(scale=scale)
    try:
        pil_image = _to_opaque_rgb(bitmap.to_pil()).copy()
    finally:
        bitmap.close()

    native_tokens: tuple[OcrToken, ...] = ()
    if extract_native_text:
        native_tokens = _extract_native_pdf_tokens(page, pil_image.width, pil_image.height)
    has_raster_scan = _page_has_large_raster_image(page)

    return (
        PageImage(
            page_number=page_number,
            image_index=0,
            image=pil_image,
            width=pil_image.width,
            height=pil_image.height,
            source_mode="render",
            native_tokens=native_tokens if native_tokens else None,
            has_native_text=bool(native_tokens),
            has_raster_scan=has_raster_scan,
        ),
        new_total,
    )


def _extract_embedded_images(
    page: pdfium.PdfPage,
    page_number: int,
    *,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
) -> tuple[list[PageImage], int]:
    """Extract substantial embedded raster images from a PDF page via PDFium page objects."""
    extracted: list[PageImage] = []
    small_fallback: list[PageImage] = []
    img_idx = 0
    acc_pixels = accumulated_pixels

    page_w, page_h = page.get_size()
    page_area = max(1.0, float(page_w) * float(page_h))

    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
        # Preflight embedded XObject native pixel dimensions before allocating a bitmap.
        try:
            px_w, px_h = obj.get_px_size()
            if px_w > 0 and px_h > 0:
                acc_pixels = _check_pixel_budget(
                    int(px_w),
                    int(px_h),
                    page_number=page_number,
                    max_page_pixels=max_page_pixels,
                    accumulated_pixels=acc_pixels,
                    max_total_pixels=max_total_pixels,
                )
        except ValueError:
            raise
        except Exception:
            pass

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
        return extracted, acc_pixels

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
            return small_fallback, acc_pixels
    return [], acc_pixels


@dataclass
class OpenedInputPages:
    """Streaming page source yielding one `PageImage` at a time to bound peak bitmap RAM."""

    total_pages: int
    selected_count: int
    estimated_ocr_pages: int
    source_path: Path
    warnings: list[str]
    pages: Iterator[PageImage]
    on_close: Callable[[], None] | None = field(default=None, repr=False)

    def close(self) -> None:
        """Close the underlying page generator and release any open document handles."""
        on_close = self.on_close
        self.on_close = None
        try:
            close_fn = getattr(self.pages, "close", None)
            if callable(close_fn):
                close_fn()
        finally:
            if on_close is not None:
                on_close()

    def __enter__(self) -> OpenedInputPages:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _textpage_has_usable_native_text(textpage: Any) -> bool:
    """Return True if a PDF textpage has >= 3 non-whitespace chars and a non-garbled CMap."""
    n_chars = int(textpage.count_chars())
    if n_chars < 3:
        return False

    get_bounded = getattr(textpage, "get_text_bounded", None)
    if callable(get_bounded):
        text = str(get_bounded())
    else:
        chars: list[str] = []
        raw_idx = 0
        while raw_idx < n_chars:
            cp = int(pdfium_c.FPDFText_GetUnicode(textpage, raw_idx))
            if cp == 0 or cp > 0x10FFFF:
                chars.append("\x00")
                raw_idx += 1
                continue
            if 0xD800 <= cp <= 0xDBFF and raw_idx + 1 < n_chars:
                cp2 = int(pdfium_c.FPDFText_GetUnicode(textpage, raw_idx + 1))
                if 0xDC00 <= cp2 <= 0xDFFF:
                    combined = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00)
                    chars.append(chr(combined))
                    raw_idx += 2
                    continue
            if 0xD800 <= cp <= 0xDFFF:
                raw_idx += 1
                continue
            chars.append(chr(cp))
            raw_idx += 1
        text = "".join(chars)

    non_ws = [ch for ch in text if not ch.isspace() and ch != "\x00"]
    if len(non_ws) < 3:
        return False
    garbled = sum(1 for ch in non_ws if ch == "\ufffd" or 0xE000 <= ord(ch) <= 0xF8FF)
    return (garbled / len(non_ws)) <= 0.15


def _pdf_page_needs_ocr(doc: pdfium.PdfDocument, page_num: int) -> bool:
    """Return True if 1-indexed `page_num` in `doc` lacks usable native text or has a large scan."""
    page = doc[page_num - 1]
    try:
        textpage = page.get_textpage()
        try:
            has_usable_text = _textpage_has_usable_native_text(textpage)
        finally:
            textpage.close()
        return (not has_usable_text) or _page_has_large_raster_image(page)
    except Exception:
        return True
    finally:
        page.close()


def _estimate_pdf_ocr_pages(
    doc: pdfium.PdfDocument,
    target_pages: Sequence[int],
    *,
    extract_native_text: bool,
) -> int:
    """Cheaply estimate how many PDF pages will need OCR without rendering any bitmaps."""
    if not target_pages:
        return 0
    if not extract_native_text:
        return len(target_pages)

    return sum(1 for page_num in target_pages if _pdf_page_needs_ocr(doc, page_num))


def _open_pdf_pages(
    pdf_source: str | Path | bytes | bytearray,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
    max_pages: int | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
    skip_ocr_estimate: bool = False,
) -> tuple[Iterator[PageImage], int, int, int, list[str], Callable[[], None]]:
    """Open a PDF and stream one rendered/embedded `PageImage` at a time.

    Returns:
        Tuple `(page_iterator, total_pages, selected_count, est_ocr_pages, warnings, on_close)`.
    """
    if mode not in ("render", "embedded"):
        raise ValueError(f"Unsupported pdf_mode: {mode!r}")

    doc = _open_pdf_document(pdf_source)
    warnings: list[str] = []

    try:
        total_pages = len(doc)
        target_pages = parse_page_ranges(pages, total_pages)
        if max_pages is not None and len(target_pages) > max_pages:
            raise ValueError(
                f"Selected {len(target_pages)} page(s), exceeding max_pages ({max_pages})."
            )
        if not target_pages:
            warnings.extend(_empty_selection_warning(pages, total_pages))
        estimated_ocr_pages = (
            0
            if skip_ocr_estimate
            else _estimate_pdf_ocr_pages(
                doc,
                target_pages,
                extract_native_text=(extract_native_text and mode == "render"),
            )
        )
    except Exception:
        doc.close()
        raise

    doc_closed = False

    def _close_doc() -> None:
        nonlocal doc_closed
        if not doc_closed:
            doc_closed = True
            doc.close()

    def _iter_pages() -> Iterator[PageImage]:
        acc_pixels = accumulated_pixels
        try:
            for page_num in target_pages:
                page = doc[page_num - 1]
                try:
                    if mode == "render":
                        page_img, acc_pixels = _render_page(
                            page,
                            page_num,
                            dpi,
                            extract_native_text=extract_native_text,
                            max_page_pixels=max_page_pixels,
                            accumulated_pixels=acc_pixels,
                            max_total_pixels=max_total_pixels,
                        )
                        yield page_img
                    else:
                        embedded, acc_pixels = _extract_embedded_images(
                            page,
                            page_num,
                            max_page_pixels=max_page_pixels,
                            accumulated_pixels=acc_pixels,
                            max_total_pixels=max_total_pixels,
                        )
                        if embedded:
                            yield from embedded
                        elif fallback_render:
                            warnings.append(
                                f"Page {page_num}: no embedded raster images found; "
                                "falling back to full-page rendering."
                            )
                            page_img, acc_pixels = _render_page(
                                page,
                                page_num,
                                dpi,
                                extract_native_text=extract_native_text,
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=acc_pixels,
                                max_total_pixels=max_total_pixels,
                            )
                            yield page_img
                        else:
                            warnings.append(f"Page {page_num}: no embedded raster images found.")
                finally:
                    page.close()
        finally:
            _close_doc()

    return _iter_pages(), total_pages, len(target_pages), estimated_ocr_pages, warnings, _close_doc


def load_pdf_pages(
    pdf_source: str | Path | bytes | bytearray,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
    max_pages: int | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    max_total_pixels: int | None = None,
) -> tuple[list[PageImage], int, list[str]]:
    """Load raster images from a PDF file path or raw in-memory PDF bytes.

    Returns:
        Tuple of (page_images, total_pages_in_pdf, warnings).
    """
    page_iter, total_pages, _selected_count, _est_ocr, warnings, on_close = _open_pdf_pages(
        pdf_source,
        mode=mode,
        dpi=dpi,
        pages=pages,
        fallback_render=fallback_render,
        extract_native_text=extract_native_text,
        max_pages=max_pages,
        max_page_pixels=max_page_pixels,
        max_total_pixels=max_total_pixels,
    )
    try:
        return list(page_iter), total_pages, warnings
    finally:
        close_fn = getattr(page_iter, "close", None)
        if callable(close_fn):
            close_fn()
        on_close()


def _open_image_source_pages(
    source: Path | bytes | bytearray | Image.Image,
    *,
    pages: str | None = None,
    max_pages: int | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
) -> tuple[Iterator[PageImage], int, int, list[str], Callable[[], None] | None]:
    """Stream only the requested `--pages` frames from an image path, bytes, or PIL Image."""
    if isinstance(source, Image.Image):
        total = 1
        selected = parse_page_ranges(pages, total)
        if max_pages is not None and len(selected) > max_pages:
            raise ValueError(
                f"Selected {len(selected)} frame(s), exceeding max_pages ({max_pages})."
            )
        warnings = _empty_selection_warning(pages, total) if not selected else []

        def _iter_pil() -> Iterator[PageImage]:
            if not selected:
                return
            _check_pixel_budget(
                source.width,
                source.height,
                page_number=1,
                max_page_pixels=max_page_pixels,
                accumulated_pixels=accumulated_pixels,
                max_total_pixels=max_total_pixels,
            )
            rgb = _to_opaque_rgb(ImageOps.exif_transpose(source)).copy()
            yield PageImage(
                page_number=1,
                image_index=0,
                image=rgb,
                width=rgb.width,
                height=rgb.height,
                source_mode="image",
            )

        return _iter_pil(), total, len(selected), warnings, None

    try:
        cm = (
            Image.open(io.BytesIO(bytes(source)))
            if isinstance(source, (bytes, bytearray))
            else Image.open(source)
        )
    except Image.DecompressionBombError as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(
            f"Image exceeds Pillow's decompression safety limit "
            f"(Image.MAX_IMAGE_PIXELS={Image.MAX_IMAGE_PIXELS}): {label}"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
        raise ValueError(f"Unsupported or unreadable image input: {label}") from exc

    try:
        total = max(1, int(getattr(cm, "n_frames", 1)))
        selected = parse_page_ranges(pages, total)
        if max_pages is not None and len(selected) > max_pages:
            raise ValueError(
                f"Selected {len(selected)} frame(s), exceeding max_pages ({max_pages})."
            )
        warnings = _empty_selection_warning(pages, total) if not selected else []
    except Exception:
        cm.close()
        raise

    if not selected:
        cm.close()
        return iter(()), total, 0, warnings, None

    handle_closed = False

    def _close_handle() -> None:
        nonlocal handle_closed
        if not handle_closed:
            handle_closed = True
            cm.close()

    def _iter_frames() -> Iterator[PageImage]:
        acc_pixels = accumulated_pixels
        try:
            for page_num in selected:
                idx = page_num - 1
                try:
                    if total > 1:
                        cm.seek(idx)
                    acc_pixels = _check_pixel_budget(
                        cm.width,
                        cm.height,
                        page_number=page_num,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=acc_pixels,
                        max_total_pixels=max_total_pixels,
                    )
                    rgb = _to_opaque_rgb(ImageOps.exif_transpose(cm)).copy()
                except ValueError:
                    raise
                except (
                    UnidentifiedImageError,
                    Image.DecompressionBombError,
                    OSError,
                    SyntaxError,
                ) as exc:
                    label = "<bytes>" if isinstance(source, (bytes, bytearray)) else str(source)
                    raise ValueError(f"Could not decode image input: {label} ({exc})") from exc

                yield PageImage(
                    page_number=page_num,
                    image_index=0,
                    image=rgb,
                    width=rgb.width,
                    height=rgb.height,
                    source_mode="image",
                )
        finally:
            _close_handle()

    return _iter_frames(), total, len(selected), warnings, _close_handle


def _inspect_sequence_item(
    item: SingleInput,
    *,
    inspect_pdf_ocr: bool = False,
) -> tuple[int, bool, list[bool] | None]:
    """Count logical pages in a sequence item and optionally record per-page PDF OCR flags."""
    if isinstance(item, Image.Image):
        return 1, False, None
    if isinstance(item, (bytes, bytearray)):
        if _is_pdf_bytes(item):
            doc = _open_pdf_document(item)
            try:
                n = len(doc)
                ocr_flags = (
                    [_pdf_page_needs_ocr(doc, p) for p in range(1, n + 1)]
                    if inspect_pdf_ocr
                    else None
                )
                return n, True, ocr_flags
            finally:
                doc.close()
        return _count_image_frames(item), False, None
    if isinstance(item, (str, Path)):
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")
        if path.is_dir():
            img_files = list_images_in_dir(path)
            if not img_files:
                exts = ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS))
                raise ValueError(f"No supported image files ({exts}) found in directory: {path}")
            return sum(_count_image_frames(p) for p in img_files), False, None
        if _file_is_pdf(path):
            doc = _open_pdf_document(path)
            try:
                n = len(doc)
                ocr_flags = (
                    [_pdf_page_needs_ocr(doc, p) for p in range(1, n + 1)]
                    if inspect_pdf_ocr
                    else None
                )
                return n, True, ocr_flags
            finally:
                doc.close()
        return _count_image_frames(path), False, None
    raise TypeError(
        f"Unsupported input type {type(item).__name__!r}. Expected a PDF/image path, "
        "folder of images, PIL.Image, bytes, or sequence of inputs."
    )


def _open_input_pages(
    source: InputSource,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
    max_pages: int | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
    skip_pdf_ocr_estimate: bool = False,
) -> OpenedInputPages:
    # 1. Single PIL Image object
    if isinstance(source, Image.Image):
        page_iter, total, selected_count, warnings, on_close = _open_image_source_pages(
            source,
            pages=pages,
            max_pages=max_pages,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
        )
        return OpenedInputPages(
            total_pages=total,
            selected_count=selected_count,
            estimated_ocr_pages=selected_count,
            source_path=Path("image.png"),
            warnings=warnings,
            pages=page_iter,
            on_close=on_close,
        )

    # 2. Raw in-memory PDF bytes OR image bytes
    if isinstance(source, (bytes, bytearray)):
        if _is_pdf_bytes(source):
            page_iter, total, selected_count, est_ocr, warnings, on_close = _open_pdf_pages(
                source,
                mode=mode,
                dpi=dpi,
                pages=pages,
                fallback_render=fallback_render,
                extract_native_text=extract_native_text,
                max_pages=max_pages,
                max_page_pixels=max_page_pixels,
                accumulated_pixels=accumulated_pixels,
                max_total_pixels=max_total_pixels,
                skip_ocr_estimate=skip_pdf_ocr_estimate,
            )
            return OpenedInputPages(
                total_pages=total,
                selected_count=selected_count,
                estimated_ocr_pages=est_ocr,
                source_path=Path("memory.pdf"),
                warnings=warnings,
                pages=page_iter,
                on_close=on_close,
            )
        page_iter, total, selected_count, warnings, on_close = _open_image_source_pages(
            source,
            pages=pages,
            max_pages=max_pages,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
        )
        return OpenedInputPages(
            total_pages=total,
            selected_count=selected_count,
            estimated_ocr_pages=selected_count,
            source_path=Path("memory_image.png"),
            warnings=warnings,
            pages=page_iter,
            on_close=on_close,
        )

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
            if max_pages is not None and len(selected) > max_pages:
                raise ValueError(
                    f"Selected {len(selected)} page(s), exceeding max_pages ({max_pages})."
                )
            warnings = _empty_selection_warning(pages, total) if not selected else []
            selected_set = set(selected)
            resolved_dir = path.resolve() if not path.name else path

            def _iter_dir_pages() -> Iterator[PageImage]:
                acc_pixels = accumulated_pixels
                cursor = 1
                for img_path, cnt in file_counts:
                    wanted_frames = sorted(
                        local_idx
                        for local_idx in range(cnt)
                        if (cursor + local_idx) in selected_set
                    )
                    if wanted_frames:
                        if cnt > 1:
                            frame_spec = ",".join(str(idx + 1) for idx in wanted_frames)
                            sub_iter, _, _, _, sub_close = _open_image_source_pages(
                                img_path,
                                pages=frame_spec,
                                max_pages=None,
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=acc_pixels,
                                max_total_pixels=max_total_pixels,
                            )
                            try:
                                for frame_page in sub_iter:
                                    acc_pixels += frame_page.width * frame_page.height
                                    yield PageImage(
                                        page_number=cursor + frame_page.page_number - 1,
                                        image_index=0,
                                        image=frame_page.image,
                                        width=frame_page.width,
                                        height=frame_page.height,
                                        source_mode="image",
                                    )
                            finally:
                                close_fn = getattr(sub_iter, "close", None)
                                if callable(close_fn):
                                    close_fn()
                                if sub_close is not None:
                                    sub_close()
                        else:
                            for decoded_idx, rgb in _open_image_frames(
                                img_path,
                                frame_indices=set(wanted_frames),
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=acc_pixels,
                                max_total_pixels=max_total_pixels,
                            ):
                                acc_pixels += rgb.width * rgb.height
                                yield PageImage(
                                    page_number=cursor + decoded_idx,
                                    image_index=0,
                                    image=rgb,
                                    width=rgb.width,
                                    height=rgb.height,
                                    source_mode="image",
                                )
                    cursor += cnt

            return OpenedInputPages(
                total_pages=total,
                selected_count=len(selected),
                estimated_ocr_pages=len(selected),
                source_path=resolved_dir,
                warnings=warnings,
                pages=_iter_dir_pages(),
            )

        if _file_is_pdf(path):
            page_iter, total, selected_count, est_ocr, warnings, on_close = _open_pdf_pages(
                path,
                mode=mode,
                dpi=dpi,
                pages=pages,
                fallback_render=fallback_render,
                extract_native_text=extract_native_text,
                max_pages=max_pages,
                max_page_pixels=max_page_pixels,
                accumulated_pixels=accumulated_pixels,
                max_total_pixels=max_total_pixels,
                skip_ocr_estimate=skip_pdf_ocr_estimate,
            )
            return OpenedInputPages(
                total_pages=total,
                selected_count=selected_count,
                estimated_ocr_pages=est_ocr,
                source_path=path,
                warnings=warnings,
                pages=page_iter,
                on_close=on_close,
            )

        page_iter, total, selected_count, warnings, on_close = _open_image_source_pages(
            path,
            pages=pages,
            max_pages=max_pages,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
        )
        return OpenedInputPages(
            total_pages=total,
            selected_count=selected_count,
            estimated_ocr_pages=selected_count,
            source_path=path,
            warnings=warnings,
            pages=page_iter,
            on_close=on_close,
        )

    # 4. Sequence of inputs (e.g. list of image paths, PIL images, or bytes -> 1 multi-page doc)
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
        if len(source) == 0:
            raise ValueError("Input sequence cannot be empty.")

        inspect_ocr = extract_native_text and mode == "render"
        item_infos = [
            (item, *_inspect_sequence_item(item, inspect_pdf_ocr=inspect_ocr)) for item in source
        ]
        total_pages = sum(cnt for _, cnt, _, _ in item_infos)
        selected = parse_page_ranges(pages, total_pages)
        if max_pages is not None and len(selected) > max_pages:
            raise ValueError(
                f"Selected {len(selected)} page(s), exceeding max_pages ({max_pages})."
            )
        all_warnings = _empty_selection_warning(pages, total_pages) if not selected else []
        selected_set = set(selected)

        est_ocr_total = 0
        if selected:
            if inspect_ocr:
                cursor_est = 1
                for _item, item_total, is_pdf, ocr_flags in item_infos:
                    for local_p in range(1, item_total + 1):
                        if (cursor_est + local_p - 1) in selected_set:
                            if is_pdf and ocr_flags is not None:
                                if ocr_flags[local_p - 1]:
                                    est_ocr_total += 1
                            else:
                                est_ocr_total += 1
                    cursor_est += item_total
            else:
                est_ocr_total = len(selected)

        first_path_label: Path | None = None
        for item in source:
            if isinstance(item, (str, Path)):
                p = Path(item)
                first_path_label = p.resolve() if (p.is_dir() and not p.name) else p
                break

        source_label = first_path_label if first_path_label is not None else Path("images_batch")
        items_snapshot = [(item, cnt) for item, cnt, _, _ in item_infos]

        def _iter_sequence_pages() -> Iterator[PageImage]:
            acc_pixels = accumulated_pixels
            cursor = 1
            for item, item_total in items_snapshot:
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
                    sub_opened = _open_input_pages(
                        item,
                        mode=mode,
                        dpi=dpi,
                        pages=sub_spec,
                        fallback_render=fallback_render,
                        extract_native_text=extract_native_text,
                        max_pages=max_pages,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=acc_pixels,
                        max_total_pixels=max_total_pixels,
                        skip_pdf_ocr_estimate=True,
                    )
                    try:
                        for sp in sub_opened.pages:
                            acc_pixels += sp.width * sp.height
                            global_page = cursor + sp.page_number - 1
                            yield PageImage(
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
                    finally:
                        sub_opened.close()
                        all_warnings.extend(sub_opened.warnings)
                cursor += item_total

        return OpenedInputPages(
            total_pages=total_pages,
            selected_count=len(selected),
            estimated_ocr_pages=est_ocr_total,
            source_path=source_label,
            warnings=all_warnings,
            pages=_iter_sequence_pages(),
        )

    raise TypeError(
        f"Unsupported input type {type(source).__name__!r}. Expected a PDF/image path, "
        "folder of images, PIL.Image, bytes, or sequence of inputs."
    )


def open_input_pages(
    source: InputSource,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
    max_pages: int | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    max_total_pixels: int | None = None,
) -> OpenedInputPages:
    """Open any supported input and stream one `PageImage` at a time.

    Supported inputs:
    - PDF file path (`str | Path`) or raw PDF `bytes`
    - Single image file (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`),
      raw image `bytes`, or `PIL.Image.Image` (including multi-frame TIFFs)
    - Directory path containing images (loaded in natural filename order as pages 1..N)
    - Sequence/list of image paths, `PIL.Image.Image` objects, raw bytes, PDFs, or folders
      (merged sequentially as pages 1..N of one logical document)
    """
    return _open_input_pages(
        source,
        mode=mode,
        dpi=dpi,
        pages=pages,
        fallback_render=fallback_render,
        extract_native_text=extract_native_text,
        max_pages=max_pages,
        max_page_pixels=max_page_pixels,
        accumulated_pixels=0,
        max_total_pixels=max_total_pixels,
    )


def load_input_pages(
    source: InputSource,
    *,
    mode: PdfMode = "render",
    dpi: int = 250,
    pages: str | None = None,
    fallback_render: bool = True,
    extract_native_text: bool = True,
    max_pages: int | None = None,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    max_total_pixels: int | None = None,
) -> tuple[list[PageImage], int, list[str], Path]:
    """Load pages uniformly from a PDF, image, folder of images, or sequence of inputs.

    Returns:
        Tuple of `(page_images, total_pages, warnings, source_label_path)`.
    """
    with open_input_pages(
        source,
        mode=mode,
        dpi=dpi,
        pages=pages,
        fallback_render=fallback_render,
        extract_native_text=extract_native_text,
        max_pages=max_pages,
        max_page_pixels=max_page_pixels,
        max_total_pixels=max_total_pixels,
    ) as opened:
        loaded_pages = list(opened.pages)
    return loaded_pages, opened.total_pages, opened.warnings, opened.source_path
