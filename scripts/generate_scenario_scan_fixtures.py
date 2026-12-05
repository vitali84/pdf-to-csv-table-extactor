#!/usr/bin/env python3
"""Generate realistic static PDF fixtures for 16 real-world scanned, digital & hybrid scenarios.

Creates deterministic multi-page and edge-case PDFs under
`tests/fixtures/scanned_scenarios/` alongside a ground-truth `manifest.json` consumed by
both `scripts/validate_scenarios_e2e.py` and `tests/test_scanned_scenarios_e2e.py`:

  1. cover_prose_then_hebrew_multipage.pdf         — Hebrew prose cover P1 -> RTL tables P2-P3
  2. blank_separator_then_russian_headerless.pdf   — Blank P1 -> Russian P2 + headerless cont P3
  3. numeric_p1_then_cyrillic_p2_locked_p3.pdf     — Numeric-only P1 -> Russian P2 -> locked P3
  4. numeric_heavy_russian_bank_statement.pdf      — 10-row 80%-numeric bank statement
  5. bilingual_hebrew_english_tech_invoice.pdf     — Mixed Hebrew RTL + English SKUs/brands
  6. two_tables_same_page_german.pdf               — 2 distinct German schemas + middle prose
  7. arabic_rtl_steep_skew_noisy_invoice.pdf       — Steep -3.1 deg noisy low-quality Arabic RTL
  8. japanese_mixed_kanji_kana_ascii.pdf           — Mixed Kanji/Katakana/Hiragana/English quote
  9. faded_photocopy_korean.pdf                    — Low-contrast gray-toner faded Korean copy
 10. prose_only_no_tables_russian.pdf              — 2-page scanned Russian memo (0 tables)
 11. borderless_whitespace_english.pdf             — Scanned unruled whitespace-aligned table
 12. duplex_opposing_skew_greek_2page.pdf          — 2-page Greek ADF scan (+2.4 / -2.1 deg)
 13. digital_cover_then_multipage_tables.pdf       — Pure digital PDF: cover P1 + tables P2-P3
 14. digital_two_tables_same_page_prose.pdf        — Pure digital PDF: 2 schemas + middle prose
 15. hybrid_stamped_hebrew_scan_bates.pdf          — Hybrid: vector Bates stamp + tilted Hebrew scan
 16. hybrid_mixed_digital_p1_scanned_ru_p2.pdf     — Mixed: digital P1 table + scanned Russian P2

Usage:
    uv run --extra rtl python scripts/generate_scenario_scan_fixtures.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "scanned_scenarios"

FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "latin": (
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
    "arabic": (
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    "hebrew": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
    ),
    "cjk": (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ),
}


def _find_font(font_key: str) -> str:
    for cand in FONT_CANDIDATES.get(font_key, FONT_CANDIDATES["latin"]):
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError(f"Missing system font for {font_key!r}")


def _seed(tag: str) -> int:
    return int(hashlib.sha256(f"tablecsv-scenario-v1:{tag}".encode()).hexdigest()[:8], 16)


def _assert_no_tofu(font: ImageFont.FreeTypeFont, text: str, tag: str) -> None:
    notdef_mask = bytes(font.getmask("\uffff"))
    if not notdef_mask:
        return
    for ch in text:
        if ch.isspace() or ch in ("\u200c", "\u200d"):
            continue
        if bytes(font.getmask(ch)) == notdef_mask:
            raise ValueError(
                f"Font {font.path!r} missing glyph U+{ord(ch):04X} ({ch!r}) in {tag!r}"
            )


def _apply_scanner_effects(
    img: Image.Image,
    *,
    tag: str,
    skew_deg: float,
    blur_radius: float = 0.42,
    grain_sigma: float = 3.2,
    specks: int = 90,
    jpeg_quality: int = 78,
    paper_base: tuple[int, int, int] = (248, 246, 241),
) -> Image.Image:
    """Apply realistic flatbed office-scanner physics (blur, tilt, lighting, grain, JPEG)."""
    rng = np.random.default_rng(_seed(tag))
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    platen = (max(0, paper_base[0] - 12), max(0, paper_base[1] - 12), max(0, paper_base[2] - 11))
    if abs(skew_deg) > 1e-4:
        img = img.rotate(skew_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=platen)

    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gx = float(rng.uniform(-4.5, 4.5))
    gy = float(rng.uniform(-5.5, 5.5))
    vignette = -4.5 * (xx * xx + yy * yy) + gx * xx + gy * yy
    arr += vignette[:, :, None]

    mono_grain = rng.normal(0.0, grain_sigma, size=(h, w, 1)).astype(np.float32)
    chroma_grain = rng.normal(0.0, max(0.5, grain_sigma * 0.28), size=(h, w, 3)).astype(np.float32)
    arr += mono_grain + chroma_grain

    # Subtle scanner lid border shadow
    arr[:5, :, :] -= 10.0
    arr[:, :5, :] -= 8.0

    if specks > 0:
        sy = rng.integers(8, max(9, h - 8), size=specks)
        sx = rng.integers(8, max(9, w - 8), size=specks)
        arr[sy, sx, :] -= rng.uniform(25.0, 55.0, size=(specks, 1)).astype(np.float32)

    scanned = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    jbuf = io.BytesIO()
    scanned.save(jbuf, format="JPEG", quality=jpeg_quality, subsampling=2, optimize=True)
    jbuf.seek(0)
    return Image.open(jbuf).convert("RGB")


def _save_pages_as_pdf(pages: list[Image.Image], out_pdf: Path, *, jpeg_quality: int = 78) -> int:
    jpeg_pages: list[Image.Image] = []
    for im in pages:
        jbuf = io.BytesIO()
        im.save(jbuf, format="JPEG", quality=jpeg_quality, subsampling=2, optimize=True)
        jbuf.seek(0)
        jpeg_pages.append(Image.open(jbuf).convert("RGB"))
    pdf_buf = io.BytesIO()
    jpeg_pages[0].save(
        pdf_buf,
        format="PDF",
        resolution=200.0,
        save_all=True,
        append_images=jpeg_pages[1:],
    )
    raw = pdf_buf.getvalue()
    out_pdf.write_bytes(raw)
    return len(raw)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_vector_pdf_bytes(
    page_streams: list[bytes], *, page_w: float = 612.0, page_h: float = 792.0
) -> bytes:
    """Build a crisp multi-page vector PDF (Helvetica + Helvetica-Bold) with zero dependencies."""
    # Objects:
    #   1: Catalog, 2: Pages, 3: Helvetica, 4: Helvetica-Bold
    #   For each page i: (5 + 2*i) = Page dict, (6 + 2*i) = Content stream
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # placeholder filled below with /Kids
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    ]
    kids_refs: list[str] = []
    for stream in page_streams:
        page_obj_id = len(objs) + 1
        content_obj_id = page_obj_id + 1
        kids_refs.append(f"{page_obj_id} 0 R")
        objs.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.0f} {page_h:.0f}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                f"/Contents {content_obj_id} 0 R >>"
            ).encode("ascii")
        )
        objs.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids_refs)}] /Count {len(page_streams)} >>".encode(
        "ascii"
    )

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
    return bytes(out)


def _vector_table_ops(
    rows: list[list[str]],
    *,
    x_start: float,
    y_top: float,
    col_widths: tuple[float, ...],
    row_h: float = 28.0,
    has_header: bool = True,
) -> list[str]:
    """Emit PDF content stream operators for a bordered vector table (y_top from bottom)."""
    ops: list[str] = ["0.75 w 0.15 0.17 0.20 RG"]
    xs = [x_start]
    for cw in col_widths:
        xs.append(xs[-1] + cw)
    total_w = xs[-1] - xs[0]

    for r_idx, row in enumerate(rows):
        row_top = y_top - r_idx * row_h
        row_bot = row_top - row_h
        if has_header and r_idx == 0:
            ops.append(
                f"q 0.91 0.93 0.96 rg {xs[0]:.1f} {row_bot:.1f} {total_w:.1f} {row_h:.1f} re f Q"
            )
        ops.append(f"{xs[0]:.1f} {row_top:.1f} m {xs[-1]:.1f} {row_top:.1f} l S")
        font_ref = "/F2" if (has_header and r_idx == 0) else "/F1"
        text_y = row_bot + 9.0
        for c_idx, cell in enumerate(row):
            ops.append(
                f"BT 0.08 0.09 0.12 rg {font_ref} 10 Tf "
                f"{xs[c_idx] + 7.0:.1f} {text_y:.1f} Td ({_pdf_escape(cell)}) Tj ET"
            )
    y_bot = y_top - len(rows) * row_h
    ops.append(f"{xs[0]:.1f} {y_bot:.1f} m {xs[-1]:.1f} {y_bot:.1f} l S")
    for x in xs:
        ops.append(f"{x:.1f} {y_top:.1f} m {x:.1f} {y_bot:.1f} l S")
    return ops


def _build_stamped_scan_pdf_bytes(scan_img: Image.Image, stamp_text: str) -> bytes:
    """Create a real 1-page hybrid PDF: embedded JPEG scan image + vector PDF Bates stamp."""
    jbuf = io.BytesIO()
    scan_img.convert("RGB").save(jbuf, format="JPEG", quality=78, subsampling=2, optimize=True)
    jpg_bytes = jbuf.getvalue()
    img_w, img_h = scan_img.size
    page_w = 612.0
    page_h = round(page_w * (img_h / float(img_w)), 1)
    content = (
        f"q {page_w:.1f} 0 0 {page_h:.1f} 0 0 cm /Im0 Do Q\n"
        f"BT 0.45 0.12 0.12 rg /F1 10 Tf 28 {page_h - 22:.1f} Td "
        f"({_pdf_escape(stamp_text)}) Tj ET\n"
    ).encode("ascii")

    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.1f} {page_h:.1f}] "
            "/Resources << /Font << /F1 4 0 R >> /XObject << /Im0 5 0 R >> >> "
            "/Contents 6 0 R >>"
        ).encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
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
    return bytes(out)


def _merge_pdf_bytes(pdf_chunks: list[bytes]) -> bytes:
    """Concatenate multiple PDF byte streams into one multi-page PDF via pypdfium2."""
    merged = pdfium.PdfDocument.new()
    opened: list[pdfium.PdfDocument] = []
    try:
        for chunk in pdf_chunks:
            src = pdfium.PdfDocument(chunk)
            opened.append(src)
            merged.import_pages(src)
        buf = io.BytesIO()
        merged.save(buf)
        return buf.getvalue()
    finally:
        merged.close()
        for src in opened:
            src.close()


def _draw_cell_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x1: int,
    x2: int,
    y: int,
    *,
    cell_font: ImageFont.FreeTypeFont,
    latin_font: ImageFont.FreeTypeFont,
    ink_color: tuple[int, int, int],
    rtl: bool,
    tag: str,
) -> None:
    has_raqm = bool(features.check("raqm"))
    is_ascii = text.isascii()
    use_font = latin_font if is_ascii else cell_font
    _assert_no_tofu(use_font, text, tag)
    kw: dict[str, Any] = {"direction": "rtl"} if (rtl and has_raqm and not is_ascii) else {}
    if rtl:
        bbox = draw.textbbox((0, 0), text, font=use_font, **kw)
        tw = max(0, int(bbox[2] - bbox[0]))
        tx = max(x1 + 14, x2 - 22 - tw)
    else:
        tx = x1 + 20
    draw.text((tx, y), text, fill=ink_color, font=use_font, **kw)


def _draw_bordered_table(
    draw: ImageDraw.ImageDraw,
    rows: list[list[str]],
    *,
    x_start: int,
    y_start: int,
    col_widths: tuple[int, ...],
    row_h: int,
    cell_font: ImageFont.FreeTypeFont,
    latin_font: ImageFont.FreeTypeFont,
    has_header: bool,
    rtl: bool,
    ink_color: tuple[int, int, int],
    line_color: tuple[int, int, int],
    header_fill: tuple[int, int, int],
    zebra_fill: tuple[int, int, int],
    tag: str,
) -> int:
    eff_widths = tuple(reversed(col_widths)) if rtl else col_widths
    xs = [x_start]
    for cw in eff_widths:
        xs.append(xs[-1] + cw)

    for r_idx, row in enumerate(rows):
        y = y_start + r_idx * row_h
        if has_header and r_idx == 0:
            draw.rectangle([xs[0], y, xs[-1], y + row_h], fill=header_fill)
        elif r_idx % 2 == (0 if has_header else 1):
            draw.rectangle([xs[0], y, xs[-1], y + row_h], fill=zebra_fill)
        draw.line([(xs[0], y), (xs[-1], y)], fill=line_color, width=2)
        display_row = list(reversed(row)) if rtl else row
        for c_idx, cell in enumerate(display_row):
            _draw_cell_text(
                draw,
                cell,
                xs[c_idx],
                xs[c_idx + 1],
                y + max(18, (row_h - 32) // 2),
                cell_font=cell_font,
                latin_font=latin_font,
                ink_color=ink_color,
                rtl=rtl,
                tag=tag,
            )

    y_bot = y_start + len(rows) * row_h
    draw.line([(xs[0], y_bot), (xs[-1], y_bot)], fill=line_color, width=2)
    for x in xs:
        draw.line([(x, y_start), (x, y_bot)], fill=line_color, width=2)
    return y_bot


def _make_header_chrome(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    margin_x: int,
    *,
    ref_code: str,
    page_label: str,
    meta_font: ImageFont.FreeTypeFont,
    title_font: ImageFont.FreeTypeFont,
    ink_color: tuple[int, int, int],
    meta_color: tuple[int, int, int],
) -> None:
    draw.text((margin_x, 68), f"REF #{ref_code}  •  2026-12-05", fill=ink_color, font=title_font)
    draw.line([(margin_x, 110), (width - margin_x, 110)], fill=(150, 152, 158), width=2)
    draw.line(
        [(margin_x, height - 80), (width - margin_x, height - 80)],
        fill=(185, 186, 190),
        width=1,
    )
    draw.text((width - margin_x - 85, height - 66), page_label, fill=meta_color, font=meta_font)


def _render_prose_page(
    lines: list[str],
    *,
    font_key: str,
    rtl: bool,
    tag: str,
    skew_deg: float,
    page_label: str = "1 / 3",
) -> Image.Image:
    width, height, margin_x = 1480, 1020, 95
    paper = (248, 246, 241)
    ink = (26, 28, 34)
    meta = (82, 86, 94)
    img = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(img)

    latin_fp = _find_font("latin")
    script_fp = _find_font(font_key)
    meta_font = ImageFont.truetype(latin_fp, 18)
    chrome_font = ImageFont.truetype(latin_fp, 21)
    title_font = ImageFont.truetype(script_fp, 34)
    body_font = ImageFont.truetype(script_fp, 24)
    _make_header_chrome(
        draw,
        width,
        height,
        margin_x,
        ref_code="DOC-2026",
        page_label=page_label,
        meta_font=meta_font,
        title_font=chrome_font,
        ink_color=ink,
        meta_color=meta,
    )

    has_raqm = bool(features.check("raqm"))
    kw: dict[str, Any] = {"direction": "rtl"} if (rtl and has_raqm) else {}
    y = 185
    for idx, line in enumerate(lines):
        fnt = title_font if idx == 0 else body_font
        _assert_no_tofu(fnt, line, tag)
        if rtl:
            bbox = draw.textbbox((0, 0), line, font=fnt, **kw)
            tw = max(0, int(bbox[2] - bbox[0]))
            draw.text((max(margin_x, width - margin_x - tw), y), line, fill=ink, font=fnt, **kw)
        else:
            draw.text((margin_x, y), line, fill=ink, font=fnt, **kw)
        y += 74 if idx == 0 else 52

    return _apply_scanner_effects(img, tag=tag, skew_deg=skew_deg, paper_base=paper)


def _render_single_table_page(
    rows: list[list[str]],
    *,
    font_key: str,
    rtl: bool,
    tag: str,
    skew_deg: float,
    col_widths: tuple[int, ...] = (500, 340, 210, 240),
    row_h: int = 100,
    has_header: bool = True,
    margin_x: int = 95,
    page_label: str = "1 / 1",
    paper: tuple[int, int, int] = (248, 246, 241),
    ink: tuple[int, int, int] = (26, 28, 34),
    line_color: tuple[int, int, int] = (52, 56, 62),
    blur_radius: float = 0.42,
    grain_sigma: float = 3.2,
    specks: int = 90,
    jpeg_quality: int = 78,
) -> Image.Image:
    top_y = 195
    width = max(1480, margin_x * 2 + sum(col_widths))
    height = max(860, top_y + len(rows) * row_h + 180)
    header_fill = (paper[0] - 16, paper[1] - 13, paper[2] - 7)
    zebra_fill = (paper[0] - 5, paper[1] - 5, paper[2] - 4)
    meta = (min(200, ink[0] + 55), min(200, ink[1] + 55), min(200, ink[2] + 55))

    img = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(img)
    latin_fp = _find_font("latin")
    script_fp = _find_font(font_key)
    cell_font = ImageFont.truetype(script_fp, 25)
    latin_font = ImageFont.truetype(latin_fp, 25)
    meta_font = ImageFont.truetype(latin_fp, 18)
    title_font = ImageFont.truetype(latin_fp, 21)

    _make_header_chrome(
        draw,
        width,
        height,
        margin_x,
        ref_code=f"{100 + (_seed(tag) % 899)}-2026",
        page_label=page_label,
        meta_font=meta_font,
        title_font=title_font,
        ink_color=ink,
        meta_color=meta,
    )
    _draw_bordered_table(
        draw,
        rows,
        x_start=margin_x,
        y_start=top_y,
        col_widths=col_widths,
        row_h=row_h,
        cell_font=cell_font,
        latin_font=latin_font,
        has_header=has_header,
        rtl=rtl,
        ink_color=ink,
        line_color=line_color,
        header_fill=header_fill,
        zebra_fill=zebra_fill,
        tag=tag,
    )
    return _apply_scanner_effects(
        img,
        tag=tag,
        skew_deg=skew_deg,
        blur_radius=blur_radius,
        grain_sigma=grain_sigma,
        specks=specks,
        jpeg_quality=jpeg_quality,
        paper_base=paper,
    )


def _expected_table(
    rows: list[list[str]],
    *,
    has_header: bool = True,
    rtl: bool = False,
    exact: bool = False,
    min_cell_sim: float | None = None,
    min_num_acc: float | None = None,
) -> dict[str, Any]:
    """Build a cell-by-cell ground-truth table specification for manifest.json.

    RTL scans preserve visual column order left-to-right in CSV output, so expected
    rows are stored in visual CSV order (`list(reversed(r))` when `rtl=True`).
    """
    visual_rows = [list(reversed(r)) if rtl else list(r) for r in rows]
    return {
        "rows": visual_rows,
        "has_header": has_header,
        "exact": exact,
        "min_cell_sim": 100.0 if exact else (90.0 if min_cell_sim is None else min_cell_sim),
        "min_num_acc": 100.0 if exact else (95.0 if min_num_acc is None else min_num_acc),
    }


def build_all_scenarios(out_dir: Path, preview_dir: Path | None = None) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    manifest_items: list[dict[str, Any]] = []

    def _record_raw(
        scenario_id: str,
        description: str,
        raw_pdf: bytes,
        *,
        page_count: int,
        expected_native_pages: int,
        expected_ocr_pages: int,
        expected_lang: str | None,
        expected_rtl: bool,
        expected_table_count: int,
        expected_shapes: list[tuple[int, int]],
        expected_pages: list[list[int]],
        expected_substrings: list[str],
        expected_tables: list[dict[str, Any]],
        max_auto_detect_calls: int | None = None,
    ) -> None:
        pdf_name = f"{scenario_id}.pdf"
        (out_dir / pdf_name).write_bytes(raw_pdf)
        manifest_items.append(
            {
                "id": scenario_id,
                "pdf": pdf_name,
                "description": description,
                "page_count": page_count,
                "size_bytes": len(raw_pdf),
                "expected_native_pages": expected_native_pages,
                "expected_ocr_pages": expected_ocr_pages,
                "expected_detected_lang": expected_lang,
                "expected_rtl": expected_rtl,
                "expected_table_count": expected_table_count,
                "expected_shapes": [list(s) for s in expected_shapes],
                "expected_page_numbers": expected_pages,
                "expected_substrings": expected_substrings,
                "expected_tables": expected_tables,
                "max_auto_detect_calls": max_auto_detect_calls,
            }
        )

    def _record(
        scenario_id: str,
        description: str,
        pages: list[Image.Image],
        *,
        expected_lang: str | None,
        expected_rtl: bool,
        expected_table_count: int,
        expected_shapes: list[tuple[int, int]],
        expected_pages: list[list[int]],
        expected_substrings: list[str],
        expected_tables: list[dict[str, Any]],
        max_auto_detect_calls: int | None = None,
        jpeg_quality: int = 78,
    ) -> None:
        pdf_name = f"{scenario_id}.pdf"
        size_bytes = _save_pages_as_pdf(pages, out_dir / pdf_name, jpeg_quality=jpeg_quality)
        if preview_dir is not None:
            for p_idx, im in enumerate(pages, start=1):
                im.save(preview_dir / f"{scenario_id}_p{p_idx}.png", format="PNG")
        manifest_items.append(
            {
                "id": scenario_id,
                "pdf": pdf_name,
                "description": description,
                "page_count": len(pages),
                "size_bytes": size_bytes,
                "expected_native_pages": 0,
                "expected_ocr_pages": len(pages),
                "expected_detected_lang": expected_lang,
                "expected_rtl": expected_rtl,
                "expected_table_count": expected_table_count,
                "expected_shapes": [list(s) for s in expected_shapes],
                "expected_page_numbers": expected_pages,
                "expected_substrings": expected_substrings,
                "expected_tables": expected_tables,
                "max_auto_detect_calls": max_auto_detect_calls,
            }
        )

    # 1. Cover prose Page 1 -> Hebrew RTL multi-page repeated-header merge (3 pages)
    he_header = ["שם המוצר", "קטגוריה", "כמות", "סה״כ"]
    he_p2_data = [
        ["מחשב נייד משרדי", "מחשבים", "4", "12800"],
        ["מקלדת אלחוטית", "ציוד היקפי", "10", "1800"],
        ["מסך רחב למשרד", "מסכים", "3", "4200"],
    ]
    he_p3_data = [
        ["תחנת עגינה", "אביזרים", "6", "2700"],
        ["עכבר ארגונומי", "ציוד היקפי", "8", "960"],
        ["שירות תמיכה שנתי", "שירותים", "2", "5000"],
    ]
    he_p1 = _render_prose_page(
        [
            "דוח רבעוני לסיכום רכישות ציוד משרדי",
            "מסמך זה מסכם את ההוצאות הרבעוניות של מחלקת התפעול והמחשוב.",
            "כל הנתונים בעמודים הבאים נאספו מתוך חשבוניות הספקים המאושרים.",
            "נא לעיין בטבלאות המפורטות בעמודים הבאים לצורך אישור תקציבי.",
        ],
        font_key="hebrew",
        rtl=True,
        tag="cover_he_p1",
        skew_deg=-1.1,
        page_label="1 / 3",
    )
    he_p2 = _render_single_table_page(
        [he_header, *he_p2_data],
        font_key="hebrew",
        rtl=True,
        tag="cover_he_p2",
        skew_deg=1.3,
        page_label="2 / 3",
    )
    he_p3 = _render_single_table_page(
        [he_header, *he_p3_data],
        font_key="hebrew",
        rtl=True,
        tag="cover_he_p3",
        skew_deg=-0.9,
        page_label="3 / 3",
    )
    _record(
        "cover_prose_then_hebrew_multipage",
        "Hebrew prose cover Page 1 (no table) -> Hebrew RTL tables P2-P3 (repeated header merged)",
        [he_p1, he_p2, he_p3],
        expected_lang="he",
        expected_rtl=True,
        expected_table_count=1,
        expected_shapes=[(4, 6)],
        expected_pages=[[2, 3]],
        expected_substrings=["מחשב נייד", "מקלדת", "תחנת עגינה", "שירות תמיכה"],
        expected_tables=[
            _expected_table([he_header, *he_p2_data, *he_p3_data], has_header=True, rtl=True)
        ],
        max_auto_detect_calls=1,
    )

    # 2. Blank separator Page 1 -> Russian Page 2 + headerless continuation Page 3 (3 pages)
    blank_raw = Image.new("RGB", (1480, 1020), (249, 247, 243))
    blank_p1 = _apply_scanner_effects(blank_raw, tag="blank_sep_p1", skew_deg=0.6)
    ru_p2_rows = [
        ["Наименование товара", "Категория", "Кол-во", "Сумма"],
        ["Ноутбук офисный", "Техника", "4", "260000"],
        ["Клавиатура беспроводная", "Периферия", "10", "34000"],
        ["Монитор настольный", "Техника", "6", "171000"],
    ]
    ru_p3_rows = [
        ["Сетевой коммутатор", "Сеть", "2", "48000"],
        ["Источник питания", "Техника", "5", "62000"],
        ["Годовое обслуживание", "Услуги", "1", "45000"],
    ]
    ru_p2 = _render_single_table_page(
        ru_p2_rows,
        font_key="latin",
        rtl=False,
        tag="blank_ru_p2",
        skew_deg=-1.2,
        page_label="2 / 3",
    )
    ru_p3 = _render_single_table_page(
        ru_p3_rows,
        font_key="latin",
        rtl=False,
        tag="blank_ru_p3",
        skew_deg=1.0,
        has_header=False,
        page_label="3 / 3",
    )
    _record(
        "blank_separator_then_russian_headerless",
        "Blank separator Page 1 -> Russian table Page 2 + headerless continuation Page 3",
        [blank_p1, ru_p2, ru_p3],
        expected_lang="ru",
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(4, 6)],
        expected_pages=[[2, 3]],
        expected_substrings=["Наименование", "Ноутбук", "Сетевой коммутатор", "обслуживание"],
        expected_tables=[_expected_table([*ru_p2_rows, *ru_p3_rows], has_header=True, rtl=False)],
        max_auto_detect_calls=1,
    )

    # 3. Numeric-only Page 1 -> Russian Page 2 -> locked Russian Page 3 (3 pages)
    num_p1_rows = [
        ["1001", "2026-11-01", "12", "4500"],
        ["1002", "2026-11-02", "8", "3200"],
        ["1003", "2026-11-03", "15", "6750"],
        ["1004", "2026-11-04", "4", "1800"],
    ]
    cyr_header = ["Наименование", "Отдел", "Кол-во", "Итого"]
    cyr_p2_data = [
        ["Сервер стойки", "ИТ", "2", "420000"],
        ["Принтер лазерный", "Офис", "3", "96000"],
        ["Сканер потоковый", "Архив", "4", "128000"],
    ]
    cyr_p3_data = [
        ["Кабель оптический", "Сеть", "20", "18000"],
        ["Резервный диск", "ИТ", "6", "72000"],
        ["Техническая поддержка", "Услуги", "1", "55000"],
    ]
    num_p1 = _render_single_table_page(
        num_p1_rows,
        font_key="latin",
        rtl=False,
        tag="num_def_p1",
        skew_deg=0.9,
        has_header=False,
        col_widths=(260, 320, 220, 280),
        page_label="1 / 3",
    )
    cyr_p2 = _render_single_table_page(
        [cyr_header, *cyr_p2_data],
        font_key="latin",
        rtl=False,
        tag="num_def_p2",
        skew_deg=-1.1,
        page_label="2 / 3",
    )
    cyr_p3 = _render_single_table_page(
        [cyr_header, *cyr_p3_data],
        font_key="latin",
        rtl=False,
        tag="num_def_p3",
        skew_deg=0.8,
        page_label="3 / 3",
    )
    _record(
        "numeric_p1_then_cyrillic_p2_locked_p3",
        "Pure numeric table P1 defers lock -> Cyrillic P2 locks 'ru' -> P3 reuses locked 'ru'",
        [num_p1, cyr_p2, cyr_p3],
        expected_lang="ru",
        expected_rtl=False,
        expected_table_count=2,
        expected_shapes=[(4, 4), (4, 6)],
        expected_pages=[[1], [2, 3]],
        expected_substrings=["1001", "Сервер", "Принтер", "Техническая поддержка"],
        expected_tables=[
            _expected_table(num_p1_rows, has_header=False, rtl=False),
            _expected_table([cyr_header, *cyr_p2_data, *cyr_p3_data], has_header=True, rtl=False),
        ],
        max_auto_detect_calls=2,
    )

    # 4. 80%-numeric Russian bank statement (header-first probing with 10 numeric rows)
    bank_rows = [
        ["Код", "Дата операции", "Дебет", "Кредит", "Остаток"],
        *[
            [
                str(20400 + i),
                f"2026-11-{i + 1:02d}",
                f"{1200 + i * 350}.00",
                "0.00",
                f"{95000 - i * 1550}.00",
            ]
            for i in range(10)
        ],
    ]
    bank_p1 = _render_single_table_page(
        bank_rows,
        font_key="latin",
        rtl=False,
        tag="ru_bank_stmt",
        skew_deg=-1.25,
        col_widths=(190, 320, 240, 220, 260),
        row_h=78,
        page_label="1 / 1",
    )
    _record(
        "numeric_heavy_russian_bank_statement",
        "10-row 80%-numeric Russian bank statement validating header-first script probing",
        [bank_p1],
        expected_lang="ru",
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(5, 10)],
        expected_pages=[[1]],
        expected_substrings=["Дата операции", "Дебет", "Остаток", "20400", "20409"],
        expected_tables=[_expected_table(bank_rows, has_header=True, rtl=False)],
        max_auto_detect_calls=1,
    )

    # 5. Bilingual Hebrew + English tech invoice (mixed RTL Hebrew + ASCII SKUs/brands)
    bilingual_he_rows = [
        ["מק״ט", "תיאור מוצר", "כמות", "מחיר"],
        ["LNV-X1", "מחשב נייד Lenovo ThinkPad", "3", "18600"],
        ["USBC-09", "תחנת עגינה USB-C Hub", "8", "3600"],
        ["NVME-2T", "כונן אחסון SSD NVMe 2TB", "5", "4250"],
        ["SUP-24", "שירות תמיכה SLA 24/7", "1", "2900"],
    ]
    bilingual_he = _render_single_table_page(
        bilingual_he_rows,
        font_key="hebrew",
        rtl=True,
        tag="bilingual_he_en",
        skew_deg=1.15,
        col_widths=(210, 560, 170, 220),
        page_label="1 / 1",
    )
    _record(
        "bilingual_hebrew_english_tech_invoice",
        "Bilingual Hebrew RTL + English SKUs/brands invoice (must detect 'he' and keep ASCII SKUs)",
        [bilingual_he],
        expected_lang="he",
        expected_rtl=True,
        expected_table_count=1,
        expected_shapes=[(4, 4)],
        expected_pages=[[1]],
        expected_substrings=["מחשב נייד", "תחנת עגינה", "שירות תמיכה", "LNV-X1", "NVME-2T"],
        expected_tables=[
            _expected_table(bilingual_he_rows, has_header=True, rtl=True, min_cell_sim=85.0)
        ],
        max_auto_detect_calls=1,
    )

    # 6. Two distinct bordered tables on the same scanned page with German umlauts + middle prose
    de_w, de_h, de_mx = 1480, 1460, 95
    de_paper = (248, 246, 241)
    de_ink = (26, 28, 34)
    de_img = Image.new("RGB", (de_w, de_h), de_paper)
    de_draw = ImageDraw.Draw(de_img)
    lat_fp = _find_font("latin")
    de_cell = ImageFont.truetype(lat_fp, 24)
    de_meta = ImageFont.truetype(lat_fp, 18)
    de_title = ImageFont.truetype(lat_fp, 21)
    _make_header_chrome(
        de_draw,
        de_w,
        de_h,
        de_mx,
        ref_code="DE-402-2026",
        page_label="1 / 1",
        meta_font=de_meta,
        title_font=de_title,
        ink_color=de_ink,
        meta_color=(82, 86, 94),
    )
    de_t1_rows = [
        ["Artikelbezeichnung", "Menge", "Einzelpreis", "Gesamt"],
        ["Bürostuhl Ergonomisch", "4", "380", "1520"],
        ["Schreibtisch Höhenverstellbar", "2", "690", "1380"],
        ["Kabelloses Zubehörset", "6", "115", "690"],
    ]
    y_after_t1 = _draw_bordered_table(
        de_draw,
        de_t1_rows,
        x_start=de_mx,
        y_start=175,
        col_widths=(560, 180, 240, 240),
        row_h=88,
        cell_font=de_cell,
        latin_font=de_cell,
        has_header=True,
        rtl=False,
        ink_color=de_ink,
        line_color=(52, 56, 62),
        header_fill=(232, 234, 239),
        zebra_fill=(243, 242, 238),
        tag="de_two_t1",
    )
    # Prose paragraph between the two tables (must be ignored by table extractor)
    de_draw.text(
        (de_mx, y_after_t1 + 48),
        "Hinweis: Die nachfolgende Übersicht zeigt die verantwortlichen Abteilungen",
        fill=de_ink,
        font=de_cell,
    )
    de_draw.text(
        (de_mx, y_after_t1 + 88),
        "für Lieferung, Prüfung und Kostenstelle im vierten Quartal 2026.",
        fill=de_ink,
        font=de_cell,
    )
    de_t2_rows = [
        ["Abteilung", "Standort", "Mitarbeiter"],
        ["Einkauf & Logistik", "München", "18"],
        ["Qualitätssicherung", "Düsseldorf", "12"],
        ["Geschäftsführung", "Köln", "6"],
    ]
    _draw_bordered_table(
        de_draw,
        de_t2_rows,
        x_start=de_mx,
        y_start=y_after_t1 + 175,
        col_widths=(480, 360, 280),
        row_h=88,
        cell_font=de_cell,
        latin_font=de_cell,
        has_header=True,
        rtl=False,
        ink_color=de_ink,
        line_color=(52, 56, 62),
        header_fill=(232, 234, 239),
        zebra_fill=(243, 242, 238),
        tag="de_two_t2",
    )
    de_scan = _apply_scanner_effects(
        de_img, tag="two_tables_de", skew_deg=-1.05, paper_base=de_paper
    )
    _record(
        "two_tables_same_page_german",
        "Two distinct German tables on 1 scanned page with prose in between (2 separate schemas)",
        [de_scan],
        expected_lang="en",
        expected_rtl=False,
        expected_table_count=2,
        expected_shapes=[(4, 3), (3, 3)],
        expected_pages=[[1], [1]],
        expected_substrings=["Bürostuhl", "Höhenverstellbar", "München", "Düsseldorf", "Köln"],
        expected_tables=[
            _expected_table(de_t1_rows, has_header=True, rtl=False),
            _expected_table(de_t2_rows, has_header=True, rtl=False),
        ],
        max_auto_detect_calls=1,
    )

    # 7. Steeply tilted (-3.1 deg) + noisy + low JPEG quality (65) Arabic RTL scan
    ar_steep_rows = [
        ["اسم المنتج", "الفئة", "الكمية", "الإجمالي"],
        ["حاسوب محمول", "أجهزة", "4", "3200"],
        ["شاشة عرض ذكية", "إلكترونيات", "6", "8700"],
        ["لوحة مفاتيح لاسلكية", "ملحقات", "10", "1800"],
    ]
    ar_steep = _render_single_table_page(
        ar_steep_rows,
        font_key="arabic",
        rtl=True,
        tag="ar_steep_noisy",
        skew_deg=-3.1,
        blur_radius=0.55,
        grain_sigma=5.2,
        specks=180,
        jpeg_quality=65,
        page_label="1 / 1",
    )
    _record(
        "arabic_rtl_steep_skew_noisy_invoice",
        "Steep -3.1 deg noisy low-quality JPEG Arabic RTL invoice (tests auto-deskew + RTL)",
        [ar_steep],
        expected_lang="ar",
        expected_rtl=True,
        expected_table_count=1,
        expected_shapes=[(4, 3)],
        expected_pages=[[1]],
        expected_substrings=["اسم المنتج", "حاسوب محمول", "لوحة مفاتيح", "3200"],
        expected_tables=[_expected_table(ar_steep_rows, has_header=True, rtl=True)],
        max_auto_detect_calls=1,
        jpeg_quality=65,
    )

    # 8. Japanese mixed Kanji + Katakana + Hiragana + ASCII product quote
    ja_mixed_rows = [
        ["品名・型番", "カテゴリ", "数量", "金額"],
        ["MacBook Pro ノートパソコン", "ハードウェア", "3", "720000"],
        ["Wi-Fi 7 ルーター機器", "ネットワーク", "5", "145000"],
        ["年間サポートおよび保守", "サービス", "1", "98000"],
    ]
    ja_mixed = _render_single_table_page(
        ja_mixed_rows,
        font_key="cjk",
        rtl=False,
        tag="ja_mixed_scripts",
        skew_deg=1.35,
        col_widths=(540, 320, 180, 240),
        page_label="1 / 1",
    )
    _record(
        "japanese_mixed_kanji_kana_ascii",
        "Japanese mixed Kanji/Katakana/Hiragana/ASCII quote (PP-OCRv6 fast path -> 'ja')",
        [ja_mixed],
        expected_lang="ja",
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(4, 3)],
        expected_pages=[[1]],
        expected_substrings=["MacBook", "ノートパソコン", "ルーター", "年間サポート"],
        expected_tables=[_expected_table(ja_mixed_rows, has_header=True, rtl=False)],
        max_auto_detect_calls=1,
    )

    # 9. Low-contrast faded photocopy Korean scan (gray toner ink on aged darker paper)
    ko_faded_rows = [
        ["상품명", "분류", "수량", "합계"],
        ["사무용 노트북", "전자제품", "4", "3200"],
        ["무선 키보드", "주변기기", "10", "1800"],
        ["연간 유지보수", "서비스", "2", "2500"],
    ]
    ko_faded = _render_single_table_page(
        ko_faded_rows,
        font_key="cjk",
        rtl=False,
        tag="ko_faded_copy",
        skew_deg=1.45,
        paper=(233, 230, 224),
        ink=(86, 90, 96),
        line_color=(112, 116, 122),
        blur_radius=0.55,
        grain_sigma=5.0,
        specks=160,
        jpeg_quality=70,
        page_label="1 / 1",
    )
    _record(
        "faded_photocopy_korean",
        "Low-contrast faded gray-toner photocopy of a Korean table (aged paper + higher noise)",
        [ko_faded],
        expected_lang="ko",
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(4, 3)],
        expected_pages=[[1]],
        expected_substrings=["상품명", "노트북", "키보드", "유지보수"],
        expected_tables=[_expected_table(ko_faded_rows, has_header=True, rtl=False)],
        max_auto_detect_calls=1,
        jpeg_quality=70,
    )

    # 10. 2-page prose-only scanned Russian memo (ZERO tables anywhere -> detected_lang is None)
    memo_p1 = _render_prose_page(
        [
            "Сопроводительное письмо к финансовому отчету",
            "Настоящим подтверждаем получение всех первичных документов за квартал.",
            "В данном письме содержатся только общие пояснения и контактная информация.",
            "Табличные приложения и ведомости направлены отдельным пакетом файлов.",
        ],
        font_key="latin",
        rtl=False,
        tag="prose_only_ru_p1",
        skew_deg=1.0,
        page_label="1 / 2",
    )
    memo_p2 = _render_prose_page(
        [
            "Заключительные положения и реквизиты",
            "Все замечания принимаются в письменной форме в течение пяти рабочих дней.",
            "Благодарим за своевременное предоставление отчетности и сотрудничество.",
        ],
        font_key="latin",
        rtl=False,
        tag="prose_only_ru_p2",
        skew_deg=-0.85,
        page_label="2 / 2",
    )
    _record(
        "prose_only_no_tables_russian",
        "2-page scanned Russian memo with zero tables (0 Rec probes, detected_ocr_lang=None)",
        [memo_p1, memo_p2],
        expected_lang=None,
        expected_rtl=False,
        expected_table_count=0,
        expected_shapes=[],
        expected_pages=[],
        expected_substrings=[],
        expected_tables=[],
        max_auto_detect_calls=0,
    )

    # 11. Borderless whitespace-aligned scanned English table (no vertical/horizontal grid lines)
    bl_w, bl_h, bl_mx = 1480, 920, 100
    bl_paper = (248, 246, 241)
    bl_ink = (26, 28, 34)
    bl_img = Image.new("RGB", (bl_w, bl_h), bl_paper)
    bl_draw = ImageDraw.Draw(bl_img)
    bl_font = ImageFont.truetype(_find_font("latin"), 25)
    bl_meta = ImageFont.truetype(_find_font("latin"), 18)
    bl_title = ImageFont.truetype(_find_font("latin"), 22)
    _make_header_chrome(
        bl_draw,
        bl_w,
        bl_h,
        bl_mx,
        ref_code="BL-805-2026",
        page_label="1 / 1",
        meta_font=bl_meta,
        title_font=bl_title,
        ink_color=bl_ink,
        meta_color=(82, 86, 94),
    )
    bl_cols_x = (110, 560, 880, 1140)
    bl_rows = [
        ["Department", "Region", "Headcount", "Budget"],
        ["Engineering", "North", "42", "680000"],
        ["Operations", "Central", "28", "410000"],
        ["Marketing", "South", "19", "295000"],
        ["Support", "West", "31", "340000"],
        ["Finance", "East", "14", "225000"],
    ]
    for r_i, row in enumerate(bl_rows):
        y = 210 + r_i * 86
        for c_i, val in enumerate(row):
            bl_draw.text((bl_cols_x[c_i], y), val, fill=bl_ink, font=bl_font)
    bl_scan = _apply_scanner_effects(
        bl_img, tag="borderless_en", skew_deg=-0.95, paper_base=bl_paper
    )
    _record(
        "borderless_whitespace_english",
        "Unruled whitespace-aligned English scan (no grid lines -> borderless detector + auto OCR)",
        [bl_scan],
        expected_lang="en",
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(4, 5)],
        expected_pages=[[1]],
        expected_substrings=["Department", "Engineering", "Operations", "680000", "225000"],
        expected_tables=[_expected_table(bl_rows, has_header=True, rtl=False)],
        max_auto_detect_calls=1,
    )

    # 12. Duplex opposing-skew 2-page Greek scan (+2.4 deg / -2.1 deg, margin-shifted ADF)
    el_header = ["Όνομα Προϊόντος", "Κατηγορία", "Ποσότητα", "Σύνολο"]
    el_p1_data = [
        ["Φορητός Υπολογιστής", "Εξοπλισμός", "4", "3200"],
        ["Ασύρματο Πληκτρολόγιο", "Περιφερειακά", "10", "1800"],
        ["Οθόνη Γραφείου", "Εξοπλισμός", "5", "2400"],
    ]
    el_p2_data = [
        ["Εκτυπωτής Δικτύου", "Εξοπλισμός", "2", "1450"],
        ["Σταθμός Σύνδεσης", "Περιφερειακά", "6", "1260"],
        ["Ετήσια Υποστήριξη", "Υπηρεσίες", "1", "2500"],
    ]
    el_p1 = _render_single_table_page(
        [el_header, *el_p1_data],
        font_key="latin",
        rtl=False,
        tag="duplex_el_p1",
        skew_deg=2.4,
        margin_x=85,
        page_label="1 / 2",
    )
    el_p2 = _render_single_table_page(
        [el_header, *el_p2_data],
        font_key="latin",
        rtl=False,
        tag="duplex_el_p2",
        skew_deg=-2.1,
        margin_x=130,
        page_label="2 / 2",
    )
    _record(
        "duplex_opposing_skew_greek_2page",
        "Duplex 2-page Greek scan (+2.4/-2.1 deg) with shifted margins -> 1 merged CSV",
        [el_p1, el_p2],
        expected_lang="el",
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(4, 6)],
        expected_pages=[[1, 2]],
        expected_substrings=["Φορητός Υπολογιστής", "Πληκτρολόγιο", "Εκτυπωτής", "Υποστήριξη"],
        expected_tables=[
            _expected_table([el_header, *el_p1_data, *el_p2_data], has_header=True, rtl=False)
        ],
        max_auto_detect_calls=1,
    )

    # 13. Pure digital vector 3-page PDF: prose cover P1 -> vector table P2 + headerless cont P3
    dig_p2_rows = [
        ["Product", "Region", "Units", "Revenue"],
        ["Enterprise Suite", "North America", "145", "$290,000"],
        ["Cloud Connector", "Europe", "210", "$168,000"],
        ["Analytics Module", "Asia Pacific", "98", "$117,600"],
        ["Security Shield", "Latin America", "64", "$83,200"],
    ]
    dig_p3_rows = [
        ["Data Pipeline", "North America", "112", "$156,800"],
        ["Edge Gateway", "Europe", "87", "$95,700"],
        ["Audit Archive", "Asia Pacific", "53", "$63,600"],
    ]
    dig_p1 = "\n".join(
        [
            "BT 0.1 0.1 0.15 rg /F2 18 Tf 54 710 Td (Quarterly Revenue Summary Report) Tj ET",
            "BT 0.2 0.2 0.25 rg /F1 11 Tf 54 670 Td "
            "(This executive cover page contains narrative commentary only and zero tables.) Tj ET",
            "BT /F1 11 Tf 54 650 Td "
            "(Detailed regional revenue tables begin on page 2 and continue onto page 3.) Tj ET",
            "BT /F1 11 Tf 54 630 Td "
            "(All figures are reported in USD and reconciled against audited ledgers.) Tj ET",
        ]
    ).encode("ascii")
    dig_p2 = "\n".join(
        [
            "BT 0.1 0.1 0.15 rg /F2 13 Tf 54 725 Td (Section 1: Regional Product Revenue) Tj ET",
            *_vector_table_ops(
                dig_p2_rows,
                x_start=54.0,
                y_top=695.0,
                col_widths=(175.0, 145.0, 75.0, 110.0),
                has_header=True,
            ),
        ]
    ).encode("ascii")
    dig_p3 = "\n".join(
        [
            "BT 0.1 0.1 0.15 rg /F1 10 Tf 54 725 Td (Continued from previous page) Tj ET",
            *_vector_table_ops(
                dig_p3_rows,
                x_start=54.0,
                y_top=695.0,
                col_widths=(175.0, 145.0, 75.0, 110.0),
                has_header=False,
            ),
        ]
    ).encode("ascii")
    _record_raw(
        "digital_cover_then_multipage_tables",
        "Pure digital 3-page PDF: prose cover P1 -> vector table P2 + headerless cont P3 (0 OCR)",
        _build_vector_pdf_bytes([dig_p1, dig_p2, dig_p3]),
        page_count=3,
        expected_native_pages=3,
        expected_ocr_pages=0,
        expected_lang=None,
        expected_rtl=False,
        expected_table_count=1,
        expected_shapes=[(4, 7)],
        expected_pages=[[2, 3]],
        expected_substrings=[
            "Enterprise Suite",
            "Security Shield",
            "Data Pipeline",
            "Audit Archive",
            "$290,000",
        ],
        expected_tables=[
            _expected_table([*dig_p2_rows, *dig_p3_rows], has_header=True, rtl=False, exact=True)
        ],
        max_auto_detect_calls=0,
    )

    # 14. Pure digital vector 1-page PDF: 2 distinct tables + middle prose + signed numbers
    dig_t1_rows = [
        ["Account", "Budget", "Variance", "Delta"],
        ["Infrastructure", "$120,000", "-$4,250", "-3.5%"],
        ["Software Licenses", "$48,000", "+$1,800", "+3.8%"],
        ["Cloud Compute", "$95,000", "-$6,120", "-6.4%"],
    ]
    dig_t2_rows = [
        ["Department", "Lead", "Office"],
        ["Platform Eng", "Sarah Lin", "Austin"],
        ["Data Ops", "Marcus Weber", "Berlin"],
        ["FinOps", "Elena Rossi", "Milan"],
    ]
    dig_two_ops = "\n".join(
        [
            "BT 0.1 0.1 0.15 rg /F2 14 Tf 54 735 Td (Financial Variance & Team Directory) Tj ET",
            *_vector_table_ops(
                dig_t1_rows,
                x_start=54.0,
                y_top=705.0,
                col_widths=(175.0, 115.0, 115.0, 95.0),
                has_header=True,
            ),
            "BT 0.2 0.2 0.25 rg /F1 10 Tf 54 550 Td "
            "(Note: Approved variances above are reviewed weekly by the leads listed below.) Tj ET",
            *_vector_table_ops(
                dig_t2_rows,
                x_start=54.0,
                y_top=515.0,
                col_widths=(165.0, 175.0, 160.0),
                has_header=True,
            ),
        ]
    ).encode("ascii")
    _record_raw(
        "digital_two_tables_same_page_prose",
        "Pure digital 1-page PDF with 2 distinct tables, middle prose, and signed numbers (0 OCR)",
        _build_vector_pdf_bytes([dig_two_ops]),
        page_count=1,
        expected_native_pages=1,
        expected_ocr_pages=0,
        expected_lang=None,
        expected_rtl=False,
        expected_table_count=2,
        expected_shapes=[(4, 3), (3, 3)],
        expected_pages=[[1], [1]],
        expected_substrings=[
            "Infrastructure",
            "-$4,250",
            "+3.8%",
            "Sarah Lin",
            "Marcus Weber",
            "Milan",
        ],
        expected_tables=[
            _expected_table(dig_t1_rows, has_header=True, rtl=False, exact=True),
            _expected_table(dig_t2_rows, has_header=True, rtl=False, exact=True),
        ],
        max_auto_detect_calls=0,
    )

    # 15. Hybrid Bates-stamped Hebrew RTL scan (English vector stamp over tilted Hebrew JPEG scan)
    stamped_he_rows = [
        ["שם המוצר", "קטגוריה", "כמות", "סה״כ"],
        ["מחשב נייד משרדי", "מחשבים", "4", "12800"],
        ["מקלדת אלחוטית", "ציוד היקפי", "10", "1800"],
        ["שירות תמיכה שנתי", "שירותים", "2", "5000"],
    ]
    stamped_he_img = _render_single_table_page(
        stamped_he_rows,
        font_key="hebrew",
        rtl=True,
        tag="hybrid_bates_he",
        skew_deg=-2.1,
        page_label="1 / 1",
    )
    stamped_he_pdf = _build_stamped_scan_pdf_bytes(
        stamped_he_img, "CONFIDENTIAL - EXHIBIT B - BATES 004192"
    )
    _record_raw(
        "hybrid_stamped_hebrew_scan_bates",
        "Hybrid PDF: English vector Bates stamp over tilted Hebrew RTL scan (auto OCR -> 'he')",
        stamped_he_pdf,
        page_count=1,
        expected_native_pages=0,
        expected_ocr_pages=1,
        expected_lang="he",
        expected_rtl=True,
        expected_table_count=1,
        expected_shapes=[(4, 3)],
        expected_pages=[[1]],
        expected_substrings=["מחשב נייד", "מקלדת", "שירות תמיכה", "12800"],
        expected_tables=[_expected_table(stamped_he_rows, has_header=True, rtl=True)],
        max_auto_detect_calls=1,
    )

    # 16. Mixed PDF: Digital vector table on Page 1 + scanned Russian table on Page 2
    mixed_dig_rows = [
        ["Metric", "Q3", "Q4", "Change"],
        ["Active Users", "14,200", "18,950", "+33.5%"],
        ["Retention", "91.2%", "93.8%", "+2.6%"],
        ["Avg Latency", "420ms", "310ms", "-26.2%"],
    ]
    mixed_dig_p1 = _build_vector_pdf_bytes(
        [
            "\n".join(
                [
                    "BT 0.1 0.1 0.15 rg /F2 13 Tf 54 725 Td "
                    "(Executive KPI Summary - Digital Page 1) Tj ET",
                    *_vector_table_ops(
                        mixed_dig_rows,
                        x_start=54.0,
                        y_top=695.0,
                        col_widths=(165.0, 110.0, 110.0, 115.0),
                        has_header=True,
                    ),
                ]
            ).encode("ascii")
        ]
    )
    mixed_ru_rows = [
        ["Наименование товара", "Категория", "Кол-во", "Сумма"],
        ["Ноутбук офисный", "Техника", "4", "260000"],
        ["Монитор настольный", "Техника", "6", "171000"],
        ["Годовое обслуживание", "Услуги", "1", "45000"],
    ]
    mixed_ru_scan = _render_single_table_page(
        mixed_ru_rows,
        font_key="latin",
        rtl=False,
        tag="mixed_ru_p2",
        skew_deg=1.4,
        page_label="2 / 2",
    )
    ru_scan_buf = io.BytesIO()
    mixed_ru_scan.save(ru_scan_buf, format="PDF", resolution=200.0)
    mixed_pdf = _merge_pdf_bytes([mixed_dig_p1, ru_scan_buf.getvalue()])
    _record_raw(
        "hybrid_mixed_digital_p1_scanned_ru_p2",
        "Mixed PDF: digital English table P1 (native) + scanned Russian table P2 (auto -> 'ru')",
        mixed_pdf,
        page_count=2,
        expected_native_pages=1,
        expected_ocr_pages=1,
        expected_lang="ru",
        expected_rtl=False,
        expected_table_count=2,
        expected_shapes=[(4, 3), (4, 3)],
        expected_pages=[[1], [2]],
        expected_substrings=["Active Users", "+33.5%", "Ноутбук офисный", "обслуживание"],
        expected_tables=[
            _expected_table(mixed_dig_rows, has_header=True, rtl=False, exact=True),
            _expected_table(mixed_ru_rows, has_header=True, rtl=False, exact=False),
        ],
        max_auto_detect_calls=1,
    )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "generator": "scripts/generate_scenario_scan_fixtures.py",
                "scenario_count": len(manifest_items),
                "scenarios": manifest_items,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 16 realistic scanned, digital & hybrid PDF scenario fixtures."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-pngs", type=Path, default=None)
    args = parser.parse_args()

    items = build_all_scenarios(args.out_dir, preview_dir=args.preview_pngs)
    total_bytes = sum(int(i["size_bytes"]) for i in items)
    total_pages = sum(int(i["page_count"]) for i in items)
    print(
        f"Generated {len(items)} scenario fixture PDFs ({total_pages} pages total, "
        f"{total_bytes / (1024 * 1024):.2f} MiB) in {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
