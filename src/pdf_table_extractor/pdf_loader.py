"""Unified document loader for PDFs, single/multiple images, and image folders."""

from __future__ import annotations

import ctypes
import io
import math
import re
import struct
import threading
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

from pdf_table_extractor.models import OcrToken, PageImage, PdfMode
from pdf_table_extractor.preprocess import clean_cell_text

MIN_EMBEDDED_IMAGE_PX = 64
MIN_EMBEDDED_PAGE_COVERAGE = 0.08  # Ignore tiny logos/icons (< 8% of page area) on vector pages.
DEFAULT_MAX_PAGE_PIXELS = 85_000_000
DIGITAL_FAST_PATH_DPI = 200
TALL_IMAGE_MIN_ASPECT = 3.0
TALL_IMAGE_MIN_WIDTH = 400
MAX_VERTICAL_STRIPS_PER_PAGE = 25
_PDFIUM_LOCK = threading.RLock()
_PDFIUM_RENDER_LOCK = _PDFIUM_LOCK  # backward-compatible alias
_UC_CATEGORY = unicodedata.category
_MAX_COMPLEX_SCRIPT_WALK_OBJECTS = 50_000


def _is_unicode_combining_mark(ch: str) -> bool:
    """Return True if `ch` is a Unicode combining mark (Mn, Mc, or Me)."""
    return ord(ch) >= 0x0300 and _UC_CATEGORY(ch).startswith("M")


def _is_arabic_script_char(ch: str) -> bool:
    """Return True if `ch` belongs to an Arabic Unicode block."""
    v = ord(ch)
    return (
        0x0600 <= v <= 0x06FF
        or 0x0750 <= v <= 0x077F
        or 0x08A0 <= v <= 0x08FF
        or 0xFB50 <= v <= 0xFDFF
        or 0xFE70 <= v <= 0xFEFF
    )


def _is_complex_script_char(ch: str) -> bool:
    """Return True for combining marks and complex/RTL/Indic/SEA script letters."""
    v = ord(ch)
    if v < 0x0300:
        return False
    if _UC_CATEGORY(ch).startswith("M"):
        return True
    return ch.isalpha() and (
        0x0590 <= v <= 0x17FF
        or 0x1900 <= v <= 0x1AFF
        or 0xA800 <= v <= 0xAB2F
        or 0xFB50 <= v <= 0xFEFF
    )


def _norm_f32_bits(v: float) -> int:
    """Return canonical IEEE-754 float32 bit pattern (normalizing `-0.0` to `+0.0`)."""
    fv = float(v)
    if fv == 0.0:
        fv = 0.0
    try:
        return int(struct.unpack("<I", struct.pack("<f", fv))[0])
    except OverflowError:
        inf_v = math.copysign(float("inf"), fv)
        return int(struct.unpack("<I", struct.pack("<f", inf_v))[0])


@dataclass(frozen=True, slots=True)
class _TextObjSig:
    matrix_bits: tuple[int, int, int, int, int, int]
    bounds_bits: tuple[int, int, int, int] | None
    font_size_bits: int
    render_mode: int


@dataclass(frozen=True, slots=True)
class _Matrix2D:
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    e: float = 0.0
    f: float = 0.0

    def compose(self, child: _Matrix2D) -> _Matrix2D:
        return _Matrix2D(
            a=self.a * child.a + self.c * child.b,
            b=self.b * child.a + self.d * child.b,
            c=self.a * child.c + self.c * child.d,
            d=self.b * child.c + self.d * child.d,
            e=self.a * child.e + self.c * child.f + self.e,
            f=self.b * child.e + self.d * child.f + self.f,
        )

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )


@dataclass(frozen=True, slots=True)
class _PageAffine:
    x0: float
    y0: float
    ax: float
    ay: float
    bx: float
    by: float

    def map_point(self, px: float, py: float) -> tuple[float, float]:
        return (
            self.x0 + self.ax * px + self.bx * py,
            self.y0 + self.ay * px + self.by * py,
        )

    def map_quad_bounds(
        self, pts: Sequence[tuple[float, float]]
    ) -> tuple[float, float, float, float]:
        x1 = float("inf")
        y1 = float("inf")
        x2 = float("-inf")
        y2 = float("-inf")
        for px, py in pts:
            dx, dy = self.map_point(px, py)
            if dx < x1:
                x1 = dx
            if dy < y1:
                y1 = dy
            if dx > x2:
                x2 = dx
            if dy > y2:
                y2 = dy
        return (x1, y1, x2, y2)

    def map_rect(
        self, left: float, bottom: float, right: float, top: float
    ) -> tuple[float, float, float, float]:
        return self.map_quad_bounds([(left, bottom), (right, bottom), (right, top), (left, top)])

    def is_text_matrix_rotated(self, m: _Matrix2D) -> bool:
        sx = math.hypot(self.ax, self.bx)
        sy = math.hypot(self.ay, self.by)
        if sx > 1e-6 and sy > 1e-6:
            n_ax = self.ax / sx
            n_bx = self.bx / sx
            n_ay = self.ay / sy
            n_by = self.by / sy
            ma = abs(n_ax * m.a + n_bx * m.b)
            mb = abs(n_ay * m.a + n_by * m.b)
            mc = abs(n_ax * m.c + n_bx * m.d)
            md = abs(n_ay * m.c + n_by * m.d)
        else:
            ma = abs(m.a)
            mb = abs(m.b)
            mc = abs(m.c)
            md = abs(m.d)
        return (mb > ma * 1.1 and mb > 1e-4) or (mc > md * 1.1 and mc > 1e-4)


@dataclass(slots=True)
class _PaintTextMeta:
    sig: _TextObjSig
    dev_box: tuple[float, float, float, float] | None
    is_zero_area: bool
    is_rotated: bool
    eff_fs_px: float
    text: str


@dataclass(slots=True)
class _ComplexScriptTextHints:
    ghost_mark_sigs: set[_TextObjSig] = field(default_factory=set)
    cluster_extents: dict[_TextObjSig, tuple[float, float]] = field(default_factory=dict)
    suppress_gen_space_sigs: set[_TextObjSig] = field(default_factory=set)

    def is_empty(self) -> bool:
        return (
            not self.ghost_mark_sigs
            and not self.cluster_extents
            and not self.suppress_gen_space_sigs
        )


@dataclass(frozen=True, slots=True)
class _DecodedPdfChar:
    ch: str
    bounds: tuple[float, float, float, float] | None
    cluster_extent: tuple[_TextObjSig, float, float] | None = None


def _inspect_text_obj_locked(
    tobj: Any,
    *,
    render_mode: int | None = None,
) -> tuple[_TextObjSig, _Matrix2D, tuple[float, float, float, float] | None, float]:
    """Query matrix, bounds, font size, and signature for a PDFium text object in one pass."""
    mat = pdfium_c.FS_MATRIX()
    if pdfium_c.FPDFPageObj_GetMatrix(tobj, ctypes.byref(mat)):
        obj_mat = _Matrix2D(
            float(mat.a),
            float(mat.b),
            float(mat.c),
            float(mat.d),
            float(mat.e),
            float(mat.f),
        )
        matrix_bits = (
            _norm_f32_bits(mat.a),
            _norm_f32_bits(mat.b),
            _norm_f32_bits(mat.c),
            _norm_f32_bits(mat.d),
            _norm_f32_bits(mat.e),
            _norm_f32_bits(mat.f),
        )
    else:
        obj_mat = _Matrix2D()
        matrix_bits = (0, 0, 0, 0, 0, 0)
    c_l = ctypes.c_float()
    c_b = ctypes.c_float()
    c_r = ctypes.c_float()
    c_t = ctypes.c_float()
    if pdfium_c.FPDFPageObj_GetBounds(
        tobj, ctypes.byref(c_l), ctypes.byref(c_b), ctypes.byref(c_r), ctypes.byref(c_t)
    ):
        bounds_rect: tuple[float, float, float, float] | None = (
            float(c_l.value),
            float(c_b.value),
            float(c_r.value),
            float(c_t.value),
        )
        bounds_bits: tuple[int, int, int, int] | None = (
            _norm_f32_bits(c_l.value),
            _norm_f32_bits(c_b.value),
            _norm_f32_bits(c_r.value),
            _norm_f32_bits(c_t.value),
        )
    else:
        bounds_rect = None
        bounds_bits = None
    c_fs = ctypes.c_float()
    fs_val = (
        float(c_fs.value) if pdfium_c.FPDFTextObj_GetFontSize(tobj, ctypes.byref(c_fs)) else 0.0
    )
    eff_rm = (
        render_mode
        if render_mode is not None
        else int(pdfium_c.FPDFTextObj_GetTextRenderMode(tobj))
    )
    sig = _TextObjSig(
        matrix_bits=matrix_bits,
        bounds_bits=bounds_bits,
        font_size_bits=_norm_f32_bits(fs_val),
        render_mode=eff_rm,
    )
    return sig, obj_mat, bounds_rect, max(0.0, fs_val)


def _text_obj_sig_locked(tobj: Any) -> _TextObjSig:
    """Compute structural signature for a PDFium text object; caller must hold `_PDFIUM_LOCK`."""
    return _inspect_text_obj_locked(tobj)[0]


def _analyze_complex_script_text_objects(
    entries: Sequence[_PaintTextMeta],
    all_sig_counts: dict[_TextObjSig, int] | None = None,
) -> _ComplexScriptTextHints:
    """Analyze text objects to suppress stacked mark ghosts and fix continuation clusters."""
    hints = _ComplexScriptTextHints()
    if not entries:
        return hints

    if all_sig_counts is not None:
        sig_counts = all_sig_counts
    else:
        sig_counts = {}
        for m in entries:
            sig_counts[m.sig] = sig_counts.get(m.sig, 0) + 1

    # 1. Suppress floating combining-mark ghost objects (including stacked vowel + tone marks)
    #    that duplicate a base glyph's /ActualText string (common in Chromium/Skia Thai PDFs).
    n_entries = len(entries)
    i = 0
    while i < n_entries:
        first = entries[i]
        ta = first.text.strip()
        first_box = first.dev_box
        if (
            first_box is None
            or first.is_zero_area
            or first.is_rotated
            or not ta
            or not any(_is_unicode_combining_mark(ch) for ch in ta)
        ):
            i += 1
            continue
        env_x1 = first_box[0]
        env_x2 = first_box[2]
        end = i + 1
        while end < n_entries:
            nxt = entries[end]
            if nxt.is_zero_area or nxt.is_rotated or nxt.text.strip() != ta:
                break
            nb = nxt.dev_box
            if nb is None:
                break
            env_w = max(0.0, env_x2 - env_x1)
            nw = max(0.0, nb[2] - nb[0])
            min_w = min(env_w, nw)
            ov_x = min(env_x2, nb[2]) - max(env_x1, nb[0])
            if min_w <= 0.0 or ov_x < 0.40 * min_w:
                break
            env_x1 = min(env_x1, nb[0])
            env_x2 = max(env_x2, nb[2])
            end += 1
        if end - i >= 2:
            group = entries[i:end]
            anchor_idx = 0
            anchor_h = -1.0
            for idx_in_grp, item in enumerate(group):
                ih = (
                    max(0.0, item.dev_box[3] - item.dev_box[1]) if item.dev_box is not None else 0.0
                )
                if ih >= anchor_h:
                    anchor_h = ih
                    anchor_idx = idx_in_grp
            anchor = group[anchor_idx]
            ab = anchor.dev_box
            if ab is not None:
                aw = max(0.0, ab[2] - ab[0])
                ah = max(0.0, ab[3] - ab[1])
                if aw > 0.0 and ah > 0.0:
                    for g_idx, cand in enumerate(group):
                        if g_idx == anchor_idx or sig_counts.get(cand.sig) != 1:
                            continue
                        cb = cand.dev_box
                        if cb is None:
                            continue
                        if (
                            anchor.eff_fs_px > 0.0
                            and cand.eff_fs_px > 0.0
                            and max(anchor.eff_fs_px, cand.eff_fs_px)
                            > 1.25 * min(anchor.eff_fs_px, cand.eff_fs_px)
                        ):
                            continue
                        cw = max(0.0, cb[2] - cb[0])
                        ch = max(0.0, cb[3] - cb[1])
                        min_w = min(aw, cw)
                        ov_x = min(ab[2], cb[2]) - max(ab[0], cb[0])
                        gap_y = max(0.0, max(ab[1], cb[1]) - min(ab[3], cb[3]))
                        if (
                            min_w > 0.0
                            and ov_x >= 0.40 * min_w
                            and ch <= 0.55 * ah
                            and gap_y <= 0.85 * ah
                        ):
                            hints.ghost_mark_sigs.add(cand.sig)
        i = end

    # 2. Reconcile multi-glyph complex-script /ActualText clusters where Chromium/Skia emits
    #    empty-text continuation glyphs after the leading glyph, causing PDFium to underestimate
    #    the cluster's right edge and synthesize spurious spaces inside words.
    for k in range(n_entries):
        obj = entries[k]
        if (
            obj.is_zero_area
            or obj.is_rotated
            or obj.sig in hints.ghost_mark_sigs
            or sig_counts.get(obj.sig) != 1
        ):
            continue
        base_box = obj.dev_box
        if base_box is None:
            continue
        trimmed = obj.text.strip()
        if (
            not trimmed
            or any(c.isspace() for c in trimmed)
            or not any(_is_complex_script_char(c) for c in trimmed)
        ):
            continue
        base_h = max(1.0, base_box[3] - base_box[1])
        fs_px = max(obj.eff_fs_px, base_h, 2.0)
        base_y1 = base_box[1]
        base_y2 = base_box[3]
        base_cy = 0.5 * (base_y1 + base_y2)
        cluster_x1 = base_box[0]
        cluster_x2 = base_box[2]

        j = k + 1
        while j < n_entries:
            cont = entries[j]
            if cont.is_zero_area or cont.is_rotated or cont.text != "":
                break
            cb = cont.dev_box
            if cb is None:
                break
            cont_cy = 0.5 * (cb[1] + cb[3])
            gap_y = max(0.0, max(cb[1], base_y1) - min(cb[3], base_y2))
            if abs(cont_cy - base_cy) > 1.2 * fs_px and gap_y > 0.8 * fs_px:
                break
            if cb[0] > cluster_x2 + 0.35 * fs_px or cb[2] < cluster_x1 - 0.35 * fs_px:
                break
            cluster_x1 = min(cluster_x1, cb[0])
            cluster_x2 = max(cluster_x2, cb[2])
            j += 1

        if j > k + 1:
            hints.cluster_extents[obj.sig] = (cluster_x1, cluster_x2)
            if j < n_entries:
                after = entries[j]
                if (
                    not after.is_zero_area
                    and not after.is_rotated
                    and after.text.strip()
                    and after.dev_box is not None
                ):
                    ab = after.dev_box
                    after_cy = 0.5 * (ab[1] + ab[3])
                    eff_fs = max(fs_px, after.eff_fs_px, max(1.0, ab[3] - ab[1]))
                    gap_x = ab[0] - cluster_x2
                    if abs(after_cy - base_cy) <= 0.85 * eff_fs and (
                        -0.50 * eff_fs <= gap_x < 0.22 * eff_fs
                    ):
                        hints.suppress_gen_space_sigs.add(obj.sig)

    return hints


def _collect_complex_script_hints_locked(
    page: pdfium.PdfPage,
    textpage: Any,
    affine: _PageAffine,
    img_w: int,
    img_h: int,
) -> _ComplexScriptTextHints:
    """Walk visible PDF text objects (including Form XObjects) to build complex-script hints."""
    if not hasattr(page, "raw") or not hasattr(textpage, "raw"):
        return _ComplexScriptTextHints()
    if not all(
        hasattr(pdfium_c, fn)
        for fn in (
            "FPDFPage_CountObjects",
            "FPDFPage_GetObject",
            "FPDFPageObj_GetType",
            "FPDFPageObj_GetBounds",
            "FPDFPageObj_GetMatrix",
            "FPDFTextObj_GetFontSize",
            "FPDFTextObj_GetTextRenderMode",
            "FPDFTextObj_GetText",
            "FPDFFormObj_CountObjects",
            "FPDFFormObj_GetObject",
        )
    ):
        return _ComplexScriptTextHints()

    page_raw = page.raw
    tp_raw = textpage.raw
    get_type = pdfium_c.FPDFPageObj_GetType
    get_matrix = pdfium_c.FPDFPageObj_GetMatrix
    get_render_mode = pdfium_c.FPDFTextObj_GetTextRenderMode
    get_obj_text = pdfium_c.FPDFTextObj_GetText
    get_is_active = getattr(pdfium_c, "FPDFPageObj_GetIsActive", None)
    form_count = pdfium_c.FPDFFormObj_CountObjects
    form_get = pdfium_c.FPDFFormObj_GetObject
    page_count = pdfium_c.FPDFPage_CountObjects
    page_get = pdfium_c.FPDFPage_GetObject
    obj_type_text = int(pdfium_c.FPDF_PAGEOBJ_TEXT)
    obj_type_form = int(pdfium_c.FPDF_PAGEOBJ_FORM)
    render_invisible = int(getattr(pdfium_c, "FPDF_TEXTRENDERMODE_INVISIBLE", 3))

    px_scale = 0.5 * (math.hypot(affine.ax, affine.ay) + math.hypot(affine.bx, affine.by))
    f_img_w = float(img_w)
    f_img_h = float(img_h)
    visited = 0
    truncated = False
    sig_counts: dict[_TextObjSig, int] = {}
    out: list[_PaintTextMeta] = []

    c_active = ctypes.c_int()
    fs_mat = pdfium_c.FS_MATRIX()

    def _walk(
        container: Any,
        *,
        is_form: bool,
        transform: _Matrix2D,
        depth: int,
    ) -> None:
        nonlocal visited, truncated
        if depth > 12:
            truncated = True
            return
        count = int(form_count(container) if is_form else page_count(container))
        for idx in range(count):
            if visited >= _MAX_COMPLEX_SCRIPT_WALK_OBJECTS:
                truncated = True
                return
            visited += 1
            obj = form_get(container, idx) if is_form else page_get(container, idx)
            if not obj:
                continue
            if get_is_active is not None:
                c_active.value = 1
                if get_is_active(obj, ctypes.byref(c_active)) and c_active.value == 0:
                    continue
            otype = int(get_type(obj))
            if otype == obj_type_form:
                if get_matrix(obj, ctypes.byref(fs_mat)):
                    fmat = _Matrix2D(
                        float(fs_mat.a),
                        float(fs_mat.b),
                        float(fs_mat.c),
                        float(fs_mat.d),
                        float(fs_mat.e),
                        float(fs_mat.f),
                    )
                else:
                    fmat = _Matrix2D()
                child_xform = transform.compose(fmat) if is_form else fmat
                _walk(obj, is_form=True, transform=child_xform, depth=depth + 1)
                if truncated:
                    return
            elif otype == obj_type_text:
                rm = int(get_render_mode(obj))
                if rm == render_invisible:
                    continue
                sig, obj_mat, bounds_rect, unscaled_fs = _inspect_text_obj_locked(
                    obj, render_mode=rm
                )
                sig_counts[sig] = sig_counts.get(sig, 0) + 1
                if bounds_rect is None:
                    continue
                left, bottom, right, top = bounds_rect
                if is_form:
                    corners = (
                        transform.map_point(left, bottom),
                        transform.map_point(right, bottom),
                        transform.map_point(right, top),
                        transform.map_point(left, top),
                    )
                    dx1, dy1, dx2, dy2 = affine.map_quad_bounds(corners)
                else:
                    dx1, dy1, dx2, dy2 = affine.map_rect(left, bottom, right, top)
                if (
                    not math.isfinite(dx1)
                    or not math.isfinite(dy1)
                    or not math.isfinite(dx2)
                    or not math.isfinite(dy2)
                    or dx2 < 0.0
                    or dy2 < 0.0
                    or dx1 > f_img_w
                    or dy1 > f_img_h
                ):
                    continue
                is_zero_area = (dx2 - dx1) <= 0.25 or (dy2 - dy1) <= 0.25
                full_mat = transform.compose(obj_mat) if is_form else obj_mat
                is_rotated = affine.is_text_matrix_rotated(full_mat)
                fs_pt = unscaled_fs * max(1e-4, math.hypot(full_mat.c, full_mat.d))
                raw_fs = fs_pt * px_scale
                eff_fs_px = raw_fs if math.isfinite(raw_fs) else 0.0
                dev_box = None if is_zero_area else (dx1, dy1, dx2, dy2)
                needed = int(get_obj_text(obj, tp_raw, None, 0))
                if needed > 2:
                    buf = (ctypes.c_ushort * ((needed + 1) // 2))()
                    got = int(get_obj_text(obj, tp_raw, buf, needed))
                    raw_b = bytes(buf)[: min(got, needed) & ~1]
                    if raw_b.endswith(b"\x00\x00"):
                        raw_b = raw_b[:-2]
                    text = raw_b.decode("utf-16-le", errors="replace")
                else:
                    text = ""
                out.append(
                    _PaintTextMeta(
                        sig=sig,
                        dev_box=dev_box,
                        is_zero_area=is_zero_area,
                        is_rotated=is_rotated,
                        eff_fs_px=eff_fs_px,
                        text=text,
                    )
                )

    _walk(page_raw, is_form=False, transform=_Matrix2D(), depth=0)
    if truncated:
        return _ComplexScriptTextHints()
    return _analyze_complex_script_text_objects(out, sig_counts)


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
    head = bytes(data[:1024])
    if head.lstrip().startswith(b"%PDF-"):
        return True
    if _looks_like_image_bytes(head):
        return False
    return b"%PDF-" in head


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


def _open_pdf_document(
    pdf_source: str | Path | bytes | bytearray,
    *,
    password: str | None = None,
) -> pdfium.PdfDocument:
    """Open a PDF document via PDFium, raising clean ValueError on corrupt/encrypted files."""
    try:
        if isinstance(pdf_source, (bytes, bytearray)):
            raw_bytes = bytes(pdf_source)
            with _PDFIUM_LOCK:
                if password is None:
                    return pdfium.PdfDocument(raw_bytes)
                return pdfium.PdfDocument(raw_bytes, password=password)
        path = Path(pdf_source)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        path_str = str(path)
        with _PDFIUM_LOCK:
            if password is None:
                return pdfium.PdfDocument(path_str)
            return pdfium.PdfDocument(path_str, password=password)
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
    """Convert any PIL image to opaque RGB, compositing transparency onto white.

    Uses single-canvas RGB `paste(..., mask=alpha)` instead of allocating multiple full-size
    RGBA intermediate buffers via `Image.alpha_composite`, cutting peak RAM ~50% on large PNGs.
    Downscales 16-bit/integer grayscale modes (`I;16*`, `I`) cleanly to 8-bit `"L"` before
    converting to `"RGB"` so mid-gray pixels are not clamped to white.
    """
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA", "PA", "RGBa") or (img.mode == "P" and "transparency" in img.info):
        rgba = img if img.mode == "RGBA" else img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode.startswith("I;16") or img.mode == "I":
        arr = np.asarray(img)
        if img.mode.startswith("I;16"):
            if np.issubdtype(arr.dtype, np.signedinteger):
                arr8 = (np.clip(arr, 0, 65535).astype(np.uint16) >> 8).astype(np.uint8)
            else:
                arr8 = (arr.astype(np.uint16) >> 8).astype(np.uint8)
        else:
            arr_i = arr.astype(np.int64)
            max_val = int(np.max(arr_i)) if arr_i.size > 0 else 0
            if max_val <= 255:
                arr8 = np.clip(arr_i, 0, 255).astype(np.uint8)
            elif max_val <= 65535:
                arr8 = (np.clip(arr_i, 0, 65535) >> 8).astype(np.uint8)
            else:
                arr8 = np.clip(
                    np.rint(np.clip(arr_i, 0, None) * (255.0 / float(max_val))),
                    0,
                    255,
                ).astype(np.uint8)
        return Image.fromarray(arr8, mode="L").convert("RGB")
    return img.convert("RGB")


def _exif_orientation(img: Image.Image) -> int:
    """Read EXIF orientation tag (274) cheaply without decoding image pixel buffers."""
    try:
        raw = img.getexif().get(274, 1)
        return int(raw) if isinstance(raw, int) else 1
    except Exception:
        return 1


def _apply_exif_transpose(img: Image.Image) -> Image.Image:
    """Apply EXIF rotation/mirroring only when orientation != 1 (avoids redundant copies)."""
    if _exif_orientation(img) not in (2, 3, 4, 5, 6, 7, 8):
        return img
    return ImageOps.exif_transpose(img)


def _is_tall_scrolling_shape(width: int, height: int, max_image_dimension: int | None) -> bool:
    """Return True when a tall image (e.g. scrolling screenshot) should be sliced vertically
    rather than uniformly downscaled to `max_image_dimension` (which would crush text width).
    """
    if max_image_dimension is None or max_image_dimension <= 0:
        return False
    return (
        width >= TALL_IMAGE_MIN_WIDTH
        and height > max_image_dimension
        and (height / float(width)) >= TALL_IMAGE_MIN_ASPECT
    )


def _draft_jpeg_if_oversized(img: Image.Image, max_image_dimension: int | None) -> None:
    """Request libjpeg DCT 1/2, 1/4, or 1/8 pre-scaling BEFORE pixel allocation on large JPEGs.

    On 48-200 MP phone camera photos this shrinks decoded memory by 4x-16x before EXIF transpose
    and final anti-aliased OpenCV `INTER_AREA` downscaling.
    """
    if max_image_dimension is None or max_image_dimension <= 0:
        return
    if getattr(img, "format", None) != "JPEG" or not hasattr(img, "draft"):
        return
    w, h = img.size
    if w <= 0 or h <= 0:
        return
    orient = _exif_orientation(img)
    eff_w, eff_h = (h, w) if orient in (5, 6, 7, 8) else (w, h)
    if _is_tall_scrolling_shape(eff_w, eff_h, max_image_dimension):
        if eff_w <= max_image_dimension:
            return
        ratio = max_image_dimension / float(eff_w)
    else:
        longest = max(w, h)
        if longest <= max_image_dimension:
            return
        ratio = max_image_dimension / float(longest)
    target_w = max(1, int(w * ratio))
    target_h = max(1, int(h * ratio))
    img.draft("RGB", (target_w, target_h))


def _downscale_if_oversized(img: Image.Image, max_image_dimension: int | None) -> Image.Image:
    """Proportionally downscale oversized raw raster images to cap their longest side."""
    if max_image_dimension is None or max_image_dimension <= 0:
        return img
    w, h = img.size
    longest = max(w, h)
    if longest <= max_image_dimension:
        return img
    scale = max_image_dimension / float(longest)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    # OpenCV INTER_AREA is ~3x faster than Pillow LANCZOS on 12-48MP photos and avoids aliasing.
    resized = cv2.resize(np.asarray(img), (new_w, new_h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(resized)


def _find_vertical_cut_y(img: Image.Image, y_lo: int, y_hi: int, y_target: int) -> int:
    """Find the cleanest horizontal inter-row gutter in `[y_lo, y_hi)` near `y_target`.

    Minimizes smoothed horizontal gradient energy: blank white/shaded gutters and solid
    horizontal rules have near-zero horizontal gradient, while rows intersecting text glyphs
    have high horizontal gradient. Picks the center of the quietest contiguous run nearest
    `y_target` so cuts stay well clear of text baselines and ascenders.
    """
    band = img.crop((0, y_lo, img.width, y_hi)).convert("L")
    arr = np.asarray(band, dtype=np.int16)
    if arr.shape[0] <= 1 or arr.shape[1] <= 1:
        return max(y_lo, min(y_hi - 1, y_target))

    row_energy = np.abs(np.diff(arr, axis=1)).sum(axis=1, dtype=np.int64)
    if row_energy.size >= 5:
        kernel = np.ones(5, dtype=np.int64)
        smooth = np.convolve(row_energy, kernel, mode="same")
        smooth[0] = int(row_energy[:3].sum()) * 5 // 3
        smooth[-1] = int(row_energy[-3:].sum()) * 5 // 3
    else:
        smooth = row_energy

    min_e = int(np.min(smooth))
    # Allow slight noise tolerance (e.g. a few vertical gridline crossings) so we center cuts
    # inside the inter-row gutter rather than hugging a single noisy pixel.
    tol = min_e + max(256, img.width * 2)
    quiet = smooth <= tol
    target_rel = y_target - y_lo

    best_mid = int(np.argmin(smooth))
    best_dist = abs(best_mid - target_rel)
    best_len = 0
    idx = 0
    n = int(quiet.size)
    while idx < n:
        if not quiet[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and quiet[idx]:
            idx += 1
        end = idx - 1
        mid = (start + end) // 2
        run_len = end - start + 1
        dist = abs(mid - target_rel)
        # Prefer wider quiet gutters (>= 3px) and break ties by proximity to y_target.
        if (run_len >= 3 and best_len < 3) or (
            (run_len >= 3) == (best_len >= 3)
            and (dist < best_dist or (dist == best_dist and run_len > best_len))
        ):
            best_mid = mid
            best_dist = dist
            best_len = run_len

    return y_lo + best_mid


def _split_tall_rgb_image(
    rgb: Image.Image,
    max_image_dimension: int,
    *,
    max_strips: int | None = None,
) -> list[Image.Image]:
    """Slice a tall scrolling screenshot into page-proportioned vertical strips at row gaps."""
    w, h = rgb.size
    if w > max_image_dimension:
        scale = max_image_dimension / float(w)
        new_w = max_image_dimension
        new_h = max(1, round(h * scale))
        rgb = Image.fromarray(
            cv2.resize(np.asarray(rgb), (new_w, new_h), interpolation=cv2.INTER_AREA)
        )
        w, h = rgb.size

    strip_cap = MAX_VERTICAL_STRIPS_PER_PAGE
    if max_strips is not None:
        strip_cap = min(strip_cap, max_strips)
    min_possible_strips = (h + max_image_dimension - 1) // max_image_dimension
    if strip_cap <= 0 or min_possible_strips > strip_cap:
        raise ValueError(
            f"Tall image ({w}×{h} px) requires at least {min_possible_strips} vertical strips, "
            f"exceeding limit ({max(0, strip_cap)} strips / max_pages)."
        )

    # Aim for A4-like portrait proportions (~1.45x width) clamped to [1600, max_image_dimension].
    target_h = min(max_image_dimension, max(1600, int(round(w * 1.45))))
    # If the preferred strip height would overshoot strip_cap while max_image_dimension fits,
    # stretch target_h smoothly so the whole tall screenshot still succeeds cleanly.
    if (h + target_h - 1) // target_h > strip_cap:
        target_h = min(max_image_dimension, (h + strip_cap - 1) // strip_cap)

    strips: list[Image.Image] = []
    y = 0
    while y < h:
        remaining = h - y
        if remaining <= max_image_dimension and (
            remaining <= int(target_h * 1.25) or len(strips) + 1 >= strip_cap
        ):
            strips.append(rgb.crop((0, y, w, h)))
            break
        if len(strips) + 1 >= strip_cap:
            raise ValueError(
                f"Tall image ({w}×{h} px) exceeds vertical strip limit "
                f"({strip_cap} strips / max_pages)."
            )
        min_cut_for_cap = h - (strip_cap - len(strips) - 1) * max_image_dimension
        y_target = min(h, max(y + target_h, min_cut_for_cap))
        margin = min(320, max(80, target_h // 5))
        y_lo = max(y + 400, y_target - margin, min_cut_for_cap)
        y_hi = min(h - 200, y + max_image_dimension, y_target + margin)
        if y_hi > y_lo + 4:
            y_cut = _find_vertical_cut_y(rgb, y_lo, y_hi, y_target)
        else:
            y_cut = min(h, y + max_image_dimension)
        strips.append(rgb.crop((0, y, w, y_cut)))
        y = y_cut

    return strips


def _owned_opaque_rgb_pages(
    img: Image.Image,
    max_image_dimension: int | None,
    *,
    max_strips: int | None = None,
) -> list[Image.Image]:
    """Decode to detached opaque RGB image(s), pre-scaling large JPEGs and vertically slicing
    tall scrolling screenshots so text width stays readable for OCR and layout detection.
    """
    _draft_jpeg_if_oversized(img, max_image_dimension)
    raw = _to_opaque_rgb(_apply_exif_transpose(img))
    if (
        max_image_dimension is not None
        and max_image_dimension > 0
        and _is_tall_scrolling_shape(raw.width, raw.height, max_image_dimension)
    ):
        return _split_tall_rgb_image(raw, max_image_dimension, max_strips=max_strips)
    scaled = _downscale_if_oversized(raw, max_image_dimension)
    return [scaled if scaled is not img else raw.copy()]


def _owned_opaque_rgb(img: Image.Image, max_image_dimension: int | None) -> Image.Image:
    """Convert to detached opaque RGB, downscaling oversized frames before copying."""
    _draft_jpeg_if_oversized(img, max_image_dimension)
    raw = _to_opaque_rgb(_apply_exif_transpose(img))
    scaled = _downscale_if_oversized(raw, max_image_dimension)
    return scaled if scaled is not img else raw.copy()


def _bitmap_to_owned_rgb(bitmap: pdfium.PdfBitmap) -> Image.Image:
    """Extract an independent opaque RGB PIL image from a PDFium bitmap with minimal copies."""
    raw_pil: Image.Image = bitmap.to_pil()
    if raw_pil.mode == "RGB":
        # Pillow's raw BGR decoder already copies pixels into a fresh PIL buffer; only modes
        # that may share PDFium's raw buffer need an explicit .copy() before bitmap.close().
        return raw_pil.copy() if getattr(bitmap, "mode", None) in ("RGB", "RGBX") else raw_pil
    return _to_opaque_rgb(raw_pil)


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
    max_image_dimension: int | None = None,
    max_strips: int | None = None,
    pixel_counter: list[int] | None = None,
) -> list[tuple[int, Image.Image]]:
    """Load opaque RGB frame(s) from an image path, raw bytes, or PIL Image (handles EXIF & TIFF).

    When `frame_indices` (0-based) is provided, only matching frames are decoded into memory.
    Returns `(zero_based_frame_index, rgb_image)` pairs.
    """
    acc_pixels = pixel_counter[0] if pixel_counter is not None else accumulated_pixels
    if isinstance(source, Image.Image):
        if frame_indices is not None and 0 not in frame_indices:
            return []
        acc_pixels = _check_pixel_budget(
            source.width,
            source.height,
            page_number=1,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=acc_pixels,
            max_total_pixels=max_total_pixels,
        )
        if pixel_counter is not None:
            pixel_counter[0] = acc_pixels
        if max_strips is not None and max_strips <= 0:
            raise ValueError("Image exceeds vertical strip limit (0 strips / max_pages).")
        return [
            (0, strip)
            for strip in _owned_opaque_rgb_pages(source, max_image_dimension, max_strips=max_strips)
        ]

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
    emitted_strips = 0
    try:
        with cm as im:
            n_frames = max(1, int(getattr(im, "n_frames", 1)))
            if frame_indices is not None and n_frames > 1:
                selected_idxs = sorted(i for i in frame_indices if 0 <= i < n_frames)
                for pos, idx in enumerate(selected_idxs):
                    im.seek(idx)
                    acc_pixels = _check_pixel_budget(
                        im.width,
                        im.height,
                        page_number=idx + 1,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=acc_pixels,
                        max_total_pixels=max_total_pixels,
                    )
                    if pixel_counter is not None:
                        pixel_counter[0] = acc_pixels
                    remaining_frames = len(selected_idxs) - pos - 1
                    frame_strip_budget = (
                        max_strips - emitted_strips - remaining_frames
                        if max_strips is not None
                        else None
                    )
                    if frame_strip_budget is not None and frame_strip_budget <= 0:
                        raise ValueError(
                            f"Image exceeds vertical strip limit ({max_strips} strips / max_pages)."
                        )
                    strips = _owned_opaque_rgb_pages(
                        im, max_image_dimension, max_strips=frame_strip_budget
                    )
                    emitted_strips += len(strips)
                    for strip in strips:
                        frames.append((idx, strip))
            else:
                selected_count = (
                    sum(1 for idx in range(n_frames) if idx in frame_indices)
                    if frame_indices is not None
                    else n_frames
                )
                seen_selected = 0
                for idx, frame in enumerate(ImageSequence.Iterator(im)):
                    if frame_indices is not None and idx not in frame_indices:
                        continue
                    seen_selected += 1
                    acc_pixels = _check_pixel_budget(
                        frame.width,
                        frame.height,
                        page_number=idx + 1,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=acc_pixels,
                        max_total_pixels=max_total_pixels,
                    )
                    if pixel_counter is not None:
                        pixel_counter[0] = acc_pixels
                    remaining_frames = max(0, selected_count - seen_selected)
                    frame_strip_budget = (
                        max_strips - emitted_strips - remaining_frames
                        if max_strips is not None
                        else None
                    )
                    if frame_strip_budget is not None and frame_strip_budget <= 0:
                        raise ValueError(
                            f"Image exceeds vertical strip limit ({max_strips} strips / max_pages)."
                        )
                    # Detach pixels before closing the underlying file handle.
                    strips = _owned_opaque_rgb_pages(
                        frame, max_image_dimension, max_strips=frame_strip_budget
                    )
                    emitted_strips += len(strips)
                    for strip in strips:
                        frames.append((idx, strip))
    except ValueError:
        raise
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
    with _PDFIUM_LOCK:
        return _extract_native_pdf_tokens_locked(page, img_w, img_h)


def _is_usable_cmap_counts(non_ws_count: int, garbled: int, unmapped: int) -> bool:
    """Return True if a page's CMap character counts are clean enough for native text."""
    if non_ws_count < 3:
        return False
    if unmapped >= 3:
        return ((garbled + unmapped) / (non_ws_count + unmapped)) <= 0.15
    return (garbled / non_ws_count) <= 0.15


def _scan_textpage_unicodes_locked(
    textpage: Any,
    *,
    collect_chars: bool,
) -> tuple[list[tuple[int, str]], int, int, int]:
    """Scan `FPDFText_GetUnicode` 1-to-1 with char indices; caller must hold `_PDFIUM_LOCK`."""
    n_chars = int(textpage.count_chars())
    if n_chars < 3:
        return [], 0, 0, 0

    tp_raw = getattr(textpage, "raw", textpage)
    get_unicode = pdfium_c.FPDFText_GetUnicode
    indexed_chars: list[tuple[int, str]] = []
    non_ws_count = 0
    garbled = 0
    unmapped = 0
    raw_idx = 0
    while raw_idx < n_chars:
        cp = int(get_unicode(tp_raw, raw_idx))
        if cp == 0 or cp > 0x10FFFF or (0 < cp < 32 and cp not in (9, 10, 12, 13)):
            if collect_chars:
                indexed_chars.append((raw_idx, "\x00"))
            unmapped += 1
            raw_idx += 1
            continue
        if 0xD800 <= cp <= 0xDBFF and raw_idx + 1 < n_chars:
            cp2 = int(get_unicode(tp_raw, raw_idx + 1))
            if 0xDC00 <= cp2 <= 0xDFFF:
                combined = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00)
                ch = chr(combined)
                if collect_chars:
                    indexed_chars.append((raw_idx, ch))
                if not ch.isspace():
                    non_ws_count += 1
                raw_idx += 2
                continue
        if 0xD800 <= cp <= 0xDFFF:
            raw_idx += 1
            continue
        ch = chr(cp)
        if collect_chars:
            indexed_chars.append((raw_idx, ch))
        if not ch.isspace():
            non_ws_count += 1
            if cp == 0xFFFD or 0xE000 <= cp <= 0xF8FF:
                garbled += 1
        raw_idx += 1

    return indexed_chars, non_ws_count, garbled, unmapped


def _assemble_native_pdf_tokens(
    decoded: Sequence[_DecodedPdfChar],
    img_w: int,
    img_h: int,
    x0: float,
    y0: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> tuple[OcrToken, ...]:
    """Assemble decoded PDF characters with page-space boxes into pixel-space `OcrToken` words."""
    words: list[OcrToken] = []
    cur_chars: list[str] = []
    cur_box: list[float] | None = None
    prev_raw_box: tuple[float, float, float, float] | None = None
    cur_dir = 0  # 0 = undecided, +1 = LTR, -1 = RTL
    pending_extent: tuple[_TextObjSig, float, float] | None = None
    split_extent_sig: _TextObjSig | None = None
    f_img_w = float(img_w)
    f_img_h = float(img_h)

    def _expand_current_x_bounds(ex1: float, ex2: float) -> None:
        if not math.isfinite(ex1) or not math.isfinite(ex2) or ex2 < ex1:
            return
        if cur_box is not None:
            if ex1 < cur_box[0]:
                cur_box[0] = ex1
            if ex2 > cur_box[2]:
                cur_box[2] = ex2

    def _flush() -> None:
        nonlocal cur_chars, cur_box, prev_raw_box, cur_dir
        if cur_chars and cur_box is not None:
            raw_s = "".join(cur_chars)
            if raw_s.isascii() and raw_s.isprintable() and " " not in raw_s:
                txt = raw_s
            else:
                txt = clean_cell_text(raw_s, strip_pipes=False)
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
                        x1=0.0 if cur_box[0] < 0.0 else cur_box[0],
                        y1=0.0 if cur_box[1] < 0.0 else cur_box[1],
                        x2=f_img_w if cur_box[2] > f_img_w else cur_box[2],
                        y2=f_img_h if cur_box[3] > f_img_h else cur_box[3],
                        confidence=1.0,
                    )
                )
        cur_chars = []
        cur_box = None
        prev_raw_box = None
        cur_dir = 0

    for item in decoded:
        ch = item.ch
        bounds = item.bounds
        cluster_extent = item.cluster_extent
        if ch == "\x00" or ch == " " or ch == "\r" or ch == "\n" or ch.isspace():
            if pending_extent is not None:
                _expand_current_x_bounds(pending_extent[1], pending_extent[2])
                pending_extent = None
            split_extent_sig = None
            _flush()
            continue

        if pending_extent is not None and (
            cluster_extent is None or cluster_extent[0] != pending_extent[0]
        ):
            _expand_current_x_bounds(pending_extent[1], pending_extent[2])
            pending_extent = None
        if split_extent_sig is not None and (
            cluster_extent is None or cluster_extent[0] != split_extent_sig
        ):
            split_extent_sig = None

        if bounds is None:
            continue

        left, bottom, right, top = bounds
        raw_box = bounds
        dx1 = float(round(x0 + ax * left + bx * top))
        dy1 = float(round(y0 + ay * left + by * top))
        dx2 = float(round(x0 + ax * right + bx * bottom))
        dy2 = float(round(y0 + ay * right + by * bottom))
        x1, x2 = (dx1, dx2) if dx1 <= dx2 else (dx2, dx1)
        y1, y2 = (dy1, dy2) if dy1 <= dy2 else (dy2, dy1)
        ch_h = 2.0 if (y2 - y1) < 2.0 else (y2 - y1)

        if cur_box is not None:
            if prev_raw_box is not None and raw_box == prev_raw_box:
                # Multi-character PDF ligature expansion (e.g. fi, fl, ffi, Arabic لا):
                # PDFium emits the identical glyph box for each expanded code point; append
                # directly without horizontal-gap flushing or altering `cur_dir`.
                cur_chars.append(ch)
                if cluster_extent is not None and split_extent_sig != cluster_extent[0]:
                    pending_extent = cluster_extent
                continue
            prev_h = cur_box[3] - cur_box[1]
            if prev_h < 2.0:
                prev_h = 2.0
            max_h = prev_h if prev_h >= ch_h else ch_h
            cy_diff = abs(0.5 * (y1 + y2) - 0.5 * (cur_box[1] + cur_box[3]))
            ltr_gap = x1 - cur_box[2]
            rtl_gap = cur_box[0] - x2
            floating_mark = (
                _is_unicode_combining_mark(ch)
                and cy_diff <= 1.25 * max_h
                and x1 >= cur_box[0] - 0.35 * max_h
                and x2 <= cur_box[2] + 0.35 * max_h
            )
            prev_ch = cur_chars[-1] if cur_chars else None
            rtl_tight_same_line = (
                _is_arabic_script_char(ch)
                and prev_ch is not None
                and _is_arabic_script_char(prev_ch)
                and cy_diff <= 0.80 * max_h
                and (-0.35 * max_h <= rtl_gap <= 0.25 * max_h)
            )
            same_line = cy_diff <= 0.5 * max_h or rtl_tight_same_line
            flushed = False
            if floating_mark:
                # Combining mark attaches to current cluster without changing direction state.
                pass
            elif not same_line:
                _flush()
                flushed = True
            else:
                if cur_dir == 1:
                    if ltr_gap > 0.35 * max_h or ltr_gap < -0.5 * max_h:
                        _flush()
                        flushed = True
                elif cur_dir == -1:
                    if (
                        rtl_gap > 0.35 * max_h
                        or rtl_gap < -0.35 * max_h
                        or x2 > cur_box[2] + 0.25 * max_h
                    ):
                        _flush()
                        flushed = True
                else:
                    ltr_ok = (
                        -0.5 * max_h <= ltr_gap <= 0.35 * max_h
                        and x1 >= cur_box[0] - 0.15 * max_h
                        and x2 >= cur_box[2] - 0.15 * max_h
                    )
                    rtl_ok = (
                        -0.35 * max_h <= rtl_gap <= 0.35 * max_h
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
                        flushed = True
            if flushed and pending_extent is not None:
                p_sig = pending_extent[0]
                pending_extent = None
                if cluster_extent is not None and cluster_extent[0] == p_sig:
                    split_extent_sig = p_sig

        if cur_box is None:
            cur_chars = [ch]
            cur_box = [x1, y1, x2, y2]
            cur_dir = 0
        else:
            cur_chars.append(ch)
            if x1 < cur_box[0]:
                cur_box[0] = x1
            if y1 < cur_box[1]:
                cur_box[1] = y1
            if x2 > cur_box[2]:
                cur_box[2] = x2
            if y2 > cur_box[3]:
                cur_box[3] = y2
        prev_raw_box = raw_box
        if cluster_extent is not None and split_extent_sig != cluster_extent[0]:
            pending_extent = cluster_extent

    if pending_extent is not None:
        _expand_current_x_bounds(pending_extent[1], pending_extent[2])
        pending_extent = None
    _flush()
    return tuple(words)


def _extract_native_pdf_tokens_locked(
    page: pdfium.PdfPage,
    img_w: int,
    img_h: int,
) -> tuple[OcrToken, ...]:
    if img_w <= 0 or img_h <= 0:
        return ()
    textpage = None
    try:
        textpage = page.get_textpage()
        # Read each character directly by its PDFium char index via FPDFText_GetUnicode so
        # indices stay strictly 1-to-1 with textpage.get_charbox(idx, loose=True) (unlike
        # get_text_range(), whose string length can diverge from count_chars()).
        indexed_chars, non_ws_count, garbled, unmapped = _scan_textpage_unicodes_locked(
            textpage, collect_chars=True
        )
        # Reject broken/garbled ToUnicode font maps (including missing ToUnicode cp==0 / control
        # codes when >=3 appear) so `text_source="auto"` falls back cleanly to OCR.
        if not _is_usable_cmap_counts(non_ws_count, garbled, unmapped):
            return ()

        # Calibrate the exact page->device 2D affine transform using 3 FPDF_PageToDevice probes
        # (handles 0/90/180/270 rotations, non-zero CropBoxes, and test mocks while avoiding
        # 2*N ctypes round-trips per page).
        span = 100000.0
        c_x = pdfium_c.c_int()
        c_y = pdfium_c.c_int()
        cx_ref = ctypes.byref(c_x)
        cy_ref = ctypes.byref(c_y)
        page_to_dev = pdfium_c.FPDF_PageToDevice
        page_raw = getattr(page, "raw", page)

        page_to_dev(page_raw, 0, 0, img_w, img_h, 0, 0.0, 0.0, cx_ref, cy_ref)
        x0, y0 = float(c_x.value), float(c_y.value)
        page_to_dev(page_raw, 0, 0, img_w, img_h, 0, span, 0.0, cx_ref, cy_ref)
        ax = (float(c_x.value) - x0) / span
        ay = (float(c_y.value) - y0) / span
        page_to_dev(page_raw, 0, 0, img_w, img_h, 0, 0.0, span, cx_ref, cy_ref)
        bx = (float(c_x.value) - x0) / span
        by = (float(c_y.value) - y0) / span
        affine = _PageAffine(x0=x0, y0=y0, ax=ax, ay=ay, bx=bx, by=by)

        has_complex_script = any(
            not ch.isspace() and _is_complex_script_char(ch) for _idx, ch in indexed_chars
        )
        hints = (
            _collect_complex_script_hints_locked(page, textpage, affine, img_w, img_h)
            if has_complex_script
            else _ComplexScriptTextHints()
        )
        need_sig_lookup = not hints.is_empty()

        tp_raw = getattr(textpage, "raw", textpage)
        use_raw_charbox = hasattr(textpage, "raw") and hasattr(pdfium_c, "FPDFText_GetLooseCharBox")
        get_text_obj_fn = (
            getattr(pdfium_c, "FPDFText_GetTextObject", None)
            if (need_sig_lookup and hasattr(textpage, "raw"))
            else None
        )
        is_generated_fn = (
            getattr(pdfium_c, "FPDFText_IsGenerated", None)
            if (hints.suppress_gen_space_sigs and hasattr(textpage, "raw"))
            else None
        )
        if use_raw_charbox:
            get_loose = pdfium_c.FPDFText_GetLooseCharBox
            get_charbox_raw = pdfium_c.FPDFText_GetCharBox
            rect = pdfium_c.FS_RECTF()
            rect_ref = ctypes.byref(rect)
            c_left = ctypes.c_double()
            c_right = ctypes.c_double()
            c_bottom = ctypes.c_double()
            c_top = ctypes.c_double()
            l_ref = ctypes.byref(c_left)
            r_ref = ctypes.byref(c_right)
            b_ref = ctypes.byref(c_bottom)
            t_ref = ctypes.byref(c_top)

        decoded: list[_DecodedPdfChar] = []
        last_sig: _TextObjSig | None = None
        for idx, ch in indexed_chars:
            if (
                ch == " "
                and hints.suppress_gen_space_sigs
                and last_sig is not None
                and last_sig in hints.suppress_gen_space_sigs
            ):
                is_gen = is_generated_fn is not None and int(is_generated_fn(tp_raw, idx)) == 1
                last_sig = None
                if is_gen:
                    continue
                decoded.append(_DecodedPdfChar(ch=ch, bounds=None, cluster_extent=None))
                continue
            if ch == "\x00" or ch == " " or ch == "\r" or ch == "\n" or ch.isspace():
                decoded.append(_DecodedPdfChar(ch=ch, bounds=None, cluster_extent=None))
                last_sig = None
                continue

            tobj_sig: _TextObjSig | None = None
            if get_text_obj_fn is not None:
                tobj = get_text_obj_fn(tp_raw, idx)
                if tobj:
                    tobj_sig = _text_obj_sig_locked(tobj)
            if tobj_sig is not None and tobj_sig in hints.ghost_mark_sigs:
                continue

            bounds: tuple[float, float, float, float] | None = None
            raw_coords: tuple[float, float, float, float] | None = None
            if use_raw_charbox:
                if get_loose(tp_raw, idx, rect_ref):
                    raw_coords = (
                        float(rect.left),
                        float(rect.bottom),
                        float(rect.right),
                        float(rect.top),
                    )
                elif get_charbox_raw(tp_raw, idx, l_ref, r_ref, b_ref, t_ref):
                    raw_coords = (
                        float(c_left.value),
                        float(c_bottom.value),
                        float(c_right.value),
                        float(c_top.value),
                    )
            else:
                try:
                    l_v, b_v, r_v, t_v = textpage.get_charbox(idx, loose=True)
                    raw_coords = (float(l_v), float(b_v), float(r_v), float(t_v))
                except Exception:
                    raw_coords = None
            if raw_coords is not None:
                left, bottom, right, top = raw_coords
                if (
                    math.isfinite(left)
                    and math.isfinite(bottom)
                    and math.isfinite(right)
                    and math.isfinite(top)
                    and not (right <= left and top <= bottom)
                ):
                    bounds = raw_coords

            ext_pair = hints.cluster_extents.get(tobj_sig) if tobj_sig is not None else None
            cluster_extent = (
                (tobj_sig, ext_pair[0], ext_pair[1])
                if (tobj_sig is not None and ext_pair is not None)
                else None
            )
            last_sig = tobj_sig
            decoded.append(_DecodedPdfChar(ch=ch, bounds=bounds, cluster_extent=cluster_extent))

        return _assemble_native_pdf_tokens(decoded, img_w, img_h, x0, y0, ax, ay, bx, by)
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
    with _PDFIUM_LOCK:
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
    digital_fast_path: bool = False,
    preflight_flags: tuple[bool, bool] | None = None,
    ensure_full_rgb_factory: Callable[[int, int], Callable[[], Image.Image]] | None = None,
) -> tuple[PageImage, int]:
    with _PDFIUM_LOCK:
        return _render_page_locked(
            page,
            page_number,
            dpi,
            extract_native_text=extract_native_text,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
            digital_fast_path=digital_fast_path,
            preflight_flags=preflight_flags,
            ensure_full_rgb_factory=ensure_full_rgb_factory,
        )


def _render_page_locked(
    page: pdfium.PdfPage,
    page_number: int,
    dpi: int,
    *,
    extract_native_text: bool = True,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
    digital_fast_path: bool = False,
    preflight_flags: tuple[bool, bool] | None = None,
    ensure_full_rgb_factory: Callable[[int, int], Callable[[], Image.Image]] | None = None,
) -> tuple[PageImage, int]:
    clamped_dpi = max(72, min(600, dpi))
    page_w_pt, page_h_pt = page.get_size()

    if preflight_flags is not None:
        has_usable_text, has_raster_scan = preflight_flags
    else:
        has_raster_scan = _page_has_large_raster_image(page)
        has_usable_text = False
        if digital_fast_path and extract_native_text and clamped_dpi == 250 and not has_raster_scan:
            tp_probe = None
            try:
                tp_probe = page.get_textpage()
                has_usable_text = _textpage_has_usable_native_text(tp_probe)
            except Exception:
                has_usable_text = False
            finally:
                if tp_probe is not None:
                    tp_probe.close()

    use_digital_fast = (
        digital_fast_path
        and extract_native_text
        and clamped_dpi == 250
        and has_usable_text
        and not has_raster_scan
    )

    if use_digital_fast:
        fast_dpi = DIGITAL_FAST_PATH_DPI
        fast_scale = fast_dpi / 72.0
        est_w = max(1, round(float(page_w_pt) * fast_scale))
        est_h = max(1, round(float(page_h_pt) * fast_scale))
        new_total = _check_pixel_budget(
            est_w,
            est_h,
            page_number=page_number,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
        )
        bitmap = page.render(scale=fast_scale, grayscale=True, no_smoothpath=True)
        try:
            raw_gray = np.asarray(bitmap.to_numpy(), dtype=np.uint8)
            if raw_gray.ndim == 3:
                raw_gray = raw_gray[:, :, 0]
            gray = np.ascontiguousarray(raw_gray.copy())
        finally:
            bitmap.close()

        img_h, img_w = int(gray.shape[0]), int(gray.shape[1])
        native_tokens = _extract_native_pdf_tokens(page, img_w, img_h)
        if native_tokens:
            pil_gray = Image.fromarray(gray, mode="L")
            ensure_cb = (
                ensure_full_rgb_factory(page_number, clamped_dpi)
                if ensure_full_rgb_factory is not None
                else None
            )
            return (
                PageImage(
                    page_number=page_number,
                    image_index=0,
                    image=pil_gray,
                    width=img_w,
                    height=img_h,
                    source_mode="render",
                    native_tokens=native_tokens,
                    has_native_text=True,
                    has_raster_scan=False,
                    gray=gray,
                    render_dpi=fast_dpi,
                    ensure_full_rgb=ensure_cb,
                ),
                new_total,
            )

    scale = clamped_dpi / 72.0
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
        pil_image = _bitmap_to_owned_rgb(bitmap)
    finally:
        bitmap.close()

    native_tokens = ()
    if extract_native_text:
        native_tokens = _extract_native_pdf_tokens(page, pil_image.width, pil_image.height)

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
            gray=None,
            render_dpi=clamped_dpi,
            ensure_full_rgb=None,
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
    max_image_dimension: int | None = None,
) -> tuple[list[PageImage], int]:
    """Extract substantial embedded raster images from a PDF page via PDFium page objects."""
    with _PDFIUM_LOCK:
        return _extract_embedded_images_locked(
            page,
            page_number,
            max_page_pixels=max_page_pixels,
            accumulated_pixels=accumulated_pixels,
            max_total_pixels=max_total_pixels,
            max_image_dimension=max_image_dimension,
        )


def _extract_embedded_images_locked(
    page: pdfium.PdfPage,
    page_number: int,
    *,
    max_page_pixels: int | None = DEFAULT_MAX_PAGE_PIXELS,
    accumulated_pixels: int = 0,
    max_total_pixels: int | None = None,
    max_image_dimension: int | None = None,
) -> tuple[list[PageImage], int]:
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
            pil_image = _downscale_if_oversized(_bitmap_to_owned_rgb(bitmap), max_image_dimension)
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
    with _PDFIUM_LOCK:
        get_bounded = getattr(textpage, "get_text_bounded", None)
        # Real PDFium `FPDFText_GetBoundedText` silently strips `cp == 0` unmapped glyphs, so
        # scan `FPDFText_GetUnicode` directly on real PDFium textpages (`.raw` present) or when
        # `get_text_bounded` is unavailable, guaranteeing 100% parity with extraction.
        if hasattr(textpage, "raw") or not callable(get_bounded):
            _, non_ws_count, garbled, unmapped = _scan_textpage_unicodes_locked(
                textpage, collect_chars=False
            )
            return _is_usable_cmap_counts(non_ws_count, garbled, unmapped)

        n_chars = int(textpage.count_chars())
        if n_chars < 3:
            return False
        text = str(get_bounded())

    unmapped = sum(1 for ch in text if ch == "\x00" or (0 < ord(ch) < 32 and ch not in "\t\n\r\f"))
    non_ws = [ch for ch in text if not ch.isspace() and ch != "\x00" and not (0 < ord(ch) < 32)]
    garbled = sum(1 for ch in non_ws if ch == "\ufffd" or 0xE000 <= ord(ch) <= 0xF8FF)
    return _is_usable_cmap_counts(len(non_ws), garbled, unmapped)


def is_pdf_page_pure_digital(page: Any) -> bool:
    """Thread-safely return True if an open `pypdfium2.PdfPage` has usable native text and
    no large embedded raster image (>= 8% of page area).
    """
    with _PDFIUM_LOCK:
        try:
            textpage = page.get_textpage()
            try:
                has_usable_text = _textpage_has_usable_native_text(textpage)
            finally:
                textpage.close()
            if not has_usable_text:
                return False
            return not _page_has_large_raster_image(page)
        except Exception:
            return False


def _inspect_pdf_page_flags(doc: pdfium.PdfDocument, page_num: int) -> tuple[bool, bool]:
    """Return `(has_usable_native_text, has_large_raster_image)` for 1-indexed `page_num`."""
    with _PDFIUM_LOCK:
        page = doc[page_num - 1]
        try:
            textpage = page.get_textpage()
            try:
                has_usable_text = _textpage_has_usable_native_text(textpage)
            finally:
                textpage.close()
            has_raster = _page_has_large_raster_image(page)
            return has_usable_text, has_raster
        except Exception:
            return False, True
        finally:
            page.close()


def inspect_pdf_preflight(
    pdf_source: Path | str | bytes | bytearray,
    *,
    password: str | None = None,
    max_pages: int | None = None,
    pages: Sequence[int] | None = None,
) -> tuple[int, bool]:
    """Thread-safely inspect PDF `(page_count, is_pure_digital)` under `_PDFIUM_LOCK`.

    When `pages` is provided, inspects only those unique valid 1-based page numbers and checks
    `max_pages` against `len(target_pages)` rather than `page_count`. If the page count to
    inspect exceeds `max_pages` (or no valid pages are selected), skips per-page inspection and
    returns `(page_count, False)`.
    """
    with _PDFIUM_LOCK:
        doc = _open_pdf_document(pdf_source, password=password)
        try:
            page_count = len(doc)
            if page_count == 0:
                return 0, False
            target_pages: Sequence[int]
            if pages is None:
                target_pages = range(1, page_count + 1)
            else:
                seen: set[int] = set()
                filtered: list[int] = []
                for raw_p in pages:
                    p = int(raw_p)
                    if 1 <= p <= page_count and p not in seen:
                        seen.add(p)
                        filtered.append(p)
                target_pages = filtered
            if not target_pages:
                return page_count, False
            if max_pages is not None and len(target_pages) > max_pages:
                return page_count, False
            for page_num in target_pages:
                has_usable_text, has_raster = _inspect_pdf_page_flags(doc, page_num)
                if (not has_usable_text) or has_raster:
                    return page_count, False
            return page_count, True
        finally:
            doc.close()


def _pdf_page_needs_ocr(doc: pdfium.PdfDocument, page_num: int) -> bool:
    """Return True if 1-indexed `page_num` in `doc` lacks usable native text or has a large scan."""
    has_usable_text, has_raster = _inspect_pdf_page_flags(doc, page_num)
    return (not has_usable_text) or has_raster


def _estimate_pdf_ocr_pages(
    doc: pdfium.PdfDocument,
    target_pages: Sequence[int],
    *,
    extract_native_text: bool,
    page_flags: dict[int, tuple[bool, bool]] | None = None,
) -> int:
    """Cheaply estimate how many PDF pages will need OCR without rendering any bitmaps."""
    if not target_pages:
        return 0
    if not extract_native_text:
        return len(target_pages)

    ocr_count = 0
    for page_num in target_pages:
        has_usable_text, has_raster = _inspect_pdf_page_flags(doc, page_num)
        if page_flags is not None:
            page_flags[page_num] = (has_usable_text, has_raster)
        if (not has_usable_text) or has_raster:
            ocr_count += 1
    return ocr_count


def _build_ensure_full_rgb(
    page_num: int,
    full_dpi: int,
    doc: pdfium.PdfDocument,
    pdf_source: str | Path | bytes | bytearray,
    doc_closed_flag: list[bool],
    max_page_pixels: int | None,
) -> Callable[[], Image.Image]:
    """Build a thread-safe lazy full-DPI RGB fallback closure that checks `max_page_pixels`
    before rendering and releases `doc`/`pdf_source` references once materialized.
    """
    cached: Image.Image | None = None
    doc_ref: pdfium.PdfDocument | None = doc
    source_ref: str | Path | bytes | bytearray | None = pdf_source
    closed_flag_ref: list[bool] | None = doc_closed_flag

    def _ensure() -> Image.Image:
        nonlocal cached, doc_ref, source_ref, closed_flag_ref
        if cached is not None:
            return cached
        full_scale = max(72, min(600, full_dpi)) / 72.0
        with _PDFIUM_LOCK:
            if cached is not None:
                return cached
            temp_doc: pdfium.PdfDocument | None = None
            if doc_ref is not None and closed_flag_ref is not None and not closed_flag_ref[0]:
                active_doc = doc_ref
            else:
                if source_ref is None:
                    raise RuntimeError("PDF source is no longer available for RGB fallback.")
                temp_doc = _open_pdf_document(source_ref)
                active_doc = temp_doc
            try:
                pg = active_doc[page_num - 1]
                try:
                    pg_w_pt, pg_h_pt = pg.get_size()
                    est_w = max(1, round(float(pg_w_pt) * full_scale))
                    est_h = max(1, round(float(pg_h_pt) * full_scale))
                    _check_pixel_budget(
                        est_w,
                        est_h,
                        page_number=page_num,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=0,
                        max_total_pixels=None,
                    )
                    bmp = pg.render(scale=full_scale)
                    try:
                        rendered = _bitmap_to_owned_rgb(bmp)
                    finally:
                        bmp.close()
                finally:
                    pg.close()
            finally:
                if temp_doc is not None:
                    temp_doc.close()
            cached = rendered
            doc_ref = None
            source_ref = None
            closed_flag_ref = None
            return cached

    return _ensure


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
    max_image_dimension: int | None = None,
    skip_ocr_estimate: bool = False,
    digital_fast_path: bool = False,
    pixel_counter: list[int] | None = None,
) -> tuple[Iterator[PageImage], int, int, int, list[str], Callable[[], None]]:
    """Open a PDF and stream one rendered/embedded `PageImage` at a time.

    Returns:
        Tuple `(page_iterator, total_pages, selected_count, est_ocr_pages, warnings, on_close)`.
    """
    if mode not in ("render", "embedded"):
        raise ValueError(f"Unsupported pdf_mode: {mode!r}")

    doc = _open_pdf_document(pdf_source)
    warnings: list[str] = []
    page_flags: dict[int, tuple[bool, bool]] = {}

    try:
        with _PDFIUM_LOCK:
            total_pages = len(doc)
        target_pages = parse_page_ranges(pages, total_pages)
        if max_pages is not None and len(target_pages) > max_pages:
            raise ValueError(
                f"Selected {len(target_pages)} page(s), exceeding max_pages ({max_pages})."
            )
        if not target_pages:
            warnings.extend(_empty_selection_warning(pages, total_pages))
        if skip_ocr_estimate:
            estimated_ocr_pages = 0
        else:
            estimated_ocr_pages = _estimate_pdf_ocr_pages(
                doc,
                target_pages,
                extract_native_text=extract_native_text and mode == "render",
                page_flags=page_flags,
            )
    except Exception:
        with _PDFIUM_LOCK:
            doc.close()
        raise

    doc_closed_flag = [False]

    def _close_doc() -> None:
        with _PDFIUM_LOCK:
            if not doc_closed_flag[0]:
                doc_closed_flag[0] = True
                doc.close()

    def _make_ensure_full_rgb(page_num: int, full_dpi: int) -> Callable[[], Image.Image]:
        return _build_ensure_full_rgb(
            page_num,
            full_dpi,
            doc,
            pdf_source,
            doc_closed_flag,
            max_page_pixels,
        )

    def _iter_pages() -> Iterator[PageImage]:
        acc_pixels = pixel_counter[0] if pixel_counter is not None else accumulated_pixels
        try:
            for page_num in target_pages:
                if mode == "render":
                    with _PDFIUM_LOCK:
                        page = doc[page_num - 1]
                        try:
                            page_img, acc_pixels = _render_page(
                                page,
                                page_num,
                                dpi,
                                extract_native_text=extract_native_text,
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=acc_pixels,
                                max_total_pixels=max_total_pixels,
                                digital_fast_path=digital_fast_path,
                                preflight_flags=page_flags.get(page_num),
                                ensure_full_rgb_factory=(
                                    _make_ensure_full_rgb if digital_fast_path else None
                                ),
                            )
                        finally:
                            page.close()
                    if pixel_counter is not None:
                        pixel_counter[0] = acc_pixels
                    yield page_img
                else:
                    with _PDFIUM_LOCK:
                        page = doc[page_num - 1]
                        try:
                            embedded, acc_pixels = _extract_embedded_images(
                                page,
                                page_num,
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=acc_pixels,
                                max_total_pixels=max_total_pixels,
                                max_image_dimension=max_image_dimension,
                            )
                            fallback_page_img: PageImage | None = None
                            if not embedded and fallback_render:
                                warnings.append(
                                    f"Page {page_num}: no embedded raster images found; "
                                    "falling back to full-page rendering."
                                )
                                fallback_page_img, acc_pixels = _render_page(
                                    page,
                                    page_num,
                                    dpi,
                                    extract_native_text=extract_native_text,
                                    max_page_pixels=max_page_pixels,
                                    accumulated_pixels=acc_pixels,
                                    max_total_pixels=max_total_pixels,
                                    digital_fast_path=digital_fast_path,
                                    preflight_flags=page_flags.get(page_num),
                                    ensure_full_rgb_factory=(
                                        _make_ensure_full_rgb if digital_fast_path else None
                                    ),
                                )
                            elif not embedded:
                                warnings.append(
                                    f"Page {page_num}: no embedded raster images found."
                                )
                        finally:
                            page.close()
                    if pixel_counter is not None:
                        pixel_counter[0] = acc_pixels
                    if embedded:
                        yield from embedded
                    elif fallback_page_img is not None:
                        yield fallback_page_img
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
    max_image_dimension: int | None = None,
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
        max_image_dimension=max_image_dimension,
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
    max_image_dimension: int | None = None,
    pixel_counter: list[int] | None = None,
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
            start_acc = pixel_counter[0] if pixel_counter is not None else accumulated_pixels
            new_acc = _check_pixel_budget(
                source.width,
                source.height,
                page_number=1,
                max_page_pixels=max_page_pixels,
                accumulated_pixels=start_acc,
                max_total_pixels=max_total_pixels,
            )
            if pixel_counter is not None:
                pixel_counter[0] = new_acc
            strips = _owned_opaque_rgb_pages(source, max_image_dimension, max_strips=max_pages)
            for strip_idx, rgb in enumerate(strips):
                yield PageImage(
                    page_number=1,
                    image_index=strip_idx,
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
        acc_pixels = pixel_counter[0] if pixel_counter is not None else accumulated_pixels
        emitted_strips = 0
        try:
            for frame_pos, page_num in enumerate(selected):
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
                    if pixel_counter is not None:
                        pixel_counter[0] = acc_pixels
                    remaining_frames = len(selected) - frame_pos - 1
                    strip_budget = (
                        max_pages - emitted_strips - remaining_frames
                        if max_pages is not None
                        else None
                    )
                    if strip_budget is not None and strip_budget <= 0:
                        raise ValueError(
                            f"Image exceeds vertical strip limit ({max_pages} strips / max_pages)."
                        )
                    strips = _owned_opaque_rgb_pages(
                        cm, max_image_dimension, max_strips=strip_budget
                    )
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

                for strip_idx, rgb in enumerate(strips):
                    emitted_strips += 1
                    yield PageImage(
                        page_number=page_num,
                        image_index=strip_idx,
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
            with _PDFIUM_LOCK:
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
            with _PDFIUM_LOCK:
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
    max_image_dimension: int | None = None,
    skip_pdf_ocr_estimate: bool = False,
    digital_fast_path: bool = False,
    pixel_counter: list[int] | None = None,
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
            max_image_dimension=max_image_dimension,
            pixel_counter=pixel_counter,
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
                max_image_dimension=max_image_dimension,
                skip_ocr_estimate=skip_pdf_ocr_estimate,
                digital_fast_path=digital_fast_path,
                pixel_counter=pixel_counter,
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
            max_image_dimension=max_image_dimension,
            pixel_counter=pixel_counter,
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
                pixel_box = pixel_counter if pixel_counter is not None else [accumulated_pixels]
                emitted_strips = 0
                remaining_selected = len(selected)
                cursor = 1
                for img_path, cnt in file_counts:
                    wanted_frames = sorted(
                        local_idx
                        for local_idx in range(cnt)
                        if (cursor + local_idx) in selected_set
                    )
                    if wanted_frames:
                        remaining_selected -= len(wanted_frames)
                        item_strip_budget = (
                            max_pages - emitted_strips - remaining_selected
                            if max_pages is not None
                            else None
                        )
                        if item_strip_budget is not None and item_strip_budget < len(wanted_frames):
                            raise ValueError(
                                f"Image directory exceeds vertical strip limit "
                                f"({max_pages} strips / max_pages)."
                            )
                        if cnt > 1:
                            frame_spec = ",".join(str(idx + 1) for idx in wanted_frames)
                            sub_iter, _, _, _, sub_close = _open_image_source_pages(
                                img_path,
                                pages=frame_spec,
                                max_pages=item_strip_budget,
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=pixel_box[0],
                                max_total_pixels=max_total_pixels,
                                max_image_dimension=max_image_dimension,
                                pixel_counter=pixel_box,
                            )
                            try:
                                for frame_page in sub_iter:
                                    emitted_strips += 1
                                    if max_pages is not None and emitted_strips > max_pages:
                                        raise ValueError(
                                            f"Image directory exceeds vertical strip limit "
                                            f"({max_pages} strips / max_pages)."
                                        )
                                    yield PageImage(
                                        page_number=cursor + frame_page.page_number - 1,
                                        image_index=frame_page.image_index,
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
                            strip_counts: dict[int, int] = {}
                            for decoded_idx, rgb in _open_image_frames(
                                img_path,
                                frame_indices=set(wanted_frames),
                                max_page_pixels=max_page_pixels,
                                accumulated_pixels=pixel_box[0],
                                max_total_pixels=max_total_pixels,
                                max_image_dimension=max_image_dimension,
                                max_strips=item_strip_budget,
                                pixel_counter=pixel_box,
                            ):
                                strip_idx = strip_counts.get(decoded_idx, 0)
                                strip_counts[decoded_idx] = strip_idx + 1
                                emitted_strips += 1
                                if max_pages is not None and emitted_strips > max_pages:
                                    raise ValueError(
                                        f"Image directory exceeds vertical strip limit "
                                        f"({max_pages} strips / max_pages)."
                                    )
                                yield PageImage(
                                    page_number=cursor + decoded_idx,
                                    image_index=strip_idx,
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
                max_image_dimension=max_image_dimension,
                skip_ocr_estimate=skip_pdf_ocr_estimate,
                digital_fast_path=digital_fast_path,
                pixel_counter=pixel_counter,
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
            max_image_dimension=max_image_dimension,
            pixel_counter=pixel_counter,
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
            pixel_box = pixel_counter if pixel_counter is not None else [accumulated_pixels]
            emitted_units = 0
            remaining_selected = len(selected)
            cursor = 1
            for item, item_total in items_snapshot:
                wanted_local = [
                    local_p
                    for local_p in range(1, item_total + 1)
                    if (cursor + local_p - 1) in selected_set
                ]
                if wanted_local:
                    remaining_selected -= len(wanted_local)
                    item_max_pages = (
                        max_pages - emitted_units - remaining_selected
                        if max_pages is not None
                        else None
                    )
                    if item_max_pages is not None and item_max_pages < len(wanted_local):
                        raise ValueError(
                            f"Input sequence exceeds page/strip limit ({max_pages} max_pages)."
                        )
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
                        max_pages=item_max_pages,
                        max_page_pixels=max_page_pixels,
                        accumulated_pixels=pixel_box[0],
                        max_total_pixels=max_total_pixels,
                        max_image_dimension=max_image_dimension,
                        skip_pdf_ocr_estimate=True,
                        digital_fast_path=digital_fast_path,
                        pixel_counter=pixel_box,
                    )
                    try:
                        for sp in sub_opened.pages:
                            if sp.source_mode == "image" or sp.image_index == 0:
                                emitted_units += 1
                                if max_pages is not None and emitted_units > max_pages:
                                    raise ValueError(
                                        f"Input sequence exceeds page/strip limit "
                                        f"({max_pages} max_pages)."
                                    )
                            global_page = cursor + sp.page_number - 1
                            yield PageImage(
                                page_number=global_page,
                                image_index=sp.image_index,
                                image=sp.image,
                                width=sp.width,
                                height=sp.height,
                                source_mode=sp.source_mode,
                                skew_angle=sp.skew_angle,
                                rotation_angle=sp.rotation_angle,
                                native_tokens=sp.native_tokens,
                                has_native_text=sp.has_native_text,
                                has_raster_scan=sp.has_raster_scan,
                                gray=sp.gray,
                                render_dpi=sp.render_dpi,
                                ensure_full_rgb=sp.ensure_full_rgb,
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
    max_image_dimension: int | None = None,
    digital_fast_path: bool = False,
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
        max_image_dimension=max_image_dimension,
        digital_fast_path=digital_fast_path,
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
    max_image_dimension: int | None = None,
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
        max_image_dimension=max_image_dimension,
    ) as opened:
        loaded_pages = list(opened.pages)
    return loaded_pages, opened.total_pages, opened.warnings, opened.source_path
