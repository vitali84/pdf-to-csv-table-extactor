"""Image preprocessing (deskew, denoise) and OCR cell text cleanup."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image

from pdf_table_extractor.models import PageImage

_BOX_DRAWING_EDGE_RE = re.compile(r"^[\s│┃┆┇┊┋|─━┌┐└┘├┤┬┴┼]+|[\s│┃┆┇┊┋|─━┌┐└┘├┤┬┴┼]+$")
_BOX_DRAWING_EDGE_NO_PIPE_RE = re.compile(r"^[\s│┃┆┇┊┋─━┌┐└┘├┤┬┴┼]+|[\s│┃┆┇┊┋─━┌┐└┘├┤┬┴┼]+$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"\s+")
# Match contiguous Unicode letter runs including trailing NFD combining marks (U+0300..U+036F)
# so decomposed accents (e.g., й = и + U+0306, ά = α + U+0301) never split a word in half.
_WORD_LETTERS_RE = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*", re.UNICODE)

# Case-preserving Latin <-> Cyrillic visual homoglyph pairs.
_LATIN_TO_CYRILLIC_LOOKALIKES: dict[str, str] = {
    "A": "\u0410",  # А
    "B": "\u0412",  # В
    "C": "\u0421",  # С
    "E": "\u0415",  # Е
    "H": "\u041d",  # Н
    "K": "\u041a",  # К
    "M": "\u041c",  # М
    "O": "\u041e",  # О
    "P": "\u0420",  # Р
    "T": "\u0422",  # Т
    "X": "\u0425",  # Х
    "a": "\u0430",  # а
    "c": "\u0441",  # с
    "e": "\u0435",  # е
    "o": "\u043e",  # о
    "p": "\u0440",  # р
    "x": "\u0445",  # х
    "y": "\u0443",  # у
}
_CYRILLIC_TO_LATIN_LOOKALIKES: dict[str, str] = {
    cyr: lat for lat, cyr in _LATIN_TO_CYRILLIC_LOOKALIKES.items()
}
_LATIN_TO_CYRILLIC_WITH_UK_BE: dict[str, str] = {
    **_LATIN_TO_CYRILLIC_LOOKALIKES,
    "I": "\u0406",  # І
    "i": "\u0456",  # і
}
_CYRILLIC_TO_LATIN_WITH_UK_BE: dict[str, str] = {
    **_CYRILLIC_TO_LATIN_LOOKALIKES,
    "\u0406": "I",
    "\u0456": "i",
}
# Uppercase-only Latin lookalikes whose lowercase Cyrillic counterparts share identical small-caps
# shapes (в, н, к, м, т) with no lowercase Latin twin; OCR models frequently emit these uppercase
# Latin letters mid-word inside lowercase/Title-Case Cyrillic words (e.g., "CуMма" -> "Сумма").
_LATIN_SMALL_CAPS_TO_CYRILLIC_LOWER: dict[str, str] = {
    "B": "\u0432",  # в
    "H": "\u043d",  # н
    "K": "\u043a",  # к
    "M": "\u043c",  # м
    "T": "\u0442",  # т
}
# Ukrainian/Belarusian-specific Cyrillic letters enabling I<->І / i<->і homoglyph mapping.
_UK_BE_MARKER_CHARS: frozenset[str] = frozenset(
    "\u0404\u0454\u0406\u0456\u0407\u0457\u0490\u0491\u040e\u045e"  # ЄєІіЇїҐґЎў
)
# Case-preserving Latin <-> Greek visual homoglyph pairs.
_LATIN_TO_GREEK_LOOKALIKES: dict[str, str] = {
    "A": "\u0391",  # Α
    "B": "\u0392",  # Β
    "E": "\u0395",  # Ε
    "H": "\u0397",  # Η
    "I": "\u0399",  # Ι
    "K": "\u039a",  # Κ
    "M": "\u039c",  # Μ
    "N": "\u039d",  # Ν
    "O": "\u039f",  # Ο
    "P": "\u03a1",  # Ρ
    "T": "\u03a4",  # Τ
    "X": "\u03a7",  # Χ
    "Y": "\u03a5",  # Υ
    "Z": "\u0396",  # Ζ
    "o": "\u03bf",  # ο
}
_GREEK_TO_LATIN_LOOKALIKES: dict[str, str] = {
    grk: lat for lat, grk in _LATIN_TO_GREEK_LOOKALIKES.items()
}
# Case-preserving Greek <-> Cyrillic visual homoglyph pairs.
_GREEK_TO_CYRILLIC_LOOKALIKES: dict[str, str] = {
    "\u0391": "\u0410",  # Α -> А
    "\u0392": "\u0412",  # Β -> В
    "\u0395": "\u0415",  # Ε -> Е
    "\u0397": "\u041d",  # Η -> Н
    "\u039a": "\u041a",  # Κ -> К
    "\u039c": "\u041c",  # Μ -> М
    "\u039f": "\u041e",  # Ο -> О
    "\u03a1": "\u0420",  # Ρ -> Р
    "\u03a4": "\u0422",  # Τ -> Т
    "\u03a7": "\u0425",  # Χ -> Х
    "\u03bf": "\u043e",  # ο -> о
}
_CYRILLIC_TO_GREEK_LOOKALIKES: dict[str, str] = {
    cyr: grk for grk, cyr in _GREEK_TO_CYRILLIC_LOOKALIKES.items()
}
_TO_CYRILLIC_BASE: dict[str, str] = {
    **_LATIN_TO_CYRILLIC_LOOKALIKES,
    **_GREEK_TO_CYRILLIC_LOOKALIKES,
}
_TO_CYRILLIC_UK_BE: dict[str, str] = {
    **_LATIN_TO_CYRILLIC_WITH_UK_BE,
    **_GREEK_TO_CYRILLIC_LOOKALIKES,
    "\u0399": "\u0406",  # Greek Ι -> Ukrainian/Belarusian І
}
_TO_LATIN_BASE: dict[str, str] = {
    **_CYRILLIC_TO_LATIN_LOOKALIKES,
    **_GREEK_TO_LATIN_LOOKALIKES,
}
_TO_LATIN_UK_BE: dict[str, str] = {
    **_CYRILLIC_TO_LATIN_WITH_UK_BE,
    **_GREEK_TO_LATIN_LOOKALIKES,
}
_TO_GREEK_BASE: dict[str, str] = {
    **_LATIN_TO_GREEK_LOOKALIKES,
    **_CYRILLIC_TO_GREEK_LOOKALIKES,
}
_TO_GREEK_UK_BE: dict[str, str] = {
    **_TO_GREEK_BASE,
    "\u0406": "\u0399",  # Ukrainian/Belarusian І -> Greek Ι
}


def _default_max_deskew_pixels() -> int:
    """Return the default per-page pixel budget without creating an import cycle."""
    from pdf_table_extractor.pdf_loader import DEFAULT_MAX_PAGE_PIXELS

    return DEFAULT_MAX_PAGE_PIXELS


def _coerce_uint8_gray(arr: np.ndarray) -> np.ndarray | None:
    """Coerce an image array to a 2D uint8 grayscale array, or None if empty/unsupported."""
    data = np.asarray(arr)
    if data.ndim < 2 or data.ndim > 3 or data.size == 0:
        return None
    if data.shape[0] <= 0 or data.shape[1] <= 0:
        return None
    if data.ndim == 3 and data.shape[2] not in (1, 3, 4):
        return None

    if data.dtype == np.uint8:
        u8 = data
    elif data.dtype == np.bool_:
        u8 = data.astype(np.uint8) * 255
    elif np.issubdtype(data.dtype, np.floating):
        clean = np.nan_to_num(data, nan=255.0, posinf=255.0, neginf=0.0)
        min_v = float(np.min(clean))
        max_v = float(np.max(clean))
        if min_v >= 0.0 and max_v <= 1.0:
            u8 = np.rint(clean * 255.0).clip(0, 255).astype(np.uint8)
        else:
            u8 = np.rint(clean).clip(0, 255).astype(np.uint8)
    elif np.issubdtype(data.dtype, np.integer):
        min_i = int(np.min(data))
        max_i = int(np.max(data))
        if min_i >= 0 and 255 < max_i <= 65535:
            u8 = (data >> 8).astype(np.uint8)
        else:
            u8 = np.clip(data, 0, 255).astype(np.uint8)
    else:
        return None

    if u8.ndim == 2:
        return u8
    if u8.shape[2] == 1:
        return u8[:, :, 0]
    if u8.shape[2] == 3:
        return cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
    # 4-channel RGBA: composite onto white background before grayscale conversion.
    alpha = u8[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    rgb = np.asarray(
        np.rint(u8[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)),
        dtype=np.uint8,
    )
    return np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)


def _to_opaque_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image to opaque RGB, compositing transparency onto white."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA", "PA", "RGBa") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image if image.mode == "RGBA" else image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        gray = _coerce_uint8_gray(np.asarray(image))
        if gray is not None:
            return Image.fromarray(gray, mode="L").convert("RGB")
    return image.convert("RGB")


def estimate_skew_angle(gray: np.ndarray, *, max_angle: float = 15.0) -> float:
    """Estimate small clockwise/counter-clockwise scan tilt angle in degrees.

    Returns 0.0 when the page is already straight (|angle| < 0.3 degrees) or
    no reliable line structure is detected.
    """
    gray_u8 = _coerce_uint8_gray(gray)
    if gray_u8 is None:
        return 0.0
    h, w = gray_u8.shape[:2]
    if h < 50 or w < 50:
        return 0.0

    # Downscale large scans for fast and stable Hough line estimation (~3.5x faster at 1000px).
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 1000:
        scale = 1000.0 / max_dim
        work = cv2.resize(
            gray_u8,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = gray_u8

    blurred = cv2.GaussianBlur(work, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    min_line_len = max(40, int(work.shape[1] * 0.12))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 360.0,
        threshold=70,
        minLineLength=min_line_len,
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for raw_x1, raw_y1, raw_x2, raw_y2 in lines.reshape(-1, 4):
        x1, y1, x2, y2 = int(raw_x1), int(raw_y1), int(raw_x2), int(raw_y2)
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < min_line_len:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        # Normalize to [-90, 90] and keep near-horizontal lines within ±max_angle.
        if angle < -90.0:
            angle += 180.0
        elif angle > 90.0:
            angle -= 180.0
        if abs(angle) <= max_angle:
            angles.append(angle)
            weights.append(length)

    if not angles:
        return 0.0

    # Weighted median is robust to stray diagonal strokes or graphics.
    order = np.argsort(angles)
    sorted_angles = np.array(angles, dtype=np.float64)[order]
    sorted_weights = np.array(weights, dtype=np.float64)[order]
    cum_weights = np.cumsum(sorted_weights)
    median_idx = int(np.searchsorted(cum_weights, 0.5 * cum_weights[-1]))
    estimated = float(sorted_angles[min(median_idx, len(sorted_angles) - 1)])

    if abs(estimated) < 0.3:
        return 0.0
    return estimated


def deskew_image(
    image: Image.Image,
    *,
    max_angle: float = 15.0,
    max_pixels: int | None = None,
) -> tuple[Image.Image, float]:
    """Rotate a slightly skewed scan back to horizontal with white border fill."""
    w, h = image.size
    if w <= 0 or h <= 0:
        return image, 0.0

    gray: np.ndarray
    src_arr: np.ndarray
    if image.mode == "L":
        gray = np.asarray(image, dtype=np.uint8)
        src_arr = gray
        border_val: tuple[float, ...] = (255.0,)
        out_mode = "L"
    else:
        rgb_img = _to_opaque_rgb(image)
        rgb = np.asarray(rgb_img, dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        src_arr = rgb
        border_val = (255.0, 255.0, 255.0)
        out_mode = "RGB"

    angle = estimate_skew_angle(gray, max_angle=max_angle)
    if angle == 0.0:
        return image, 0.0

    pixel_budget = _default_max_deskew_pixels() if max_pixels is None else max_pixels
    if pixel_budget > 0 and w * h > pixel_budget:
        return image, 0.0

    center = (w / 2.0, h / 2.0)
    # Positive `angle` from atan2(dy, dx) means lines slope downward left-to-right,
    # so OpenCV getRotationMatrix2D(+angle) rotates counter-clockwise to level them.
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_val = abs(rot_mat[0, 0])
    sin_val = abs(rot_mat[0, 1])
    new_w = max(1, round(h * sin_val + w * cos_val))
    new_h = max(1, round(h * cos_val + w * sin_val))
    if pixel_budget > 0 and new_w * new_h > pixel_budget:
        # Cap canvas expansion to original (w, h) so high-aspect-ratio scans cannot OOM.
        new_w, new_h = w, h
    else:
        rot_mat[0, 2] += (new_w / 2.0) - center[0]
        rot_mat[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        src_arr,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return Image.fromarray(rotated, mode=out_mode), angle


def denoise_image(image: Image.Image) -> Image.Image:
    """Apply edge-preserving denoising suitable for noisy scans."""
    w, h = image.size
    if w <= 0 or h <= 0:
        return image
    if image.mode == "L":
        gray = np.asarray(image, dtype=np.uint8)
        cleaned = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
        return Image.fromarray(cleaned, mode="L")
    rgb_img = _to_opaque_rgb(image)
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    cleaned = cv2.bilateralFilter(rgb, d=5, sigmaColor=35, sigmaSpace=35)
    return Image.fromarray(cleaned)


def preprocess_page(
    page: PageImage,
    *,
    deskew: bool = True,
    denoise: bool = False,
) -> PageImage:
    """Apply configured preprocessing steps to a PageImage."""
    img = page.image
    angle = 0.0
    # Rendered pure-vector PDF pages with a native text layer are mathematically straight;
    # skipping Hough deskew saves ~200-300 ms/page and keeps native token coordinates exact.
    # Stamped/hybrid scans (vector stamp + large embedded raster scan) still run deskew.
    should_deskew = deskew and not (
        page.has_native_text and page.source_mode == "render" and not page.has_raster_scan
    )
    if should_deskew:
        img, angle = deskew_image(img)
    if denoise:
        img = denoise_image(img)
    keep_native = page.has_native_text and angle == 0.0
    keep_gray = angle == 0.0 and not denoise
    ensure_full_rgb: Callable[[], Image.Image] | None
    if angle != 0.0 or page.ensure_full_rgb is None:
        ensure_full_rgb = None
    elif denoise:
        orig_ensure_full_rgb = page.ensure_full_rgb

        def _ensure_denoised_full_rgb() -> Image.Image:
            return denoise_image(orig_ensure_full_rgb())

        ensure_full_rgb = _ensure_denoised_full_rgb
    else:
        ensure_full_rgb = page.ensure_full_rgb
    return PageImage(
        page_number=page.page_number,
        image_index=page.image_index,
        image=img,
        width=img.width,
        height=img.height,
        source_mode=page.source_mode,
        skew_angle=angle,
        rotation_angle=page.rotation_angle,
        native_tokens=page.native_tokens if keep_native else None,
        has_native_text=keep_native,
        has_raster_scan=page.has_raster_scan,
        gray=page.gray if keep_gray else None,
        render_dpi=page.render_dpi,
        ensure_full_rgb=ensure_full_rgb,
    )


def clean_cell_text(text: str | None, *, strip_pipes: bool = True) -> str:
    """Normalize cell text while preserving genuine punctuation and numbers.

    Pass `strip_pipes=False` for native PDF text tokens so legitimate ASCII `|` characters
    are preserved instead of being treated as OCR border artifacts.
    """
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    lines = [line for line in lines if line]
    joined = " ".join(lines)
    edge_re = _BOX_DRAWING_EDGE_RE if strip_pipes else _BOX_DRAWING_EDGE_NO_PIPE_RE
    return edge_re.sub("", joined).strip()


def _is_fullwidth_latin(ch: str) -> bool:
    cp = ord(ch)
    return 0xFF21 <= cp <= 0xFF3A or 0xFF41 <= cp <= 0xFF5A


def _is_latin_letter(ch: str) -> bool:
    if "A" <= ch <= "Z" or "a" <= ch <= "z":
        return True
    cp = ord(ch)
    if cp < 0x00C0 or not ch.isalpha():
        return False
    return unicodedata.name(ch, "").startswith("LATIN ")


def _is_cyrillic_letter(ch: str) -> bool:
    cp = ord(ch)
    return 0x0400 <= cp <= 0x052F and ch.isalpha()


def _is_greek_letter(ch: str) -> bool:
    cp = ord(ch)
    return (0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF) and ch.isalpha()


def _is_combining_mark(ch: str) -> bool:
    cp = ord(ch)
    return 0x0300 <= cp <= 0x036F


def _is_greek_si_or_math_symbol(base_chars: list[str]) -> bool:
    """Protect Greek/Latin scientific, biomedical, and math symbols (ΔT, ΔHo, βOH, λMAX, μA, MΩ)."""
    if len(base_chars) < 3:
        return True
    # Any unambiguous lowercase Greek letter (α, β, γ, δ, λ, μ, θ, σ, ... — excluding lookalike ο)
    # immediately followed by uppercase ASCII Latin (e.g., μAM, βOH, αAT, γδT, λMAX, σMAX).
    for idx in range(len(base_chars) - 1):
        if (
            _is_greek_letter(base_chars[idx])
            and base_chars[idx].islower()
            and base_chars[idx] not in _GREEK_TO_LATIN_LOOKALIKES
            and "A" <= base_chars[idx + 1] <= "Z"
        ):
            return True
    # Uppercase Greek + uppercase ASCII Latin + trailing lowercase (e.g., ΔHo) — Title-Case Greek
    # only capitalizes index 0, never indices 0 and 1 before lowercase letters.
    if (
        _is_greek_letter(base_chars[0])
        and base_chars[0].isupper()
        and "A" <= base_chars[1] <= "Z"
        and any(ch.islower() for ch in base_chars[2:])
    ):
        return True
    # Latin SI prefix followed by Greek Omega (e.g., daΩ).
    return base_chars[-1] == "\u03a9" and all(
        "A" <= ch <= "Z" or "a" <= ch <= "z" for ch in base_chars[:-1]
    )


def _normalize_mixed_word(word: str, *, include_uk_be_i: bool = False) -> str:
    scripts: list[str] = []
    script_set: set[str] = set()
    base_chars: list[str] = []
    for ch in word:
        if _is_combining_mark(ch):
            scripts.append("M")
            continue
        if _is_latin_letter(ch):
            tag = "L"
        elif _is_cyrillic_letter(ch):
            tag = "C"
        elif _is_greek_letter(ch):
            tag = "G"
        elif _is_fullwidth_latin(ch):
            tag = "F"
        else:
            return word
        scripts.append(tag)
        script_set.add(tag)
        base_chars.append(ch)

    # Mixed fullwidth + ASCII Latin inside the same word (e.g., "Ｔotal" -> "Total").
    if script_set == {"L", "F"}:
        return "".join(
            chr(ord(ch) - 0xFEE0) if tag == "F" else ch
            for ch, tag in zip(word, scripts, strict=True)
        )

    if "F" in script_set or len(script_set) < 2:
        return word

    if "G" in script_set and _is_greek_si_or_math_symbol(base_chars):
        return word

    use_uk_be_i = include_uk_be_i or any(ch in _UK_BE_MARKER_CHARS for ch in base_chars)
    to_target: dict[str, dict[str, str]] = {
        "C": _TO_CYRILLIC_UK_BE if use_uk_be_i else _TO_CYRILLIC_BASE,
        "L": _TO_LATIN_UK_BE if use_uk_be_i else _TO_LATIN_BASE,
        "G": _TO_GREEK_UK_BE if use_uk_be_i else _TO_GREEK_BASE,
    }

    winners: list[str] = []
    for target in script_set:
        tmap = to_target[target]
        other_maps = [to_target[s] for s in script_set if s != target]
        all_foreign_mappable = True
        has_native_anchor = False
        for ch, tag in zip(word, scripts, strict=True):
            if tag == "M":
                continue
            if tag == target:
                if all(ch not in omap for omap in other_maps):
                    has_native_anchor = True
            elif ch not in tmap:
                all_foreign_mappable = False
                break
        if all_foreign_mappable and has_native_anchor:
            winners.append(target)

    if len(winners) != 1:
        return word

    winner = winners[0]
    win_map = to_target[winner]
    if winner == "C":
        has_lower = any(ch.islower() for ch in base_chars)
        has_internal_cyr_upper = any(
            tag == "C" and ch.isupper()
            for ch, tag in zip(word[1:], scripts[1:], strict=True)
            if tag != "M"
        )
        lowercase_mid_small_caps = has_lower and not has_internal_cyr_upper
        out: list[str] = []
        for idx, (ch, tag) in enumerate(zip(word, scripts, strict=True)):
            if tag in ("C", "M"):
                out.append(ch)
            elif idx > 0 and lowercase_mid_small_caps and ch in _LATIN_SMALL_CAPS_TO_CYRILLIC_LOWER:
                out.append(_LATIN_SMALL_CAPS_TO_CYRILLIC_LOWER[ch])
            else:
                out.append(win_map.get(ch, ch))
        return "".join(out)

    return "".join(
        ch if tag in (winner, "M") else win_map.get(ch, ch)
        for ch, tag in zip(word, scripts, strict=True)
    )


def normalize_ocr_homoglyphs(text: str, *, include_uk_be_i: bool = False) -> str:
    """Clean per-word mixed Cyrillic/Greek/Latin (and fullwidth Latin) OCR homoglyphs.

    Only rewrites a Unicode letter run when exactly one script provides unambiguous anchor letters
    and every foreign character in the word is a visual lookalike. Leaves pure single-script words,
    alphanumeric codes without a script-exclusive anchor, ambiguous all-lookalike tokens, short
    Greek/Latin SI & math symbols (μA, MΩ, ΔT), and mixed-anchor words untouched.
    """
    if not text or text.isascii():
        return text
    if not any(
        0x0370 <= ord(ch) <= 0x052F or 0x1F00 <= ord(ch) <= 0x1FFF or 0xFF21 <= ord(ch) <= 0xFF5A
        for ch in text
    ):
        return text
    return _WORD_LETTERS_RE.sub(
        lambda m: _normalize_mixed_word(m.group(0), include_uk_be_i=include_uk_be_i),
        text,
    )
