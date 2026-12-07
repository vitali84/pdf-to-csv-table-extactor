"""Image preprocessing (deskew, denoise) and OCR cell text cleanup."""

from __future__ import annotations

import math
import re

import cv2
import numpy as np
from PIL import Image

from pdf_table_extractor.models import PageImage

_BOX_DRAWING_EDGE_RE = re.compile(r"^[\s│┃┆┇┊┋|─━┌┐└┘├┤┬┴┼]+|[\s│┃┆┇┊┋|─━┌┐└┘├┤┬┴┼]+$")
_BOX_DRAWING_EDGE_NO_PIPE_RE = re.compile(r"^[\s│┃┆┇┊┋─━┌┐└┘├┤┬┴┼]+|[\s│┃┆┇┊┋─━┌┐└┘├┤┬┴┼]+$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def estimate_skew_angle(gray: np.ndarray, *, max_angle: float = 15.0) -> float:
    """Estimate small clockwise/counter-clockwise scan tilt angle in degrees.

    Returns 0.0 when the page is already straight (|angle| < 0.3 degrees) or
    no reliable line structure is detected.
    """
    h, w = gray.shape[:2]
    if h < 50 or w < 50:
        return 0.0

    # Downscale large scans for fast and stable Hough line estimation (~3.5x faster at 1000px).
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 1000:
        scale = 1000.0 / max_dim
        work = cv2.resize(
            gray,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = gray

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


def deskew_image(image: Image.Image, *, max_angle: float = 15.0) -> tuple[Image.Image, float]:
    """Rotate a slightly skewed scan back to horizontal with white border fill."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    rgb = np.asarray(rgb_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    angle = estimate_skew_angle(gray, max_angle=max_angle)
    if angle == 0.0:
        return image, 0.0

    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    # Positive `angle` from atan2(dy, dx) means lines slope downward left-to-right,
    # so OpenCV getRotationMatrix2D(+angle) rotates counter-clockwise to level them.
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_val = abs(rot_mat[0, 0])
    sin_val = abs(rot_mat[0, 1])
    new_w = round(h * sin_val + w * cos_val)
    new_h = round(h * cos_val + w * sin_val)
    rot_mat[0, 2] += (new_w / 2.0) - center[0]
    rot_mat[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        rgb,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(rotated), angle


def denoise_image(image: Image.Image) -> Image.Image:
    """Apply edge-preserving denoising suitable for noisy scans."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    rgb = np.asarray(rgb_img)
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
        ensure_full_rgb=page.ensure_full_rgb if angle == 0.0 else None,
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
