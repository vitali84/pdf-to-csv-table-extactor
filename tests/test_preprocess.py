"""Tests for deskewing, denoising, and cell text sanitization."""

from __future__ import annotations

import numpy as np
from PIL import Image

from pdf_table_extractor.models import PageImage
from pdf_table_extractor.preprocess import (
    clean_cell_text,
    denoise_image,
    deskew_image,
    estimate_skew_angle,
    preprocess_page,
)
from tests.conftest import render_table_page_image


def test_clean_cell_text() -> None:
    assert clean_cell_text("  44433  \n\x0c") == "44433"
    assert clean_cell_text("│ Hello   World │") == "Hello World"
    assert clean_cell_text("|x|") == "x"
    assert clean_cell_text("|x|", strip_pipes=False) == "|x|"
    assert clean_cell_text("|", strip_pipes=False) == "|"
    assert clean_cell_text("Line 1\r\nLine 2") == "Line 1 Line 2"
    assert clean_cell_text("Smith, John Inc.") == "Smith, John Inc."
    assert clean_cell_text(None) == ""


def test_tiny_or_blank_image_skew_returns_zero() -> None:
    tiny = np.full((30, 30), 255, dtype=np.uint8)
    assert estimate_skew_angle(tiny) == 0.0

    blank = np.full((600, 600), 255, dtype=np.uint8)
    assert estimate_skew_angle(blank) == 0.0


def test_straight_image_not_rotated() -> None:
    img = render_table_page_image(
        [
            {
                "y_start": 300,
                "col_widths": [300, 300, 300],
                "rows": [["A", "B", "C"], ["1", "2", "3"]],
            }
        ],
        skew_degrees=0.0,
    )
    gray = np.array(img.convert("L"))
    assert estimate_skew_angle(gray) == 0.0
    out_img, angle = deskew_image(img)
    assert angle == 0.0
    assert out_img.size == img.size


def test_deskew_detects_and_corrects_tilt() -> None:
    tilted = render_table_page_image(
        [
            {
                "y_start": 350,
                "col_widths": [320, 420, 320],
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-01-01", "Coffee", "$4.50"],
                    ["2026-01-02", "Lunch", "$14.00"],
                ],
            }
        ],
        skew_degrees=4.0,
    )
    corrected, angle = deskew_image(tilted)
    assert isinstance(corrected, Image.Image)
    # PIL rotates CCW by +4 deg, so horizontal lines tilt upward left-to-right (-4 deg).
    assert 2.0 <= abs(angle) <= 6.0
    # After correction, residual skew should be nearly zero.
    residual = estimate_skew_angle(np.array(corrected.convert("L")))
    assert abs(residual) < 0.8


def test_denoise_and_preprocess_page() -> None:
    img = Image.new("RGB", (200, 200), (245, 245, 245))
    denoised = denoise_image(img)
    assert denoised.size == (200, 200)

    page = PageImage(1, 0, img, 200, 200, "render")
    out = preprocess_page(page, deskew=True, denoise=True)
    assert out.page_number == 1
    assert out.skew_angle == 0.0
    assert out.width == 200

    # Extreme aspect ratio (>1600px tall, very narrow) must not crash cv2.resize.
    tall_strip = np.full((4000, 55), 255, dtype=np.uint8)
    assert estimate_skew_angle(tall_strip) == 0.0
