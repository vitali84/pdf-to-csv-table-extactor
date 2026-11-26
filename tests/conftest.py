"""Shared pytest fixtures and synthetic scanned-PDF table generators."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "samples"
EXPECTED_DIR = Path(__file__).resolve().parent / "expected"
SAMPLE_SCANNED_PDF = SAMPLES_DIR / "foo_scanned.pdf"

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
)


def _load_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def render_table_page_image(
    tables: list[dict[str, Any]],
    *,
    width: int = 1650,
    height: int = 2200,
    title: str | None = None,
    skew_degrees: float = 0.0,
) -> Image.Image:
    """Render one synthetic scanned document page containing one or more bordered tables.

    Each item in `tables` is a dict:
        {
            "rows": list[list[str]],
            "x_start": int,            # optional, defaults to 120
            "y_start": int,            # top y pixel
            "col_widths": list[int],   # pixel widths per column
            "row_height": int,         # optional, defaults to 64
        }
    """
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(28)
    title_font = _load_font(34)

    if title:
        draw.text((120, 70), title, fill=(20, 20, 20), font=title_font)

    for spec in tables:
        rows = spec["rows"]
        assert isinstance(rows, list)
        x_start = int(spec.get("x_start", 120))
        y_start = int(spec["y_start"])
        col_widths = [int(w) for w in spec["col_widths"]]
        row_height = int(spec.get("row_height", 68))

        total_w = sum(col_widths)
        total_h = row_height * len(rows)

        # Draw outer border and grid lines cleanly (3px dark lines).
        for r_idx in range(len(rows) + 1):
            y = y_start + r_idx * row_height
            draw.line([(x_start, y), (x_start + total_w, y)], fill=(0, 0, 0), width=3)

        x_cursor = x_start
        for c_idx in range(len(col_widths) + 1):
            draw.line(
                [(x_cursor, y_start), (x_cursor, y_start + total_h)],
                fill=(0, 0, 0),
                width=3,
            )
            if c_idx < len(col_widths):
                x_cursor += col_widths[c_idx]

        # Draw cell text with generous inner padding so borders never touch glyphs.
        for r_idx, row in enumerate(rows):
            x_cursor = x_start
            y_top = y_start + r_idx * row_height
            for c_idx, cell_text in enumerate(row):
                draw.text(
                    (x_cursor + 18, y_top + 18),
                    str(cell_text),
                    fill=(0, 0, 0),
                    font=font,
                )
                x_cursor += col_widths[c_idx]

    if abs(skew_degrees) > 0.01:
        img = img.rotate(
            skew_degrees,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=(255, 255, 255),
        )
    return img


def save_images_as_pdf(images: list[Image.Image], output_path: Path) -> Path:
    """Save one or more RGB PIL images as a multi-page scanned-image PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb_pages = [im.convert("RGB") for im in images]
    rgb_pages[0].save(
        output_path,
        format="PDF",
        resolution=200.0,
        save_all=True,
        append_images=rgb_pages[1:],
    )
    return output_path


def simulate_scan_image(
    pil_img: Image.Image,
    *,
    seed: int = 42,
    angle: float = 1.6,
    jpeg_quality: int = 62,
) -> Image.Image:
    """Apply realistic office-scanner degradation (lighting, grain, dust, skew, JPEG)."""
    rng = np.random.default_rng(seed)
    rgb = np.array(pil_img.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.0 - 0.08 * ((xx / w - 0.35) ** 2 + (yy / h - 0.4) ** 2)
    rgb = rgb * grad[..., None]
    rgb[..., 0] *= 0.99
    rgb[..., 1] *= 0.98
    rgb[..., 2] *= 0.95

    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.7)
    noise = rng.normal(0.0, 6.0, size=rgb.shape).astype(np.float32)
    rgb = np.clip(rgb + noise, 0, 255).astype(np.uint8)

    num_specks = int(h * w * 0.00012)
    ys = rng.integers(0, h, size=num_specks)
    xs = rng.integers(0, w, size=num_specks)
    rgb[ys, xs] = rng.integers(80, 150, size=(num_specks, 1))

    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    tilted = cv2.warpAffine(
        rgb,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(238, 236, 230),
    )

    buf = io.BytesIO()
    Image.fromarray(tilted).save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def pdf_to_scanned_pdf(
    src_pdf: Path,
    dst_pdf: Path,
    *,
    max_pages: int = 3,
    dpi: int = 200,
    angles: tuple[float, ...] = (1.7, -1.4, 2.0),
) -> Path:
    """Convert pages of a native PDF into a zero-text-layer scanned-image PDF."""
    doc = pdfium.PdfDocument(str(src_pdf))
    scanned_pages: list[Image.Image] = []
    try:
        for idx in range(min(len(doc), max_pages)):
            page = doc[idx]
            bmp = page.render(scale=dpi / 72.0)
            pil = bmp.to_pil().convert("RGB")
            bmp.close()
            page.close()
            scanned_pages.append(
                simulate_scan_image(pil, seed=100 + idx, angle=angles[idx % len(angles)])
            )
    finally:
        doc.close()

    return save_images_as_pdf(scanned_pages, dst_pdf)


@pytest.fixture
def sample_test_pdf() -> Path:
    assert SAMPLE_SCANNED_PDF.is_file(), f"Expected sample scanned PDF at {SAMPLE_SCANNED_PDF}"
    return SAMPLE_SCANNED_PDF


@pytest.fixture
def multi_schema_pdf(tmp_path: Path) -> Path:
    """3-page scanned PDF with 2 distinct table schemas, repeated headers, & continuation."""
    tx_cols = [320, 620, 320]
    sum_cols = [460, 360]

    page1 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-01-02", "Coffee Shop", "$4.50"],
                    ["2026-01-03", "Bookstore", "$24.00"],
                ],
            },
            {
                "y_start": 700,
                "col_widths": sum_cols,
                "rows": [
                    ["Metric", "Total"],
                    ["Subtotal", "$28.50"],
                    ["Tax", "$2.85"],
                ],
            },
        ],
        title="Monthly Statement - Page 1",
    )

    page2 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-01-04", "Grocery Store", "$61.20"],
                    ["2026-01-05", "Hardware", "$19.99"],
                ],
            },
        ],
        title="Monthly Statement - Page 2",
    )

    page3 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": tx_cols,
                "rows": [
                    ["2026-01-06", "Pharmacy", "$12.75"],
                    ["2026-01-07", "Bakery", "$8.40"],
                ],
            },
            {
                "y_start": 650,
                "col_widths": sum_cols,
                "rows": [
                    ["Metric", "Total"],
                    ["Shipping", "$5.00"],
                    ["Grand Total", "$135.84"],
                ],
            },
        ],
        title="Monthly Statement - Page 3",
    )

    return save_images_as_pdf([page1, page2, page3], tmp_path / "statement.pdf")


@pytest.fixture
def skewed_pdf(tmp_path: Path) -> Path:
    """1-page scanned PDF rotated by +3.5 degrees to verify deskewing."""
    page = render_table_page_image(
        [
            {
                "y_start": 320,
                "col_widths": [300, 480, 280],
                "rows": [
                    ["Item", "Category", "Price"],
                    ["Keyboard", "Hardware", "$89.00"],
                    ["Monitor", "Display", "$299.00"],
                ],
            }
        ],
        title="Skewed Scan Test",
        skew_degrees=3.5,
    )
    return save_images_as_pdf([page], tmp_path / "skewed.pdf")
