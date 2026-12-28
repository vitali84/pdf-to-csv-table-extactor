"""Tests for deskewing, denoising, and cell text sanitization."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pdf_table_extractor import pdf_loader
from pdf_table_extractor.models import PageImage
from pdf_table_extractor.preprocess import (
    clean_cell_text,
    denoise_image,
    deskew_image,
    estimate_skew_angle,
    normalize_ocr_homoglyphs,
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


def test_normalize_ocr_homoglyphs_mixed_cyrillic_and_latin() -> None:
    # Mixed Cyrillic anchored by unambiguous Cyrillic letters -> clean Cyrillic
    assert (
        normalize_ocr_homoglyphs("C\u0443M\u043c\u0430") == "\u0421\u0443\u043c\u043c\u0430"
    )  # CуMма -> Сумма
    assert (
        normalize_ocr_homoglyphs("CyM\u043c\u0430") == "\u0421\u0443\u043c\u043c\u0430"
    )  # CyMма -> Сумма
    assert (
        normalize_ocr_homoglyphs("C\u0443MM\u044b") == "\u0421\u0443\u043c\u043c\u044b"
    )  # CуMMы -> Суммы (anchored by unambiguous ы)
    assert (
        normalize_ocr_homoglyphs("C\u0443\u043c\u043c\u0430") == "\u0421\u0443\u043c\u043c\u0430"
    )  # Cумма -> Сумма
    assert (
        normalize_ocr_homoglyphs("\u0421\u0423M\u041c\u0410") == "\u0421\u0423\u041c\u041c\u0410"
    )  # All-caps СУMМА -> СУММА
    assert (
        normalize_ocr_homoglyphs("\u0442oB\u0430\u0440") == "\u0442\u043e\u0432\u0430\u0440"
    )  # тoBар -> товар
    assert normalize_ocr_homoglyphs("B\u0430\u0448") == "\u0412\u0430\u0448"  # Bаш -> Ваш
    assert (
        normalize_ocr_homoglyphs("\u043aH\u0438\u0433\u0430") == "\u043a\u043d\u0438\u0433\u0430"
    )  # кHига -> книга
    assert (
        normalize_ocr_homoglyphs("\u043f\u0440\u0438\u0432\u0435T")
        == "\u043f\u0440\u0438\u0432\u0435\u0442"
    )  # привеT -> привет

    # Mixed Latin anchored by unambiguous Latin letters -> clean Latin (case-preserving)
    assert normalize_ocr_homoglyphs("T\u043etal") == "Total"  # Tоtal -> Total
    assert normalize_ocr_homoglyphs("\u0420rice") == "Price"  # Рrice -> Price
    assert normalize_ocr_homoglyphs("\u0410m\u043eunt") == "Amount"  # Аmоunt -> Amount
    assert normalize_ocr_homoglyphs("T\u043etal: 100") == "Total: 100"

    # Per-word scope: Cyrillic word fixed while adjacent Latin acronym is untouched
    assert (
        normalize_ocr_homoglyphs("C\u0443M\u043c\u0430 (PDF / USB)")
        == "\u0421\u0443\u043c\u043c\u0430 (PDF / USB)"
    )


def test_normalize_ocr_homoglyphs_preserves_pure_ambiguous_and_mixed_anchor_tokens() -> None:
    # Pure single-script words, acronyms, and alphanumeric codes remain untouched
    for token in (
        "PDF",
        "USB",
        "ISO",
        "A4",
        "M10",
        "\u041e\u041e\u041e",
        "\u0421\u0443\u043c\u043c\u0430",
        "",
    ):
        assert normalize_ocr_homoglyphs(token) == token

    # Ambiguous all-lookalike tokens (single-script or mixed-script without anchors) stay untouched
    mixed_ca = "C\u0410"  # Latin C + Cyrillic А
    mixed_pop = "\u0420O\u0420"  # Cyrillic Р + Latin O + Cyrillic Р
    mixed_mom = "\u041cO\u041c"  # Cyrillic М + Latin O + Cyrillic М
    mixed_mu = "M\u0443"  # Latin M + Cyrillic у
    mixed_all_lookalike = "C\u0443MM\u0430"  # C, у, M, M, а are all lookalikes (no anchor)
    for token in (
        "CA",
        "POP",
        "MOM",
        mixed_ca,
        mixed_pop,
        mixed_mom,
        mixed_mu,
        mixed_all_lookalike,
    ):
        assert normalize_ocr_homoglyphs(token) == token

    # Mixed-anchor words (unambiguous letters from BOTH scripts) stay untouched
    for token in (
        "\u0421\u0443\u043c\u043c\u0430d",  # Суммаd
        "Total\u0434",  # Totalд
        "\u0421\u043b\u043e\u0432\u043eW",  # СловоW
        "Word\u0416",  # WordЖ
        "\u0442\u0435\u043a\u0441\u0442i",  # текстi (Russian, no uk/be anchor or flag)
    ):
        assert normalize_ocr_homoglyphs(token) == token


def test_normalize_ocr_homoglyphs_ukrainian_belarusian_i_pair() -> None:
    # Automatic when word carries Ukrainian/Belarusian Cyrillic marker (і/І/ї/Ї/є/Є/ґ/Ґ/ў/Ў)
    assert (
        normalize_ocr_homoglyphs("\u043f\u0456\u0434\u0442\u0440i\u043c\u043a\u0430")
        == "\u043f\u0456\u0434\u0442\u0440\u0456\u043c\u043a\u0430"
    )  # підтрiмка -> підтрімка
    assert (
        normalize_ocr_homoglyphs("\u041a\u0456\u0457\u0432I") == "\u041a\u0456\u0457\u0432\u0406"
    )  # КіївI -> КіївІ
    assert normalize_ocr_homoglyphs("\u0406nvoice") == "Invoice"  # Іnvoice -> Invoice

    # Without uk/be marker in word, Latin i is only mapped when include_uk_be_i=True
    uk_word_all_latin_i = "\u041ai\u043b\u044c\u043ai\u0441\u0442\u044c"  # Кiлькiсть
    assert normalize_ocr_homoglyphs(uk_word_all_latin_i) == uk_word_all_latin_i
    assert (
        normalize_ocr_homoglyphs(uk_word_all_latin_i, include_uk_be_i=True)
        == "\u041a\u0456\u043b\u044c\u043a\u0456\u0441\u0442\u044c"
    )  # Кількість


def test_normalize_ocr_homoglyphs_greek_latin_cyrillic_and_si_guards() -> None:
    # Mixed Greek anchored by Greek-only letters -> clean Greek
    assert (
        normalize_ocr_homoglyphs("T\u03b9\u03bc\u03ae") == "\u03a4\u03b9\u03bc\u03ae"
    )  # Tιμή -> Τιμή
    assert (
        normalize_ocr_homoglyphs("K\u03b1\u03c4\u03b7\u03b3\u03bf\u03c1\u03af\u03b1")
        == "\u039a\u03b1\u03c4\u03b7\u03b3\u03bf\u03c1\u03af\u03b1"
    )  # Kατηγορία -> Κατηγορία
    assert (
        normalize_ocr_homoglyphs("A\u03b3o\u03c1\u03ac") == "\u0391\u03b3\u03bf\u03c1\u03ac"
    )  # Aγoρά -> Αγορά
    assert (
        normalize_ocr_homoglyphs("A\u03c1\u03b9\u03b8\u03bc\u03cc\u03c2")
        == "\u0391\u03c1\u03b9\u03b8\u03bc\u03cc\u03c2"
    )  # Aριθμός -> Αριθμός (lowercase μ followed by lowercase ό is real Greek, not SI)

    # Mixed Latin with stray Greek lookalikes -> clean Latin
    assert normalize_ocr_homoglyphs("T\u03bftal") == "Total"  # Greek ο -> Latin o
    assert normalize_ocr_homoglyphs("\u0391mount") == "Amount"  # Greek Α -> Latin A
    assert normalize_ocr_homoglyphs("\u03a1rice") == "Price"  # Greek Ρ -> Latin P

    # Mixed Greek <-> Cyrillic and 3-script (Latin + Greek + Cyrillic)
    assert (
        normalize_ocr_homoglyphs("\u039a\u03b1\u03c4\u03b7\u03b3\u043e\u03c1\u03af\u03b1")
        == "\u039a\u03b1\u03c4\u03b7\u03b3\u03bf\u03c1\u03af\u03b1"
    )  # Κατηγоρία (Cyrillic о) -> Κατηγορία
    assert (
        normalize_ocr_homoglyphs("\u041a\u03bf\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e")
        == "\u041a\u043e\u043b\u0438\u0447\u0435\u0441\u0442\u0432\u043e"
    )  # Кοличество (Greek ο) -> Количество
    assert (
        normalize_ocr_homoglyphs("\u0391\u0434\u0440\u0435\u0441")
        == "\u0410\u0434\u0440\u0435\u0441"
    )  # Αдрес (Greek Α) -> Адрес
    assert (
        normalize_ocr_homoglyphs("C\u03bfM\u043c\u0430") == "\u0421\u043e\u043c\u043c\u0430"
    )  # CοMма (Lat C/M + Grk ο + Cyr м/а) -> Сомма

    # SI units and 2-char math/physics symbols MUST stay untouched
    for sci in (
        "\u03bcA",  # μA
        "\u03bcH",  # μH
        "\u03bcM",  # μM
        "\u03bcT",  # μT
        "\u03bcN",  # μN
        "\u03bcK",  # μK
        "\u03bcm",  # μm
        "\u03bcAM",  # μAM (lowercase μ + uppercase Latin)
        "M\u03a9",  # MΩ
        "K\u03a9",  # KΩ
        "T\u03a9",  # TΩ
        "\u0394T",  # ΔT
        "\u0394P",  # ΔP
        "\u0394H",  # ΔH
        "\u0394Ho",  # ΔHo (Upper Greek + Upper Latin + lower)
        "\u03a3X",  # ΣX
        "\u03b2OH",  # βOH (biomedical lowercase Greek + uppercase Latin)
        "\u03b1OH",  # αOH
        "\u03b2HB",  # βHB
        "\u03b1AT",  # αAT
        "\u03b3\u03b4T",  # γδT
        "\u03b2ATP",  # βATP
        "\u03bbMAX",  # λMAX
        "\u03c3MAX",  # σMAX
        "\u03b8MIN",  # θMIN
    ):
        assert normalize_ocr_homoglyphs(sci) == sci

    # Ambiguous all-lookalike and mixed-anchor Greek/Latin words stay untouched
    for token in (
        "\u0391B\u0395",  # ΑBΕ (all lookalikes)
        "\u039cO\u039c",  # ΜOΜ (all lookalikes)
        "\u03a4\u03b9\u03bc\u03aed",  # Τιμήd (mixed anchors)
        "Total\u03b4",  # Totalδ (mixed anchors)
    ):
        assert normalize_ocr_homoglyphs(token) == token


def test_normalize_ocr_homoglyphs_mixed_fullwidth_latin() -> None:
    # Mixed fullwidth + ASCII Latin inside the same word normalizes to ASCII
    assert normalize_ocr_homoglyphs("\uff34otal") == "Total"  # Ｔotal -> Total
    assert normalize_ocr_homoglyphs("P\uff24F") == "PDF"  # PＤF -> PDF
    assert normalize_ocr_homoglyphs("a\uff42c") == "abc"  # aｂc -> abc
    # Pure fullwidth words stay untouched
    assert normalize_ocr_homoglyphs("\uff21\uff22\uff23") == "\uff21\uff22\uff23"  # ＡＢＣ


def test_normalize_ocr_homoglyphs_nfd_combining_marks_and_greek_uk_i() -> None:
    # NFD combining marks must stay attached to their word (never split mixed-anchor words!)
    assert normalize_ocr_homoglyphs("C\u0438\u0306d") == "C\u0438\u0306d"  # NFD Cйд (mixed anchor)
    assert (
        normalize_ocr_homoglyphs("C\u0443\u043c\u043c\u0430\u0301d")
        == "C\u0443\u043c\u043c\u0430\u0301d"
    )  # NFD Cумма́d (mixed anchor)

    # Valid NFD mixed-script words normalize cleanly while preserving combining marks
    assert (
        normalize_ocr_homoglyphs("C\u0435\u0308\u043c\u044c\u044f")
        == "\u0421\u0435\u0308\u043c\u044c\u044f"
    )  # NFD Cёмья -> Сёмья
    assert (
        normalize_ocr_homoglyphs("K\u03b1\u0301\u03c4\u03b9") == "\u039a\u03b1\u0301\u03c4\u03b9"
    )  # NFD Kάτι -> Κάτι
    assert normalize_ocr_homoglyphs("T\u043e\u0301tal") == "To\u0301tal"  # NFD Tо́tal -> Tótal

    # 3-script Greek Ι -> Ukrainian І when Ukrainian marker present
    assert (
        normalize_ocr_homoglyphs("\u0399\u0457\u0436\u0430") == "\u0406\u0457\u0436\u0430"
    )  # Ιїжа -> Ї/Іїжа


def test_deskew_image_caps_rotated_canvas_against_pixel_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #2: deskew_image must cap rotated canvas expansion against DEFAULT_MAX_PAGE_PIXELS
    and skip rotation when input itself exceeds the budget.
    """
    # Build a high-aspect-ratio 2400x400 image with a 10-degree tilted table so unconstrained
    # canvas expansion grows from 0.96 MP to ~2.00 MP (> 2x).
    base = Image.new("RGB", (2400, 400), (255, 255, 255))
    draw = ImageDraw.Draw(base)
    for y in (110, 170, 230, 290):
        draw.line([(300, y), (2100, y)], fill=(0, 0, 0), width=3)
    for x in (300, 900, 1500, 2100):
        draw.line([(x, 110), (x, 290)], fill=(0, 0, 0), width=3)
    tilted = base.rotate(10.0, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    in_pixels = tilted.width * tilted.height

    # 1. With DEFAULT_MAX_PAGE_PIXELS tight enough to allow input but forbid canvas expansion,
    #    deskew_image must cap canvas size to original (w, h) while still deskewing cleanly.
    monkeypatch.setattr(pdf_loader, "DEFAULT_MAX_PAGE_PIXELS", in_pixels + 1000)
    capped_img, angle = deskew_image(tilted)
    assert 6.0 <= abs(angle) <= 13.0
    assert capped_img.size == tilted.size
    assert capped_img.width * capped_img.height <= in_pixels + 1000
    residual = estimate_skew_angle(np.asarray(capped_img.convert("L")))
    assert abs(residual) < 1.0

    # 2. Explicit max_pixels smaller than input pixel count skips rotation cleanly without OOM.
    skipped_img, skipped_angle = deskew_image(tilted, max_pixels=in_pixels // 2)
    assert skipped_angle == 0.0
    assert skipped_img is tilted


def test_deskew_image_grayscale_fast_path_avoids_rgb_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #2: mode 'L' scans compute gray directly without RGB conversion when angle == 0.0,
    and rotate directly in mode 'L' when skewed.
    """
    straight_rgb = render_table_page_image(
        [
            {
                "y_start": 300,
                "col_widths": [300, 300, 300],
                "rows": [["A", "B", "C"], ["1", "2", "3"]],
            }
        ],
        skew_degrees=0.0,
    )
    straight_l = straight_rgb.convert("L")

    orig_convert = Image.Image.convert
    convert_calls: list[str | None] = []

    def _spy_convert(
        self: Image.Image, mode: str | None = None, *args: object, **kwargs: object
    ) -> Image.Image:
        convert_calls.append(mode)
        return orig_convert(self, mode, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Image.Image, "convert", _spy_convert)
    out_straight, angle_straight = deskew_image(straight_l)
    assert angle_straight == 0.0
    assert out_straight is straight_l
    assert convert_calls == []

    # Skewed mode 'L' image rotates directly in mode 'L' without RGB conversion.
    tilted_l = straight_l.rotate(4.0, resample=Image.Resampling.BICUBIC, fillcolor=255)
    out_tilted, angle_tilted = deskew_image(tilted_l)
    assert 2.0 <= abs(angle_tilted) <= 6.0
    assert out_tilted.mode == "L"
    assert convert_calls == []
    # Corners filled with white (255) rather than black (0).
    assert out_tilted.getpixel((0, 0)) == 255
    residual = estimate_skew_angle(np.asarray(out_tilted, dtype=np.uint8))
    assert abs(residual) < 0.8


def test_preprocess_page_denoise_refreshes_ensure_full_rgb() -> None:
    """Low #12: preprocess_page(..., denoise=True) must not preserve stale un-denoised RGB
    in `ensure_full_rgb` when angle == 0.0, and must clear it when deskewed.
    """
    rng = np.random.default_rng(42)
    noisy_arr = np.clip(
        220 + rng.integers(-25, 26, size=(200, 200, 3), dtype=np.int16), 0, 255
    ).astype(np.uint8)
    raw_full_rgb = Image.fromarray(noisy_arr, mode="RGB")
    calls = 0

    def _ensure() -> Image.Image:
        nonlocal calls
        calls += 1
        return raw_full_rgb

    gray_thumb = raw_full_rgb.convert("L")
    page = PageImage(
        page_number=1,
        image_index=0,
        image=gray_thumb,
        width=200,
        height=200,
        source_mode="render",
        gray=np.asarray(gray_thumb, dtype=np.uint8),
        ensure_full_rgb=_ensure,
    )
    out = preprocess_page(page, deskew=True, denoise=True)
    assert out.skew_angle == 0.0
    assert out.gray is None
    assert out.ensure_full_rgb is not None
    assert calls == 0  # remains lazy until actually invoked

    upgraded = out.ensure_full_rgb()
    assert calls == 1
    expected = denoise_image(raw_full_rgb)
    assert np.array_equal(np.asarray(upgraded), np.asarray(expected))
    assert not np.array_equal(np.asarray(upgraded), np.asarray(raw_full_rgb))

    # When angle != 0.0, ensure_full_rgb must be cleared (None).
    tilted_rgb = render_table_page_image(
        [
            {
                "y_start": 300,
                "col_widths": [300, 300, 300],
                "rows": [["Date", "Item", "Price"], ["2026-01-01", "Pen", "$2.00"]],
            }
        ],
        skew_degrees=4.0,
    )
    tilted_page = PageImage(
        page_number=2,
        image_index=0,
        image=tilted_rgb,
        width=tilted_rgb.width,
        height=tilted_rgb.height,
        source_mode="render",
        ensure_full_rgb=lambda: tilted_rgb,
    )
    out_tilted = preprocess_page(tilted_page, deskew=True, denoise=True)
    assert abs(out_tilted.skew_angle) >= 2.0
    assert out_tilted.ensure_full_rgb is None


def test_preprocess_guards_empty_non_uint8_and_rgba_inputs() -> None:
    """Low #12: direct 0x0, non-uint8 (float32/float64/uint16/bool), and RGBA inputs must not
    raise cv2.error, mis-scale float [0,1] or uint16 arrays, or drop transparent alpha to black.
    """
    # 1. Empty / degenerate PIL images never raise cv2.error.
    for size in ((0, 0), (0, 50), (50, 0)):
        empty_img = Image.new("RGB", size)
        out_d, ang = deskew_image(empty_img)
        assert ang == 0.0
        assert out_d.size == size
        out_n = denoise_image(empty_img)
        assert out_n.size == size

    # 2. Empty, 1D, invalid-channel, NaN, and non-uint8 arrays in estimate_skew_angle.
    assert estimate_skew_angle(np.empty((0, 0), dtype=np.uint8)) == 0.0
    assert estimate_skew_angle(np.zeros((100,), dtype=np.uint8)) == 0.0
    assert estimate_skew_angle(np.zeros((100, 100, 2), dtype=np.uint8)) == 0.0
    assert estimate_skew_angle(np.full((120, 120), np.nan, dtype=np.float64)) == 0.0
    assert estimate_skew_angle(np.ones((120, 120), dtype=np.bool_)) == 0.0

    # Tilted table encoded as float32 in [0, 1] and uint16 in [0, 65535] must estimate the
    # same tilt angle as uint8 (proving no /255 or truncation mis-scaling).
    tilted_rgb = render_table_page_image(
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
    u8_gray = np.asarray(tilted_rgb.convert("L"), dtype=np.uint8)
    expected_angle = estimate_skew_angle(u8_gray)
    assert 2.0 <= abs(expected_angle) <= 6.0

    f32_unit = u8_gray.astype(np.float32) / 255.0
    assert abs(estimate_skew_angle(f32_unit) - expected_angle) < 0.25

    u16_full = u8_gray.astype(np.uint16) * 257
    assert abs(estimate_skew_angle(u16_full) - expected_angle) < 0.25

    rgba_arr = np.dstack(
        [
            np.asarray(tilted_rgb, dtype=np.uint8),
            np.full(u8_gray.shape, 255, dtype=np.uint8),
        ]
    )
    assert abs(estimate_skew_angle(rgba_arr) - expected_angle) < 0.25

    # 3. Transparent RGBA / LA / PA images composite onto white instead of dropping alpha to black.
    rgba_transparent = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    denoised_rgba = denoise_image(rgba_transparent)
    assert denoised_rgba.mode == "RGB"
    assert denoised_rgba.getpixel((60, 60)) == (255, 255, 255)

    la_transparent = Image.new("LA", (120, 120), (0, 0))
    denoised_la = denoise_image(la_transparent)
    assert denoised_la.mode == "RGB"
    assert denoised_la.getpixel((60, 60)) == (255, 255, 255)

    # Skewed RGBA table with transparent background (0, 0, 0, 0) composites onto white and deskews.
    rgba_tilted = Image.new("RGBA", (1200, 900), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba_tilted)
    for y in (250, 320, 390, 460, 530):
        draw.line([(150, y), (1050, y)], fill=(0, 0, 0, 255), width=3)
    for x in (150, 450, 750, 1050):
        draw.line([(x, 250), (x, 530)], fill=(0, 0, 0, 255), width=3)
    rgba_tilted = rgba_tilted.rotate(4.0, resample=Image.Resampling.BICUBIC, fillcolor=(0, 0, 0, 0))
    deskewed_rgba, rgba_ang = deskew_image(rgba_tilted)
    assert 2.0 <= abs(rgba_ang) <= 6.0
    assert deskewed_rgba.mode == "RGB"
    # Transparent background regions must be white, NOT black.
    assert deskewed_rgba.getpixel((10, 10)) == (255, 255, 255)
