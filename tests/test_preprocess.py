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
