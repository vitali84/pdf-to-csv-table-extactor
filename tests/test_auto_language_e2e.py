"""End-to-end tests for automatic OCR script detection (`ocr_lang='auto'`) and built-in Hebrew."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from pdf_table_extractor import ExtractionConfig, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.languages import (
    _is_script_model_installed,
    canonical_detected_lang_code,
    count_script_chars,
    detect_non_v6_script_from_text,
    is_auto_language,
    list_installed_auto_probe_candidates,
    map_hint_to_probe_script,
)

# Candidate system fonts per script for generating realistic scanned PDF test tables.
_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "en": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
    "de": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
    "ru": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
    "el": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ),
    "he": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Bold.ttf",
    ),
    "ar": (
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    "ja": (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ),
    "ko": (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ),
    "hi": (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf",
    ),
    "th": (
        "/usr/share/fonts/truetype/noto/NotoLoopedThai-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifThai-Regular.ttf",
    ),
}


def _find_font(lang: str) -> str | None:
    for path in _FONT_CANDIDATES.get(lang, ()):
        if Path(path).is_file():
            return path
    return None


def _render_table_page(
    rows: list[list[str]],
    font_path: str,
    *,
    rtl: bool = False,
    col_widths: tuple[int, ...] = (480, 320, 190, 260, 260),
) -> Image.Image:
    """Render a realistic bordered table to an RGB bitmap (mimicking a scanned page)."""
    margin_x, margin_y, row_h = 60, 80, 95
    width = margin_x * 2 + sum(col_widths)
    height = margin_y * 2 + len(rows) * row_h
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 26)

    xs = [margin_x]
    for cw in col_widths:
        xs.append(xs[-1] + cw)

    has_raqm = bool(features.check("raqm"))
    for r_idx, row in enumerate(rows):
        y = margin_y + r_idx * row_h
        if r_idx == 0:
            draw.rectangle([xs[0], y, xs[-1], y + row_h], fill=(238, 242, 248))
        draw.line([(xs[0], y), (xs[-1], y)], fill=(35, 35, 35), width=2)
        display_row = list(reversed(row)) if rtl else row
        for c_idx, cell in enumerate(display_row):
            cx = xs[c_idx] + 18
            cy = y + 30
            kw: dict[str, Any] = {"direction": "rtl"} if (rtl and has_raqm) else {}
            draw.text((cx, cy), cell, fill=(15, 15, 15), font=font, **kw)

    y_bot = margin_y + len(rows) * row_h
    draw.line([(xs[0], y_bot), (xs[-1], y_bot)], fill=(35, 35, 35), width=2)
    for x in xs:
        draw.line([(x, margin_y), (x, y_bot)], fill=(35, 35, 35), width=2)
    return img


def _images_to_scanned_pdf_bytes(images: list[Image.Image]) -> bytes:
    """Wrap raster page bitmaps in a genuine image-only PDF (zero native PDF text layer)."""
    # Round-trip through high-quality JPEG to simulate real scanned document compression.
    jpeg_pages: list[Image.Image] = []
    for im in images:
        jbuf = io.BytesIO()
        im.save(jbuf, format="JPEG", quality=92)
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
    return pdf_buf.getvalue()


def test_auto_language_pure_helpers_and_no_downloads(tmp_path: Path) -> None:
    """Pure unit tests covering Unicode script helpers, hints, and zero-download guarantee."""
    assert is_auto_language("auto") is True
    assert is_auto_language(" AUTO ") is True
    assert is_auto_language("en") is False
    assert is_auto_language(None) is False

    assert count_script_chars("Наименование товара 123", "cyrillic") == 18
    assert count_script_chars("שם המוצר USB-C", "he") == 7
    assert count_script_chars("لوحة مفاتيح 123", "ar") == 10
    assert count_script_chars("무선 키보드 500", "ko") == 5
    assert count_script_chars("वार्षिक रखरखाव", "hi") == 13
    assert count_script_chars("คอมพิวเตอร์", "th") == 11
    assert count_script_chars("Ετήσια Υποστήριξη", "el") == 16
    assert count_script_chars("ワイヤレスマウス", "ja") == 8
    assert count_script_chars("合計金額", "zh") == 4

    assert detect_non_v6_script_from_text("Total 100 USD") is None
    assert detect_non_v6_script_from_text("Отчет за квартал 2026") == "cyrillic"
    assert detect_non_v6_script_from_text("חשבונית מס קבלה") == "he"
    assert detect_non_v6_script_from_text("فاتورة ضريبية") == "ar"
    assert detect_non_v6_script_from_text("연간 유지보수 계약") == "ko"

    assert map_hint_to_probe_script("ru") == "cyrillic"
    assert map_hint_to_probe_script("uk") == "cyrillic"
    assert map_hint_to_probe_script("fa") == "ar"
    assert map_hint_to_probe_script("he") == "he"
    assert map_hint_to_probe_script("iw") == "he"
    assert map_hint_to_probe_script("ko") == "ko"
    assert map_hint_to_probe_script("mr") == "hi"
    assert map_hint_to_probe_script("en") is None
    assert map_hint_to_probe_script("auto") is None

    assert canonical_detected_lang_code("cyrillic", hint="uk") == "uk"
    assert canonical_detected_lang_code("cyrillic", hint="en") == "ru"
    assert canonical_detected_lang_code("ar", hint="fa") == "fa"
    assert canonical_detected_lang_code("ar") == "ar"
    assert canonical_detected_lang_code("he") == "he"
    assert canonical_detected_lang_code("en", sample_text="ワイヤレスマウス 合計") == "ja"
    assert canonical_detected_lang_code("en", sample_text="商品总价 数量") == "zh"
    assert canonical_detected_lang_code("en", hint="de", sample_text="Höhenverstellbar") == "de"
    assert canonical_detected_lang_code("en", sample_text="Wireless Mouse") == "en"

    # Empty lang_dir has zero installed non-v6 candidates -> never triggers surprise downloads.
    empty_dir = tmp_path / "empty_langs"
    empty_dir.mkdir()
    core, extra = list_installed_auto_probe_candidates(lang_dir=empty_dir, hint="ru")
    assert core == []
    assert extra == []


_SCANNED_E2E_CASES: list[tuple[str, str, bool, list[list[str]], tuple[str, ...]]] = [
    (
        "ru",
        "cyrillic",
        False,
        [
            ["Наименование товара", "Категория", "Количество", "Цена", "Итого"],
            ["Ноутбук офисный", "Техника", "4", "65 000 ₽", "260 000 ₽"],
            ["Клавиатура беспроводная", "Периферия", "10", "3 400 ₽", "34 000 ₽"],
            ["Монитор широкоформатный", "Техника", "6", "28 500 ₽", "171 000 ₽"],
            ["Годовое обслуживание", "Услуги", "1", "45 000 ₽", "45 000 ₽"],
        ],
        ("Наименование", "Ноутбук", "Клавиатура", "Монитор", "обслуживание"),
    ),
    (
        "he",
        "he",
        True,
        [
            ["שם המוצר", "קטגוריה", "כמות", "מחיר יחידה", "סה״כ"],
            ["מחשב נייד משרדי", "מחשבים", "4", "3,200 ₪", "12,800 ₪"],
            ["מקלדת אלחוטית", "ציוד היקפי", "10", "180 ₪", "1,800 ₪"],
            ["תחנת עגינה USB-C", "אביזרים", "6", "450 ₪", "2,700 ₪"],
            ["שירות תמיכה שנתי", "שירותים", "1", "2,500 ₪", "2,500 ₪"],
        ],
        ("שם המוצר", "מחשב נייד", "מקלדת", "ציוד היקפי", "שירות תמיכה"),
    ),
    (
        "ar",
        "ar",
        True,
        [
            ["اسم المنتج", "الفئة", "الكمية", "السعر", "الإجمالي"],
            ["حاسوب محمول", "أجهزة", "4", "3200", "12800"],
            ["شاشة عرض ذكية", "إلكترونيات", "6", "1450", "8700"],
            ["لوحة مفاتيح لاسلكية", "ملحقات", "10", "180", "1800"],
            ["خدمة الدعم السنوي", "خدمات", "1", "2500", "2500"],
        ],
        ("اسم المنتج", "حاسوب محمول", "شاشة عرض", "لوحة مفاتيح"),
    ),
    (
        "ko",
        "ko",
        False,
        [
            ["상품명", "분류", "수량", "단가", "합계"],
            ["무선 키보드", "주변기기", "12", "45,000원", "540,000원"],
            ["고해상도 모니터", "전자제품", "5", "380,000원", "1,900,000원"],
            ["휴대용 보조배터리", "액세서리", "20", "32,000원", "640,000원"],
            ["연간 유지보수 계약", "서비스", "1", "850,000원", "850,000원"],
        ],
        ("상품명", "무선", "모니터", "보조배터리", "유지보수"),
    ),
    (
        "hi",
        "hi",
        False,
        [
            ["उत्पाद का नाम", "श्रेणी", "मात्रा", "कीमत", "कुल राशि"],
            ["लैपटॉप कंप्यूटर", "इलेक्ट्रॉनिक्स", "4", "55000", "220000"],
            ["वायरलेस माउस", "उपकरण", "15", "850", "12750"],
            ["कार्यालय कुर्सी", "फर्नीचर", "6", "7500", "45000"],
            ["वार्षिक रखरखाव", "सेवाएं", "1", "18000", "18000"],
        ],
        ("उत्पाद", "लैपटॉप", "वायरलेस", "रखरखाव"),
    ),
    (
        "th",
        "th",
        False,
        [
            ["ชื่อสินค้า", "หมวดหมู่", "จำนวน", "ราคาต่อหน่วย", "รวมทั้งหมด"],
            ["คอมพิวเตอร์พกพา", "อุปกรณ์ไอที", "3", "28500", "85500"],
            ["เมาส์ไร้สาย", "อุปกรณ์เสริม", "12", "650", "7800"],
            ["หน้าจอแสดงผล", "อุปกรณ์ไอที", "5", "7900", "39500"],
            ["บริการดูแลรายปี", "บริการ", "1", "15000", "15000"],
        ],
        ("ชื่อสินค้า", "คอมพิวเตอร์", "เมาส์", "บริการ"),
    ),
    (
        "el",
        "el",
        False,
        [
            ["Όνομα Προϊόντος", "Κατηγορία", "Ποσότητα", "Τιμή", "Σύνολο"],
            ["Φορητός Υπολογιστής", "Τεχνολογία", "3", "890,00 €", "2.670,00 €"],
            ["Ασύρματο Πληκτρολόγιο", "Περιφερειακά", "8", "55,00 €", "440,00 €"],
            ["Οθόνη Υψηλής Ανάλυσης", "Τεχνολογία", "4", "320,00 €", "1.280,00 €"],
            ["Ετήσια Τεχνική Υποστήριξη", "Υπηρεσίες", "1", "450,00 €", "450,00 €"],
        ],
        ("Προϊόντος", "Υπολογιστής", "Πληκτρολόγιο", "Υποστήριξη"),
    ),
    (
        "ja",
        "en",
        False,
        [
            ["商品名", "カテゴリ", "数量", "単価", "合計金額"],
            ["ノートパソコン", "電子機器", "3", "128,000円", "384,000円"],
            ["ワイヤレスマウス", "周辺機器", "10", "3,200円", "32,000円"],
            ["液晶ディスプレイ", "電子機器", "4", "42,500円", "170,000円"],
            ["年間保守サポート", "サービス", "1", "55,000円", "55,000円"],
        ],
        ("商品名", "ノートパソコン", "ワイヤレスマウス", "ディスプレイ"),
    ),
    (
        "de",
        "en",
        False,
        [
            ["Artikelbezeichnung", "Kategorie", "Menge", "Einzelpreis", "Gesamt"],
            ["Bürostuhl Ergonomisch", "Möbel", "4", "289,00 €", "1.156,00 €"],
            ["Schreibtisch Höhenverstellbar", "Möbel", "2", "540,00 €", "1.080,00 €"],
            ["Grüne Schreibtischlampe", "Beleuchtung", "6", "45,50 €", "273,00 €"],
            ["Prüfgebühr Überprüfung", "Gebühren", "1", "120,00 €", "120,00 €"],
        ],
        ("Höhenverstellbar", "Grüne", "Prüfgebühr", "Überprüfung"),
    ),
    (
        "en",
        "en",
        False,
        [
            ["Product Name", "Category", "Quantity", "Unit Price", "Total"],
            ["Wireless Mouse", "Hardware", "12", "$24.50", "$294.00"],
            ["Mechanical Keyboard", "Hardware", "5", "$89.00", "$445.00"],
            ["USB-C Docking Station", "Accessories", "8", "$65.00", "$520.00"],
            ["Annual Support Plan", "Services", "1", "$499.00", "$499.00"],
        ],
        ("Product Name", "Wireless Mouse", "Mechanical Keyboard", "Annual Support Plan"),
    ),
]


@pytest.mark.parametrize(
    ("expected_lang", "required_model", "is_rtl", "rows", "expected_substrings"),
    _SCANNED_E2E_CASES,
    ids=[c[0] for c in _SCANNED_E2E_CASES],
)
def test_auto_detect_scanned_pdf_e2e(
    expected_lang: str,
    required_model: str,
    is_rtl: bool,
    rows: list[list[str]],
    expected_substrings: tuple[str, ...],
) -> None:
    """Generate a real image-only scanned PDF per language and extract with `ocr_lang='auto'`."""
    font_path = _find_font(expected_lang)
    if font_path is None:
        pytest.skip(f"No system font installed for {expected_lang}")
    if is_rtl and not features.check("raqm"):
        pytest.skip("Pillow built without libraqm; cannot shape RTL test fixtures")
    if required_model == "ar" and importlib.util.find_spec("bidi") is None:
        pytest.skip("python-bidi not installed (install with extra [rtl])")
    if required_model != "en" and not _is_script_model_installed(required_model):
        pytest.skip(f"OCR model '{required_model}' not installed locally")

    page_img = _render_table_page(rows, font_path, rtl=is_rtl)
    pdf_bytes = _images_to_scanned_pdf_bytes([page_img])

    probe_calls: list[str] = []
    backend = OpenCVBackend()
    orig_probe = backend._probe_candidate_rec

    def _spy_probe(
        probe_crops: Any,
        cand_code: str,
        config: Any,
        accelerator: Any,
    ) -> Any:
        probe_calls.append(cand_code)
        return orig_probe(probe_crops, cand_code, config, accelerator)

    backend._probe_candidate_rec = _spy_probe  # type: ignore[method-assign]

    result = extract_tables(
        pdf_bytes,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            workers=1,
            deskew=False,
        ),
        backend=backend,
    )

    assert result.ocr_pages == 1
    assert result.native_text_pages == 0
    assert len(result.groups) == 1
    tbl = result.groups[0]
    assert len(tbl.rows) >= 4

    # PP-OCRv6 fast path (en / de / ja) must incur ZERO extra candidate probes!
    if required_model == "en":
        assert probe_calls == [], f"Expected 0 probes for {expected_lang}, got {probe_calls}"
        expected_detected = expected_lang if expected_lang != "de" else "en"
        assert result.detected_ocr_lang == expected_detected
    else:
        assert result.detected_ocr_lang == expected_lang

    full_csv = tbl.to_csv_string()
    for needle in expected_substrings:
        assert needle in full_csv, (
            f"Missing {needle!r} in extracted {expected_lang} CSV:\n{full_csv}"
        )

    # Verify RTL header integrity (visual columns preserved; web/Excel RTL renders right-to-left).
    if is_rtl:
        assert tbl.schema.has_header
        assert any(expected_substrings[0] in h for h in tbl.schema.headers), (
            f"Expected RTL header {expected_substrings[0]!r} in {tbl.schema.headers!r}"
        )


def test_auto_detect_bilingual_hebrew_english_invoice() -> None:
    """Bilingual Hebrew+English invoice must still trigger probe and detect 'he', not lock 'en'."""
    font_path = _find_font("he")
    if font_path is None or not features.check("raqm") or not _is_script_model_installed("he"):
        pytest.skip("Hebrew font, libraqm, or Hebrew model not installed locally")

    rows = [
        ["Product / מוצר", "SKU", "כמות", "מחיר", "סה״כ"],
        ["מחשב נייד Lenovo", "LNV-14", "2", "4,200 ₪", "8,400 ₪"],
        ["מקלדת אלחוטית", "KB-900", "5", "220 ₪", "1,100 ₪"],
        ["שירות תמיכה שנתי", "SUP-YR", "1", "1,500 ₪", "1,500 ₪"],
    ]
    pdf_bytes = _images_to_scanned_pdf_bytes([_render_table_page(rows, font_path, rtl=True)])

    res = extract_tables(
        pdf_bytes,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            workers=1,
            deskew=False,
        ),
    )

    assert res.detected_ocr_lang == "he"
    assert len(res.groups) == 1
    csv_text = res.groups[0].to_csv_string()
    assert "מחשב נייד" in csv_text
    assert "מקלדת" in csv_text
    assert "LNV-14" in csv_text


def test_auto_detect_numeric_page1_defers_to_cyrillic_page2_and_locks_page3() -> None:
    """Numeric-only Page 1 must NOT lock 'en'; Page 2 detects Russian and locks Page 3."""
    font_path = _find_font("ru")
    if font_path is None or not _is_script_model_installed("cyrillic"):
        pytest.skip("Cyrillic font or model not installed locally")

    p1_numeric = _render_table_page(
        [
            ["2021", "2022", "2023", "2024", "2025"],
            ["100.50", "200.75", "310.00", "425.25", "512.80"],
            ["12,400", "14,800", "16,200", "19,500", "22,100"],
            ["98.5%", "99.1%", "99.4%", "99.7%", "99.9%"],
        ],
        font_path,
    )
    ru_rows_p2 = [
        ["Наименование товара", "Категория", "Количество", "Цена", "Итого"],
        ["Ноутбук офисный", "Техника", "4", "65 000 ₽", "260 000 ₽"],
        ["Клавиатура беспроводная", "Периферия", "10", "3 400 ₽", "34 000 ₽"],
    ]
    ru_rows_p3 = [
        ["Наименование товара", "Категория", "Количество", "Цена", "Итого"],
        ["Монитор широкоформатный", "Техника", "6", "28 500 ₽", "171 000 ₽"],
        ["Годовое обслуживание", "Услуги", "1", "45 000 ₽", "45 000 ₽"],
    ]
    pdf_bytes = _images_to_scanned_pdf_bytes(
        [
            p1_numeric,
            _render_table_page(ru_rows_p2, font_path),
            _render_table_page(ru_rows_p3, font_path),
        ]
    )

    probe_pages_triggered = 0
    backend = OpenCVBackend()
    orig_auto = backend._auto_detect_and_recognize

    def _spy_auto(*args: Any, **kwargs: Any) -> Any:
        nonlocal probe_pages_triggered
        probe_pages_triggered += 1
        return orig_auto(*args, **kwargs)

    backend._auto_detect_and_recognize = _spy_auto  # type: ignore[method-assign]

    res = extract_tables(
        pdf_bytes,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            ocr_lang_hint="ru",
            workers=1,
            deskew=False,
        ),
        backend=backend,
    )

    assert res.ocr_pages == 3
    assert res.detected_ocr_lang == "ru"
    # Auto-detect ran on Page 1 (deferred) + Page 2 (locked 'ru'), and skipped Page 3 completely!
    assert probe_pages_triggered == 2
    combined = "\n".join(g.to_csv_string() for g in res.groups)
    assert "Ноутбук офисный" in combined
    assert "Годовое обслуживание" in combined


def test_auto_detect_hint_short_circuits_and_parallel_workers_reuse_locked_lang() -> None:
    """Hint puts Cyrillic first (1 probe total) and parallel `workers=2` reuses locked lang."""
    font_path = _find_font("ru")
    if font_path is None or not _is_script_model_installed("cyrillic"):
        pytest.skip("Cyrillic font or model not installed locally")

    ru_rows_1 = [
        ["Наименование товара", "Категория", "Количество", "Цена", "Итого"],
        ["Ноутбук офисный", "Техника", "4", "65 000 ₽", "260 000 ₽"],
        ["Клавиатура беспроводная", "Периферия", "10", "3 400 ₽", "34 000 ₽"],
    ]
    ru_rows_2 = [
        ["Наименование товара", "Категория", "Количество", "Цена", "Итого"],
        ["Монитор широкоформатный", "Техника", "6", "28 500 ₽", "171 000 ₽"],
        ["Годовое обслуживание", "Услуги", "1", "45 000 ₽", "45 000 ₽"],
    ]
    pdf_bytes = _images_to_scanned_pdf_bytes(
        [
            _render_table_page(ru_rows_1, font_path),
            _render_table_page(ru_rows_2, font_path),
        ]
    )

    probed_candidates: list[str] = []
    backend = OpenCVBackend()
    orig_probe = backend._probe_candidate_rec

    def _spy_probe(
        probe_crops: Any,
        cand_code: str,
        config: Any,
        accelerator: Any,
    ) -> Any:
        probed_candidates.append(cand_code)
        return orig_probe(probe_crops, cand_code, config, accelerator)

    backend._probe_candidate_rec = _spy_probe  # type: ignore[method-assign]

    res = extract_tables(
        pdf_bytes,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            ocr_lang_hint="ru",
            workers=2,
            deskew=False,
        ),
        backend=backend,
    )

    assert res.ocr_pages == 2
    assert res.detected_ocr_lang == "ru"
    # Hint placed Cyrillic first -> short-circuited after ONLY 1 candidate probe!
    assert probed_candidates == ["cyrillic"]
    assert len(res.groups) == 1
    csv_text = res.groups[0].to_csv_string()
    assert "Ноутбук офисный" in csv_text
    assert "Годовое обслуживание" in csv_text


def test_auto_detect_numeric_heavy_russian_bank_statement_header_first() -> None:
    """80%-numeric Russian bank statement locks 'ru' via header-first crop selection."""
    font_path = _find_font("ru")
    if font_path is None or not _is_script_model_installed("cyrillic"):
        pytest.skip("Cyrillic font or model not installed locally")

    rows = [
        ["Код", "Дата операции", "Дебет", "Кредит", "Остаток"],
        *[
            [
                str(10040 + i),
                f"2026-11-{i + 1:02d}",
                f"{i * 1250 + 500:.2f}",
                "0.00",
                f"{50000 - i * 1250:.2f}",
            ]
            for i in range(12)
        ],
    ]
    pdf_bytes = _images_to_scanned_pdf_bytes([_render_table_page(rows, font_path)])

    res = extract_tables(
        pdf_bytes,
        ExtractionConfig(device="cpu", text_source="ocr", ocr_lang="auto", workers=1, deskew=False),
    )
    assert res.ocr_pages == 1
    assert res.detected_ocr_lang == "ru"
    assert len(res.groups) == 1
    csv_text = res.groups[0].to_csv_string()
    assert "Дата операции" in csv_text
    assert "Дебет" in csv_text
    assert "Остаток" in csv_text


@pytest.mark.parametrize(
    ("lang", "expected_script", "rtl", "angle", "rows", "expected_substrings"),
    [
        (
            "ru",
            "cyrillic",
            False,
            2.2,
            [
                ["Наименование", "Отдел", "Кол-во", "Сумма"],
                ["Ноутбук корпоративный", "ИТ", "4", "260 000"],
                ["Монитор офисный", "ИТ", "6", "171 000"],
                ["Кресло эргономичное", "Офис", "8", "144 000"],
            ],
            ("Наименование", "Ноутбук", "Монитор"),
        ),
        (
            "he",
            "he",
            True,
            -2.0,
            [
                ["שם הפריט", "מחלקה", "כמות", "סכום"],
                ["מחשב נייד", "מערכות מידע", "4", "12,800"],
                ["מקלדת אלחוטית", "ציוד משרדי", "10", "1,800"],
                ["שירות תמיכה", "תפעול", "1", "2,500"],
            ],
            ("מחשב נייד", "מקלדת", "שירות"),
        ),
    ],
    ids=["blurred-tilted-ru", "blurred-tilted-he"],
)
def test_auto_detect_blurred_tilted_low_quality_jpeg_scans(
    lang: str,
    expected_script: str,
    rtl: bool,
    angle: float,
    rows: list[list[str]],
    expected_substrings: tuple[str, ...],
) -> None:
    """Auto-detect works reliably on tilted, slightly blurred, compressed JPEG scans."""
    font_path = _find_font(lang)
    if font_path is None or not _is_script_model_installed(expected_script):
        pytest.skip(f"Font or model not installed for {lang}")
    if rtl and not features.check("raqm"):
        pytest.skip("Pillow libraqm required to render RTL test fixtures")

    img = _render_table_page(
        rows,
        font_path,
        rtl=rtl,
        col_widths=(440, 340, 190, 260),
    )
    degraded = img.filter(ImageFilter.GaussianBlur(radius=0.6)).rotate(
        angle, expand=True, fillcolor="white"
    )
    jbuf = io.BytesIO()
    degraded.save(jbuf, format="JPEG", quality=72)
    jbuf.seek(0)
    jpeg_im = Image.open(jbuf).convert("RGB")
    pdf_buf = io.BytesIO()
    jpeg_im.save(pdf_buf, format="PDF", resolution=200.0)

    res = extract_tables(
        pdf_buf.getvalue(),
        ExtractionConfig(device="cpu", text_source="ocr", ocr_lang="auto", workers=1, deskew=True),
    )
    assert res.ocr_pages == 1
    assert res.detected_ocr_lang == lang
    assert len(res.groups) >= 1
    csv_text = "\n".join(g.to_csv_string() for g in res.groups)
    missing = [sub for sub in expected_substrings if sub not in csv_text]
    assert not missing, (
        f"Blurred/tilted {lang} scan missed {missing} "
        f"({len(expected_substrings) - len(missing)}/{len(expected_substrings)}):\n{csv_text}"
    )


def _render_prose_cover_page(
    lines: list[str],
    font_path: str,
    *,
    rtl: bool = False,
) -> Image.Image:
    """Render a realistic scanned cover / memo page containing only prose (no table)."""
    img = Image.new("RGB", (1400, 900), (249, 248, 244))
    draw = ImageDraw.Draw(img)
    title_font = ImageFont.truetype(font_path, 34)
    body_font = ImageFont.truetype(font_path, 24)
    has_raqm = bool(features.check("raqm"))
    kw: dict[str, Any] = {"direction": "rtl"} if (rtl and has_raqm) else {}

    y = 110
    for idx, line in enumerate(lines):
        fnt = title_font if idx == 0 else body_font
        if rtl:
            bbox = draw.textbbox((0, 0), line, font=fnt, **kw)
            tw = max(0, int(bbox[2] - bbox[0]))
            draw.text((max(80, 1300 - tw), y), line, fill=(24, 24, 28), font=fnt, **kw)
        else:
            draw.text((90, y), line, fill=(24, 24, 28), font=fnt, **kw)
        y += 68 if idx == 0 else 48
    return img


@pytest.mark.parametrize("workers", [1, 2], ids=["seq-workers1", "par-workers2"])
def test_auto_detect_cover_page_without_table_defers_to_page2_hebrew(
    workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Page 1 prose-only cover (no table) skips Rec; Page 2 locks Hebrew; Page 3 reuses it."""
    he_font = _find_font("he")
    if he_font is None or not _is_script_model_installed("he"):
        pytest.skip("Hebrew font or model not installed locally")
    if not features.check("raqm"):
        pytest.skip("Pillow libraqm required to render RTL Hebrew test fixture")

    cover_page = _render_prose_cover_page(
        [
            "דוח רבעוני לסיכום רכישות ציוד משרדי",
            "מסמך זה מסכם את ההוצאות הרבעוניות של מחלקת התפעול והמחשוב.",
            "כל הנתונים בעמודים הבאים נאספו מתוך חשבוניות הספקים המאושרים.",
            "נא לעיין בטבלאות המפורטות בעמודים הבאים לצורך אישור תקציבי.",
        ],
        he_font,
        rtl=True,
    )
    table_p2 = _render_table_page(
        [
            ["שם המוצר", "קטגוריה", "כמות", "מחיר יחידה", "סה״כ"],
            ["מחשב נייד משרדי", "מחשבים", "4", "3,200", "12,800"],
            ["מקלדת אלחוטית", "ציוד היקפי", "10", "180", "1,800"],
        ],
        he_font,
        rtl=True,
    )
    table_p3 = _render_table_page(
        [
            ["שם המוצר", "קטגוריה", "כמות", "מחיר יחידה", "סה״כ"],
            ["תחנת עגינה", "אביזרים", "6", "450", "2,700"],
            ["שירות תמיכה שנתי", "שירותים", "2", "2,500", "5,000"],
        ],
        he_font,
        rtl=True,
    )
    table_p4 = _render_table_page(
        [
            ["שם המוצר", "קטגוריה", "כמות", "מחיר יחידה", "סה״כ"],
            ["מסך רחב למשרד", "מסכים", "3", "1,400", "4,200"],
            ["עכבר ארגונומי", "ציוד היקפי", "8", "120", "960"],
        ],
        he_font,
        rtl=True,
    )
    pdf_bytes = _images_to_scanned_pdf_bytes([cover_page, table_p2, table_p3, table_p4])

    auto_detect_calls = 0
    orig_auto = OpenCVBackend._auto_detect_and_recognize

    def _spy_auto(self: OpenCVBackend, *args: Any, **kwargs: Any) -> Any:
        nonlocal auto_detect_calls
        auto_detect_calls += 1
        return orig_auto(self, *args, **kwargs)

    monkeypatch.setattr(OpenCVBackend, "_auto_detect_and_recognize", _spy_auto)
    backend = OpenCVBackend()

    res = extract_tables(
        pdf_bytes,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            workers=workers,
            deskew=False,
        ),
        backend=backend,
    )

    assert res.ocr_pages == 4
    assert res.detected_ocr_lang == "he"
    # Page 1 had no table (0 Rec probes), Page 2 locked 'he', Pages 3 & 4 reused lock!
    assert auto_detect_calls == 1
    assert len(res.groups) == 1
    assert res.groups[0].page_numbers == [2, 3, 4]
    csv_text = res.groups[0].to_csv_string()
    assert "מחשב נייד" in csv_text
    assert "מקלדת" in csv_text
    assert "שירות תמיכה" in csv_text
    assert "מסך רחב" in csv_text


def test_auto_detect_blank_page1_then_russian_page2_and_tableless_doc() -> None:
    """Blank separator Page 1 defers detection to Russian Page 2; tableless scan returns None."""
    ru_font = _find_font("ru")
    if ru_font is None or not _is_script_model_installed("cyrillic"):
        pytest.skip("Cyrillic font or model not installed locally")

    blank_p1 = Image.new("RGB", (1400, 900), (250, 249, 246))
    ru_p2 = _render_table_page(
        [
            ["Наименование товара", "Категория", "Количество", "Цена", "Итого"],
            ["Ноутбук офисный", "Техника", "4", "65 000 ₽", "260 000 ₽"],
            ["Клавиатура беспроводная", "Периферия", "10", "3 400 ₽", "34 000 ₽"],
        ],
        ru_font,
    )
    pdf_blank_then_ru = _images_to_scanned_pdf_bytes([blank_p1, ru_p2])

    res = extract_tables(
        pdf_blank_then_ru,
        ExtractionConfig(
            device="cpu", text_source="auto", ocr_lang="auto", workers=1, deskew=False
        ),
    )
    assert res.ocr_pages == 2
    assert res.detected_ocr_lang == "ru"
    assert len(res.groups) == 1
    assert res.groups[0].page_numbers == [2]
    csv_text = res.groups[0].to_csv_string()
    assert "Ноутбук офисный" in csv_text
    assert "Клавиатура беспроводная" in csv_text

    # Document with ZERO tables on any page must not falsely report detected_ocr_lang="en".
    prose_only = _images_to_scanned_pdf_bytes(
        [
            _render_prose_cover_page(
                [
                    "Сопроводительное письмо к отчету",
                    "В данном документе отсутствуют таблицы и числовые ведомости.",
                    "Пожалуйста, обратитесь к приложению для просмотра сводных данных.",
                ],
                ru_font,
            )
        ]
    )
    res_empty = extract_tables(
        prose_only,
        ExtractionConfig(
            device="cpu", text_source="auto", ocr_lang="auto", workers=1, deskew=False
        ),
    )
    assert len(res_empty.groups) == 0
    assert res_empty.detected_ocr_lang is None


def test_auto_detect_recovers_arabic_from_moderate_conf_wrong_180_doc_ori_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real E2E: a moderate-confidence (0.76) wrong 180° doc_ori flip on an upright Arabic scan
    is caught by real RapidOCR orientation_probe, undone to 0° (no '0°' warning), and locks 'ar'
    instead of hallucinating 'ja'.
    """
    from pdf_table_extractor.layout import OrientationClassifier, OrientationPrediction

    ar_pdf = Path(__file__).parent / "fixtures" / "scanned_languages" / "scan_ar.pdf"
    if not ar_pdf.is_file() or not _is_script_model_installed("ar"):
        pytest.skip("Arabic fixture or model not installed locally")

    monkeypatch.setattr(
        OrientationClassifier,
        "predict",
        lambda _self, _img: OrientationPrediction(
            angle_deg=180, rotate_cw_to_upright=180, confidence=0.76
        ),
    )

    res = extract_tables(
        ar_pdf,
        ExtractionConfig(
            device="cpu", text_source="auto", ocr_lang="auto", auto_rotate=True, workers=1
        ),
    )

    assert res.detected_ocr_lang == "ar"
    assert res.rotated_pages == {}
    assert not any("auto-rotated" in w for w in res.warnings)
    assert len(res.groups) == 1
    assert len(res.groups[0].rows) == 3
    assert count_script_chars(res.groups[0].to_csv_string(), "ar") >= 15


def test_auto_detect_degraded_page1_does_not_poison_arabic_page2() -> None:
    """Real E2E (zero mocks): an upside-down degraded Arabic table on Page 1 must not lock the
    document onto PP-OCRv6/'ja'; readable Arabic Page 2 still probes and locks 'ar'.
    """
    from PIL import ImageEnhance, ImageFilter

    from pdf_table_extractor.pdf_loader import load_input_pages

    ar_pdf = Path(__file__).parent / "fixtures" / "scanned_languages" / "scan_ar.pdf"
    if not ar_pdf.is_file() or not _is_script_model_installed("ar"):
        pytest.skip("Arabic fixture or model not installed locally")

    pages, _, _, _ = load_input_pages(ar_pdf, dpi=200)
    clean_p2 = pages[0].image
    # Page 1: upside-down + blurred + faded Arabic table (still has borders, low OCR conf).
    degraded_p1 = ImageEnhance.Contrast(
        clean_p2.rotate(180, expand=True).filter(ImageFilter.GaussianBlur(radius=1.8))
    ).enhance(0.55)
    two_page_pdf = _images_to_scanned_pdf_bytes([degraded_p1, clean_p2])

    res = extract_tables(
        two_page_pdf,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            auto_rotate=False,
            workers=1,
            deskew=False,
        ),
    )

    assert res.ocr_pages == 2
    assert res.detected_ocr_lang == "ar"
    all_csv = "\n".join(g.to_csv_string() for g in res.groups)
    assert count_script_chars(all_csv, "ar") >= 15
    assert count_script_chars(all_csv, "ja") == 0


@pytest.mark.parametrize("fixture_name", ["scan_ar.pdf", "scan_fa.pdf"])
@pytest.mark.parametrize("rot_deg", [90, 180, 270])
def test_auto_detect_rotated_arabic_and_persian_scans_all_orientations(
    fixture_name: str,
    rot_deg: int,
) -> None:
    """Real E2E (zero mocks): rotated Arabic & Persian scans recover upright orientation and
    lock 'ar' cleanly across 90°, 180°, and 270° without hallucinating 'ja'.
    """
    from pdf_table_extractor.pdf_loader import load_input_pages

    fixture_path = Path(__file__).parent / "fixtures" / "scanned_languages" / fixture_name
    if not fixture_path.is_file() or not _is_script_model_installed("ar"):
        pytest.skip(f"{fixture_name} or Arabic model not installed locally")

    pages, _, _, _ = load_input_pages(fixture_path, dpi=200)
    rotated_img = pages[0].image.rotate(-rot_deg, expand=True)

    res = extract_tables(
        rotated_img,
        ExtractionConfig(
            device="cpu",
            text_source="auto",
            ocr_lang="auto",
            auto_rotate=True,
            workers=1,
        ),
    )

    assert res.detected_ocr_lang == "ar"
    assert res.rotated_pages == {1: (360 - rot_deg) % 360}
    assert len(res.groups) == 1
    assert len(res.groups[0].rows) == 3
    csv_text = res.groups[0].to_csv_string()
    assert count_script_chars(csv_text, "ar") >= 15
    assert count_script_chars(csv_text, "ja") == 0


def test_scan_ru_extracts_clean_cyrillic_summa_header() -> None:
    """Real E2E: cyrillic_PP-OCRv3 mixed-script 'CуMма' on scan_ru.pdf is normalized to 'Сумма'."""
    ru_pdf = Path(__file__).parent / "fixtures" / "scanned_languages" / "scan_ru.pdf"
    if not ru_pdf.is_file() or not _is_script_model_installed("cyrillic"):
        pytest.skip("scan_ru.pdf fixture or Cyrillic model not installed locally")

    res = extract_tables(
        ru_pdf,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            workers=1,
        ),
    )

    assert res.detected_ocr_lang == "ru"
    assert len(res.groups) == 1
    tbl = res.groups[0]
    assert len(tbl.schema.headers) == 4
    assert tbl.schema.headers[3] == "\u0421\u0443\u043c\u043c\u0430"  # Сумма
    assert all("\u0400" <= ch <= "\u04ff" for ch in tbl.schema.headers[3])
    assert len(tbl.rows) == 3


@pytest.mark.parametrize(
    ("fixture_name", "cross_hint", "expected_lang"),
    [
        ("scan_ka.pdf", "te", "ka"),
        ("scan_te.pdf", "ka", "te"),
    ],
    ids=["kannada-with-telugu-hint", "telugu-with-kannada-hint"],
)
def test_auto_detect_cross_hint_telugu_kannada_disambiguation_e2e(
    fixture_name: str,
    cross_hint: str,
    expected_lang: str,
) -> None:
    """Real E2E: promoting `te` or `ka` via `ocr_lang_hint` must never short-circuit <0.90 or skip
    `extra_cands`, preserving exact Telugu vs Kannada disambiguation.
    """
    pdf_path = Path(__file__).parent / "fixtures" / "scanned_languages" / fixture_name
    if (
        not pdf_path.is_file()
        or not _is_script_model_installed("te")
        or not _is_script_model_installed("ka")
    ):
        pytest.skip("Telugu/Kannada fixtures or models not installed locally")

    res = extract_tables(
        pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="ocr",
            ocr_lang="auto",
            ocr_lang_hint=cross_hint,
            workers=1,
        ),
    )
    assert res.detected_ocr_lang == expected_lang
    assert res.ocr_lang_uncertain is False
    assert len(res.groups) == 1
    assert len(res.groups[0].rows) == 3
