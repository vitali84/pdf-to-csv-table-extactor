#!/usr/bin/env python3
"""Generate realistic flatbed-scanned static PDF fixtures for ALL 51 built-in languages.

Creates deterministic, authentic-looking scanned PDFs (paper tint, uneven scanner lighting,
subtle paper grain & dust specks, slight office-scanner tilt, mild optical blur, and JPEG
compression) under `tests/fixtures/scanned_languages/` alongside a ground-truth
`manifest.json` used by `scripts/validate_all_languages_e2e.py`.

Usage:
    uv run --extra rtl python scripts/generate_language_scan_fixtures.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from pdf_table_extractor.languages import _BUILTIN_PACKS

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "tests" / "fixtures" / "scanned_languages"


@dataclass(frozen=True, slots=True)
class LanguageFixture:
    """Scanned table ground-truth fixture for one built-in language."""

    code: str
    script_group: str
    expected_auto_codes: tuple[str, ...]
    rtl: bool
    rows: tuple[tuple[str, str, str, str], ...]
    font_key: str = "latin"


# Authentic 4-row x 4-column (header + 3 rows) fixtures for ALL 51 built-in languages.
LANGUAGE_FIXTURES: dict[str, LanguageFixture] = {
    # --- Default / Global Latin (27 packs) ---
    "en": LanguageFixture(
        code="en",
        script_group="EN",
        expected_auto_codes=("en",),
        rtl=False,
        rows=(
            ("Product Name", "Category", "Qty", "Total"),
            ("Office Laptop", "Hardware", "4", "3200"),
            ("Wireless Keyboard", "Accessories", "10", "1800"),
            ("Annual Support", "Services", "1", "2500"),
        ),
    ),
    "latin": LanguageFixture(
        code="latin",
        script_group="LATIN",
        expected_auto_codes=("en", "latin"),
        rtl=False,
        rows=(
            ("Nomen Producti", "Categoria", "Copia", "Summa"),
            ("Computatrum Portatile", "Apparatus", "4", "3200"),
            ("Claviatura Sine Filo", "Accessoria", "10", "1800"),
            ("Auxilium Annuum", "Officia", "1", "2500"),
        ),
    ),
    "de": LanguageFixture(
        code="de",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "de"),
        rtl=False,
        rows=(
            ("Produktname", "Kategorie", "Menge", "Gesamt"),
            ("Bürostuhl Ergonomisch", "Möbel", "4", "3200"),
            ("Kabellose Tastatur", "Zubehör", "10", "1800"),
            ("Jährliche Wartung", "Größe", "1", "2500"),
        ),
    ),
    "fr": LanguageFixture(
        code="fr",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "fr"),
        rtl=False,
        rows=(
            ("Nom du Produit", "Catégorie", "Qté", "Total"),
            ("Ordinateur Portable", "Matériel", "4", "3200"),
            ("Clavier Sans Fil", "Accessoires", "10", "1800"),
            ("Assistance Annuelle", "Réseau", "1", "2500"),
        ),
    ),
    "es": LanguageFixture(
        code="es",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "es"),
        rtl=False,
        rows=(
            ("Nombre del Producto", "Categoría", "Cant.", "Total"),
            ("Portátil de Oficina", "Tecnología", "4", "3200"),
            ("Teclado Inalámbrico", "Accesorios", "10", "1800"),
            ("Soporte Técnico Anual", "Diseño", "1", "2500"),
        ),
    ),
    "it": LanguageFixture(
        code="it",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "it"),
        rtl=False,
        rows=(
            ("Nome Prodotto", "Categoria", "Quantità", "Totale"),
            ("Computer Portatile", "Informatica", "4", "3200"),
            ("Tastiera Senza Fili", "Accessori", "10", "1800"),
            ("Assistenza Annuale", "Qualità", "1", "2500"),
        ),
    ),
    "pt": LanguageFixture(
        code="pt",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "pt"),
        rtl=False,
        rows=(
            ("Descrição do Item", "Categoria", "Qtd.", "Total"),
            ("Computador Portátil", "Informática", "4", "3200"),
            ("Teclado Sem Fio", "Acessórios", "10", "1800"),
            ("Manutenção Anual", "Serviços", "1", "2500"),
        ),
    ),
    "nl": LanguageFixture(
        code="nl",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "nl"),
        rtl=False,
        rows=(
            ("Productnaam", "Categorie", "Aantal", "Totaal"),
            ("Zakelijke Laptop", "Apparatuur", "4", "3200"),
            ("Draadloos Toetsenbord", "Accessoires", "10", "1800"),
            ("Jaarlijks Onderhoud", "Diensten", "1", "2500"),
        ),
    ),
    "pl": LanguageFixture(
        code="pl",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "pl"),
        rtl=False,
        rows=(
            ("Nazwa Produktu", "Kategoria", "Ilość", "Razem"),
            ("Komputer Przenośny", "Sprzęt", "4", "3200"),
            ("Klawiatura Bezprzewodowa", "Akcesoria", "10", "1800"),
            ("Wsparcie Techniczne", "Usługi", "1", "2500"),
        ),
    ),
    "sv": LanguageFixture(
        code="sv",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "sv"),
        rtl=False,
        rows=(
            ("Produktnamn", "Kategori", "Antal", "Totalt"),
            ("Bärbar Dator", "Hårdvara", "4", "3200"),
            ("Trådlöst Tangentbord", "Tillbehör", "10", "1800"),
            ("Årlig Supporttjänst", "Tjänster", "1", "2500"),
        ),
    ),
    "da": LanguageFixture(
        code="da",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "da"),
        rtl=False,
        rows=(
            ("Produktnavn", "Kategori", "Antal", "Beløb"),
            ("Bærbar Computer", "Udstyr", "4", "3200"),
            ("Trådløst Tastatur", "Tilbehør", "10", "1800"),
            ("Årlig Vedligeholdelse", "Størrelse", "1", "2500"),
        ),
    ),
    "fi": LanguageFixture(
        code="fi",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "fi"),
        rtl=False,
        rows=(
            ("Tuotteen Nimi", "Kategoria", "Määrä", "Yhteensä"),
            ("Kannettava Tietokone", "Laitteisto", "4", "3200"),
            ("Langaton Näppäimistö", "Tarvikkeet", "10", "1800"),
            ("Vuotuinen Tukipalvelu", "Palvelut", "1", "2500"),
        ),
    ),
    "no": LanguageFixture(
        code="no",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "no"),
        rtl=False,
        rows=(
            ("Produktnavn", "Kategori", "Antall", "Beløp"),
            ("Bærbar Datamaskin", "Utstyr", "4", "3200"),
            ("Trådløst Tastatur", "Tilbehør", "10", "1800"),
            ("Årlig Brukerstøtte", "Tjenester", "1", "2500"),
        ),
    ),
    "cs": LanguageFixture(
        code="cs",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "cs"),
        rtl=False,
        rows=(
            ("Název Produktu", "Kategorie", "Množství", "Celkem"),
            ("Přenosný Počítač", "Zařízení", "4", "3200"),
            ("Bezdrátová Klávesnice", "Příslušenství", "10", "1800"),
            ("Roční Technická Podpora", "Služby", "1", "2500"),
        ),
    ),
    "hu": LanguageFixture(
        code="hu",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "hu"),
        rtl=False,
        rows=(
            ("Termék Neve", "Kategória", "Mennyiség", "Összeg"),
            ("Hordozható Számítógép", "Eszközök", "4", "3200"),
            ("Vezeték Nélküli Billentyű", "Kiegészítő", "10", "1800"),
            ("Éves Támogatási Díj", "Szolgáltatás", "1", "2500"),
        ),
    ),
    "ro": LanguageFixture(
        code="ro",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "ro"),
        rtl=False,
        rows=(
            ("Denumire Produs", "Categorie", "Cantitate", "Total"),
            ("Laptop de Birou", "Echipamente", "4", "3200"),
            ("Tastatură Fără Fir", "Accesorii", "10", "1800"),
            ("Întreținere Anuală", "Servicii", "1", "2500"),
        ),
    ),
    "tr": LanguageFixture(
        code="tr",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "tr"),
        rtl=False,
        rows=(
            ("Ürün Adı", "Kategori", "Miktar", "Toplam"),
            ("Taşınabilir Bilgisayar", "Donanım", "4", "3200"),
            ("Kablosuz Klavye", "Aksesuarlar", "10", "1800"),
            ("Yıllık Teknik Destek", "Hizmetler", "1", "2500"),
        ),
    ),
    "vi": LanguageFixture(
        code="vi",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "vi"),
        rtl=False,
        rows=(
            ("Tên Sản Phẩm", "Danh Mục", "Số Lượng", "Tổng Cộng"),
            ("Máy Tính Xách Tay", "Thiết Bị", "4", "3200"),
            ("Bàn Phím Không Dây", "Phụ Kiện", "10", "1800"),
            ("Hỗ Trợ Kỹ Thuật", "Dịch Vụ", "1", "2500"),
        ),
    ),
    "id": LanguageFixture(
        code="id",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "id"),
        rtl=False,
        rows=(
            ("Nama Produk", "Kategori", "Jumlah", "Total"),
            ("Komputer Jinjing", "Perangkat", "4", "3200"),
            ("Papan Ketik Nirkabel", "Aksesori", "10", "1800"),
            ("Dukungan Tahunan", "Layanan", "1", "2500"),
        ),
    ),
    "sw": LanguageFixture(
        code="sw",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "sw"),
        rtl=False,
        rows=(
            ("Jina la Bidhaa", "Kundi", "Idadi", "Jumla"),
            ("Kompyuta Mpakato", "Vifaa", "4", "3200"),
            ("Kibodi Bila Waya", "Nyongeza", "10", "1800"),
            ("Huduma ya Mwaka", "Huduma", "1", "2500"),
        ),
    ),
    "tl": LanguageFixture(
        code="tl",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "tl"),
        rtl=False,
        rows=(
            ("Pangalan ng Produkto", "Kategorya", "Dami", "Kabuuan"),
            ("Kompyuter sa Opisina", "Kagamitan", "4", "3200"),
            ("Walang Kawad na Tipaan", "Aksesorya", "10", "1800"),
            ("Taunang Suporta", "Serbisyo", "1", "2500"),
        ),
    ),
    "ms": LanguageFixture(
        code="ms",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "ms"),
        rtl=False,
        rows=(
            ("Nama Produk", "Kategori", "Kuantiti", "Jumlah"),
            ("Komputer Riba Pejabat", "Perkakasan", "4", "3200"),
            ("Papan Kekunci Tanpa Wayar", "Aksesori", "10", "1800"),
            ("Sokongan Tahunan", "Perkhidmatan", "1", "2500"),
        ),
    ),
    "uz": LanguageFixture(
        code="uz",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "uz"),
        rtl=False,
        rows=(
            ("Mahsulot Nomi", "Toifa", "Soni", "Jami"),
            ("Ofis Noutbuki", "Texnika", "4", "3200"),
            ("Simsiz Klaviatura", "Jihozlar", "10", "1800"),
            ("Yillik Texnik Xizmat", "Xizmatlar", "1", "2500"),
        ),
    ),
    "az": LanguageFixture(
        code="az",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "az"),
        rtl=False,
        rows=(
            ("Məhsulun Adı", "Kateqoriya", "Say", "Cəmi"),
            ("Ofis Kompüteri", "Texnika", "4", "3200"),
            ("Simsiz Klaviatura", "Aksesuar", "10", "1800"),
            ("İllik Texniki Dəstək", "Xidmətlər", "1", "2500"),
        ),
    ),
    "af": LanguageFixture(
        code="af",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "af"),
        rtl=False,
        rows=(
            ("Produknaam", "Kategorie", "Hoeveelheid", "Totaal"),
            ("Kantoor Skootrekenaar", "Hardeware", "4", "3200"),
            ("Koordlose Sleutelbord", "Bykomstighede", "10", "1800"),
            ("Jaarlikse Ondersteuning", "Dienste", "1", "2500"),
        ),
    ),
    "ca": LanguageFixture(
        code="ca",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "ca"),
        rtl=False,
        rows=(
            ("Nom del Producte", "Categoria", "Quantitat", "Total"),
            ("Ordinador Portàtil", "Maquinari", "4", "3200"),
            ("Teclat Sense Fil", "Accessoris", "10", "1800"),
            ("Manteniment Anual", "Serveis", "1", "2500"),
        ),
    ),
    "hr": LanguageFixture(
        code="hr",
        script_group="LATIN",
        expected_auto_codes=("en", "latin", "hr"),
        rtl=False,
        rows=(
            ("Naziv Proizvoda", "Kategorija", "Količina", "Ukupno"),
            ("Prijenosno Računalo", "Oprema", "4", "3200"),
            ("Bežična Tipkovnica", "Dodaci", "10", "1800"),
            ("Godišnje Održavanje", "Usluge", "1", "2500"),
        ),
    ),
    # --- Cyrillic & East Slavic (7 packs) ---
    "cyrillic": LanguageFixture(
        code="cyrillic",
        script_group="CYRILLIC",
        expected_auto_codes=("ru", "cyrillic"),
        rtl=False,
        rows=(
            ("Наименование", "Категория", "Кол-во", "Итого"),
            ("Ноутбук офисный", "Техника", "4", "3200"),
            ("Беспроводная мышь", "Периферия", "10", "1800"),
            ("Годовая поддержка", "Услуги", "1", "2500"),
        ),
    ),
    "ru": LanguageFixture(
        code="ru",
        script_group="CYRILLIC",
        expected_auto_codes=("ru", "cyrillic"),
        rtl=False,
        rows=(
            ("Наименование товара", "Категория", "Количество", "Сумма"),
            ("Ноутбук офисный", "Техника", "4", "3200"),
            ("Клавиатура беспроводная", "Периферия", "10", "1800"),
            ("Годовое обслуживание", "Услуги", "1", "2500"),
        ),
    ),
    "uk": LanguageFixture(
        code="uk",
        script_group="CYRILLIC",
        expected_auto_codes=("ru", "uk", "cyrillic"),
        rtl=False,
        rows=(
            ("Назва товару", "Категорія", "Кількість", "Разом"),
            ("Ноутбук офісний", "Техніка", "4", "3200"),
            ("Бездротова клавіатура", "Периферія", "10", "1800"),
            ("Річна підтримка", "Послуги", "1", "2500"),
        ),
    ),
    "bg": LanguageFixture(
        code="bg",
        script_group="CYRILLIC",
        expected_auto_codes=("ru", "bg", "cyrillic"),
        rtl=False,
        rows=(
            ("Име на продукта", "Категория", "Количество", "Общо"),
            ("Преносим компютър", "Техника", "4", "3200"),
            ("Безжична клавиатура", "Аксесоари", "10", "1800"),
            ("Годишна поддръжка", "Услуги", "1", "2500"),
        ),
    ),
    "sr": LanguageFixture(
        code="sr",
        script_group="CYRILLIC",
        expected_auto_codes=("ru", "sr", "cyrillic"),
        rtl=False,
        rows=(
            ("Назив производа", "Категорија", "Количина", "Укупно"),
            ("Преносни рачунар", "Опрема", "4", "3200"),
            ("Бежична тастатура", "Додаци", "10", "1800"),
            ("Годишње одржавање", "Услуге", "1", "2500"),
        ),
    ),
    "be": LanguageFixture(
        code="be",
        script_group="CYRILLIC",
        expected_auto_codes=("ru", "be", "cyrillic"),
        rtl=False,
        rows=(
            ("Назва тавару", "Катэгорыя", "Колькасць", "Разам"),
            ("Ноўтбук офісны", "Тэхніка", "4", "3200"),
            ("Бесправадная клавіятура", "Перыферыя", "10", "1800"),
            ("Гадавая падтрымка", "Паслугі", "1", "2500"),
        ),
    ),
    "eslav": LanguageFixture(
        code="eslav",
        script_group="ESLAV",
        expected_auto_codes=("ru", "eslav", "cyrillic"),
        rtl=False,
        rows=(
            ("Наименование", "Раздел", "Количество", "Итого"),
            ("Компьютер рабочий", "Техника", "4", "3200"),
            ("Монитор настольный", "Оборудование", "10", "1800"),
            ("Сервисный договор", "Услуги", "1", "2500"),
        ),
    ),
    # --- Right-to-Left Arabic & Hebrew (4 packs) ---
    "ar": LanguageFixture(
        code="ar",
        script_group="ARABIC",
        expected_auto_codes=("ar",),
        rtl=True,
        font_key="arabic",
        rows=(
            ("اسم المنتج", "الفئة", "الكمية", "الإجمالي"),
            ("حاسوب محمول", "أجهزة", "4", "3200"),
            ("لوحة مفاتيح لاسلكية", "ملحقات", "10", "1800"),
            ("خدمة الدعم السنوي", "خدمات", "1", "2500"),
        ),
    ),
    "fa": LanguageFixture(
        code="fa",
        script_group="ARABIC",
        expected_auto_codes=("ar", "fa"),
        rtl=True,
        font_key="arabic",
        rows=(
            ("نام محصول", "دسته‌بندی", "تعداد", "مجموع"),
            ("رایانه همراه اداری", "سخت‌افزار", "4", "3200"),
            ("صفحه‌کلید بی‌سیم", "لوازم جانبی", "10", "1800"),
            ("پشتیبانی سالانه", "خدمات", "1", "2500"),
        ),
    ),
    "ur": LanguageFixture(
        code="ur",
        script_group="ARABIC",
        expected_auto_codes=("ar", "ur"),
        rtl=True,
        font_key="arabic",
        rows=(
            ("مصنوع کا نام", "زمرہ", "تعداد", "کل رقم"),
            ("دفتری کمپیوٹر", "آلات", "4", "3200"),
            ("تار کے بغیر کی بورڈ", "لوازمات", "10", "1800"),
            ("سالانہ معاونت", "خدمات", "1", "2500"),
        ),
    ),
    "he": LanguageFixture(
        code="he",
        script_group="HEBREW",
        expected_auto_codes=("he",),
        rtl=True,
        font_key="hebrew",
        rows=(
            ("שם המוצר", "קטגוריה", "כמות", "סה״כ"),
            ("מחשב נייד משרדי", "מחשבים", "4", "3200"),
            ("מקלדת אלחוטית", "ציוד היקפי", "10", "1800"),
            ("שירות תמיכה שנתי", "שירותים", "1", "2500"),
        ),
    ),
    # --- East Asian CJK (4 packs) ---
    "zh": LanguageFixture(
        code="zh",
        script_group="CH",
        expected_auto_codes=("zh",),
        rtl=False,
        font_key="cjk",
        rows=(
            ("商品名称", "类别", "数量", "总金额"),
            ("办公笔记本电脑", "硬件设备", "4", "3200"),
            ("无线静音键盘", "外设配件", "10", "1800"),
            ("年度技术支持", "服务项目", "1", "2500"),
        ),
    ),
    "zh_tw": LanguageFixture(
        code="zh_tw",
        script_group="CHINESE_CHT",
        expected_auto_codes=("zh", "zh_tw"),
        rtl=False,
        font_key="cjk",
        rows=(
            ("商品名稱", "類別", "數量", "總金額"),
            ("商務筆記型電腦", "硬體設備", "4", "3200"),
            ("無線靜音鍵盤", "週邊配件", "10", "1800"),
            ("年度技術支援", "服務項目", "1", "2500"),
        ),
    ),
    "ja": LanguageFixture(
        code="ja",
        script_group="JAPAN",
        expected_auto_codes=("ja",),
        rtl=False,
        font_key="cjk",
        rows=(
            ("商品名", "カテゴリ", "数量", "合計"),
            ("ノートパソコン", "ハードウェア", "4", "3200"),
            ("ワイヤレスキーボード", "周辺機器", "10", "1800"),
            ("年間サポート保守", "サービス", "1", "2500"),
        ),
    ),
    "ko": LanguageFixture(
        code="ko",
        script_group="KOREAN",
        expected_auto_codes=("ko",),
        rtl=False,
        font_key="cjk",
        rows=(
            ("상품명", "분류", "수량", "합계"),
            ("사무용 노트북", "전자제품", "4", "3200"),
            ("무선 키보드", "주변기기", "10", "1800"),
            ("연간 유지보수", "서비스", "1", "2500"),
        ),
    ),
    # --- Devanagari (4 packs) ---
    "hi": LanguageFixture(
        code="hi",
        script_group="DEVANAGARI",
        expected_auto_codes=("hi",),
        rtl=False,
        font_key="devanagari",
        rows=(
            ("उत्पाद का नाम", "श्रेणी", "मात्रा", "कुल राशि"),
            ("लैपटॉप कंप्यूटर", "इलेक्ट्रॉनिक्स", "4", "3200"),
            ("वायरलेस कीबोर्ड", "उपकरण", "10", "1800"),
            ("वार्षिक रखरखाव", "सेवाएं", "1", "2500"),
        ),
    ),
    "mr": LanguageFixture(
        code="mr",
        script_group="DEVANAGARI",
        expected_auto_codes=("hi", "mr"),
        rtl=False,
        font_key="devanagari",
        rows=(
            ("वस्तूचे नाव", "प्रकार", "नग", "एकूण रक्कम"),
            ("कार्यालयीन संगणक", "उपकरणे", "4", "3200"),
            ("बिनतारी कळफलक", "साहित्य", "10", "1800"),
            ("वार्षिक देखभाल सेवा", "सेवा", "1", "2500"),
        ),
    ),
    "ne": LanguageFixture(
        code="ne",
        script_group="DEVANAGARI",
        expected_auto_codes=("hi", "ne"),
        rtl=False,
        font_key="devanagari",
        rows=(
            ("सामानको नाम", "वर्ग", "परिमाण", "जम्मा रकम"),
            ("कार्यालय कम्प्युटर", "उपकरण", "4", "3200"),
            ("ताररहित किबोर्ड", "सामग्री", "10", "1800"),
            ("वार्षिक मर्मत सेवा", "सेवा", "1", "2500"),
        ),
    ),
    "devanagari": LanguageFixture(
        code="devanagari",
        script_group="DEVANAGARI",
        expected_auto_codes=("hi", "devanagari"),
        rtl=False,
        font_key="devanagari",
        rows=(
            ("वस्तु नाम", "वर्ग", "संख्या", "कुल योग"),
            ("संगणक यंत्र", "उपकरण", "4", "3200"),
            ("मुद्रण मशीन", "कार्यालय", "10", "1800"),
            ("वार्षिक सेवा", "सहायता", "1", "2500"),
        ),
    ),
    # --- Thai, Greek, Tamil, Telugu, Kannada (5 packs) ---
    "th": LanguageFixture(
        code="th",
        script_group="TH",
        expected_auto_codes=("th",),
        rtl=False,
        font_key="thai",
        rows=(
            ("ชื่อสินค้า", "หมวดหมู่", "จำนวน", "ยอดรวม"),
            ("คอมพิวเตอร์พกพา", "อุปกรณ์", "4", "3200"),
            ("แป้นพิมพ์ไร้สาย", "อุปกรณ์เสริม", "10", "1800"),
            ("บริการดูแลรายปี", "บริการ", "1", "2500"),
        ),
    ),
    "el": LanguageFixture(
        code="el",
        script_group="EL",
        expected_auto_codes=("el",),
        rtl=False,
        rows=(
            ("Όνομα Προϊόντος", "Κατηγορία", "Ποσότητα", "Σύνολο"),
            ("Φορητός Υπολογιστής", "Εξοπλισμός", "4", "3200"),
            ("Ασύρματο Πληκτρολόγιο", "Περιφερειακά", "10", "1800"),
            ("Ετήσια Υποστήριξη", "Υπηρεσίες", "1", "2500"),
        ),
    ),
    "ta": LanguageFixture(
        code="ta",
        script_group="TA",
        expected_auto_codes=("ta",),
        rtl=False,
        font_key="tamil",
        rows=(
            ("பொருளின் பெயர்", "வகை", "அளவு", "மொத்தம்"),
            ("மடிக்கணினி கருவி", "கணினி", "4", "3200"),
            ("வயர்லெஸ் விசைப்பலகை", "துணைக்கருவி", "10", "1800"),
            ("ஆண்டு பராமரிப்பு", "சேவைகள்", "1", "2500"),
        ),
    ),
    "te": LanguageFixture(
        code="te",
        script_group="TE",
        expected_auto_codes=("te",),
        rtl=False,
        font_key="telugu",
        rows=(
            ("వస్తువు పేరు", "వర్గం", "పరిమాణం", "మొత్తం"),
            ("ల్యాప్‌టాప్ కంప్యూటర్", "పరికరాలు", "4", "3200"),
            ("వైర్‌లెస్ కీబోర్డు", "ఉపకరణాలు", "10", "1800"),
            ("వార్షిక నిర్వహణ", "సేవలు", "1", "2500"),
        ),
    ),
    "ka": LanguageFixture(
        code="ka",
        script_group="KA",
        expected_auto_codes=("ka",),
        rtl=False,
        font_key="kannada",
        rows=(
            ("ವಸ್ತುವಿನ ಹೆಸರು", "ವರ್ಗ", "ಪ್ರಮಾಣ", "ಒಟ್ಟು"),
            ("ಲ್ಯಾಪ್‌ಟಾಪ್ ಕಂಪ್ಯೂಟರ್", "ಉಪಕರಣ", "4", "3200"),
            ("ವೈರ್‌ಲೆಸ್ ಕೀಬೋರ್ಡ್", "ಸಾಧನಗಳು", "10", "1800"),
            ("ವಾರ್ಷಿಕ ನಿರ್ವಹಣೆ", "ಸೇವೆಗಳು", "1", "2500"),
        ),
    ),
}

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
        "/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    "cjk": (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ),
    "devanagari": (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf",
    ),
    "thai": (
        "/usr/share/fonts/truetype/noto/NotoLoopedThai-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    ),
    "tamil": (
        "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifTamil-Regular.ttf",
    ),
    "telugu": (
        "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifTelugu-Regular.ttf",
    ),
    "kannada": (
        "/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifKannada-Regular.ttf",
    ),
}


def find_font_path(font_key: str) -> str:
    for cand in FONT_CANDIDATES.get(font_key, FONT_CANDIDATES["latin"]):
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        f"No system font installed for script key {font_key!r}. "
        f"Checked: {FONT_CANDIDATES.get(font_key)}"
    )


def _seed_for_code(code: str) -> int:
    return int(hashlib.sha256(f"tablecsv-scan-fixture-v1:{code}".encode()).hexdigest()[:8], 16)


def _assert_no_tofu(font: ImageFont.FreeTypeFont, text: str, code: str) -> None:
    """Fail fast if any visible character renders as the font's .notdef square glyph."""
    notdef_mask = bytes(font.getmask("\uffff"))
    if not notdef_mask:
        return
    for ch in text:
        if ch.isspace() or ch in ("\u200c", "\u200d"):
            continue
        if bytes(font.getmask(ch)) == notdef_mask:
            raise ValueError(
                f"Font {font.path!r} is missing glyph for U+{ord(ch):04X} ({ch!r}) "
                f"in language fixture {code!r}!"
            )


def render_realistic_scanned_page(fixture: LanguageFixture) -> tuple[Image.Image, float]:
    """Render a realistic flatbed office-scanned document page (with tilt, grain & lighting)."""
    rng = np.random.default_rng(_seed_for_code(fixture.code))
    font_path = find_font_path(fixture.font_key)
    meta_font_path = find_font_path("latin")

    col_widths = (520, 340, 210, 240)
    margin_x = 95
    top_y = 215
    row_h = 104
    table_w = sum(col_widths)
    width = margin_x * 2 + table_w
    height = top_y + len(fixture.rows) * row_h + 185

    # Warm off-white office paper base tone (varies subtly per document).
    base_r = int(rng.integers(246, 251))
    base_g = int(rng.integers(244, 249))
    base_b = int(rng.integers(238, 245))
    paper_color = (base_r, base_g, base_b)
    header_fill = (base_r - 16, base_g - 13, base_b - 7)
    ink_color = (26, 28, 34)
    line_color = (52, 56, 62)
    meta_color = (82, 86, 94)

    img = Image.new("RGB", (width, height), paper_color)
    draw = ImageDraw.Draw(img)
    cell_font = ImageFont.truetype(font_path, 26)
    latin_cell_font = ImageFont.truetype(meta_font_path, 26)
    meta_font = ImageFont.truetype(meta_font_path, 18)
    title_font = ImageFont.truetype(meta_font_path, 22)

    # Neutral office document metadata header (no English prose that could bias script detection).
    doc_num = 100 + (_seed_for_code(fixture.code) % 899)
    draw.text(
        (margin_x, 78),
        f"REF #{doc_num}-2026  •  2026-12-05",
        fill=ink_color,
        font=title_font,
    )
    draw.text(
        (width - margin_x - 205, 82),
        f"ID: 00{doc_num}-8412",
        fill=meta_color,
        font=meta_font,
    )
    draw.line([(margin_x, 122), (width - margin_x, 122)], fill=(145, 148, 154), width=2)

    eff_widths = tuple(reversed(col_widths)) if fixture.rtl else col_widths
    xs = [margin_x]
    for cw in eff_widths:
        xs.append(xs[-1] + cw)

    has_raqm = bool(features.check("raqm"))
    for r_idx, row in enumerate(fixture.rows):
        y = top_y + r_idx * row_h
        if r_idx == 0:
            draw.rectangle([xs[0], y, xs[-1], y + row_h], fill=header_fill)
        elif r_idx % 2 == 0:
            zebra = (base_r - 5, base_g - 5, base_b - 4)
            draw.rectangle([xs[0], y, xs[-1], y + row_h], fill=zebra)
        draw.line([(xs[0], y), (xs[-1], y)], fill=line_color, width=2)
        display_row = tuple(reversed(row)) if fixture.rtl else row
        for c_idx, cell in enumerate(display_row):
            # Use Latin font for pure ASCII/numeric cells so script-only fonts like
            # NotoSansHebrew and NotoLoopedThai never render tofu boxes for digits.
            use_font = latin_cell_font if cell.isascii() else cell_font
            _assert_no_tofu(use_font, cell, fixture.code)
            kw: dict[str, Any] = (
                {"direction": "rtl"} if (fixture.rtl and has_raqm and not cell.isascii()) else {}
            )
            if fixture.rtl:
                bbox = draw.textbbox((0, 0), cell, font=use_font, **kw)
                text_w = max(0, int(bbox[2] - bbox[0]))
                tx = max(xs[c_idx] + 14, xs[c_idx + 1] - 22 - text_w)
            else:
                tx = xs[c_idx] + 20
            draw.text((tx, y + 34), cell, fill=ink_color, font=use_font, **kw)

    y_bot = top_y + len(fixture.rows) * row_h
    draw.line([(xs[0], y_bot), (xs[-1], y_bot)], fill=line_color, width=2)
    for x in xs:
        draw.line([(x, top_y), (x, y_bot)], fill=line_color, width=2)

    # Subtle bottom page marker & rule (mimics photocopied office sheet).
    draw.line(
        [(margin_x, height - 92), (width - margin_x, height - 92)], fill=(185, 186, 190), width=1
    )
    draw.text((width - margin_x - 95, height - 76), "1 / 1", fill=meta_color, font=meta_font)

    # 1. Mild optical softness mimicking 200 DPI flatbed scanner lens.
    img = img.filter(ImageFilter.GaussianBlur(radius=0.42))

    # 2. Realistic slight office-scanner tilt (±0.75° to ±1.65°, deterministic per language).
    sign = -1.0 if (rng.integers(0, 2) == 0) else 1.0
    skew_angle = round(float(sign * rng.uniform(0.75, 1.65)), 2)
    platen_bg = (base_r - 12, base_g - 12, base_b - 11)
    img = img.rotate(
        skew_angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=platen_bg
    )

    # 3. Uneven flatbed scanner illumination + fine paper grain + sparse micro dust specks.
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    gx = float(rng.uniform(-4.5, 4.5))
    gy = float(rng.uniform(-5.5, 5.5))
    vignette = -4.5 * (xx * xx + yy * yy) + gx * xx + gy * yy
    arr += vignette[:, :, None]

    # Subtle monochrome paper fiber noise + slight RGB sensor jitter.
    mono_grain = rng.normal(0.0, 3.0, size=(h, w, 1)).astype(np.float32)
    chroma_grain = rng.normal(0.0, 0.9, size=(h, w, 3)).astype(np.float32)
    arr += mono_grain + chroma_grain

    # Subtle scanner glass edge shadow on top/left margins (3-5 px strip).
    arr[:5, :, :] -= 10.0
    arr[:, :5, :] -= 8.0

    # Sparse realistic dust specks (~90 tiny dark flecks scattered across the sheet).
    n_specks = 90
    sy = rng.integers(8, h - 8, size=n_specks)
    sx = rng.integers(8, w - 8, size=n_specks)
    arr[sy, sx, :] -= rng.uniform(25.0, 55.0, size=(n_specks, 1)).astype(np.float32)

    scanned = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # 4. Realistic scanner JPEG round-trip compression.
    jbuf = io.BytesIO()
    scanned.save(jbuf, format="JPEG", quality=78, subsampling=2, optimize=True)
    jbuf.seek(0)
    return Image.open(jbuf).convert("RGB"), skew_angle


def save_scanned_pdf(scanned_img: Image.Image, out_pdf: Path) -> int:
    """Save a raster scanned page image as an image-only PDF (zero native text layer)."""
    jbuf = io.BytesIO()
    scanned_img.save(jbuf, format="JPEG", quality=78, subsampling=2, optimize=True)
    jbuf.seek(0)
    jpeg_im = Image.open(jbuf).convert("RGB")
    pdf_buf = io.BytesIO()
    jpeg_im.save(pdf_buf, format="PDF", resolution=200.0)
    raw = pdf_buf.getvalue()
    out_pdf.write_bytes(raw)
    return len(raw)


def verify_all_builtin_languages_covered() -> None:
    builtin_codes = {p.code for p in _BUILTIN_PACKS}
    fixture_codes = set(LANGUAGE_FIXTURES.keys())
    missing = sorted(builtin_codes - fixture_codes)
    extra = sorted(fixture_codes - builtin_codes)
    if missing or extra:
        raise RuntimeError(f"Fixture coverage mismatch! missing={missing}, extra={extra}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 51 realistic static scanned PDF fixtures for all built-in languages."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Destination directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--langs",
        default="",
        help="Optional comma-separated subset of language codes to regenerate.",
    )
    parser.add_argument(
        "--preview-pngs",
        type=Path,
        default=None,
        help="Optional directory to also dump PNG previews for visual inspection.",
    )
    args = parser.parse_args()

    verify_all_builtin_languages_covered()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_pngs is not None:
        args.preview_pngs.mkdir(parents=True, exist_ok=True)

    all_codes = [p.code for p in _BUILTIN_PACKS]
    if args.langs.strip():
        target_codes = [c.strip().lower() for c in args.langs.split(",") if c.strip()]
    else:
        target_codes = all_codes

    manifest_entries: list[dict[str, Any]] = []
    total_bytes = 0
    for code in target_codes:
        fixture = LANGUAGE_FIXTURES[code]
        scanned_img, skew_angle = render_realistic_scanned_page(fixture)
        pdf_name = f"scan_{code}.pdf"
        size_bytes = save_scanned_pdf(scanned_img, args.out_dir / pdf_name)
        total_bytes += size_bytes
        if args.preview_pngs is not None:
            scanned_img.save(args.preview_pngs / f"scan_{code}.png", format="PNG")
        manifest_entries.append(
            {
                "code": fixture.code,
                "pdf": pdf_name,
                "script_group": fixture.script_group,
                "expected_auto_codes": list(fixture.expected_auto_codes),
                "rtl": fixture.rtl,
                "skew_degrees": skew_angle,
                "rows": [list(r) for r in fixture.rows],
            }
        )

    # Only write full manifest when regenerating all 51 languages.
    if not args.langs.strip():
        manifest_path = args.out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "generator": "scripts/generate_language_scan_fixtures.py",
                    "language_count": len(manifest_entries),
                    "languages": manifest_entries,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(
        f"Generated {len(manifest_entries)} realistic scanned PDF fixture(s) in {args.out_dir} "
        f"(total {total_bytes / (1024 * 1024):.2f} MiB, "
        f"avg {total_bytes / max(1, len(manifest_entries)) / 1024:.1f} KiB/PDF)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
