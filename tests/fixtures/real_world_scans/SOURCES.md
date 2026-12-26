# Real-World Public-Domain & Open-License Scan Fixtures — Sources & Provenance

This directory contains **12 real-world internet scans and camera photos** (**~2.0 MiB** total across JPEG, PNG, WebP, and 1-page image-only scanned PDFs) used exclusively by the repository's E2E test suite (`tests/test_real_world_scans_e2e.py`). These test fixtures are **not** bundled in the published PyPI wheel or sdist (see `pyproject.toml`).

All samples originate from openly licensed Wikimedia Commons and Internet Archive records (11 Public Domain / CC0 1.0, plus 1 CC BY-SA 3.0 smartphone receipt photo with attribution below).

## Positive Table Fixtures (7)

| File | Document Type | Size | License | Source URL | Preparation | SHA-256 (16 hex) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `inet_korean_receipt_scan.jpg` | Real camera-photographed Korean restaurant itemized thermal receipt (`auto` -> `ko`) | 135.9 KB | **Public Domain** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/7/76/Receipt_taebaek_restaurant_IMG_2614_modified.jpg` | Downscaled to 1096×1500 JPEG (q=78) | `57b22ee39226f6e7` |
| `inet_cam_swiss_receipt.jpg` | Real smartphone photo of a Swiss Berghotel itemized receipt on a wooden desk (`Berghotel Grosse Scheidegg`) | 280.3 KB | **CC BY-SA 3.0** (by **Audrius Meskauskas / Audriusa**, Wikimedia Commons; adapted file remains CC BY-SA 3.0) | `https://commons.wikimedia.org/wiki/File:ReceiptSwiss.jpg` | Compacted 1200×1600 JPEG (q=82, EXIF transposed) | `4589821157185ce3` |
| `inet_german_invoice_1948.jpg` | Real 1948 Swiss-German aged-paper commercial invoice scan (*Rechnung Klingele, Basel, 9. September 1948*) | 332.9 KB | **Public Domain** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/8/88/Rechnung_Klingele%2C_Basel%2C_f%C3%BCr_Erwin_Dolder%2C_Basel_vom_9._September_1948.jpg` | Downscaled to 971×1400 JPEG (q=72) | `2ebce3b641ea550b` |
| `inet_wikimedia_invoice_receipt.png` | Real commercial event-hall invoice/receipt PNG with bordered `DESCRIPTION \| AMOUNT` table | 67.9 KB | **CC0 1.0** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/1/12/Wiki_Loves_Earth_Taraba_2024_Receipt.png` | Verbatim unmodified | `eaf0b9d6b0c9dd8f` |
| `inet_proforma_invoice_scan.jpg` | Real scanned commercial proforma merchandising invoice JPEG | 181.9 KB | **CC0 1.0** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/d/d8/Performa_invoice_merchandising.jpg` | Verbatim unmodified (1080×1487 JPEG) | `0239bc66d937cb3b` |
| `inet_airline_timetable_scan.jpg` | Real scanned 1974 Monmouth Airlines multi-table flight timetable JPEG | 315.3 KB | **Public Domain** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/e/e9/Monmouth_Airlines_timetable%2C_April_16%2C_1974_%28inside%29.jpg` | Verbatim unmodified (1319×1018 JPEG) | `b468be1253230338` |
| `inet_wikimedia_parcelforce_invoice_scan.pdf` | Real camera-photographed folded customs invoice wrapped as 1-page image-only scanned PDF | 208.7 KB | **Public Domain** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/d/d1/Parcelforce_Import_Charge_Invoice.jpg` | Downscaled 1200×1761 JPEG wrapped as 1-page image PDF | `8014657589404b5a` |

## Negative Non-Table Fixtures (5)

| File | Document Type | Size | License | Source URL | Preparation | SHA-256 (16 hex) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `inet_archive_von_neumann_letter_scan.pdf` | Real scanned 1954 typewritten archival letter (NSA Friedman Collection) | 45.0 KB | **CC0 1.0** (Internet Archive / U.S. Gov) | `https://archive.org/download/41699989073931/41699989073931.pdf` | Verbatim unmodified | `c9938582b88d7fc0` |
| `inet_archive_war_dept_memo_scan.pdf` | Real scanned 1945 War Department memorandum (NSA Friedman Collection) | 44.8 KB | **CC0 1.0** (Internet Archive / U.S. Gov) | `https://archive.org/download/41716839075613/41716839075613.pdf` | Verbatim unmodified | `3d34b1a1ca8e83c9` |
| `inet_usda_water_quality_p3.pdf` | Real scanned 2-column USDA archival newsletter PDF (page 3) | 72.5 KB | **Public Domain** (U.S. USDA / Internet Archive) | `https://upload.wikimedia.org/wikipedia/commons/a/ad/Update_on_water_quality-_Progress_update_%28IA_CAT10556197003%29.pdf` | Extracted page 3 via `pypdfium2` | `5fe0ae4758830525` |
| `inet_belarus_letter_1992.webp` | Real scanned 1992 Cyrillic official archival letter image (WebP) | 172.9 KB | **Public Domain** (Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/d/dd/%D0%9F%D0%B8%D1%81%D1%8C%D0%BC%D0%BE_%D0%93%D0%BE%D0%B7%D0%BD%D0%B0%D0%BA%D0%B0_%D0%91%D0%B5%D0%BB%D0%B0%D1%80%D1%83%D1%81%D0%B8_%D0%BE_%D0%B7%D0%B0%D0%BC%D0%B5%D0%BD%D0%B5_%D0%B4%D0%B5%D1%84%D0%B5%D0%BA%D1%82%D0%BD%D1%8B%D1%85_%D1%80%D0%B0%D1%81%D1%87%D0%B5%D1%82%D0%BD%D1%8B%D1%85_%D0%B1%D0%B8%D0%BB%D0%B5%D1%82%D0%BE%D0%B2._9_%D0%B8%D1%8E%D0%BD%D1%8F_1992--moneymuseum-by.webp` | Verbatim unmodified (724×958 WebP) | `7d917bdc21030625` |
| `inet_stouffers_menu_scan.jpg` | Real scanned DPLA vintage Stouffer's restaurant locations cover (JPEG) | 163.2 KB | **Public Domain** (DPLA / Wikimedia Commons) | `https://upload.wikimedia.org/wikipedia/commons/4/42/Stouffer%27s_Dinner_Menu_-_DPLA_-_08034e677273f39a20beb0fefdadfa46_%28page_4%29.jpg` | Downscaled 1014×1500 JPEG (q=78) | `cf751c0f77605976` |
