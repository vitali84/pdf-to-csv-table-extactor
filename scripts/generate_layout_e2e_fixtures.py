"""Generate 7 static synthetic hard-case document pages and manifest for layout E2E tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "layout_e2e"
W, H = 1700, 2200  # US Letter @ 200 DPI

FontType = ImageFont.FreeTypeFont | ImageFont.ImageFont


class FixtureSpec(TypedDict):
    name: str
    file: str
    expected_tables: list[list[int]]
    expected_row_counts: list[int]
    expected_headers: list[list[str]]
    notes: str


REG_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
BOLD_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
SERIF_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]
SERIF_BOLD_PATHS = [
    "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
]


def _find_font(candidates: list[str], size: int) -> FontType:
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: FontType, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _save_png(img: Image.Image, filename: str) -> str:
    path = OUT_DIR / filename
    img.save(path, format="PNG", optimize=True)
    return filename


def gen_01_two_col_prose() -> FixtureSpec:
    """Two-column academic paper prose with 0 tables."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = _find_font(SERIF_BOLD_PATHS, 40)
    f_auth = _find_font(SERIF_PATHS, 26)
    f_h = _find_font(SERIF_BOLD_PATHS, 28)
    f_body = _find_font(SERIF_PATHS, 22)

    title = "Adaptive Spectral Filtering in Distributed Acoustic Arrays"
    tw = d.textlength(title, font=f_title)
    d.text(((W - tw) / 2, 120), title, fill="#111", font=f_title)
    auth = "A. Vance, M. Kowalski, and R. Takahashi — Department of Signal Processing"
    aw = d.textlength(auth, font=f_auth)
    d.text(((W - aw) / 2, 185), auth, fill="#333", font=f_auth)

    para1 = (
        "Modern acoustic sensor networks operate across highly non-stationary environments where "
        "ambient interference, thermal drift, and multipath reflections degrade beamformer gain. "
        "Conventional fixed-tap Wiener filters assume stationary noise covariance and therefore "
        "experience rapid performance degradation whenever impulsive sources enter the array "
        "aperture. In this work we formulate a regularized recursive subspace estimator that "
        "tracks slowly varying spatial correlation matrices while bounding step-size variance."
    )
    para2 = (
        "Experimental evaluations conducted across three outdoor field deployments demonstrate "
        "consistent signal-to-interference improvements between 4.8 dB and 7.2 dB relative to "
        "diagonal-loaded minimum-variance distortionless response baselines. Furthermore, the "
        "proposed update step requires only rank-one Cholesky downdates, enabling real-time "
        "execution on embedded ARM Cortex-A class processors under strict power budgets."
    )
    para3 = (
        "To assess robustness under calibration mismatch, we perturbed nominal microphone "
        "coordinates by Gaussian offsets up to three millimeters and injected phase jitter "
        "across random channels. Even under severe geometric uncertainty, our constrained "
        "projection preserves main-lobe fidelity without introducing grating-lobe artifacts. "
        "Section III details the convergence proof and finite-precision numerical stability."
    )
    para4 = (
        "Future extensions will integrate asynchronous clock-drift compensation directly into "
        "the joint state-space filter and evaluate wideband chirp excitation across reverberant "
        "industrial halls. All benchmark recordings and reference scripts are archived for "
        "independent reproducibility and cross-laboratory comparison."
    )

    col_w = 660
    left_x, right_x = 140, 900

    # Left column
    y = 280
    d.text((left_x, y), "1. Introduction", fill="#111", font=f_h)
    y += 46
    for p in (para1, para2, para3):
        for ln in _wrap_text(d, p, f_body, col_w):
            d.text((left_x, y), ln, fill="#222", font=f_body)
            y += 34
        y += 22

    # Right column
    y = 280
    d.text((right_x, y), "2. Methodology & Field Validation", fill="#111", font=f_h)
    y += 46
    for p in (para3, para4, para1):
        for ln in _wrap_text(d, p, f_body, col_w):
            d.text((right_x, y), ln, fill="#222", font=f_body)
            y += 34
        y += 22

    # Footer
    d.line([(140, 2060), (1560, 2060)], fill="#888", width=2)
    d.text(
        (140, 2078),
        "IEEE Transactions on Sensor Systems, Vol. 42, No. 4",
        fill="#555",
        font=f_body,
    )
    d.text((1510, 2078), "14", fill="#555", font=f_body)

    filename = _save_png(img, "hard_01_two_col_prose.png")
    return {
        "name": "hard_01_two_col_prose",
        "file": filename,
        "expected_tables": [],
        "expected_row_counts": [],
        "expected_headers": [],
        "notes": "2-column academic prose, 0 tables (borderless FP trap)",
    }


def gen_02_gridded_bar_chart() -> FixtureSpec:
    """Report page with a coarse 5x6 gridded bar/line chart (0 tables)."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = _find_font(BOLD_PATHS, 38)
    f_h = _find_font(BOLD_PATHS, 28)
    f_body = _find_font(REG_PATHS, 23)
    f_sm = _find_font(REG_PATHS, 20)

    d.text((140, 120), "Quarterly Production Output & Yield Overview", fill="#111", font=f_title)
    intro = (
        "Figure 2 summarizes quarterly throughput across Plants A and B from Q1 2025 through "
        "Q2 2026 alongside the rolling target line. Output expanded steadily following line "
        "automation upgrades completed in late Q3, reaching 445k units in Q2 2026."
    )
    y = 190
    for ln in _wrap_text(d, intro, f_body, 1420):
        d.text((140, y), ln, fill="#222", font=f_body)
        y += 36

    # Chart box: coarse 5 rows x 6 cols gridlines! (Evades OpenCV 8x15 graph-paper heuristic)
    gx1, gy1, gx2, gy2 = 260, 420, 1460, 1170
    d.rectangle([gx1, gy1, gx2, gy2], outline="#222", width=3)

    n_rows, n_cols = 5, 6
    row_step = (gy2 - gy1) / n_rows
    col_step = (gx2 - gx1) / n_cols
    for r in range(1, n_rows):
        yy = int(gy1 + r * row_step)
        d.line([(gx1, yy), (gx2, yy)], fill="#888", width=2)
    for c in range(1, n_cols):
        xx = int(gx1 + c * col_step)
        d.line([(xx, gy1), (xx, gy2)], fill="#888", width=2)

    # Y axis tick labels
    for r in range(n_rows + 1):
        val = 500 - r * 100
        yy = int(gy1 + r * row_step)
        lbl = f"{val}"
        d.text((gx1 - 15 - d.textlength(lbl, font=f_sm), yy - 12), lbl, fill="#222", font=f_sm)

    # X axis labels & colored bars
    quarters = ["Q1 25", "Q2 25", "Q3 25", "Q4 25", "Q1 26", "Q2 26"]
    plant_a = [210, 260, 295, 355, 405, 445]
    plant_b = [160, 195, 230, 280, 315, 360]
    line_pts = []
    for i, q in enumerate(quarters):
        cx = int(gx1 + (i + 0.5) * col_step)
        d.text((cx - d.textlength(q, font=f_sm) / 2, gy2 + 18), q, fill="#222", font=f_sm)
        # Plant A bar
        h_a = int((plant_a[i] / 500.0) * (gy2 - gy1))
        d.rectangle(
            [cx - 52, gy2 - h_a, cx - 6, gy2 - 2],
            fill="#2B6CB0",
            outline="#1A365D",
            width=2,
        )
        # Plant B bar
        h_b = int((plant_b[i] / 500.0) * (gy2 - gy1))
        d.rectangle(
            [cx + 6, gy2 - h_b, cx + 52, gy2 - 2],
            fill="#ED8936",
            outline="#9C4221",
            width=2,
        )
        # Target line
        ty = gy2 - int(((plant_a[i] + 35) / 500.0) * (gy2 - gy1))
        line_pts.append((cx, ty))
    d.line(line_pts, fill="#C53030", width=5)
    for px, py in line_pts:
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill="#C53030")

    # Legend box inside chart
    d.rectangle([300, 450, 620, 565], fill="white", outline="#444", width=2)
    d.rectangle([320, 470, 350, 490], fill="#2B6CB0")
    d.text((365, 466), "Plant A (k units)", fill="#111", font=f_sm)
    d.rectangle([320, 502, 350, 522], fill="#ED8936")
    d.text((365, 498), "Plant B (k units)", fill="#111", font=f_sm)
    d.line([(320, 542), (350, 542)], fill="#C53030", width=4)
    d.text((365, 530), "Target Trajectory", fill="#111", font=f_sm)

    d.text(
        (360, 1235),
        "Figure 2: Quarterly production output (thousands of units) by manufacturing site.",
        fill="#333",
        font=f_h,
    )

    body2 = (
        "No significant downtime occurred during Q1 or Q2 2026. Preventive maintenance cycles "
        "were shifted to weekend windows, reducing unplanned stops by 38% year-over-year. "
        "Detailed cost schedules appear in Appendix B."
    )
    y = 1320
    for ln in _wrap_text(d, body2, f_body, 1420):
        d.text((140, y), ln, fill="#222", font=f_body)
        y += 38

    filename = _save_png(img, "hard_02_gridded_bar_chart.png")
    return {
        "name": "hard_02_gridded_bar_chart",
        "file": filename,
        "expected_tables": [],
        "expected_row_counts": [],
        "expected_headers": [],
        "notes": "Coarse 5x6 gridded bar+line chart with legend, 0 tables (bordered chart FP trap)",
    }


def gen_03_booktabs_financial() -> FixtureSpec:
    """Horizontal-only booktabs financial table with single-col section subheaders (1 table)."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = _find_font(SERIF_BOLD_PATHS, 38)
    f_sub = _find_font(SERIF_PATHS, 24)
    f_th = _find_font(BOLD_PATHS, 24)
    f_td = _find_font(REG_PATHS, 23)
    f_sec = _find_font(BOLD_PATHS, 23)

    d.text((140, 120), "Consolidated Statements of Operations", fill="#111", font=f_title)
    d.text(
        (140, 175),
        "(In millions, except per share data — Fiscal Years Ended December 31)",
        fill="#444",
        font=f_sub,
    )

    tx1, tx2 = 140, 1560
    ty1 = 270
    col_xs = [150, 960, 1180, 1400]  # left-aligned label, right-ish numeric cols

    # Top thick rule (booktabs)
    d.line([(tx1, ty1), (tx2, ty1)], fill="#111", width=4)
    y = ty1 + 18
    headers = ["Line Item", "FY 2026", "FY 2025", "FY 2024"]
    for hx, htxt in zip(col_xs, headers, strict=True):
        d.text((hx, y), htxt, fill="#111", font=f_th)
    y += 42
    # Mid rule under header
    d.line([(tx1, y), (tx2, y)], fill="#111", width=2)
    y += 18

    rows_spec: list[tuple[str, str | list[str]]] = [
        ("SECTION", "Revenues"),
        ("ROW", ["Cloud Subscriptions", "$4,812.4", "$3,940.1", "$3,110.8"]),
        ("ROW", ["Enterprise Licensing", "1,245.0", "1,198.5", "1,122.0"]),
        ("ROW", ["Professional Services", "418.2", "389.6", "341.4"]),
        ("SUBTOTAL", ["Total Revenues", "$6,475.6", "$5,528.2", "$4,574.2"]),
        ("SECTION", "Operating Expenses"),
        ("ROW", ["Cost of Revenue", "1,520.3", "1,340.0", "1,150.2"]),
        ("ROW", ["Research & Development", "1,680.5", "1,412.8", "1,195.0"]),
        ("ROW", ["Sales & Marketing", "1,310.2", "1,180.4", "1,025.6"]),
        ("ROW", ["General & Administrative", "492.0", "458.1", "410.5"]),
        ("SUBTOTAL", ["Total Operating Expenses", "$5,003.0", "$4,391.3", "$3,781.3"]),
        ("TOTAL", ["Operating Income", "$1,472.6", "$1,136.9", "$792.9"]),
    ]

    for kind, content in rows_spec:
        if kind == "SECTION":
            y += 14
            d.text((col_xs[0], y), str(content), fill="#111", font=f_sec)
            y += 40
        elif kind == "ROW":
            assert isinstance(content, list)
            for cx, val in zip(col_xs, content, strict=True):
                d.text((cx, y), val, fill="#222", font=f_td)
            y += 40
        elif kind == "SUBTOTAL":
            assert isinstance(content, list)
            d.line([(tx1, y - 4), (tx2, y - 4)], fill="#555", width=1)
            for cx, val in zip(col_xs, content, strict=True):
                d.text((cx, y + 6), val, fill="#111", font=f_th)
            y += 48
            d.line([(tx1, y - 4), (tx2, y - 4)], fill="#555", width=1)
            y += 8
        elif kind == "TOTAL":
            assert isinstance(content, list)
            y += 8
            for cx, val in zip(col_xs, content, strict=True):
                d.text((cx, y), val, fill="#111", font=f_th)
            y += 44
            # Double bottom rule
            d.line([(tx1, y), (tx2, y)], fill="#111", width=2)
            d.line([(tx1, y + 6), (tx2, y + 6)], fill="#111", width=4)
            y += 14

    ty2 = y
    note = (
        "Note 1: Certain prior-period balances have been reclassified to conform to current-year "
        "presentation. Operating income excludes interest expense and foreign-exchange gains."
    )
    ny = ty2 + 55
    for ln in _wrap_text(d, note, f_sub, 1420):
        d.text((140, ny), ln, fill="#444", font=f_sub)
        ny += 36

    filename = _save_png(img, "hard_03_booktabs_financial.png")
    return {
        "name": "hard_03_booktabs_financial",
        "file": filename,
        "expected_tables": [[tx1, ty1, tx2, ty2]],
        "expected_row_counts": [1 + len(rows_spec)],
        "expected_headers": [headers],
        "notes": "Horizontal-only booktabs table with 1-col section subheaders (no vertical rules)",
    }


def gen_04_zebra_invoice() -> FixtureSpec:
    """Modern invoice with 2-col billing header (FP trap) + zebra-shaded borderless table."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_logo = _find_font(BOLD_PATHS, 42)
    f_h = _find_font(BOLD_PATHS, 26)
    f_th = _find_font(BOLD_PATHS, 24)
    f_td = _find_font(REG_PATHS, 23)

    d.text((120, 100), "NORTHSTAR CLOUD INC.", fill="#1A365D", font=f_logo)
    d.text((1250, 110), "INVOICE #NS-88412", fill="#1A365D", font=f_h)
    d.text((1250, 150), "Issued: 2026-11-30", fill="#444", font=f_td)
    d.text((1250, 185), "Due: 2026-12-30", fill="#444", font=f_td)

    # 2-column Bill To / Ship To block (NOT a table!)
    d.text((120, 260), "Bill To:", fill="#1A365D", font=f_h)
    d.text((120, 300), "Helios Robotics GmbH", fill="#222", font=f_td)
    d.text((120, 335), "Landsberger Str. 110", fill="#222", font=f_td)
    d.text((120, 370), "80339 Munich, Germany", fill="#222", font=f_td)

    d.text((920, 260), "Payment Details:", fill="#1A365D", font=f_h)
    d.text((920, 300), "Bank: EuroClear Commercial", fill="#222", font=f_td)
    d.text((920, 335), "IBAN: DE89 3704 0044 0532 0130 00", fill="#222", font=f_td)
    d.text((920, 370), "SWIFT: COBADEFFXXX", fill="#222", font=f_td)

    # Zebra-striped table with NO borders at all
    tx1, tx2 = 120, 1580
    ty1 = 480
    col_xs = [145, 760, 1010, 1210, 1410]
    row_h = 64

    # Header bar
    headers = ["Service Description", "SKU", "Qty", "Unit Price", "Line Total"]
    d.rectangle([tx1, ty1, tx2, ty1 + row_h], fill="#1A365D")
    for cx, ht in zip(col_xs, headers, strict=True):
        d.text((cx, ty1 + 18), ht, fill="white", font=f_th)

    items = [
        ["Managed Kubernetes Cluster (EU-Central)", "K8S-PRO", "3", "$420.00", "$1,260.00"],
        ["High-IOPS NVMe Block Storage (TB)", "NVME-1T", "12", "$85.00", "$1,020.00"],
        ["Dedicated GPU Inference Node (L40S)", "GPU-L40", "2", "$1,150.00", "$2,300.00"],
        ["Cross-Region Private Egress (TB)", "NET-EGR", "8", "$45.00", "$360.00"],
        ["Enterprise 24/7 SLA Support Tier", "SUP-ENT", "1", "$600.00", "$600.00"],
        ["Automated Compliance Audit Logging", "LOG-CMP", "4", "$90.00", "$360.00"],
    ]
    y = ty1 + row_h
    for idx, row in enumerate(items):
        bg = "#EEF3F9" if idx % 2 == 1 else "#FFFFFF"
        d.rectangle([tx1, y, tx2, y + row_h], fill=bg)
        for cx, val in zip(col_xs, row, strict=True):
            d.text((cx, y + 18), val, fill="#111", font=f_td)
        y += row_h
    ty2 = y

    # Summary lines below
    d.text((1120, ty2 + 45), "Subtotal:", fill="#333", font=f_td)
    d.text((1410, ty2 + 45), "$5,900.00", fill="#111", font=f_td)
    d.text((1120, ty2 + 85), "VAT (0% Reverse Charge):", fill="#333", font=f_td)
    d.text((1410, ty2 + 85), "$0.00", fill="#111", font=f_td)
    d.text((1120, ty2 + 135), "Total Due:", fill="#1A365D", font=f_h)
    d.text((1410, ty2 + 135), "$5,900.00", fill="#1A365D", font=f_h)

    filename = _save_png(img, "hard_04_zebra_invoice.png")
    return {
        "name": "hard_04_zebra_invoice",
        "file": filename,
        "expected_tables": [[tx1, ty1, tx2, ty2]],
        "expected_row_counts": [1 + len(items)],
        "expected_headers": [headers],
        "notes": "Zebra-shaded borderless invoice table + 2-col Bill-To/Payment address block",
    }


def gen_05_boxed_page_frame() -> FixtureSpec:
    """Page wrapped in an outer decorative frame containing prose + 1 bordered table."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = _find_font(BOLD_PATHS, 36)
    f_body = _find_font(REG_PATHS, 23)
    f_th = _find_font(BOLD_PATHS, 24)

    # Decorative outer page border with internal header divider (classic OpenCV giant-CC trap)
    d.rectangle([70, 70, W - 70, H - 70], outline="#222", width=4)
    d.line([(70, 175), (W - 70, 175)], fill="#222", width=3)
    d.line([(70, H - 150), (W - 70, H - 150)], fill="#222", width=3)
    d.text((110, 105), "QUALITY CONTROL SPECIFICATION — DOC QC-2026-09", fill="#111", font=f_title)

    intro = (
        "All incoming alloy fasteners must undergo tensile verification prior to warehouse "
        "release. The acceptance criteria below apply to Batch Series M10 through M24 under "
        "ISO 898-1."
    )
    y = 225
    for ln in _wrap_text(d, intro, f_body, 1460):
        d.text((110, y), ln, fill="#222", font=f_body)
        y += 38

    # Actual bordered table inside the framed page
    tx1, ty1, tx2 = 160, 400, 1540
    cols = [160, 480, 820, 1180, 1540]
    rows_data = [
        ["Grade", "Min Tensile (MPa)", "Yield Strength (MPa)", "Elongation (%)"],
        ["8.8", "800", "640", "12"],
        ["9.8", "900", "720", "10"],
        ["10.9", "1040", "940", "9"],
        ["12.9", "1220", "1100", "8"],
    ]
    rh = 66
    ty2 = ty1 + len(rows_data) * rh
    d.rectangle([tx1, ty1, tx2, ty2], outline="#111", width=3)
    for r in range(1, len(rows_data)):
        d.line([(tx1, ty1 + r * rh), (tx2, ty1 + r * rh)], fill="#111", width=2)
    for cx in cols[1:-1]:
        d.line([(cx, ty1), (cx, ty2)], fill="#111", width=2)
    for r, row in enumerate(rows_data):
        font = f_th if r == 0 else f_body
        if r == 0:
            d.rectangle([tx1 + 2, ty1 + 2, tx2 - 2, ty1 + rh - 2], fill="#E6ECF5")
            for cx in cols[1:-1]:
                d.line([(cx, ty1), (cx, ty1 + rh)], fill="#111", width=2)
        for c, val in enumerate(row):
            d.text((cols[c] + 18, ty1 + r * rh + 18), val, fill="#111", font=font)

    d.text((110, H - 125), "Approved by: Engineering Standards Committee", fill="#444", font=f_body)
    d.text((1340, H - 125), "Rev. 4.2", fill="#444", font=f_body)

    filename = _save_png(img, "hard_05_boxed_page_frame.png")
    return {
        "name": "hard_05_boxed_page_frame",
        "file": filename,
        "expected_tables": [[tx1, ty1, tx2, ty2]],
        "expected_row_counts": [len(rows_data)],
        "expected_headers": [rows_data[0]],
        "notes": "Outer decorative page frame enclosing prose + 1 bordered table",
    }


def gen_06_photo_and_small_kv_table() -> FixtureSpec:
    """Page with textured equipment photo (0 tables) + compact 2-col KV table (1 table)."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = _find_font(BOLD_PATHS, 36)
    f_body = _find_font(REG_PATHS, 23)
    f_th = _find_font(BOLD_PATHS, 24)

    d.text((140, 110), "Site Inspection — Turbine Housing B4", fill="#111", font=f_title)

    # Synthetic textured high-contrast photo (metal casing + sky/floor gradient + crisp bolts)
    px1, py1, px2, py2 = 220, 210, 1480, 960
    pw, ph = px2 - px1, py2 - py1
    yy, xx = np.mgrid[0:ph, 0:pw]
    r_ch = np.clip(90 + 60 * np.sin(xx / 95.0) + 45 * (yy / ph), 0, 255)
    g_ch = np.clip(105 + 40 * np.cos(yy / 70.0) + 30 * (xx / pw), 0, 255)
    b_ch = np.clip(125 + 50 * np.sin((xx + yy) / 130.0), 0, 255)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 14, (ph, pw))
    photo_arr = np.stack(
        [
            np.clip(r_ch + noise, 0, 255),
            np.clip(g_ch + noise, 0, 255),
            np.clip(b_ch + noise, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    photo = Image.fromarray(photo_arr, mode="RGB")
    pd = ImageDraw.Draw(photo)
    # Draw dark industrial panels/ribs inside photo (looks grid-like to morphological OpenCV!)
    pd.rectangle([140, 120, 1120, 620], fill=(45, 52, 60), outline=(15, 18, 22), width=6)
    for k in range(1, 4):
        pd.line([(140 + k * 245, 120), (140 + k * 245, 620)], fill=(20, 24, 28), width=5)
    for k in range(1, 3):
        pd.line([(140, 120 + k * 165), (1120, 120 + k * 165)], fill=(20, 24, 28), width=5)
    pd.ellipse([520, 260, 740, 480], fill=(140, 148, 156), outline=(25, 25, 25), width=8)
    # Quantize the synthetic photo texture to keep the fixture PNG compact (< 1.5 MB total).
    photo = photo.quantize(
        colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
    ).convert("RGB")
    img.paste(photo, (px1, py1))
    d.rectangle([px1, py1, px2, py2], outline="#333", width=3)
    d.text((540, 980), "Photo 1: Front access panel and stator housing", fill="#444", font=f_body)

    # Compact 2-column bordered KV table below
    tx1, ty1, tx2 = 280, 1100, 1420
    cols = [280, 860, 1420]
    kv_rows = [
        ["Specimen Property", "Measured Value"],
        ["Housing Diameter", "1,420 mm"],
        ["Wall Thickness", "28.5 mm"],
        ["Surface Roughness (Ra)", "1.6 um"],
        ["Ultrasonic Weld Check", "PASS"],
        ["Operating Pressure", "14.2 bar"],
    ]
    rh = 62
    ty2 = ty1 + len(kv_rows) * rh
    d.rectangle([tx1, ty1, tx2, ty2], outline="#111", width=3)
    for r in range(1, len(kv_rows)):
        d.line([(tx1, ty1 + r * rh), (tx2, ty1 + r * rh)], fill="#111", width=2)
    d.line([(cols[1], ty1), (cols[1], ty2)], fill="#111", width=2)
    for r, row in enumerate(kv_rows):
        font = f_th if r == 0 else f_body
        if r == 0:
            d.rectangle([tx1 + 2, ty1 + 2, tx2 - 2, ty1 + rh - 2], fill="#EDF2F7")
            d.line([(cols[1], ty1), (cols[1], ty1 + rh)], fill="#111", width=2)
        for c, val in enumerate(row):
            d.text((cols[c] + 20, ty1 + r * rh + 16), val, fill="#111", font=font)

    filename = _save_png(img, "hard_06_photo_and_small_kv_table.png")
    return {
        "name": "hard_06_photo_and_small_kv_table",
        "file": filename,
        "expected_tables": [[tx1, ty1, tx2, ty2]],
        "expected_row_counts": [len(kv_rows)],
        "expected_headers": [kv_rows[0]],
        "notes": (
            "Industrial panel photo (0 tables) + compact 2-col KV table "
            "(tests KV recall + photo rejection)"
        ),
    }


def gen_07_flowchart_diagram() -> FixtureSpec:
    """Architecture flowchart diagram with boxed nodes and arrows (0 tables)."""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = _find_font(BOLD_PATHS, 38)
    f_body = _find_font(REG_PATHS, 23)
    f_box = _find_font(BOLD_PATHS, 24)

    d.text((140, 120), "Event Ingestion Pipeline Architecture", fill="#111", font=f_title)
    intro = (
        "The diagram below illustrates the asynchronous message flow from edge collectors through "
        "schema validation, dead-letter routing, and cold archival storage."
    )
    y = 190
    for ln in _wrap_text(d, intro, f_body, 1420):
        d.text((140, y), ln, fill="#222", font=f_body)
        y += 38

    # Flowchart boxes in a 2x3 visual arrangement connected by orthogonal lines/arrows
    boxes = [
        (180, 420, 540, 560, "Edge Collectors\n(TLS / gRPC)"),
        (670, 420, 1030, 560, "Schema Validator\n(Protobuf v3)"),
        (1160, 420, 1520, 560, "Stream Router\n(Partition Key)"),
        (180, 740, 540, 880, "Dead-Letter Queue\n(Retry Policy)"),
        (670, 740, 1030, 880, "Hot OLAP Store\n(ClickHouse)"),
        (1160, 740, 1520, 880, "Cold Archive\n(Parquet / S3)"),
    ]
    for x1, y1, x2, y2, label in boxes:
        d.rectangle([x1, y1, x2, y2], fill="#F7FAFC", outline="#2B6CB0", width=4)
        lines = label.split("\n")
        for idx, ln in enumerate(lines):
            lw = d.textlength(ln, font=f_box)
            d.text(((x1 + x2 - lw) / 2, y1 + 35 + idx * 36), ln, fill="#1A365D", font=f_box)

    # Arrows
    arrows = [
        ((540, 490), (670, 490)),
        ((1030, 490), (1160, 490)),
        ((850, 560), (850, 740)),
        ((1340, 560), (1340, 740)),
        ((670, 520), (360, 740)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        d.line([(x1, y1), (x2, y2)], fill="#2D3748", width=4)
        ang = math.atan2(y2 - y1, x2 - x1)
        ah = 18
        p1 = (x2 - ah * math.cos(ang - 0.45), y2 - ah * math.sin(ang - 0.45))
        p2 = (x2 - ah * math.cos(ang + 0.45), y2 - ah * math.sin(ang + 0.45))
        d.polygon([(x2, y2), p1, p2], fill="#2D3748")

    d.text(
        (520, 940),
        "Figure 4: End-to-end telemetry ingestion topology.",
        fill="#444",
        font=f_body,
    )

    filename = _save_png(img, "hard_07_flowchart_diagram.png")
    return {
        "name": "hard_07_flowchart_diagram",
        "file": filename,
        "expected_tables": [],
        "expected_row_counts": [],
        "expected_headers": [],
        "notes": "2x3 architecture flowchart with boxed nodes + arrows, 0 tables",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs: list[FixtureSpec] = [
        gen_01_two_col_prose(),
        gen_02_gridded_bar_chart(),
        gen_03_booktabs_financial(),
        gen_04_zebra_invoice(),
        gen_05_boxed_page_frame(),
        gen_06_photo_and_small_kv_table(),
        gen_07_flowchart_diagram(),
    ]
    (OUT_DIR / "manifest.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(specs)} hard-case fixtures in {OUT_DIR}")


if __name__ == "__main__":
    main()
