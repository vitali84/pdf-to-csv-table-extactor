"""Headless visual debug overlays showing detected tables, cells, and schema groups."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pdf_table_extractor.exporter import (
    _ensure_within_directory,
    _open_write_nofollow,
    _safe_export_stem,
)
from pdf_table_extractor.models import ExtractedTable, PageImage, TableGroup

# Vivid, high-contrast RGB palette per logical group ID.
_GROUP_PALETTE_RGB: tuple[tuple[int, int, int], ...] = (
    (37, 99, 235),  # blue
    (22, 163, 74),  # green
    (220, 38, 38),  # red
    (147, 51, 234),  # purple
    (234, 88, 12),  # orange
    (8, 145, 178),  # cyan
    (219, 39, 119),  # magenta
    (161, 98, 7),  # amber
)


def _group_color_bgr(group_id: int) -> tuple[int, int, int]:
    r, g, b = _GROUP_PALETTE_RGB[(max(1, group_id) - 1) % len(_GROUP_PALETTE_RGB)]
    return (b, g, r)


def _find_source_match(group: TableGroup | None, table: ExtractedTable) -> str:
    if group is None:
        return ""
    return next(
        (
            s.matched_as
            for s in group.sources
            if s.page_number == table.page_number
            and s.image_index == table.image_index
            and s.table_index_on_page == table.table_index_on_page
        ),
        "",
    )


def render_debug_overlay(
    page: PageImage,
    tables: list[ExtractedTable],
    table_to_group: dict[tuple[int, int, int], int],
    groups_by_id: dict[int, TableGroup],
) -> Image.Image:
    """Render an annotated RGB PIL image highlighting detected tables and schema groups."""
    img_rgb = page.image if page.image.mode == "RGB" else page.image.convert("RGB")
    canvas_rgb = np.asarray(img_rgb)
    canvas = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    for table in tables:
        if table.bbox is None:
            continue
        key = (table.page_number, table.image_index, table.table_index_on_page)
        group_id = table_to_group.get(key, 0)
        color = _group_color_bgr(group_id) if group_id > 0 else (120, 120, 120)
        group = groups_by_id.get(group_id)
        src_match = _find_source_match(group, table)
        highlight_header = (
            group is not None
            and group.schema.has_header
            and src_match in ("initial", "header_match")
        )

        x1, y1, x2, y2 = table.bbox.to_pixels(w, h)
        # Subtle tinted fill on table area.
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)

        # Draw individual cell grid lines if available.
        if table.cell_bboxes:
            for row_idx, row_boxes in enumerate(table.cell_bboxes):
                for cell_box in row_boxes:
                    if cell_box is None:
                        continue
                    cx1, cy1, cx2, cy2 = cell_box.to_pixels(w, h)
                    if row_idx == 0 and highlight_header:
                        cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (0, 215, 255), thickness=-1)
                    cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), color, thickness=1)

    # Blend translucent tint with crisp outlines.
    blended = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0.0)

    for table in tables:
        if table.bbox is None:
            continue
        key = (table.page_number, table.image_index, table.table_index_on_page)
        group_id = table_to_group.get(key, 0)
        color = _group_color_bgr(group_id) if group_id > 0 else (120, 120, 120)
        group = groups_by_id.get(group_id)

        x1, y1, x2, y2 = table.bbox.to_pixels(w, h)
        cv2.rectangle(blended, (x1, y1), (x2, y2), color, thickness=3)

        tag = f"G{group_id}" if group_id > 0 else "unmatched"
        if group is not None:
            src_match = _find_source_match(group, table)
            label = (
                f"{tag} | p{table.page_number}#{table.table_index_on_page} | "
                f"{table.num_rows}x{table.num_columns}"
            )
            if src_match and src_match != "initial":
                label += f" ({src_match})"
        else:
            label = f"{tag} | p{table.page_number}#{table.table_index_on_page}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.5, min(0.85, w / 2200.0))
        thickness = max(1, round(font_scale * 2))
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        label_y = max(th + 8, y1 - 6)
        cv2.rectangle(
            blended,
            (x1, label_y - th - 6),
            (min(w - 1, x1 + tw + 12), label_y + baseline + 2),
            color,
            thickness=-1,
        )
        cv2.putText(
            blended,
            label,
            (x1 + 6, label_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    # Top-left page banner.
    banner = f"Page {page.page_number} ({page.source_mode}, {w}x{h}px"
    if abs(page.skew_angle) >= 0.3:
        banner += f", deskew {page.skew_angle:+.2f} deg"
    banner += f", tables: {len(tables)})"
    (banner_w, banner_h), banner_base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    if w > 16 and h > 16:
        bx1 = 8
        by1 = 8
        bx2 = max(bx1, min(w - 8, bx1 + banner_w + 16))
        by2 = max(by1, min(h - 8, by1 + banner_h + banner_base + 14))
        cv2.rectangle(blended, (bx1, by1), (bx2, by2), (30, 30, 30), -1)
        cv2.putText(
            blended,
            banner,
            (bx1 + 8, min(by2 - 4, by1 + banner_h + 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))


def save_debug_overlays(
    source_pdf: Path,
    pages: list[PageImage],
    raw_tables: list[ExtractedTable],
    table_to_group: dict[tuple[int, int, int], int],
    groups: list[TableGroup],
    debug_dir: Path,
    *,
    stem_override: str | None = None,
) -> list[Path]:
    """Save one annotated PNG per processed PageImage into `debug_dir`."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    groups_by_id = {g.group_id: g for g in groups}
    tables_by_page_img: dict[tuple[int, int], list[ExtractedTable]] = {}
    for tbl in raw_tables:
        tables_by_page_img.setdefault((tbl.page_number, tbl.image_index), []).append(tbl)

    saved: list[Path] = []
    stem = _safe_export_stem(stem_override, source_pdf)
    for page in pages:
        page_tables = tables_by_page_img.get((page.page_number, page.image_index), [])
        annotated = render_debug_overlay(page, page_tables, table_to_group, groups_by_id)
        out_path = _ensure_within_directory(
            debug_dir / f"{stem}_page_{page.page_number:03d}_img_{page.image_index}.png",
            debug_dir,
        )
        with _open_write_nofollow(out_path, binary=True) as fh:
            annotated.save(fh, format="PNG")
        saved.append(out_path)
    return saved
