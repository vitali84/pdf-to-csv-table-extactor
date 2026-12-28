"""Native OpenCV multi-table grid detector, borderless finder, and token-to-cell mapper."""

from __future__ import annotations

import bisect
import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np

from pdf_table_extractor.backends.base import compute_column_x_spans
from pdf_table_extractor.layout import LayoutRegion
from pdf_table_extractor.models import BoundingBox, ExtractedTable, PageImage
from pdf_table_extractor.models import OcrToken as OcrToken
from pdf_table_extractor.preprocess import clean_cell_text
from pdf_table_extractor.schema import classify_cell

_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)
_KERNEL_7X7 = np.ones((7, 7), dtype=np.uint8)
_KERNEL_SOLID_BLOCK = np.ones((15, 15), dtype=np.uint8)
_KERNEL_H_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
_KERNEL_V_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
_KERNEL_H_PROJ_BAND = np.ones((5, 1), dtype=np.uint8)
_KERNEL_V_PROJ_BAND = np.ones((1, 5), dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class DetectedGrid:
    """Pixel-space table bounding box and row/column grid boundaries."""

    x1: int
    y1: int
    x2: int
    y2: int
    row_bounds: tuple[int, ...]  # absolute y coordinates (len == num_rows + 1)
    col_bounds: tuple[int, ...]  # absolute x coordinates (len == num_cols + 1)
    is_borderless: bool = False
    # Horizontal cell merges (row_idx, col_start, col_end_exclusive) detected from missing v-lines.
    horizontal_merges: tuple[tuple[int, int, int], ...] = ()

    @property
    def num_rows(self) -> int:
        return max(0, len(self.row_bounds) - 1)

    @property
    def num_cols(self) -> int:
        return max(0, len(self.col_bounds) - 1)


def _cluster_1d_positions(indices: np.ndarray, tolerance: int) -> list[int]:
    """Merge runs of adjacent pixel indices into centered line coordinates.

    Groups contiguous peak pixel runs into run centroids first, then merges run centroids
    within `tolerance` of the active cluster's mean position so edge-to-edge single-linkage
    chaining cannot collapse dense multi-row or multi-column tables.
    """
    if len(indices) == 0:
        return []
    runs: list[list[int]] = [[int(indices[0])]]
    for val in indices[1:]:
        iv = int(val)
        if iv - runs[-1][-1] <= 2:
            runs[-1].append(iv)
        else:
            runs.append([iv])
    merged: list[list[int]] = [runs[0]]
    cluster_sum = sum(runs[0])
    cluster_len = len(runs[0])
    for run in runs[1:]:
        run_center = sum(run) / len(run)
        cluster_center = cluster_sum / cluster_len
        if run_center - cluster_center <= tolerance:
            merged[-1].extend(run)
            cluster_sum += sum(run)
            cluster_len += len(run)
        else:
            merged.append(run)
            cluster_sum = sum(run)
            cluster_len = len(run)
    return [round(sum(c) / len(c)) for c in merged]


def _ensure_bounds(lines: list[int], start: int, end: int, tolerance: int) -> list[int]:
    """Ensure outer edges of a table ROI are represented in line positions."""
    out = sorted(lines)
    if not out or out[0] - start > tolerance:
        out.insert(0, start)
    if end - out[-1] > tolerance:
        out.append(end)
    return out


def _filter_close_coords(coords: list[int], min_gap: int = 10) -> list[int]:
    """Filter out razor-thin cells (< `min_gap` px) against the last kept coordinate."""
    if len(coords) <= 1:
        return list(coords)
    kept = [coords[0]]
    for idx, val in enumerate(coords[1:], start=1):
        is_last = idx == len(coords) - 1
        if val - kept[-1] >= min_gap:
            kept.append(val)
        elif is_last and len(kept) >= 2:
            # Preserve the outer table edge instead of truncating the final cell.
            kept[-1] = val
    return kept


def _extract_line_masks_with_solid(
    gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract horizontal/vertical ruled line masks and the stripped solid-block fill mask."""
    h, w = gray.shape[:2]

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=10,
    )
    _, otsu_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Strip thick solid dark interiors (colored status columns, shaded banners, embedded photos)
    # from Otsu before combining with adaptive edges so solid fills cannot shift column dividers
    # or masquerade as intersecting table rules.
    solid_fill = cv2.morphologyEx(otsu_bin, cv2.MORPH_OPEN, _KERNEL_SOLID_BLOCK)
    otsu_thin = cv2.subtract(otsu_bin, solid_fill)
    # Threshold at 238 (< 238 <=> <= 237) preserves standard light-gray table borders
    # (#D9D9D9/#E0E0E0) while suppressing pure-white background noise.
    _, dark_mask = cv2.threshold(gray, 237, 255, cv2.THRESH_BINARY_INV)
    cv2.bitwise_or(adaptive, otsu_thin, dst=adaptive)
    binary = cv2.bitwise_and(adaptive, dark_mask, dst=adaptive)

    min_h_len = max(25, int(w * 0.04))
    min_v_len = max(20, int(h * 0.02))

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len))

    h_raw = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_raw = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=1)

    h_mask = cv2.morphologyEx(h_raw, cv2.MORPH_CLOSE, _KERNEL_H_CLOSE)
    v_mask = cv2.morphologyEx(v_raw, cv2.MORPH_CLOSE, _KERNEL_V_CLOSE)
    return h_mask, v_mask, solid_fill


def _build_line_masks(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract horizontal and vertical ruled line binary masks via adaptive thresholding."""
    h_mask, v_mask, _ = _extract_line_masks_with_solid(gray)
    return h_mask, v_mask


_DEFAULT_BUILD_LINE_MASKS = _build_line_masks


def _detect_horizontal_merges(
    v_roi: np.ndarray,
    y_rel: list[int],
    x_rel: list[int],
) -> tuple[tuple[int, int, int], ...]:
    """Detect horizontally merged cells by checking for missing vertical dividers in each row."""
    merges: list[tuple[int, int, int]] = []
    num_rows = len(y_rel) - 1
    num_cols = len(x_rel) - 1
    if num_rows <= 0 or num_cols < 2:
        return ()

    roi_h, roi_w = v_roi.shape[:2]
    # Scale horizontal probe half-width moderately with ROI height so slightly tilted
    # (~0.35-0.40 deg) tall vertical dividers remain inside the strip at top/bottom rows,
    # while bounding by adjacent column widths so narrow columns never bleed into neighbors.
    base_half_w = min(10, max(4, int(roi_h * 0.004)))
    for r in range(num_rows):
        y1, y2 = y_rel[r], y_rel[r + 1]
        row_h = y2 - y1
        if row_h < 10:
            continue
        pad_y = min(4, max(1, row_h // 6))
        sy1 = max(0, y1 + pad_y)
        sy2 = min(roi_h, y2 - pad_y)
        if sy2 <= sy1:
            continue
        inner_h = sy2 - sy1

        c_start = 0
        for c in range(1, num_cols):
            x_div = x_rel[c]
            adj_min_w = min(x_div - x_rel[c - 1], x_rel[c + 1] - x_div)
            half_w = min(base_half_w, max(1, adj_min_w // 3))
            sx1 = max(0, x_div - half_w)
            sx2 = min(roi_w, x_div + half_w + 1)
            strip = v_roi[sy1:sy2, sx1:sx2]
            # Count how many y-rows in this strip have a vertical border pixel.
            rows_with_v = int(np.count_nonzero(np.any(strip > 0, axis=1)))
            has_divider = (rows_with_v / inner_h) >= 0.35
            if has_divider:
                if c - c_start >= 2:
                    merges.append((r, c_start, c))
                c_start = c
        if num_cols - c_start >= 2:
            merges.append((r, c_start, num_cols))

    return tuple(merges)


def _is_regular_shaded_table_grid(
    joints_roi: np.ndarray,
    solid_roi: np.ndarray,
    solid_ratio: float,
    y_rel: list[int],
    x_rel: list[int],
) -> bool:
    """Return True when a high-solid-fill ROI is a genuine regular shaded/zebra bordered table."""
    num_rows = len(y_rel) - 1
    num_cols = len(x_rel) - 1
    if num_rows < 3 or num_cols < 2:
        return False

    th, tw = joints_roi.shape[:2]
    row_hs = [y_rel[i + 1] - y_rel[i] for i in range(num_rows)]
    min_rh = min(row_hs)
    max_rh = max(row_hs)
    if min_rh < 16 or (float(max_rh) / float(min_rh)) > 2.75:
        return False

    expected_joints = (num_rows + 1) * (num_cols + 1)
    grid_hits = 0
    for y in y_rel:
        y0 = max(0, y - 6)
        y1 = min(th, y + 7)
        for x in x_rel:
            x0 = max(0, x - 6)
            x1 = min(tw, x + 7)
            if np.any(joints_roi[y0:y1, x0:x1] > 0):
                grid_hits += 1
    joint_completeness = float(grid_hits) / float(expected_joints)
    if joint_completeness < 0.85:
        return False

    if solid_ratio < 0.80:
        # Zebra-striped or dark header/subtotal table: confirm at least one light/unshaded row.
        for r in range(num_rows):
            iy1 = min(y_rel[r + 1], y_rel[r] + 4)
            iy2 = max(y_rel[r], y_rel[r + 1] - 4)
            if iy2 > iy1:
                row_solid = float(np.count_nonzero(solid_roi[iy1:iy2, :])) / float((iy2 - iy1) * tw)
                if row_solid <= 0.20:
                    return True
        return False

    # Fully dark-themed bordered table (light rules on dark cells): require stronger grid proof.
    return num_rows >= 4 and num_cols >= 3 and joint_completeness >= 0.90


def _extract_grid_in_roi(
    h_mask: np.ndarray,
    v_mask: np.ndarray,
    joints: np.ndarray,
    comp_roi: np.ndarray,
    tx: int,
    ty: int,
    tw: int,
    th: int,
    *,
    solid_mask: np.ndarray | None = None,
) -> DetectedGrid | None:
    """Resolve row and column dividers inside one connected grid component ROI."""
    if tw < 60 or th < 30:
        return None

    joints_roi = cv2.bitwise_and(joints[ty : ty + th, tx : tx + tw], comp_roi)
    num_joint_labels, _ = cv2.connectedComponents(joints_roi)
    num_joints = num_joint_labels - 1
    if num_joints < 6:
        return None

    h_roi = cv2.bitwise_and(h_mask[ty : ty + th, tx : tx + tw], comp_roi)
    v_roi = cv2.bitwise_and(v_mask[ty : ty + th, tx : tx + tw], comp_roi)

    # Projection coverage >= 35% detects dividers even when tables include merged cells.
    # Symmetric +/-2px projection bands keep slightly skewed (~0.35-0.40 deg) horizontal and
    # vertical rules cleanly above the 35% threshold without shifting rule centroids.
    # Zero-pad `v_roi` horizontally before dilating so outer left/right borders near x=0 or
    # x=tw-1 expand symmetrically instead of clipping and shifting their centroid inward by 1px.
    h_proj_mask = cv2.dilate(h_roi, _KERNEL_H_PROJ_BAND, iterations=1)
    v_pad = int(_KERNEL_V_PROJ_BAND.shape[1]) // 2
    v_padded = np.pad(v_roi, ((0, 0), (v_pad, v_pad)), mode="constant")
    v_proj_mask = cv2.dilate(v_padded, _KERNEL_V_PROJ_BAND, iterations=1)
    row_proj = np.count_nonzero(h_proj_mask, axis=1)
    col_proj = np.count_nonzero(v_proj_mask, axis=0)

    row_peaks = np.where(row_proj >= max(20, int(tw * 0.35)))[0]
    col_peaks = np.where(col_proj >= max(16, int(th * 0.35)))[0] - v_pad

    # Cap clustering tolerance to physical rule-thickness bounds so dense 60+ row/col tables
    # never collapse into merged super-rows or super-columns. Allow a slightly wider outer-edge
    # tolerance proportional to the orthogonal span so slightly tilted (~0.40 deg) outer borders
    # do not spawn phantom ~10px edge slivers via `_ensure_bounds`.
    row_tol = min(12, max(6, int(th * 0.005)))
    col_tol = min(12, max(6, int(tw * 0.005)))
    row_edge_tol = max(row_tol, min(18, int(tw * 0.006) + 4))
    col_edge_tol = max(col_tol, min(18, int(th * 0.006) + 4))

    y_rel = _ensure_bounds(_cluster_1d_positions(row_peaks, row_tol), 0, th - 1, row_edge_tol)
    x_clustered = [max(0, min(tw - 1, x)) for x in _cluster_1d_positions(col_peaks, col_tol)]
    x_rel = _ensure_bounds(x_clustered, 0, tw - 1, col_edge_tol)

    # Filter out razor-thin spurious edge cells (< 10 px) relative to the last kept divider.
    y_rel = _filter_close_coords(y_rel, min_gap=10)
    x_rel = _filter_close_coords(x_rel, min_gap=10)

    num_rows = len(y_rel) - 1
    num_cols = len(x_rel) - 1
    if num_rows < 1 or num_cols < 2:
        return None

    # Reject high-contrast embedded photographs / graphics whose "grid lines" are merely
    # adaptive edges wrapping thick solid dark blocks, while preserving crisp dark-shaded
    # or zebra-striped bordered tables with regular multi-row/multi-column grid structure.
    if solid_mask is not None and tw >= 120 and th >= 100:
        solid_roi = solid_mask[ty : ty + th, tx : tx + tw]
        solid_ratio = float(np.count_nonzero(solid_roi)) / float(tw * th)
        if solid_ratio >= 0.35:
            solid_dil = cv2.dilate(solid_roi, _KERNEL_7X7, iterations=1)
            line_union = cv2.bitwise_or(h_roi, v_roi)
            line_px = int(np.count_nonzero(line_union))
            if line_px > 0:
                on_solid = float(np.count_nonzero(cv2.bitwise_and(line_union, solid_dil))) / float(
                    line_px
                )
                if on_solid >= 0.70 and not _is_regular_shaded_table_grid(
                    joints_roi, solid_roi, solid_ratio, y_rel, x_rel
                ):
                    return None

    # Reject dense graph-paper / engineering plot grids whose cells are far too small for text.
    page_h, page_w = h_mask.shape[:2]
    if num_rows >= 8 and num_cols >= 15:
        med_rh = float(np.median([y_rel[i + 1] - y_rel[i] for i in range(num_rows)]))
        med_cw = float(np.median([x_rel[i + 1] - x_rel[i] for i in range(num_cols)]))
        if med_rh <= max(18.0, page_h * 0.011) and med_cw <= max(28.0, page_w * 0.020):
            return None

    h_merges = _detect_horizontal_merges(v_roi, y_rel, x_rel)
    row_bounds = tuple(ty + y for y in y_rel)
    col_bounds = tuple(tx + x for x in x_rel)
    return DetectedGrid(
        x1=col_bounds[0],
        y1=row_bounds[0],
        x2=col_bounds[-1],
        y2=row_bounds[-1],
        row_bounds=row_bounds,
        col_bounds=col_bounds,
        is_borderless=False,
        horizontal_merges=h_merges,
    )


def detect_bordered_tables(
    page: PageImage,
    *,
    gray: np.ndarray | None = None,
) -> list[DetectedGrid]:
    """Detect all bordered tables and their cell grids on a page using pure OpenCV."""
    if gray is None:
        gray = page.gray
    if gray is None:
        img = page.image
        if img.mode == "L":
            gray = np.asarray(img, dtype=np.uint8)
        else:
            rgb_img = img if img.mode == "RGB" else img.convert("RGB")
            gray = cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    if h < 60 or w < 60:
        return []

    if _build_line_masks is _DEFAULT_BUILD_LINE_MASKS:
        h_mask, v_mask, solid_mask = _extract_line_masks_with_solid(gray)
    else:
        h_mask, v_mask = _build_line_masks(gray)
        solid_mask = None
    h_dil = cv2.dilate(h_mask, _KERNEL_3X3, iterations=1)
    v_dil = cv2.dilate(v_mask, _KERNEL_3X3, iterations=1)
    joints = cv2.bitwise_and(h_dil, v_dil)

    # Dilation distributes over bitwise_or: dilate(h | v) == dilate(h) | dilate(v).
    # Bridges tiny 2-3px corner gaps while keeping disconnected decorative frames isolated.
    grid_mask = cv2.bitwise_or(h_dil, v_dil)

    # On 1-2 thread runtimes (e.g. Cloud Run 2 vCPU), 16-bit label buffers halve memory
    # bandwidth (~1.5-1.9x faster CCL); fall back safely to CV_32S if labels overflow.
    if cv2.getNumThreads() <= 2:
        try:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                grid_mask, connectivity=8, ltype=cv2.CV_16U
            )
        except cv2.error:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                grid_mask, connectivity=8, ltype=cv2.CV_32S
            )
        else:
            if num_labels >= 65535:
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                    grid_mask, connectivity=8, ltype=cv2.CV_32S
                )
    else:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(grid_mask, connectivity=8)
    grids: list[DetectedGrid] = []

    for label_id in range(1, num_labels):
        tx = int(stats[label_id, cv2.CC_STAT_LEFT])
        ty = int(stats[label_id, cv2.CC_STAT_TOP])
        tw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        th = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if tw < 60 or th < 30:
            continue

        comp_roi = cv2.compare(labels[ty : ty + th, tx : tx + tw], cast(Any, label_id), cv2.CMP_EQ)
        grid = _extract_grid_in_roi(
            h_mask, v_mask, joints, comp_roi, tx, ty, tw, th, solid_mask=solid_mask
        )
        if grid is not None:
            grids.append(grid)

    # Drop coarse outer border frames (e.g. 1-row page/form borders or single-cell containers)
    # that enclose genuine finer nested bordered tables, then deduplicate remaining contained grids.
    superseded_outer: set[int] = set()
    for i, outer in enumerate(grids):
        outer_area = (outer.x2 - outer.x1) * (outer.y2 - outer.y1)
        for j, inner in enumerate(grids):
            if i == j:
                continue
            inner_area = (inner.x2 - inner.x1) * (inner.y2 - inner.y1)
            if inner_area >= outer_area:
                continue
            if _grid_contains(outer, inner) and _is_coarse_outer_frame(outer, inner):
                superseded_outer.add(i)
                break

    remaining_grids = [g for idx, g in enumerate(grids) if idx not in superseded_outer]
    filtered: list[DetectedGrid] = []
    for cand in sorted(remaining_grids, key=lambda g: (g.x2 - g.x1) * (g.y2 - g.y1), reverse=True):
        if any(_grid_contains(existing, cand) for existing in filtered):
            continue
        filtered.append(cand)

    filtered.sort(key=lambda g: (g.y1, g.x1))
    return filtered


def _grid_contains(outer: DetectedGrid, inner: DetectedGrid, margin: int = 5) -> bool:
    """Return True when `inner` lies completely inside `outer` within `margin` pixels."""
    return (
        inner.x1 >= outer.x1 - margin
        and inner.y1 >= outer.y1 - margin
        and inner.x2 <= outer.x2 + margin
        and inner.y2 <= outer.y2 + margin
    )


def _grid_inside_single_cell(outer: DetectedGrid, inner: DetectedGrid, margin: int = 5) -> bool:
    """Return True when `inner` sits cleanly inside a single cell of `outer`."""
    for r in range(outer.num_rows):
        ry1, ry2 = outer.row_bounds[r], outer.row_bounds[r + 1]
        if inner.y1 >= ry1 - margin and inner.y2 <= ry2 + margin:
            for c in range(outer.num_cols):
                cx1, cx2 = outer.col_bounds[c], outer.col_bounds[c + 1]
                if inner.x1 >= cx1 - margin and inner.x2 <= cx2 + margin:
                    return True
    return False


def _is_coarse_outer_frame(outer: DetectedGrid, inner: DetectedGrid) -> bool:
    """Return True when `outer` is a coarse border frame enclosing a genuine nested table."""
    if inner.num_rows < 2:
        return False
    outer_cells = outer.num_rows * outer.num_cols
    inner_cells = inner.num_rows * inner.num_cols
    if outer.num_rows == 1 and inner_cells > outer_cells:
        return True
    return _grid_inside_single_cell(outer, inner) and inner_cells >= max(6, outer_cells * 2)


def _token_inside_grid(token: OcrToken, grid: DetectedGrid, margin: float = 4.0) -> bool:
    return (
        grid.x1 - margin <= token.cx <= grid.x2 + margin
        and grid.y1 - margin <= token.cy <= grid.y2 + margin
    )


def _group_tokens_into_lines(
    tokens: list[OcrToken],
    *,
    y_tol_factor: float = 0.55,
) -> list[list[OcrToken]]:
    """Cluster OCR tokens into horizontal text lines sorted top-to-bottom, left-to-right."""
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: (t.cy, t.x1))
    lines: list[list[OcrToken]] = []
    line_y_sums: list[float] = []
    line_ys: list[float] = []
    line_hs: list[float] = []

    for tok in ordered:
        placed = False
        tok_cy = tok.cy
        tok_h = tok.height
        for idx in range(len(lines) - 1, -1, -1):
            tol = max(4.0, y_tol_factor * max(line_hs[idx], tok_h))
            if abs(tok_cy - line_ys[idx]) <= tol:
                ln = lines[idx]
                ln.append(tok)
                new_sum = line_y_sums[idx] + tok_cy
                line_y_sums[idx] = new_sum
                line_ys[idx] = new_sum / len(ln)
                if tok_h > line_hs[idx]:
                    line_hs[idx] = tok_h
                placed = True
                break
        if not placed:
            lines.append([tok])
            line_y_sums.append(tok_cy)
            line_ys.append(tok_cy)
            line_hs.append(tok_h)

    for line in lines:
        line.sort(key=lambda t: t.x1)
    order = sorted(range(len(lines)), key=line_ys.__getitem__)
    return [lines[i] for i in order]


def _split_line_into_columns(
    line: list[OcrToken], gap_threshold: float
) -> list[tuple[float, float]]:
    """Merge nearby tokens on the same line into horizontal column phrase segments."""
    if not line:
        return []
    segments: list[list[OcrToken]] = [[line[0]]]
    for tok in line[1:]:
        if tok.x1 - segments[-1][-1].x2 <= gap_threshold:
            segments[-1].append(tok)
        else:
            segments.append([tok])
    return [(seg[0].x1, seg[-1].x2) for seg in segments]


def _merge_x_bands(
    segments: Sequence[tuple[float, float]],
    merge_gap: float,
) -> list[tuple[float, float]]:
    """Merge horizontally overlapping or near-adjacent segments into column x-bands."""
    if not segments:
        return []
    ordered = sorted(segments)
    bands: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for sx1, sx2 in ordered[1:]:
        if sx1 <= bands[-1][1] + merge_gap:
            bands[-1][1] = max(bands[-1][1], sx2)
        else:
            bands.append([sx1, sx2])
    return [(band[0], band[1]) for band in bands]


def _collect_borderless_runs(
    lines: Sequence[list[OcrToken]],
    line_segments: Sequence[list[tuple[float, float]]],
    max_row_gap: float,
) -> list[list[int]]:
    """Group consecutive multi-segment lines within `max_row_gap` into runs of >=3 rows."""
    runs: list[list[int]] = []
    current_run: list[int] = []
    for idx, segs in enumerate(line_segments):
        if len(segs) >= 2:
            if current_run:
                prev_line = lines[current_run[-1]]
                prev_y2 = max(t.y2 for t in prev_line)
                curr_y1 = min(t.y1 for t in lines[idx])
                if curr_y1 - prev_y2 > max_row_gap:
                    if len(current_run) >= 3:
                        runs.append(current_run)
                    current_run = [idx]
                else:
                    current_run.append(idx)
            else:
                current_run = [idx]
        else:
            if len(current_run) >= 3:
                runs.append(current_run)
            current_run = []
    if len(current_run) >= 3:
        runs.append(current_run)
    return runs


def _find_consensus_column_bands(
    run_lines: Sequence[Sequence[OcrToken]],
    *,
    primary_gutter_w: float,
    secondary_gutter_w: float,
    max_cross_ratio: float,
    min_side_ratio: float,
) -> list[tuple[float, float]]:
    """Find column x-bands from token-level vertical whitespace gutters across `run_lines`.

    Resists isolated spanning summary/tax rows that bridge adjacent columns and cause pure-union
    `_merge_x_bands` to collapse into a single band, and recovers tightly aligned large-font
    columns when at least one strong primary vertical gutter is confirmed.
    """
    n_rows = len(run_lines)
    if n_rows < 3:
        return []

    all_toks = [t for ln in run_lines for t in ln]
    if len(all_toks) < 6:
        return []

    x_min = int(math.floor(min(t.x1 for t in all_toks)))
    x_max = int(math.ceil(max(t.x2 for t in all_toks)))
    span = x_max - x_min
    if span < max(16, int(math.ceil(primary_gutter_w))):
        return []

    # Build per-x row occupancy (at most +1 per row using merged intra-row token spans).
    occ = np.zeros(span, dtype=np.int32)
    for ln in run_lines:
        row_spans = _merge_x_bands([(t.x1, t.x2) for t in ln], 0.0)
        for sx1, sx2 in row_spans:
            lo = max(0, int(math.floor(sx1)) - x_min)
            hi = min(span, int(math.ceil(sx2)) - x_min)
            if hi > lo:
                occ[lo:hi] += 1

    max_cross = int(math.floor(max_cross_ratio * n_rows))
    min_side_rows = max(3, math.ceil(min_side_ratio * n_rows))

    def _extract_runs(mask: np.ndarray, min_width: float) -> list[tuple[int, int]]:
        found: list[tuple[int, int]] = []
        start: int | None = None
        for idx, is_empty in enumerate(mask):
            if is_empty:
                if start is None:
                    start = idx
            elif start is not None:
                if start > 0 and (idx - start) >= min_width:
                    found.append((start, idx))
                start = None
        return found

    primary_gutters = _extract_runs(occ <= max_cross, primary_gutter_w)
    if not primary_gutters:
        return []

    # Combine confirmed primary gutters with strict zero-crossing secondary gutters.
    candidates: list[tuple[int, int]] = list(primary_gutters)
    zero_gutters = _extract_runs(occ == 0, secondary_gutter_w)
    for zg1, zg2 in zero_gutters:
        if not any(min(zg2, pg2) > max(zg1, pg1) for pg1, pg2 in candidates):
            candidates.append((zg1, zg2))
    candidates.sort()

    # Keep only gutters that split tokens into populated bands on both sides.
    candidate_splits: list[tuple[float, float]] = []
    for gx1, gx2 in candidates:
        mid = x_min + 0.5 * (gx1 + gx2)
        left_rows = sum(1 for ln in run_lines if any(t.cx < mid for t in ln))
        right_rows = sum(1 for ln in run_lines if any(t.cx >= mid for t in ln))
        if left_rows >= min_side_rows and right_rows >= min_side_rows:
            candidate_splits.append((mid, float(gx2 - gx1)))

    if not candidate_splits:
        return []

    # Greedily accept splits in descending gutter-width order so a wide primary gutter is never
    # discarded because of a narrow adjacent secondary gutter around an optional sub-token.
    kept_splits: list[float] = []
    for mid, _width in sorted(candidate_splits, key=lambda item: (-item[1], item[0])):
        pos = bisect.bisect_left(kept_splits, mid)
        lo_bound = kept_splits[pos - 1] if pos > 0 else float(x_min) - 1.0
        hi_bound = kept_splits[pos] if pos < len(kept_splits) else float(x_max) + 1.0
        left_pop = sum(1 for ln in run_lines if any(lo_bound <= t.cx < mid for t in ln))
        right_pop = sum(1 for ln in run_lines if any(mid <= t.cx < hi_bound for t in ln))
        if left_pop >= min_side_rows and right_pop >= min_side_rows:
            kept_splits.insert(pos, mid)

    if not kept_splits:
        return []

    # Build clean non-overlapping band extents clamped to each split midpoint.
    edges = [float(x_min), *kept_splits, float(x_max)]
    bands: list[tuple[float, float]] = []
    for bi in range(len(edges) - 1):
        lo_edge = edges[bi]
        hi_edge = edges[bi + 1]
        band_toks = [
            t
            for t in all_toks
            if lo_edge <= t.cx < hi_edge or (bi == len(edges) - 2 and t.cx == hi_edge)
        ]
        if not band_toks:
            return []
        bx1 = max(lo_edge, min(t.x1 for t in band_toks))
        bx2 = min(hi_edge, max(t.x2 for t in band_toks))
        if bx2 <= bx1:
            bx1 = lo_edge
            bx2 = hi_edge
        bands.append((bx1, bx2))

    return bands


def _build_borderless_grid_from_run(
    page: PageImage,
    lines: Sequence[list[OcrToken]],
    run: Sequence[int],
    bands: Sequence[tuple[float, float]],
) -> DetectedGrid:
    """Build a borderless `DetectedGrid` from a validated row run and column x-bands."""
    x_start = max(0, int(bands[0][0] - 8))
    x_end = min(page.width, int(bands[-1][1] + 8))
    col_bounds = [x_start]
    for idx in range(len(bands) - 1):
        mid_x = max(col_bounds[-1] + 1, round(0.5 * (bands[idx][1] + bands[idx + 1][0])))
        col_bounds.append(mid_x)
    col_bounds.append(max(col_bounds[-1] + 1, x_end))

    line_y_ranges = [(min(t.y1 for t in lines[li]), max(t.y2 for t in lines[li])) for li in run]
    row_bounds = [max(0, int(line_y_ranges[0][0] - 6))]
    for idx in range(len(line_y_ranges) - 1):
        mid_y = round(0.5 * (line_y_ranges[idx][1] + line_y_ranges[idx + 1][0]))
        # Guarantee strictly increasing bounds even when adjacent text lines slightly overlap.
        row_bounds.append(max(row_bounds[-1] + 1, mid_y))
    row_bounds.append(max(row_bounds[-1] + 1, min(page.height, int(line_y_ranges[-1][1] + 6))))

    return DetectedGrid(
        x1=col_bounds[0],
        y1=row_bounds[0],
        x2=col_bounds[-1],
        y2=row_bounds[-1],
        row_bounds=tuple(row_bounds),
        col_bounds=tuple(col_bounds),
        is_borderless=True,
    )


def _count_multi_band_rows(
    run_items: Sequence[Sequence[tuple[float, float]]],
    bands: Sequence[tuple[float, float]],
) -> int:
    """Count rows whose intervals overlap at least two distinct column bands."""
    multi_band_rows = 0
    for row_intervals in run_items:
        hit_bands = {
            b_idx
            for sx1, sx2 in row_intervals
            for b_idx, (bx1, bx2) in enumerate(bands)
            if min(sx2, bx2) - max(sx1, bx1) > 0
        }
        if len(hit_bands) >= 2:
            multi_band_rows += 1
    return multi_band_rows


def _build_clamped_bounds(
    intervals: Sequence[tuple[float, float]],
    lo: int,
    hi: int,
    pad: int,
) -> tuple[int, ...] | None:
    """Build strictly increasing integer cell boundaries clamped to `[lo, hi]`."""
    n = len(intervals)
    if n < 2 or hi - lo < n:
        return None
    raw_start = int(intervals[0][0] - pad)
    bounds: list[int] = [max(lo, min(hi - n, raw_start))]
    for idx in range(n - 1):
        raw_mid = round(0.5 * (intervals[idx][1] + intervals[idx + 1][0]))
        max_allowed = hi - (n - 1 - idx)
        bounds.append(max(bounds[-1] + 1, min(max_allowed, raw_mid)))
    raw_end = int(intervals[-1][1] + pad)
    bounds.append(max(bounds[-1] + 1, min(hi, raw_end)))
    return tuple(bounds)


def detect_borderless_tables(
    page: PageImage,
    tokens: list[OcrToken],
    existing_grids: list[DetectedGrid],
) -> list[DetectedGrid]:
    """Detect whitespace-aligned borderless tables from OCR tokens outside bordered tables."""
    remaining = [t for t in tokens if not any(_token_inside_grid(t, g) for g in existing_grids)]
    if len(remaining) < 6:
        return []

    lines = _group_tokens_into_lines(remaining)
    if len(lines) < 3:
        return []

    heights = [t.height for t in remaining]
    median_h = float(np.median(heights)) if heights else 16.0
    gap_threshold = max(median_h * 1.8, page.width * 0.03)
    max_row_gap = max(median_h * 3.2, page.height * 0.04)

    line_segments = [_split_line_into_columns(ln, gap_threshold) for ln in lines]
    runs = _collect_borderless_runs(lines, line_segments, max_row_gap)

    borderless_grids: list[DetectedGrid] = []
    for run in runs:
        all_segs = [(seg[0], seg[1]) for line_idx in run for seg in line_segments[line_idx]]
        bands = _merge_x_bands(all_segs, median_h * 0.4)
        used_consensus = False

        # When `_merge_x_bands` collapses to 1 band (spanning row bridged all columns) or merges
        # multiple sub-columns into an overly wide band (e.g. summary row bridging adjacent cols
        # while outer cols stayed separate), check token-level vertical gutters.
        run_span = max(1.0, max(s[1] for s in all_segs) - min(s[0] for s in all_segs))
        has_wide_band = any((bx2 - bx1) >= 0.35 * run_span for bx1, bx2 in bands)
        if len(bands) < 2 or (has_wide_band and len(run) >= 5):
            consensus_bands = _find_consensus_column_bands(
                [lines[li] for li in run],
                primary_gutter_w=max(median_h * 0.70, page.width * 0.03),
                secondary_gutter_w=max(median_h * 0.45, page.width * 0.02),
                max_cross_ratio=0.20,
                min_side_ratio=0.45,
            )
            if len(consensus_bands) >= 2 and len(consensus_bands) > len(bands):
                bands = consensus_bands
                used_consensus = True

        if len(bands) < 2:
            continue

        row_intervals = (
            [[(t.x1, t.x2) for t in lines[li]] for li in run]
            if used_consensus
            else [line_segments[li] for li in run]
        )
        multi_band_rows = _count_multi_band_rows(row_intervals, bands)
        if multi_band_rows / len(run) < 0.65:
            continue

        borderless_grids.append(_build_borderless_grid_from_run(page, lines, run, bands))

    if not borderless_grids:
        # Close-up / large-font photos (e.g. smartphone receipts with med_h ~ 45px) can have
        # clean vertical column gutters narrower than `1.8 * median_h`. Retry with a tighter
        # gap threshold strictly validated by near-zero-crossing vertical gutter consensus.
        tight_gap_threshold = max(median_h * 0.75, page.width * 0.025)
        tight_row_gap = max(median_h * 0.90, page.height * 0.025)
        tight_segments = [_split_line_into_columns(ln, tight_gap_threshold) for ln in lines]
        tight_runs = _collect_borderless_runs(lines, tight_segments, tight_row_gap)
        for run in tight_runs:
            bands = _find_consensus_column_bands(
                [lines[li] for li in run],
                primary_gutter_w=max(median_h * 0.70, page.width * 0.025),
                secondary_gutter_w=max(median_h * 0.32, 12.0),
                max_cross_ratio=0.10,
                min_side_ratio=0.75,
            )
            if len(bands) < 2:
                continue
            row_intervals = [[(t.x1, t.x2) for t in lines[li]] for li in run]
            if _count_multi_band_rows(row_intervals, bands) / len(run) < 0.75:
                continue
            borderless_grids.append(_build_borderless_grid_from_run(page, lines, run, bands))

    return borderless_grids


def build_roi_scoped_table_grid(
    roi_tokens: Sequence[OcrToken],
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    *,
    tight_native_gaps: bool = False,
) -> DetectedGrid | None:
    """Build a borderless DetectedGrid inside an ROI while preserving 1-col subheader rows."""
    if not roi_tokens or rx2 <= rx1 or ry2 <= ry1:
        return None

    lines = _group_tokens_into_lines(list(roi_tokens))
    if len(lines) < 2:
        return None

    med_h = float(np.median([t.height for t in roi_tokens]))
    roi_w = max(1, rx2 - rx1)

    def _find_bands(
        gap_mult: float, width_ratio: float, merge_mult: float
    ) -> tuple[list[tuple[float, float]], list[list[OcrToken]], list[tuple[float, float]]]:
        gap_thr = max(med_h * gap_mult, roi_w * width_ratio)
        multi_lines: list[list[OcrToken]] = []
        multi_segs: list[tuple[float, float]] = []
        for ln in lines:
            segs = _split_line_into_columns(ln, gap_thr)
            if len(segs) >= 2:
                multi_lines.append(ln)
                multi_segs.extend(segs)
        if not multi_segs:
            return [], [], []
        return _merge_x_bands(multi_segs, med_h * merge_mult), multi_lines, multi_segs

    used_tight = False
    bands, multi_lines, multi_segs = _find_bands(1.6, 0.03, 0.4)
    if len(bands) < 2 and tight_native_gaps:
        # PDFium `loose=True` font-metric boxes are ~1.6-2.1x taller than tight ink boxes; retry
        # with an EM-height-compensated gap threshold so compact digital tables don't collapse.
        tight_bands, tight_lines, tight_segs = _find_bands(0.95, 0.025, 0.25)
        if len(tight_bands) >= 2 or len(tight_lines) > len(multi_lines):
            bands, multi_lines, multi_segs = tight_bands, tight_lines, tight_segs
            used_tight = True

    if len(multi_lines) >= 3:
        span = max(1.0, max(s[1] for s in multi_segs) - min(s[0] for s in multi_segs))
        has_wide_band = any((bx2 - bx1) >= 0.35 * span for bx1, bx2 in bands)
        if len(bands) < 2 or (has_wide_band and len(multi_lines) >= 4):
            primary_gw = (
                max(med_h * 0.50, roi_w * 0.025) if used_tight else max(med_h * 0.70, roi_w * 0.03)
            )
            secondary_gw = (
                max(med_h * 0.30, roi_w * 0.015) if used_tight else max(med_h * 0.45, roi_w * 0.02)
            )
            consensus_bands = _find_consensus_column_bands(
                multi_lines,
                primary_gutter_w=primary_gw,
                secondary_gutter_w=secondary_gw,
                max_cross_ratio=0.34,
                min_side_ratio=0.45,
            )
            if len(consensus_bands) >= 2 and len(consensus_bands) > len(bands):
                bands = consensus_bands

    if len(bands) < 2:
        return None

    col_bounds = _build_clamped_bounds(bands, rx1, rx2, pad=8)
    line_y_ranges = [(min(t.y1 for t in ln), max(t.y2 for t in ln)) for ln in lines]
    row_bounds = _build_clamped_bounds(line_y_ranges, ry1, ry2, pad=6)
    if col_bounds is None or row_bounds is None:
        return None

    return DetectedGrid(
        x1=col_bounds[0],
        y1=row_bounds[0],
        x2=col_bounds[-1],
        y2=row_bounds[-1],
        row_bounds=row_bounds,
        col_bounds=col_bounds,
        is_borderless=True,
    )


def _grid_region_coverage(grid: DetectedGrid, region: LayoutRegion) -> float:
    """Return fraction of `grid` area covered by `region` in `[0.0, 1.0]`."""
    grid_area = max(0.0, float(grid.x2 - grid.x1)) * max(0.0, float(grid.y2 - grid.y1))
    if grid_area <= 0.0:
        return 0.0
    ix1 = max(float(grid.x1), region.x1)
    iy1 = max(float(grid.y1), region.y1)
    ix2 = min(float(grid.x2), region.x2)
    iy2 = min(float(grid.y2), region.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / grid_area


def filter_bordered_grids_by_layout(
    grids: Sequence[DetectedGrid],
    *,
    table_regions: Sequence[LayoutRegion],
    picture_regions: Sequence[LayoutRegion],
    picture_min_score: float = 0.55,
    picture_overlap_thr: float = 0.55,
    table_overlap_thr: float = 0.25,
) -> list[DetectedGrid]:
    """Veto bordered grids overlapped by high-confidence pictures unless backed by a table."""
    kept: list[DetectedGrid] = []
    for grid in grids:
        pic_cov = max(
            (
                _grid_region_coverage(grid, reg)
                for reg in picture_regions
                if reg.score >= picture_min_score
            ),
            default=0.0,
        )
        tbl_cov = max(
            (_grid_region_coverage(grid, reg) for reg in table_regions),
            default=0.0,
        )
        if pic_cov >= picture_overlap_thr and tbl_cov < table_overlap_thr:
            continue
        kept.append(grid)
    return kept


def is_valid_roi_bordered_grid(
    grid: DetectedGrid,
    roi_height: int,
    *,
    min_height_ratio: float = 0.40,
) -> bool:
    """Return True if a bordered grid inside a table ROI is multi-row and covers enough height."""
    return grid.num_rows >= 2 and (grid.y2 - grid.y1) >= min_height_ratio * max(1, roi_height)


def has_suspicious_digital_bordered_grid(
    grids: Sequence[DetectedGrid],
    tokens: Sequence[OcrToken],
    *,
    min_fill_ratio: float = 0.25,
) -> bool:
    """Flag 1-row banner grids or ultra-sparse gridded charts for layout arbitration."""
    for grid in grids:
        total_cells = grid.num_rows * grid.num_cols
        if grid.num_rows < 2 or total_cells <= 0 or grid.x2 <= grid.x1 or grid.y2 <= grid.y1:
            return True
        populated: set[tuple[int, int]] = set()
        for tok in tokens:
            if not tok.text.strip():
                continue
            if not _token_inside_grid(tok, grid, margin=6.0):
                continue
            row_idx = _find_cell_index(tok.cy, grid.row_bounds, tolerance=6.0)
            col_idx = _find_cell_index(tok.cx, grid.col_bounds, tolerance=6.0)
            if row_idx is not None and col_idx is not None:
                populated.add((row_idx, col_idx))
        if (len(populated) / float(total_cells)) < min_fill_ratio:
            return True
    return False


def _find_cell_index(
    val: float,
    bounds: tuple[int, ...],
    tolerance: float = 4.0,
) -> int | None:
    """Return the cell interval index containing `val`, or None if outside."""
    n_cells = len(bounds) - 1
    if n_cells <= 0 or val < bounds[0] - tolerance or val > bounds[-1] + tolerance:
        return None
    if val <= bounds[0]:
        return 0
    if val >= bounds[-1]:
        return n_cells - 1
    pos = bisect.bisect_left(bounds, val)
    idx = pos - 1
    if 0 <= idx < n_cells:
        return idx
    return None


def _line_bidi_counts(line: Sequence[OcrToken]) -> tuple[int, int]:
    """Count strong RTL (Hebrew/Arabic) vs LTR characters across tokens in one line."""
    rtl_chars = 0
    ltr_chars = 0
    for tok in line:
        for ch in tok.text:
            bidi = unicodedata.bidirectional(ch)
            if bidi in ("R", "AL"):
                rtl_chars += 1
            elif bidi == "L":
                ltr_chars += 1
    return rtl_chars, ltr_chars


def _token_bidi_kind(text: str) -> str:
    """Classify a token as strong RTL ('R'), LTR/numeric ('L'), or neutral punctuation ('N')."""
    rtl_chars = 0
    ltr_chars = 0
    num_chars = 0
    for ch in text:
        bidi = unicodedata.bidirectional(ch)
        if bidi in ("R", "AL"):
            rtl_chars += 1
        elif bidi == "L":
            ltr_chars += 1
        elif bidi in ("EN", "AN") or ch.isdigit():
            num_chars += 1
    if rtl_chars > 0 and rtl_chars >= ltr_chars:
        return "R"
    if ltr_chars > 0 or num_chars > 0:
        return "L"
    return "N"


def _order_rtl_line_tokens(line: Sequence[OcrToken]) -> list[OcrToken]:
    """Convert visual left-to-right tokens on an RTL line into logical reading order.

    Reverses the order of directional runs and reverses RTL tokens within RTL runs while
    preserving left-to-right token order inside embedded multi-token LTR/numeric phrases.
    """
    n = len(line)
    if n <= 1:
        return list(line)
    raw_kinds = [_token_bidi_kind(t.text) for t in line]
    kinds: list[str] = []
    for idx, kind in enumerate(raw_kinds):
        if kind != "N":
            kinds.append(kind)
            continue
        left_l = idx > 0 and raw_kinds[idx - 1] == "L"
        right_l = idx + 1 < n and raw_kinds[idx + 1] == "L"
        # Keep neutral punctuation inside an LTR/numeric phrase (or leading an LTR run at
        # the left edge, e.g. "$ 100") with the LTR run; otherwise attach to RTL direction.
        if (left_l and right_l) or (idx == 0 and right_l):
            kinds.append("L")
        else:
            kinds.append("R")

    runs: list[tuple[str, list[OcrToken]]] = []
    for tok, kind in zip(line, kinds, strict=True):
        if runs and runs[-1][0] == kind:
            runs[-1][1].append(tok)
        else:
            runs.append((kind, [tok]))

    ordered: list[OcrToken] = []
    for kind, run_toks in reversed(runs):
        if kind == "R":
            ordered.extend(reversed(run_toks))
        else:
            ordered.extend(run_toks)
    return ordered


def _join_cell_tokens(tokens: list[OcrToken], *, rtl: bool = False) -> str:
    """Sort tokens inside a cell into reading order and join into clean cell text."""
    if not tokens:
        return ""
    lines = _group_tokens_into_lines(tokens)
    parts: list[str] = []
    for ln in lines:
        if all(t.text.isascii() for t in ln):
            use_rtl = False
        else:
            rtl_chars, ltr_chars = _line_bidi_counts(ln)
            # Keep pure-LTR lines (e.g. English names/codes in an Arabic invoice) left-to-right
            # even when `rtl=True`, while reordering lines that contain RTL characters.
            use_rtl = (rtl_chars > 0 and rtl_chars >= ltr_chars) or (rtl and rtl_chars > 0)
        ordered: Sequence[OcrToken] = _order_rtl_line_tokens(ln) if use_rtl else ln
        parts.append(" ".join(t.text for t in ordered))
    # OCR tokens already stripped leading/trailing ASCII `|` in `_run_page_ocr`; keep `|` intact
    # here so legitimate pipes from native PDF text tokens survive into the extracted cell.
    return clean_cell_text(" ".join(parts), strip_pipes=False)


def _try_split_implicit_subrows(
    row_cell_tokens: list[list[OcrToken]],
    y_top: int,
    y_bot: int,
    col_bounds: tuple[int, ...],
    page_w: int,
    page_h: int,
    *,
    rtl: bool = False,
) -> list[tuple[list[str], list[BoundingBox | None], list[float | None]]] | None:
    """Split a tall bordered row band into implicit sub-rows when it holds stacked data records.

    Distinguishes true unruled data bands (e.g. 5-row visual blocks in statistical tables)
    from wrapped multi-line prose cells or wrapped 2-line column headers by requiring:
    1. Most horizontal text lines span >= 45% of populated columns (rejects wrapped prose cells).
    2. Either repeated structured data types (numeric/currency/date) across lines in a shared
       column, OR >= 3 widely-spaced lines (rejects tightly-wrapped text headers).
    """
    num_cols = len(row_cell_tokens)
    populated_cols = sum(1 for col_toks in row_cell_tokens if col_toks)
    if populated_cols < 2:
        return None

    tagged: list[tuple[int, OcrToken]] = [
        (col_idx, tok) for col_idx, col_toks in enumerate(row_cell_tokens) for tok in col_toks
    ]
    if len(tagged) < 4:
        return None

    all_toks = [t for _, t in tagged]
    # Exact single-line early exit: if every token's vertical center fits within the minimum
    # clustering tolerance, `_group_tokens_into_lines` is guaranteed to return 1 line.
    min_cy = max_cy = all_toks[0].cy
    min_h = all_toks[0].height
    for tok in all_toks[1:]:
        cy = tok.cy
        if cy < min_cy:
            min_cy = cy
        elif cy > max_cy:
            max_cy = cy
        th = tok.height
        if th < min_h:
            min_h = th
    if (max_cy - min_cy) <= max(4.0, 0.45 * min_h):
        return None

    median_h = float(np.median([t.height for t in all_toks]))
    # Tight vertical clustering preserves closely-spaced table rows inside a band.
    y_lines = _group_tokens_into_lines(all_toks, y_tol_factor=0.45)
    num_lines = len(y_lines)
    if num_lines < 2:
        return None

    # Map each token id back to its column index.
    tok_to_col: dict[int, int] = {id(tok): col_idx for col_idx, tok in tagged}
    min_cols_per_line = max(2, math.ceil(0.45 * populated_cols))

    line_col_maps: list[dict[int, list[OcrToken]]] = []
    multi_col_line_count = 0
    for line in y_lines:
        col_map: dict[int, list[OcrToken]] = {}
        for tok in line:
            c_idx = tok_to_col[id(tok)]
            col_map.setdefault(c_idx, []).append(tok)
        line_col_maps.append(col_map)
        if len(col_map) >= min_cols_per_line:
            multi_col_line_count += 1

    # Reject bands dominated by a single wrapped paragraph column (e.g. Comments column).
    if multi_col_line_count < 2 or (multi_col_line_count / num_lines) < 0.75:
        return None

    # Check whether structured data values (numeric/currency/date) repeat vertically in the
    # same column across most lines (strong signature of stacked data records vs. text headers).
    structured_types = {"numeric", "currency", "date"}
    joined_cache: dict[tuple[int, int], str] = {}
    has_repeated_structured_col = False
    for c_idx in range(num_cols):
        structured_lines = 0
        for line_k, col_map in enumerate(line_col_maps):
            toks = col_map.get(c_idx)
            if not toks:
                continue
            cell_txt = _join_cell_tokens(toks, rtl=rtl)
            joined_cache[(line_k, c_idx)] = cell_txt
            if classify_cell(cell_txt) in structured_types:
                structured_lines += 1
        if structured_lines >= 2 and (structured_lines / num_lines) >= 0.7:
            has_repeated_structured_col = True
            break

    # Fallback for unruled all-text data bands: require >= 3 lines with clear inter-row gaps.
    has_wide_text_gaps = False
    if not has_repeated_structured_col and num_lines >= 3:
        gaps = [
            min(t.y1 for t in y_lines[i + 1]) - max(t.y2 for t in y_lines[i])
            for i in range(num_lines - 1)
        ]
        if gaps and min(gaps) >= 0.65 * median_h:
            has_wide_text_gaps = True

    if not has_repeated_structured_col and not has_wide_text_gaps:
        return None

    # Compute clean monotonic vertical bounds for each implicit sub-row.
    line_y_ranges = [(min(t.y1 for t in ln), max(t.y2 for t in ln)) for ln in y_lines]
    sub_y_bounds = [y_top]
    for i in range(num_lines - 1):
        mid_y = round(0.5 * (line_y_ranges[i][1] + line_y_ranges[i + 1][0]))
        sub_y_bounds.append(max(sub_y_bounds[-1], min(y_bot, mid_y)))
    sub_y_bounds.append(max(sub_y_bounds[-1], y_bot))

    expanded: list[tuple[list[str], list[BoundingBox | None], list[float | None]]] = []
    for k, col_map in enumerate(line_col_maps):
        sy1, sy2 = sub_y_bounds[k], sub_y_bounds[k + 1]
        sub_row = [
            joined_cache[(k, c)]
            if (k, c) in joined_cache
            else _join_cell_tokens(col_map.get(c, []), rtl=rtl)
            for c in range(num_cols)
        ]
        sub_boxes: list[BoundingBox | None] = [
            BoundingBox.from_pixels(col_bounds[c], sy1, col_bounds[c + 1], sy2, page_w, page_h)
            for c in range(num_cols)
        ]
        sub_confs: list[float | None] = []
        for c in range(num_cols):
            toks = col_map.get(c)
            if sub_row[c] and toks:
                sub_confs.append(round(min(t.confidence for t in toks), 4))
            else:
                sub_confs.append(None)
        if any(sub_row):
            expanded.append((sub_row, sub_boxes, sub_confs))

    return expanded if len(expanded) >= 2 else None


def _rebalance_border_straddling_tokens(
    cell_tokens: list[list[list[OcrToken]]],
    grid: DetectedGrid,
) -> None:
    """Rebalance overflow tokens that physically cross a vertical rule into an empty neighbor.

    Handles machine-translated or tightly typeset PDFs where two adjacent cells were emitted as
    a single left-aligned run whose trailing token straddles the vertical column divider while
    its center still lies slightly inside the left cell (leaving the right cell empty).
    Never moves tokens across horizontal merges, wrapped multi-line prose cells, single-token
    cells, slight (< 20%) border touches, or into completely unused columns.
    """
    num_cols = grid.num_cols
    if grid.is_borderless or num_cols < 2:
        return

    merged_dividers: set[tuple[int, int]] = set()
    for mr, c_start, c_end in grid.horizontal_merges:
        for c in range(c_start, min(c_end, num_cols) - 1):
            merged_dividers.add((mr, c))

    populated_cols: set[int] = {c for row in cell_tokens for c in range(num_cols) if row[c]}
    candidates: list[tuple[int, int, int, OcrToken]] = []
    dst_counts: dict[int, int] = {}
    col_bounds = grid.col_bounds

    for r, row in enumerate(cell_tokens):
        for c in range(num_cols):
            toks = row[c]
            if len(toks) < 2:
                continue
            lines = _group_tokens_into_lines(toks)
            if len(lines) != 1 or len(lines[0]) < 2:
                continue
            ln = lines[0]

            # Check trailing token straddling the right divider into an empty neighbor cell.
            if c + 1 < num_cols and (r, c) not in merged_dividers and not row[c + 1]:
                x_div = float(col_bounds[c + 1])
                next_right = float(col_bounds[c + 2])
                prev_tok = ln[-2]
                last_tok = ln[-1]
                if (
                    prev_tok.x2 <= x_div + 4.0
                    and (last_tok.x2 - x_div) >= max(6.0, 0.20 * last_tok.width)
                    and last_tok.x2 <= next_right + 6.0
                ):
                    candidates.append((r, c, c + 1, last_tok))
                    dst_counts[c + 1] = dst_counts.get(c + 1, 0) + 1
                    continue

            # Mirror check: leading token straddling the left divider into an empty left cell.
            if c > 0 and (r, c - 1) not in merged_dividers and not row[c - 1]:
                x_div = float(col_bounds[c])
                prev_left = float(col_bounds[c - 1])
                first_tok = ln[0]
                next_tok = ln[1]
                if (
                    next_tok.x1 >= x_div - 4.0
                    and (x_div - first_tok.x1) >= max(6.0, 0.20 * first_tok.width)
                    and first_tok.x1 >= prev_left - 6.0
                ):
                    candidates.append((r, c, c - 1, first_tok))
                    dst_counts[c - 1] = dst_counts.get(c - 1, 0) + 1

    for r, src_c, dst_c, tok in candidates:
        if dst_c not in populated_cols and dst_counts.get(dst_c, 0) < 2:
            continue
        if cell_tokens[r][dst_c] or tok not in cell_tokens[r][src_c]:
            continue
        cell_tokens[r][src_c].remove(tok)
        cell_tokens[r][dst_c].append(tok)


def _is_false_positive_borderless_prose(
    grid: DetectedGrid,
    rows: list[list[str]],
    page_w: int,
) -> bool:
    """Detect borderless candidates caused by multi-column wrapped running prose.

    Rejects 2-3 column newsletters, articles, or body-plus-sidebar regions where a wide
    column (>= 25% of grid width) carries >= 3 lowercase-continuing wrapped prose lines,
    while explicitly exempting:
    - Wide structured spec/code tables (n_cols >= 4 with >= 3 compact other columns, median <= 12)
    - Narrower financial/invoice blocks (w_norm < 0.60 with a numeric/currency other column)
    - Full-width financial/invoice tables (w_norm >= 0.60 with a non-margin other column
      of width >= 8% and >= 3 cells where >= 65% classify as numeric/currency)
    """
    if not grid.is_borderless:
        return False
    n_cols = grid.num_cols
    w_norm = float(grid.x2 - grid.x1) / float(max(1, page_w))
    if not (n_cols >= 2 and (w_norm >= 0.60 or (n_cols <= 3 and w_norm >= 0.42))):
        return False

    narrow_three_or_fewer = n_cols <= 3 and w_norm < 0.60
    min_prose_words = 2 if narrow_three_or_fewer else 4
    min_prose_chars = 12 if narrow_three_or_fewer else 22

    prose_col_counts: dict[int, int] = {}
    col_cell_lens: dict[int, list[int]] = {}
    col_numeric_counts: dict[int, tuple[int, int]] = {}
    col_typed_numeric_counts: dict[int, tuple[int, int]] = {}

    for row in rows:
        for c in range(min(n_cols, len(row))):
            cell_txt = row[c].strip()
            if not cell_txt:
                continue
            col_cell_lens.setdefault(c, []).append(len(cell_txt))
            n_dig = sum(1 for ch in cell_txt if ch.isdigit())
            n_alp = sum(1 for ch in cell_txt if ch.isalpha())
            prev_num, prev_tot = col_numeric_counts.get(c, (0, 0))
            is_num_cell = (n_dig >= 2 and n_alp <= 5) or (n_dig >= 1 and n_alp <= 2)
            col_numeric_counts[c] = (prev_num + (1 if is_num_cell else 0), prev_tot + 1)

            prev_tnum, prev_ttot = col_typed_numeric_counts.get(c, (0, 0))
            is_typed_num = classify_cell(cell_txt) in ("numeric", "currency")
            col_typed_numeric_counts[c] = (prev_tnum + (1 if is_typed_num else 0), prev_ttot + 1)

            words = cell_txt.split()
            if (
                len(words) >= min_prose_words
                and len(cell_txt) >= min_prose_chars
                and n_alp >= 10
                and n_alp > 2 * n_dig
            ):
                first_alpha = next((ch for ch in cell_txt if ch.isalpha()), "")
                if first_alpha and first_alpha.islower():
                    prose_col_counts[c] = prose_col_counts.get(c, 0) + 1

    grid_w = max(1.0, float(grid.x2 - grid.x1))
    for c, prose_rows in prose_col_counts.items():
        if prose_rows < 3 or c + 1 >= len(grid.col_bounds):
            continue
        col_w_frac = float(grid.col_bounds[c + 1] - grid.col_bounds[c]) / grid_w
        if col_w_frac < 0.25:
            continue
        # Exemption 1: wide structured spec/code tables (e.g. RFC bit-field tables).
        if n_cols >= 4:
            short_other_cols = sum(
                1
                for oc, lens in col_cell_lens.items()
                if oc != c and len(lens) >= 3 and float(np.median(lens)) <= 12.0
            )
            if short_other_cols >= 3:
                continue
        # Exemption 2: financial/invoice blocks with a numeric/currency column.
        if w_norm < 0.60:
            has_numeric_other = any(
                oc != c and tot >= 2 and (float(num) / float(tot)) >= 0.50
                for oc, (num, tot) in col_numeric_counts.items()
            )
            if has_numeric_other:
                continue
        else:
            has_wide_numeric_other = any(
                oc != c
                and oc + 1 < len(grid.col_bounds)
                and (float(grid.col_bounds[oc + 1] - grid.col_bounds[oc]) / grid_w) >= 0.08
                and tot >= 3
                and (float(num) / float(tot)) >= 0.65
                for oc, (num, tot) in col_typed_numeric_counts.items()
            )
            if has_wide_numeric_other:
                continue
        return True

    return False


def map_tokens_to_table(
    grid: DetectedGrid,
    tokens: list[OcrToken],
    page: PageImage,
    *,
    table_index: int,
    backend_name: str,
    min_confidence: float = 0.4,
    implicit_rows: bool = True,
    rtl: bool = False,
    track_cell_confidences: bool = False,
    filter_borderless_prose: bool = True,
    prose_rejected_out: list[int] | None = None,
) -> ExtractedTable | None:
    """Populate a DetectedGrid's cells from full-page OCR tokens."""
    cell_tokens: list[list[list[OcrToken]]] = [
        [[] for _ in range(grid.num_cols)] for _ in range(grid.num_rows)
    ]
    matched_confs: list[float] = []

    for tok in tokens:
        if tok.confidence < min_confidence:
            continue
        if not _token_inside_grid(tok, grid, margin=6.0):
            continue
        row_idx = _find_cell_index(tok.cy, grid.row_bounds, tolerance=6.0)
        col_idx = _find_cell_index(tok.cx, grid.col_bounds, tolerance=6.0)
        if row_idx is not None and col_idx is not None:
            cell_tokens[row_idx][col_idx].append(tok)
            matched_confs.append(tok.confidence)

    _rebalance_border_straddling_tokens(cell_tokens, grid)

    # Index horizontal merges by original grid row so row numbers stay aligned after splitting.
    merges_by_orig_row: dict[int, list[tuple[int, int]]] = {}
    for orig_r, c_start, c_end in grid.horizontal_merges:
        merges_by_orig_row.setdefault(orig_r, []).append((c_start, c_end))

    rows: list[list[str]] = []
    cell_bboxes: list[list[BoundingBox | None]] = []
    cell_confs: list[list[float | None]] | None = [] if track_cell_confidences else None
    remapped_merges: list[tuple[int, int, int]] = []

    for r in range(grid.num_rows):
        y1, y2 = grid.row_bounds[r], grid.row_bounds[r + 1]
        row_merges = merges_by_orig_row.get(r, [])

        # Consolidate tokens that belong to a horizontally merged cell (e.g. spanning header
        # text that straddles multiple sub-columns) into the leftmost column of the span.
        if row_merges:
            for c_start, c_end in row_merges:
                merged_toks: list[OcrToken] = []
                for c in range(c_start, min(c_end, grid.num_cols)):
                    merged_toks.extend(cell_tokens[r][c])
                    cell_tokens[r][c] = []
                if merged_toks:
                    cell_tokens[r][c_start] = merged_toks

        # Optionally split tall unruled data bands (e.g. 5-row visual blocks) into sub-rows,
        # skipping rows that have horizontal merges (banners / spanning headers).
        subrows = None
        if implicit_rows and not grid.is_borderless and not row_merges:
            subrows = _try_split_implicit_subrows(
                cell_tokens[r],
                y1,
                y2,
                grid.col_bounds,
                page.width,
                page.height,
                rtl=rtl,
            )

        if subrows is not None:
            for sub_vals, sub_boxes, sub_confs in subrows:
                rows.append(sub_vals)
                cell_bboxes.append(sub_boxes)
                if cell_confs is not None:
                    cell_confs.append(sub_confs)
        else:
            new_row_idx = len(rows)
            row_vals = [_join_cell_tokens(cell_tokens[r][c], rtl=rtl) for c in range(grid.num_cols)]
            row_boxes: list[BoundingBox | None] = [
                BoundingBox.from_pixels(
                    grid.col_bounds[c], y1, grid.col_bounds[c + 1], y2, page.width, page.height
                )
                for c in range(grid.num_cols)
            ]
            rows.append(row_vals)
            cell_bboxes.append(row_boxes)
            if cell_confs is not None:
                row_confs: list[float | None] = []
                for c in range(grid.num_cols):
                    toks = cell_tokens[r][c]
                    if row_vals[c] and toks:
                        row_confs.append(round(min(t.confidence for t in toks), 4))
                    else:
                        row_confs.append(None)
                cell_confs.append(row_confs)
            for c_start, c_end in row_merges:
                remapped_merges.append((new_row_idx, c_start, c_end))

    populated_cells = sum(1 for row in rows for cell in row if cell.strip())
    if populated_cells < 2:
        return None
    if (
        grid.is_borderless
        and filter_borderless_prose
        and _is_false_positive_borderless_prose(grid, rows, page.width)
    ):
        if prose_rejected_out is not None:
            if prose_rejected_out:
                prose_rejected_out[0] += 1
            else:
                prose_rejected_out.append(1)
        return None

    col_spans = compute_column_x_spans(cell_bboxes)
    table_bbox = BoundingBox.from_pixels(
        grid.x1, grid.y1, grid.x2, grid.y2, page.width, page.height
    )
    avg_conf = (sum(matched_confs) / len(matched_confs)) if matched_confs else None

    # Reject ultra-sparse low-confidence bordered noise grids (e.g. a coarse chart or graphic
    # frame where OCR hallucinated 1-2 stray tokens across dozens of empty grid cells).
    total_grid_cells = grid.num_rows * grid.num_cols
    if (
        not grid.is_borderless
        and total_grid_cells >= 12
        and populated_cells <= 2
        and (populated_cells / total_grid_cells) < 0.10
        and avg_conf is not None
        and avg_conf < 0.75
    ):
        return None

    detected_grid_rows: int | None = None
    detected_grid_cells: int | None = None
    ocr_populated_cells: int | None = None
    dropped_empty_rows = 0
    if not grid.is_borderless and track_cell_confidences:
        # Exclude empty outer ghost columns, ultra-narrow border slivers (mirroring
        # `schema._normalize_table_grid_with_confs`), and thin empty decorative horizontal
        # border/double-rule slivers so double-bordered frames don't trigger false-positive
        # OCR fill-ratio or dropped-empty-row warnings.
        width = max((len(r) for r in rows), default=0)
        merged_cols: set[int] = set()
        for mr, c1, c2 in remapped_merges:
            if 0 <= mr < len(rows) and 0 <= c1 < len(rows[mr]) and rows[mr][c1].strip():
                merged_cols.update(range(c1, min(c2, width)))
        eff_cols: list[int] = []
        for col_idx in range(width):
            col_empty = all(col_idx >= len(r) or not r[col_idx].strip() for r in rows)
            if not col_empty or col_idx in merged_cols:
                eff_cols.append(col_idx)
                continue
            is_edge = col_idx == 0 or col_idx == width - 1
            is_tiny = (
                col_spans is not None
                and col_idx < len(col_spans)
                and (col_spans[col_idx][1] - col_spans[col_idx][0]) < 0.025
            )
            if not is_edge and not is_tiny:
                eff_cols.append(col_idx)
        eff_col_set = set(eff_cols)

        row_heights_norm: list[float] = []
        row_heights_px: list[float] = []
        for r_boxes in cell_bboxes:
            first_box = next((b for b in r_boxes if b is not None), None)
            norm_h = max(0.0, first_box.y2 - first_box.y1) if first_box is not None else 0.0
            row_heights_norm.append(norm_h)
            row_heights_px.append(norm_h * float(page.height))
        pop_heights = sorted(
            h
            for r, h in zip(rows, row_heights_px, strict=False)
            if any(cell.strip() for cell in r) and h > 0.0
        )
        median_pop_h = pop_heights[len(pop_heights) // 2] if pop_heights else 0.0
        eff_rows: list[int] = []
        for r_idx, row in enumerate(rows):
            if any(cell.strip() for cell in row):
                eff_rows.append(r_idx)
                continue
            is_row_edge = r_idx == 0 or r_idx == len(rows) - 1
            rel_limit = 0.45 if is_row_edge else 0.40
            is_thin_sliver = (
                median_pop_h > 0.0
                and row_heights_px[r_idx] > 0.0
                and row_heights_px[r_idx] < rel_limit * median_pop_h
                and row_heights_norm[r_idx] < 0.025
            )
            if not is_thin_sliver:
                eff_rows.append(r_idx)
        eff_row_set = set(eff_rows)

        merged_skip = sum(
            max(0, sum(1 for c in range(c1, min(c2, width)) if c in eff_col_set) - 1)
            for mr, c1, c2 in remapped_merges
            if mr in eff_row_set
        )
        detected_grid_rows = len(eff_rows)
        detected_grid_cells = max(0, len(eff_rows) * len(eff_cols) - merged_skip)
        ocr_populated_cells = sum(
            1
            for r_idx in eff_rows
            for c_idx in eff_cols
            if c_idx < len(rows[r_idx]) and rows[r_idx][c_idx].strip()
        )
        dropped_empty_rows = sum(
            1 for r_idx in eff_rows if not any(cell.strip() for cell in rows[r_idx])
        )

    return ExtractedTable(
        page_number=page.page_number,
        image_index=page.image_index,
        table_index_on_page=table_index,
        rows=rows,
        bbox=table_bbox,
        cell_bboxes=cell_bboxes,
        column_x_spans=col_spans,
        horizontal_merges=remapped_merges or None,
        backend=backend_name,
        confidence=round(avg_conf, 4) if avg_conf is not None else None,
        cell_confidences=cell_confs,
        detected_grid_rows=detected_grid_rows,
        detected_grid_cells=detected_grid_cells,
        ocr_populated_cells=ocr_populated_cells,
        dropped_empty_rows=dropped_empty_rows,
    )
