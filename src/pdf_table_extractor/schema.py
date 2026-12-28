"""Column/header detection, fuzzy schema matching, and cross-page table grouping."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rapidfuzz import fuzz

from pdf_table_extractor.models import (
    ColumnType,
    ExtractedTable,
    ExtractionConfig,
    TableGroup,
    TableSchema,
    TableSourceRef,
)

_WS_RUN_RE = re.compile(r"\s+")
_MAX_CLASSIFY_LEN = 128
_NUMBER_PART = (
    r"(?:"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?"
    r"|\d{1,3}(?:\.\d{3})+(?:,\d+)?"
    r"|\d{1,3}(?:['’]\d{3})+(?:[.,]\d+)?"
    r"|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?"
    r")"
)
_CURR_SYM = (
    r"(?:[$€£¥₹₪₽₴₩₺]|USD|EUR|GBP|CAD|AUD|CHF|ILS|NIS|RUB|UAH|PLN|INR|JPY|KRW|BRL|"
    r"SEK|NOK|DKK|CZK|HUF|RON|SAR|AED|MXN|SGD|HKD|NZD|ZAR|TRY|TWD|THB|IDR|MYR|PHP|"
    r'zł|Rs\.?|руб\.?|ש["״]ח|원|円|元)'
)
# Linear-time patterns (inputs are whitespace-collapsed to single ASCII spaces first,
# eliminating adjacent `\s*` backtracking).
_CURRENCY_RE = re.compile(
    rf"^(?:[\(\-\+] ?)?{_CURR_SYM} ?(?:[\-\+] ?)?{_NUMBER_PART}(?: ?[\-\+])? ?\)?$"
    rf"|^(?:[\(\-\+] ?)?{_NUMBER_PART}(?: ?[\-\+])? ?{_CURR_SYM}(?: ?[\-\+])? ?\)?$",
    re.IGNORECASE,
)
_NUMERIC_RE = re.compile(rf"^(?:[\(\-\+#] ?)?{_NUMBER_PART}%?(?: ?[\-\+])? ?\)?$")
_DATE_RE = re.compile(
    r"^(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? \d{2,4}"
    r"|\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.? \d{2,4}"
    r")$",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"^(?:19\d{2}|20\d{2}|2100)$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")

_HEADER_KEYWORDS: frozenset[str] = frozenset(
    {
        "account",
        "address",
        "amount",
        "balance",
        "category",
        "city",
        "code",
        "company",
        "cost",
        "count",
        "country",
        "credit",
        "currency",
        "customer",
        "date",
        "debit",
        "department",
        "desc",
        "description",
        "discount",
        "due",
        "email",
        "fee",
        "hours",
        "id",
        "invoice",
        "item",
        "merchant",
        "metric",
        "month",
        "name",
        "net",
        "no",
        "note",
        "notes",
        "number",
        "order",
        "part",
        "payment",
        "percent",
        "period",
        "phone",
        "price",
        "product",
        "qty",
        "quantity",
        "quarter",
        "rate",
        "ref",
        "reference",
        "region",
        "remarks",
        "sku",
        "state",
        "status",
        "subtotal",
        "summary",
        "supplier",
        "tax",
        "territory",
        "time",
        "title",
        "total",
        "totals",
        "transaction",
        "type",
        "unit",
        "units",
        "user",
        "value",
        "vendor",
        "year",
    }
)


_SCI_EXP_SIGN_RE = re.compile(r"[eE][+-][0-9]+")


def _has_multiple_non_exp_signs(text: str) -> bool:
    """Return True when `text` has >1 `+`/`-` sign outside a scientific-notation exponent."""
    stripped_exp = _SCI_EXP_SIGN_RE.sub("", text, count=1)
    return (stripped_exp.count("+") + stripped_exp.count("-")) > 1


def classify_cell(value: str) -> ColumnType:
    """Classify a single cell string into a coarse semantic type (linear-time)."""
    stripped = value.strip()
    if not stripped:
        return "empty"
    if len(stripped) > _MAX_CLASSIFY_LEN:
        return "text"
    text = _WS_RUN_RE.sub(" ", stripped)
    if _DATE_RE.match(text):
        return "date"
    if not _has_multiple_non_exp_signs(text):
        if _CURRENCY_RE.match(text):
            return "currency"
        if _NUMERIC_RE.match(text):
            return "numeric"
    return "text"


def _is_year_label(value: str) -> bool:
    return bool(_YEAR_RE.match(value.strip()))


def normalize_header_text(value: str) -> str:
    """Normalize a column header (Unicode-safe, preserving combining marks) for fuzzy matching."""
    folded = unicodedata.normalize("NFKC", value).casefold()
    cleaned = "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S", "C", "Z") else ch for ch in folded
    ).strip()
    return _WS_RUN_RE.sub(" ", cleaned)


def _count_column_types(rows: list[list[str]], num_cols: int) -> list[Counter[ColumnType]]:
    """Tally non-empty cell semantic types per column across `rows`."""
    col_counts: list[Counter[ColumnType]] = [Counter() for _ in range(num_cols)]
    for row in rows:
        row_len = len(row)
        for col_idx in range(num_cols):
            cell = row[col_idx] if col_idx < row_len else ""
            ctype = classify_cell(cell)
            if ctype != "empty":
                col_counts[col_idx][ctype] += 1
    return col_counts


def _counts_to_column_types(col_counts: list[Counter[ColumnType]]) -> tuple[ColumnType, ...]:
    """Resolve dominant column types from pre-tallied per-column Counters."""
    result: list[ColumnType] = []
    for counts in col_counts:
        if not counts:
            result.append("empty")
            continue
        total = sum(counts.values())
        top_type, top_count = counts.most_common(1)[0]
        if top_count / total >= 0.6:
            result.append(top_type)
        elif set(counts.keys()) <= {"numeric", "currency"}:
            result.append("currency")
        else:
            result.append("mixed")
    return tuple(result)


def _add_row_to_column_counts(
    col_counts: list[Counter[ColumnType]],
    row: list[str],
    row_types: list[ColumnType] | None = None,
) -> None:
    """Incrementally merge one row's cell classifications into `col_counts` in place."""
    if row_types is not None:
        for col_idx, ctype in enumerate(row_types):
            if col_idx < len(col_counts) and ctype != "empty":
                col_counts[col_idx][ctype] += 1
        return
    row_len = len(row)
    for col_idx, counts in enumerate(col_counts):
        cell = row[col_idx] if col_idx < row_len else ""
        ctype = classify_cell(cell)
        if ctype != "empty":
            counts[ctype] += 1


def infer_column_types(rows: list[list[str]], num_cols: int) -> tuple[ColumnType, ...]:
    """Infer the dominant semantic type of each column across data rows."""
    return _counts_to_column_types(_count_column_types(rows, num_cols))


def _normalize_table_grid_with_confs(
    table: ExtractedTable,
) -> tuple[
    list[list[str]],
    tuple[tuple[float, float], ...] | None,
    list[tuple[int, int, int]],
    list[list[float | None]] | None,
]:
    """Rectify ragged rows, drop empty rows/ghost edges, remap merges, and align confidences."""
    orig_merges_by_row: dict[int, list[tuple[int, int]]] = {}
    for mr, c1, c2 in table.horizontal_merges or ():
        orig_merges_by_row.setdefault(mr, []).append((c1, c2))

    kept_rows: list[tuple[int, list[str]]] = [
        (r_idx, row) for r_idx, row in enumerate(table.rows) if any(c.strip() for c in row)
    ]
    if not kept_rows:
        return [], None, [], None

    width = max(len(r) for _, r in kept_rows)
    rows = [[r[i].strip() if i < len(r) else "" for i in range(width)] for _, r in kept_rows]
    orig_confs = table.cell_confidences
    aligned_confs: list[list[float | None]] | None = None
    if orig_confs is not None:
        aligned_confs = []
        for orig_r, _ in kept_rows:
            src_c = orig_confs[orig_r] if orig_r < len(orig_confs) else []
            aligned_confs.append([src_c[i] if i < len(src_c) else None for i in range(width)])

    remapped_merges: list[tuple[int, int, int]] = []
    for new_r, (orig_r, _) in enumerate(kept_rows):
        for c1, c2 in orig_merges_by_row.get(orig_r, ()):
            if 0 <= c1 < width and c2 > c1:
                remapped_merges.append((new_r, c1, min(c2, width)))

    x_spans: list[tuple[float, float]] | None = None
    if table.column_x_spans and len(table.column_x_spans) == width:
        x_spans = list(table.column_x_spans)

    # Identify completely empty columns that look like spurious leading/trailing border columns
    # or ultra-narrow interior slivers (skip columns covered by a non-empty horizontal merge).
    merged_cols: set[int] = set()
    for mr, c1, c2 in remapped_merges:
        if 0 <= c1 < width and c2 > c1 and rows[mr][c1]:
            merged_cols.update(range(c1, min(c2, width)))

    keep_indices: list[int] = []
    for col_idx in range(width):
        col_empty = all(row[col_idx] == "" for row in rows)
        if not col_empty or col_idx in merged_cols:
            keep_indices.append(col_idx)
            continue
        is_edge = col_idx == 0 or col_idx == width - 1
        if x_spans is not None:
            col_width = x_spans[col_idx][1] - x_spans[col_idx][0]
            drop_col = (is_edge and col_width < 0.06) or (not is_edge and col_width < 0.025)
        else:
            drop_col = is_edge
        if not drop_col:
            keep_indices.append(col_idx)

    if not keep_indices:
        return [], None, [], None

    col_remap = {old_c: new_c for new_c, old_c in enumerate(keep_indices)}
    pruned_rows = [[row[i] for i in keep_indices] for row in rows]
    if sum(1 for row in pruned_rows for cell in row if cell) < 2:
        return [], None, [], None
    pruned_confs = (
        [[crow[i] for i in keep_indices] for crow in aligned_confs]
        if aligned_confs is not None
        else None
    )
    pruned_spans = tuple(x_spans[i] for i in keep_indices) if x_spans is not None else None

    pruned_merges: list[tuple[int, int, int]] = []
    for mr, c1, c2 in remapped_merges:
        mapped = [col_remap[c] for c in range(c1, c2) if c in col_remap]
        if len(mapped) >= 2:
            pruned_merges.append((mr, min(mapped), max(mapped) + 1))

    return pruned_rows, pruned_spans, pruned_merges, pruned_confs


def normalize_table_grid(
    table: ExtractedTable,
) -> tuple[
    list[list[str]],
    tuple[tuple[float, float], ...] | None,
    list[tuple[int, int, int]],
]:
    """Rectify ragged rows, remove empty rows, prune empty ghost edge columns, and remap merges."""
    rows, spans, merges, _ = _normalize_table_grid_with_confs(table)
    return rows, spans, merges


def _row_has_data_values(
    row: list[str],
    body_types: tuple[ColumnType, ...],
    *,
    row_types: list[ColumnType] | None = None,
) -> bool:
    """Return True if `row` contains concrete non-header data values (dates/currencies/numbers)."""
    types = row_types if row_types is not None else [classify_cell(c) for c in row]
    for cell, ftype, btype in zip(row, types, body_types, strict=False):
        if ftype in ("date", "currency"):
            return True
        if ftype == "numeric" and not (
            _is_year_label(cell) and btype in ("currency", "numeric", "mixed")
        ):
            return True
    return False


def strip_title_banner_rows(
    rows: list[list[str]],
    merges: list[tuple[int, int, int]],
    existing_title: str | None = None,
) -> tuple[list[list[str]], list[tuple[int, int, int]], str | None]:
    """Promote leading single-cell full-width title banner row(s) out of table rows into title."""
    if len(rows) < 3 or len(rows[0]) < 2:
        return rows, merges, existing_title

    num_cols = len(rows[0])
    banner_parts: list[str] = []
    if existing_title:
        banner_parts.append(existing_title)

    start_idx = 0
    while start_idx < 2 and (len(rows) - start_idx) >= 3:
        cand = rows[start_idx]
        non_empty_indices = [idx for idx, c in enumerate(cand) if c.strip()]
        if len(non_empty_indices) != 1:
            break
        col_idx = non_empty_indices[0]
        row_merges = [(c1, c2) for mr, c1, c2 in merges if mr == start_idx]
        has_full_width_merge = any(c1 == 0 and c2 >= num_cols for c1, c2 in row_merges)
        if num_cols == 2:
            # For 2-column tables, only promote Row 0 when an explicit full-width merge (0, 2)
            # proves it spans the full table rather than being a normal row with a blank cell.
            if not has_full_width_merge:
                break
        else:
            # Never steal partial-width column-group super-headers (e.g. "RCH" spanning cols
            # 2..4 while cols 0..1 are vertically merged) so flatten_stacked_headers can run.
            if any(c1 <= col_idx < c2 and (c1 > 0 or c2 < num_cols) for c1, c2 in row_merges):
                break
            if not row_merges and col_idx > 0 and rows[start_idx + 1][0].strip():
                break
        next_non_empty = sum(1 for c in rows[start_idx + 1] if c.strip())
        later_max = max(
            (sum(1 for c in r if c.strip()) for r in rows[start_idx + 1 : start_idx + 4]),
            default=0,
        )
        if later_max < max(2, num_cols // 2) and next_non_empty < 2:
            break
        cell_text = cand[col_idx].strip()
        if classify_cell(cell_text) in ("numeric", "currency", "date"):
            break
        banner_parts.append(cell_text)
        start_idx += 1

    if start_idx == 0:
        return rows, merges, existing_title

    new_rows = rows[start_idx:]
    new_merges = [(mr - start_idx, c1, c2) for mr, c1, c2 in merges if mr >= start_idx]
    title = " — ".join(banner_parts) if banner_parts else None
    return new_rows, new_merges, title


def _combine_two_header_rows(
    r0: list[str],
    r1: list[str],
    merges: list[tuple[int, int, int]],
) -> list[str]:
    """Merge a 2-row stacked/spanning header `(r0, r1)` into one flat column header row."""
    num_cols = len(r0)
    row0_merges = [(c1, c2) for mr, c1, c2 in merges if mr == 0]
    group_label_by_col: dict[int, str] = {}
    for c1, c2 in row0_merges:
        span_text = " ".join(r0[c] for c in range(c1, min(c2, num_cols)) if r0[c]).strip()
        if span_text:
            for c in range(c1, min(c2, num_cols)):
                group_label_by_col[c] = span_text

    merged_header: list[str] = []
    for c in range(num_cols):
        top = r0[c].strip()
        sub = r1[c].strip()
        if c in group_label_by_col:
            grp = group_label_by_col[c]
            merged_header.append(f"{grp} - {sub}" if sub else grp)
        elif top and sub:
            merged_header.append(f"{top} {sub}")
        else:
            merged_header.append(top or sub)
    return merged_header


def _has_stacked_header_structure(
    r0: list[str],
    r1: list[str],
    merges: list[tuple[int, int, int]],
) -> tuple[bool, bool]:
    """Return `(has_row0_merges, has_gaps_or_units)` structural cues for stacked headers."""
    has_row0_merges = any(mr == 0 for mr, _, _ in merges)
    has_row0_gaps = any(not c0 and bool(c1) for c0, c1 in zip(r0, r1, strict=True))
    has_unit_qualifiers = any(c1.startswith("(") and c1.endswith(")") for c1 in r1 if c1)
    return has_row0_merges, (has_row0_gaps or has_unit_qualifiers)


def flatten_stacked_headers(
    rows: list[list[str]],
    merges: list[tuple[int, int, int]],
    *,
    body_types: tuple[ColumnType, ...] | None = None,
    r0_types: list[ColumnType] | None = None,
    r1_types: list[ColumnType] | None = None,
) -> tuple[list[list[str]], bool]:
    """Combine a 2-row stacked / spanning header into a single clean header row when detected."""
    if len(rows) < 3 or len(rows[0]) < 2:
        return rows, False

    r0, r1, body = rows[0], rows[1], rows[2:]
    num_cols = len(r0)
    eff_body_types = body_types if body_types is not None else infer_column_types(body, num_cols)

    if _row_has_data_values(r0, eff_body_types, row_types=r0_types) or _row_has_data_values(
        r1, eff_body_types, row_types=r1_types
    ):
        return rows, False

    n0 = tuple(normalize_header_text(c) for c in r0)
    n1 = tuple(normalize_header_text(c) for c in r1)
    if headers_match(n0, n1, mean_threshold=0.85, min_col_threshold=0.65):
        return rows, False

    has_row0_merges, has_gaps_or_units = _has_stacked_header_structure(r0, r1, merges)
    if not has_row0_merges:
        if not has_gaps_or_units:
            return rows, False
        if not any(t in ("numeric", "currency", "date") for t in eff_body_types):
            return rows, False

    merged_header = _combine_two_header_rows(r0, r1, merges)
    return [merged_header, *body], True


@dataclass(frozen=True, slots=True)
class HeaderAssessment:
    """Detailed heuristic header classification result for Row 0."""

    is_header: bool
    score: int
    contrast_cols: int
    keyword_hits: int


def score_header(
    rows: list[list[str]],
    *,
    body_types: tuple[ColumnType, ...] | None = None,
    first_types: list[ColumnType] | None = None,
) -> HeaderAssessment:
    """Heuristically score whether Row 0 is a column header row vs. a data row."""
    if len(rows) < 2:
        return HeaderAssessment(False, 0, 0, 0)

    first_row = rows[0]
    body_rows = rows[1:]
    num_cols = len(first_row)
    non_empty_first = [c.strip() for c in first_row if c.strip()]
    if not non_empty_first:
        return HeaderAssessment(False, 0, 0, 0)

    eff_body_types = (
        body_types if body_types is not None else infer_column_types(body_rows, num_cols)
    )
    eff_first_types = (
        first_types if first_types is not None else [classify_cell(c) for c in first_row]
    )

    # Check whether Row 0 contains clear non-header data (dates, currencies, non-year numbers).
    data_like_in_first = 0
    contrast_cols = 0
    for cell, ftype, btype in zip(first_row, eff_first_types, eff_body_types, strict=False):
        if ftype == "empty":
            continue
        if ftype in ("date", "currency"):
            data_like_in_first += 1
        elif ftype == "numeric":
            if _is_year_label(cell) and btype in ("currency", "numeric", "mixed"):
                contrast_cols += 1
            else:
                data_like_in_first += 1
        elif ftype == "text" and btype in ("numeric", "currency", "date"):
            contrast_cols += 1

    # Strong negative signal: Row 0 contains concrete data values (like numbers or dates).
    if data_like_in_first > 0:
        return HeaderAssessment(False, -10, contrast_cols, 0)

    score = 0
    if contrast_cols >= 1:
        score += 3
    if contrast_cols >= 2 or (contrast_cols / len(non_empty_first)) >= 0.5:
        score += 2

    # Distinct column labels in Row 0.
    norm_non_empty = [normalize_header_text(c) for c in non_empty_first]
    unique_ratio = len(set(norm_non_empty)) / max(1, len(norm_non_empty))
    if unique_ratio >= 0.9:
        score += 1
    elif unique_ratio < 0.6:
        score -= 2

    # Lexical cues (common table column names).
    keyword_hits = 0
    for norm_cell in norm_non_empty:
        tokens = set(norm_cell.split())
        if tokens & _HEADER_KEYWORDS:
            keyword_hits += 1
    if keyword_hits >= 1:
        score += 2
    if keyword_hits >= 2:
        score += 1

    # Concise labels (headers are generally short phrases, not full sentences).
    lengths = [len(c) for c in non_empty_first]
    avg_len = sum(lengths) / len(lengths)
    has_sentence = any(c.endswith(".") and len(c.split()) >= 5 for c in non_empty_first)
    if avg_len <= 32 and not has_sentence:
        score += 1
    elif has_sentence:
        score -= 2

    # Casing / capitalization contrast for all-text tables (e.g., Title Case or UPPER headers
    # over lowercase/mixed data rows).
    if contrast_cols == 0:
        first_titled = sum(1 for c in non_empty_first if c.isupper() or c.istitle()) / len(
            non_empty_first
        )
        body_non_empty = [c.strip() for row in body_rows for c in row if c.strip()]
        if body_non_empty:
            body_titled = sum(1 for c in body_non_empty if c.isupper() or c.istitle()) / len(
                body_non_empty
            )
            if first_titled >= 0.8 and body_titled <= 0.4:
                score += 1

    return HeaderAssessment(score >= 3, score, contrast_cols, keyword_hits)


def detect_header(rows: list[list[str]]) -> bool:
    """Heuristically classify whether Row 0 is a column header row vs. a data row."""
    return score_header(rows).is_header


def headers_match(
    headers_a: tuple[str, ...],
    headers_b: tuple[str, ...],
    *,
    mean_threshold: float = 0.85,
    min_col_threshold: float = 0.65,
) -> bool:
    """Fuzzy-compare two normalized header tuples (tolerating minor OCR typos)."""
    n = len(headers_a)
    if n != len(headers_b) or n == 0 or not any(headers_a) or not any(headers_b):
        return False

    score_sum = 0.0
    non_empty_pairs = 0
    min_total = mean_threshold * n - 1e-12
    for idx, (col_a, col_b) in enumerate(zip(headers_a, headers_b, strict=True)):
        if not col_a and not col_b:
            sc = 1.0
        elif not col_a or not col_b:
            sc = 0.0
        else:
            non_empty_pairs += 1
            if col_a == col_b:
                sc = 1.0
            else:
                ratio = fuzz.ratio(col_a, col_b) / 100.0
                if ratio >= 1.0:
                    sc = 1.0
                else:
                    token_ratio = fuzz.token_sort_ratio(col_a, col_b) / 100.0
                    sc = ratio if ratio >= token_ratio else token_ratio
        if sc < min_col_threshold:
            return False
        score_sum += sc
        if (score_sum + (n - idx - 1)) < min_total:
            return False

    return non_empty_pairs > 0 and (score_sum / n) >= mean_threshold


def _raw_row_matches_headers(
    norm_headers: tuple[str, ...],
    raw_row: list[str],
    *,
    mean_threshold: float = 0.85,
    min_col_threshold: float = 0.65,
) -> bool:
    """Short-circuiting fuzzy header comparison with lazy per-column normalization."""
    n = len(norm_headers)
    if n != len(raw_row) or n == 0 or not any(norm_headers):
        return False

    score_sum = 0.0
    non_empty_pairs = 0
    min_total = mean_threshold * n - 1e-12
    for idx, (col_a, raw_b) in enumerate(zip(norm_headers, raw_row, strict=True)):
        col_b = normalize_header_text(raw_b)
        if not col_a and not col_b:
            sc = 1.0
        elif not col_a or not col_b:
            sc = 0.0
        else:
            non_empty_pairs += 1
            if col_a == col_b:
                sc = 1.0
            else:
                ratio = fuzz.ratio(col_a, col_b) / 100.0
                if ratio >= 1.0:
                    sc = 1.0
                else:
                    token_ratio = fuzz.token_sort_ratio(col_a, col_b) / 100.0
                    sc = ratio if ratio >= token_ratio else token_ratio
        if sc < min_col_threshold:
            return False
        score_sum += sc
        if (score_sum + (n - idx - 1)) < min_total:
            return False

    return non_empty_pairs > 0 and (score_sum / n) >= mean_threshold


def column_x_iou(
    spans_a: tuple[tuple[float, float], ...],
    spans_b: tuple[tuple[float, float], ...],
) -> float:
    """Mean 1D intersection-over-union between two lists of normalized column x-spans."""
    if len(spans_a) != len(spans_b) or not spans_a:
        return 0.0
    ious: list[float] = []
    for (a1, a2), (b1, b2) in zip(spans_a, spans_b, strict=True):
        inter = max(0.0, min(a2, b2) - max(a1, b1))
        union = max(a2, b2) - min(a1, b1)
        ious.append(inter / union if union > 1e-6 else 0.0)
    return sum(ious) / len(ious)


def relative_column_x_iou(
    spans_a: tuple[tuple[float, float], ...],
    spans_b: tuple[tuple[float, float], ...],
) -> float:
    """Table-relative 1D column IoU for margin-shifted / duplex-scanned continuations."""
    if len(spans_a) != len(spans_b) or not spans_a:
        return 0.0
    left_a, right_a = spans_a[0][0], spans_a[-1][1]
    left_b, right_b = spans_b[0][0], spans_b[-1][1]
    width_a = right_a - left_a
    width_b = right_b - left_b
    if width_a <= 1e-6 or width_b <= 1e-6:
        return 0.0
    if min(width_a, width_b) / max(width_a, width_b) < 0.85:
        return 0.0
    rel_a = tuple(((a1 - left_a) / width_a, (a2 - left_a) / width_a) for a1, a2 in spans_a)
    rel_b = tuple(((b1 - left_b) / width_b, (b2 - left_b) / width_b) for b1, b2 in spans_b)
    return column_x_iou(rel_a, rel_b)


def _strip_repeated_interior_headers_with_confs(
    rows: list[list[str]],
    confs: list[list[float | None]] | None,
    norm_headers: tuple[str, ...],
    config: ExtractionConfig,
) -> tuple[list[list[str]], list[list[float | None]] | None, bool]:
    """Remove interior repeated header rows while keeping optional cell confidences aligned."""
    if not config.deduplicate_headers or not norm_headers or not rows:
        return rows, confs, False
    kept: list[list[str]] = []
    kept_confs: list[list[float | None]] | None = [] if confs is not None else None
    removed_any = False
    mean_thr = config.header_similarity
    min_col_thr = config.min_column_similarity
    for idx, row in enumerate(rows):
        if _raw_row_matches_headers(
            norm_headers,
            row,
            mean_threshold=mean_thr,
            min_col_threshold=min_col_thr,
        ):
            removed_any = True
            continue
        kept.append(row)
        if kept_confs is not None and confs is not None:
            kept_confs.append(confs[idx])
    return kept, kept_confs, removed_any


def _strip_repeated_interior_headers(
    rows: list[list[str]],
    norm_headers: tuple[str, ...],
    config: ExtractionConfig,
) -> tuple[list[list[str]], bool]:
    """Remove any interior rows that repeat the table's column header."""
    kept, _, removed_any = _strip_repeated_interior_headers_with_confs(
        rows, None, norm_headers, config
    )
    return kept, removed_any


def _extend_group_rows_and_confs(
    group: TableGroup,
    new_rows: list[list[str]],
    new_confs: list[list[float | None]] | None,
) -> None:
    """Append `new_rows` and aligned optional `new_confs` to `group` cleanly."""
    num_cols = group.schema.num_columns
    existing_len = len(group.rows)
    group.rows.extend(list(r) for r in new_rows)
    if group.cell_confidences is None and new_confs is None:
        return
    if group.cell_confidences is None:
        group.cell_confidences = [[None] * num_cols for _ in range(existing_len)]
    if new_confs is None:
        group.cell_confidences.extend([[None] * num_cols for _ in range(len(new_rows))])
    else:
        for crow in new_confs:
            padded = list(crow[:num_cols])
            if len(padded) < num_cols:
                padded.extend([None] * (num_cols - len(padded)))
            group.cell_confidences.append(padded)


def _column_types_compatible(
    group_types: tuple[ColumnType, ...],
    candidate_types: tuple[ColumnType, ...],
) -> bool:
    """Symmetrically check whether a candidate headerless table's column types fit an open group."""
    if len(group_types) != len(candidate_types) or not group_types:
        return False

    compatible = 0
    compared = 0
    for gtype, ctype in zip(group_types, candidate_types, strict=True):
        if gtype == "empty" or ctype == "empty":
            continue
        compared += 1
        if (
            gtype == ctype
            or gtype == "mixed"
            or ctype == "mixed"
            or {gtype, ctype} == {"numeric", "currency"}
        ):
            compatible += 1

    if compared == 0:
        return True
    return (compatible / compared) >= 0.7


def _make_schema(
    rows: list[list[str]],
    x_spans: tuple[tuple[float, float], ...] | None,
    has_header: bool,
    title: str | None = None,
    *,
    column_types: tuple[ColumnType, ...] | None = None,
) -> TableSchema:
    num_cols = len(rows[0])
    if has_header:
        raw_headers = tuple(rows[0])
        norm_headers = tuple(normalize_header_text(h) for h in raw_headers)
        body = rows[1:]
    else:
        raw_headers = tuple(f"col_{i + 1}" for i in range(num_cols))
        norm_headers = raw_headers
        body = rows

    col_types = (
        column_types
        if column_types is not None
        else infer_column_types(body if body else rows, num_cols)
    )
    return TableSchema(
        has_header=has_header,
        headers=raw_headers,
        normalized_headers=norm_headers,
        num_columns=num_cols,
        column_types=col_types,
        column_x_spans=x_spans,
        title=title,
    )


def make_table_slug(group_id: int, schema: TableSchema, used_slugs: set[str]) -> str:
    """Generate a clean filesystem-safe slug for a logical table group."""
    prefix = f"table_{group_id:02d}"
    if schema.has_header:
        parts: list[str] = []
        for header in schema.headers:
            token = _SLUG_RE.sub("_", header.lower()).strip("_")
            if token:
                parts.append(token[:18])
            if len(parts) >= 3:
                break
        suffix = "_".join(parts) if parts else f"{schema.num_columns}cols"
    else:
        suffix = f"{schema.num_columns}cols"

    candidate = f"{prefix}_{suffix}"[:56].rstrip("_")
    if candidate not in used_slugs:
        used_slugs.add(candidate)
        return candidate

    counter = 2
    while f"{candidate}_{counter}" in used_slugs:
        counter += 1
    unique = f"{candidate}_{counter}"
    used_slugs.add(unique)
    return unique


def _find_matching_header_group(
    groups: list[TableGroup],
    candidate_norm_headers: tuple[str, ...],
    config: ExtractionConfig,
) -> TableGroup | None:
    for group in groups:
        if not group.schema.has_header:
            continue
        if headers_match(
            group.schema.normalized_headers,
            candidate_norm_headers,
            mean_threshold=config.header_similarity,
            min_col_threshold=config.min_column_similarity,
        ):
            return group
    return None


def _find_continuation_group(
    groups: list[TableGroup],
    page_number: int,
    rows: list[list[str]],
    x_spans: tuple[tuple[float, float], ...] | None,
    config: ExtractionConfig,
    *,
    require_geometry: bool = False,
    candidate_types: tuple[ColumnType, ...] | None = None,
) -> TableGroup | None:
    """Find the most recent open TableGroup that this headerless table continues."""
    num_cols = len(rows[0])
    eff_candidate_types = (
        candidate_types if candidate_types is not None else infer_column_types(rows, num_cols)
    )
    best_group: TableGroup | None = None
    best_score = -1.0
    min_iou = (
        max(config.continuation_x_iou, 0.75) if require_geometry else config.continuation_x_iou
    )

    for group in reversed(groups):
        if group.schema.num_columns != num_cols:
            continue
        if not group.sources:
            continue
        last_page = group.sources[-1].page_number
        if page_number < last_page or (page_number - last_page) > 1:
            continue

        if not _column_types_compatible(group.schema.column_types, eff_candidate_types):
            continue

        if group.schema.column_x_spans is not None and x_spans is not None:
            iou = column_x_iou(group.schema.column_x_spans, x_spans)
            if iou >= min_iou:
                score = iou
            else:
                rel_iou = relative_column_x_iou(group.schema.column_x_spans, x_spans)
                if rel_iou >= max(min_iou, 0.80):
                    # Slightly discount margin-shifted match so exact page-space matches win ties.
                    score = rel_iou * 0.9
                else:
                    continue
        else:
            if require_geometry:
                continue
            score = 0.75 if page_number == last_page + 1 else 0.7

        if score > best_score:
            best_score = score
            best_group = group

    return best_group


def _match_repeated_header_group(
    groups: list[TableGroup],
    rows: list[list[str]],
    merges: list[tuple[int, int, int]],
    config: ExtractionConfig,
    *,
    skip_stacked: bool = False,
) -> tuple[TableGroup, int] | None:
    """Match a table starting with a repeated single-row, 2-row stacked, or banner+header."""
    # 1. Direct single-row header match on Row 0.
    first_row_norm = tuple(normalize_header_text(c) for c in rows[0])
    matched = _find_matching_header_group(groups, first_row_norm, config)
    if matched is not None:
        return matched, 1

    # 2. Repeated 2-row stacked/spanning header on a subsequent page (even with 0/1 data rows).
    if len(rows) >= 2:
        if not skip_stacked:
            has_row0_merges, has_gaps_or_units = _has_stacked_header_structure(
                rows[0], rows[1], merges
            )
            if has_row0_merges or has_gaps_or_units:
                combined = _combine_two_header_rows(rows[0], rows[1], merges)
                combined_norm = tuple(normalize_header_text(c) for c in combined)
                matched_stacked = _find_matching_header_group(groups, combined_norm, config)
                if matched_stacked is not None:
                    return matched_stacked, 2

        # 3. Orphan repeated title banner + repeated header row (len == 2, skipped by banner strip).
        if len(rows[0]) >= 2:
            row0_non_empty = [c for c in rows[0] if c.strip()]
            if len(row0_non_empty) == 1:
                row1_norm = tuple(normalize_header_text(c) for c in rows[1])
                matched_after_banner = _find_matching_header_group(groups, row1_norm, config)
                if matched_after_banner is not None:
                    return matched_after_banner, 2

    return None


class _IncrementalTableGrouper:
    """Online page-ordered table grouper for `merge in ('schema', 'none')`.

    Classifies each cell at most once per table (reusing column type tallies across stacked-header
    flattening, header scoring, continuation matching, and schema creation) and supports streaming
    debug-overlay rendering immediately after each page completes.
    """

    def __init__(self, config: ExtractionConfig) -> None:
        self.config = config
        self.groups: list[TableGroup] = []
        self.groups_by_id: dict[int, TableGroup] = {}
        self.used_slugs: set[str] = set()
        self.table_to_group: dict[tuple[int, int, int], int] = {}

    def add_table(self, table: ExtractedTable) -> int | None:
        raw_rows, x_spans, raw_merges, raw_confs = _normalize_table_grid_with_confs(table)
        if not raw_rows:
            return None

        stripped_rows, stripped_merges, table_title = strip_title_banner_rows(
            raw_rows, raw_merges, table.title
        )
        banner_drop = len(raw_rows) - len(stripped_rows)
        banner_stripped = banner_drop > 0
        stripped_confs = raw_confs[banner_drop:] if raw_confs is not None else None
        num_cols = len(stripped_rows[0])

        # Tally body column types once per table so flatten_stacked_headers, score_header,
        # _find_continuation_group, and _make_schema share classifications with zero recomputation.
        tail_counts: list[Counter[ColumnType]] | None = None
        r0_types: list[ColumnType] | None = None
        r1_types: list[ColumnType] | None = None
        if len(stripped_rows) >= 3 and num_cols >= 2:
            tail_counts = _count_column_types(stripped_rows[2:], num_cols)
            tail_types = _counts_to_column_types(tail_counts)
            r0_types = [classify_cell(c) for c in stripped_rows[0]]
            r1_types = [classify_cell(c) for c in stripped_rows[1]]
            rows, stacked_header = flatten_stacked_headers(
                stripped_rows,
                stripped_merges,
                body_types=tail_types,
                r0_types=r0_types,
                r1_types=r1_types,
            )
            if stacked_header:
                body_counts = tail_counts
                body_types_for_score = tail_types
                first_row_types: list[ColumnType] | None = None
            else:
                _add_row_to_column_counts(tail_counts, stripped_rows[1], r1_types)
                body_counts = tail_counts
                body_types_for_score = _counts_to_column_types(body_counts)
                first_row_types = r0_types
        else:
            rows, stacked_header = flatten_stacked_headers(stripped_rows, stripped_merges)
            if len(rows) >= 2:
                body_counts = _count_column_types(rows[1:], num_cols)
                body_types_for_score = _counts_to_column_types(body_counts)
                first_row_types = [classify_cell(c) for c in rows[0]]
            else:
                body_counts = _count_column_types(rows, num_cols)
                body_types_for_score = _counts_to_column_types(body_counts)
                first_row_types = None

        row_confs: list[list[float | None]] | None
        if stripped_confs is None:
            row_confs = None
        elif stacked_header:
            row_confs = [[None] * num_cols, *stripped_confs[2:]]
        else:
            row_confs = stripped_confs

        key = (table.page_number, table.image_index, table.table_index_on_page)
        assessment = score_header(
            rows,
            body_types=body_types_for_score if len(rows) >= 2 else None,
            first_types=first_row_types,
        )
        has_header = stacked_header or assessment.is_header

        if self.config.merge == "schema":
            # 1. Check if this table repeats an existing group's header (single-row,
            #    2-row stacked, or banner + header), even on 1-row or short pages.
            repeated_match = _match_repeated_header_group(
                self.groups,
                rows,
                [] if stacked_header else stripped_merges,
                self.config,
                skip_stacked=stacked_header,
            )
            if repeated_match is not None:
                matched_header_group, header_row_count = repeated_match
                if self.config.deduplicate_headers:
                    data_rows, data_confs, _ = _strip_repeated_interior_headers_with_confs(
                        rows[header_row_count:],
                        row_confs[header_row_count:] if row_confs is not None else None,
                        matched_header_group.schema.normalized_headers,
                        self.config,
                    )
                    header_dedup = True
                else:
                    data_rows = rows
                    data_confs = row_confs
                    header_dedup = False

                _extend_group_rows_and_confs(matched_header_group, data_rows, data_confs)
                matched_header_group.sources.append(
                    TableSourceRef(
                        page_number=table.page_number,
                        table_index_on_page=table.table_index_on_page,
                        bbox=table.bbox,
                        row_count=len(data_rows),
                        header_deduplicated=header_dedup,
                        matched_as="header_match",
                        image_index=table.image_index,
                    )
                )
                self.table_to_group[key] = matched_header_group.group_id
                return matched_header_group.group_id

            # 2. Check whether this continues an open group from the same or preceding page
            #    WITHOUT a repeated header. Also catches borderline all-text continuations
            #    whose first data row contains an incidental keyword (e.g. "State", "Order")
            #    when column geometry strongly matches the preceding table.
            borderline_all_text = (
                not stacked_header
                and assessment.contrast_cols == 0
                and assessment.keyword_hits <= 1
                and assessment.score <= 4
            )
            all_rows_types: tuple[ColumnType, ...] | None = None
            if not has_header or borderline_all_text:
                if len(rows) >= 2:
                    all_counts = [Counter(c) for c in body_counts]
                    _add_row_to_column_counts(all_counts, rows[0], first_row_types)
                    all_rows_types = _counts_to_column_types(all_counts)
                else:
                    all_rows_types = body_types_for_score
                cont_group = _find_continuation_group(
                    self.groups,
                    table.page_number,
                    rows,
                    x_spans,
                    self.config,
                    require_geometry=has_header,
                    candidate_types=all_rows_types,
                )
                if cont_group is not None:
                    # Preserve leading 1-cell section divider rows on headerless continuations
                    # instead of discarding them as page-level title banners.
                    use_raw_for_cont = banner_stripped and not stacked_header
                    cont_rows = raw_rows if use_raw_for_cont else rows
                    cont_confs = raw_confs if use_raw_for_cont else row_confs
                    interior_dedup = False
                    if cont_group.schema.has_header:
                        cont_rows, cont_confs, interior_dedup = (
                            _strip_repeated_interior_headers_with_confs(
                                cont_rows,
                                cont_confs,
                                cont_group.schema.normalized_headers,
                                self.config,
                            )
                        )
                    _extend_group_rows_and_confs(cont_group, cont_rows, cont_confs)
                    cont_group.sources.append(
                        TableSourceRef(
                            page_number=table.page_number,
                            table_index_on_page=table.table_index_on_page,
                            bbox=table.bbox,
                            row_count=len(cont_rows),
                            header_deduplicated=interior_dedup,
                            matched_as="continuation",
                            image_index=table.image_index,
                        )
                    )
                    self.table_to_group[key] = cont_group.group_id
                    return cont_group.group_id
        else:
            all_rows_types = None

        # 3. Start a new logical TableGroup (both for `merge="none"` and new schemas).
        group_id = len(self.groups) + 1
        if has_header:
            schema_col_types = body_types_for_score
        elif all_rows_types is not None:
            schema_col_types = all_rows_types
        elif len(rows) >= 2:
            all_counts = [Counter(c) for c in body_counts]
            _add_row_to_column_counts(all_counts, rows[0], first_row_types)
            schema_col_types = _counts_to_column_types(all_counts)
        else:
            schema_col_types = body_types_for_score

        schema = _make_schema(
            rows,
            x_spans,
            has_header,
            title=table_title,
            column_types=schema_col_types,
        )
        slug = make_table_slug(group_id, schema, self.used_slugs)
        raw_body = rows[1:] if has_header else rows
        raw_body_confs = (
            (row_confs[1:] if has_header else row_confs) if row_confs is not None else None
        )
        interior_dedup = False
        if has_header:
            raw_body, raw_body_confs, interior_dedup = _strip_repeated_interior_headers_with_confs(
                raw_body, raw_body_confs, schema.normalized_headers, self.config
            )
        group = TableGroup(
            group_id=group_id,
            slug=slug,
            schema=schema,
            rows=[list(r) for r in raw_body],
            sources=[
                TableSourceRef(
                    page_number=table.page_number,
                    table_index_on_page=table.table_index_on_page,
                    bbox=table.bbox,
                    row_count=len(raw_body),
                    header_deduplicated=interior_dedup,
                    matched_as="initial",
                    image_index=table.image_index,
                )
            ],
            cell_confidences=(
                [list(c) for c in raw_body_confs] if raw_body_confs is not None else None
            ),
        )
        self.groups.append(group)
        self.groups_by_id[group_id] = group
        self.table_to_group[key] = group_id
        return group_id


def group_tables(
    tables: list[ExtractedTable],
    config: ExtractionConfig,
) -> tuple[list[TableGroup], dict[tuple[int, int, int], int]]:
    """Group extracted tables into logical TableGroups according to `config.merge`.

    Handles tables with repeated headers on every page, tables without repeated headers
    (headerless continuations), intermittent repeated headers, stacked 2-row headers,
    mid-table repeated headers, and margin-shifted duplex scans.

    Returns:
        Tuple of:
        - list of logical TableGroups
        - mapping from (page_number, image_index, table_index_on_page) -> group_id
    """
    if config.merge not in ("schema", "none", "all"):
        raise ValueError(
            f"Unsupported merge mode: {config.merge!r}. Expected 'schema', 'none', or 'all'."
        )

    # Preserve document reading order: page -> image -> top-to-bottom table index.
    ordered = sorted(
        tables,
        key=lambda t: (
            t.page_number,
            t.image_index,
            t.bbox.y1 if t.bbox else float(t.table_index_on_page),
            t.table_index_on_page,
        ),
    )

    if config.merge == "all":
        return _group_all(ordered, config, set())

    grouper = _IncrementalTableGrouper(config)
    for table in ordered:
        grouper.add_table(table)
    return grouper.groups, grouper.table_to_group


def _group_all(
    ordered: list[ExtractedTable],
    config: ExtractionConfig,
    used_slugs: set[str],
) -> tuple[list[TableGroup], dict[tuple[int, int, int], int]]:
    """`--merge all` mode: concatenate all tables into a single CSV."""
    table_to_group: dict[tuple[int, int, int], int] = {}
    normalized_items: list[
        tuple[
            ExtractedTable,
            list[list[str]],
            list[list[float | None]] | None,
            tuple[tuple[float, float], ...] | None,
            bool,
            str | None,
        ]
    ] = []

    for table in ordered:
        rows, x_spans, merges, raw_confs = _normalize_table_grid_with_confs(table)
        if rows:
            pre_len = len(rows)
            rows, merges, table_title = strip_title_banner_rows(rows, merges, table.title)
            drop = pre_len - len(rows)
            confs = raw_confs[drop:] if raw_confs is not None else None
            rows, stacked_header = flatten_stacked_headers(rows, merges)
            if confs is not None and stacked_header:
                confs = [[None] * len(rows[0]), *confs[2:]]
            normalized_items.append((table, rows, confs, x_spans, stacked_header, table_title))

    if not normalized_items:
        return [], table_to_group

    _, first_rows, _, first_spans, first_stacked, first_title = normalized_items[0]
    first_has_header = first_stacked or detect_header(first_rows)
    first_schema = _make_schema(first_rows, first_spans, first_has_header, title=first_title)

    max_cols = max(len(rows[0]) for _, rows, _, _, _, _ in normalized_items)
    padded_headers = list(first_schema.headers) + [
        f"col_{i + 1}" for i in range(len(first_schema.headers), max_cols)
    ]
    merged_schema = TableSchema(
        has_header=first_has_header,
        headers=tuple(padded_headers),
        normalized_headers=tuple(normalize_header_text(h) for h in padded_headers),
        num_columns=max_cols,
        column_types=first_schema.column_types
        + tuple("empty" for _ in range(max_cols - len(first_schema.column_types))),
        column_x_spans=(
            first_schema.column_x_spans if max_cols == first_schema.num_columns else None
        ),
        title=first_schema.title,
    )
    slug = make_table_slug(1, merged_schema, used_slugs)
    group = TableGroup(group_id=1, slug=slug, schema=merged_schema)

    for idx, (table, rows, row_confs, _, _, _) in enumerate(normalized_items):
        key = (table.page_number, table.image_index, table.table_index_on_page)
        dedup = False
        if idx == 0:
            body = rows[1:] if first_has_header else rows
            body_confs = (
                (row_confs[1:] if first_has_header else row_confs)
                if row_confs is not None
                else None
            )
            if first_has_header:
                body, body_confs, dedup = _strip_repeated_interior_headers_with_confs(
                    body, body_confs, first_schema.normalized_headers, config
                )
            reason = "initial"
        else:
            first_norm = tuple(normalize_header_text(c) for c in rows[0])
            if first_has_header and headers_match(
                first_schema.normalized_headers,
                first_norm,
                mean_threshold=config.header_similarity,
                min_col_threshold=config.min_column_similarity,
            ):
                if config.deduplicate_headers:
                    body, body_confs, _ = _strip_repeated_interior_headers_with_confs(
                        rows[1:],
                        row_confs[1:] if row_confs is not None else None,
                        first_schema.normalized_headers,
                        config,
                    )
                    dedup = True
                else:
                    body = rows
                    body_confs = row_confs
                    dedup = False
                reason = "header_match"
            else:
                body = rows
                body_confs = row_confs
                if first_has_header:
                    body, body_confs, dedup = _strip_repeated_interior_headers_with_confs(
                        body, body_confs, first_schema.normalized_headers, config
                    )
                reason = "forced_all"

        padded_body = [r + [""] * (max_cols - len(r)) for r in body]
        _extend_group_rows_and_confs(group, padded_body, body_confs)
        group.sources.append(
            TableSourceRef(
                page_number=table.page_number,
                table_index_on_page=table.table_index_on_page,
                bbox=table.bbox,
                row_count=len(padded_body),
                header_deduplicated=dedup,
                matched_as=reason,  # type: ignore[arg-type]
                image_index=table.image_index,
            )
        )
        table_to_group[key] = 1

    return [group], table_to_group
