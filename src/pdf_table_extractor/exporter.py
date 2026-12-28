"""CSV, manifest.json, and ZIP bundle export utilities."""

from __future__ import annotations

import csv
import errno
import io
import json
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO, Any

from pdf_table_extractor.models import (
    VALID_CSV_DELIMITERS,
    ExtractionResult,
    FormulaGuardMode,
    NumberFormatMode,
    TableGroup,
)

_UNSAFE_STEM_CHARS_RE = re.compile(r"[^\w.\-]+")
_FORMULA_TRIGGERS: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")
_FORMULA_TRIGGER_START: tuple[str, ...] = ("=", "+", "-", "@")
_LEADING_WS_OR_BOM_RE = re.compile(r"[\s\ufeff]+")
_MAX_EXPORT_STEM_BYTES = 150
_MAX_EXPORT_SLUG_BYTES = 80
_SIGNED_CURR_CHAR = r"[$€£¥₹₪₽₴₩₺]"
_SIGNED_CURR_CODE = (
    r"(?:USD|EUR|GBP|CAD|AUD|CHF|ILS|NIS|RUB|UAH|PLN|INR|JPY|KRW|"
    r"BRL|SEK|NOK|DKK|CZK|HUF|RON|SAR|AED|MXN|SGD|HKD|NZD|ZAR|TRY|TWD|THB|IDR|MYR|PHP|"
    r'zł|Rs\.?|руб\.?|ש["״]ח|원|円|元)'
)
_SIGNED_CURR_SYM = rf"(?:{_SIGNED_CURR_CHAR}|{_SIGNED_CURR_CODE})"
_SIGNED_NUMBER_CORE = (
    r"(?:"
    r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?"
    r"|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?:\.[0-9]+)?"
    r"|[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?"
    r"|[0-9]{1,3}(?:['’][0-9]{3})+(?:[.,][0-9]+)?"
    r"|[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+(?:[.,][0-9]+)?"
    r"|[0-9]+(?:[.,][0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r")"
)
_INLINE_SP = r"[ \u00a0\u202f]"
# Prefix alpha currency codes require a separating space (e.g. `-JPY 12,500`, `-Rs. 1,23,456.78`)
# so Excel cell references like `-EUR100` or `-CAD1` stay escaped under CWE-1236.
_SIGNED_NUMBER_RE = re.compile(
    rf"^[+-](?:{_INLINE_SP}?{_SIGNED_CURR_CHAR}{_INLINE_SP}?|{_INLINE_SP}?{_SIGNED_CURR_CODE}{_INLINE_SP})?"
    rf"{_SIGNED_NUMBER_CORE}(?:{_INLINE_SP}?(?:%|{_SIGNED_CURR_SYM}))?\Z",
    re.IGNORECASE,
)
_VALID_FORMULA_GUARDS: tuple[FormulaGuardMode, ...] = ("none", "non_numeric", "strict")
_VALID_NUMBER_FORMATS: tuple[NumberFormatMode, ...] = ("none", "european")
_EUR_CURR_TOKEN = _SIGNED_CURR_SYM
# Exclude ambiguous `[1-9][0-9]*,[0-9]{3}` (e.g. US `$1,250`, `10,000`, `¥12,500`) from `comma_dec`
# so enabling European normalization never corrupts non-European thousands integers by 1000x.
# Cap `dot_int` at `{2}` dot groups (millions, e.g. `1.234.567`) so 4-octet IPv4 addresses
# (`192.168.100.200`) are never misread as numbers.
_EUR_NUMBER_CORE = (
    r"(?P<dot_dec>[0-9]{1,3}(?:\.[0-9]{3})+,[0-9]+)"
    r"|(?P<space_dec>[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+,[0-9]+)"
    r"|(?P<comma_dec>0,[0-9]+|[0-9]+,[0-9]{1,2}|[0-9]+,[0-9]{4,})"
    r"|(?P<dot_int>[1-9][0-9]{0,2}(?:\.[0-9]{3}){2})"
)
_EUR_EDGE_WS = r"[ \t\r\n\u00a0\u202f]*"
_EUR_CELL_RE = re.compile(
    rf"^(?P<lead_ws>{_EUR_EDGE_WS})"
    rf"(?P<open_paren>\({_INLINE_SP}*)?"
    rf"(?P<prefix>(?:[+-]{_INLINE_SP}*)?(?:{_EUR_CURR_TOKEN}{_INLINE_SP}*)?(?:[+-]{_INLINE_SP}*)?)"
    rf"(?:{_EUR_NUMBER_CORE})"
    rf"(?P<suffix>(?:{_INLINE_SP}*[+-])?(?:{_INLINE_SP}*%)?(?:{_INLINE_SP}*{_EUR_CURR_TOKEN})?(?:{_INLINE_SP}*[+-])?)"
    rf"(?P<close_paren>{_INLINE_SP}*\))?"
    rf"(?P<trail_ws>{_EUR_EDGE_WS})\Z",
    re.IGNORECASE,
)


def _validate_csv_delimiter(delimiter: str) -> None:
    if delimiter not in VALID_CSV_DELIMITERS:
        raise ValueError(
            f"Unsupported csv_delimiter: {delimiter!r}. Expected one of {VALID_CSV_DELIMITERS!r}."
        )


def _validate_number_format(normalize_numbers: str) -> None:
    if normalize_numbers not in _VALID_NUMBER_FORMATS:
        raise ValueError(
            f"Unsupported normalize_numbers: {normalize_numbers!r}. Expected 'none' or 'european'."
        )


def normalize_european_number(value: str) -> str:
    """Convert unambiguous European-formatted numeric cells to dot-decimal format.

    Examples:
        - `"1.234,56"` -> `"1234.56"`
        - `"-45,00"` -> `"-45.00"`
        - `"1 234,56"` -> `"1234.56"`
        - `"(320,50)"` -> `"(320.50)"`
        - `"12.500,00 €"` -> `"12500.00 €"`
        - `"19,5%"` -> `"19.5%"`
        - `"1.234.567"` -> `"1234567"`

    Leaves dates (`05.12.2026`), IDs (`ES91-2100`, `FAC-2026.01`), IPv4 addresses,
    US-formatted numbers (`1,234.56`), and ambiguous single-dot numbers (`1.234`) untouched.
    """
    if not value or len(value) > 96:
        return value
    if "," not in value and "." not in value:
        return value
    match = _EUR_CELL_RE.match(value)
    if match is None:
        return value
    open_p = match.group("open_paren") or ""
    close_p = match.group("close_paren") or ""
    # Require balanced accounting parentheses (never match half-parenthesized text).
    if bool(open_p) != bool(close_p):
        return value
    prefix = match.group("prefix") or ""
    suffix = match.group("suffix") or ""
    # Reject double signs like "+-1,23", "--1,23", or "-1,23-".
    if sum(1 for ch in prefix + suffix if ch in "+-") > 1:
        return value

    dot_dec = match.group("dot_dec")
    space_dec = match.group("space_dec")
    comma_dec = match.group("comma_dec")
    dot_int = match.group("dot_int")

    if dot_dec is not None:
        normalized_core = dot_dec.replace(".", "").replace(",", ".")
    elif space_dec is not None:
        normalized_core = (
            space_dec.replace(" ", "").replace("\u00a0", "").replace("\u202f", "").replace(",", ".")
        )
    elif comma_dec is not None:
        normalized_core = comma_dec.replace(",", ".")
    elif dot_int is not None:
        normalized_core = dot_int.replace(".", "")
    else:
        return value

    return (
        f"{match.group('lead_ws')}{open_p}{prefix}{normalized_core}"
        f"{match.group('suffix') or ''}{close_p}{match.group('trail_ws')}"
    )


def _validate_formula_guard(formula_guard: str) -> None:
    if formula_guard not in _VALID_FORMULA_GUARDS:
        raise ValueError(
            f"Unsupported formula_guard: {formula_guard!r}. "
            "Expected 'none', 'non_numeric', or 'strict'."
        )


def _sanitize_csv_cell_unchecked(value: str, formula_guard: FormulaGuardMode) -> str:
    """Fast-path CWE-1236 sanitizer assuming `formula_guard` is already validated and != 'none'."""
    if not value:
        return value
    first = value[0]
    if not (first in _FORMULA_TRIGGERS or first.isspace() or first == "\ufeff"):
        return value
    if first in _FORMULA_TRIGGERS:
        starts_trigger = True
    else:
        match = _LEADING_WS_OR_BOM_RE.match(value)
        idx = match.end() if match is not None else 0
        starts_trigger = idx < len(value) and value[idx] in _FORMULA_TRIGGER_START
    if not starts_trigger:
        return value
    if (
        formula_guard == "non_numeric"
        and first in ("+", "-", " ")
        and _SIGNED_NUMBER_RE.match(value.lstrip(" "))
    ):
        return value
    return "'" + value


def sanitize_csv_cell(value: str, *, formula_guard: FormulaGuardMode = "none") -> str:
    """Neutralize spreadsheet formula triggers (CWE-1236) according to `formula_guard`.

    - `"none"`: preserve cell values verbatim (default for backwards compatibility).
    - `"non_numeric"`: prefix leading `=`, `+`, `-`, `@`, `\\t`, `\\r` (or leading Unicode
      whitespace / BOM followed by a formula trigger) with `'` unless the cell is a plain
      signed number such as `-42.50` or `+12%`.
    - `"strict"`: prefix any cell starting with a formula trigger (or leading whitespace / BOM
      followed by one) with `'`.
    """
    _validate_formula_guard(formula_guard)
    if formula_guard == "none" or not value:
        return value
    return _sanitize_csv_cell_unchecked(value, formula_guard)


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Truncate `text` to at most `max_bytes` UTF-8 bytes without splitting code points."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _sanitize_filename_component(raw: str, *, fallback: str, max_bytes: int) -> str:
    """Return a single filesystem-safe filename component bounded to `max_bytes` UTF-8 bytes."""
    leaf = Path(raw.replace("\\", "/")).name
    cleaned = _UNSAFE_STEM_CHARS_RE.sub("_", leaf).strip("._")
    cleaned = _truncate_utf8_bytes(cleaned, max_bytes).strip("._")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned


def _safe_export_stem(
    stem_override: str | None,
    source_pdf: Path,
    *,
    max_bytes: int = _MAX_EXPORT_STEM_BYTES,
) -> str:
    """Return a filesystem-safe filename stem with no path separators, traversal, or overflow."""
    if stem_override is not None and stem_override.strip():
        raw = stem_override
    elif source_pdf.is_dir():
        raw = source_pdf.name or source_pdf.resolve().name
    else:
        raw = source_pdf.stem
    return _sanitize_filename_component(raw, fallback="output", max_bytes=max_bytes)


def _safe_group_slug(slug: str, group_id: int) -> str:
    """Return a filesystem- and archive-safe slug component for a TableGroup."""
    return _sanitize_filename_component(
        slug,
        fallback=f"table_{group_id:02d}",
        max_bytes=_MAX_EXPORT_SLUG_BYTES,
    )


def _append_stem_suffix(
    base_stem: str,
    suffix: int,
    *,
    max_bytes: int = _MAX_EXPORT_STEM_BYTES,
) -> str:
    """Append `_{suffix}` to `base_stem` while preserving the UTF-8 byte budget."""
    tag = f"_{suffix}"
    budget = max(1, max_bytes - len(tag.encode("utf-8")))
    prefix = _truncate_utf8_bytes(base_stem, budget).rstrip("._") or "output"
    return f"{prefix}{tag}"


def _validate_archive_member_name(name: str) -> str:
    """Ensure a CSV/manifest/ZIP member name is a single safe leaf filename."""
    if (
        not name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or name in (".", "..")
        or PurePosixPath(name).name != name
    ):
        raise ValueError(f"Unsafe export filename: {name!r}")
    return name


def _unique_export_filename(stem: str, safe_slug: str, ext: str, used: set[str]) -> str:
    """Build a case-insensitively unique, safe export filename within filesystem byte limits."""
    candidate = f"{stem}_{safe_slug}{ext}"
    suffix = 2
    while candidate.casefold() in used:
        tag = f"_{suffix}"
        budget = max(1, _MAX_EXPORT_SLUG_BYTES - len(tag.encode("utf-8")))
        short_slug = _truncate_utf8_bytes(safe_slug, budget).rstrip("._") or "table"
        candidate = f"{stem}_{short_slug}{tag}{ext}"
        suffix += 1
    used.add(candidate.casefold())
    return _validate_archive_member_name(candidate)


def _ensure_within_directory(dest: Path, root_dir: Path) -> Path:
    """Verify `dest` is not a symlink and resolves strictly inside `root_dir`."""
    if dest.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {dest}")
    resolved_root = root_dir.resolve()
    resolved_dest = dest.resolve()
    if not resolved_dest.is_relative_to(resolved_root) or resolved_dest == resolved_root:
        raise ValueError(f"Export path escapes target directory: {dest}")
    return dest


def _open_write_nofollow(
    path: Path,
    *,
    binary: bool = False,
    encoding: str | None = None,
    newline: str | None = None,
) -> IO[Any]:
    """Open `path` for writing without following symlinks (`O_NOFOLLOW` where available)."""
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    if binary and hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(os.fspath(path), flags, 0o666)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ValueError(f"Refusing to write to symlink path: {path}") from exc
        raise
    try:
        if binary:
            return os.fdopen(fd, "wb")
        return os.fdopen(fd, "w", encoding=encoding or "utf-8", newline=newline)
    except Exception:
        os.close(fd)
        raise


def _guarded_csv_rows(
    group: TableGroup,
    *,
    formula_guard: FormulaGuardMode = "none",
    normalize_numbers: NumberFormatMode = "none",
) -> list[list[str]]:
    _validate_formula_guard(formula_guard)
    _validate_number_format(normalize_numbers)
    rows = group.csv_rows()
    if normalize_numbers == "european":
        start_idx = 1 if group.schema.has_header and rows else 0
        normalized: list[list[str]] = [list(rows[0])] if start_idx == 1 else []
        for row in rows[start_idx:]:
            normalized.append([normalize_european_number(cell) for cell in row])
        rows = normalized
    if formula_guard == "none":
        return rows
    return [[_sanitize_csv_cell_unchecked(cell, formula_guard) for cell in row] for row in rows]


def render_group_csv_text(
    group: TableGroup,
    *,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
    delimiter: str = ",",
    normalize_numbers: NumberFormatMode = "none",
) -> str:
    """Serialize a TableGroup to an RFC 4180 CSV string."""
    _validate_formula_guard(formula_guard)
    _validate_csv_delimiter(delimiter)
    _validate_number_format(normalize_numbers)
    buf = io.StringIO()
    if utf8_bom:
        buf.write("\ufeff")
    writer = csv.writer(
        buf,
        delimiter=delimiter,
        quotechar='"',
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    writer.writerows(
        _guarded_csv_rows(
            group,
            formula_guard=formula_guard,
            normalize_numbers=normalize_numbers,
        )
    )
    return buf.getvalue()


def write_group_csv(
    group: TableGroup,
    path: Path,
    *,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
    delimiter: str = ",",
    normalize_numbers: NumberFormatMode = "none",
) -> Path:
    """Write a TableGroup to a UTF-8 CSV file with consistent LF line endings."""
    _validate_formula_guard(formula_guard)
    _validate_csv_delimiter(delimiter)
    _validate_number_format(normalize_numbers)
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if utf8_bom else "utf-8"
    with _open_write_nofollow(path, binary=False, encoding=encoding, newline="") as fh:
        writer = csv.writer(
            fh,
            delimiter=delimiter,
            quotechar='"',
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
        )
        writer.writerows(
            _guarded_csv_rows(
                group,
                formula_guard=formula_guard,
                normalize_numbers=normalize_numbers,
            )
        )
    return path


def compute_result_quality(result: ExtractionResult) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute OCR confidence quality metrics and row reconciliation counts for `result`."""
    raw_rows_total = sum(
        sum(1 for row in tbl.rows if any(c.strip() for c in row)) for tbl in result.raw_tables
    )
    merged_data_rows = sum(len(group.rows) for group in result.groups)
    header_rows_extracted = sum(1 for group in result.groups if group.schema.has_header)
    deduplicated_header_rows = sum(
        1 for group in result.groups for src in group.sources if src.header_deduplicated
    )

    ocr_confs: list[float] = []
    for group in result.groups:
        if group.cell_confidences is not None:
            for conf_row in group.cell_confidences:
                for val in conf_row:
                    if val is not None:
                        ocr_confs.append(val)

    low_confidence_cells = sum(1 for c in ocr_confs if c < 0.75)
    mean_ocr_confidence = round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None

    geom_detected_cells = 0
    geom_populated_cells = 0
    dropped_empty_rows = 0
    for tbl in result.raw_tables:
        if tbl.detected_grid_cells is not None and tbl.ocr_populated_cells is not None:
            geom_detected_cells += tbl.detected_grid_cells
            geom_populated_cells += tbl.ocr_populated_cells
            dropped_empty_rows += tbl.dropped_empty_rows
    ocr_fill_ratio: float | None = (
        round(geom_populated_cells / geom_detected_cells, 4) if geom_detected_cells > 0 else None
    )

    reconciliation: dict[str, Any] = {
        "raw_tables": len(result.raw_tables),
        "logical_tables": len(result.groups),
        "raw_rows_total": raw_rows_total,
        "header_rows_extracted": header_rows_extracted,
        "deduplicated_header_rows": deduplicated_header_rows,
        "merged_data_rows": merged_data_rows,
        "dropped_empty_rows": dropped_empty_rows,
    }
    quality: dict[str, Any] = {
        "low_confidence_cells": low_confidence_cells,
        "mean_ocr_confidence": mean_ocr_confidence,
        "detected_grid_cells": geom_detected_cells if geom_detected_cells > 0 else None,
        "ocr_populated_cells": geom_populated_cells if geom_detected_cells > 0 else None,
        "ocr_fill_ratio": ocr_fill_ratio,
        "dropped_empty_rows": dropped_empty_rows,
        "rotated_pages": dict(result.rotated_pages),
    }
    return quality, reconciliation


def build_manifest(
    result: ExtractionResult,
    csv_filenames: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Create a JSON-serializable extraction manifest."""
    name_map = csv_filenames or {}
    quality, reconciliation = compute_result_quality(result)
    payload: dict[str, Any] = {
        "source_pdf": str(result.source_pdf),
        "backend": result.backend,
        "resolved_device": result.resolved_device,
        "execution_provider": result.execution_provider,
        "total_pages": result.total_pages,
        "processed_pages": result.processed_pages,
        "native_text_pages": result.native_text_pages,
        "ocr_pages": result.ocr_pages,
        "layout_pages": result.layout_pages,
        "ocr_invoked_pages": result.ocr_invoked_pages,
        "ocr_token_count": result.ocr_token_count,
        "zero_table_fallback_pages": result.zero_table_fallback_pages,
        "borderless_prose_rejected": result.borderless_prose_rejected,
        "raw_table_count": len(result.raw_tables),
        "logical_table_count": len(result.groups),
        "reconciliation": reconciliation,
        "quality": quality,
        "tables": [
            group.to_dict(csv_filename=name_map.get(group.group_id)) for group in result.groups
        ],
        "warnings": list(result.warnings),
        "debug_images": [str(p) for p in result.debug_images],
    }
    if result.layout_label_counts:
        payload["layout_label_counts"] = dict(result.layout_label_counts)
    if result.detected_ocr_lang is not None:
        payload["detected_ocr_lang"] = result.detected_ocr_lang
    if result.ocr_lang_uncertain:
        payload["ocr_lang_uncertain"] = True
    if result.rotated_pages:
        payload["rotated_pages"] = dict(result.rotated_pages)
    return payload


def export_result(
    result: ExtractionResult,
    output_dir: Path,
    *,
    write_manifest: bool = True,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
    delimiter: str = ",",
    normalize_numbers: NumberFormatMode = "none",
    stem_override: str | None = None,
) -> dict[str, Any]:
    """Export all logical table groups in `result` to CSVs + optional manifest.json."""
    _validate_formula_guard(formula_guard)
    _validate_csv_delimiter(delimiter)
    _validate_number_format(normalize_numbers)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_export_stem(stem_override, result.source_pdf)
    csv_files: list[Path] = []
    csv_name_map: dict[int, str] = {}
    used_filenames: set[str] = set()

    for group in result.groups:
        safe_slug = _safe_group_slug(group.slug, group.group_id)
        filename = _unique_export_filename(stem, safe_slug, ".csv", used_filenames)
        dest = _ensure_within_directory(output_dir / filename, output_dir)
        write_group_csv(
            group,
            dest,
            utf8_bom=utf8_bom,
            formula_guard=formula_guard,
            delimiter=delimiter,
            normalize_numbers=normalize_numbers,
        )
        csv_files.append(dest)
        csv_name_map[group.group_id] = filename

    manifest = build_manifest(result, csv_name_map)
    manifest_path: Path | None = None
    if write_manifest:
        manifest_filename = _validate_archive_member_name(f"{stem}_manifest.json")
        manifest_path = _ensure_within_directory(output_dir / manifest_filename, output_dir)
        with _open_write_nofollow(manifest_path, binary=False, encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=2, ensure_ascii=False))

    return {
        "output_dir": output_dir,
        "csv_files": csv_files,
        "manifest_path": manifest_path,
        "manifest": manifest,
    }


def export_result_zip_bytes(
    result: ExtractionResult,
    *,
    include_manifest: bool = True,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
    delimiter: str = ",",
    normalize_numbers: NumberFormatMode = "none",
    stem_override: str | None = None,
) -> bytes:
    """Create an in-memory ZIP archive containing all CSVs and optional manifest.json."""
    _validate_formula_guard(formula_guard)
    _validate_csv_delimiter(delimiter)
    _validate_number_format(normalize_numbers)
    stem = _safe_export_stem(stem_override, result.source_pdf)
    csv_name_map: dict[int, str] = {}
    used_filenames: set[str] = set()
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for group in result.groups:
            safe_slug = _safe_group_slug(group.slug, group.group_id)
            filename = _unique_export_filename(stem, safe_slug, ".csv", used_filenames)
            csv_name_map[group.group_id] = filename
            csv_text = render_group_csv_text(
                group,
                utf8_bom=utf8_bom,
                formula_guard=formula_guard,
                delimiter=delimiter,
                normalize_numbers=normalize_numbers,
            )
            zf.writestr(filename, csv_text.encode("utf-8"))

        if include_manifest:
            manifest = build_manifest(result, csv_name_map)
            manifest_member = _validate_archive_member_name(f"{stem}_manifest.json")
            zf.writestr(
                manifest_member,
                json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"),
            )

    return buf.getvalue()


def export_result_zip(
    result: ExtractionResult,
    zip_path: Path,
    *,
    include_manifest: bool = True,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
    delimiter: str = ",",
    normalize_numbers: NumberFormatMode = "none",
    stem_override: str | None = None,
) -> Path:
    """Write a ZIP archive containing all CSVs and optional manifest.json to disk."""
    if zip_path.is_symlink():
        raise ValueError(f"Refusing to write to symlink path: {zip_path}")
    zip_bytes = export_result_zip_bytes(
        result,
        include_manifest=include_manifest,
        utf8_bom=utf8_bom,
        formula_guard=formula_guard,
        delimiter=delimiter,
        normalize_numbers=normalize_numbers,
        stem_override=stem_override,
    )
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with _open_write_nofollow(zip_path, binary=True) as fh:
        fh.write(zip_bytes)
    return zip_path
