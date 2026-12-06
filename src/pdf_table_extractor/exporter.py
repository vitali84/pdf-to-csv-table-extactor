"""CSV, manifest.json, and ZIP bundle export utilities."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from pdf_table_extractor.models import ExtractionResult, FormulaGuardMode, TableGroup

_UNSAFE_STEM_CHARS_RE = re.compile(r"[^\w.\-]+")
_FORMULA_TRIGGERS: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")
_FORMULA_TRIGGER_START: tuple[str, ...] = ("=", "+", "-", "@")
_FORMULA_FIRST_CHARS: frozenset[str] = frozenset("=+-@ \t\r\n")
_SIGNED_NUMBER_RE = re.compile(r"^[+-](?:\d{1,3}(?:[, ]\d{3})+|\d+)(?:[.,]\d+)?%?\Z")
_VALID_FORMULA_GUARDS: tuple[FormulaGuardMode, ...] = ("none", "non_numeric", "strict")


def _validate_formula_guard(formula_guard: str) -> None:
    if formula_guard not in _VALID_FORMULA_GUARDS:
        raise ValueError(
            f"Unsupported formula_guard: {formula_guard!r}. "
            "Expected 'none', 'non_numeric', or 'strict'."
        )


def _sanitize_csv_cell_unchecked(value: str, formula_guard: FormulaGuardMode) -> str:
    """Fast-path CWE-1236 sanitizer assuming `formula_guard` is already validated and != 'none'."""
    if not value or value[0] not in _FORMULA_FIRST_CHARS:
        return value
    first = value[0]
    if first in _FORMULA_TRIGGERS:
        starts_trigger = True
    else:
        starts_trigger = value.lstrip(" \t\r\n").startswith(_FORMULA_TRIGGER_START)
    if not starts_trigger:
        return value
    if (
        formula_guard == "non_numeric"
        and first not in ("\t", "\r", "\n")
        and _SIGNED_NUMBER_RE.match(value.lstrip(" "))
    ):
        return value
    return "'" + value


def sanitize_csv_cell(value: str, *, formula_guard: FormulaGuardMode = "none") -> str:
    """Neutralize spreadsheet formula triggers (CWE-1236) according to `formula_guard`.

    - `"none"`: preserve cell values verbatim (default for backwards compatibility).
    - `"non_numeric"`: prefix leading `=`, `+`, `-`, `@`, `\\t`, `\\r` with `'` unless
      the cell is a plain signed number such as `-42.50` or `+12%`.
    - `"strict"`: prefix any cell starting with a formula trigger (or leading whitespace
      followed by one) with `'`.
    """
    _validate_formula_guard(formula_guard)
    if formula_guard == "none" or not value:
        return value
    return _sanitize_csv_cell_unchecked(value, formula_guard)


def _safe_export_stem(stem_override: str | None, source_pdf: Path) -> str:
    """Return a filesystem-safe filename stem with no path separators or traversal."""
    if stem_override is not None and stem_override.strip():
        raw = stem_override
    elif source_pdf.is_dir():
        raw = source_pdf.name or source_pdf.resolve().name
    else:
        raw = source_pdf.stem
    # Strip any directory components and replace path-unsafe characters.
    leaf = Path(raw.replace("\\", "/")).name
    cleaned = _UNSAFE_STEM_CHARS_RE.sub("_", leaf).strip("._")
    if not cleaned or cleaned in (".", ".."):
        return "output"
    return cleaned


def _guarded_csv_rows(
    group: TableGroup,
    *,
    formula_guard: FormulaGuardMode = "none",
) -> list[list[str]]:
    _validate_formula_guard(formula_guard)
    rows = group.csv_rows()
    if formula_guard == "none":
        return rows
    return [[_sanitize_csv_cell_unchecked(cell, formula_guard) for cell in row] for row in rows]


def render_group_csv_text(
    group: TableGroup,
    *,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
) -> str:
    """Serialize a TableGroup to an RFC 4180 CSV string."""
    _validate_formula_guard(formula_guard)
    buf = io.StringIO()
    if utf8_bom:
        buf.write("\ufeff")
    writer = csv.writer(
        buf,
        delimiter=",",
        quotechar='"',
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\n",
    )
    writer.writerows(_guarded_csv_rows(group, formula_guard=formula_guard))
    return buf.getvalue()


def write_group_csv(
    group: TableGroup,
    path: Path,
    *,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
) -> Path:
    """Write a TableGroup to a UTF-8 CSV file with consistent LF line endings."""
    _validate_formula_guard(formula_guard)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if utf8_bom else "utf-8"
    with path.open("w", encoding=encoding, newline="") as fh:
        writer = csv.writer(
            fh,
            delimiter=",",
            quotechar='"',
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
        )
        writer.writerows(_guarded_csv_rows(group, formula_guard=formula_guard))
    return path


def build_manifest(
    result: ExtractionResult,
    csv_filenames: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Create a JSON-serializable extraction manifest."""
    name_map = csv_filenames or {}
    payload: dict[str, Any] = {
        "source_pdf": str(result.source_pdf),
        "backend": result.backend,
        "resolved_device": result.resolved_device,
        "execution_provider": result.execution_provider,
        "total_pages": result.total_pages,
        "processed_pages": result.processed_pages,
        "native_text_pages": result.native_text_pages,
        "ocr_pages": result.ocr_pages,
        "raw_table_count": len(result.raw_tables),
        "logical_table_count": len(result.groups),
        "tables": [
            group.to_dict(csv_filename=name_map.get(group.group_id)) for group in result.groups
        ],
        "warnings": list(result.warnings),
        "debug_images": [str(p) for p in result.debug_images],
    }
    if result.detected_ocr_lang is not None:
        payload["detected_ocr_lang"] = result.detected_ocr_lang
    return payload


def export_result(
    result: ExtractionResult,
    output_dir: Path,
    *,
    write_manifest: bool = True,
    utf8_bom: bool = False,
    formula_guard: FormulaGuardMode = "none",
    stem_override: str | None = None,
) -> dict[str, Any]:
    """Export all logical table groups in `result` to CSVs + optional manifest.json."""
    _validate_formula_guard(formula_guard)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_export_stem(stem_override, result.source_pdf)
    csv_files: list[Path] = []
    csv_name_map: dict[int, str] = {}

    for group in result.groups:
        filename = f"{stem}_{group.slug}.csv"
        dest = output_dir / filename
        write_group_csv(group, dest, utf8_bom=utf8_bom, formula_guard=formula_guard)
        csv_files.append(dest)
        csv_name_map[group.group_id] = filename

    manifest = build_manifest(result, csv_name_map)
    manifest_path: Path | None = None
    if write_manifest:
        manifest_path = output_dir / f"{stem}_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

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
    stem_override: str | None = None,
) -> bytes:
    """Create an in-memory ZIP archive containing all CSVs and optional manifest.json."""
    _validate_formula_guard(formula_guard)
    stem = _safe_export_stem(stem_override, result.source_pdf)
    csv_name_map: dict[int, str] = {}
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for group in result.groups:
            filename = f"{stem}_{group.slug}.csv"
            csv_name_map[group.group_id] = filename
            csv_text = render_group_csv_text(group, utf8_bom=utf8_bom, formula_guard=formula_guard)
            zf.writestr(filename, csv_text.encode("utf-8"))

        if include_manifest:
            manifest = build_manifest(result, csv_name_map)
            zf.writestr(
                f"{stem}_manifest.json",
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
    stem_override: str | None = None,
) -> Path:
    """Write a ZIP archive containing all CSVs and optional manifest.json to disk."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(
        export_result_zip_bytes(
            result,
            include_manifest=include_manifest,
            utf8_bom=utf8_bom,
            formula_guard=formula_guard,
            stem_override=stem_override,
        )
    )
    return zip_path
