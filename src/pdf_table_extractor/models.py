"""Core data models and configuration for pdf-to-csv-table-extractor."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

PdfMode = Literal["render", "embedded"]
PageSourceMode = Literal["render", "embedded", "image"]
TextSourceMode = Literal["auto", "ocr", "native"]
MergeMode = Literal["schema", "none", "all"]
DeviceMode = Literal["auto", "cpu", "cuda", "rocm"]
ColumnType = Literal["empty", "numeric", "currency", "date", "text", "mixed"]
MatchReason = Literal["initial", "header_match", "continuation", "forced_all"]
FormulaGuardMode = Literal["none", "non_numeric", "strict"]
NumberFormatMode = Literal["none", "european"]
DebugImageFormat = Literal["png", "jpeg"]
LayoutMode = Literal["auto", "always"]
VALID_CSV_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")


@dataclass(frozen=True, slots=True)
class OcrToken:
    """Single text token (from RapidOCR or native PDF text layer) with pixel bounding box."""

    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Normalized bounding box in [0.0, 1.0] coordinates relative to page dimensions."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_pixels(self, image_width: int, image_height: int) -> tuple[int, int, int, int]:
        """Convert normalized coordinates back to integer pixel bounds."""
        return (
            max(0, min(image_width, round(self.x1 * image_width))),
            max(0, min(image_height, round(self.y1 * image_height))),
            max(0, min(image_width, round(self.x2 * image_width))),
            max(0, min(image_height, round(self.y2 * image_height))),
        )

    @classmethod
    def from_pixels(
        cls,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        image_width: int,
        image_height: int,
    ) -> BoundingBox:
        """Create a normalized bounding box from pixel coordinates."""
        w = max(1, image_width)
        h = max(1, image_height)
        return cls(
            x1=max(0.0, min(1.0, x1 / w)),
            y1=max(0.0, min(1.0, y1 / h)),
            x2=max(0.0, min(1.0, x2 / w)),
            y2=max(0.0, min(1.0, y2 / h)),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "x1": round(self.x1, 4),
            "y1": round(self.y1, 4),
            "x2": round(self.x2, 4),
            "y2": round(self.y2, 4),
        }


@dataclass(slots=True)
class PageImage:
    """Single raster image extracted or rendered from a PDF page."""

    page_number: int
    image_index: int
    image: Image.Image
    width: int
    height: int
    source_mode: PageSourceMode
    skew_angle: float = 0.0
    rotation_angle: int = 0
    native_tokens: tuple[OcrToken, ...] | None = None
    has_native_text: bool = False
    has_raster_scan: bool = False
    gray: np.ndarray[Any, Any] | None = None
    render_dpi: int | None = None
    ensure_full_rgb: Callable[[], Image.Image] | None = None


@dataclass(slots=True)
class ExtractedTable:
    """Raw table extracted from one page image by an extraction backend."""

    page_number: int
    table_index_on_page: int
    rows: list[list[str]]
    bbox: BoundingBox | None = None
    cell_bboxes: list[list[BoundingBox | None]] | None = None
    column_x_spans: list[tuple[float, float]] | None = None
    horizontal_merges: list[tuple[int, int, int]] | None = None
    backend: str = "opencv"
    confidence: float | None = None
    cell_confidences: list[list[float | None]] | None = None
    title: str | None = None
    image_index: int = 0
    detected_grid_rows: int | None = None
    detected_grid_cells: int | None = None
    ocr_populated_cells: int | None = None
    dropped_empty_rows: int = 0

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_columns(self) -> int:
        return max((len(row) for row in self.rows), default=0)

    @property
    def is_empty(self) -> bool:
        return not any(cell.strip() for row in self.rows for cell in row)


@dataclass(frozen=True, slots=True)
class TableSchema:
    """Detected schema signature of a logical table."""

    has_header: bool
    headers: tuple[str, ...]
    normalized_headers: tuple[str, ...]
    num_columns: int
    column_types: tuple[ColumnType, ...]
    column_x_spans: tuple[tuple[float, float], ...] | None = None
    title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "has_header": self.has_header,
            "headers": list(self.headers),
            "normalized_headers": list(self.normalized_headers),
            "num_columns": self.num_columns,
            "column_types": list(self.column_types),
        }
        if self.title is not None:
            data["title"] = self.title
        if self.column_x_spans is not None:
            data["column_x_spans"] = [
                [round(span[0], 4), round(span[1], 4)] for span in self.column_x_spans
            ]
        return data


@dataclass(frozen=True, slots=True)
class TableSourceRef:
    """Provenance record linking a logical group back to a detected table on a page."""

    page_number: int
    table_index_on_page: int
    bbox: BoundingBox | None
    row_count: int
    header_deduplicated: bool = False
    matched_as: MatchReason = "initial"
    image_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "image_index": self.image_index,
            "table_index_on_page": self.table_index_on_page,
            "bbox": self.bbox.to_dict() if self.bbox else None,
            "row_count": self.row_count,
            "header_deduplicated": self.header_deduplicated,
            "matched_as": self.matched_as,
        }


def _unique_column_names(headers: tuple[str, ...], num_columns: int) -> list[str]:
    """Build unique, non-empty column names suitable for dict keys and DataFrame columns."""
    raw = [
        headers[i].strip() if i < len(headers) and headers[i].strip() else f"col_{i + 1}"
        for i in range(num_columns)
    ]
    used: set[str] = set()
    unique: list[str] = []
    for name in raw:
        if name not in used:
            used.add(name)
            unique.append(name)
        else:
            suffix = 2
            candidate = f"{name}_{suffix}"
            while candidate in used:
                suffix += 1
                candidate = f"{name}_{suffix}"
            used.add(candidate)
            unique.append(candidate)
    return unique


@dataclass(slots=True)
class TableGroup:
    """Logical table formed by merging one or more schema-compatible extracted tables."""

    group_id: int
    slug: str
    schema: TableSchema
    rows: list[list[str]] = field(default_factory=list)
    sources: list[TableSourceRef] = field(default_factory=list)
    cell_confidences: list[list[float | None]] | None = None

    @property
    def headers(self) -> tuple[str, ...]:
        """Detected headers (or synthetic `col_1..col_N` names when headerless)."""
        return self.schema.headers

    @property
    def column_names(self) -> list[str]:
        """Unique non-empty column names safe for dict keys and DataFrames."""
        return _unique_column_names(self.schema.headers, self.schema.num_columns)

    @property
    def title(self) -> str | None:
        """Optional banner/table title extracted from the document."""
        return self.schema.title

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, str]]:
        return iter(self.to_records())

    def csv_rows(self) -> list[list[str]]:
        """All rows ready for CSV serialization, including detected header when present."""
        if self.schema.has_header:
            return [list(self.schema.headers), *(list(r) for r in self.rows)]
        return [list(r) for r in self.rows]

    def to_rows(self, *, include_header: bool = True) -> list[list[str]]:
        """Return rows as a 2D list of strings."""
        if include_header:
            return self.csv_rows()
        return [list(r) for r in self.rows]

    def to_records(self) -> list[dict[str, str]]:
        """Return rows as a list of `{column_name: value}` dicts (like `csv.DictReader`)."""
        cols = self.column_names
        records: list[dict[str, str]] = []
        for row in self.rows:
            padded = row + [""] * max(0, len(cols) - len(row))
            records.append(dict(zip(cols, padded[: len(cols)], strict=True)))
        return records

    def to_columns(self) -> dict[str, list[str]]:
        """Return a column-oriented `{column_name: [values...]}` dictionary."""
        cols = self.column_names
        data: dict[str, list[str]] = {c: [] for c in cols}
        for row in self.rows:
            for idx, col in enumerate(cols):
                data[col].append(row[idx] if idx < len(row) else "")
        return data

    def to_csv_string(
        self,
        *,
        utf8_bom: bool = False,
        formula_guard: FormulaGuardMode = "none",
        delimiter: str = ",",
        normalize_numbers: NumberFormatMode = "none",
    ) -> str:
        """Serialize this logical table group to an in-memory RFC 4180 CSV string."""
        from pdf_table_extractor.exporter import render_group_csv_text

        return render_group_csv_text(
            self,
            utf8_bom=utf8_bom,
            formula_guard=formula_guard,
            delimiter=delimiter,
            normalize_numbers=normalize_numbers,
        )

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize table records as a UTF-8 JSON array of objects."""
        return json.dumps(self.to_records(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        """Render this table as a GitHub-Flavored Markdown table string."""
        cols = list(self.schema.headers)
        if not cols:
            return ""

        def _esc(val: str) -> str:
            return (
                val.replace("|", "\\|").replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
            )

        lines: list[str] = []
        if self.schema.title:
            lines.append(f"### {self.schema.title}")
            lines.append("")
        lines.append("| " + " | ".join(_esc(c) for c in cols) + " |")
        lines.append("| " + " | ".join("---" for _ in cols) + " |")
        for row in self.rows:
            padded = row + [""] * max(0, len(cols) - len(row))
            lines.append("| " + " | ".join(_esc(v) for v in padded[: len(cols)]) + " |")
        return "\n".join(lines)

    def to_dataframe(self) -> Any:
        """Convert this table into a `pandas.DataFrame` (requires optional `pandas`)."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "Converting to a DataFrame requires `pandas`. Install it with: pip install pandas"
            ) from exc
        return pd.DataFrame(self.to_columns())

    def to_polars(self) -> Any:
        """Convert this table into a `polars.DataFrame` (requires optional `polars`)."""
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError(
                "Converting to a Polars DataFrame requires `polars`. "
                "Install it with: pip install polars"
            ) from exc
        return pl.DataFrame(self.to_columns())

    @property
    def page_numbers(self) -> list[int]:
        return sorted({src.page_number for src in self.sources})

    def to_csv(
        self,
        path: str | Path,
        *,
        utf8_bom: bool = False,
        formula_guard: FormulaGuardMode = "none",
        delimiter: str = ",",
        normalize_numbers: NumberFormatMode = "none",
    ) -> Path:
        """Write this logical table group to a CSV file."""
        from pdf_table_extractor.exporter import write_group_csv

        return write_group_csv(
            self,
            Path(path),
            utf8_bom=utf8_bom,
            formula_guard=formula_guard,
            delimiter=delimiter,
            normalize_numbers=normalize_numbers,
        )

    def to_dict(self, csv_filename: str | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "group_id": self.group_id,
            "slug": self.slug,
            "schema": self.schema.to_dict(),
            "data_row_count": len(self.rows),
            "total_csv_rows": len(self.rows) + (1 if self.schema.has_header else 0),
            "pages": self.page_numbers,
            "sources": [src.to_dict() for src in self.sources],
        }
        if self.cell_confidences is not None:
            flat_confs = [c for row in self.cell_confidences for c in row if c is not None]
            if flat_confs:
                data["mean_ocr_confidence"] = round(sum(flat_confs) / len(flat_confs), 4)
                data["low_confidence_cells"] = sum(1 for c in flat_confs if c < 0.75)
        if csv_filename is not None:
            data["csv_file"] = csv_filename
        return data


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    return value


def _require_finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


@dataclass(slots=True)
class ExtractionConfig:
    """Configuration options controlling the full PDF-to-CSV extraction pipeline."""

    backend: str = "opencv"
    pdf_mode: PdfMode = "render"
    fallback_render: bool = True
    text_source: TextSourceMode = "auto"
    dpi: int = 250
    pages: str | None = None
    auto_rotate: bool = True
    deskew: bool = True
    denoise: bool = False
    borderless_tables: bool = True
    implicit_rows: bool = True
    min_confidence: int = 40
    ocr_lang: str = "en"
    ocr_lang_hint: str | None = None
    lang_dir: Path | None = None
    merge: MergeMode = "schema"
    deduplicate_headers: bool = True
    header_similarity: float = 0.85
    min_column_similarity: float = 0.65
    continuation_x_iou: float = 0.65
    device: DeviceMode = "auto"
    gpu_id: int = 0
    strict_device: bool = False
    workers: int = 0
    utf8_bom: bool = False
    formula_guard: FormulaGuardMode = "none"
    csv_delimiter: str = ","
    normalize_numbers: NumberFormatMode = "none"
    strict_verification: bool = False
    max_pages: int | None = None
    max_page_pixels: int | None = 85_000_000
    max_total_pixels: int | None = None
    max_image_dimension: int | None = 3200
    debug_dir: Path | None = None
    max_debug_pages: int | None = None
    debug_image_format: DebugImageFormat = "png"
    debug_max_width: int | None = None
    layout: LayoutMode = "auto"
    layout_score_threshold: float = 0.45
    layout_model_path: Path | None = None
    ori_model_path: Path | None = None

    def __post_init__(self) -> None:
        if self.pdf_mode not in ("render", "embedded"):
            raise ValueError(
                f"Unsupported pdf_mode: {self.pdf_mode!r}. Expected 'render' or 'embedded'."
            )
        if self.text_source not in ("auto", "ocr", "native"):
            raise ValueError(
                f"Unsupported text_source: {self.text_source!r}. "
                "Expected 'auto', 'ocr', or 'native'."
            )
        if self.merge not in ("schema", "none", "all"):
            raise ValueError(
                f"Unsupported merge mode: {self.merge!r}. Expected 'schema', 'none', or 'all'."
            )
        if self.device not in ("auto", "cpu", "cuda", "rocm"):
            raise ValueError(
                f"Unsupported device: {self.device!r}. Expected 'auto', 'cpu', 'cuda', or 'rocm'."
            )
        dpi = _require_int(self.dpi, "dpi")
        if not (72 <= dpi <= 600):
            raise ValueError(f"dpi must be between 72 and 600, got {dpi}")
        min_confidence = _require_int(self.min_confidence, "min_confidence")
        if not (0 <= min_confidence <= 100):
            raise ValueError(f"min_confidence must be between 0 and 100, got {min_confidence}")
        header_similarity = _require_finite_real(self.header_similarity, "header_similarity")
        if not (0.0 <= header_similarity <= 1.0):
            raise ValueError(
                f"header_similarity must be between 0.0 and 1.0, got {header_similarity}"
            )
        min_column_similarity = _require_finite_real(
            self.min_column_similarity, "min_column_similarity"
        )
        if not (0.0 <= min_column_similarity <= 1.0):
            raise ValueError(
                f"min_column_similarity must be between 0.0 and 1.0, got {min_column_similarity}"
            )
        continuation_x_iou = _require_finite_real(self.continuation_x_iou, "continuation_x_iou")
        if not (0.0 <= continuation_x_iou <= 1.0):
            raise ValueError(
                f"continuation_x_iou must be between 0.0 and 1.0, got {continuation_x_iou}"
            )
        gpu_id = _require_int(self.gpu_id, "gpu_id")
        if gpu_id < 0:
            raise ValueError(f"gpu_id must be >= 0, got {gpu_id}")
        workers = _require_int(self.workers, "workers")
        if workers < 0:
            raise ValueError(f"workers must be >= 0 (0 = auto), got {workers}")
        if self.max_pages is not None:
            max_pages = _require_int(self.max_pages, "max_pages")
            if max_pages < 1:
                raise ValueError(f"max_pages must be >= 1 when set, got {max_pages}")
        if self.max_page_pixels is not None:
            max_page_pixels = _require_int(self.max_page_pixels, "max_page_pixels")
            if max_page_pixels < 1:
                raise ValueError(f"max_page_pixels must be >= 1 when set, got {max_page_pixels}")
        if self.max_total_pixels is not None:
            max_total_pixels = _require_int(self.max_total_pixels, "max_total_pixels")
            if max_total_pixels < 1:
                raise ValueError(f"max_total_pixels must be >= 1 when set, got {max_total_pixels}")
        if self.formula_guard not in ("none", "non_numeric", "strict"):
            raise ValueError(
                f"Unsupported formula_guard: {self.formula_guard!r}. "
                "Expected 'none', 'non_numeric', or 'strict'."
            )
        if self.csv_delimiter not in VALID_CSV_DELIMITERS:
            raise ValueError(
                f"Unsupported csv_delimiter: {self.csv_delimiter!r}. "
                f"Expected one of {VALID_CSV_DELIMITERS!r}."
            )
        if self.normalize_numbers not in ("none", "european"):
            raise ValueError(
                f"Unsupported normalize_numbers: {self.normalize_numbers!r}. "
                "Expected 'none' or 'european'."
            )
        if self.max_image_dimension is not None:
            max_img_dim = _require_int(self.max_image_dimension, "max_image_dimension")
            if max_img_dim < 256:
                raise ValueError(f"max_image_dimension must be >= 256 when set, got {max_img_dim}")
        if self.max_debug_pages is not None:
            max_debug_pages = _require_int(self.max_debug_pages, "max_debug_pages")
            if max_debug_pages < 1:
                raise ValueError(f"max_debug_pages must be >= 1 when set, got {max_debug_pages}")
        if self.debug_image_format not in ("png", "jpeg"):
            raise ValueError(
                f"Unsupported debug_image_format: {self.debug_image_format!r}. "
                "Expected 'png' or 'jpeg'."
            )
        if self.debug_max_width is not None:
            debug_max_width = _require_int(self.debug_max_width, "debug_max_width")
            if debug_max_width < 1:
                raise ValueError(f"debug_max_width must be >= 1 when set, got {debug_max_width}")
        if self.layout not in ("auto", "always"):
            raise ValueError(
                f"Unsupported layout mode: {self.layout!r}. Expected 'auto' or 'always'."
            )
        layout_score_threshold = _require_finite_real(
            self.layout_score_threshold, "layout_score_threshold"
        )
        if not (0.1 <= layout_score_threshold <= 0.95):
            raise ValueError(
                f"layout_score_threshold must be between 0.1 and 0.95, got {layout_score_threshold}"
            )
        self.layout_score_threshold = layout_score_threshold


@dataclass(slots=True)
class ExtractionResult:
    """Complete result returned by `extract_pdf_tables`."""

    source_pdf: Path
    backend: str
    resolved_device: Literal["cpu", "cuda", "rocm"]
    execution_provider: str
    total_pages: int
    processed_pages: list[int]
    raw_tables: list[ExtractedTable]
    groups: list[TableGroup]
    warnings: list[str] = field(default_factory=list)
    debug_images: list[Path] = field(default_factory=list)
    default_utf8_bom: bool = False
    default_formula_guard: FormulaGuardMode = "none"
    default_csv_delimiter: str = ","
    default_normalize_numbers: NumberFormatMode = "none"
    native_text_pages: int = 0
    ocr_pages: int = 0
    layout_pages: int = 0
    detected_ocr_lang: str | None = None
    ocr_lang_uncertain: bool = False
    rotated_pages: dict[int, int] = field(default_factory=dict)
    ocr_invoked_pages: int = 0
    ocr_token_count: int = 0
    zero_table_fallback_pages: int = 0
    borderless_prose_rejected: int = 0
    layout_label_counts: dict[str, int] = field(default_factory=dict)

    @property
    def source(self) -> Path:
        """Path label for the processed input (PDF file, image file, or image directory)."""
        return self.source_pdf

    @property
    def tables(self) -> list[TableGroup]:
        """Pythonic alias for `groups` (all extracted logical tables)."""
        return self.groups

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[TableGroup]:
        return iter(self.groups)

    @overload
    def __getitem__(self, key: int) -> TableGroup: ...

    @overload
    def __getitem__(self, key: slice) -> list[TableGroup]: ...

    @overload
    def __getitem__(self, key: str) -> TableGroup: ...

    def __getitem__(self, key: int | slice | str) -> TableGroup | list[TableGroup]:
        if isinstance(key, (int, slice)):
            return self.groups[key]
        if isinstance(key, str):
            for group in self.groups:
                if group.slug == key:
                    return group
            raise KeyError(f"No table group with slug {key!r}")
        raise TypeError(
            f"ExtractionResult indices must be int, slice, or str, not {type(key).__name__}"
        )

    def to_records(self) -> dict[str, list[dict[str, str]]]:
        """Return `{table_slug: list[dict[str, str]]}` for every logical table."""
        return {group.slug: group.to_records() for group in self.groups}

    def to_dict(self) -> dict[str, Any]:
        """Return a complete Python dict representation including metadata and table records."""
        from pdf_table_extractor.exporter import compute_result_quality

        quality, reconciliation = compute_result_quality(self)
        data: dict[str, Any] = {
            "source_pdf": str(self.source_pdf),
            "backend": self.backend,
            "resolved_device": self.resolved_device,
            "execution_provider": self.execution_provider,
            "total_pages": self.total_pages,
            "processed_pages": list(self.processed_pages),
            "native_text_pages": self.native_text_pages,
            "ocr_pages": self.ocr_pages,
            "layout_pages": self.layout_pages,
            "ocr_invoked_pages": self.ocr_invoked_pages,
            "ocr_token_count": self.ocr_token_count,
            "zero_table_fallback_pages": self.zero_table_fallback_pages,
            "borderless_prose_rejected": self.borderless_prose_rejected,
            "warnings": list(self.warnings),
            "reconciliation": reconciliation,
            "quality": quality,
            "tables": [
                {
                    **group.to_dict(),
                    "records": group.to_records(),
                }
                for group in self.groups
            ],
        }
        if self.layout_label_counts:
            data["layout_label_counts"] = dict(self.layout_label_counts)
        if self.detected_ocr_lang is not None:
            data["detected_ocr_lang"] = self.detected_ocr_lang
        if self.ocr_lang_uncertain:
            data["ocr_lang_uncertain"] = True
        if self.rotated_pages:
            data["rotated_pages"] = dict(self.rotated_pages)
        return data

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the complete extraction result (metadata + records) as JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_dataframes(self) -> dict[str, Any]:
        """Return `{table_slug: pandas.DataFrame}` for all logical tables (requires `pandas`)."""
        return {group.slug: group.to_dataframe() for group in self.groups}

    def to_polars(self) -> dict[str, Any]:
        """Return `{table_slug: polars.DataFrame}` for all logical tables (requires `polars`)."""
        return {group.slug: group.to_polars() for group in self.groups}

    def to_markdown(self) -> str:
        """Render all extracted tables as Markdown sections (useful for reports & LLM/RAG)."""
        sections: list[str] = []
        for group in self.groups:
            header = f"## {group.slug} (pages {', '.join(str(p) for p in group.page_numbers)})"
            sections.append(f"{header}\n\n{group.to_markdown()}")
        return "\n\n".join(sections)

    def export_csvs(
        self,
        output_dir: str | Path,
        *,
        write_manifest: bool = True,
        utf8_bom: bool | None = None,
        formula_guard: FormulaGuardMode | None = None,
        delimiter: str | None = None,
        normalize_numbers: NumberFormatMode | None = None,
        stem_override: str | None = None,
    ) -> dict[str, Any]:
        """Export all grouped tables to CSV files (and optional manifest.json)."""
        from pdf_table_extractor.exporter import export_result

        use_bom = self.default_utf8_bom if utf8_bom is None else utf8_bom
        use_guard = self.default_formula_guard if formula_guard is None else formula_guard
        use_delim = self.default_csv_delimiter if delimiter is None else delimiter
        use_norm = (
            self.default_normalize_numbers if normalize_numbers is None else normalize_numbers
        )
        return export_result(
            self,
            Path(output_dir),
            write_manifest=write_manifest,
            utf8_bom=use_bom,
            formula_guard=use_guard,
            delimiter=use_delim,
            normalize_numbers=use_norm,
            stem_override=stem_override,
        )

    def export_zip(
        self,
        zip_path: str | Path,
        *,
        include_manifest: bool = True,
        utf8_bom: bool | None = None,
        formula_guard: FormulaGuardMode | None = None,
        delimiter: str | None = None,
        normalize_numbers: NumberFormatMode | None = None,
        stem_override: str | None = None,
    ) -> Path:
        """Bundle all exported CSVs (and optional manifest.json) into a ZIP archive."""
        from pdf_table_extractor.exporter import export_result_zip

        use_bom = self.default_utf8_bom if utf8_bom is None else utf8_bom
        use_guard = self.default_formula_guard if formula_guard is None else formula_guard
        use_delim = self.default_csv_delimiter if delimiter is None else delimiter
        use_norm = (
            self.default_normalize_numbers if normalize_numbers is None else normalize_numbers
        )
        return export_result_zip(
            self,
            Path(zip_path),
            include_manifest=include_manifest,
            utf8_bom=use_bom,
            formula_guard=use_guard,
            delimiter=use_delim,
            normalize_numbers=use_norm,
            stem_override=stem_override,
        )


class VerificationError(RuntimeError):
    """Raised in `strict_verification=True` mode when OCR quality or geometry checks fail."""

    def __init__(self, message: str, *, result: ExtractionResult, warnings: list[str]) -> None:
        super().__init__(message)
        self.result = result
        self.warnings = list(warnings)
