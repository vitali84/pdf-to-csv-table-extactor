"""Base protocol and shared helpers for pluggable table extraction backends."""

from __future__ import annotations

from typing import Protocol

from pdf_table_extractor.hardware import ResolvedAccelerator
from pdf_table_extractor.models import BoundingBox, ExtractedTable, ExtractionConfig, PageImage


class TableExtractionBackend(Protocol):
    """Protocol implemented by all table extraction backends."""

    name: str

    def extract(
        self,
        page: PageImage,
        config: ExtractionConfig,
        accelerator: ResolvedAccelerator,
    ) -> list[ExtractedTable]:
        """Extract all detected tables from a single page image."""
        ...


def compute_column_x_spans(
    cell_bboxes: list[list[BoundingBox | None]],
) -> list[tuple[float, float]] | None:
    """Compute normalized horizontal [x1, x2] bounds per column from cell bounding boxes."""
    if not cell_bboxes:
        return None
    num_cols = max((len(row) for row in cell_bboxes), default=0)
    if num_cols == 0:
        return None

    spans: list[tuple[float, float]] = []
    for col_idx in range(num_cols):
        x1s: list[float] = []
        x2s: list[float] = []
        for row in cell_bboxes:
            if col_idx < len(row):
                box = row[col_idx]
                if box is not None and box.width > 0:
                    x1s.append(box.x1)
                    x2s.append(box.x2)
        if not x1s:
            return None
        spans.append((min(x1s), max(x2s)))
    return spans
