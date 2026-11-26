"""Table extraction backend interface and RapidOCR OpenCV engine factory."""

from __future__ import annotations

from pdf_table_extractor.backends.base import TableExtractionBackend
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend

BACKEND_NAMES: tuple[str, ...] = ("opencv",)


def get_backend(name: str = "opencv") -> TableExtractionBackend:
    """Instantiate the table extraction backend by name."""
    key = name.lower().strip()
    if key == "opencv":
        return OpenCVBackend()
    available = ", ".join(BACKEND_NAMES)
    raise ValueError(f"Unknown backend {name!r}. Available backends: {available}")


__all__ = [
    "BACKEND_NAMES",
    "OpenCVBackend",
    "TableExtractionBackend",
    "get_backend",
]
