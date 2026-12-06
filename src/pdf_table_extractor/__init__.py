"""Modern PDF & image table extraction library with schema-matched multi-table grouping."""

from __future__ import annotations

from importlib import metadata as _importlib_metadata

from pdf_table_extractor.backends import BACKEND_NAMES, TableExtractionBackend, get_backend
from pdf_table_extractor.hardware import (
    HardwareReport,
    ResolvedAccelerator,
    gpu_install_hints,
    probe_hardware,
    resolve_accelerator,
)
from pdf_table_extractor.languages import (
    LANGUAGE_ENTRY_POINT_GROUP,
    LanguagePack,
    LanguageSpec,
    LanguageStatus,
    add_custom_language,
    get_languages_dir,
    install_language,
    install_language_pack_from_path,
    is_auto_language,
    list_languages,
    parse_language_spec,
    register_language,
    remove_language,
    unregister_language,
)
from pdf_table_extractor.models import (
    BoundingBox,
    ExtractedTable,
    ExtractionConfig,
    ExtractionResult,
    PageImage,
    TableGroup,
    TableSchema,
    TableSourceRef,
)
from pdf_table_extractor.pdf_loader import (
    SUPPORTED_IMAGE_EXTENSIONS,
    InputSource,
    OpenedInputPages,
    inspect_pdf_preflight,
    is_pdf_page_pure_digital,
    load_input_pages,
    load_pdf_pages,
    open_input_pages,
)
from pdf_table_extractor.pipeline import extract_pdf_tables, extract_tables

try:
    __version__ = _importlib_metadata.version("pdf-to-csv-table-extractor")
except _importlib_metadata.PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = [
    "BACKEND_NAMES",
    "LANGUAGE_ENTRY_POINT_GROUP",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "BoundingBox",
    "ExtractedTable",
    "ExtractionConfig",
    "ExtractionResult",
    "HardwareReport",
    "InputSource",
    "LanguagePack",
    "LanguageSpec",
    "LanguageStatus",
    "OpenedInputPages",
    "PageImage",
    "ResolvedAccelerator",
    "TableExtractionBackend",
    "TableGroup",
    "TableSchema",
    "TableSourceRef",
    "__version__",
    "add_custom_language",
    "extract_pdf_tables",
    "extract_tables",
    "get_backend",
    "get_languages_dir",
    "gpu_install_hints",
    "inspect_pdf_preflight",
    "install_language",
    "install_language_pack_from_path",
    "is_auto_language",
    "is_pdf_page_pure_digital",
    "list_languages",
    "load_input_pages",
    "load_pdf_pages",
    "open_input_pages",
    "parse_language_spec",
    "probe_hardware",
    "register_language",
    "remove_language",
    "resolve_accelerator",
    "unregister_language",
]
