"""Command-line interface for pdf-to-csv-table-extractor."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Protocol, cast

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from pdf_table_extractor import __version__
from pdf_table_extractor.backends import get_backend
from pdf_table_extractor.exporter import _append_stem_suffix, _safe_export_stem
from pdf_table_extractor.hardware import (
    CPU_EP,
    CUDA_EP,
    MIGRAPHX_EP,
    ROCM_EP,
    gpu_install_hints,
    probe_hardware,
    resolve_accelerator,
)
from pdf_table_extractor.languages import (
    add_custom_language,
    get_languages_dir,
    install_language,
    list_languages,
    remove_language,
)
from pdf_table_extractor.layout import (
    LayoutModelStatus,
    LayoutVariant,
    get_layout_dir,
    get_layout_status,
    install_layout_models,
    remove_layout_models,
    resolve_layout_model_key,
)
from pdf_table_extractor.models import (
    VALID_CSV_DELIMITERS,
    DeviceMode,
    ExtractionConfig,
    FormulaGuardMode,
    LayoutMode,
    MergeMode,
    NumberFormatMode,
    PdfMode,
    TextSourceMode,
    VerificationError,
)
from pdf_table_extractor.pdf_loader import InputSource, _file_is_pdf
from pdf_table_extractor.pipeline import extract_tables

_CLI_DELIMITER_ALIASES: dict[str, str] = {
    ",": ",",
    "comma": ",",
    ";": ";",
    "semicolon": ";",
    "\t": "\t",
    "\\t": "\t",
    "tab": "\t",
    "|": "|",
    "pipe": "|",
}


def _validate_finite_unit_float(value: float) -> float:
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise typer.BadParameter("Must be a finite number between 0.0 and 1.0.")
    return value


def _parse_cli_delimiter(raw: str) -> str:
    key = raw if raw in _CLI_DELIMITER_ALIASES else raw.strip().lower()
    resolved = _CLI_DELIMITER_ALIASES.get(key)
    if resolved is None or resolved not in VALID_CSV_DELIMITERS:
        err_console.print(
            f"[bold red]Invalid --delimiter value {rich_escape(repr(raw))}.[/] "
            "Expected one of: ',', ';', 'tab' ('\\t'), '|'."
        )
        raise typer.Exit(code=2)
    return resolved


app = typer.Typer(
    name="pdf2csv-tables",
    help="Extract tables from PDFs or images into schema-matched CSV files.",
    no_args_is_help=True,
)
languages_app = typer.Typer(
    help="List, install, add custom ONNX packs, or remove RapidOCR languages.",
    invoke_without_command=True,
)
app.add_typer(languages_app, name="languages")
layout_app = typer.Typer(
    help="Inspect, install, or remove visual layout & orientation ONNX models.",
    invoke_without_command=True,
)
app.add_typer(layout_app, name="layout")
console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"pdf-to-csv-table-extractor {__version__}")
        raise typer.Exit()


@app.callback()
def _root_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = False,
) -> None:
    _ = version


def _group_cli_inputs(
    inputs: list[Path],
    *,
    separate_images: bool,
) -> list[tuple[str, InputSource]]:
    """Group CLI path arguments into document jobs.

    - Each PDF file is processed as one document.
    - Each directory of images is processed as one multi-page document.
    - Multiple loose image file arguments are grouped into one multi-page document
      by default (so tables spanning pages merge across images), unless `--separate-images`
      is enabled.
    """
    jobs: list[tuple[str, InputSource]] = []
    image_batch: list[Path] = []

    def _flush_images() -> None:
        if not image_batch:
            return
        if len(image_batch) == 1:
            jobs.append((image_batch[0].name, image_batch[0]))
        else:
            label = f"{image_batch[0].stem} (+{len(image_batch) - 1} images)"
            jobs.append((label, list(image_batch)))
        image_batch.clear()

    for path in inputs:
        if path.is_dir():
            _flush_images()
            resolved_name = path.name or path.resolve().name
            jobs.append((f"{resolved_name}/", path))
        elif _file_is_pdf(path) or separate_images:
            _flush_images()
            jobs.append((path.name, path))
        else:
            image_batch.append(path)

    _flush_images()
    return jobs


def _job_base_stem(job_source: InputSource) -> str:
    if isinstance(job_source, Path):
        if job_source.is_dir():
            resolved = job_source.resolve() if not job_source.name else job_source
            return resolved.name or "output"
        return job_source.stem or "output"
    if isinstance(job_source, list) and job_source and isinstance(job_source[0], Path):
        return job_source[0].stem or "output"
    return "output"


@app.command("extract")
def extract_command(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=True,
            readable=True,
            help="One or more PDF files, image files (.png/.jpg/.tif/...), or folders of images.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("-o", "--output-dir", help="Directory to write CSV files and manifest."),
    ] = Path("output"),
    pdf_mode: Annotated[
        PdfMode,
        typer.Option("--pdf-mode", help="For PDFs: 'render' (default) or 'embedded'."),
    ] = "render",
    fallback_render: Annotated[
        bool,
        typer.Option(
            "--fallback-render/--no-fallback-render",
            help="Fall back to page rendering if --pdf-mode=embedded finds no raster scan.",
        ),
    ] = True,
    text_source: Annotated[
        TextSourceMode,
        typer.Option(
            "--text-source",
            help=(
                "Text extraction strategy: 'auto' (native PDF text layer when available, "
                "RapidOCR fallback for scans/images), 'ocr' (always RapidOCR), or 'native'."
            ),
        ),
    ] = "auto",
    layout: Annotated[
        LayoutMode,
        typer.Option(
            "--layout",
            envvar="PDF2CSV_LAYOUT",
            help=(
                "Visual page-element layout & orientation detection mode: "
                "'auto' (default: skipped on pure-digital bordered PDF pages, "
                "active on scans/images/borderless) or 'always' (run on all pages)."
            ),
        ),
    ] = "auto",
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            "-j",
            min=0,
            envvar="PDF2CSV_WORKERS",
            help=(
                "Parallel CPU page workers for multi-page documents "
                "(0 = auto-scale by CPU cores, 1 = sequential)."
            ),
        ),
    ] = 0,
    dpi: Annotated[
        int,
        typer.Option("--dpi", min=72, max=600, help="Rendering resolution when --pdf-mode=render."),
    ] = 250,
    pages: Annotated[
        str | None,
        typer.Option("--pages", help="1-indexed page/image ranges, e.g. '1-3,5,8-10'."),
    ] = None,
    separate_images: Annotated[
        bool,
        typer.Option(
            "--separate-images",
            help=(
                "Treat multiple image file arguments as separate documents "
                "instead of pages of one document."
            ),
        ),
    ] = False,
    merge: Annotated[
        MergeMode,
        typer.Option(
            "--merge",
            "-m",
            help="Table grouping strategy: 'schema' (default), 'none', or 'all'.",
        ),
    ] = "schema",
    deduplicate_headers: Annotated[
        bool,
        typer.Option(
            "--deduplicate-headers/--keep-repeated-headers",
            help=(
                "Remove repeated header rows when merging multi-page tables "
                "(default: deduplicate; headerless continuations keep all rows)."
            ),
        ),
    ] = True,
    header_similarity: Annotated[
        float,
        typer.Option(
            "--header-similarity",
            min=0.0,
            max=1.0,
            callback=_validate_finite_unit_float,
            help="Minimum mean fuzzy similarity (0-1) to merge tables by header names.",
        ),
    ] = 0.85,
    device: Annotated[
        DeviceMode,
        typer.Option(
            "--device",
            "-d",
            help="Hardware accelerator: 'auto', 'cpu', 'cuda' (NVIDIA), or 'rocm' (AMD).",
        ),
    ] = "auto",
    gpu_id: Annotated[
        int,
        typer.Option("--gpu-id", min=0, help="GPU device index when using CUDA or ROCm."),
    ] = 0,
    strict_device: Annotated[
        bool,
        typer.Option(
            "--strict-device",
            help="Fail instead of falling back to CPU if the requested GPU is unavailable.",
        ),
    ] = False,
    borderless: Annotated[
        bool,
        typer.Option(
            "--borderless/--no-borderless",
            help="Enable borderless whitespace-aligned table detection.",
        ),
    ] = True,
    implicit_rows: Annotated[
        bool,
        typer.Option(
            "--implicit-rows/--no-implicit-rows",
            help="Split tall unruled data bands inside bordered tables into individual rows.",
        ),
    ] = True,
    min_confidence: Annotated[
        int,
        typer.Option(
            "--min-confidence",
            min=0,
            max=100,
            help="Minimum OCR token confidence percentage (0-100, default 40).",
        ),
    ] = 40,
    auto_rotate: Annotated[
        bool,
        typer.Option(
            "--auto-rotate/--no-auto-rotate",
            help="Automatically detect and correct 90°/180°/270° rotated scans before OCR.",
        ),
    ] = True,
    deskew: Annotated[
        bool,
        typer.Option(
            "--deskew/--no-deskew",
            help="Automatically straighten slightly tilted scans before extraction.",
        ),
    ] = True,
    denoise: Annotated[
        bool,
        typer.Option("--denoise/--no-denoise", help="Apply mild edge-preserving denoising."),
    ] = False,
    max_image_dim: Annotated[
        int,
        typer.Option(
            "--max-image-dim",
            min=0,
            help=(
                "Downscale oversized raw raster images to this longest-side pixel cap "
                "(default 3200; 0 disables downscaling)."
            ),
        ),
    ] = 3200,
    lang: Annotated[
        str,
        typer.Option(
            "--lang",
            "-l",
            envvar="PDF2CSV_LANG",
            help=(
                "OCR language code ('auto' to auto-detect installed scripts, 'en', 'de', 'ru', "
                "'ja', 'ar', 'he', 'ko', 'hi', 'th', 'el', or a custom installed pack). "
                "Set PDF2CSV_LANG or run `pdf2csv-tables languages` to manage languages."
            ),
        ),
    ] = "en",
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing user-installed language packs and downloaded models.",
        ),
    ] = None,
    debug_dir: Annotated[
        Path | None,
        typer.Option(
            "--debug-dir",
            help="Save headless annotated PNG overlays showing detected tables & groups.",
        ),
    ] = None,
    zip_bundle: Annotated[
        bool,
        typer.Option(
            "--zip", help="Also write a ZIP archive per input containing CSVs & manifest."
        ),
    ] = False,
    utf8_bom: Annotated[
        bool,
        typer.Option("--utf8-bom", help="Include UTF-8 BOM in CSV files for Excel compatibility."),
    ] = False,
    delimiter: Annotated[
        str,
        typer.Option(
            "--delimiter",
            help="CSV field delimiter: ',' (default), ';', 'tab' ('\\t'), or '|'.",
        ),
    ] = ",",
    normalize_numbers: Annotated[
        NumberFormatMode,
        typer.Option(
            "--normalize-numbers",
            help=(
                "Optional numeric formatting: 'none' (default, keep verbatim) or 'european' "
                "(convert 1.234,56 / -45,00 / 12.500,00 € to dot-decimal 1234.56)."
            ),
        ),
    ] = "none",
    formula_guard: Annotated[
        FormulaGuardMode,
        typer.Option(
            "--sanitize-formulas",
            help=(
                "Spreadsheet formula injection protection (CWE-1236): "
                "'none' (default), 'non_numeric' (preserves signed numbers), or 'strict'."
            ),
        ),
    ] = "none",
    manifest: Annotated[
        bool,
        typer.Option("--manifest/--no-manifest", help="Write <stem>_manifest.json alongside CSVs."),
    ] = True,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help=(
                "Fail loudly (exit code 3) if OCR quality or geometry verification gates fire "
                "(dropped grid rows, low cell fill ratio, low-confidence cells, or 0 tables)."
            ),
        ),
    ] = False,
) -> None:
    """Extract tables from PDFs, images, or folders of images into schema-matched CSVs."""
    resolved_delimiter = _parse_cli_delimiter(delimiter)
    resolved_max_img_dim: int | None = None if max_image_dim == 0 else max_image_dim
    if resolved_max_img_dim is not None and resolved_max_img_dim < 256:
        err_console.print(
            f"[bold red]Invalid --max-image-dim value {max_image_dim}.[/] "
            "Must be 0 (disabled) or >= 256."
        )
        raise typer.Exit(code=2)
    jobs = _group_cli_inputs(inputs, separate_images=separate_images)
    # Reuse one backend instance across batch jobs so RapidOCR initializes only once.
    try:
        shared_backend = get_backend("opencv")
    except Exception as exc:
        err_console.print(f"[bold red]Failed to initialize backend:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    used_stems: set[str] = set()
    for job_label, job_source in jobs:
        base_stem = _safe_export_stem(_job_base_stem(job_source), Path("tables"))
        export_stem = base_stem
        suffix = 2
        while export_stem.casefold() in used_stems:
            export_stem = _append_stem_suffix(base_stem, suffix)
            suffix += 1
        used_stems.add(export_stem.casefold())

        try:
            cfg = ExtractionConfig(
                backend="opencv",
                pdf_mode=pdf_mode,
                fallback_render=fallback_render,
                text_source=text_source,
                layout=layout,
                dpi=dpi,
                pages=pages,
                auto_rotate=auto_rotate,
                deskew=deskew,
                denoise=denoise,
                borderless_tables=borderless,
                implicit_rows=implicit_rows,
                min_confidence=min_confidence,
                ocr_lang=lang,
                lang_dir=lang_dir,
                merge=merge,
                deduplicate_headers=deduplicate_headers,
                header_similarity=header_similarity,
                device=device,
                gpu_id=gpu_id,
                strict_device=strict_device,
                workers=workers,
                utf8_bom=utf8_bom,
                formula_guard=formula_guard,
                csv_delimiter=resolved_delimiter,
                normalize_numbers=normalize_numbers,
                strict_verification=strict,
                max_image_dimension=resolved_max_img_dim,
                debug_dir=debug_dir,
            )
        except ValueError as exc:
            err_console.print(f"[bold red]Invalid configuration:[/] {rich_escape(str(exc))}")
            raise typer.Exit(code=2) from exc

        extract_error: Exception | None = None
        result = None
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task(f"Processing {rich_escape(job_label)}", total=1)

            def _progress_cb(
                current: int,
                total: int,
                label: str,
                _tid: TaskID = task_id,
                _name: str = job_label,
            ) -> None:
                progress.update(
                    _tid,
                    total=total,
                    completed=current,
                    description=f"{rich_escape(_name)}: {rich_escape(label)}",
                )

            try:
                result = extract_tables(
                    job_source,
                    cfg,
                    backend=shared_backend,
                    on_progress=_progress_cb,
                    debug_stem_override=export_stem,
                )
            except Exception as exc:
                extract_error = exc

        if isinstance(extract_error, VerificationError):
            err_console.print(
                f"[bold red]Verification failed for {rich_escape(job_label)}:[/] "
                f"{rich_escape(str(extract_error))}"
            )
            raise typer.Exit(code=3) from extract_error
        if extract_error is not None or result is None:
            err_console.print(
                f"[bold red]Error processing {rich_escape(job_label)}:[/] "
                f"{rich_escape(str(extract_error))}"
            )
            raise typer.Exit(code=1) from extract_error

        try:
            exported = result.export_csvs(
                output_dir,
                write_manifest=manifest,
                utf8_bom=utf8_bom,
                formula_guard=formula_guard,
                delimiter=resolved_delimiter,
                normalize_numbers=normalize_numbers,
                stem_override=export_stem,
            )
            if zip_bundle:
                zip_path = output_dir / f"{export_stem}_tables.zip"
                result.export_zip(
                    zip_path,
                    include_manifest=manifest,
                    utf8_bom=utf8_bom,
                    formula_guard=formula_guard,
                    delimiter=resolved_delimiter,
                    normalize_numbers=normalize_numbers,
                    stem_override=export_stem,
                )
                console.print(f"[green]ZIP bundle:[/] {rich_escape(str(zip_path))}")
        except Exception as exc:
            err_console.print(
                f"[bold red]Error exporting {rich_escape(job_label)}:[/] {rich_escape(str(exc))}"
            )
            raise typer.Exit(code=1) from exc

        for warning in result.warnings:
            console.print(f"[yellow]Warning:[/] {rich_escape(warning)}")

        lang_tag = f" | lang={result.detected_ocr_lang}" if result.detected_ocr_lang else ""
        badge = (
            f"[{result.backend} | {result.resolved_device} | {result.execution_provider}{lang_tag}]"
        )
        summary = Table(
            title=(
                f"{rich_escape(job_label)} — {len(result.groups)} logical table(s) "
                f"from {len(result.raw_tables)} raw detection(s) {rich_escape(badge)}"
            ),
            show_lines=False,
        )
        summary.add_column("Group", style="cyan", no_wrap=True)
        summary.add_column("CSV File", style="green")
        summary.add_column("Columns / Schema")
        summary.add_column("Rows", justify="right")
        summary.add_column("Pages", justify="right")

        for group, csv_path in zip(result.groups, exported["csv_files"], strict=False):
            cols_desc = (
                ", ".join(group.schema.headers)
                if group.schema.has_header
                else f"({group.schema.num_columns} headerless cols)"
            )
            pages_str = ",".join(str(p) for p in group.page_numbers)
            summary.add_row(
                f"G{group.group_id}",
                rich_escape(str(csv_path)),
                rich_escape(cols_desc),
                str(len(group.rows)),
                pages_str,
            )

        if result.groups:
            console.print(summary)
        else:
            console.print(f"[yellow]No tables detected in {rich_escape(job_label)}.[/]")

        if exported["manifest_path"]:
            console.print(f"[dim]Manifest:[/] {rich_escape(str(exported['manifest_path']))}")
        if result.debug_images:
            console.print(
                f"[dim]Debug overlays ({len(result.debug_images)}):[/] "
                f"{rich_escape(str(debug_dir))}"
            )


@app.command("doctor")
def doctor_command() -> None:
    """Inspect OpenCV/RapidOCR runtime, language packs, ONNX providers, and GPU readiness."""
    hw = probe_hardware()
    acc = resolve_accelerator("auto", report=hw)
    lang_statuses = list_languages()
    installed_langs = [st.code for st in lang_statuses if st.installed]
    layout_statuses = get_layout_status()
    installed_layout = [st.key for st in layout_statuses if st.installed]

    info = Table(title="Environment & Accelerator Diagnostics", show_header=False)
    info.add_column("Item", style="bold cyan", no_wrap=True)
    info.add_column("Status")

    info.add_row("Package Version", rich_escape(__version__))
    info.add_row("Python", rich_escape(hw.python_version))
    info.add_row("Platform", rich_escape(hw.platform))
    info.add_row("Recommended --device", f"[bold green]{rich_escape(hw.recommended_device)}[/]")
    info.add_row("Detected GPU Vendor", rich_escape(hw.gpu_vendor))
    if hw.gpu_names:
        gpu_summary = ", ".join(hw.gpu_names)
    elif CUDA_EP in hw.onnxruntime_providers:
        gpu_summary = "NVIDIA CUDA detected via ONNX Runtime"
    elif MIGRAPHX_EP in hw.onnxruntime_providers or ROCM_EP in hw.onnxruntime_providers:
        gpu_summary = "AMD ROCm detected via ONNX Runtime"
    else:
        gpu_summary = "None detected"
    info.add_row("Detected GPUs", rich_escape(gpu_summary))
    info.add_row(
        "ONNX Runtime",
        rich_escape(f"{hw.onnxruntime_version} — providers: {', '.join(hw.onnxruntime_providers)}")
        if hw.onnxruntime_installed
        else "[red]Not installed[/]",
    )
    if hw.torch_installed:
        torch_detail = (
            f"{hw.torch_version} | cuda_available={hw.torch_cuda_available} "
            f"| cuda={hw.torch_cuda_version} | rocm/hip={hw.torch_hip_version}"
        )
    else:
        torch_detail = "Not installed (only optional for PyTorch ROCm/CUDA RapidOCR engine)"
    info.add_row("PyTorch", rich_escape(torch_detail))

    engine_str = ", ".join(
        f"[green]{rich_escape(k)}[/]" if ok else f"[red]{rich_escape(k)} (missing)[/]"
        for k, ok in hw.available_backends.items()
    )
    info.add_row("OCR Engine", engine_str)
    info.add_row(
        "Languages Directory",
        f"{rich_escape(str(get_languages_dir()))} "
        f"({len(installed_langs)} model(s) cached/installed)",
    )
    info.add_row(
        "Layout Directory",
        f"{rich_escape(str(get_layout_dir()))} "
        f"({len(installed_layout)}/{len(layout_statuses)} model(s) cached/installed)",
    )
    active_layout_key = resolve_layout_model_key(acc)
    info.add_row(
        "Layout ONNX Provider",
        rich_escape(f"layout={acc.onnx_primary_provider} ({active_layout_key}), ori={CPU_EP}"),
    )
    console.print(info)
    console.print(
        _build_layout_table(
            layout_statuses,
            title="Layout Models",
            active_provider=acc.onnx_primary_provider,
        )
    )

    if hw.recommended_device == "cpu":
        hints = gpu_install_hints()
        console.print(
            Panel(
                Text(f"{hints['cuda']}\n\n{hints['rocm']}"),
                title="How to Enable GPU Acceleration (NVIDIA CUDA / AMD ROCm)",
                border_style="blue",
            )
        )


_LAYOUT_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "ori": "doc_ori",
    "layout": "egret_medium [CPU INT8]",
    "layout_fp32": "egret_medium [GPU FP32]",
}


def _build_layout_table(
    statuses: list[LayoutModelStatus],
    *,
    title: str,
    active_provider: str | None = None,
) -> Table:
    tbl = Table(title=title)
    tbl.add_column("Model", style="bold cyan", no_wrap=True)
    tbl.add_column("Filename", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("SHA-256", no_wrap=True)
    if active_provider is not None:
        tbl.add_column("ONNX Provider", no_wrap=True)
    tbl.add_column("Path", style="dim", overflow="fold")

    for st in statuses:
        display_name = _LAYOUT_MODEL_DISPLAY_NAMES.get(st.key, st.key)
        size_mb = f" ({st.size_bytes / 1_000_000:.1f} MB)" if st.size_bytes is not None else ""
        if st.override_active:
            status_str = (
                f"[cyan]override{size_mb}[/]" if st.installed else "[red]override missing[/]"
            )
        elif st.installed:
            status_str = f"[green]installed{size_mb}[/]"
        else:
            status_str = "[dim]on-demand[/]"

        if st.override_active:
            sha_str = "[dim]override[/]"
        elif st.sha256_ok is True:
            sha_str = "[green]ok[/]"
        elif st.sha256_ok is False:
            sha_str = "[red]mismatch[/]"
        else:
            sha_str = "[dim]-[/]"

        row: list[str] = [
            rich_escape(f"{display_name} ({st.key})"),
            rich_escape(st.filename),
            status_str,
            sha_str,
        ]
        if active_provider is not None:
            if st.key == "ori":
                provider = CPU_EP
            elif st.key == "layout_fp32":
                provider = active_provider if active_provider != CPU_EP else "GPU EP (CUDA/ROCm)"
            else:
                provider = CPU_EP
            row.append(rich_escape(provider))
        row.append(rich_escape(str(st.path)))
        tbl.add_row(*row)

    return tbl


def _render_layout_table(lang_dir: Path | None = None) -> None:
    statuses = get_layout_status(lang_dir=lang_dir)
    console.print(
        _build_layout_table(
            statuses,
            title="Visual Layout & Orientation ONNX Models (--layout / PDF2CSV_LAYOUT)",
        )
    )
    console.print(
        f"[dim]Layout model directory (PDF2CSV_LANG_DIR): "
        f"{rich_escape(str(get_layout_dir(lang_dir)))}[/]"
    )
    console.print(
        "[dim]Manage layout models: `pdf2csv-tables layout status`, "
        "`pdf2csv-tables layout install`, `pdf2csv-tables layout remove`.[/]"
    )


class _ParamSourceContext(Protocol):
    def get_parameter_source(self, name: str) -> Any: ...


def _is_cli_parameter_source(ctx: _ParamSourceContext | None, param_name: str) -> bool:
    if ctx is None:
        return False
    source = ctx.get_parameter_source(param_name)
    return source is not None and getattr(source, "name", None) == "COMMANDLINE"


def _resolve_ctx_lang_dir(ctx: typer.Context, lang_dir: Path | None) -> Path | None:
    """Resolve `--lang-dir` with precedence: subcommand CLI > parent CLI > env var."""
    if lang_dir is not None and _is_cli_parameter_source(ctx, "lang_dir"):
        return lang_dir
    if isinstance(ctx.obj, dict):
        inherited = ctx.obj.get("lang_dir")
        if isinstance(inherited, Path) and _is_cli_parameter_source(ctx.parent, "lang_dir"):
            return inherited
        if lang_dir is not None:
            return lang_dir
        if isinstance(inherited, Path):
            return inherited
    return lang_dir


@layout_app.callback()
def layout_callback(
    ctx: typer.Context,
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing user-installed language packs and downloaded models.",
        ),
    ] = None,
) -> None:
    """Inspect visual layout & orientation ONNX model status (or invoke a subcommand)."""
    ctx.ensure_object(dict)
    ctx.obj["lang_dir"] = lang_dir
    if ctx.invoked_subcommand is None:
        _render_layout_table(lang_dir=lang_dir)


@layout_app.command("status")
def layout_status_command(
    ctx: typer.Context,
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing user-installed language packs and downloaded models.",
        ),
    ] = None,
) -> None:
    """Show cache, size, path, and SHA-256 verification status for layout ONNX models."""
    _render_layout_table(lang_dir=_resolve_ctx_lang_dir(ctx, lang_dir))


@layout_app.command("install")
def layout_install_command(
    ctx: typer.Context,
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Destination directory for downloaded layout ONNX models.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Re-download and re-verify cached layout ONNX models.",
        ),
    ] = False,
    variant: Annotated[
        str,
        typer.Option(
            "--variant",
            help=(
                "Layout model variant to install: auto (CPU INT8, plus GPU FP32 if a GPU ONNX "
                "provider is installed), cpu (INT8), gpu (FP32), or all."
            ),
        ),
    ] = "auto",
) -> None:
    """Download and SHA-256 verify base visual layout & orientation ONNX models."""
    normalized_variant = variant.strip().lower()
    if normalized_variant not in ("auto", "cpu", "gpu", "all"):
        err_console.print(
            f"[bold red]Invalid --variant:[/] {rich_escape(variant)} "
            "(expected: auto, cpu, gpu, or all)."
        )
        raise typer.Exit(code=2)
    eff_variant: LayoutVariant = cast(LayoutVariant, normalized_variant)
    eff_lang_dir = _resolve_ctx_lang_dir(ctx, lang_dir)
    dest_dir = get_layout_dir(eff_lang_dir)
    try:
        paths = install_layout_models(lang_dir=eff_lang_dir, force=force, variant=eff_variant)
    except Exception as exc:
        err_console.print(f"[bold red]Failed to install layout models:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Installed[/] {len(paths)} layout model(s) -> {rich_escape(str(dest_dir))}"
    )
    for model_path in paths:
        console.print(f"  [dim]-[/] {rich_escape(str(model_path))}")


@layout_app.command("remove")
def layout_remove_command(
    ctx: typer.Context,
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing cached layout ONNX models.",
        ),
    ] = None,
) -> None:
    """Remove cached visual layout & orientation ONNX models."""
    eff_lang_dir = _resolve_ctx_lang_dir(ctx, lang_dir)
    dest_dir = get_layout_dir(eff_lang_dir)
    try:
        removed = remove_layout_models(lang_dir=eff_lang_dir)
    except Exception as exc:
        err_console.print(f"[bold red]Failed to remove layout models:[/] {rich_escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    if removed:
        console.print(f"[green]Removed cached layout models from[/] {rich_escape(str(dest_dir))}.")
    else:
        console.print(f"[yellow]No cached layout models found in[/] {rich_escape(str(dest_dir))}.")


def _render_languages_table(lang_dir: Path | None = None) -> None:
    statuses = list_languages(lang_dir=lang_dir)
    tbl = Table(title="RapidOCR Language Packs (--lang / PDF2CSV_LANG)")
    tbl.add_column("Code", style="bold cyan", no_wrap=True)
    tbl.add_column("Name")
    tbl.add_column("Source", style="dim", no_wrap=True)
    tbl.add_column("RapidOCR Model", style="green", overflow="fold")
    tbl.add_column("Status", no_wrap=True)

    for st in statuses:
        alias_suffix = f" ({', '.join(st.aliases[:3])})" if st.aliases else ""
        size_mb = f" ({st.size_bytes / 1_000_000:.1f} MB)" if st.size_bytes > 0 else ""
        status_str = f"[green]installed{size_mb}[/]" if st.installed else "[dim]on-demand[/]"
        tbl.add_row(
            rich_escape(st.code),
            rich_escape(f"{st.name}{alias_suffix}"),
            rich_escape(st.source),
            rich_escape(st.rapidocr_target),
            status_str,
        )

    console.print(tbl)
    console.print(
        f"[dim]Language pack directory (PDF2CSV_LANG_DIR): "
        f"{rich_escape(str(get_languages_dir(lang_dir)))}[/]"
    )
    console.print(
        "[dim]Manage languages: `pdf2csv-tables languages install <lang|pack.zip>`, "
        "`languages add <code> --model <rec.onnx> [--dict <keys.txt>]`, "
        "`languages remove <code>`.[/]"
    )


@languages_app.callback()
def languages_callback(
    ctx: typer.Context,
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing user-installed language packs and downloaded models.",
        ),
    ] = None,
) -> None:
    """List supported & installed RapidOCR language packs (or invoke a subcommand)."""
    ctx.ensure_object(dict)
    ctx.obj["lang_dir"] = lang_dir
    if ctx.invoked_subcommand is None:
        _render_languages_table(lang_dir=lang_dir)


@languages_app.command("list")
def languages_list_command(
    ctx: typer.Context,
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing user-installed language packs and downloaded models.",
        ),
    ] = None,
) -> None:
    """List all built-in, plugin, and user-installed RapidOCR language packs."""
    _render_languages_table(lang_dir=_resolve_ctx_lang_dir(ctx, lang_dir))


@languages_app.command("install")
def languages_install_command(
    ctx: typer.Context,
    targets: Annotated[
        list[str],
        typer.Argument(
            help=(
                "Language code(s) to download (e.g. 'de', 'ru', 'ja') "
                "or path to a local pack dir/.zip."
            ),
        ),
    ],
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Destination directory for installed models and language packs.",
        ),
    ] = None,
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            help=(
                "Weight backend to pre-download: 'onnx' (default), 'torch' (ROCm/Torch), or 'both'."
            ),
        ),
    ] = "onnx",
) -> None:
    """Download RapidOCR language models for offline use, or install a local pack."""
    clean_engine = engine.strip().lower()
    if clean_engine not in ("onnx", "torch", "both"):
        err_console.print(
            f"[bold red]Invalid --engine value {rich_escape(repr(engine))}.[/] "
            "Expected 'onnx', 'torch', or 'both'."
        )
        raise typer.Exit(code=2)
    eff_lang_dir = _resolve_ctx_lang_dir(ctx, lang_dir)
    dest_dir = get_languages_dir(eff_lang_dir)
    for target in targets:
        try:
            paths = install_language(
                target,
                lang_dir=eff_lang_dir,
                engine=clean_engine,  # type: ignore[arg-type]
            )
        except Exception as exc:
            err_console.print(
                f"[bold red]Failed to install language {rich_escape(repr(target))}:[/] "
                f"{rich_escape(str(exc))}"
            )
            raise typer.Exit(code=1) from exc
        console.print(
            f"[green]Installed[/] {rich_escape(repr(target))} ({len(paths)} item(s)) -> "
            f"{rich_escape(str(dest_dir))}"
        )


@languages_app.command("add")
def languages_add_command(
    ctx: typer.Context,
    code: Annotated[
        str, typer.Argument(help="Language code to register (e.g. 'hy', 'my_font', 'custom').")
    ],
    model: Annotated[
        Path | None,
        typer.Option("--model", help="Path to a custom RapidOCR/PaddleOCR ONNX recognition model."),
    ] = None,
    keys: Annotated[
        Path | None,
        typer.Option("--dict", "--keys", help="Optional path to character dictionary (.txt)."),
    ] = None,
    det_model: Annotated[
        Path | None,
        typer.Option("--det-model", help="Optional path to a custom ONNX detection model."),
    ] = None,
    name: Annotated[str, typer.Option("--name", help="Human-readable language name.")] = "",
    aliases: Annotated[
        str,
        typer.Option("--aliases", help="Comma-separated aliases (e.g. 'hye,armenian')."),
    ] = "",
    rapidocr_lang: Annotated[
        str | None,
        typer.Option("--rapidocr-lang", help="Built-in RapidOCR LangRec name (e.g. 'LATIN')."),
    ] = None,
    rtl: Annotated[
        bool, typer.Option("--rtl", help="Mark language script as right-to-left.")
    ] = False,
    description: Annotated[str, typer.Option("--description", help="Short description.")] = "",
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Destination directory for installed language packs.",
        ),
    ] = None,
) -> None:
    """Install a custom RapidOCR language pack (ONNX recognition model + optional dict)."""
    alias_list = [a.strip() for a in aliases.split(",") if a.strip()]
    eff_lang_dir = _resolve_ctx_lang_dir(ctx, lang_dir)
    try:
        pack = add_custom_language(
            code,
            name=name,
            aliases=alias_list,
            model_path=model,
            keys_path=keys,
            det_model_path=det_model,
            rapidocr_lang=rapidocr_lang,
            rtl=rtl,
            description=description,
            lang_dir=eff_lang_dir,
        )
    except Exception as exc:
        err_console.print(
            f"[bold red]Failed to add language {rich_escape(repr(code))}:[/] "
            f"{rich_escape(str(exc))}"
        )
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Added language pack[/] {rich_escape(repr(pack.code))} -> "
        f"{rich_escape(str(pack.pack_dir))}"
    )


@languages_app.command("remove")
def languages_remove_command(
    ctx: typer.Context,
    code: Annotated[str, typer.Argument(help="Language code to remove.")],
    lang_dir: Annotated[
        Path | None,
        typer.Option(
            "--lang-dir",
            envvar="PDF2CSV_LANG_DIR",
            help="Directory containing installed language packs and models.",
        ),
    ] = None,
) -> None:
    """Remove an installed custom language pack or downloaded RapidOCR model."""
    eff_lang_dir = _resolve_ctx_lang_dir(ctx, lang_dir)
    try:
        removed = remove_language(code, lang_dir=eff_lang_dir)
    except Exception as exc:
        err_console.print(
            f"[bold red]Failed to remove language {rich_escape(repr(code))}:[/] "
            f"{rich_escape(str(exc))}"
        )
        raise typer.Exit(code=1) from exc

    if removed:
        console.print(f"[green]Removed language[/] {rich_escape(repr(code))}.")
    else:
        err_console.print(
            f"[yellow]No installed pack or cached model found for[/] {rich_escape(repr(code))}."
        )
        raise typer.Exit(code=1)


def main() -> None:
    """Entry point for console scripts."""
    app()


if __name__ == "__main__":
    main()
