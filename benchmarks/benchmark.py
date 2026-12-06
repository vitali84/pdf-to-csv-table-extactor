#!/usr/bin/env python3
"""Reproducible performance benchmark for pdf-to-csv-table-extractor.

Measures:
  1. Per-stage latency breakdown (PDF load, deskew, OpenCV grid, RapidOCR, schema grouping)
     across all sample PDFs including full 16-page multi-page throughput.
  2. Cold-start vs. warm steady-state latency of the OpenCV + RapidOCR engine.
  3. DPI vs. speed & row-count tradeoff (150 / 200 / 250 DPI).

Usage:
    uv run python benchmarks/benchmark.py
    uv run python benchmarks/benchmark.py --json benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from pdf_table_extractor import ExtractionConfig, extract_tables, get_backend, probe_hardware
from pdf_table_extractor.cv_tables import (
    detect_bordered_tables,
    detect_borderless_tables,
    map_tokens_to_table,
)
from pdf_table_extractor.hardware import resolve_accelerator
from pdf_table_extractor.languages import resolve_rapidocr_config
from pdf_table_extractor.pdf_loader import open_input_pages
from pdf_table_extractor.preprocess import preprocess_page
from pdf_table_extractor.schema import group_tables

REPO_ROOT = Path(__file__).resolve().parent.parent
console = Console()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def benchmark_stage_breakdown(
    pdf_path: Path,
    *,
    label: str,
    cfg: ExtractionConfig,
    backend: Any,
    accelerator: Any,
) -> dict[str, Any]:
    """Time each stage of the native OpenCV + RapidOCR pipeline individually."""
    use_digital_fast_path = (
        cfg.text_source in ("auto", "native")
        and cfg.debug_dir is None
        and cfg.dpi == 250
        and not cfg.denoise
    )
    t0 = time.perf_counter()
    with open_input_pages(
        pdf_path,
        mode=cfg.pdf_mode,
        dpi=cfg.dpi,
        pages=cfg.pages,
        fallback_render=cfg.fallback_render,
        extract_native_text=(cfg.text_source != "ocr"),
        digital_fast_path=use_digital_fast_path,
    ) as opened:
        total_pages = opened.total_pages
        pages = list(opened.pages)
        t_load = time.perf_counter() - t0

        t1 = time.perf_counter()
        prepared = [preprocess_page(p, deskew=cfg.deskew, denoise=cfg.denoise) for p in pages]
        t_prep = time.perf_counter() - t1

        t_cv = 0.0
        t_ocr = 0.0
        raw_tables: list[Any] = []
        min_conf = max(0.0, min(1.0, cfg.min_confidence / 100.0))
        resolved_lang = resolve_rapidocr_config(cfg.ocr_lang, lang_dir=cfg.lang_dir)

        for page in prepared:
            tc0 = time.perf_counter()
            bordered = detect_bordered_tables(page)
            t_cv += time.perf_counter() - tc0

            if not bordered and not cfg.borderless_tables:
                continue

            to0 = time.perf_counter()
            tokens, _ = backend._get_page_tokens(page, cfg, accelerator, resolved_lang, bordered)
            t_ocr += time.perf_counter() - to0

            tc1 = time.perf_counter()
            all_grids = list(bordered)
            if cfg.borderless_tables:
                all_grids.extend(detect_borderless_tables(page, tokens, bordered))
            all_grids.sort(key=lambda g: (g.y1, g.x1))
            for grid in all_grids:
                tbl = map_tokens_to_table(
                    grid,
                    tokens,
                    page,
                    table_index=len(raw_tables) + 1,
                    backend_name=backend.name,
                    min_confidence=min_conf,
                    implicit_rows=cfg.implicit_rows,
                )
                if tbl is not None:
                    raw_tables.append(tbl)
            t_cv += time.perf_counter() - tc1

        t2 = time.perf_counter()
        groups, _ = group_tables(raw_tables, cfg)
        t_schema = time.perf_counter() - t2

    total_s = t_load + t_prep + t_cv + t_ocr + t_schema
    n_pages = max(1, len(pages))
    total_rows = sum(len(g.rows) for g in groups)
    total_cells = sum(len(r) for g in groups for r in g.rows)

    return {
        "label": label,
        "pages": len(pages),
        "total_pages": total_pages,
        "tables": len(groups),
        "rows": total_rows,
        "cells": total_cells,
        "load_ms": round(t_load * 1000, 1),
        "deskew_ms": round(t_prep * 1000, 1),
        "cv_grid_ms": round(t_cv * 1000, 1),
        "ocr_ms": round(t_ocr * 1000, 1),
        "schema_ms": round(t_schema * 1000, 1),
        "total_s": round(total_s, 3),
        "pages_per_sec": round(n_pages / max(total_s, 1e-6), 2),
        "ocr_pct": round((t_ocr / max(total_s, 1e-6)) * 100, 1),
    }


def benchmark_cold_vs_warm(
    pdf_paths: list[tuple[str, Path]],
    device: str = "cpu",
    text_source: str = "auto",
) -> list[dict[str, Any]]:
    """Compare cold-start initialization vs. warm steady-state extraction."""
    backend = get_backend("opencv")
    cfg = ExtractionConfig(device=device, text_source=text_source)  # type: ignore[arg-type]
    results: list[dict[str, Any]] = []

    first_label, first_pdf = pdf_paths[0]
    t0 = time.perf_counter()
    cold_res = extract_tables(first_pdf, cfg, backend=backend)
    cold_s = time.perf_counter() - t0
    results.append(
        {
            "run": f"{first_label} (cold)",
            "seconds": round(cold_s, 3),
            "tables": len(cold_res.groups),
            "rows": sum(len(g.rows) for g in cold_res.groups),
        }
    )

    for label, pdf_path in pdf_paths:
        t1 = time.perf_counter()
        warm_res = extract_tables(pdf_path, cfg, backend=backend)
        warm_s = time.perf_counter() - t1
        results.append(
            {
                "run": f"{label} (warm)",
                "seconds": round(warm_s, 3),
                "tables": len(warm_res.groups),
                "rows": sum(len(g.rows) for g in warm_res.groups),
            }
        )
    return results


def benchmark_dpi_tradeoff(
    pdf_path: Path,
    backend: Any,
    device: str = "cpu",
    text_source: str = "auto",
) -> list[dict[str, Any]]:
    """Measure speed vs. extracted row count across 150, 200, and 250 DPI."""
    rows_out: list[dict[str, Any]] = []
    for dpi in (150, 200, 250):
        cfg = ExtractionConfig(
            dpi=dpi,
            pages="1-3",
            borderless_tables=False,
            device=device,  # type: ignore[arg-type]
            text_source=text_source,  # type: ignore[arg-type]
        )
        t0 = time.perf_counter()
        res = extract_tables(pdf_path, cfg, backend=backend)
        elapsed = time.perf_counter() - t0
        rows_out.append(
            {
                "dpi": dpi,
                "pages": len(res.processed_pages),
                "seconds": round(elapsed, 3),
                "pages_per_sec": round(len(res.processed_pages) / max(elapsed, 1e-6), 2),
                "tables": len(res.groups),
                "rows": sum(len(g.rows) for g in res.groups),
            }
        )
    return rows_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pdf-to-csv-table-extractor.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "rocm"))
    parser.add_argument(
        "--text-source",
        default="auto",
        choices=("auto", "ocr", "native"),
        help="Text extraction mode to benchmark (default: auto).",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args()

    hw = probe_hardware()
    acc = resolve_accelerator(args.device)  # type: ignore[arg-type]
    cpu = _cpu_model()
    console.print(
        f"[bold cyan]Benchmark Environment:[/] {cpu} | Python {hw.python_version} | "
        f"device={acc.resolved_device} ({acc.active_runtime}) | text_source={args.text_source}"
    )

    opencv_backend = get_backend("opencv")
    _ = extract_tables(
        REPO_ROOT / "samples/multiple_tables.pdf",
        ExtractionConfig(device=acc.resolved_device, text_source=args.text_source),
        backend=opencv_backend,
    )

    stage_cases: list[tuple[str, Path, ExtractionConfig]] = [
        (
            "foo.pdf (1p, prose+7col)",
            REPO_ROOT / "samples/foo.pdf",
            ExtractionConfig(device=acc.resolved_device, text_source=args.text_source),
        ),
        (
            "foo_scanned.pdf (1p, tilted scan)",
            REPO_ROOT / "samples/foo_scanned.pdf",
            ExtractionConfig(
                pdf_mode="embedded",
                deskew=True,
                device=acc.resolved_device,
                text_source=args.text_source,
            ),
        ),
        (
            "multiple_tables.pdf (1p, 2 tables)",
            REPO_ROOT / "samples/multiple_tables.pdf",
            ExtractionConfig(device=acc.resolved_device, text_source=args.text_source),
        ),
        (
            "twotables_1.pdf (1p, 2 complex)",
            REPO_ROOT / "samples/twotables_1.pdf",
            ExtractionConfig(device=acc.resolved_device, text_source=args.text_source),
        ),
        (
            "background_checks.pdf (1p, 56x25)",
            REPO_ROOT / "samples/background_checks.pdf",
            ExtractionConfig(
                borderless_tables=False,
                device=acc.resolved_device,
                text_source=args.text_source,
            ),
        ),
        (
            "warn_report.pdf (all 16 pages)",
            REPO_ROOT / "samples/warn_report.pdf",
            ExtractionConfig(
                borderless_tables=False,
                device=acc.resolved_device,
                text_source=args.text_source,
            ),
        ),
    ]

    stage_results: list[dict[str, Any]] = []
    for label, path, cfg in stage_cases:
        if path.is_file():
            stage_results.append(
                benchmark_stage_breakdown(
                    path, label=label, cfg=cfg, backend=opencv_backend, accelerator=acc
                )
            )

    t_stage = Table(title="1. OpenCV + RapidOCR Stage Breakdown (Warm Steady-State)")
    for col, justify in [
        ("Sample", "left"),
        ("Pages", "right"),
        ("Tables", "right"),
        ("Rows", "right"),
        ("Load", "right"),
        ("Deskew", "right"),
        ("CV Grid", "right"),
        ("OCR", "right"),
        ("Schema", "right"),
        ("Total", "right"),
        ("OCR %", "right"),
    ]:
        t_stage.add_column(col, justify=justify)  # type: ignore[arg-type]

    for r in stage_results:
        t_stage.add_row(
            r["label"],
            str(r["pages"]),
            str(r["tables"]),
            str(r["rows"]),
            f"{r['load_ms']:.0f} ms",
            f"{r['deskew_ms']:.0f} ms",
            f"{r['cv_grid_ms']:.0f} ms",
            f"{r['ocr_ms']:.0f} ms",
            f"{r['schema_ms']:.1f} ms",
            f"{r['total_s']:.2f} s",
            f"{r['ocr_pct']:.0f}%",
        )
    console.print(t_stage)

    dpi_results = benchmark_dpi_tradeoff(
        REPO_ROOT / "samples/warn_report.pdf",
        opencv_backend,
        device=acc.resolved_device,
        text_source=args.text_source,
    )
    t_dpi = Table(title="2. DPI vs. Speed & Accuracy (samples/warn_report.pdf pages 1-3)")
    for col in ("DPI", "Pages", "Total (s)", "Pages/sec", "Tables", "Extracted Rows"):
        t_dpi.add_column(col, justify="right")
    for r in dpi_results:
        t_dpi.add_row(
            str(r["dpi"]),
            str(r["pages"]),
            f"{r['seconds']:.2f} s",
            f"{r['pages_per_sec']:.2f}",
            str(r["tables"]),
            str(r["rows"]),
        )
    console.print(t_dpi)

    cold_warm_results = benchmark_cold_vs_warm(
        [
            ("multiple_tables.pdf", REPO_ROOT / "samples/multiple_tables.pdf"),
            ("foo.pdf", REPO_ROOT / "samples/foo.pdf"),
        ],
        device=acc.resolved_device,
        text_source=args.text_source,
    )
    t_cw = Table(title="3. Cold-Start vs. Warm Steady-State Latency")
    t_cw.add_column("Run")
    t_cw.add_column("Latency", justify="right")
    t_cw.add_column("Tables", justify="right")
    t_cw.add_column("Rows", justify="right")
    for r in cold_warm_results:
        t_cw.add_row(r["run"], f"{r['seconds']:.2f} s", str(r["tables"]), str(r["rows"]))
    console.print(t_cw)

    if args.json:
        report = {
            "environment": {
                "cpu": cpu,
                "python": hw.python_version,
                "platform": hw.platform,
                "device": acc.resolved_device,
                "execution_provider": acc.active_runtime,
                "text_source": args.text_source,
            },
            "stage_breakdown": stage_results,
            "dpi_tradeoff": dpi_results,
            "cold_vs_warm": cold_warm_results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[green]Wrote JSON benchmark report -> {args.json}[/]")


if __name__ == "__main__":
    main()
