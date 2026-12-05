#!/usr/bin/env python3
"""End-to-end validation script for all 16 scanned, digital & hybrid PDF scenario fixtures.

Loads the static PDFs and cell-by-cell ground-truth tables from
`tests/fixtures/scanned_scenarios/manifest.json`, runs `extract_tables` under realistic
defaults (`text_source="auto"`, `ocr_lang="auto"`, `deskew=True`), and validates:
  - Native vs OCR page routing (`native_text_pages`, `ocr_pages`)
  - Auto-detected language & RTL flag (`detected_ocr_lang`, `is_rtl_language`)
  - Bounded auto-detect probe calls (`max_auto_detect_calls` via class-level spy)
  - Logical table count, cross-page merging (`page_numbers`), shapes (`cols x rows`),
    and `has_header` detection
  - FULL CELL-BY-CELL CONTENT ACCURACY on every cell `(r, c)` of every table:
      * Pure digital vector tables (`exact=True`): 100.0% exact verbatim string equality
      * Scanned & hybrid OCR tables (`exact=False`): zero dropped/empty cells, mean
        RapidFuzz text similarity across all text cells, per-cell floor guard, and
        exact numeric match accuracy across all numeric cells.

Usage:
    uv run --extra rtl python scripts/validate_scenarios_e2e.py
    uv run --extra rtl python scripts/validate_scenarios_e2e.py --workers 2
    uv run --extra rtl python scripts/validate_scenarios_e2e.py --only faded_photocopy_korean
    uv run --extra rtl python scripts/validate_scenarios_e2e.py --show-diffs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from pdf_table_extractor import ExtractionConfig, TableGroup, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.languages import is_rtl_language

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENARIOS_DIR = REPO_ROOT / "tests" / "fixtures" / "scanned_scenarios"

_NUMERIC_CELL_RE = re.compile(r"^[+-]?[$€£₪¥]?\d[\d,.\-/:\s]*%?$")


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).strip().split()).lower()


def _norm_num(text: str) -> str:
    """Normalize numeric cells, converting native script digits (e.g. Kannada ೦) to ASCII 0-9."""
    out: list[str] = []
    for ch in _norm(text):
        if ch.isdigit():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


@dataclass(slots=True)
class CellDiff:
    table_index: int
    row: int
    col: int
    expected: str
    got: str
    similarity: float


@dataclass(slots=True)
class ScenarioOutcome:
    id: str
    pdf: str
    pages: int
    native_pages: int
    ocr_pages: int
    detected_lang: str | None
    rtl: bool
    auto_calls: int
    tables: int
    shapes: list[list[int]]
    page_numbers: list[list[int]]
    check_mode: str
    total_cells: int
    text_sim_pct: float | None
    numeric_acc_pct: float | None
    empty_cells: int
    elapsed_ms: float
    passed: bool
    failure_reasons: list[str]
    cell_diffs: list[CellDiff]


def _evaluate_tables_cell_by_cell(
    groups: list[TableGroup],
    expected_tables: list[dict[str, Any]],
) -> tuple[str, int, float | None, float | None, int, list[str], list[CellDiff]]:
    """Compare every cell `(r, c)` of every extracted table against ground truth."""
    if not expected_tables:
        return "-", 0, None, None, 0, [], []

    reasons: list[str] = []
    diffs: list[CellDiff] = []
    all_text_scores: list[float] = []
    total_num_matches = 0
    total_num_cells = 0
    total_cells = 0
    total_empty = 0

    exact_flags = [bool(t.get("exact", False)) for t in expected_tables]
    if all(exact_flags):
        check_mode = "EXACT"
    elif any(exact_flags):
        check_mode = "MIXED"
    else:
        check_mode = "OCR"

    if len(groups) != len(expected_tables):
        return check_mode, 0, None, None, 0, [], []

    for t_idx, (grp, exp_tbl) in enumerate(zip(groups, expected_tables, strict=True), start=1):
        exp_rows: list[list[str]] = [[str(c) for c in row] for row in exp_tbl["rows"]]
        exp_has_header = bool(exp_tbl["has_header"])
        exact = bool(exp_tbl.get("exact", False))
        min_cell_sim = float(exp_tbl.get("min_cell_sim", 100.0 if exact else 90.0))
        min_num_acc = float(exp_tbl.get("min_num_acc", 100.0 if exact else 90.0))
        got_rows = grp.csv_rows()

        if grp.schema.has_header != exp_has_header:
            reasons.append(
                f"t{t_idx}: has_header={grp.schema.has_header} (expected {exp_has_header})"
            )

        if len(got_rows) != len(exp_rows) or any(
            len(gr) != len(er) for gr, er in zip(got_rows, exp_rows, strict=True)
        ):
            reasons.append(
                f"t{t_idx}: grid_dims={len(got_rows)}x"
                f"{len(got_rows[0]) if got_rows else 0} "
                f"(expected {len(exp_rows)}x{len(exp_rows[0]) if exp_rows else 0})"
            )
            continue

        tbl_text_scores: list[float] = []
        tbl_num_matches = 0
        tbl_num_total = 0
        tbl_empty = 0
        tbl_exact_mismatches = 0

        for r_idx, (exp_row, got_row) in enumerate(zip(exp_rows, got_rows, strict=True)):
            for c_idx, (exp_cell, got_cell) in enumerate(zip(exp_row, got_row, strict=True)):
                total_cells += 1
                is_num = not (exp_has_header and r_idx == 0) and bool(
                    _NUMERIC_CELL_RE.fullmatch(exp_cell.strip())
                )

                if exact:
                    if got_cell != exp_cell:
                        tbl_exact_mismatches += 1
                        sim = float(fuzz.ratio(exp_cell, got_cell))
                        diffs.append(CellDiff(t_idx, r_idx, c_idx, exp_cell, got_cell, sim))
                    else:
                        sim = 100.0
                    if is_num:
                        tbl_num_total += 1
                        total_num_cells += 1
                        if got_cell == exp_cell:
                            tbl_num_matches += 1
                            total_num_matches += 1
                    else:
                        tbl_text_scores.append(sim)
                        all_text_scores.append(sim)
                    continue

                # OCR table: check dropped cell, exact numeric match, and RapidFuzz text accuracy
                if exp_cell.strip() and not got_cell.strip():
                    tbl_empty += 1
                    total_empty += 1

                if is_num:
                    tbl_num_total += 1
                    total_num_cells += 1
                    if _norm_num(exp_cell) == _norm_num(got_cell):
                        tbl_num_matches += 1
                        total_num_matches += 1
                    else:
                        sim = float(fuzz.ratio(_norm(exp_cell), _norm(got_cell)))
                        diffs.append(CellDiff(t_idx, r_idx, c_idx, exp_cell, got_cell, sim))
                else:
                    sim = float(fuzz.ratio(_norm(exp_cell), _norm(got_cell)))
                    tbl_text_scores.append(sim)
                    all_text_scores.append(sim)
                    if sim < 99.9:
                        diffs.append(CellDiff(t_idx, r_idx, c_idx, exp_cell, got_cell, sim))

        if exact:
            if tbl_exact_mismatches > 0:
                reasons.append(f"t{t_idx}: {tbl_exact_mismatches} exact cell mismatch(es)")
        else:
            if tbl_empty > 0:
                reasons.append(f"t{t_idx}: {tbl_empty} dropped/empty cell(s)")
            if tbl_text_scores:
                tbl_text_sim = round(sum(tbl_text_scores) / len(tbl_text_scores), 1)
                if tbl_text_sim < min_cell_sim:
                    reasons.append(f"t{t_idx}: text_sim={tbl_text_sim:.1f}% < {min_cell_sim:.1f}%")
                passing_cells = sum(1 for s in tbl_text_scores if s >= 60.0)
                pass_ratio = passing_cells / len(tbl_text_scores)
                if pass_ratio < 0.80:
                    reasons.append(
                        f"t{t_idx}: only {passing_cells}/{len(tbl_text_scores)} "
                        f"text cells >= 60% similarity"
                    )
            if tbl_num_total > 0:
                tbl_num_acc = round(100.0 * tbl_num_matches / tbl_num_total, 1)
                if tbl_num_acc < min_num_acc:
                    reasons.append(f"t{t_idx}: num_acc={tbl_num_acc:.1f}% < {min_num_acc:.1f}%")

    overall_text_sim = (
        round(sum(all_text_scores) / len(all_text_scores), 1) if all_text_scores else None
    )
    overall_num_acc = (
        round(100.0 * total_num_matches / total_num_cells, 1) if total_num_cells else None
    )
    return (
        check_mode,
        total_cells,
        overall_text_sim,
        overall_num_acc,
        total_empty,
        reasons,
        diffs,
    )


def evaluate_scenario(
    spec: dict[str, Any],
    scenarios_dir: Path,
    *,
    workers: int = 1,
) -> ScenarioOutcome:
    """Run `extract_tables` in auto mode against one static scenario PDF and check every cell."""
    pdf_path = scenarios_dir / str(spec["pdf"])
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Scenario PDF missing: {pdf_path}")

    auto_calls = 0
    orig_auto = OpenCVBackend._auto_detect_and_recognize

    def _spy_auto(self: OpenCVBackend, *args: Any, **kwargs: Any) -> Any:
        nonlocal auto_calls
        auto_calls += 1
        return orig_auto(self, *args, **kwargs)

    OpenCVBackend._auto_detect_and_recognize = _spy_auto  # type: ignore[method-assign]
    t0 = time.perf_counter()
    try:
        res = extract_tables(
            pdf_path,
            ExtractionConfig(
                device="cpu",
                text_source="auto",
                ocr_lang="auto",
                workers=workers,
                deskew=True,
            ),
            backend=OpenCVBackend(),
        )
    finally:
        OpenCVBackend._auto_detect_and_recognize = orig_auto  # type: ignore[method-assign]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    reasons: list[str] = []

    exp_native = int(spec["expected_native_pages"])
    exp_ocr = int(spec["expected_ocr_pages"])
    exp_lang = spec["expected_detected_lang"]
    exp_rtl = bool(spec["expected_rtl"])
    exp_tables = int(spec["expected_table_count"])
    exp_shapes = [list(s) for s in spec["expected_shapes"]]
    exp_pages = [list(p) for p in spec["expected_page_numbers"]]
    exp_subs = [str(s) for s in spec["expected_substrings"]]
    expected_tables: list[dict[str, Any]] = list(spec.get("expected_tables", []))
    max_auto = spec.get("max_auto_detect_calls")

    got_rtl = is_rtl_language(res.detected_ocr_lang) if res.detected_ocr_lang else False
    got_shapes = [[g.schema.num_columns, len(g.rows)] for g in res.groups]
    got_pages = [list(g.page_numbers) for g in res.groups]

    if res.native_text_pages != exp_native or res.ocr_pages != exp_ocr:
        reasons.append(
            f"pages=(native={res.native_text_pages}, ocr={res.ocr_pages}), "
            f"expected=({exp_native}, {exp_ocr})"
        )
    if res.detected_ocr_lang != exp_lang:
        reasons.append(f"detected_lang={res.detected_ocr_lang!r} (expected {exp_lang!r})")
    if got_rtl != exp_rtl:
        reasons.append(f"rtl={got_rtl} (expected {exp_rtl})")
    if max_auto is not None and auto_calls > int(max_auto):
        reasons.append(f"auto_calls={auto_calls} > max {max_auto}")
    if len(res.groups) != exp_tables:
        reasons.append(f"tables={len(res.groups)} (expected {exp_tables})")
    if got_shapes != exp_shapes:
        reasons.append(f"shapes={got_shapes} (expected {exp_shapes})")
    if got_pages != exp_pages:
        reasons.append(f"page_numbers={got_pages} (expected {exp_pages})")

    combined_csv = "\n".join(g.to_csv_string() for g in res.groups)
    missing_subs = [s for s in exp_subs if s not in combined_csv]
    if missing_subs:
        reasons.append(f"missing_text={missing_subs}")

    (
        check_mode,
        total_cells,
        text_sim_pct,
        numeric_acc_pct,
        empty_cells,
        cell_reasons,
        cell_diffs,
    ) = _evaluate_tables_cell_by_cell(res.groups, expected_tables)
    reasons.extend(cell_reasons)

    return ScenarioOutcome(
        id=str(spec["id"]),
        pdf=str(spec["pdf"]),
        pages=res.total_pages,
        native_pages=res.native_text_pages,
        ocr_pages=res.ocr_pages,
        detected_lang=res.detected_ocr_lang,
        rtl=got_rtl,
        auto_calls=auto_calls,
        tables=len(res.groups),
        shapes=got_shapes,
        page_numbers=got_pages,
        check_mode=check_mode,
        total_cells=total_cells,
        text_sim_pct=text_sim_pct,
        numeric_acc_pct=numeric_acc_pct,
        empty_cells=empty_cells,
        elapsed_ms=elapsed_ms,
        passed=not reasons,
        failure_reasons=reasons,
        cell_diffs=cell_diffs,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate all 16 scanned, digital & hybrid PDF scenarios cell-by-cell."
    )
    parser.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR)
    parser.add_argument("--only", default="", help="Comma-separated scenario IDs to run.")
    parser.add_argument("--workers", type=int, default=1, help="Worker count (default: 1).")
    parser.add_argument(
        "--show-diffs",
        action="store_true",
        help="Print every imperfect cell `(r, c)` even on passing OCR scenarios.",
    )
    parser.add_argument("--json", dest="json_out", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.scenarios_dir / "manifest.json").read_text(encoding="utf-8"))
    specs: list[dict[str, Any]] = manifest["scenarios"]
    if args.only.strip():
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [sp for sp in specs if sp["id"] in wanted]
        if not specs:
            print(f"ERROR: No matching scenarios for {wanted}", file=sys.stderr)
            return 2

    print(
        f"Validating {len(specs)} scenario PDF(s) from {args.scenarios_dir} "
        f"[mode=auto, workers={args.workers}, cell-by-cell=ON]...\n"
    )
    header = (
        f"{'Scenario':40s} {'Pgs':3s} {'N/O':5s} {'Lang':5s} {'Prb':3s} "
        f"{'Mode':5s} {'Cells':5s} {'Text%':6s} {'Num%':6s} {'Time':7s} {'Status'}"
    )
    print(header)
    print("-" * len(header))

    t_start = time.perf_counter()
    outcomes: list[ScenarioOutcome] = []
    for spec in specs:
        out = evaluate_scenario(spec, args.scenarios_dir, workers=args.workers)
        outcomes.append(out)
        text_str = f"{out.text_sim_pct:5.1f}%" if out.text_sim_pct is not None else "    - "
        num_str = f"{out.numeric_acc_pct:5.1f}%" if out.numeric_acc_pct is not None else "    - "
        status_str = "PASS" if out.passed else f"FAIL ({'; '.join(out.failure_reasons)})"
        print(
            f"{out.id:40s} {out.pages:<3d} {out.native_pages}/{out.ocr_pages:<3d} "
            f"{str(out.detected_lang or '-'):5s} {out.auto_calls:<3d} "
            f"{out.check_mode:5s} {out.total_cells:<5d} {text_str:6s} {num_str:6s} "
            f"{out.elapsed_ms:5.0f}ms {status_str}",
            flush=True,
        )

    total_s = time.perf_counter() - t_start
    passed = [o for o in outcomes if o.passed]
    failed = [o for o in outcomes if not o.passed]
    total_cells_checked = sum(o.total_cells for o in outcomes)
    print("-" * len(header))
    print(
        f"Summary: {len(passed)}/{len(outcomes)} passed, {len(failed)} failed "
        f"({total_cells_checked} cells verified) in {total_s:.1f}s"
    )

    if failed or args.show_diffs:
        label = "FAILURE & CELL DIFF DETAILS" if failed else "IMPERFECT OCR CELLS (--show-diffs)"
        print(f"\n=== {label} ===")
        for o in outcomes:
            if not o.passed or (args.show_diffs and o.cell_diffs):
                print(
                    f"\n[{o.id} | {o.pdf}] {'PASS' if o.passed else '; '.join(o.failure_reasons)}"
                )
                for d in o.cell_diffs:
                    print(
                        f"  t{d.table_index} ({d.row},{d.col}) sim={d.similarity:5.1f}%: "
                        f"expected={d.expected!r} | got={d.got!r}"
                    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(o) for o in outcomes], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
