#!/usr/bin/env python3
"""End-to-end OCR validation across ALL 51 built-in supported languages.

Loads the static realistic flatbed-scanned PDF fixtures stored in
`tests/fixtures/scanned_languages/`, runs
`extract_tables(pdf_path, ExtractionConfig(ocr_lang="auto", deskew=True, ...))`,
and validates BOTH:
  1. Automatic language / script detection (`result.detected_ocr_lang` & RTL flag)
  2. Basic table parsing accuracy (exact 4x3 table structure, headers, numeric values,
     and Unicode cell similarity across all native-script cells).

Usage:
    uv run --extra rtl python scripts/validate_all_languages_e2e.py
    uv run --extra rtl python scripts/validate_all_languages_e2e.py --langs ru,he,ar,vi,ta,te,ka
    uv run --extra rtl python scripts/validate_all_languages_e2e.py --mode both --with-hint
    uv run --extra rtl python scripts/validate_all_languages_e2e.py --json /tmp/ocr_51_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from rapidfuzz import fuzz

from pdf_table_extractor import ExtractionConfig, extract_tables
from pdf_table_extractor.backends.opencv_backend import OpenCVBackend
from pdf_table_extractor.languages import _BUILTIN_PACKS, is_rtl_language

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "scanned_languages"


@dataclass(frozen=True, slots=True)
class StaticLanguageFixture:
    """Loaded static scanned PDF fixture + ground-truth metadata from manifest.json."""

    code: str
    pdf_path: Path
    script_group: str
    expected_auto_codes: tuple[str, ...]
    rtl: bool
    skew_degrees: float
    rows: tuple[tuple[str, str, str, str], ...]


def load_static_fixtures(fixtures_dir: Path) -> dict[str, StaticLanguageFixture]:
    manifest_path = fixtures_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Static fixture manifest not found: {manifest_path}.")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded: dict[str, StaticLanguageFixture] = {}
    for item in raw["languages"]:
        code = str(item["code"])
        pdf_path = fixtures_dir / str(item["pdf"])
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing static PDF fixture for {code!r}: {pdf_path}")
        loaded[code] = StaticLanguageFixture(
            code=code,
            pdf_path=pdf_path,
            script_group=str(item["script_group"]),
            expected_auto_codes=tuple(str(c) for c in item["expected_auto_codes"]),
            rtl=bool(item["rtl"]),
            skew_degrees=float(item.get("skew_degrees", 0.0)),
            rows=tuple((str(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in item["rows"]),
        )

    builtin_codes = {p.code for p in _BUILTIN_PACKS}
    missing = sorted(builtin_codes - set(loaded.keys()))
    if missing:
        raise RuntimeError(
            f"Static fixtures in {fixtures_dir} are missing built-in language(s): {missing}"
        )
    return loaded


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
class ValidationOutcome:
    code: str
    pdf: str
    mode: str
    script_group: str
    expected_auto_codes: tuple[str, ...]
    detected_code: str | None
    expected_rtl: bool
    detected_rtl: bool
    table_count: int
    cols: int
    rows: int
    text_sim_pct: float
    min_cell_sim_pct: float
    numeric_acc_pct: float
    empty_cells: int
    elapsed_ms: float
    passed: bool
    failure_reasons: list[str]
    extracted_preview: list[list[str]]


def evaluate_fixture(
    fixture: StaticLanguageFixture,
    *,
    mode: str,
    hint: str | None = None,
    min_text_sim: float = 75.0,
    min_num_acc: float = 80.0,
) -> ValidationOutcome:
    """Run extraction on a static scanned PDF fixture and verify detection + table parsing."""
    ocr_lang = "auto" if mode == "auto" else fixture.code
    backend = OpenCVBackend()
    t0 = time.perf_counter()
    result = extract_tables(
        fixture.pdf_path,
        ExtractionConfig(
            device="cpu",
            text_source="auto",  # realistic default: auto-detects scan -> OCR + auto-deskew
            ocr_lang=ocr_lang,
            ocr_lang_hint=hint,
            workers=1,
            deskew=True,
        ),
        backend=backend,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    reasons: list[str] = []
    detected_code = result.detected_ocr_lang
    effective_lang = detected_code or ocr_lang
    detected_rtl = is_rtl_language(effective_lang)

    if result.ocr_pages != 1 or result.native_text_pages != 0:
        reasons.append(
            f"pages=(native={result.native_text_pages}, ocr={result.ocr_pages}), expected (0, 1)"
        )

    if mode == "auto":
        if detected_code is None:
            reasons.append("detected_ocr_lang=None")
        elif detected_code not in fixture.expected_auto_codes:
            reasons.append(
                f"detected={detected_code!r} not in expected {fixture.expected_auto_codes}"
            )
        if detected_rtl != fixture.rtl:
            reasons.append(f"rtl={detected_rtl} (expected {fixture.rtl})")

    table_count = len(result.groups)
    cols = 0
    rows_cnt = 0
    text_sim_pct = 0.0
    min_cell_sim_pct = 0.0
    numeric_acc_pct = 0.0
    empty_cells = 0
    extracted_grid: list[list[str]] = []

    if table_count != 1:
        reasons.append(f"tables={table_count} (expected 1)")
    else:
        grp = result.groups[0]
        cols = grp.schema.num_columns
        rows_cnt = len(grp.rows)
        extracted_grid = grp.csv_rows()
        if not grp.schema.has_header:
            reasons.append("has_header=False")
        if cols != 4 or rows_cnt != 3:
            reasons.append(f"shape={cols}x{rows_cnt} (expected 4x3)")
        else:
            expected_grid = [list(reversed(r)) if fixture.rtl else list(r) for r in fixture.rows]
            # Numeric cells are cols (2, 3) in LTR and cols (0, 1) in visually reversed RTL.
            # Header row (row 0) is all native text.
            num_col_indices = {0, 1} if fixture.rtl else {2, 3}
            text_scores: list[float] = []
            num_matches = 0
            num_total = 0

            for r_idx in range(4):
                for c_idx in range(4):
                    exp_cell = _norm(expected_grid[r_idx][c_idx])
                    got_cell = _norm(extracted_grid[r_idx][c_idx])
                    if exp_cell and not got_cell:
                        empty_cells += 1
                    if r_idx > 0 and c_idx in num_col_indices:
                        num_total += 1
                        if _norm_num(exp_cell) == _norm_num(got_cell):
                            num_matches += 1
                    else:
                        text_scores.append(float(fuzz.ratio(exp_cell, got_cell)))

            text_sim_pct = round(sum(text_scores) / max(1, len(text_scores)), 1)
            min_cell_sim_pct = round(min(text_scores), 1) if text_scores else 0.0
            numeric_acc_pct = round(100.0 * num_matches / max(1, num_total), 1)

            if empty_cells > 0:
                reasons.append(f"empty_cells={empty_cells}")
            if text_sim_pct < min_text_sim:
                reasons.append(f"text_sim={text_sim_pct:.1f}% < {min_text_sim:.1f}%")
            passing_text = sum(1 for s in text_scores if s >= 60.0)
            if text_scores and (passing_text / len(text_scores)) < 0.80:
                reasons.append(
                    f"low_cells={len(text_scores) - passing_text}/{len(text_scores)}<60%"
                )
            if numeric_acc_pct < min_num_acc:
                reasons.append(f"num_acc={numeric_acc_pct:.1f}% < {min_num_acc:.1f}%")

    return ValidationOutcome(
        code=fixture.code,
        pdf=fixture.pdf_path.name,
        mode=mode,
        script_group=fixture.script_group,
        expected_auto_codes=fixture.expected_auto_codes,
        detected_code=detected_code,
        expected_rtl=fixture.rtl,
        detected_rtl=detected_rtl,
        table_count=table_count,
        cols=cols,
        rows=rows_cnt,
        text_sim_pct=text_sim_pct,
        min_cell_sim_pct=min_cell_sim_pct,
        numeric_acc_pct=numeric_acc_pct,
        empty_cells=empty_cells,
        elapsed_ms=elapsed_ms,
        passed=not reasons,
        failure_reasons=reasons,
        extracted_preview=extracted_grid,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate OCR auto-detection and table parsing on all 51 static scanned PDFs."
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help=f"Directory with static scanned PDF fixtures (default: {DEFAULT_FIXTURES_DIR})",
    )
    parser.add_argument(
        "--langs",
        default="",
        help="Comma-separated subset of language codes (default: all 51 built-in languages).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "explicit", "both"),
        default="auto",
        help="Validation mode: 'auto' (default), 'explicit', or 'both'.",
    )
    parser.add_argument(
        "--with-hint",
        action="store_true",
        help="Pass language code as `ocr_lang_hint` during auto mode.",
    )
    parser.add_argument(
        "--min-text-sim",
        type=float,
        default=75.0,
        help=(
            "Minimum average RapidFuzz text similarity percentage across text cells (default: 75)."
        ),
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional path to write full machine-readable JSON results.",
    )
    args = parser.parse_args()

    fixtures = load_static_fixtures(args.fixtures_dir)
    all_codes = [p.code for p in _BUILTIN_PACKS]
    if args.langs.strip():
        requested = [c.strip().lower() for c in args.langs.split(",") if c.strip()]
        unknown = [c for c in requested if c not in fixtures]
        if unknown:
            print(f"ERROR: Unknown language codes: {unknown}", file=sys.stderr)
            return 2
        target_codes = requested
    else:
        target_codes = all_codes

    modes = ["auto", "explicit"] if args.mode == "both" else [args.mode]
    outcomes: list[ValidationOutcome] = []

    print(
        f"Validating {len(target_codes)} static scanned PDF fixture(s) from {args.fixtures_dir} "
        f"[mode={args.mode}, hint={args.with_hint}]...\n"
    )
    header = (
        f"{'Code':10s} {'Mode':8s} {'Script':11s} {'Detected':8s} "
        f"{'RTL':5s} {'Grid':5s} {'Text%':6s} {'MinC%':6s} {'Num%':6s} {'Time':8s} {'Status'}"
    )
    print(header)
    print("-" * len(header))

    t_start = time.perf_counter()
    for code in target_codes:
        fixture = fixtures[code]
        for mode in modes:
            hint = code if (mode == "auto" and args.with_hint) else None
            out = evaluate_fixture(
                fixture,
                mode=mode,
                hint=hint,
                min_text_sim=args.min_text_sim,
            )
            outcomes.append(out)
            status_str = "PASS" if out.passed else f"FAIL ({'; '.join(out.failure_reasons)})"
            rtl_str = "RTL" if out.detected_rtl else "LTR"
            print(
                f"{out.code:10s} {out.mode:8s} {out.script_group:11s} "
                f"{str(out.detected_code or '-'):8s} {rtl_str:5s} "
                f"{out.cols}x{out.rows:<3d} {out.text_sim_pct:5.1f}% "
                f"{out.min_cell_sim_pct:5.1f}% {out.numeric_acc_pct:5.1f}% "
                f"{out.elapsed_ms:6.0f}ms {status_str}",
                flush=True,
            )

    total_s = time.perf_counter() - t_start
    passed = [o for o in outcomes if o.passed]
    failed = [o for o in outcomes if not o.passed]

    print("-" * len(header))
    print(f"Summary: {len(passed)}/{len(outcomes)} passed, {len(failed)} failed in {total_s:.1f}s")

    if failed:
        print("\n=== FAILURE DETAILS ===")
        for f_out in failed:
            fix = fixtures[f_out.code]
            print(
                f"\n[{f_out.code} | {f_out.pdf} | mode={f_out.mode}] "
                f"{', '.join(f_out.failure_reasons)}"
            )
            print("  Expected:", [list(reversed(r)) if fix.rtl else list(r) for r in fix.rows])
            print("  Got:     ", f_out.extracted_preview)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([asdict(o) for o in outcomes], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report -> {args.json_out}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
