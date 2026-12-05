# Contributing to `pdf-to-csv-table-extractor`

Bug reports, performance fixes, new sample PDFs, language packs, and doc improvements are all welcome.

Please check the [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md) before opening an issue or PR.

## Local Setup

The project uses [`uv`](https://docs.astral.sh/uv/) and supports Python 3.11–3.14 (default dev environment is Python 3.14).

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extactor.git
cd pdf-to-csv-table-extactor
uv sync --extra dev --extra rtl
```

## Running Tests & Checks

Before opening a PR, run the same checks as `.github/workflows/ci.yml`:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run mypy tests
uv run pytest --cov=pdf_table_extractor --cov-report=term-missing
```

For a fast offline unit pass (~2 s, skipping multi-page OCR integration tests):

```bash
uv run pytest tests/test_hardware.py tests/test_schema.py tests/test_pdf_loader.py \
  tests/test_models_export_viz.py tests/test_preprocess.py tests/test_cv_tables.py \
  tests/test_backends.py tests/test_languages.py -k "not live and not cli_languages"
```

If you touch OCR language detection, RTL handling, or table merging, also run the static E2E cell-by-cell validators (requires locally installed language models):

```bash
uv run --extra rtl python scripts/validate_all_languages_e2e.py   # all 51 languages
uv run --extra rtl python scripts/validate_scenarios_e2e.py       # 16 scanned/digital/hybrid PDFs
uv run --extra rtl python scripts/validate_scenarios_e2e.py --workers 2
```

## Repo Layout

- `src/pdf_table_extractor/` — Core package (`pipeline.py`, `pdf_loader.py`, `preprocess.py`, `cv_tables.py`, `schema.py`, `backends/opencv_backend.py`, `languages.py`, `hardware.py`, `exporter.py`, `debug_viz.py`, `cli.py`).
- `tests/` — Unit, CLI, multi-worker ordering, real-PDF golden tests, and E2E OCR suites.
- `tests/fixtures/scanned_languages/` & `tests/fixtures/scanned_scenarios/` — Static scanned, digital, and hybrid PDF fixtures with cell-by-cell `manifest.json` ground truth (excluded from PyPI builds).
- `scripts/` — Deterministic fixture generators (`generate_language_scan_fixtures.py`, `generate_scenario_scan_fixtures.py`) and E2E cell-by-cell validators.
- `samples/` & `tests/expected/` — Public sample PDFs and golden CSV outputs (`tests/test_real_pdfs.py` checks every PDF in `samples/`).
- `benchmarks/benchmark.py` — Per-stage CPU and GPU latency benchmarks.

## PR Guidelines

1. Keep PRs focused on one fix or feature.
2. Add or update tests for what you change (including golden CSVs if you add a file to `samples/`).
3. Keep `mypy --strict src`, `mypy tests`, and Ruff (`line-length = 100`, target Python `3.11+`) green.
4. Update `README.md`, `docs/`, and `CHANGELOG.md` for any user-facing flag, API, or behavior change.

## Reporting Bugs

Open an issue at https://github.com/vitali84/pdf-to-csv-table-extactor/issues and include:
- Output of `pdf2csv-tables doctor`
- The CLI command or minimal Python snippet you ran
- Whether the PDF is digital vector, scanned image-only, or hybrid/stamped (plus a redacted sample page if you can share one)
