# Contributing to `pdf-to-csv-table-extractor`

Bug reports, performance fixes, sample PDFs, language packs, and documentation updates are welcome.

Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md) before opening an issue or PR.

## Local Setup

This project uses [`uv`](https://docs.astral.sh/uv/) and supports Python 3.11–3.14 (default dev environment is Python 3.14):

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extactor.git
cd pdf-to-csv-table-extactor
uv sync --extra dev --extra rtl
```

## Running Tests & Checks

Before opening a PR, run the checks from `.github/workflows/ci.yml`:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run mypy tests
uv run pytest --cov=pdf_table_extractor --cov-report=term-missing
```

Fast offline unit pass (~3–5 s, skipping multi-page OCR integration tests):

```bash
PDF2CSV_OFFLINE=1 uv run pytest tests/test_hardware.py tests/test_schema.py tests/test_pdf_loader.py \
  tests/test_models_export_viz.py tests/test_preprocess.py tests/test_cv_tables.py \
  tests/test_backends.py tests/test_languages.py tests/test_layout.py \
  -k "not live and not cli_languages"
```

If you change OCR language detection, RTL handling, or table merging, also run the static E2E cell-by-cell validators (requires locally installed language models):

```bash
uv run --extra rtl python scripts/validate_all_languages_e2e.py   # all 51 languages
uv run --extra rtl python scripts/validate_scenarios_e2e.py       # 16 scanned/digital/hybrid PDFs
uv run --extra rtl python scripts/validate_scenarios_e2e.py --workers 2
```

## Repo Layout

- `src/pdf_table_extractor/` — Core package (`pipeline.py`, `models.py`, `layout.py`, `pdf_loader.py`, `preprocess.py`, `cv_tables.py`, `schema.py`, `backends/opencv_backend.py`, `languages.py`, `hardware.py`, `exporter.py`, `debug_viz.py`, `cli.py`).
- `tests/` — Unit, offline layout (`test_layout.py`), live layout E2E (`test_layout_e2e.py`), CLI, multi-worker ordering, real-PDF golden tests, and E2E OCR suites.
- `tests/fixtures/` — Static scanned, digital, hybrid, feature-E2E, and layout-E2E PDF/image fixtures (`scanned_languages/`, `scanned_scenarios/`, `feature_e2e/`, `layout_e2e/`) with `manifest.json` ground truth (excluded from PyPI builds).
- `scripts/` — Static E2E cell-by-cell validators (`validate_all_languages_e2e.py`, `validate_scenarios_e2e.py`), layout fixture generator (`generate_layout_e2e_fixtures.py`), and reproducible ONNX export/quantization script (`export_egret_onnx.py`).
- `samples/` & `tests/expected/` — Public sample PDFs and golden CSV outputs (`tests/test_real_pdfs.py` checks every PDF in `samples/`).
- `benchmarks/benchmark.py` — Per-stage CPU and GPU latency benchmarks.

## PR Guidelines

1. Keep PRs scoped to one fix or feature.
2. Add or update tests for what you change (including golden CSVs when adding a file to `samples/`).
3. Keep `mypy --strict src`, `mypy tests`, and Ruff (`line-length = 100`, target Python `3.11+`) green.
4. Update `README.md`, `docs/`, and `CHANGELOG.md` for user-facing flag, API, or behavior changes.

## Reporting Bugs

Open an issue at https://github.com/vitali84/pdf-to-csv-table-extactor/issues and include:
- Output of `pdf2csv-tables doctor`
- The CLI command or minimal Python snippet you ran
- Whether the PDF is digital vector, scanned image-only, or hybrid/stamped (plus a redacted sample page if possible)
