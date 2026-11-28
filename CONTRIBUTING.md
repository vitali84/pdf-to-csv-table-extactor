# Contributing to `pdf-to-csv-table-extractor`

Thank you for your interest in contributing! Bug reports, performance improvements, new golden PDF test cases, language pack integrations, and documentation improvements are all welcome.

Please review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md) before participating.

## Development Setup

We use [`uv`](https://docs.astral.sh/uv/) for dependency management and Python 3.11–3.14 compatibility (default dev environment: Python 3.14).

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extactor.git
cd pdf-to-csv-table-extactor
uv sync --extra dev
```

## Running Checks & Tests

Before opening a pull request, run the full local quality gate (matching `.github/workflows/ci.yml`):

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src
uv run mypy tests
uv run pytest --cov=pdf_table_extractor --cov-report=term-missing
```

To run the fast offline unit suite (~2 seconds, without multi-page OCR integration tests):

```bash
uv run pytest tests/test_hardware.py tests/test_schema.py tests/test_pdf_loader.py \
  tests/test_models_export_viz.py tests/test_preprocess.py tests/test_cv_tables.py \
  tests/test_backends.py tests/test_languages.py -k "not live and not cli_languages"
```

## Project Layout

- `src/pdf_table_extractor/` — Core package (`pipeline.py`, `pdf_loader.py`, `preprocess.py`, `cv_tables.py`, `schema.py`, `backends/opencv_backend.py`, `languages.py`, `hardware.py`, `exporter.py`, `debug_viz.py`, `cli.py`).
- `tests/` — Unit, CLI, E2E, and real-PDF golden-result integration tests.
- `samples/` & `tests/expected/` — Public sample PDFs and audited golden CSV fixtures (`tests/test_real_pdfs.py` enforces coverage for every PDF in `samples/`).
- `benchmarks/benchmark.py` — Reproducible per-stage latency and DPI benchmarks.

## Pull Request Guidelines

1. Keep PRs focused on a single bug fix or feature.
2. Add or update unit/integration tests covering your changes (including golden CSV expectations if adding a new sample PDF to `samples/`).
3. Maintain strict typing (`mypy --strict src` and `mypy tests`) and Ruff formatting (`line-length = 100`, target Python `3.11+`).
4. Update `README.md` and `CHANGELOG.md` when adding user-facing flags, API methods, or behavior changes.

## Reporting Bugs

Open an issue at https://github.com/vitali84/pdf-to-csv-table-extactor/issues and include:
- Output of `pdf2csv-tables doctor`
- Exact CLI command or minimal Python snippet
- Whether the PDF is digital vector, scanned image-only, or hybrid/stamped (and a redacted sample page if possible)
