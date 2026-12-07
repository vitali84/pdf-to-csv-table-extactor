# Security Policy

## Supported Versions

Security fixes are provided for the latest minor release on the current major version line:

| Version | Supported |
| :--- | :---: |
| `1.x` | :white_check_mark: |
| Legacy `pdf-to-csv-cv.py` script (`< 1.0`) | :x: |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately using GitHub Security Advisories:

- **Private Advisory:** https://github.com/vitali84/pdf-to-csv-table-extactor/security/advisories/new

Please include:
- A clear description of the vulnerability and its potential impact.
- Minimal reproduction steps or a sample input (redacted if sensitive).
- Affected package version, Python version, OS, and execution mode (`auto`, `ocr`, `native`, or custom language pack).

### What to Expect

- **Acknowledgment:** Within 3 business days.
- **Triage & Fix:** Confirmed vulnerabilities are prioritized and patched in a new PyPI release published via OIDC Trusted Publishing (PEP 740).
- **Disclosure:** Coordinated disclosure once a fix is released on PyPI.

## Security Model & Hardening

`pdf-to-csv-table-extractor` is designed for **100% local, offline document processing**:

- **No telemetry or external API calls:** Documents never leave your machine. Network access happens only when downloading an uncached RapidOCR model on first use or explicitly via `pdf2csv-tables languages install`. `--lang auto` probes only locally installed models and never downloads behind your back, and the built-in Hebrew model verifies SHA-256 checksums on install.
- **Resource & spreadsheet safety:** Enforces configurable `max_pages`, `max_page_pixels`, `max_total_pixels`, and `max_image_dimension` (default `3200 px`) bounds against oversized inputs and decompression bombs. Optional CWE-1236 CSV formula protection (`formula_guard="non_numeric"` or `"strict"`, CLI `--sanitize-formulas`) neutralizes dangerous formula cells (`=`, `+`, `-`, `@`, `\t`, `\r`, including spreadsheet cell-reference lookalikes like `-EUR100` and `-$A$1`) while preserving plain signed global numbers and currencies in `"non_numeric"` mode.
- **Untrusted language pack protections:** Installing `.zip` or folder language packs enforces Zip-Slip path containment, rejects POSIX symlinks, validates `language.json` relative paths (`strict_base_dir=True`), validates pack codes and `LangRec` names, and performs atomic directory swaps.
- **Supply chain integrity:** PyPI distributions are built and published directly from GitHub Actions using PyPI Trusted Publishing (OIDC) with PEP 740 attestations.
