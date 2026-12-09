# Security Policy

## Supported Versions

Security fixes are released for the latest minor version on the current major release line:

| Version | Supported |
| :--- | :---: |
| `1.x` | Yes |
| Legacy `pdf-to-csv-cv.py` script (`< 1.0`) | No |

## Reporting a Vulnerability

Do not open public GitHub issues for security vulnerabilities. Report them privately via GitHub Security Advisories:

- Private advisory: https://github.com/vitali84/pdf-to-csv-table-extactor/security/advisories/new

Include:
- A description of the vulnerability and its impact.
- Minimal reproduction steps or a redacted sample input.
- Affected package version, Python version, OS, and execution mode (`auto`, `ocr`, `native`, or custom language pack).

### Response Process

- **Acknowledgment:** Within 3 business days.
- **Triage & fix:** Confirmed vulnerabilities are patched and released on PyPI.
- **Disclosure:** Coordinated after a fixed release is available on PyPI.

## Security Model

`pdf-to-csv-table-extractor` runs locally and offline:

- **No telemetry or external API calls:** Documents never leave the host. Network requests happen only when downloading an uncached RapidOCR model on first use or via `pdf2csv-tables languages install`. `--lang auto` probes only locally installed models and never triggers network downloads during extraction; the built-in Hebrew model verifies SHA-256 checksums on install.
- **Resource bounds:** Enforces configurable `max_pages`, `max_page_pixels`, `max_total_pixels`, and `max_image_dimension` (default `3200 px`) limits against oversized inputs and decompression bombs.
- **CSV formula escaping (CWE-1236):** Optional `formula_guard="non_numeric"` or `"strict"` (CLI `--sanitize-formulas`) prefixes formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`, including cell-reference lookalikes like `-EUR100` and `-$A$1`) while keeping plain signed global numbers and currencies unprefixed in `"non_numeric"` mode.
- **Language pack validation:** Installing `.zip` or folder language packs enforces Zip-Slip path containment, rejects POSIX symlinks, validates `language.json` relative paths (`strict_base_dir=True`), checks pack codes and `LangRec` names, and performs atomic directory swaps.
- **Supply chain:** PyPI distributions are built and published from GitHub Actions using PyPI Trusted Publishing (OIDC) with PEP 740 attestations.
