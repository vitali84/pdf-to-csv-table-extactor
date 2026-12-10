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

- **No telemetry or external API calls:** Documents never leave the host. Network requests happen only when downloading uncached RapidOCR models (first use or `pdf2csv-tables languages install`) or uncached base visual layout/orientation ONNX models (`pp_lcnet_doc_ori.onnx` and `docling_layout_egret_medium.onnx`, first non-digital-fast-path use or `pdf2csv-tables layout install`). `--lang auto` probes only locally installed OCR models and never triggers network downloads during extraction.
- **Verified ONNX downloads & offline mode:** Base layout/orientation model downloads (and the built-in Hebrew OCR model) enforce HTTPS URLs (rejecting HTTPS→HTTP redirect downgrades), streaming byte caps (`16 MiB` for `doc_ori`, `96 MiB` for `egret-medium`), atomic `.part` staging, and pinned SHA-256 checksum verification before replacing target files (cleaning `.part` files on any failure). Set `PDF2CSV_OFFLINE=1` to forbid runtime layout model downloads, override model paths via `PDF2CSV_LAYOUT_MODEL` / `PDF2CSV_ORI_MODEL`, or use the Docker images (`PREWARM_LAYOUT=1`) for 100% air-gapped execution.
- **Resource bounds:** Enforces configurable `max_pages`, `max_page_pixels`, `max_total_pixels`, and `max_image_dimension` (default `3200 px`) limits against oversized inputs and decompression bombs.
- **CSV formula escaping (CWE-1236):** Optional `formula_guard="non_numeric"` or `"strict"` (CLI `--sanitize-formulas`) prefixes formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`, including cell-reference lookalikes like `-EUR100` and `-$A$1`) while keeping plain signed global numbers and currencies unprefixed in `"non_numeric"` mode.
- **Language pack validation:** Installing `.zip` or folder language packs enforces Zip-Slip path containment, rejects POSIX symlinks, validates `language.json` relative paths (`strict_base_dir=True`), checks pack codes and `LangRec` names, and performs atomic directory swaps.
- **Supply chain:** PyPI distributions are built and published from GitHub Actions using PyPI Trusted Publishing (OIDC) with PEP 740 attestations.
