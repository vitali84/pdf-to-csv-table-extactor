# CLI Usage

Installing the package provides three equivalent commands: `pdf2csv-tables`, `pdf-table-extractor`, and `pdf-to-csv-table-extractor`. Check the installed version with `pdf2csv-tables -V` (`--version`).

## Common Commands

```bash
# Single PDF (digital, scanned, or hybrid/stamped)
pdf2csv-tables extract report.pdf -o output/

# Scanned PDF with automatic script detection across locally installed models
pdf2csv-tables extract scan.pdf --lang auto -o output/

# Single image or multi-frame TIFF
pdf2csv-tables extract scan_page.png -o output/

# Folder of scans (naturally sorted and merged across pages)
pdf2csv-tables extract ./monthly_scans/ -o output/ --zip --utf8-bom

# European Excel CSV (semicolon delimiter + dot-decimal normalization + UTF-8 BOM)
pdf2csv-tables extract rechnung.pdf --delimiter ";" --normalize-numbers european --utf8-bom -o output/

# Exit with code 3 if OCR drops bordered rows or fails quality thresholds
pdf2csv-tables extract scanned_ledger.pdf --lang auto --strict -o output/

# Treat multiple image arguments as separate documents instead of pages of one doc
pdf2csv-tables extract page1.png page2.png --separate-images -o output/
```

## Extract Flags

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `-o, --output-dir` | `./output` | Directory for CSV files and `<stem>_manifest.json` |
| `--pages` | all | 1-indexed page ranges, e.g. `1-3,5,8-10` |
| `--text-source` | `auto` | `auto` (native PDF text + OCR fallback), `ocr` (always RapidOCR), or `native` |
| `--layout` | `auto` | `auto` (skip visual ONNX layout on clean pure-digital bordered pages) or `always` (run on all non-blank pages) |
| `--pdf-mode` | `render` | `render` (PDFium page render) or `embedded` (extract raw scan images) |
| `--fallback-render / --no-fallback-render` | `true` | Fall back to page rendering if `--pdf-mode embedded` encounters vector pages |
| `--dpi` | `250` | Render DPI for PDF pages (`72–600`) |
| `--separate-images` | `false` | Treat multiple image arguments as independent documents instead of pages of one document |
| `-m, --merge` | `schema` | `schema` (one CSV per matching table), `none` (one per table), or `all` (one combined CSV) |
| `--deduplicate-headers / --keep-repeated-headers` | `true` | Strip or keep repeated header rows on continuation pages |
| `--header-similarity` | `0.85` | Fuzzy header similarity threshold (`0.0–1.0`) for matching tables across pages |
| `--borderless / --no-borderless` | `true` | Enable or disable whitespace-aligned borderless table detection |
| `--auto-rotate / --no-auto-rotate` | `true` | Detect and correct per-page 90°/180°/270° rotated scans before deskew via `PP-LCNet_x1_0_doc_ori` (with OCR orientation fallback when confidence `< 0.70`) |
| `--deskew / --no-deskew` | `true` | Straighten tilted scans before grid detection |
| `--denoise / --no-denoise` | `false` | Mild edge-preserving denoise for noisy photocopies |
| `--max-image-dim` | `3200` | Proportionally downscale oversized raw raster images to this longest-side pixel cap (`0` disables; otherwise `>= 256`) |
| `--implicit-rows / --no-implicit-rows` | `true` | Split tall unruled bands inside bordered tables into separate rows |
| `--min-confidence` | `40` | Drop OCR tokens below this confidence percentage (`0–100`) |
| `-j, --workers` | `0` | Parallel CPU page workers (`0` = auto, `1` = sequential). Page order is preserved before merging. |
| `-l, --lang` | `en` | OCR language (`auto`, `en`, `de`, `ru`, `he`, `ar`, `ja`, or a custom pack code) |
| `--lang-dir` | user cache | Custom directory for cached language packs and `<lang_dir>/layout/` ONNX models (`PDF2CSV_LANG_DIR`) |
| `-d, --device` | `auto` | `auto`, `cpu`, `cuda`, or `rocm` |
| `--gpu-id` | `0` | GPU index to target for CUDA / ROCm |
| `--strict-device` | `false` | Fail instead of falling back to CPU if the requested GPU is unavailable |
| `--delimiter` | `,` | CSV field delimiter: `,`, `;`, `tab` (`\t`), or `|` |
| `--normalize-numbers` | `none` | Numeric formatting for CSV exports: `none` (verbatim) or `european` (`1.234,56` / `-45,00 €` → `1234.56` / `-45.00 €`) |
| `--zip` | `false` | Bundle exported CSVs and the manifest into a `.zip` file |
| `--utf8-bom` | `false` | Prepend a UTF-8 BOM so Microsoft Excel detects non-ASCII text |
| `--sanitize-formulas` | `none` | CSV formula escaping (CWE-1236): `none`, `non_numeric` (keeps signed global numbers/currencies unprefixed), or `strict` |
| `--manifest / --no-manifest` | `true` | Write `<stem>_manifest.json` alongside exported CSVs |
| `--strict` | `false` | Exit with code `3` when OCR quality or bordered-grid verification checks fail |
| `--debug-dir` | none | Write annotated PNG overlays showing detected grids, headers, and group colors |

## Exit Codes

| Code | Meaning |
| :--- | :--- |
| `0` | Extraction succeeded |
| `1` | Runtime, input, or backend initialization error |
| `2` | Invalid CLI argument or option value |
| `3` | `--strict` verification failed (dropped bordered-grid OCR rows, low cell fill ratio, low mean OCR confidence, or 0 tables on a non-empty document) |

## Environment Variables

- `PDF2CSV_LAYOUT` — default value for `--layout` (`auto` or `always`)
- `PDF2CSV_LAYOUT_MODEL` — custom path to `docling_layout_egret_medium.onnx`
- `PDF2CSV_ORI_MODEL` — custom path to `pp_lcnet_doc_ori.onnx`
- `PDF2CSV_OFFLINE` — set to `1`/`true`/`yes` to forbid automatic downloads of uncached layout/orientation models
- `PDF2CSV_LANG` — default value for `--lang`
- `PDF2CSV_LANG_DIR` — default directory for cached language packs and `<lang_dir>/layout/` models
- `PDF2CSV_WORKERS` — default worker count for `--workers`

## Diagnostics, Layout Models & Languages

```bash
# Check Python version, ONNX providers, GPU status, layout models & installed languages
pdf2csv-tables doctor

# Inspect, pre-download (SHA-256 verified), or remove visual layout & orientation ONNX models
pdf2csv-tables layout
pdf2csv-tables layout status
pdf2csv-tables layout install
pdf2csv-tables layout install --variant all --force --lang-dir /opt/languages
pdf2csv-tables layout remove

# List, pre-download (use --engine onnx|torch|both for ROCm PyTorch weights), add, or remove languages
pdf2csv-tables languages
pdf2csv-tables languages install de ru he ar ja
pdf2csv-tables languages install de ru --engine both
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt
pdf2csv-tables languages remove hy
```
