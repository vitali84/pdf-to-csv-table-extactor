# CLI Usage

Installing the package provides three equivalent entry points: `pdf2csv-tables`, `pdf-table-extractor`, and `pdf-to-csv-table-extractor`.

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

# Fail loudly (exit code 3) if OCR drops bordered grid rows or quality gates fire
pdf2csv-tables extract scanned_ledger.pdf --lang auto --strict -o output/

# Treat multiple image arguments as separate documents instead of pages of one doc
pdf2csv-tables extract page1.png page2.png --separate-images -o output/
```

## Extract Flags

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `-o, --output-dir` | `./output` | Where to write CSV files and `manifest.json` |
| `--pages` | all | 1-indexed page ranges, e.g. `1-3,5,8-10` |
| `--text-source` | `auto` | `auto` (native PDF text + OCR fallback), `ocr` (always RapidOCR), or `native` |
| `--pdf-mode` | `render` | `render` (PDFium page render) or `embedded` (extract raw scan images) |
| `--merge` | `schema` | `schema` (one CSV per matching table), `none` (one per table), or `all` (one combined CSV) |
| `--keep-repeated-headers` | `false` | Keep repeated header rows on continuation pages instead of stripping them |
| `--borderless / --no-borderless` | `true` | Enable or disable whitespace-aligned borderless table detection |
| `--auto-rotate / --no-auto-rotate` | `true` | Detect and correct per-page 90°/180°/270° rotated scans before OCR (re-checks deskew once upright) |
| `--deskew / --no-deskew` | `true` | Straighten tilted scans before grid detection |
| `--denoise` | `false` | Mild edge-preserving denoise for noisy photocopies |
| `--max-image-dim` | `3200` | Proportionally downscale oversized raw raster images to this longest-side pixel cap (`0` disables; otherwise `>= 256`) |
| `--implicit-rows / --no-implicit-rows` | `true` | Split tall unruled bands inside bordered tables into separate rows |
| `--min-confidence` | `40` | Drop OCR tokens below this confidence percentage (`0–100`) |
| `-j, --workers` | `0` | Parallel CPU page workers (`0` = auto, `1` = sequential). Page order is always preserved before merging. |
| `-l, --lang` | `en` | OCR language (`auto`, `en`, `de`, `ru`, `ru+en`, `he`, `ar`, `ja`, or a custom pack code) |
| `--lang-dir` | user cache | Custom directory for downloaded and user-added language packs (`PDF2CSV_LANG_DIR`) |
| `-d, --device` | `auto` | `auto`, `cpu`, `cuda`, or `rocm` (also `--gpu-id`, `--strict-device`) |
| `--delimiter` | `,` | CSV field delimiter: `,`, `;`, `tab` (`\t`), or `|` |
| `--normalize-numbers` | `none` | Numeric formatting for CSV exports: `none` (verbatim) or `european` (`1.234,56` / `-45,00 €` → `1234.56` / `-45.00 €`) |
| `--zip` | `false` | Bundle all exported CSVs and the manifest into a `.zip` file |
| `--utf8-bom` | `false` | Add a UTF-8 BOM so Microsoft Excel detects non-ASCII text properly |
| `--sanitize-formulas` | `none` | CSV formula injection guard (CWE-1236): `none`, `non_numeric` (preserves signed global numbers/currencies), or `strict` |
| `--manifest / --no-manifest` | `true` | Write `<stem>_manifest.json` alongside exported CSVs |
| `--strict` | `false` | Fail loudly (exit code `3`) if OCR quality or geometry verification gates fire |
| `--debug-dir` | none | Write annotated PNG overlays showing detected grids, headers, and group colors |

## Exit Codes

| Code | Meaning |
| :--- | :--- |
| `0` | Extraction completed cleanly |
| `1` | Runtime or backend initialization error |
| `2` | Invalid CLI argument or input validation error |
| `3` | `--strict` verification gate failed (dropped bordered-grid OCR rows, low cell fill ratio, low mean OCR confidence, or 0 tables on a non-empty document) |

## Environment Variables

- `PDF2CSV_LANG` — default value for `--lang`
- `PDF2CSV_LANG_DIR` — default directory for cached and custom language packs
- `PDF2CSV_WORKERS` — default worker count for `--workers`

## Diagnostics & Languages

```bash
# Check Python version, ONNX Runtime providers, GPU status, and installed languages
pdf2csv-tables doctor

# List, pre-download, add custom ONNX packs, or remove languages
pdf2csv-tables languages
pdf2csv-tables languages install de ru he ar ja
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt
pdf2csv-tables languages remove hy
```
