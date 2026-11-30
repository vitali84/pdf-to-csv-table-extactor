# CLI Usage

Installing `pdf-to-csv-table-extractor` provides three equivalent CLI commands: `pdf2csv-tables`, `pdf-table-extractor`, and `pdf-to-csv-table-extractor`.

## Extracting Tables

```bash
# Single PDF (digital, scanned, or hybrid/stamped)
pdf2csv-tables extract report.pdf -o output/

# Single image or multi-frame TIFF
pdf2csv-tables extract scan_page.png -o output/

# Folder of images (naturally sorted and merged across pages)
pdf2csv-tables extract ./monthly_scans/ -o output/ --zip --utf8-bom

# Multiple images processed separately
pdf2csv-tables extract page1.png page2.png --separate-images -o output/
```

## Key Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output-dir` | `./output` | Destination directory for exported CSVs and manifest |
| `--pages` | all | 1-indexed page ranges (e.g. `1-3,5,8-10`) |
| `--text-source` | `auto` | `auto` (native PDF text + OCR fallback), `ocr`, or `native` |
| `--pdf-mode` | `render` | `render` (full PDFium render) or `embedded` (raw scan extraction) |
| `--merge` | `schema` | `schema` (one CSV per schema), `none`, or `all` |
| `--keep-repeated-headers` | `false` | Preserve repeated header rows on continuation pages |
| `--borderless / --no-borderless` | `true` | Enable/disable whitespace-aligned borderless table detection |
| `--deskew / --no-deskew` | `true` | Auto-deskew tilted scans |
| `--denoise` | `false` | Edge-preserving bilateral denoise for noisy scans |
| `--implicit-rows / --no-implicit-rows` | `true` | Split tall unruled visual bands into individual rows |
| `-j, --workers` | `0` | Parallel CPU page workers (`0` = auto, `1` = sequential) |
| `--lang` | `en` | OCR language(s) (e.g. `de`, `ru+en`, `ja`, or custom pack code) |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `rocm` (`--gpu-id`, `--strict-device`) |
| `--zip` | `false` | Also write a `.zip` archive of all CSVs + manifest |
| `--utf8-bom` | `false` | Prefix UTF-8 BOM for Microsoft Excel compatibility |
| `--sanitize-formulas` | `none` | CWE-1236 CSV formula protection: `none`, `non_numeric`, or `strict` |
| `--debug-dir` | none | Render bounding-box overlay PNGs for visual inspection |

## Diagnostics & Language Management

```bash
# Inspect Python, ONNX Runtime providers, GPU readiness, and cached languages
pdf2csv-tables doctor

# List, pre-download, add custom ONNX packs, or remove RapidOCR languages
pdf2csv-tables languages
pdf2csv-tables languages install de ru ja
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt
pdf2csv-tables languages remove hy
```
