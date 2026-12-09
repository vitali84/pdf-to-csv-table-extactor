# Languages & GPU Acceleration

## Built-In OCR Languages

OCR defaults to English (`en`). Built-in packs cover 51 languages across 15 RapidOCR script models plus built-in Hebrew (along with ~40 regional aliases):

| Script group | Built-in language codes | Notes |
| :--- | :--- | :--- |
| English & Global Latin | `en`, `latin`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `ms`, `tl`, `sw`, `uz`, `az`, `af`, `ca`, `hr` | Handled by default `PP-OCRv6` in one pass |
| Chinese & Japanese | `zh`, `zh_tw`, `ja` | Handled by default `PP-OCRv6` in one pass |
| Cyrillic & East Slavic | `cyrillic`, `ru`, `uk`, `bg`, `sr`, `be`, `eslav` | Dedicated Cyrillic/East Slavic recognition models |
| Arabic script (RTL) | `ar`, `fa`, `ur` | Requires `pip install "pdf-to-csv-table-extractor[rtl]"` |
| Hebrew (RTL) | `he` | Built-in Apache-2.0 [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew) SVTRv2 INT8 CTC model; outputs logical Unicode directly (no `[rtl]` extra needed) |
| Korean | `ko` | Dedicated Hangul model |
| Devanagari | `devanagari`, `hi`, `mr`, `ne` | Dedicated Devanagari model |
| Other scripts | `th` (Thai), `el` (Greek), `ta` (Tamil), `te` (Telugu), `ka` (Kannada) | Dedicated per-script recognition models |

Full searchable list: [tablecsv.com/languages](https://tablecsv.com/languages).

### Auto-Detection (`--lang auto`)

Pass `--lang auto` (or `ExtractionConfig(ocr_lang="auto")`) when the document language is unknown:

1. The first pass runs `PP-OCRv6`, covering English, Latin languages, Chinese, and Japanese.
2. If recognition confidence is low, it probes only the non-v6 script packs already installed locally (never downloading models during extraction).
3. Pass `ocr_lang_hint="he"` (or `"ru"`, `"ar"`, etc.) in Python to test a likely script first and short-circuit early.
4. On multi-page scans starting with a cover page, blank page, or numeric-only table, locking waits until the first text-bearing table page, then reuses the winner on the rest of the document.

### Managing Language Packs

```bash
# Pre-download models for offline use or --lang auto
pdf2csv-tables languages install de ru he ar ja

# For offline ROCm PyTorch HIP runs, pre-download both ONNX and Torch weights
pdf2csv-tables languages install de ru --engine both

# Add a custom ONNX model + character dict
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt

# Check where models are stored (override with --lang-dir or PDF2CSV_LANG_DIR)
pdf2csv-tables languages
```

Third-party packages can register language packs via the `pdf_table_extractor.languages` entry-point group.

## GPU Acceleration

Digital PDFs run in milliseconds on CPU via the native PDF text layer. GPU acceleration matters for scanned PDFs, image folders, and `--text-source ocr`, where OCR accounts for most of runtime (~1.2×–2.0× total speedup over multi-core CPU; up to ~2.1× on the OCR stage).

### NVIDIA CUDA

Swap CPU `onnxruntime` for `onnxruntime-gpu` after installing:

```bash
pip install pdf-to-csv-table-extractor
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu>=1.18.0"
pdf2csv-tables doctor
```

### AMD ROCm (Linux)

Install PyTorch for your ROCm version (activates RapidOCR's PyTorch HIP engine) or `onnxruntime-migraphx`:

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm7.1
pdf2csv-tables doctor
```

Make sure your user is in the `render` and `video` groups (`sudo usermod -aG render,video "$USER"`). The first run on an AMD GPU spends ~15–20 s compiling MIOpen kernels into `~/.config/miopen/`; later runs reuse the cache.

### Docker (`cpu`, `cuda`, `rocm`)

```bash
docker build --target cpu  -t pdf2csv-tables:cpu  .
docker build --target cuda -t pdf2csv-tables:cuda .
docker build --target rocm -t pdf2csv-tables:rocm .
```
