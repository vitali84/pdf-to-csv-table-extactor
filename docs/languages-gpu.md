# Languages & GPU Acceleration

## Built-In OCR Languages

OCR defaults to English (`en`). Built-in packs cover **51 languages** across 15 RapidOCR script models plus built-in Hebrew (along with ~40 regional aliases):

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

You can browse the full searchable table at [TableCSV 51 OCR Languages](https://tablecsv.com/languages).

### Auto-Detection (`--lang auto`)

Pass `--lang auto` (or `ExtractionConfig(ocr_lang="auto")`) when you don't know the document's language ahead of time:

1. The first pass runs `PP-OCRv6`, which already covers English, Latin languages, Chinese, and Japanese with zero extra overhead.
2. If recognition confidence is low, it probes only the non-v6 script packs **already installed locally** (never downloading models behind your back).
3. You can pass `ocr_lang_hint="he"` (or `"ru"`, `"ar"`, etc.) in Python to test a likely script first and short-circuit early.
4. On multi-page scans that start with a cover page, blank page, or numeric-only table, locking is deferred until the first text-bearing table page, then reused across the rest of the document.

### Managing Language Packs

```bash
# Pre-download models for offline use or --lang auto
pdf2csv-tables languages install de ru he ar ja

# Add a custom ONNX model + character dict
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt

# Check where models are stored (override with --lang-dir or PDF2CSV_LANG_DIR)
pdf2csv-tables languages
```

Third-party Python packages can also register language packs via the `pdf_table_extractor.languages` entry-point group.

---

## GPU Acceleration

Digital PDFs already run in milliseconds on CPU via the native PDF text layer. GPU acceleration helps with **scanned PDFs, image folders, and `--text-source ocr`**, where OCR takes most of the time (~1.3×–2.1× faster than tuned multi-core CPU, and ~3×–6× faster than single-core CPU).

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

Make sure your user belongs to the `render` and `video` groups (`sudo usermod -aG render,video "$USER"`). The very first run on a new AMD GPU spends ~15–20 s compiling MIOpen kernels into `~/.config/miopen/`; subsequent runs reuse the cache.

### Docker (`cpu`, `cuda`, `rocm`)

```bash
docker build --target cpu  -t pdf2csv-tables:cpu  .
docker build --target cuda -t pdf2csv-tables:cuda .
docker build --target rocm -t pdf2csv-tables:rocm .
```
