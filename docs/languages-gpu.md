# Languages & GPU Acceleration

## Built-In OCR Languages

OCR defaults to English (`en`). Built-in packs cover 51 languages across 15 RapidOCR script models plus built-in Hebrew (along with ~40 regional aliases):

| Script group | Built-in language codes | Notes |
| :--- | :--- | :--- |
| English & Named Latin | `en`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `ms`, `tl`, `sw`, `uz`, `az`, `af`, `ca`, `hr` | Routed directly to `PP-OCRv6` (`PP-OCRv6_rec_small`) in both `--lang auto` and explicit `--lang <code>` modes (no separate model download beyond `en`) |
| Latin (legacy / regional aliases) | `latin` (aliases: `sk`, `sl`, `lt`, `lv`, `et`, `is`, …) | Dedicated RapidOCR `LATIN` (`latin_PP-OCRv5`) model retained for explicit `--lang latin` and regional aliases |
| Chinese & Japanese | `zh`, `zh_tw`, `ja` | Handled by default `PP-OCRv6` in one pass |
| Cyrillic & East Slavic | `cyrillic`, `ru`, `uk`, `bg`, `sr`, `be`, `eslav` | Dedicated Cyrillic/East Slavic recognition models |
| Arabic script (RTL) | `ar`, `fa`, `ur` | Requires `pip install "pdf-to-csv-table-extractor[rtl]"` |
| Hebrew (RTL) | `he` | Built-in SVTRv2 INT8 CTC model; outputs logical Unicode directly (no `[rtl]` extra needed) |
| Korean | `ko` | Dedicated Hangul model |
| Devanagari | `devanagari`, `hi`, `mr`, `ne` | Dedicated Devanagari model |
| Other scripts | `th` (Thai), `el` (Greek), `ta` (Tamil), `te` (Telugu), `ka` (Kannada) | Dedicated per-script recognition models |

Full searchable list: [tablecsv.com/languages](https://tablecsv.com/languages).

### Auto-Detection (`--lang auto`)

Pass `--lang auto` (or `ExtractionConfig(ocr_lang="auto")`) when the document language is unknown:

1. The first pass runs `PP-OCRv6`, covering English, Latin languages, Chinese, and Japanese.
2. If recognition confidence is low, it probes only the non-v6 script packs already installed locally (never downloading models during extraction).
3. Pass `ocr_lang_hint="he"` (or `"ru"`, `"ar"`, etc.) in Python to test a likely script first and short-circuit early.
4. On multi-page scans starting with a cover page, blank page, numeric-only table, or severely degraded/upside-down page (where candidate packs fail to clear credible confidence across the low-v6 crops), locking waits until the first clean text-bearing table page, then reuses the winner on the rest of the document.

### Managing Layout Models & Language Packs

```bash
# Pre-download & SHA-256 verify base visual layout + orientation ONNX models
# (--variant auto installs CPU INT8, plus GPU FP32 if a GPU ONNX provider is installed)
pdf2csv-tables layout install
pdf2csv-tables layout install --variant all
pdf2csv-tables layout status

# Pre-download OCR models for offline use or --lang auto
pdf2csv-tables languages install de ru he ar ja

# For offline ROCm PyTorch HIP runs, pre-download both ONNX and Torch weights
pdf2csv-tables languages install de ru --engine both

# Add a custom ONNX model + character dict
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt

# Check where models are stored (override with --lang-dir or PDF2CSV_LANG_DIR)
pdf2csv-tables languages
```

Base orientation and visual layout ONNX models (CPU INT8 and GPU FP32 variants) cache under `<lang_dir>/layout/` (overridable via `PDF2CSV_ORI_MODEL` / `PDF2CSV_LAYOUT_MODEL`, with `PDF2CSV_OFFLINE=1` forbidding runtime downloads). Third-party packages can register language packs via the `pdf_table_extractor.languages` entry-point group.

## GPU Acceleration

Digital PDFs run in milliseconds on CPU via the native PDF text layer (`layout="auto"` skips layout ONNX with `0 ms` overhead on clean bordered pages). GPU acceleration matters for scanned PDFs, image folders, and `--text-source ocr`, where OCR accounts for most of runtime (~1.2×–2.4× total speedup over multi-core CPU; up to ~2.6× on the OCR stage).

Layout model selection & execution providers:
- The ONNX document orientation classifier (`~1 ms`) always runs on `CPUExecutionProvider`.
- The ONNX visual layout detector automatically selects **Conv-INT8 (`reduce_range=True`, 40.4 MB)** on `CPUExecutionProvider` (fast across x86-64 VNNI, non-VNNI AVX2, and ARM64) and **native FP32 (78.5 MB)** on `CUDAExecutionProvider` / `MIGraphXExecutionProvider` / `ROCMExecutionProvider` (avoiding GPU QDQ kernel overhead). On AMD ROCm PyTorch HIP setups without `onnxruntime-rocm`, RapidOCR runs on ROCm GPU while layout uses CPU Conv-INT8.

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

All three targets pre-warm language packs (`PREWARM_LANGS=en`) and visual layout/orientation ONNX models (`PREWARM_LAYOUT=1`, pass `--build-arg PREWARM_LAYOUT=0` to skip) into `/opt/languages` (`chmod -R a+rX`) so containers run offline as arbitrary non-root users:

```bash
docker build --target cpu  -t pdf2csv-tables:cpu  .
docker build --target cuda -t pdf2csv-tables:cuda .
docker build --target rocm -t pdf2csv-tables:rocm .
```
