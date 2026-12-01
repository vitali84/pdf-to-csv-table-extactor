# Languages & GPU Acceleration

## RapidOCR Language Packs

Default OCR language is English (`en`). Built-in RapidOCR packs cover **50 popular languages** across 15 script models (plus ~40 silent regional script aliases): Global Latin (`de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `sv`, `da`, `fi`, `no`, `cs`, `hu`, `ro`, `tr`, `vi`, `id`, `ms`, `tl`, `sw`, `uz`, `az`, `af`, `ca`, `hr`, ...), Cyrillic (`ru`, `uk`, `bg`, `sr`, `be`), Right-to-Left Arabic script (`ar`, `fa`, `ur`), Chinese (`zh`, `zh_tw`), Japanese (`ja`), Korean (`ko`), Devanagari (`hi`, `mr`, `ne`), Thai (`th`), Greek (`el`), Tamil (`ta`), Telugu (`te`), and Kannada (`ka`). See the full interactive table at [TableCSV 50 OCR Languages](https://tablecsv.com/languages).

- Pre-download models for air-gapped/offline use: `pdf2csv-tables languages install de ru ja`
- Configure cache location via `--lang-dir` or `PDF2CSV_LANG_DIR`
- Right-to-left Arabic/Persian/Urdu OCR requires the optional extra: `pip install "pdf-to-csv-table-extractor[rtl]"`
- Third-party Python packages can register custom packs via the `pdf_table_extractor.languages` entry-point group.

## GPU Acceleration

Digital PDFs run in milliseconds on CPU via the native PDF text fast path. For scanned PDFs, image folders, and `--text-source ocr` workloads, GPU acceleration provides ~2×–2.8× faster OCR throughput than tuned multi-core CPU (and ~3×–6× faster than single-core CPU).

### NVIDIA CUDA

Swap CPU `onnxruntime` for `onnxruntime-gpu`:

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

### Docker (`cpu`, `cuda`, `rocm`)

```bash
docker build --target cpu  -t pdf2csv-tables:cpu  .
docker build --target cuda -t pdf2csv-tables:cuda .
docker build --target rocm -t pdf2csv-tables:rocm .
```
