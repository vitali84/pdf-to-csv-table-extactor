# Python API

Use `extract_tables` (alias `extract_pdf_tables`) directly from Python with PDF paths, image paths, folders of images, lists of inputs, `PIL.Image.Image`, or raw `bytes`.

## Basic Usage

```python
from pathlib import Path
from pdf_table_extractor import ExtractionConfig, extract_tables

cfg = ExtractionConfig(
    text_source="auto",  # "auto" | "ocr" | "native"
    workers=0,  # 0 = auto multi-core CPU parallelism
    pages="1-5",
    ocr_lang="en",
    merge="schema",  # "schema" | "none" | "all"
    deduplicate_headers=True,
    device="auto",  # "auto" | "cpu" | "cuda" | "rocm"
    debug_dir=Path("debug_out"),
)

result = extract_tables("report.pdf", cfg)
print(f"Tables: {len(result)} | native={result.native_text_pages}p, ocr={result.ocr_pages}p")
```

## Consuming Extracted Tables

Each item in `result` is a `TableGroup`:

```python
for table in result:
    records = table.to_records()  # list[dict[str, str]]
    columns = table.to_columns()  # dict[str, list[str]]
    rows = table.to_rows()  # list[list[str]]
    csv_str = table.to_csv_string()  # RFC 4180 CSV string
    markdown = table.to_markdown()  # GitHub-Flavored Markdown
    json_str = table.to_json()  # JSON array of row objects

    # Optional lazy DataFrame conversions (if pandas / polars installed):
    # df = table.to_dataframe()
    # pl_df = table.to_polars()
```

Document-level export helpers:

```python
result.export_csvs("output/", write_manifest=True, utf8_bom=True)
result.export_zip("output/tables.zip")
full_dict = result.to_dict()
full_json = result.to_json()
all_markdown = result.to_markdown()
```

## Programmatic Language Registration

```python
from pathlib import Path
from pdf_table_extractor import LanguagePack, install_language, register_language

install_language("de")
register_language(
    LanguagePack(
        code="custom_font",
        name="Custom Font",
        model_path=Path("./custom_rec.onnx"),
        keys_path=Path("./custom_keys.txt"),
    )
)
```
