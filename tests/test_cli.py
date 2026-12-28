"""Tests for the Typer CLI (`extract` on PDFs/images/folders, `doctor`, `languages`)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pdf_table_extractor import __version__
from pdf_table_extractor.cli import app
from pdf_table_extractor.hardware import CPU_EP, HardwareReport
from tests.conftest import SAMPLES_DIR, render_table_page_image

runner = CliRunner()


def test_cli_version_and_doctor() -> None:
    ver_res = runner.invoke(app, ["--version"])
    assert ver_res.exit_code == 0
    assert __version__ in ver_res.stdout

    doc_res = runner.invoke(app, ["doctor"])
    assert doc_res.exit_code == 0
    assert "ONNX Runtime" in doc_res.stdout
    assert "rapidocr" in doc_res.stdout.lower()
    assert "CUDA" in doc_res.stdout or "cuda" in doc_res.stdout.lower()


def test_cli_extract_sample_pdf(sample_test_pdf: Path, tmp_path: Path) -> None:
    import json
    import zipfile

    from PIL import Image

    out_dir = tmp_path / "cli_out"
    debug_dir = tmp_path / "cli_debug"
    res = runner.invoke(
        app,
        [
            "extract",
            str(sample_test_pdf),
            "-o",
            str(out_dir),
            "--device",
            "cpu",
            "--debug-dir",
            str(debug_dir),
            "--zip",
        ],
    )
    assert res.exit_code == 0, res.stdout
    csv_files = list(out_dir.glob("*.csv"))
    assert len(csv_files) == 1
    with csv_files[0].open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 6  # 1 flattened header + 5 data rows
    assert len(rows[0]) == 7
    assert rows[0][0] == "Cycle Name"
    assert [r[0] for r in rows[1:]] == ["2012_2", "2145_1", "4234_1", "2032_2", "4171_1"]
    assert rows[-1][2] == "173.9"

    manifest_path = out_dir / f"{sample_test_pdf.stem}_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_pages"] == 1
    assert manifest["logical_table_count"] == 1
    assert manifest["tables"][0]["data_row_count"] == 5
    assert manifest["tables"][0]["csv_file"] == csv_files[0].name

    zip_path = out_dir / f"{sample_test_pdf.stem}_tables.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert csv_files[0].name in names
        assert manifest_path.name in names
        assert zf.read(csv_files[0].name) == csv_files[0].read_bytes()

    png_files = list(debug_dir.glob("*.png"))
    assert len(png_files) == 1
    with Image.open(png_files[0]) as im:
        assert im.format == "PNG"
        assert im.width > 100 and im.height > 100


def test_cli_extract_images_and_folder(tmp_path: Path) -> None:
    cols = [300, 560, 300]
    img1 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": cols,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-03-01", "Coffee", "$4.50"],
                ],
            }
        ],
        title="Image 1",
    )
    img2 = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": cols,
                "rows": [
                    ["Date", "Description", "Amount"],
                    ["2026-03-02", "Lunch", "$14.00"],
                ],
            }
        ],
        title="Image 2",
    )

    folder = tmp_path / "receipts"
    folder.mkdir()
    p1 = folder / "scan_1.png"
    p2 = folder / "scan_2.png"
    img1.save(p1)
    img2.save(p2)

    # 1. Folder of images -> merged into 1 CSV with repeated header deduplicated
    out_folder = tmp_path / "out_folder"
    res_dir = runner.invoke(
        app,
        ["extract", str(folder), "-o", str(out_folder), "--device", "cpu", "--zip"],
    )
    assert res_dir.exit_code == 0, res_dir.stdout
    folder_csvs = list(out_folder.glob("receipts_*.csv"))
    assert len(folder_csvs) == 1
    with folder_csvs[0].open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 3  # 1 header + 2 data rows
    assert (out_folder / "receipts_tables.zip").is_file()

    # 2. Multiple image arguments -> grouped as 1 multi-page document by default,
    #    and `--keep-repeated-headers` preserves the repeated header row!
    out_multi = tmp_path / "out_multi"
    res_multi = runner.invoke(
        app,
        [
            "extract",
            str(p1),
            str(p2),
            "-o",
            str(out_multi),
            "--device",
            "cpu",
            "--keep-repeated-headers",
        ],
    )
    assert res_multi.exit_code == 0, res_multi.stdout
    multi_csvs = list(out_multi.glob("*.csv"))
    assert len(multi_csvs) == 1
    with multi_csvs[0].open(encoding="utf-8", newline="") as fh:
        kept_rows = list(csv.reader(fh))
    assert len(kept_rows) == 4  # header + row1 + repeated header + row2

    # 3. `--separate-images` processes each image into its own CSV
    out_sep = tmp_path / "out_sep"
    res_sep = runner.invoke(
        app,
        [
            "extract",
            str(p1),
            str(p2),
            "-o",
            str(out_sep),
            "--device",
            "cpu",
            "--separate-images",
        ],
    )
    assert res_sep.exit_code == 0, res_sep.stdout
    assert len(list(out_sep.glob("*.csv"))) == 2


def test_cli_flags_and_error_handling(
    sample_test_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    straight_pdf = SAMPLES_DIR / "foo.pdf"
    out_dir = tmp_path / "flags_out"
    res = runner.invoke(
        app,
        [
            "extract",
            str(straight_pdf),
            "-o",
            str(out_dir),
            "--merge",
            "all",
            "--utf8-bom",
            "--no-manifest",
            "--no-borderless",
            "--no-deskew",
            "--min-confidence",
            "35",
            "--no-implicit-rows",
            "--fallback-render",
            "--pages",
            "1",
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0, res.stdout
    csvs = list(out_dir.glob("*.csv"))
    assert len(csvs) == 1
    assert csvs[0].read_bytes().startswith(b"\xef\xbb\xbf")
    assert not (out_dir / f"{straight_pdf.stem}_manifest.json").exists()

    # Verify --text-source native vs --text-source ocr and --workers flags in CLI + manifest.
    import json as _json

    out_native = tmp_path / "cli_native"
    res_nat = runner.invoke(
        app,
        [
            "extract",
            str(straight_pdf),
            "-o",
            str(out_native),
            "--text-source",
            "native",
            "--device",
            "cpu",
        ],
    )
    assert res_nat.exit_code == 0, res_nat.stdout
    # Round 3 P1 #2: Escaped Rich markup must preserve literal `[backend | device | provider]`.
    assert "[opencv | cpu | CPUExecutionProvider]" in " ".join(res_nat.stdout.split())
    nat_man = _json.loads((out_native / "foo_manifest.json").read_text(encoding="utf-8"))
    assert nat_man["native_text_pages"] == 1
    assert nat_man["ocr_pages"] == 0

    # Filenames containing square brackets must render literally without Rich stripping markup.
    bracket_pdf = tmp_path / "report[2026].pdf"
    bracket_pdf.write_bytes(straight_pdf.read_bytes())
    res_bracket = runner.invoke(
        app,
        [
            "extract",
            str(bracket_pdf),
            "-o",
            str(tmp_path / "cli_bracket"),
            "--text-source",
            "native",
            "--device",
            "cpu",
        ],
        env={"COLUMNS": "160"},
    )
    assert res_bracket.exit_code == 0, res_bracket.stdout
    bracket_out = " ".join(res_bracket.stdout.split())
    assert "report[2026].pdf" in bracket_out
    assert "[opencv | cpu | CPUExecutionProvider]" in bracket_out

    out_ocr = tmp_path / "cli_ocr"
    res_ocr = runner.invoke(
        app,
        [
            "extract",
            str(straight_pdf),
            "-o",
            str(out_ocr),
            "--text-source",
            "ocr",
            "-j",
            "2",
            "--device",
            "cpu",
        ],
    )
    assert res_ocr.exit_code == 0, res_ocr.stdout
    ocr_man = _json.loads((out_ocr / "foo_manifest.json").read_text(encoding="utf-8"))
    assert ocr_man["native_text_pages"] == 0
    assert ocr_man["ocr_pages"] == 1

    # Verify PDF2CSV_WORKERS env var is honored cleanly on a multi-page native PDF.
    out_env_w = tmp_path / "cli_env_workers"
    res_env_w = runner.invoke(
        app,
        [
            "extract",
            str(SAMPLES_DIR / "warn_report.pdf"),
            "--pages",
            "1-3",
            "--no-borderless",
            "-o",
            str(out_env_w),
            "--device",
            "cpu",
        ],
        env={"PDF2CSV_WORKERS": "2"},
    )
    assert res_env_w.exit_code == 0, res_env_w.stdout
    env_man = _json.loads((out_env_w / "warn_report_manifest.json").read_text(encoding="utf-8"))
    assert env_man["native_text_pages"] == 3
    assert env_man["tables"][0]["data_row_count"] == 122

    # Duplicate input stems across directories must NOT overwrite CSVs OR debug overlays!
    d1 = tmp_path / "batch1"
    d2 = tmp_path / "batch2"
    d1.mkdir()
    d2.mkdir()
    dup_img = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": [420, 320],
                "rows": [
                    ["Product", "Price"],
                    ["Keyboard", "$45.00"],
                    ["Monitor", "$220.00"],
                ],
            }
        ],
        title="Invoice Copy",
    )
    f1 = d1 / "invoice.png"
    f2 = d2 / "invoice.png"
    dup_img.save(f1)
    dup_img.save(f2)
    out_dup = tmp_path / "dup_out"
    dbg_dup = tmp_path / "dup_debug"
    res_dup = runner.invoke(
        app,
        [
            "extract",
            str(f1),
            str(f2),
            "--separate-images",
            "-o",
            str(out_dup),
            "--debug-dir",
            str(dbg_dup),
            "--device",
            "cpu",
        ],
    )
    assert res_dup.exit_code == 0, res_dup.stdout
    assert (out_dup / "invoice_manifest.json").is_file()
    assert (out_dup / "invoice_2_manifest.json").is_file()
    assert len(list(out_dup.glob("*.csv"))) == 2
    assert (dbg_dup / "invoice_page_001_img_0.png").is_file()
    assert (dbg_dup / "invoice_2_page_001_img_0.png").is_file()

    # Blank image -> "No tables detected" path
    from PIL import Image

    blank_img = tmp_path / "blank.png"
    Image.new("RGB", (400, 400), (255, 255, 255)).save(blank_img)
    res_blank = runner.invoke(
        app, ["extract", str(blank_img), "-o", str(tmp_path / "blank_out"), "--device", "cpu"]
    )
    assert res_blank.exit_code == 0
    assert "No tables detected" in res_blank.stdout

    # CLI `languages install` (local pack folder) + `add`/`remove` error exit codes
    import json

    lang_dir = tmp_path / "cli_lang_install"
    pack_src = tmp_path / "local_pack"
    pack_src.mkdir()
    (pack_src / "m.onnx").write_bytes(b"fake")
    (pack_src / "language.json").write_text(
        json.dumps({"code": "ka_cli", "name": "Georgian CLI", "model_path": "m.onnx"}),
        encoding="utf-8",
    )
    res_inst = runner.invoke(
        app, ["languages", "install", str(pack_src), "--lang-dir", str(lang_dir)]
    )
    assert res_inst.exit_code == 0, res_inst.stdout
    assert "Installed" in res_inst.stdout

    res_bad_add = runner.invoke(app, ["languages", "add", "bad_pack", "--lang-dir", str(lang_dir)])
    assert res_bad_add.exit_code == 1
    res_bad_rm = runner.invoke(app, ["languages", "remove", "no_such", "--lang-dir", str(lang_dir)])
    assert res_bad_rm.exit_code == 1
    res_traversal_rm = runner.invoke(
        app, ["languages", "remove", "../../victim", "--lang-dir", str(lang_dir)]
    )
    assert res_traversal_rm.exit_code == 1

    empty_dir = tmp_path / "empty_imgs"
    empty_dir.mkdir()
    bad_dir = runner.invoke(
        app,
        ["extract", str(empty_dir), "-o", str(tmp_path / "bad_out"), "--device", "cpu"],
    )
    assert bad_dir.exit_code == 1
    assert "No supported image files" in " ".join((bad_dir.stderr or bad_dir.output).split())

    # Mock CPU-only hardware so strict-CUDA failure test stays host-independent on NVIDIA boxes.
    cpu_only_hw = HardwareReport(
        python_version="3.12.0",
        platform="Linux (x86_64)",
        onnxruntime_installed=True,
        onnxruntime_version="1.32.0",
        onnxruntime_providers=(CPU_EP,),
        torch_installed=False,
        torch_version=None,
        torch_cuda_available=False,
        torch_cuda_version=None,
        torch_hip_version=None,
        gpu_vendor="none",
        gpu_names=(),
        recommended_device="cpu",
        available_backends={"opencv": True, "rapidocr": True},
    )
    monkeypatch.setattr("pdf_table_extractor.hardware.probe_hardware", lambda: cpu_only_hw)
    strict_cuda = runner.invoke(
        app,
        [
            "extract",
            str(sample_test_pdf),
            "-o",
            str(tmp_path / "cuda_fail"),
            "--device",
            "cuda",
            "--strict-device",
        ],
    )
    assert strict_cuda.exit_code == 1
    assert "CUDA" in (strict_cuda.stderr or strict_cuda.output)


def test_cli_normalized_stem_collision_dotted_dir_and_doctor_markup(tmp_path: Path) -> None:
    """F3, F8 & F16: Normalized stem collision prevention, dotted folder name preservation,
    Rich-bracket escaping in doctor, and 1.0.3 CLI version.
    """
    from pdf_table_extractor import __version__

    ver_res = runner.invoke(app, ["--version"])
    assert ver_res.exit_code == 0
    assert __version__ in ver_res.stdout

    # 1. Batch inputs whose raw stems differ (`report[1]` vs `report(1)`) but sanitize identically.
    straight_pdf = SAMPLES_DIR / "foo.pdf"
    p_brackets = tmp_path / "report[1].pdf"
    p_parens = tmp_path / "report(1).pdf"
    p_brackets.write_bytes(straight_pdf.read_bytes())
    p_parens.write_bytes(straight_pdf.read_bytes())

    coll_out = tmp_path / "coll_out"
    res_coll = runner.invoke(
        app,
        [
            "extract",
            str(p_brackets),
            str(p_parens),
            "-o",
            str(coll_out),
            "--text-source",
            "native",
            "--device",
            "cpu",
        ],
    )
    assert res_coll.exit_code == 0, res_coll.stdout
    assert (coll_out / "report_1_manifest.json").is_file()
    assert (coll_out / "report_1_2_manifest.json").is_file()
    assert len(list(coll_out.glob("*.csv"))) == 2

    # 2. Dotted folder name `scans_v1.2/` preserves `.2` instead of truncating at dot.
    dotted_dir = tmp_path / "scans_v1.2"
    dotted_dir.mkdir()
    img = render_table_page_image(
        [
            {
                "y_start": 200,
                "col_widths": [360, 360],
                "rows": [["ColA", "ColB"], ["1", "2"]],
            }
        ],
        title="Dotted Folder",
    )
    img.save(dotted_dir / "page_1.png")
    dotted_out = tmp_path / "dotted_out"
    res_dotted = runner.invoke(
        app,
        ["extract", str(dotted_dir), "-o", str(dotted_out), "--device", "cpu"],
    )
    assert res_dotted.exit_code == 0, res_dotted.stdout
    assert (dotted_out / "scans_v1.2_manifest.json").is_file()
    assert any(p.name.startswith("scans_v1.2_") for p in dotted_out.glob("*.csv"))

    # 3. `doctor` renders literal `[dev]` in PDF2CSV_LANG_DIR without Rich tag stripping.
    bracket_lang_dir = tmp_path / "packs[dev]"
    doc_res = runner.invoke(
        app,
        ["doctor"],
        env={"PDF2CSV_LANG_DIR": str(bracket_lang_dir), "COLUMNS": "200"},
    )
    assert doc_res.exit_code == 0, doc_res.stdout
    assert "packs[dev]" in " ".join(doc_res.stdout.split())


def test_cli_extract_layout_option_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pdf_table_extractor.models import ExtractionConfig, ExtractionResult

    sample_pdf = tmp_path / "sample.pdf"
    sample_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    captured_configs: list[ExtractionConfig] = []

    def _fake_extract_tables(
        source: object,
        config: ExtractionConfig | None = None,
        **kwargs: object,
    ) -> ExtractionResult:
        assert config is not None
        captured_configs.append(config)
        return ExtractionResult(
            source_pdf=sample_pdf,
            backend="opencv",
            resolved_device="cpu",
            execution_provider=CPU_EP,
            total_pages=1,
            processed_pages=[1],
            raw_tables=[],
            groups=[],
        )

    monkeypatch.setattr("pdf_table_extractor.cli.extract_tables", _fake_extract_tables)

    res_always = runner.invoke(
        app,
        [
            "extract",
            str(sample_pdf),
            "-o",
            str(tmp_path / "out_always"),
            "--layout",
            "always",
            "--no-manifest",
        ],
    )
    assert res_always.exit_code == 0, res_always.stdout or res_always.output
    assert len(captured_configs) == 1
    assert captured_configs[0].layout == "always"

    res_env = runner.invoke(
        app,
        [
            "extract",
            str(sample_pdf),
            "-o",
            str(tmp_path / "out_env"),
            "--no-manifest",
        ],
        env={"PDF2CSV_LAYOUT": "always"},
    )
    assert res_env.exit_code == 0, res_env.stdout or res_env.output
    assert len(captured_configs) == 2
    assert captured_configs[1].layout == "always"

    res_invalid = runner.invoke(
        app,
        [
            "extract",
            str(sample_pdf),
            "-o",
            str(tmp_path / "out_off"),
            "--layout",
            "off",
        ],
    )
    assert res_invalid.exit_code == 2


def test_cli_layout_status_install_remove(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pdf_table_extractor.layout import LayoutModelStatus

    custom_lang_dir = tmp_path / "custom_langs"
    layout_dir = custom_lang_dir / "layout"
    fake_statuses = [
        LayoutModelStatus(
            key="ori",
            filename="pp_lcnet_doc_ori.onnx",
            path=layout_dir / "pp_lcnet_doc_ori.onnx",
            installed=True,
            size_bytes=2_500_000,
            sha256_ok=True,
            override_active=False,
        ),
        LayoutModelStatus(
            key="layout",
            filename="docling_layout_egret_medium.onnx",
            path=layout_dir / "docling_layout_egret_medium.onnx",
            installed=False,
            size_bytes=None,
            sha256_ok=None,
            override_active=False,
        ),
    ]
    calls: list[tuple[str, object]] = []

    def _fake_status(lang_dir: Path | str | None = None) -> list[LayoutModelStatus]:
        calls.append(("status", lang_dir))
        return fake_statuses

    def _fake_install(
        *, lang_dir: Path | str | None = None, force: bool = False, variant: str = "auto"
    ) -> list[Path]:
        calls.append(("install", (lang_dir, force, variant)))
        return [
            layout_dir / "pp_lcnet_doc_ori.onnx",
            layout_dir / "docling_layout_egret_medium.onnx",
        ]

    def _fake_remove(*, lang_dir: Path | str | None = None) -> bool:
        calls.append(("remove", lang_dir))
        return True

    monkeypatch.setattr("pdf_table_extractor.cli.get_layout_status", _fake_status)
    monkeypatch.setattr("pdf_table_extractor.cli.install_layout_models", _fake_install)
    monkeypatch.setattr("pdf_table_extractor.cli.remove_layout_models", _fake_remove)

    res_root = runner.invoke(app, ["layout"], env={"COLUMNS": "200"})
    assert res_root.exit_code == 0, res_root.stdout
    assert "pp_lcnet_doc_ori.onnx" in res_root.stdout
    assert "docling_layout_egret_medium.onnx" in res_root.stdout

    res_status = runner.invoke(
        app,
        ["layout", "status", "--lang-dir", str(custom_lang_dir)],
        env={"COLUMNS": "200"},
    )
    assert res_status.exit_code == 0, res_status.stdout
    assert "pp_lcnet_doc_ori.onnx" in res_status.stdout
    assert "docling_layout_egret_medium.onnx" in res_status.stdout

    res_install = runner.invoke(
        app,
        ["layout", "install", "--lang-dir", str(custom_lang_dir), "--force", "--variant", "all"],
        env={"COLUMNS": "200"},
    )
    assert res_install.exit_code == 0, res_install.stdout
    assert "Installed" in res_install.stdout

    res_bad_variant = runner.invoke(
        app,
        ["layout", "install", "--variant", "tpu"],
        env={"COLUMNS": "200"},
    )
    assert res_bad_variant.exit_code == 2

    res_remove = runner.invoke(
        app,
        ["layout", "remove", "--lang-dir", str(custom_lang_dir)],
        env={"COLUMNS": "200"},
    )
    assert res_remove.exit_code == 0, res_remove.stdout
    assert "Removed" in res_remove.stdout

    assert calls == [
        ("status", None),
        ("status", custom_lang_dir),
        ("install", (custom_lang_dir, True, "all")),
        ("remove", custom_lang_dir),
    ]

    def _fake_remove_missing(*, lang_dir: Path | str | None = None) -> bool:
        return False

    monkeypatch.setattr("pdf_table_extractor.cli.remove_layout_models", _fake_remove_missing)
    res_remove_empty = runner.invoke(
        app,
        ["layout", "remove", "--lang-dir", str(custom_lang_dir)],
        env={"COLUMNS": "200"},
    )
    assert res_remove_empty.exit_code == 0, res_remove_empty.stdout
    assert "No cached layout models" in res_remove_empty.stdout

    def _fake_install_fail(
        *, lang_dir: Path | str | None = None, force: bool = False, variant: str = "auto"
    ) -> list[Path]:
        _ = (lang_dir, force, variant)
        raise RuntimeError("offline")

    monkeypatch.setattr("pdf_table_extractor.cli.install_layout_models", _fake_install_fail)
    res_install_fail = runner.invoke(app, ["layout", "install"], env={"COLUMNS": "200"})
    assert res_install_fail.exit_code == 1
    assert "Failed to install layout models" in (res_install_fail.stderr or res_install_fail.output)


def test_cli_doctor_includes_layout_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pdf_table_extractor.layout import LayoutModelStatus

    layout_dir = tmp_path / "langs" / "layout"
    monkeypatch.setattr(
        "pdf_table_extractor.cli.get_layout_status",
        lambda lang_dir=None: [
            LayoutModelStatus(
                key="ori",
                filename="pp_lcnet_doc_ori.onnx",
                path=layout_dir / "pp_lcnet_doc_ori.onnx",
                installed=True,
                size_bytes=1_200_000,
                sha256_ok=True,
                override_active=False,
            ),
            LayoutModelStatus(
                key="layout",
                filename="docling_layout_egret_medium.onnx",
                path=layout_dir / "docling_layout_egret_medium.onnx",
                installed=False,
                size_bytes=None,
                sha256_ok=None,
                override_active=False,
            ),
        ],
    )

    doc_res = runner.invoke(app, ["doctor"], env={"COLUMNS": "200"})
    assert doc_res.exit_code == 0, doc_res.stdout
    assert "Layout Models" in doc_res.stdout
    assert "pp_lcnet_doc_ori.onnx" in doc_res.stdout
    assert "docling_layout_egret_medium.onnx" in doc_res.stdout
    assert "ExecutionProvider" in doc_res.stdout


def test_public_exports_include_layout_helpers() -> None:
    import pdf_table_extractor
    from pdf_table_extractor import (
        LayoutMode,
        LayoutVariant,
        get_layout_status,
        install_layout_models,
        remove_layout_models,
    )

    for name in (
        "LayoutMode",
        "LayoutVariant",
        "get_layout_status",
        "install_layout_models",
        "remove_layout_models",
    ):
        assert name in pdf_table_extractor.__all__

    assert LayoutMode is not None
    assert LayoutVariant is not None
    assert callable(get_layout_status)
    assert callable(install_layout_models)
    assert callable(remove_layout_models)


def test_cli_callback_lang_dir_forwarding_to_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pdf_table_extractor.layout import LayoutModelStatus

    parent_dir = tmp_path / "parent_langs"
    override_dir = tmp_path / "sub_langs"
    layout_calls: list[tuple[str, object]] = []
    lang_calls: list[tuple[str, object]] = []

    def _fake_status(lang_dir: Path | str | None = None) -> list[LayoutModelStatus]:
        layout_calls.append(("status", lang_dir))
        base = Path(lang_dir) if lang_dir is not None else parent_dir
        return [
            LayoutModelStatus(
                key="ori",
                filename="pp_lcnet_doc_ori.onnx",
                path=base / "layout" / "pp_lcnet_doc_ori.onnx",
                installed=False,
                size_bytes=None,
                sha256_ok=None,
                override_active=False,
            )
        ]

    def _fake_install(
        *, lang_dir: Path | str | None = None, force: bool = False, variant: str = "auto"
    ) -> list[Path]:
        _ = variant
        layout_calls.append(("install", (lang_dir, force)))
        base = Path(lang_dir) if lang_dir is not None else parent_dir
        return [base / "layout" / "pp_lcnet_doc_ori.onnx"]

    def _fake_remove(*, lang_dir: Path | str | None = None) -> bool:
        layout_calls.append(("remove", lang_dir))
        return False

    def _fake_list_langs(lang_dir: Path | str | None = None) -> list[object]:
        lang_calls.append(("list", lang_dir))
        return []

    def _fake_remove_lang(code: str, lang_dir: Path | str | None = None) -> bool:
        lang_calls.append(("remove", (code, lang_dir)))
        return True

    monkeypatch.setattr("pdf_table_extractor.cli.get_layout_status", _fake_status)
    monkeypatch.setattr("pdf_table_extractor.cli.install_layout_models", _fake_install)
    monkeypatch.setattr("pdf_table_extractor.cli.remove_layout_models", _fake_remove)
    monkeypatch.setattr("pdf_table_extractor.cli.list_languages", _fake_list_langs)
    monkeypatch.setattr("pdf_table_extractor.cli.remove_language", _fake_remove_lang)

    assert (
        runner.invoke(
            app, ["layout", "--lang-dir", str(parent_dir), "status"], env={"COLUMNS": "200"}
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["layout", "--lang-dir", str(parent_dir), "install"], env={"COLUMNS": "200"}
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["layout", "--lang-dir", str(parent_dir), "remove"], env={"COLUMNS": "200"}
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["layout", "--lang-dir", str(parent_dir), "status", "--lang-dir", str(override_dir)],
            env={"COLUMNS": "200"},
        ).exit_code
        == 0
    )
    assert layout_calls == [
        ("status", parent_dir),
        ("install", (parent_dir, False)),
        ("remove", parent_dir),
        ("status", override_dir),
    ]

    assert (
        runner.invoke(
            app, ["languages", "--lang-dir", str(parent_dir), "list"], env={"COLUMNS": "200"}
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["languages", "--lang-dir", str(parent_dir), "remove", "de"],
            env={"COLUMNS": "200"},
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["languages", "--lang-dir", str(parent_dir), "list", "--lang-dir", str(override_dir)],
            env={"COLUMNS": "200"},
        ).exit_code
        == 0
    )
    assert lang_calls == [
        ("list", parent_dir),
        ("remove", ("de", parent_dir)),
        ("list", override_dir),
    ]


def test_cli_parent_lang_dir_beats_env_var_on_layout_and_languages_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium #1: Explicit parent `--lang-dir` must NOT be overridden by PDF2CSV_LANG_DIR."""
    from pdf_table_extractor.layout import LayoutModelStatus

    env_dir = tmp_path / "env_langs"
    parent_dir = tmp_path / "parent_langs"
    sub_dir = tmp_path / "sub_langs"
    seen_layout: list[tuple[str, object]] = []
    seen_lang: list[tuple[str, object]] = []

    def _fake_status(lang_dir: Path | str | None = None) -> list[LayoutModelStatus]:
        seen_layout.append(("status", lang_dir))
        return []

    def _fake_install_layout(
        *, lang_dir: Path | str | None = None, force: bool = False, variant: str = "auto"
    ) -> list[Path]:
        _ = (force, variant)
        seen_layout.append(("install", lang_dir))
        return []

    def _fake_remove_layout(*, lang_dir: Path | str | None = None) -> bool:
        seen_layout.append(("remove", lang_dir))
        return False

    def _fake_list_langs(lang_dir: Path | str | None = None) -> list[object]:
        seen_lang.append(("list", lang_dir))
        return []

    def _fake_install_lang(
        target: str, *, lang_dir: Path | str | None = None, engine: str = "onnx"
    ) -> list[Path]:
        _ = (target, engine)
        seen_lang.append(("install", lang_dir))
        return []

    def _fake_remove_lang(code: str, lang_dir: Path | str | None = None) -> bool:
        _ = code
        seen_lang.append(("remove", lang_dir))
        return True

    monkeypatch.setattr("pdf_table_extractor.cli.get_layout_status", _fake_status)
    monkeypatch.setattr("pdf_table_extractor.cli.install_layout_models", _fake_install_layout)
    monkeypatch.setattr("pdf_table_extractor.cli.remove_layout_models", _fake_remove_layout)
    monkeypatch.setattr("pdf_table_extractor.cli.list_languages", _fake_list_langs)
    monkeypatch.setattr("pdf_table_extractor.cli.install_language", _fake_install_lang)
    monkeypatch.setattr("pdf_table_extractor.cli.remove_language", _fake_remove_lang)

    env = {"PDF2CSV_LANG_DIR": str(env_dir), "COLUMNS": "200"}
    assert (
        runner.invoke(app, ["layout", "--lang-dir", str(parent_dir), "status"], env=env).exit_code
        == 0
    )
    assert (
        runner.invoke(app, ["layout", "--lang-dir", str(parent_dir), "install"], env=env).exit_code
        == 0
    )
    assert (
        runner.invoke(app, ["layout", "--lang-dir", str(parent_dir), "remove"], env=env).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["layout", "--lang-dir", str(parent_dir), "status", "--lang-dir", str(sub_dir)],
            env=env,
        ).exit_code
        == 0
    )
    assert runner.invoke(app, ["layout", "status"], env=env).exit_code == 0
    assert seen_layout == [
        ("status", parent_dir),
        ("install", parent_dir),
        ("remove", parent_dir),
        ("status", sub_dir),
        ("status", env_dir),
    ]

    assert (
        runner.invoke(app, ["languages", "--lang-dir", str(parent_dir), "list"], env=env).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["languages", "--lang-dir", str(parent_dir), "install", "de"], env=env
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app, ["languages", "--lang-dir", str(parent_dir), "remove", "de"], env=env
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["languages", "--lang-dir", str(parent_dir), "list", "--lang-dir", str(sub_dir)],
            env=env,
        ).exit_code
        == 0
    )
    assert runner.invoke(app, ["languages", "list"], env=env).exit_code == 0
    assert seen_lang == [
        ("list", parent_dir),
        ("install", parent_dir),
        ("remove", parent_dir),
        ("list", sub_dir),
        ("list", env_dir),
    ]


def test_cli_non_finite_header_similarity_case_insensitive_stems_and_error_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Low #1, Low #2 & M25: NaN/inf validation, case-insensitive stems, and all CLI error exits."""
    from pdf_table_extractor.models import (
        ExtractionConfig,
        ExtractionResult,
        VerificationError,
    )

    straight_pdf = SAMPLES_DIR / "foo.pdf"

    # 1. Low #1: --header-similarity nan / inf / -inf exit cleanly with code 2 (Click BadParameter).
    for bad_sim in ("nan", "inf", "-inf"):
        res_sim = runner.invoke(
            app,
            [
                "extract",
                str(straight_pdf),
                "-o",
                str(tmp_path / "sim_out"),
                "--header-similarity",
                bad_sim,
            ],
        )
        assert res_sim.exit_code == 2, f"{bad_sim}: exit={res_sim.exit_code}, out={res_sim.output}"
        assert res_sim.exception is None or isinstance(res_sim.exception, SystemExit)

    # 2. Invalid --delimiter, invalid --max-image-dim (< 256), and nonexistent input -> exit 2.
    res_bad_delim = runner.invoke(
        app, ["extract", str(straight_pdf), "-o", str(tmp_path / "d"), "--delimiter", ":"]
    )
    assert res_bad_delim.exit_code == 2

    res_bad_dim = runner.invoke(
        app, ["extract", str(straight_pdf), "-o", str(tmp_path / "d"), "--max-image-dim", "100"]
    )
    assert res_bad_dim.exit_code == 2

    res_missing = runner.invoke(
        app, ["extract", str(tmp_path / "missing.pdf"), "-o", str(tmp_path / "d")]
    )
    assert res_missing.exit_code == 2

    # 3. Corrupt PDF input -> exit 1 cleanly.
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot-valid")
    res_corrupt = runner.invoke(
        app, ["extract", str(corrupt_pdf), "-o", str(tmp_path / "corrupt_out")]
    )
    assert res_corrupt.exit_code == 1
    assert "Error processing" in (res_corrupt.stderr or res_corrupt.output)

    # 4. Low #2: Case-insensitive batch stem deduplication prevents overwrites on NTFS/APFS.
    dir_a = tmp_path / "dirA"
    dir_b = tmp_path / "dirB"
    dir_a.mkdir()
    dir_b.mkdir()
    pdf_upper = dir_a / "Report.pdf"
    pdf_lower = dir_b / "report.pdf"
    pdf_upper.write_bytes(straight_pdf.read_bytes())
    pdf_lower.write_bytes(straight_pdf.read_bytes())
    case_out = tmp_path / "case_out"
    res_case = runner.invoke(
        app,
        [
            "extract",
            str(pdf_upper),
            str(pdf_lower),
            "-o",
            str(case_out),
            "--text-source",
            "native",
            "--max-image-dim",
            "0",
            "--device",
            "cpu",
        ],
    )
    assert res_case.exit_code == 0, res_case.stdout
    manifests = sorted(p.name for p in case_out.glob("*_manifest.json"))
    assert manifests == ["Report_manifest.json", "report_2_manifest.json"]
    assert len(list(case_out.glob("*.csv"))) == 2

    # 5. M25: languages install --engine invalid (exit 2) and install_language failure (exit 1).
    res_bad_eng = runner.invoke(app, ["languages", "install", "de", "--engine", "invalid"])
    assert res_bad_eng.exit_code == 2

    monkeypatch.setattr(
        "pdf_table_extractor.cli.install_language",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("network down")),
    )
    res_inst_fail = runner.invoke(app, ["languages", "install", "de"])
    assert res_inst_fail.exit_code == 1
    assert "Failed to install language" in (res_inst_fail.stderr or res_inst_fail.output)

    # 6. M25: layout remove raising exception -> exit 1.
    monkeypatch.setattr(
        "pdf_table_extractor.cli.remove_layout_models",
        lambda **_kw: (_ for _ in ()).throw(PermissionError("read-only cache")),
    )
    res_rm_fail = runner.invoke(app, ["layout", "remove"])
    assert res_rm_fail.exit_code == 1
    assert "Failed to remove layout models" in (res_rm_fail.stderr or res_rm_fail.output)

    # 7. M25: --strict VerificationError -> exit 3.
    empty_res = ExtractionResult(
        source_pdf=straight_pdf,
        backend="opencv",
        resolved_device="cpu",
        execution_provider=CPU_EP,
        total_pages=1,
        processed_pages=[1],
        raw_tables=[],
        groups=[],
    )

    def _raise_verify(*_a: object, **_kw: object) -> ExtractionResult:
        raise VerificationError(
            "Strict verification failed: empty", result=empty_res, warnings=["empty"]
        )

    monkeypatch.setattr("pdf_table_extractor.cli.extract_tables", _raise_verify)
    res_strict = runner.invoke(
        app, ["extract", str(straight_pdf), "-o", str(tmp_path / "strict_out"), "--strict"]
    )
    assert res_strict.exit_code == 3

    # 8. M25: Export write failure -> exit 1.
    def _ok_extract(*_a: object, **_kw: object) -> ExtractionResult:
        return empty_res

    def _fail_export(*_a: object, **_kw: object) -> dict[str, object]:
        raise OSError("disk full")

    monkeypatch.setattr("pdf_table_extractor.cli.extract_tables", _ok_extract)
    monkeypatch.setattr(ExtractionResult, "export_csvs", _fail_export)
    res_exp_fail = runner.invoke(
        app, ["extract", str(straight_pdf), "-o", str(tmp_path / "exp_fail")]
    )
    assert res_exp_fail.exit_code == 1
    assert "Error exporting" in (res_exp_fail.stderr or res_exp_fail.output)

    # 9. M25: get_backend initialization failure -> exit 1.
    monkeypatch.setattr(
        "pdf_table_extractor.cli.get_backend",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("backend init boom")),
    )
    res_bk_fail = runner.invoke(
        app, ["extract", str(straight_pdf), "-o", str(tmp_path / "bk_fail")]
    )
    assert res_bk_fail.exit_code == 1
    assert "Failed to initialize backend" in (res_bk_fail.stderr or res_bk_fail.output)
    _ = ExtractionConfig  # keep local import used cleanly
