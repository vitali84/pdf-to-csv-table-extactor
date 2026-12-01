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
    assert list(out_dir.glob("*.csv"))
    assert (out_dir / f"{sample_test_pdf.stem}_manifest.json").is_file()
    assert (out_dir / f"{sample_test_pdf.stem}_tables.zip").is_file()
    assert list(debug_dir.glob("*.png"))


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
