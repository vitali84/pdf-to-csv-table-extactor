"""Tests for pluggable & installable RapidOCR language packs, Unicode schemas, and CLI."""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest
from rapidocr.inference_engine.base import route_to_model_key
from rapidocr.utils.typings import LangRec, ModelType, OCRVersion, TaskType
from typer.testing import CliRunner

from pdf_table_extractor import (
    ExtractionConfig,
    LanguagePack,
    add_custom_language,
    extract_tables,
    install_language,
    install_language_pack_from_path,
    list_languages,
    register_language,
    remove_language,
    unregister_language,
)
from pdf_table_extractor.backends.opencv_backend import build_rapidocr_params
from pdf_table_extractor.cli import app
from pdf_table_extractor.hardware import CPU_EP, ResolvedAccelerator
from pdf_table_extractor.languages import (
    _rapidocr_default_models_dir,
    get_languages_dir,
    parse_language_spec,
    resolve_rapidocr_config,
    resolve_rapidocr_lang,
)
from pdf_table_extractor.models import ExtractedTable
from pdf_table_extractor.schema import classify_cell, group_tables, normalize_header_text
from tests.conftest import render_table_page_image, save_images_as_pdf

runner = CliRunner()


def _cpu_acc() -> ResolvedAccelerator:
    return ResolvedAccelerator("cpu", "cpu", 0, (CPU_EP,), CPU_EP, "cpu")


class _FakeLangHTTPResponse:
    """Minimal streaming HTTP response context manager for verified language downloads."""

    def __init__(self, payload: bytes, *, final_url: str | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self._final_url = final_url

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._final_url or "https://www.modelscope.cn/mock"

    def __enter__(self) -> _FakeLangHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _mock_verified_rapidocr_http(
    monkeypatch: pytest.MonkeyPatch,
    *,
    payload_bytes: bytes = b"verified-mock-rapidocr-weight",
) -> list[str]:
    """Patch RapidOCR model SHA-256 metadata + `urllib.request.urlopen` for offline unit tests."""
    from rapidocr.inference_engine.base import InferSession

    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    downloaded_urls: list[str] = []
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()
    real_get_url = InferSession.get_model_url

    def _patched_get_model_url(file_info: Any) -> dict[str, str]:
        info = dict(real_get_url(file_info))
        if info.get("SHA256"):
            info["SHA256"] = expected_sha
        return info

    def _fake_urlopen(req: Any, **_kwargs: Any) -> _FakeLangHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        downloaded_urls.append(url)
        return _FakeLangHTTPResponse(payload_bytes, final_url=url)

    monkeypatch.setattr(InferSession, "get_model_url", staticmethod(_patched_get_model_url))
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    return downloaded_urls


def test_parse_language_spec_aliases_and_multi_lang() -> None:
    assert parse_language_spec(None).codes == ("en",)
    assert parse_language_spec("").codes == ("en",)
    assert parse_language_spec("English").codes == ("en",)
    assert parse_language_spec("german").codes == ("de",)
    assert parse_language_spec("norwegian").codes == ("no",)
    assert parse_language_spec("czech").codes == ("cs",)
    assert parse_language_spec("ru, en; ru").codes == ("ru", "en")
    assert parse_language_spec("zh-tw").codes == ("zh_tw",)


def test_rapidocr_language_resolution_and_valid_model_routes() -> None:
    # Every mapped RapidOCR language must resolve to a real downloadable RapidOCR model key.
    for user_lang, expected_enum in [
        ("en", LangRec.EN),
        ("de", LangRec.LATIN),
        ("fr,en", LangRec.LATIN),
        ("es", LangRec.LATIN),
        ("da", LangRec.LATIN),
        ("fi", LangRec.LATIN),
        ("cs", LangRec.LATIN),
        ("ru", LangRec.CYRILLIC),
        ("uk+en", LangRec.CYRILLIC),
        ("ar", LangRec.ARABIC),
        ("zh", LangRec.CH),
        ("zh_tw", LangRec.CHINESE_CHT),
        ("ja", LangRec.JAPAN),
        ("ko", LangRec.KOREAN),
        ("hi", LangRec.DEVANAGARI),
        ("th", LangRec.TH),
        ("el", LangRec.EL),
        ("ta", LangRec.TA),
        ("te", LangRec.TE),
        ("ka", LangRec.KA),
    ]:
        lang_rec, warns = resolve_rapidocr_lang(user_lang)
        assert lang_rec == expected_enum
        assert warns == []

        params = build_rapidocr_params(ExtractionConfig(ocr_lang=user_lang), _cpu_acc())
        ver = params["Rec.ocr_version"]
        mtype = params["Rec.model_type"]
        assert isinstance(ver, OCRVersion)
        assert isinstance(mtype, ModelType)
        model_key = route_to_model_key(TaskType.REC, ver, lang_rec, mtype)
        assert model_key, f"No RapidOCR model key found for {user_lang} -> {ver}/{mtype}"

    # Every single built-in language pack (51 popular languages across 15 RapidOCR script models
    # plus built-in external ONNX models such as Hebrew SVTRv2) must resolve with zero warnings.
    from pdf_table_extractor.languages import (
        _BUILTIN_EXTERNAL_MODELS,
        _BUILTIN_PACKS,
        is_rtl_language,
    )

    assert len(_BUILTIN_PACKS) == 51
    for pack in _BUILTIN_PACKS:
        resolved = resolve_rapidocr_config(pack.code)
        assert resolved.warnings == (), (
            f"Unexpected warning for built-in {pack.code}: {resolved.warnings}"
        )
        if resolved.external_model_code is not None:
            assert resolved.external_model_code in _BUILTIN_EXTERNAL_MODELS
            continue
        assert resolved.ocr_version is not None and resolved.model_type is not None
        mkey = route_to_model_key(
            TaskType.REC, resolved.ocr_version, resolved.lang_rec, resolved.model_type
        )
        assert mkey, f"No RapidOCR model key found for built-in {pack.code}"

    # Verify newly added popular languages + silent script aliases resolve cleanly.
    assert resolve_rapidocr_lang("id")[0] == LangRec.LATIN
    assert resolve_rapidocr_lang("sw")[0] == LangRec.LATIN
    assert resolve_rapidocr_lang("fil")[0] == LangRec.LATIN
    assert resolve_rapidocr_lang("ms")[0] == LangRec.LATIN
    assert resolve_rapidocr_lang("sk")[0] == LangRec.LATIN
    assert resolve_rapidocr_lang("mn")[0] == LangRec.CYRILLIC
    assert resolve_rapidocr_lang("mr")[0] == LangRec.DEVANAGARI
    assert resolve_rapidocr_lang("ne")[0] == LangRec.DEVANAGARI
    assert resolve_rapidocr_lang("sa")[0] == LangRec.DEVANAGARI
    assert resolve_rapidocr_lang("ug")[0] == LangRec.ARABIC
    assert is_rtl_language("ug") is True

    # Built-in Hebrew resolves natively as RTL with white-padded SVTRv2 CTC model.
    he_cfg = resolve_rapidocr_config("he")
    assert he_cfg.warnings == ()
    assert he_cfg.pack is not None and he_cfg.pack.code == "he"
    assert he_cfg.pack.rtl is True
    assert he_cfg.rec_pad_mode == "white"
    assert he_cfg.external_model_code == "he"
    assert is_rtl_language("he") is True
    assert is_rtl_language("hebrew") is True

    # Unknown language falls back safely to English with actionable `languages add` hint.
    unk_rec, unk_warns = resolve_rapidocr_lang("am")
    assert unk_rec == LangRec.EN
    assert any("languages add am" in w for w in unk_warns)


def test_add_custom_language_pack_and_remove(tmp_path: Path) -> None:
    lang_dir = tmp_path / "langs"
    src_model = tmp_path / "hebrew_rec.onnx"
    src_model.write_bytes(b"mock-onnx-bytes")
    src_keys = tmp_path / "hebrew_keys.txt"
    src_keys.write_text("א\nב\nג\n", encoding="utf-8")

    pack = add_custom_language(
        "he",
        name="Hebrew",
        aliases=("heb", "hebrew"),
        model_path=src_model,
        keys_path=src_keys,
        rtl=True,
        description="Custom Hebrew ONNX model",
        lang_dir=lang_dir,
    )
    assert pack.code == "he"
    assert pack.source == "installed"
    assert pack.model_path is not None
    assert pack.model_path.is_file()
    assert pack.keys_path is not None
    assert pack.keys_path.is_file()
    assert (lang_dir / "packs" / "he" / "language.json").is_file()

    # Alias resolves to our installed custom pack with ZERO warnings!
    resolved = resolve_rapidocr_config("hebrew,en", lang_dir=lang_dir)
    assert resolved.warnings == ()
    assert resolved.model_path == pack.model_path
    assert resolved.keys_path == pack.keys_path

    # `list_languages` reflects the installed custom pack.
    statuses = {st.code: st for st in list_languages(lang_dir=lang_dir)}
    assert statuses["he"].source == "installed"
    assert statuses["he"].installed is True
    assert "hebrew_rec.onnx" in statuses["he"].rapidocr_target
    assert statuses["he"].size_bytes > 0

    # Removing deletes the pack cleanly.
    assert remove_language("hebrew", lang_dir=lang_dir) is True
    assert not (lang_dir / "packs" / "he").exists()
    assert remove_language("he", lang_dir=lang_dir) is False


def test_install_language_pack_from_zip_and_zip_slip_guard(tmp_path: Path) -> None:
    lang_dir = tmp_path / "langs"
    src_pack = tmp_path / "hy_pack"
    src_pack.mkdir()
    (src_pack / "armenian_rec.onnx").write_bytes(b"onnx-data")
    (src_pack / "armenian_keys.txt").write_text("Ա\nԲ\n", encoding="utf-8")
    (src_pack / "language.json").write_text(
        json.dumps(
            {
                "code": "hy",
                "name": "Armenian",
                "aliases": ["hye", "armenian"],
                "model_path": "armenian_rec.onnx",
                "keys_path": "armenian_keys.txt",
            }
        ),
        encoding="utf-8",
    )

    zip_path = tmp_path / "hy_pack.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in src_pack.iterdir():
            zf.write(f, arcname=f"hy_pack/{f.name}")

    # Install directly via `install_language(str(zip_path), ...)`
    installed_paths = install_language(str(zip_path), lang_dir=lang_dir)
    assert len(installed_paths) == 1
    assert installed_paths[0].is_dir()

    resolved = resolve_rapidocr_config("armenian", lang_dir=lang_dir)
    assert resolved.warnings == ()
    assert resolved.model_path is not None
    assert resolved.model_path.name == "armenian_rec.onnx"

    # Malicious zip containing `../escape.txt` must be rejected!
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ValueError, match="Unsafe path"):
        install_language_pack_from_path(evil_zip, lang_dir=lang_dir)


def test_plugin_entry_point_discovery_and_runtime_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plugin_onnx = tmp_path / "plugin_ka.onnx"
    plugin_onnx.write_bytes(b"plugin-onnx")

    class _FakeEP:
        name = "test_georgian"

        def load(self) -> Any:
            return lambda: LanguagePack(
                code="ka_custom",
                name="Georgian Plugin",
                aliases=("georgian_plugin",),
                model_path=plugin_onnx,
            )

    monkeypatch.setattr(
        "pdf_table_extractor.languages.importlib_metadata.entry_points",
        lambda group="": [_FakeEP()] if group == "pdf_table_extractor.languages" else [],
    )

    resolved = resolve_rapidocr_config("georgian_plugin", lang_dir=tmp_path / "empty_langs")
    assert resolved.warnings == ()
    assert resolved.pack is not None
    assert resolved.pack.source == "plugin"
    assert resolved.model_path == plugin_onnx

    # In-process `register_language` takes precedence over plugins!
    override_onnx = tmp_path / "override_ka.onnx"
    override_onnx.write_bytes(b"override-onnx")
    register_language(LanguagePack(code="ka_custom", name="Override", model_path=override_onnx))
    try:
        resolved2 = resolve_rapidocr_config("ka_custom", lang_dir=tmp_path / "empty_langs")
        assert resolved2.model_path == override_onnx
        assert resolved2.pack is not None
        assert resolved2.pack.source == "registered"
    finally:
        assert unregister_language("ka_custom") is True


def test_install_language_pack_from_directory_and_validation_errors(tmp_path: Path) -> None:
    lang_dir = tmp_path / "langs"

    # Install directly from a local folder containing language.json
    folder_pack = tmp_path / "custom_dir_pack"
    folder_pack.mkdir()
    (folder_pack / "rec.onnx").write_bytes(b"onnx-dir")
    (folder_pack / "language.json").write_text(
        json.dumps({"code": "hy_dir", "name": "Armenian Dir", "model_path": "rec.onnx"}),
        encoding="utf-8",
    )
    installed = install_language_pack_from_path(folder_pack, lang_dir=lang_dir)
    assert installed.code == "hy_dir"
    assert installed.model_path is not None
    assert installed.model_path.is_file()

    # Validation error paths
    with pytest.raises(ValueError, match="Invalid language code"):
        add_custom_language("BAD CODE!", rapidocr_lang="LATIN", lang_dir=lang_dir)
    with pytest.raises(ValueError, match="Provide either"):
        add_custom_language("empty_pack", lang_dir=lang_dir)
    with pytest.raises(FileNotFoundError, match="ONNX recognition model file not found"):
        add_custom_language("missing_m", model_path=tmp_path / "nope.onnx", lang_dir=lang_dir)
    with pytest.raises(ValueError, match="not built into RapidOCR"):
        install_language("unknown_xyz", lang_dir=lang_dir)


def test_install_builtin_rapidocr_language_and_offline_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lang_dir = tmp_path / "managed_langs"
    downloaded_urls = _mock_verified_rapidocr_http(monkeypatch, payload_bytes=b"cached-onnx-model")

    paths = install_language("ru", lang_dir=lang_dir, include_base_models=True)
    assert len(paths) >= 2  # rec + det (unused cls model is intentionally skipped)
    assert all(p.is_file() for p in paths)
    assert any("cyrillic" in u.lower() for u in downloaded_urls)
    assert not any("cls" in u.lower() for u in downloaded_urls)

    # Now resolving `ru` automatically points to the pre-installed managed model file!
    resolved = resolve_rapidocr_config("ru", lang_dir=lang_dir)
    assert resolved.model_path is not None
    assert resolved.model_path.parent == lang_dir / "rapidocr"
    assert resolved.model_root_dir == lang_dir / "rapidocr"

    # Removing `ru` deletes its recognition model cleanly (and warns about shared CYRILLIC langs).
    with pytest.warns(UserWarning, match="shared model"):
        assert remove_language("ru", lang_dir=lang_dir) is True
    assert not resolved.model_path.exists()


def test_unicode_schema_normalization_and_non_latin_grouping() -> None:
    # Non-Latin headers must preserve their script characters so distinct tables never collide.
    assert normalize_header_text("Дата") == "дата"
    assert normalize_header_text("Сумма (₽)") == "сумма"
    assert normalize_header_text("תאריך") == "תאריך"
    # Unicode casefold turns German ß -> ss so "Größe" matches "GRÖSSE".
    assert normalize_header_text("Größe") == "grösse"
    assert normalize_header_text("GRÖSSE") == "grösse"

    assert classify_cell("₪125.50") == "currency"
    assert classify_cell("₽4,500") == "currency"
    assert classify_cell("€45.00") == "currency"

    t1 = ExtractedTable(
        page_number=1,
        table_index_on_page=1,
        rows=[["Дата", "Сумма"], ["2026-01-01", "₽1,200"], ["2026-01-02", "₽2,400"]],
    )
    t2 = ExtractedTable(
        page_number=1,
        table_index_on_page=2,
        rows=[["Имя", "Возраст"], ["Иван", "34"], ["Анна", "29"]],
    )
    t3 = ExtractedTable(
        page_number=2,
        table_index_on_page=1,
        rows=[["Дата", "Сумма"], ["2026-01-03", "₽3,600"]],
    )
    groups, _ = group_tables([t1, t2, t3], ExtractionConfig(merge="schema"))
    assert len(groups) == 2
    assert groups[0].schema.headers == ("Дата", "Сумма")
    assert len(groups[0].rows) == 3
    assert groups[0].page_numbers == [1, 2]
    assert groups[1].schema.headers == ("Имя", "Возраст")
    assert len(groups[1].rows) == 2


def test_cli_languages_management_subcommands(sample_test_pdf: Path, tmp_path: Path) -> None:
    lang_dir = tmp_path / "cli_langs"

    # Default `pdf2csv-tables languages` (no subcommand) lists languages cleanly.
    res = runner.invoke(app, ["languages", "--lang-dir", str(lang_dir)])
    assert res.exit_code == 0
    assert "LATIN" in res.stdout
    assert "CYRILLIC" in res.stdout
    assert "PDF2CSV_LANG" in res.stdout

    # `languages add` + `languages list` + `languages remove`
    fake_onnx = tmp_path / "my_custom.onnx"
    fake_onnx.write_bytes(b"fake-onnx-model")
    res_add = runner.invoke(
        app,
        [
            "languages",
            "add",
            "my_lang",
            "--model",
            str(fake_onnx),
            "--name",
            "My Custom Lang",
            "--aliases",
            "mcl",
            "--lang-dir",
            str(lang_dir),
        ],
    )
    assert res_add.exit_code == 0, res_add.stdout
    assert "my_lang" in res_add.stdout

    res_list = runner.invoke(
        app,
        ["languages", "list", "--lang-dir", str(lang_dir)],
        env={"COLUMNS": "140"},
    )
    assert res_list.exit_code == 0
    assert "my_lang" in res_list.stdout
    assert "my_custom.onnx" in res_list.stdout

    res_rm = runner.invoke(app, ["languages", "remove", "my_lang", "--lang-dir", str(lang_dir)])
    assert res_rm.exit_code == 0

    # Verify PDF2CSV_LANG env var is honored (uninstalled custom code emits helpful hint).
    out_dir = tmp_path / "env_out"
    res_env = runner.invoke(
        app,
        ["extract", str(sample_test_pdf), "-o", str(out_dir), "--device", "cpu"],
        env={"PDF2CSV_LANG": "am", "PDF2CSV_LANG_DIR": str(lang_dir)},
    )
    assert res_env.exit_code == 0, res_env.stdout
    assert "languages add am" in " ".join(res_env.stdout.split())


def test_live_german_and_custom_onnx_pack_extraction(tmp_path: Path) -> None:
    """Live OCR test with `--lang de` AND executing a user-installed custom ONNX pack end-to-end."""
    img = render_table_page_image(
        [
            {
                "y_start": 240,
                "col_widths": [280, 440, 260, 260],
                "rows": [
                    ["Datum", "Beschreibung", "Größe", "Betrag"],
                    ["2026-01-10", "Bürostuhl", "Groß", "€149.00"],
                    ["2026-01-11", "Schreibtisch", "Mittel", "€299.50"],
                ],
            }
        ],
        title="Rechnung - Deutsch",
    )
    pdf_path = save_images_as_pdf([img], tmp_path / "german_invoice.pdf")

    res = extract_tables(
        pdf_path,
        ExtractionConfig(ocr_lang="de", device="cpu"),
    )
    assert len(res.groups) == 1
    g = res.groups[0]
    assert g.schema.has_header is True
    assert g.schema.num_columns == 4
    assert len(g.rows) == 2
    flat = " ".join(c for r in g.csv_rows() for c in r)
    assert "Datum" in flat
    assert "Betrag" in flat
    assert "149.00" in flat
    assert "299.50" in flat

    # Also prove a user-added custom ONNX pack runs real RapidOCR inference end-to-end
    # by staging the cached Latin ONNX model as a custom language pack `de_custom`.
    latin_onnx = next(
        (get_languages_dir() / "rapidocr").glob("*latin*rec*.onnx"),
        None,
    ) or next(_rapidocr_default_models_dir().glob("*latin*rec*.onnx"), None)
    assert latin_onnx is not None, "Expected cached *latin*rec*.onnx after running ocr_lang='de'"
    custom_dir = tmp_path / "custom_lang_dir"
    add_custom_language(
        "de_custom",
        name="Custom German Pack",
        model_path=latin_onnx,
        lang_dir=custom_dir,
    )
    res_custom = extract_tables(
        pdf_path,
        ExtractionConfig(ocr_lang="de_custom", lang_dir=custom_dir, device="cpu"),
    )
    assert res_custom.warnings == []
    assert len(res_custom.groups) == 1
    assert len(res_custom.groups[0].rows) == 2


def test_language_pack_security_path_traversal_symlinks_and_atomic_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lang_dir = tmp_path / "langs"
    (lang_dir / "packs").mkdir(parents=True)

    # 1. Path traversal in remove_language() must be rejected and never delete outside packs/.
    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    (victim_dir / "important.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid language code"):
        remove_language("../../victim_dir", lang_dir=lang_dir)
    assert victim_dir.is_dir()
    assert (victim_dir / "important.txt").is_file()

    # 2. Crafted zip declaring absolute or escaping paths inside language.json must be rejected.
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    abs_zip = tmp_path / "abs_manifest.zip"
    with zipfile.ZipFile(abs_zip, "w") as zf:
        zf.writestr(
            "language.json",
            json.dumps({"code": "evil1", "model_path": str(secret)}),
        )
    with pytest.raises(ValueError, match="Unsafe absolute path"):
        install_language_pack_from_path(abs_zip, lang_dir=lang_dir)

    rel_zip = tmp_path / "rel_escape.zip"
    with zipfile.ZipFile(rel_zip, "w") as zf:
        zf.writestr(
            "pack/language.json",
            json.dumps({"code": "evil2", "keys_path": "../../../secret.txt"}),
        )
    with pytest.raises(ValueError, match="Unsafe path escaping pack directory"):
        install_language_pack_from_path(rel_zip, lang_dir=lang_dir)

    # 3. Zip containing a POSIX symlink entry must be rejected.
    sym_zip = tmp_path / "sym_pack.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("pack/link.onnx")
        zi.create_system = 3  # Unix
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, str(secret))
        zf.writestr(
            "pack/language.json",
            json.dumps({"code": "evil3", "model_path": "link.onnx"}),
        )
    with pytest.raises(ValueError, match="Symlinks are not allowed"):
        install_language_pack_from_path(sym_zip, lang_dir=lang_dir)

    # 4. Source directory containing a symlink must be rejected.
    sym_dir = tmp_path / "sym_dir_pack"
    sym_dir.mkdir()
    (sym_dir / "rec.onnx").symlink_to(secret)
    (sym_dir / "language.json").write_text(
        json.dumps({"code": "evil4", "model_path": "rec.onnx"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Symlinks are not allowed"):
        install_language_pack_from_path(sym_dir, lang_dir=lang_dir)

    # 5. In-place reinstall of an already-installed pack directory must succeed without data loss.
    good_dir = tmp_path / "good_pack"
    good_dir.mkdir()
    (good_dir / "rec.onnx").write_bytes(b"real-onnx")
    (good_dir / "language.json").write_text(
        json.dumps({"code": "good_hy", "name": "Good", "model_path": "rec.onnx"}),
        encoding="utf-8",
    )
    installed = install_language_pack_from_path(good_dir, lang_dir=lang_dir)
    assert installed.pack_dir is not None
    reinstalled = install_language_pack_from_path(installed.pack_dir, lang_dir=lang_dir)
    assert reinstalled.model_path is not None and reinstalled.model_path.is_file()

    # 6. add_custom_language validates before mkdir AND disambiguates filename collisions.
    with pytest.raises(FileNotFoundError):
        add_custom_language("broken_pack", model_path=tmp_path / "nope.onnx", lang_dir=lang_dir)
    assert not (lang_dir / "packs" / "broken_pack").exists()

    rec_dir = tmp_path / "rec_src"
    det_dir = tmp_path / "det_src"
    rec_dir.mkdir()
    det_dir.mkdir()
    (rec_dir / "model.onnx").write_bytes(b"rec-bytes")
    (det_dir / "model.onnx").write_bytes(b"det-bytes")
    coll_pack = add_custom_language(
        "same_name",
        model_path=rec_dir / "model.onnx",
        det_model_path=det_dir / "model.onnx",
        lang_dir=lang_dir,
    )
    assert coll_pack.model_path is not None and coll_pack.det_model_path is not None
    assert coll_pack.model_path != coll_pack.det_model_path
    assert coll_pack.model_path.read_bytes() == b"rec-bytes"
    assert coll_pack.det_model_path.read_bytes() == b"det-bytes"

    # 7. CWD directory named `./de` must NOT shadow built-in `install_language("de")`
    #    and removing shared LATIN model warns & deletes downloaded dict too.
    cwd_dir = tmp_path / "cwd_test"
    cwd_dir.mkdir()
    (cwd_dir / "de").write_text("stray file", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    _mock_verified_rapidocr_http(monkeypatch, payload_bytes=b"mock-dl")
    dl_paths = install_language("de", lang_dir=lang_dir, include_base_models=False)
    assert any(p.suffix == ".onnx" for p in dl_paths)
    with pytest.warns(UserWarning, match="shared model"):
        assert remove_language("de", lang_dir=lang_dir) is True
    assert all(not p.exists() for p in dl_paths)

    # 8. resolve_rapidocr_config always defaults model_root_dir to user-writable lang_dir/rapidocr.
    res_default = resolve_rapidocr_config("en")
    assert res_default.model_root_dir == get_languages_dir() / "rapidocr"

    # 9. P2 #11: Invalid rapidocr_lang rejected before creating directories; invalid plugin codes
    #    & rapidocr_lang skipped cleanly; lightweight is_rtl_language works without RapidOCR.
    from pdf_table_extractor.languages import discover_plugin_languages, is_rtl_language

    with pytest.raises(ValueError, match="Unknown RapidOCR language"):
        add_custom_language("bad_rapid", rapidocr_lang="NOT_A_LANG", lang_dir=lang_dir)
    assert not (lang_dir / "packs" / "bad_rapid").exists()

    class _BadPluginEP:
        name = "bad_plugins"

        def load(self) -> Any:
            return lambda: [
                LanguagePack(code="../escape", name="Bad Code", rapidocr_lang="LATIN"),
                LanguagePack(code="bad_lang_ep", name="Bad Lang", rapidocr_lang="INVALID_SCRIPT"),
            ]

    monkeypatch.setattr(
        "pdf_table_extractor.languages.importlib_metadata.entry_points",
        lambda group="": [_BadPluginEP()] if group == "pdf_table_extractor.languages" else [],
    )
    assert discover_plugin_languages() == []

    assert is_rtl_language("ar") is True
    assert is_rtl_language("en") is False

    # Round 3 P2 #6: is_rtl_language must scan the language registry only once (not twice).
    import pdf_table_extractor.languages as _langs_mod

    reg_calls = 0
    real_get_reg = _langs_mod.get_language_registry

    def _counting_reg(ld: Path | str | None = None) -> Any:
        nonlocal reg_calls
        reg_calls += 1
        return real_get_reg(ld)

    monkeypatch.setattr(_langs_mod, "get_language_registry", _counting_reg)
    assert is_rtl_language("ar", lang_dir=lang_dir) is True
    assert reg_calls == 1


def test_review_fixes_copy_files_torch_engine_custom_lang_rec_and_empty_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rapidocr import LangRec

    from pdf_table_extractor.languages import load_installed_languages

    lang_dir = tmp_path / "langs"
    rec_onnx = tmp_path / "custom_ar.onnx"
    rec_onnx.write_bytes(b"fake-ar-onnx")

    # 1. copy_files=False is rejected cleanly instead of writing unloadable absolute manifests.
    with pytest.raises(ValueError, match="copy_files=False"):
        add_custom_language("ar_nocopy", model_path=rec_onnx, copy_files=False, lang_dir=lang_dir)

    # 2. Custom model_path pack honors explicit rapidocr_lang (e.g. ARABIC) and survives reload.
    added = add_custom_language(
        "ar_custom",
        model_path=rec_onnx,
        rapidocr_lang="ARABIC",
        rtl=True,
        lang_dir=lang_dir,
    )
    assert added.pack_dir is not None
    reloaded = load_installed_languages(lang_dir)
    assert [p.code for p in reloaded] == ["ar_custom"]
    resolved = resolve_rapidocr_config("ar_custom", lang_dir=lang_dir)
    assert resolved.lang_rec == LangRec.ARABIC
    assert resolved.model_path == added.model_path

    # 3. Corrupted installed manifest emits a warning instead of being silently swallowed.
    bad_dir = lang_dir / "packs" / "corrupt"
    bad_dir.mkdir(parents=True)
    (bad_dir / "language.json").write_text('{"code": "corrupt", "model_path": "/abs/x.onnx"}')
    with pytest.warns(UserWarning, match="Skipping invalid installed language pack"):
        still_valid = load_installed_languages(lang_dir)
    assert [p.code for p in still_valid] == ["ar_custom"]
    import shutil as _shutil

    _shutil.rmtree(bad_dir)

    # 4. Empty manifest (no model_path and no rapidocr_lang) is rejected on folder/zip install.
    empty_pack_dir = tmp_path / "empty_pack"
    empty_pack_dir.mkdir()
    (empty_pack_dir / "language.json").write_text(json.dumps({"code": "empty_one", "name": "E"}))
    with pytest.raises(ValueError, match="model_path.*rapidocr_lang"):
        install_language_pack_from_path(empty_pack_dir, lang_dir=lang_dir)

    # 5. install_language supports engine='torch' and 'both' (including ONNX fallback for 'el').
    _mock_verified_rapidocr_http(monkeypatch, payload_bytes=b"mock-weight")
    torch_paths = install_language("en", lang_dir=lang_dir, engine="torch")
    assert any(p.name.endswith(".pth") and "rec" in p.name for p in torch_paths)
    assert any(p.name.endswith(".pth") and "det" in p.name for p in torch_paths)

    both_paths = install_language("de", lang_dir=lang_dir, engine="both")
    assert any(p.suffix == ".onnx" for p in both_paths)
    assert any(p.suffix == ".pth" for p in both_paths)

    # Greek lacks Torch rec weights -> engine='torch' falls back to ONNX rec + Torch det.
    el_paths = install_language("el", lang_dir=lang_dir, engine="torch")
    assert any(p.suffix == ".onnx" and "el" in p.name for p in el_paths)
    assert any(p.suffix == ".pth" and "det" in p.name for p in el_paths)

    with pytest.raises(ValueError, match="Unsupported engine"):
        install_language("en", lang_dir=lang_dir, engine="invalid")  # type: ignore[arg-type]


def test_list_and_remove_language_support_torch_and_both_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 Medium #2: list_languages & remove_language track Torch .pth weights and dicts."""
    lang_dir = tmp_path / "torch_langs"
    # Isolate default RapidOCR package models dir so ambient ONNX weights don't mask Torch checks.
    monkeypatch.setattr(
        "pdf_table_extractor.languages._rapidocr_default_models_dir",
        lambda: tmp_path / "empty_pkg_models",
    )

    _mock_verified_rapidocr_http(monkeypatch, payload_bytes=b"mock-weight-payload")

    # 1. Torch-only install for 'ru' must show installed=True in list_languages and delete cleanly.
    ru_paths = install_language("ru", lang_dir=lang_dir, include_base_models=False, engine="torch")
    assert any(p.suffix == ".pth" for p in ru_paths)

    statuses = {s.code: s for s in list_languages(lang_dir)}
    assert statuses["ru"].installed is True
    assert statuses["ru"].model_file is not None and statuses["ru"].model_file.endswith(".pth")
    assert statuses["ru"].size_bytes > 0

    with pytest.warns(UserWarning, match="shared model"):
        assert remove_language("ru", lang_dir=lang_dir) is True
    assert all(not p.exists() for p in ru_paths)
    assert {s.code: s for s in list_languages(lang_dir)}["ru"].installed is False

    # 2. Both-engine install for 'de' sums cached ONNX + Torch weights and removes both cleanly.
    de_paths = install_language("de", lang_dir=lang_dir, include_base_models=False, engine="both")
    assert any(p.suffix == ".onnx" for p in de_paths)
    assert any(p.suffix == ".pth" for p in de_paths)

    de_status = {s.code: s for s in list_languages(lang_dir)}["de"]
    assert de_status.installed is True
    expected_model_bytes = sum(
        p.stat().st_size for p in set(de_paths) if p.suffix in (".onnx", ".pth")
    )
    assert de_status.size_bytes >= expected_model_bytes

    with pytest.warns(UserWarning, match="shared model"):
        assert remove_language("de", lang_dir=lang_dir) is True
    assert all(not p.exists() for p in de_paths)
    assert {s.code: s for s in list_languages(lang_dir)}["de"].installed is False


def test_install_language_verifies_sha256_on_fresh_and_cached_and_atomic_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High #3: install_language verifies SHA-256 on fresh & cached files, writes dict atomically,
    and rejects non-HTTPS redirects & oversized payloads.
    """
    import http.client

    from rapidocr.inference_engine.base import InferSession

    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)
    lang_dir = tmp_path / "verified_langs"

    # 1. Tampered fresh download fails SHA-256 verification and leaves zero files/parts behind.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, **_kw: _FakeLangHTTPResponse(
            b"tampered-bytes",
            final_url=req.full_url if hasattr(req, "full_url") else str(req),
        ),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        install_language("de", lang_dir=lang_dir, include_base_models=False)
    rapid_dir = lang_dir / "rapidocr"
    assert (list(rapid_dir.glob("*")) if rapid_dir.exists() else []) == []

    # 2. Pre-existing corrupted cached file is caught by SHA-256 check and replaced atomically.
    good_payload = b"good-verified-latin-onnx"
    _mock_verified_rapidocr_http(monkeypatch, payload_bytes=good_payload)
    rapid_dir.mkdir(parents=True, exist_ok=True)
    cached_latin = rapid_dir / "latin_PP-OCRv5_rec_mobile.onnx"
    cached_latin.write_bytes(b"corrupted-preexisting-garbage")

    installed = install_language("de", lang_dir=lang_dir, include_base_models=False)
    assert installed == [cached_latin]
    assert cached_latin.read_bytes() == good_payload
    assert list(rapid_dir.glob("*.part")) == []

    # 3. Non-HTTPS redirect rejected on install_language.
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeLangHTTPResponse(
            good_payload, final_url="http://insecure.example.com/model.onnx"
        ),
    )
    with pytest.raises(RuntimeError, match="non-HTTPS redirect"):
        install_language("ru", lang_dir=lang_dir, include_base_models=False)

    # 4. Interrupted dict_url download cleans up `.part` and leaves no truncated dict file.
    torch_payload = b"valid-torch-weight"
    expected_sha = hashlib.sha256(torch_payload).hexdigest()
    real_get_url = InferSession.get_model_url

    def _patched_url(file_info: Any) -> dict[str, str]:
        info = dict(real_get_url(file_info))
        if info.get("SHA256"):
            info["SHA256"] = expected_sha
        return info

    class _InterruptedDictResp:
        def __init__(self, url: str) -> None:
            self._url = url
            self._n = 0

        def geturl(self) -> str:
            return self._url

        def read(self, _n: int = -1) -> bytes:
            self._n += 1
            if self._n == 1:
                return b"partial-dict"
            raise http.client.IncompleteRead(b"partial-dict", expected=100)

        def __enter__(self) -> _InterruptedDictResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fail_on_dict(req: Any, **_kw: Any) -> Any:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith(".txt"):
            return _InterruptedDictResp(url)
        return _FakeLangHTTPResponse(torch_payload, final_url=url)

    monkeypatch.setattr(InferSession, "get_model_url", staticmethod(_patched_url))
    monkeypatch.setattr(urllib.request, "urlopen", _fail_on_dict)
    with pytest.raises(RuntimeError, match="Failed to download"):
        install_language("de", lang_dir=lang_dir, include_base_models=False, engine="torch")
    assert not (rapid_dir / "latin_dict.txt").exists()
    assert list(rapid_dir.glob("*.part")) == []


def test_offline_mode_enforced_across_languages_and_extract_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_test_pdf: Path
) -> None:
    """High #4: PDF2CSV_OFFLINE=1 blocks network downloads across languages.py & extract_tables."""
    from pdf_table_extractor.languages import (
        _BUILTIN_EXTERNAL_MODELS,
        ensure_external_builtin_model,
    )

    isolated_dir = tmp_path / "offline_empty"
    monkeypatch.setenv("PDF2CSV_OFFLINE", "1")
    monkeypatch.setattr(
        "pdf_table_extractor.languages._rapidocr_default_models_dir",
        lambda: tmp_path / "no_default_models",
    )

    def _forbid_net(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Network must never be called when PDF2CSV_OFFLINE=1")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_net)

    # 1. ensure_external_builtin_model fails cleanly offline without creating directories.
    with pytest.raises(RuntimeError, match="PDF2CSV_OFFLINE"):
        ensure_external_builtin_model("he", lang_dir=isolated_dir)
    assert not isolated_dir.exists()

    # Corrupted cached external file also fails cleanly offline.
    rapid_dir = isolated_dir / "rapidocr"
    rapid_dir.mkdir(parents=True)
    he_spec = _BUILTIN_EXTERNAL_MODELS["he"]
    (rapid_dir / he_spec.model_filename).write_bytes(b"corrupt-he")
    (rapid_dir / he_spec.keys_filename).write_bytes(b"corrupt-keys")
    with pytest.raises(RuntimeError, match="failed SHA-256 verification.*PDF2CSV_OFFLINE"):
        ensure_external_builtin_model("he", lang_dir=isolated_dir)

    # 2. resolve_rapidocr_config fails cleanly offline for missing models across all branches.
    empty2 = tmp_path / "offline_empty2"
    for lang_spec in ("auto", "en", "ru", "he", "unknown_xyz"):
        with pytest.raises(RuntimeError, match="PDF2CSV_OFFLINE"):
            resolve_rapidocr_config(lang_spec, lang_dir=empty2)

    # 3. E2E extract_tables fails cleanly with PDF2CSV_OFFLINE=1 when required model is uncached.
    with pytest.raises(RuntimeError, match="PDF2CSV_OFFLINE"):
        extract_tables(
            sample_test_pdf,
            ExtractionConfig(device="cpu", ocr_lang="ru", lang_dir=empty2),
        )


def test_read_only_lang_dir_custom_rapidocr_fields_dot_backups_bom_and_shape_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High #13/Low #9, Medium #10/#11/#12, Low #10."""
    from dataclasses import replace

    from rapidocr import LangRec

    from pdf_table_extractor.languages import (
        _BUILTIN_EXTERNAL_MODELS,
        _packs_mtime_signature,
        count_script_chars,
        detect_non_v6_script_from_text,
        ensure_external_builtin_model,
        load_installed_languages,
    )

    monkeypatch.delenv("PDF2CSV_OFFLINE", raising=False)

    # 1. High #13 / Low #9: BOM U+FEFF must NOT count as Arabic; U+FEFC still counts.
    assert count_script_chars("\ufeff" * 5, "ar") == 0
    assert detect_non_v6_script_from_text("\ufeff" * 4 + "Hello World") is None
    assert count_script_chars("\ufefc", "ar") == 1

    # 2. Medium #10: Read-only PDF2CSV_LANG_DIR resolves cached det_model_path & unknown fallback
    #    from default RapidOCR models dir, and ensure_external_builtin_model defers mkdir on hit.
    fake_pkg_models = tmp_path / "pkg_models"
    fake_pkg_models.mkdir()
    pkg_det = fake_pkg_models / "PP-OCRv6_det_small.onnx"
    pkg_en = fake_pkg_models / "PP-OCRv6_rec_small.onnx"
    pkg_det.write_bytes(b"pkg-det")
    pkg_en.write_bytes(b"pkg-en")
    monkeypatch.setattr(
        "pdf_table_extractor.languages._rapidocr_default_models_dir",
        lambda: fake_pkg_models,
    )

    ro_dir = tmp_path / "readonly_lang_dir"
    ro_dir.mkdir()
    # Intentionally no `rapidocr/` subdir inside `ro_dir`; make read-only on POSIX.
    ro_dir.chmod(0o555)
    try:
        res_auto = resolve_rapidocr_config("auto", lang_dir=ro_dir)
        assert res_auto.model_path == pkg_en
        assert res_auto.det_model_path == pkg_det

        res_en = resolve_rapidocr_config("en", lang_dir=ro_dir)
        assert res_en.model_path == pkg_en
        assert res_en.det_model_path == pkg_det

        res_unknown = resolve_rapidocr_config("zz_unknown", lang_dir=ro_dir)
        assert res_unknown.model_path == pkg_en
        assert res_unknown.det_model_path == pkg_det
        assert any("falling back to English" in w for w in res_unknown.warnings)
    finally:
        ro_dir.chmod(0o755)

    # Pre-cached valid external Hebrew model inside a read-only dir skips mkdir completely!
    ro_ext = tmp_path / "readonly_ext"
    ro_ext_rapid = ro_ext / "rapidocr"
    ro_ext_rapid.mkdir(parents=True)
    he_m_bytes = b"valid-he-model"
    he_k_bytes = b"valid-he-keys"
    monkeypatch.setitem(
        _BUILTIN_EXTERNAL_MODELS,
        "he",
        replace(
            _BUILTIN_EXTERNAL_MODELS["he"],
            model_sha256=hashlib.sha256(he_m_bytes).hexdigest(),
            keys_sha256=hashlib.sha256(he_k_bytes).hexdigest(),
        ),
    )
    he_spec = _BUILTIN_EXTERNAL_MODELS["he"]
    (ro_ext_rapid / he_spec.model_filename).write_bytes(he_m_bytes)
    (ro_ext_rapid / he_spec.keys_filename).write_bytes(he_k_bytes)
    ro_ext_rapid.chmod(0o555)
    ro_ext.chmod(0o555)
    try:
        m_p, k_p = ensure_external_builtin_model("he", lang_dir=ro_ext)
        assert m_p == ro_ext_rapid / he_spec.model_filename
        assert k_p == ro_ext_rapid / he_spec.keys_filename
    finally:
        ro_ext.chmod(0o755)
        ro_ext_rapid.chmod(0o755)

    # 3. Medium #11: Custom pack using `rapidocr_lang` forwards det/keys/shape/pad.
    custom_det = tmp_path / "c_det.onnx"
    custom_keys = tmp_path / "c_keys.txt"
    custom_det.write_bytes(b"det")
    custom_keys.write_text("a\nb\n", encoding="utf-8")
    register_language(
        LanguagePack(
            code="custom_latin_opts",
            name="Custom Latin Opts",
            rapidocr_lang="LATIN",
            det_model_path=custom_det,
            keys_path=custom_keys,
            rec_img_shape=(3, 48, 320),
            rec_pad_mode="white",
        )
    )
    try:
        res_opts = resolve_rapidocr_config("custom_latin_opts", lang_dir=tmp_path)
        assert res_opts.lang_rec == LangRec.LATIN
        assert res_opts.det_model_path == custom_det
        assert res_opts.keys_path == custom_keys
        assert res_opts.rec_img_shape == (3, 48, 320)
        assert res_opts.rec_pad_mode == "white"
    finally:
        assert unregister_language("custom_latin_opts") is True

    # 4. Medium #12: Leftover dot-prefixed backup dirs are ignored by loader & mtime signature.
    packs_lang_dir = tmp_path / "dot_packs"
    bak_dir = packs_lang_dir / "packs" / ".ghost_bak_999_deadbeef"
    bak_dir.mkdir(parents=True)
    (bak_dir / "rec.onnx").write_bytes(b"old")
    (bak_dir / "language.json").write_text(
        json.dumps({"code": "ghost", "model_path": "rec.onnx"}), encoding="utf-8"
    )
    assert load_installed_languages(packs_lang_dir) == []
    sig = _packs_mtime_signature(packs_lang_dir / "packs")
    assert sig is not None and sig[1] == ()

    # 5. Low #10: LanguagePack.from_dict rejects non-positive / invalid rec_img_shape.
    for bad_shape in ([3, 0, -1], [3, -48, 320], [2, 48, 320], [True, 48, 320], [3, 48], "bad", []):
        with pytest.raises(ValueError, match="Invalid rec_img_shape"):
            LanguagePack.from_dict(
                {"code": "badshape", "rapidocr_lang": "LATIN", "rec_img_shape": bad_shape}
            )
    good_pack = LanguagePack.from_dict(
        {"code": "okshape", "rapidocr_lang": "LATIN", "rec_img_shape": [3, 48, 320]}
    )
    assert good_pack.rec_img_shape == (3, 48, 320)


def test_language_pack_m25_security_and_rollback_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M25 + H16d: root-symlink, backslash traversal, malformed manifests, and atomic rollback."""
    from pdf_table_extractor import languages as langs_mod

    lang_dir = tmp_path / "m25_langs"

    # 1. Invalid code in LanguagePack.from_dict.
    with pytest.raises(ValueError, match="Invalid language code"):
        LanguagePack.from_dict({"code": "INVALID CODE!"})

    # 2. Root-symlink source directory is rejected.
    real_dir = tmp_path / "real_pack"
    real_dir.mkdir()
    (real_dir / "language.json").write_text(
        json.dumps({"code": "symroot", "rapidocr_lang": "LATIN"}), encoding="utf-8"
    )
    root_symlink = tmp_path / "link_pack"
    root_symlink.symlink_to(real_dir)
    with pytest.raises(ValueError, match="Symlinks are not allowed as language pack source"):
        install_language_pack_from_path(root_symlink, lang_dir=lang_dir)

    # 3. Windows-backslash traversal in language.json AND ZIP entries rejected on all platforms.
    bs_manifest_zip = tmp_path / "bs_manifest.zip"
    with zipfile.ZipFile(bs_manifest_zip, "w") as zf:
        zf.writestr(
            "pack/language.json",
            json.dumps({"code": "win_esc", "model_path": "..\\..\\evil.onnx"}),
        )
    with pytest.raises(ValueError, match="Unsafe path escaping pack directory"):
        install_language_pack_from_path(bs_manifest_zip, lang_dir=lang_dir)

    bs_entry_zip = tmp_path / "bs_entry.zip"
    with zipfile.ZipFile(bs_entry_zip, "w") as zf:
        zf.writestr("..\\..\\evil.onnx", "boom")
    with pytest.raises(ValueError, match="Unsafe path in language pack archive"):
        install_language_pack_from_path(bs_entry_zip, lang_dir=lang_dir)

    # 4. ZIP file entry resolving to work_root ("."), missing language.json, non-dict manifest,
    #    and missing referenced model file.
    dot_zip = tmp_path / "dot_entry.zip"
    with zipfile.ZipFile(dot_zip, "w") as zf:
        zf.writestr(".", "not-a-dir")
    with pytest.raises(ValueError, match="Unsafe path in language pack archive"):
        install_language_pack_from_path(dot_zip, lang_dir=lang_dir)

    no_manifest_zip = tmp_path / "no_manifest.zip"
    with zipfile.ZipFile(no_manifest_zip, "w") as zf:
        zf.writestr("readme.txt", "hi")
    with pytest.raises(ValueError, match="does not contain a `language.json`"):
        install_language_pack_from_path(no_manifest_zip, lang_dir=lang_dir)

    no_manifest_dir = tmp_path / "no_manifest_dir"
    no_manifest_dir.mkdir()
    with pytest.raises(ValueError, match="does not contain a `language.json`"):
        install_language_pack_from_path(no_manifest_dir, lang_dir=lang_dir)

    nondict_dir = tmp_path / "nondict_dir"
    nondict_dir.mkdir()
    (nondict_dir / "language.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        install_language_pack_from_path(nondict_dir, lang_dir=lang_dir)

    missing_ref_dir = tmp_path / "missing_ref_dir"
    missing_ref_dir.mkdir()
    (missing_ref_dir / "language.json").write_text(
        json.dumps({"code": "miss_m", "model_path": "absent.onnx"}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="Language pack missing model_path"):
        install_language_pack_from_path(missing_ref_dir, lang_dir=lang_dir)

    # 5. Atomic swap rollback restores previous pack intact when second os.replace fails.
    dst_dir = lang_dir / "packs" / "rollback_lang"
    dst_dir.mkdir(parents=True)
    (dst_dir / "marker.txt").write_text("old-version", encoding="utf-8")
    staged_dir = lang_dir / "packs" / ".staged_rollback"
    staged_dir.mkdir(parents=True)
    (staged_dir / "marker.txt").write_text("new-version", encoding="utf-8")

    real_replace = langs_mod._replace_file_with_retry
    calls = 0

    def _fail_second_replace(src: Path, dst: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated atomic swap failure")
        real_replace(src, dst)

    monkeypatch.setattr(langs_mod, "_replace_file_with_retry", _fail_second_replace)
    with pytest.raises(OSError, match="simulated atomic swap failure"):
        langs_mod._swap_directory_atomically(staged_dir, dst_dir)
    assert dst_dir.is_dir()
    assert (dst_dir / "marker.txt").read_text(encoding="utf-8") == "old-version"
    assert os.listdir(lang_dir / "packs")  # restored cleanly without corrupting dst_dir
