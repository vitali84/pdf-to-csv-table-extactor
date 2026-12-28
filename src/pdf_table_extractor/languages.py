"""Pluggable and user-installable RapidOCR language pack manager.

Language resolution precedence (highest first):
1. In-process registration via `register_language(LanguagePack(...))`
2. User-installed custom packs in `<lang_dir>/packs/<code>/language.json`
   (created via `add_custom_language`, `install_language_pack_from_path`, or CLI)
3. Third-party Python plugins discovered via `importlib.metadata.entry_points`
   under group `"pdf_table_extractor.languages"`
4. Built-in RapidOCR script & language catalog (downloads ONNX models on demand
   or pre-installed via `install_language` / `pdf2csv-tables languages install`)
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import uuid
import warnings as _warnings
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from pdf_table_extractor._download_utils import (
    DEFAULT_MAX_DICT_BYTES,
    DEFAULT_MAX_MODEL_BYTES,
    is_offline_mode,
)
from pdf_table_extractor._download_utils import (
    download_verified_file as _download_verified_url,
)
from pdf_table_extractor._download_utils import (
    replace_file_with_retry as _replace_file_with_retry,
)
from pdf_table_extractor._download_utils import (
    sha256_file as _sha256_file,
)

LANGUAGE_ENTRY_POINT_GROUP = "pdf_table_extractor.languages"
_PACK_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _validate_rec_img_shape(raw_shape: Any) -> tuple[int, int, int]:
    """Validate a `[C, H, W]` recognition image shape with `C in (1, 3)` and `H, W > 0`."""
    if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) != 3:
        raise ValueError(
            f"Invalid rec_img_shape {raw_shape!r}: expected a 3-element [C, H, W] sequence."
        )
    dims: list[int] = []
    for val in raw_shape:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(
                f"Invalid rec_img_shape {raw_shape!r}: all dimensions must be positive integers."
            )
        dims.append(val)
    c, h, w = dims
    if c not in (1, 3) or h <= 0 or w <= 0:
        raise ValueError(
            f"Invalid rec_img_shape {raw_shape!r}: channels must be 1 or 3 and H, W must be > 0."
        )
    return (c, h, w)


def _is_unsafe_relative_path_str(raw_str: str) -> bool:
    """Return True if `raw_str` is absolute on POSIX or Windows (including drive/UNC paths)."""
    if not raw_str:
        return False
    if raw_str.startswith(("/", "\\")):
        return True
    win = PureWindowsPath(raw_str)
    return bool(win.drive or win.root or win.is_absolute())


MAX_PACK_ZIP_FILES = 64
MAX_PACK_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB cap against ZIP bombs

LanguageSource = Literal["builtin", "installed", "registered", "plugin"]
RecPadMode = Literal["zero", "white"]


@dataclass(frozen=True, slots=True)
class _ExternalModelSpec:
    """Verified downloadable ONNX recognition model bundled as a built-in language."""

    model_filename: str
    model_url: str
    model_sha256: str
    keys_filename: str
    keys_url: str
    keys_sha256: str
    rec_pad_mode: RecPadMode = "white"
    target_label: str = "SVTRv2-CTC"


# Apache-2.0 Hebrew SVTRv2 INT8 CTC model from Rivok/paddleocr-hebrew (logical RTL Unicode order).
_BUILTIN_EXTERNAL_MODELS: dict[str, _ExternalModelSpec] = {
    "he": _ExternalModelSpec(
        model_filename="he_svtrv2_ctc_int8.onnx",
        model_url=(
            "https://huggingface.co/Rivok/paddleocr-hebrew/resolve/main/server-svtrv2/ctc.int8.onnx"
        ),
        model_sha256="c1121cc6470eefe091cfaa72cd72ee5d257f9adde57badb1bbf54297622830d7",
        keys_filename="he_charset_v2f.txt",
        keys_url="https://huggingface.co/Rivok/paddleocr-hebrew/resolve/main/charset_v2f.txt",
        keys_sha256="1bdb9e6baaf155ba0661c1a0687bd84ad2bb140a912e0a7c8e5c10eb496b4766",
        rec_pad_mode="white",
        target_label="SVTRv2-CTC (he)",
    ),
}
_EXTERNAL_DOWNLOAD_LOCK = threading.Lock()

# Scripts not covered by default PP-OCRv6_rec_small (EN + 48 Latin + ZH + ZH_TW + JA),
# probed on-demand during `ocr_lang="auto"` ONLY when already installed locally.
# Fast mobile models are ordered before heavyweight Hebrew SVTRv2 INT8 when unhinted.
AUTO_PROBE_CORE_SCRIPTS: tuple[str, ...] = ("cyrillic", "ar", "ko", "hi", "th", "el", "he")
AUTO_PROBE_EXTRA_SCRIPTS: tuple[str, ...] = ("ta", "te", "ka")

_AUTO_PROBE_CACHE_LOCK = threading.Lock()
_AUTO_PROBE_CACHE: dict[tuple[Any, ...], tuple[tuple[str, ...], tuple[str, ...]]] = {}
_MAX_AUTO_PROBE_CACHE_ENTRIES = 64


@dataclass(frozen=True, slots=True)
class LanguagePack:
    """Descriptor for a built-in, user-installed, or plugin-registered RapidOCR language."""

    code: str
    name: str = ""
    aliases: tuple[str, ...] = ()
    source: LanguageSource = "registered"
    # Built-in RapidOCR `LangRec` member name (e.g. "EN", "LATIN", "CYRILLIC", "ARABIC", "JAPAN"):
    rapidocr_lang: str | None = None
    # Custom RapidOCR / PaddleOCR ONNX model paths (overrides built-in model when set):
    model_path: Path | None = None
    keys_path: Path | None = None
    det_model_path: Path | None = None
    rec_img_shape: tuple[int, int, int] | None = None
    rec_pad_mode: RecPadMode = "zero"
    rtl: bool = False
    description: str = ""
    pack_dir: Path | None = None

    def to_dict(self, *, relative_to: Path | None = None) -> dict[str, Any]:
        """Serialize this language pack to a JSON-compatible dictionary."""

        def _fmt_path(p: Path | None) -> str | None:
            if p is None:
                return None
            if relative_to is not None:
                try:
                    return str(p.resolve().relative_to(relative_to.resolve()))
                except ValueError:
                    pass
            return str(p)

        data: dict[str, Any] = {
            "code": self.code,
            "name": self.name or self.code,
            "aliases": list(self.aliases),
        }
        if self.rapidocr_lang is not None:
            data["rapidocr_lang"] = self.rapidocr_lang
        if self.model_path is not None:
            data["model_path"] = _fmt_path(self.model_path)
        if self.keys_path is not None:
            data["keys_path"] = _fmt_path(self.keys_path)
        if self.det_model_path is not None:
            data["det_model_path"] = _fmt_path(self.det_model_path)
        if self.rec_img_shape is not None:
            data["rec_img_shape"] = list(self.rec_img_shape)
        if self.rec_pad_mode != "zero":
            data["rec_pad_mode"] = self.rec_pad_mode
        if self.rtl:
            data["rtl"] = True
        if self.description:
            data["description"] = self.description
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        base_dir: Path | None = None,
        source: LanguageSource = "installed",
        strict_base_dir: bool = False,
    ) -> LanguagePack:
        """Load a `LanguagePack` from a parsed `language.json` dictionary.

        When `strict_base_dir=True` and `base_dir` is provided, every declared file path must be
        relative and resolve inside `base_dir` (prevents arbitrary host file reads from untrusted
        language pack archives/folders).
        """
        raw_code = str(data.get("code", "")).strip().lower().replace("-", "_")
        if not _PACK_CODE_RE.match(raw_code):
            raise ValueError(
                f"Invalid language code {raw_code!r}. Use lowercase letters, digits, '_' or '-'."
            )

        resolved_base = base_dir.resolve() if base_dir is not None else None

        def _resolve_path(val: Any, field_name: str) -> Path | None:
            if not val:
                return None
            raw_str = str(val)
            p = Path(raw_str)
            if strict_base_dir and resolved_base is not None:
                if p.is_absolute() or _is_unsafe_relative_path_str(raw_str):
                    raise ValueError(
                        f"Unsafe absolute path for {field_name!r} in language.json: {raw_str!r}"
                    )
                rel_parts = [part for part in raw_str.replace("\\", "/").split("/") if part]
                normalized_rel = Path(*rel_parts)
                resolved = (resolved_base / normalized_rel).resolve()
                if not resolved.is_relative_to(resolved_base):
                    raise ValueError(
                        f"Unsafe path escaping pack directory for {field_name!r} "
                        f"in language.json: {raw_str!r}"
                    )
                return resolved
            if not p.is_absolute() and resolved_base is not None:
                return (resolved_base / p).resolve()
            return p

        raw_shape = data.get("rec_img_shape")
        if raw_shape is None:
            raw_shape = data.get("rapidocr_rec_img_shape")
        rec_shape: tuple[int, int, int] | None = (
            _validate_rec_img_shape(raw_shape) if raw_shape is not None else None
        )

        raw_aliases = data.get("aliases") or ()
        aliases = tuple(
            str(a).strip().lower() for a in raw_aliases if isinstance(a, str) and a.strip()
        )

        raw_rapidocr_lang = (
            str(data["rapidocr_lang"]).strip().upper() if data.get("rapidocr_lang") else None
        )
        if raw_rapidocr_lang is not None and strict_base_dir:
            raw_rapidocr_lang = _validate_rapidocr_lang_name(raw_rapidocr_lang)

        raw_pad_mode = str(data.get("rec_pad_mode") or "zero").strip().lower()
        pad_mode: RecPadMode = "white" if raw_pad_mode == "white" else "zero"

        return cls(
            code=raw_code,
            name=str(data.get("name") or raw_code),
            aliases=aliases,
            source=source,
            rapidocr_lang=raw_rapidocr_lang,
            model_path=_resolve_path(
                data.get("model_path") or data.get("rapidocr_model_path"), "model_path"
            ),
            keys_path=_resolve_path(
                data.get("keys_path") or data.get("rapidocr_keys_path"), "keys_path"
            ),
            det_model_path=_resolve_path(
                data.get("det_model_path") or data.get("rapidocr_det_model_path"),
                "det_model_path",
            ),
            rec_img_shape=rec_shape,
            rec_pad_mode=pad_mode,
            rtl=bool(data.get("rtl", False)),
            description=str(data.get("description") or ""),
            pack_dir=resolved_base,
        )


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    """Normalized representation of a user's language configuration."""

    raw: str
    codes: tuple[str, ...]

    @property
    def primary(self) -> str:
        return self.codes[0] if self.codes else "en"


@dataclass(frozen=True, slots=True)
class ResolvedRapidOCRLanguage:
    """Concrete RapidOCR recognition configuration resolved for a user language spec."""

    lang_rec: Any
    ocr_version: Any | None = None
    model_type: Any | None = None
    model_path: Path | None = None
    keys_path: Path | None = None
    det_model_path: Path | None = None
    rec_img_shape: tuple[int, int, int] | None = None
    rec_pad_mode: RecPadMode = "zero"
    external_model_code: str | None = None
    model_root_dir: Path | None = None
    pack: LanguagePack | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class LanguageStatus:
    """Inventory record for `list_languages()` and `pdf2csv-tables languages`."""

    code: str
    name: str
    source: LanguageSource
    aliases: tuple[str, ...]
    rapidocr_target: str
    installed: bool
    model_file: str | None = None
    size_bytes: int = 0
    description: str = ""


# Built-in RapidOCR language & script catalog (zero-config defaults).
_BUILTIN_PACKS: tuple[LanguagePack, ...] = (
    LanguagePack(
        code="en",
        name="English",
        aliases=("eng", "english"),
        source="builtin",
        rapidocr_lang="EN",
        description="Default multilingual PP-OCRv6 model (English & Latin scripts)",
    ),
    LanguagePack(
        code="latin",
        name="Latin (Global)",
        aliases=(
            "la",
            "sk",
            "sl",
            "lt",
            "lv",
            "et",
            "is",
            "sq",
            "bs",
            "eu",
            "gl",
            "ga",
            "cy",
            "mt",
            "lb",
            "ku",
            "mi",
            "oc",
            "qu",
            "rm",
            "rs_latin",
            "sr_latn",
            "sr-latn",
        ),
        source="builtin",
        rapidocr_lang="LATIN",
        description=(
            "Dedicated RapidOCR LATIN (latin_PP-OCRv5) script model "
            "for explicit --lang latin & regional Latin aliases"
        ),
    ),
    # Named Latin languages route to PP-OCRv6_rec_small (LangRec.EN), which matches or beats
    # latin_PP-OCRv5 across all 25 named Latin fixtures (including Hungarian ő/ű, Romanian ă/ț,
    # Polish ł, Nordic å/ä/ö, Turkish ı/ş, Azerbaijani ə, and zero extra model downloads).
    LanguagePack(
        code="de",
        name="German",
        aliases=("deu", "ger", "german"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="fr",
        name="French",
        aliases=("fra", "fre", "french"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="es",
        name="Spanish",
        aliases=("spa", "spanish"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="it",
        name="Italian",
        aliases=("ita", "italian"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="pt",
        name="Portuguese",
        aliases=("por", "portuguese"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="nl",
        name="Dutch",
        aliases=("nld", "dutch"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="pl",
        name="Polish",
        aliases=("pol", "polish"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="sv",
        name="Swedish",
        aliases=("swe", "swedish"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="da",
        name="Danish",
        aliases=("dan", "danish"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="fi",
        name="Finnish",
        aliases=("fin", "finnish"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="no",
        name="Norwegian",
        aliases=("nor", "nb", "nn", "norwegian"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="cs",
        name="Czech",
        aliases=("ces", "cze", "czech"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="hu",
        name="Hungarian",
        aliases=("hun", "hungarian"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="ro",
        name="Romanian",
        aliases=("ron", "romanian"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="tr",
        name="Turkish",
        aliases=("tur", "turkish"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="vi",
        name="Vietnamese",
        aliases=("vie", "vietnamese"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="id",
        name="Indonesian",
        aliases=("ind", "indonesian"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="sw",
        name="Swahili",
        aliases=("swa", "swahili"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="tl",
        name="Tagalog / Filipino",
        aliases=("tgl", "fil", "filipino", "tagalog"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="ms",
        name="Malay",
        aliases=("msa", "may", "malay"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="uz",
        name="Uzbek",
        aliases=("uzb", "uzbek"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="az",
        name="Azerbaijani",
        aliases=("aze", "azerbaijani"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="af",
        name="Afrikaans",
        aliases=("afr", "afrikaans"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="ca",
        name="Catalan",
        aliases=("cat", "catalan"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="hr",
        name="Croatian",
        aliases=("hrv", "croatian"),
        source="builtin",
        rapidocr_lang="EN",
    ),
    LanguagePack(
        code="cyrillic",
        name="Cyrillic",
        aliases=("mn", "abq", "ava", "che", "dar", "inh", "kbd", "lbe", "lez", "tab"),
        source="builtin",
        rapidocr_lang="CYRILLIC",
        description="Shared Cyrillic script model",
    ),
    LanguagePack(
        code="ru",
        name="Russian",
        aliases=("rus", "russian"),
        source="builtin",
        rapidocr_lang="CYRILLIC",
    ),
    LanguagePack(
        code="uk",
        name="Ukrainian",
        aliases=("ukr", "ukrainian"),
        source="builtin",
        rapidocr_lang="CYRILLIC",
    ),
    LanguagePack(
        code="bg",
        name="Bulgarian",
        aliases=("bul", "bulgarian"),
        source="builtin",
        rapidocr_lang="CYRILLIC",
    ),
    LanguagePack(
        code="sr",
        name="Serbian",
        aliases=("srp", "serbian", "rs_cyrillic"),
        source="builtin",
        rapidocr_lang="CYRILLIC",
    ),
    LanguagePack(
        code="be",
        name="Belarusian",
        aliases=("bel", "belarusian"),
        source="builtin",
        rapidocr_lang="CYRILLIC",
    ),
    LanguagePack(
        code="eslav",
        name="East Slavic",
        aliases=(),
        source="builtin",
        rapidocr_lang="ESLAV",
    ),
    LanguagePack(
        code="ar",
        name="Arabic",
        aliases=("ara", "arabic", "ug", "uig", "uyghur"),
        source="builtin",
        rapidocr_lang="ARABIC",
        rtl=True,
    ),
    LanguagePack(
        code="fa",
        name="Persian",
        aliases=("fas", "per", "persian", "farsi"),
        source="builtin",
        rapidocr_lang="ARABIC",
        rtl=True,
    ),
    LanguagePack(
        code="ur",
        name="Urdu",
        aliases=("urd", "urdu"),
        source="builtin",
        rapidocr_lang="ARABIC",
        rtl=True,
    ),
    LanguagePack(
        code="he",
        name="Hebrew",
        aliases=("heb", "iw", "hebrew"),
        source="builtin",
        rapidocr_lang=None,
        rec_pad_mode="white",
        rtl=True,
        description=(
            "Hebrew + English SVTRv2 INT8 CTC ONNX model "
            "(Rivok/paddleocr-hebrew, Apache-2.0, logical RTL order)"
        ),
    ),
    LanguagePack(
        code="zh",
        name="Chinese (Simplified)",
        aliases=("ch", "chi_sim", "ch_sim", "chinese"),
        source="builtin",
        rapidocr_lang="CH",
    ),
    LanguagePack(
        code="zh_tw",
        name="Chinese (Traditional)",
        aliases=("zh-tw", "ch_tra", "chinese_cht"),
        source="builtin",
        rapidocr_lang="CHINESE_CHT",
    ),
    LanguagePack(
        code="ja",
        name="Japanese",
        aliases=("jpn", "japan", "japanese"),
        source="builtin",
        rapidocr_lang="JAPAN",
    ),
    LanguagePack(
        code="ko",
        name="Korean",
        aliases=("kor", "korean"),
        source="builtin",
        rapidocr_lang="KOREAN",
    ),
    LanguagePack(
        code="hi",
        name="Hindi",
        aliases=("hin", "hindi"),
        source="builtin",
        rapidocr_lang="DEVANAGARI",
    ),
    LanguagePack(
        code="mr",
        name="Marathi",
        aliases=("mar", "marathi"),
        source="builtin",
        rapidocr_lang="DEVANAGARI",
    ),
    LanguagePack(
        code="ne",
        name="Nepali",
        aliases=("nep", "nepali"),
        source="builtin",
        rapidocr_lang="DEVANAGARI",
    ),
    LanguagePack(
        code="devanagari",
        name="Devanagari",
        aliases=("sa", "bho", "mai", "gom", "bh", "ang", "bgc", "mah", "new", "pi", "sck"),
        source="builtin",
        rapidocr_lang="DEVANAGARI",
        description="Shared Devanagari script model",
    ),
    LanguagePack(
        code="th",
        name="Thai",
        aliases=("tha", "thai"),
        source="builtin",
        rapidocr_lang="TH",
    ),
    LanguagePack(
        code="el",
        name="Greek",
        aliases=("ell", "greek"),
        source="builtin",
        rapidocr_lang="EL",
    ),
    LanguagePack(
        code="ta",
        name="Tamil",
        aliases=("tamil",),
        source="builtin",
        rapidocr_lang="TA",
    ),
    LanguagePack(
        code="te",
        name="Telugu",
        aliases=("telugu",),
        source="builtin",
        rapidocr_lang="TE",
    ),
    LanguagePack(
        code="ka",
        name="Kannada",
        aliases=("kannada",),
        source="builtin",
        rapidocr_lang="KA",
    ),
)

# In-process registry populated via `register_language(...)`.
_REGISTERED_PACKS_LOCK = threading.RLock()
_REGISTERED_PACKS: dict[str, LanguagePack] = {}
# Cache plugin entry-point discovery keyed by the `entry_points` callable identity so
# repeated per-page lookups avoid re-scanning dist-info while still honoring monkeypatches.
_PLUGIN_CACHE_LOCK = threading.Lock()
_PLUGIN_DISCOVERY_CACHE: tuple[Any, tuple[LanguagePack, ...]] | None = None


def get_languages_dir(lang_dir: Path | str | None = None) -> Path:
    """Return the root directory where user-installed language packs and models are stored."""
    if lang_dir is not None:
        return Path(lang_dir).expanduser()
    env_dir = os.environ.get("PDF2CSV_LANG_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return base / "pdf-to-csv-table-extractor" / "languages"


def register_language(pack: LanguagePack) -> LanguagePack:
    """Register a custom `LanguagePack` in-process (highest resolution precedence)."""
    code = pack.code.strip().lower().replace("-", "_")
    if not _PACK_CODE_RE.match(code):
        raise ValueError(
            f"Invalid language code {pack.code!r}. Use lowercase letters, digits, '_' or '-'."
        )
    valid_shape = (
        _validate_rec_img_shape(pack.rec_img_shape) if pack.rec_img_shape is not None else None
    )
    normalized = LanguagePack(
        code=code,
        name=pack.name or code,
        aliases=tuple(a.strip().lower() for a in pack.aliases if a.strip()),
        source="registered",
        rapidocr_lang=pack.rapidocr_lang.strip().upper() if pack.rapidocr_lang else None,
        model_path=Path(pack.model_path) if pack.model_path else None,
        keys_path=Path(pack.keys_path) if pack.keys_path else None,
        det_model_path=Path(pack.det_model_path) if pack.det_model_path else None,
        rec_img_shape=valid_shape,
        rec_pad_mode=pack.rec_pad_mode,
        rtl=pack.rtl,
        description=pack.description,
        pack_dir=pack.pack_dir,
    )
    with _REGISTERED_PACKS_LOCK:
        _REGISTERED_PACKS[code] = normalized
    with _AUTO_PROBE_CACHE_LOCK:
        _AUTO_PROBE_CACHE.clear()
    return normalized


def unregister_language(code: str) -> bool:
    """Remove an in-process registered language pack."""
    key = code.strip().lower().replace("-", "_")
    with _REGISTERED_PACKS_LOCK:
        removed = _REGISTERED_PACKS.pop(key, None) is not None
    if removed:
        with _AUTO_PROBE_CACHE_LOCK:
            _AUTO_PROBE_CACHE.clear()
    return removed


def discover_plugin_languages() -> list[LanguagePack]:
    """Discover language packs exposed via `pdf_table_extractor.languages` entry points."""
    global _PLUGIN_DISCOVERY_CACHE

    ep_fn = importlib_metadata.entry_points
    with _PLUGIN_CACHE_LOCK:
        if _PLUGIN_DISCOVERY_CACHE is not None and _PLUGIN_DISCOVERY_CACHE[0] is ep_fn:
            return list(_PLUGIN_DISCOVERY_CACHE[1])

    discovered: list[LanguagePack] = []
    try:
        eps = ep_fn(group=LANGUAGE_ENTRY_POINT_GROUP)
    except Exception:
        return discovered

    for ep in eps:
        try:
            loaded = ep.load()
            result = loaded() if callable(loaded) else loaded
            items: Sequence[Any]
            if isinstance(result, LanguagePack):
                items = (result,)
            elif isinstance(result, dict):
                pack = LanguagePack.from_dict(result, source="plugin", strict_base_dir=True)
                if pack.rapidocr_lang:
                    _validate_rapidocr_lang_name(pack.rapidocr_lang)
                items = (pack,)
            elif isinstance(result, (list, tuple)):
                items = result
            else:
                continue

            for item in items:
                try:
                    if isinstance(item, LanguagePack):
                        clean_code = item.code.strip().lower().replace("-", "_")
                        if not _PACK_CODE_RE.match(clean_code):
                            continue
                        valid_rapid = (
                            _validate_rapidocr_lang_name(item.rapidocr_lang)
                            if item.rapidocr_lang
                            else None
                        )
                        discovered.append(
                            LanguagePack(
                                code=clean_code,
                                name=item.name or clean_code,
                                aliases=tuple(a.strip().lower() for a in item.aliases if a.strip()),
                                source="plugin",
                                rapidocr_lang=valid_rapid,
                                model_path=item.model_path,
                                keys_path=item.keys_path,
                                det_model_path=item.det_model_path,
                                rec_img_shape=item.rec_img_shape,
                                rec_pad_mode=item.rec_pad_mode,
                                rtl=item.rtl,
                                description=item.description,
                                pack_dir=item.pack_dir,
                            )
                        )
                    elif isinstance(item, dict):
                        pack = LanguagePack.from_dict(item, source="plugin", strict_base_dir=True)
                        if pack.rapidocr_lang:
                            _validate_rapidocr_lang_name(pack.rapidocr_lang)
                        discovered.append(pack)
                except ValueError:
                    continue
        except Exception:
            # Never let a misbehaving third-party plugin break extraction.
            continue

    with _PLUGIN_CACHE_LOCK:
        _PLUGIN_DISCOVERY_CACHE = (ep_fn, tuple(discovered))
    return discovered


def load_installed_languages(lang_dir: Path | str | None = None) -> list[LanguagePack]:
    """Load user-installed custom language packs from `<lang_dir>/packs/*/language.json`."""
    packs_root = get_languages_dir(lang_dir) / "packs"
    if not packs_root.is_dir():
        return []

    installed: list[LanguagePack] = []
    for manifest_path in sorted(packs_root.glob("*/language.json")):
        if manifest_path.parent.name.startswith("."):
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                installed.append(
                    LanguagePack.from_dict(
                        data,
                        base_dir=manifest_path.parent,
                        source="installed",
                        strict_base_dir=True,
                    )
                )
        except Exception as exc:
            _warnings.warn(
                f"Skipping invalid installed language pack {manifest_path}: {exc}",
                stacklevel=2,
            )
            continue
    return installed


def get_language_registry(
    lang_dir: Path | str | None = None,
) -> tuple[dict[str, LanguagePack], dict[str, str]]:
    """Build merged `(packs_by_code, alias_to_code)` respecting source precedence."""
    packs: dict[str, LanguagePack] = {}
    aliases: dict[str, str] = {}

    def _apply(pack: LanguagePack) -> None:
        packs[pack.code] = pack
        aliases[pack.code] = pack.code
        for alias in pack.aliases:
            aliases[alias.lower()] = pack.code

    for builtin_pack in _BUILTIN_PACKS:
        _apply(builtin_pack)
    for plugin_pack in discover_plugin_languages():
        _apply(plugin_pack)
    for installed_pack in load_installed_languages(lang_dir):
        _apply(installed_pack)
    with _REGISTERED_PACKS_LOCK:
        registered_snapshot = list(_REGISTERED_PACKS.values())
    for registered_pack in registered_snapshot:
        _apply(registered_pack)

    return packs, aliases


def _validate_rapidocr_lang_name(raw_name: str) -> str:
    """Validate and normalize a RapidOCR `LangRec` member name (e.g. 'LATIN', 'CYRILLIC')."""
    from rapidocr import LangRec

    normalized = raw_name.strip().upper()
    valid_members = LangRec.__members__
    if normalized not in valid_members:
        allowed = ", ".join(sorted(valid_members))
        raise ValueError(
            f"Unknown RapidOCR language {raw_name!r}. Valid LangRec values: {allowed}."
        )
    return normalized


def _parse_language_tokens(
    ocr_lang: str | None,
    alias_map: dict[str, str],
) -> LanguageSpec:
    raw = (ocr_lang or "en").strip()
    if not raw:
        return LanguageSpec(raw="en", codes=("en",))

    tokens = [part.strip().lower() for part in raw.replace("+", ",").replace(";", ",").split(",")]
    codes: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        canonical = alias_map.get(tok, alias_map.get(tok.replace("-", "_"), tok))
        if canonical not in codes:
            codes.append(canonical)
    if not codes:
        codes = ["en"]
    return LanguageSpec(raw=raw, codes=tuple(codes))


def is_auto_language(ocr_lang: str | None) -> bool:
    """Return True if the caller requested automatic OCR script detection (`ocr_lang='auto'`)."""
    return (ocr_lang or "").strip().lower() == "auto"


def is_rtl_language(
    ocr_lang: str | None,
    *,
    lang_dir: Path | str | None = None,
) -> bool:
    """Return True if the resolved primary language pack is right-to-left (no RapidOCR import)."""
    if is_auto_language(ocr_lang):
        return False
    packs, alias_map = get_language_registry(lang_dir)
    spec = _parse_language_tokens(ocr_lang, alias_map)
    ordered = [c for c in spec.codes if c != "en"] + [c for c in spec.codes if c == "en"]
    for code in ordered:
        pack = packs.get(code)
        if pack is not None:
            return bool(pack.rtl)
    return False


def count_script_chars(text: str, script_code: str) -> int:
    """Count characters in `text` belonging to `script_code`'s Unicode script range(s)."""
    if not text:
        return 0
    code = script_code.strip().lower()
    count = 0
    for ch in text:
        cp = ord(ch)
        if code in ("cyrillic", "ru", "uk", "bg", "sr", "be", "eslav"):
            if 0x0400 <= cp <= 0x052F:
                count += 1
        elif code in ("ar", "fa", "ur", "arabic"):
            if (
                0x0600 <= cp <= 0x06FF
                or 0x0750 <= cp <= 0x077F
                or 0x08A0 <= cp <= 0x08FF
                or 0xFB50 <= cp <= 0xFDFF
                or 0xFE70 <= cp <= 0xFEFC
            ):
                count += 1
        elif code in ("he", "heb", "iw", "hebrew"):
            if 0x0590 <= cp <= 0x05FF or 0xFB1D <= cp <= 0xFB4F:
                count += 1
        elif code in ("ko", "kor", "korean"):
            if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
                count += 1
        elif code in ("hi", "mr", "ne", "devanagari"):
            if 0x0900 <= cp <= 0x097F:
                count += 1
        elif code in ("th", "thai"):
            if 0x0E00 <= cp <= 0x0E7F:
                count += 1
        elif code in ("el", "greek"):
            if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
                count += 1
        elif code in ("ta", "tamil"):
            if 0x0B80 <= cp <= 0x0BFF:
                count += 1
        elif code in ("te", "telugu"):
            if 0x0C00 <= cp <= 0x0C7F:
                count += 1
        elif code in ("ka", "kannada"):
            if 0x0C80 <= cp <= 0x0CFF:
                count += 1
        elif code in ("ja", "jp", "japan", "japanese"):
            if 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
                count += 1
        elif code in ("zh", "zh_tw", "ch", "chinese"):
            if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
                count += 1
        elif code == "latin_ext" and (0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF):
            count += 1
    return count


def map_hint_to_probe_script(
    hint: str | None,
    *,
    lang_dir: Path | str | None = None,
) -> str | None:
    """Map an optional user/locale language hint to a non-v6 auto-probe script key, if any."""
    if not hint or is_auto_language(hint):
        return None
    packs, alias_map = get_language_registry(lang_dir)
    spec = _parse_language_tokens(hint, alias_map)
    for code in spec.codes:
        if code in AUTO_PROBE_CORE_SCRIPTS or code in AUTO_PROBE_EXTRA_SCRIPTS:
            return code
        pack = packs.get(code)
        if pack is None:
            continue
        if pack.code == "he":
            return "he"
        rapid = (pack.rapidocr_lang or "").upper()
        rapid_to_probe = {
            "CYRILLIC": "cyrillic",
            "ESLAV": "cyrillic",
            "ARABIC": "ar",
            "KOREAN": "ko",
            "DEVANAGARI": "hi",
            "TH": "th",
            "EL": "el",
            "TA": "ta",
            "TE": "te",
            "KA": "ka",
        }
        if rapid in rapid_to_probe:
            return rapid_to_probe[rapid]
    return None


def detect_non_v6_script_from_text(text: str, *, min_chars: int = 4) -> str | None:
    """Return the dominant non-v6 probe script present in Unicode `text`, or `None`."""
    if not text:
        return None
    best_code: str | None = None
    best_count = 0
    for code in (*AUTO_PROBE_CORE_SCRIPTS, *AUTO_PROBE_EXTRA_SCRIPTS):
        cnt = count_script_chars(text, code)
        if cnt > best_count:
            best_count = cnt
            best_code = code
    if best_code is not None and best_count >= min_chars:
        return best_code
    return None


def canonical_detected_lang_code(
    winning_script: str,
    *,
    hint: str | None = None,
    sample_text: str = "",
    lang_dir: Path | str | None = None,
) -> str:
    """Convert an auto-detected script family into a clean canonical ISO/pack language code."""
    script = winning_script.strip().lower()
    hint_code: str | None = None
    if hint and not is_auto_language(hint):
        _, alias_map = get_language_registry(lang_dir)
        spec = _parse_language_tokens(hint, alias_map)
        non_en = [c for c in spec.codes if c != "en"]
        hint_code = non_en[0] if non_en else spec.primary

    if script == "cyrillic":
        return hint_code if hint_code in ("ru", "uk", "bg", "sr", "be") else "ru"
    if script == "ar":
        return hint_code if hint_code in ("ar", "fa", "ur") else "ar"
    if script == "hi":
        return hint_code if hint_code in ("hi", "mr", "ne") else "hi"
    if script in ("he", "ko", "th", "el", "ta", "te", "ka"):
        return script

    # Default PP-OCRv6 winner (covers EN + 48 Latin + ZH + ZH_TW + JA):
    if count_script_chars(sample_text, "ja") >= 2:
        return "ja"
    if count_script_chars(sample_text, "zh") >= 2:
        if hint_code == "ja":
            return "ja"
        return "zh_tw" if hint_code == "zh_tw" else "zh"
    if hint_code and count_script_chars(sample_text, "latin_ext") >= 1:
        packs, _ = get_language_registry(lang_dir)
        pack = packs.get(hint_code)
        if pack is not None and (pack.rapidocr_lang or "").upper() in ("EN", "LATIN"):
            return hint_code
    return "en"


def _offline_language_error(
    filename: str,
    target_path: Path | None,
    *,
    reason: str,
    install_hint: str = "pdf2csv-tables languages install <lang>",
) -> RuntimeError:
    loc = f" at {target_path}" if target_path is not None else ""
    return RuntimeError(
        f"OCR language model {filename!r} {reason}{loc} and PDF2CSV_OFFLINE is enabled. "
        f"Run `{install_hint}` while online to cache language models locally."
    )


def _get_patched_rapidocr_download_run() -> Any | None:
    """Return monkeypatched `DownloadFile.run` when tests explicitly replace it, else None."""
    mod = sys.modules.get("rapidocr.utils.download_file")
    if mod is None:
        return None
    dl_cls = getattr(mod, "DownloadFile", None)
    if dl_cls is None:
        return None
    raw_attr = dl_cls.__dict__.get("run")
    if (
        isinstance(raw_attr, classmethod)
        and getattr(raw_attr.__func__, "__module__", None) == "rapidocr.utils.download_file"
    ):
        return None
    return dl_cls.run


def _download_verified_file(
    url: str,
    expected_sha256: str | None,
    final_path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
    install_hint: str = "pdf2csv-tables languages install <lang>",
) -> None:
    """Download `url` to a sibling `.part` temp file, verify SHA-256, then atomically replace."""
    expected = expected_sha256.strip().lower() if expected_sha256 else None
    if expected is not None:
        if final_path.is_file():
            if _sha256_file(final_path) == expected:
                return
            if is_offline_mode():
                raise _offline_language_error(
                    final_path.name,
                    final_path,
                    reason="failed SHA-256 verification",
                    install_hint=install_hint,
                )
        elif is_offline_mode():
            raise _offline_language_error(
                final_path.name,
                final_path,
                reason="is not cached",
                install_hint=install_hint,
            )
    else:
        if final_path.is_file() and final_path.stat().st_size > 0:
            return
        if is_offline_mode():
            raise _offline_language_error(
                final_path.name,
                final_path,
                reason="is not cached",
                install_hint=install_hint,
            )

    patched_dl_run = _get_patched_rapidocr_download_run()
    if patched_dl_run is not None:
        from rapidocr.utils.download_file import DownloadFileInput
        from rapidocr.utils.log import logger as rapid_logger

        final_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.part")
        try:
            patched_dl_run(
                DownloadFileInput(
                    file_url=url,
                    sha256=None,
                    save_path=tmp_path,
                    logger=rapid_logger,
                )
            )
            if not tmp_path.is_file():
                raise ValueError(f"Failed to download {final_path.name} from {url}")
            if tmp_path.stat().st_size > max_bytes:
                raise RuntimeError(
                    f"Download for {final_path.name} exceeded maximum allowed size "
                    f"({max_bytes} bytes)."
                )
            if expected is not None:
                actual = _sha256_file(tmp_path)
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 mismatch for {final_path.name}: expected {expected}, got {actual}"
                    )
            _replace_file_with_retry(tmp_path, final_path)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        return

    _download_verified_url(
        url,
        final_path,
        expected_sha256=expected,
        max_bytes=max_bytes,
        target_label=final_path.name,
        offline_error_factory=lambda: _offline_language_error(
            final_path.name,
            final_path,
            reason="is not cached",
            install_hint=install_hint,
        ),
        mismatch_error_cls=ValueError,
        network_hint=f" Run `{install_hint}` to cache language models locally.",
    )


def _find_cached_external_model(
    code: str,
    *,
    lang_dir: Path | str | None = None,
) -> tuple[Path, Path] | None:
    """Return `(model_path, keys_path)` if built-in external model `code` is cached on disk."""
    spec = _BUILTIN_EXTERNAL_MODELS.get(code)
    if spec is None:
        return None
    rapid_dir = get_languages_dir(lang_dir) / "rapidocr"
    model_path = rapid_dir / spec.model_filename
    keys_path = rapid_dir / spec.keys_filename
    if model_path.is_file() and keys_path.is_file():
        return model_path, keys_path
    return None


def ensure_external_builtin_model(
    code: str,
    *,
    lang_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Ensure a built-in external ONNX language model (e.g. Hebrew) is downloaded & verified."""
    spec = _BUILTIN_EXTERNAL_MODELS.get(code)
    if spec is None:
        raise ValueError(f"Unknown external built-in language model: {code!r}")

    with _EXTERNAL_DOWNLOAD_LOCK:
        target_dir = get_languages_dir(lang_dir) / "rapidocr"
        model_path = target_dir / spec.model_filename
        keys_path = target_dir / spec.keys_filename
        hint = f"pdf2csv-tables languages install {code}"

        _download_verified_file(
            spec.model_url,
            spec.model_sha256,
            model_path,
            max_bytes=DEFAULT_MAX_MODEL_BYTES,
            install_hint=hint,
        )
        _download_verified_file(
            spec.keys_url,
            spec.keys_sha256,
            keys_path,
            max_bytes=DEFAULT_MAX_DICT_BYTES,
            install_hint=hint,
        )
        return model_path, keys_path


def _is_script_model_installed(
    code: str,
    *,
    lang_dir: Path | str | None = None,
    engine: Literal["onnx", "torch", "any"] = "any",
) -> bool:
    """Return True if the recognition model for `code` is already present locally on disk."""
    packs, alias_map = get_language_registry(lang_dir)
    canonical = alias_map.get(code.lower(), code.lower())
    pack = packs.get(canonical)
    if pack is None:
        return False
    if pack.model_path is not None:
        return pack.model_path.is_file()
    if canonical in _BUILTIN_EXTERNAL_MODELS:
        return _find_cached_external_model(canonical, lang_dir=lang_dir) is not None
    if pack.rapidocr_lang:
        from rapidocr import EngineType, LangRec

        member = getattr(LangRec, pack.rapidocr_lang, None)
        if member is None:
            return False
        if engine == "onnx":
            engines: tuple[Any, ...] = (EngineType.ONNXRUNTIME,)
        elif engine == "torch":
            # Match build_rapidocr_params: scripts without Torch weights fall back to ONNX.
            torch_info = _rapidocr_model_info_for_lang(member, engine_type=EngineType.TORCH)
            engines = (EngineType.TORCH,) if torch_info is not None else (EngineType.ONNXRUNTIME,)
        else:
            engines = (EngineType.ONNXRUNTIME, EngineType.TORCH)

        for eng in engines:
            info_tuple = _rapidocr_model_info_for_lang(member, engine_type=eng)
            if info_tuple is None:
                continue
            _, _, info = info_tuple
            fname = Path(info["model_dir"]).name
            if _find_cached_rapidocr_model(fname, lang_dir=lang_dir) is not None:
                return True
    return False


_DEFAULT_IS_SCRIPT_MODEL_INSTALLED = _is_script_model_installed


def _dir_mtime_signature(directory: Path) -> tuple[int, tuple[str, ...]] | None:
    """Return `(st_mtime_ns, sorted_entry_names)` for `directory`, or `None` if absent."""
    try:
        st = directory.stat()
        with os.scandir(directory) as it:
            entries = tuple(sorted(e.name for e in it))
    except OSError:
        return None
    return st.st_mtime_ns, entries


def _packs_mtime_signature(
    packs_dir: Path,
) -> (
    tuple[
        int,
        tuple[tuple[str, int | None, int | None, int | None, tuple[str, ...]], ...],
    ]
    | None
):
    """Return signature covering `<lang_dir>/packs`, pack dirs, filenames, and `language.json`."""
    try:
        st = packs_dir.stat()
        children: list[tuple[str, int | None, int | None, int | None, tuple[str, ...]]] = []
        with os.scandir(packs_dir) as it:
            dir_entries = sorted(
                (e for e in it if not e.name.startswith(".")),
                key=lambda e: e.name,
            )
        for entry in dir_entries:
            entry_mtime: int | None = None
            with contextlib.suppress(OSError):
                entry_mtime = entry.stat().st_mtime_ns
            manifest_mtime: int | None = None
            manifest_size: int | None = None
            with contextlib.suppress(OSError):
                manifest_st = (Path(entry.path) / "language.json").stat()
                manifest_mtime = manifest_st.st_mtime_ns
                manifest_size = manifest_st.st_size
            child_names: tuple[str, ...] = ()
            with contextlib.suppress(OSError), os.scandir(entry.path) as sub_it:
                child_names = tuple(sorted(sub.name for sub in sub_it))
            children.append((entry.name, entry_mtime, manifest_mtime, manifest_size, child_names))
    except OSError:
        return None
    return st.st_mtime_ns, tuple(children)


def list_installed_auto_probe_candidates(
    *,
    lang_dir: Path | str | None = None,
    hint: str | None = None,
    engine: Literal["onnx", "torch", "any"] = "any",
) -> tuple[list[str], list[str]]:
    """Return `(core, extra)` installed non-v6 script codes prioritized by optional `hint`.

    Only locally installed models matching `engine` are returned so `ocr_lang='auto'` never
    triggers surprise downloads on CLI users' machines. Arabic is skipped when `python-bidi`
    is absent. Results are cached with directory-mtime invalidation.
    """
    has_bidi = importlib.util.find_spec("bidi") is not None

    use_cache = _is_script_model_installed is _DEFAULT_IS_SCRIPT_MODEL_INSTALLED
    cache_key: tuple[Any, ...] | None = None
    if use_cache:
        base_dir = get_languages_dir(lang_dir)
        rapid_sig = _dir_mtime_signature(base_dir / "rapidocr")
        packs_sig = _packs_mtime_signature(base_dir / "packs")
        try:
            default_sig = _dir_mtime_signature(_rapidocr_default_models_dir())
        except Exception:
            default_sig = None
        with _REGISTERED_PACKS_LOCK:
            reg_sig = tuple(
                sorted(
                    (
                        c,
                        str(p.model_path or ""),
                        p.model_path.is_file() if p.model_path is not None else False,
                        str(p.rapidocr_lang or ""),
                    )
                    for c, p in _REGISTERED_PACKS.items()
                )
            )
        cache_key = (
            str(base_dir),
            engine,
            has_bidi,
            rapid_sig,
            default_sig,
            packs_sig,
            reg_sig,
            id(importlib_metadata.entry_points),
        )
        with _AUTO_PROBE_CACHE_LOCK:
            cached = _AUTO_PROBE_CACHE.get(cache_key)
        if cached is not None:
            core = list(cached[0])
            extra = list(cached[1])
        else:
            cached = None
    else:
        cached = None

    if cached is None:

        def _allowed(code: str) -> bool:
            if code == "ar" and not has_bidi:
                return False
            return _is_script_model_installed(code, lang_dir=lang_dir, engine=engine)

        core_t = tuple(c for c in AUTO_PROBE_CORE_SCRIPTS if _allowed(c))
        extra_t = tuple(c for c in AUTO_PROBE_EXTRA_SCRIPTS if _allowed(c))
        if cache_key is not None:
            with _AUTO_PROBE_CACHE_LOCK:
                if len(_AUTO_PROBE_CACHE) >= _MAX_AUTO_PROBE_CACHE_ENTRIES:
                    _AUTO_PROBE_CACHE.clear()
                _AUTO_PROBE_CACHE[cache_key] = (core_t, extra_t)
        core = list(core_t)
        extra = list(extra_t)

    hint_script = map_hint_to_probe_script(hint, lang_dir=lang_dir)
    if hint_script is not None:
        if hint_script in core:
            core.remove(hint_script)
            core.insert(0, hint_script)
        elif hint_script in extra:
            extra.remove(hint_script)
            core.insert(0, hint_script)

    return core, extra


def parse_language_spec(
    ocr_lang: str | None,
    *,
    lang_dir: Path | str | None = None,
) -> LanguageSpec:
    """Parse flexible language strings like 'en', 'de', 'ru+en', 'german', or custom codes."""
    raw = (ocr_lang or "en").strip()
    if not raw:
        return LanguageSpec(raw="en", codes=("en",))

    _, alias_map = get_language_registry(lang_dir)
    return _parse_language_tokens(raw, alias_map)


def select_rapidocr_rec_version_and_model(
    lang_rec: Any,
    *,
    engine_type: Any | None = None,
) -> tuple[Any | None, Any | None]:
    """Pick a supported (OCRVersion, ModelType) pair for `(lang_rec, engine_type)`."""
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.model_resolver import route_to_model_key
    from rapidocr.utils.typings import EngineType, ModelType, OCRVersion, TaskType

    eng = engine_type if engine_type is not None else EngineType.ONNXRUNTIME
    candidates = (
        (OCRVersion.PPOCRV6, ModelType.SMALL),
        (OCRVersion.PPOCRV5, ModelType.MOBILE),
        (OCRVersion.PPOCRV4, ModelType.MOBILE),
    )
    for ocr_ver, model_type in candidates:
        try:
            key = route_to_model_key(TaskType.REC, ocr_ver, lang_rec, model_type)
            if not key:
                continue
            info = InferSession.get_model_url(
                FileInfo(
                    engine_type=eng,
                    ocr_version=ocr_ver,
                    task_type=TaskType.REC,
                    lang_type=lang_rec,
                    model_type=model_type,
                )
            )
            if info and info.get("model_dir"):
                return ocr_ver, model_type
        except (ValueError, KeyError):
            continue
    return None, None


def _rapidocr_default_models_dir() -> Path:
    import rapidocr

    return Path(rapidocr.__file__).resolve().parent / "models"


def _rapidocr_model_info_for_lang(
    lang_rec: Any,
    *,
    engine_type: Any | None = None,
) -> tuple[Any, Any, dict[str, str]] | None:
    """Return `(ocr_version, model_type, model_info_dict)` for a RapidOCR `LangRec`."""
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.typings import EngineType, TaskType

    eng = engine_type if engine_type is not None else EngineType.ONNXRUNTIME
    rec_ver, rec_mtype = select_rapidocr_rec_version_and_model(lang_rec, engine_type=eng)
    if rec_ver is None or rec_mtype is None:
        return None
    info = InferSession.get_model_url(
        FileInfo(
            engine_type=eng,
            ocr_version=rec_ver,
            task_type=TaskType.REC,
            lang_type=lang_rec,
            model_type=rec_mtype,
        )
    )
    return rec_ver, rec_mtype, info


def _find_cached_rapidocr_model(
    filename: str,
    *,
    lang_dir: Path | str | None = None,
) -> Path | None:
    managed = get_languages_dir(lang_dir) / "rapidocr" / filename
    if managed.is_file():
        return managed
    default_cached = _rapidocr_default_models_dir() / filename
    if default_cached.is_file():
        return default_cached
    return None


def _find_cached_rapidocr_det_model(
    *,
    lang_dir: Path | str | None = None,
    engine_type: Any | None = None,
) -> Path | None:
    """Return cached RapidOCR PP-OCRv6 detection model path if already present on disk."""
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.typings import EngineType, LangDet, ModelType, OCRVersion, TaskType

    eng = engine_type if engine_type is not None else EngineType.ONNXRUNTIME
    try:
        info = InferSession.get_model_url(
            FileInfo(
                engine_type=eng,
                ocr_version=OCRVersion.PPOCRV6,
                task_type=TaskType.DET,
                lang_type=LangDet.CH,
                model_type=ModelType.SMALL,
            )
        )
        if info and info.get("model_dir"):
            fname = Path(info["model_dir"]).name
            return _find_cached_rapidocr_model(fname, lang_dir=lang_dir)
    except Exception:
        pass
    return None


def _find_cached_rapidocr_rec_model(
    lang_rec: Any,
    *,
    lang_dir: Path | str | None = None,
    engine_type: Any | None = None,
) -> Path | None:
    """Return cached RapidOCR recognition model path for `lang_rec`, if present on disk."""
    try:
        info_tuple = _rapidocr_model_info_for_lang(lang_rec, engine_type=engine_type)
        if info_tuple is not None:
            fname = Path(info_tuple[2]["model_dir"]).name
            return _find_cached_rapidocr_model(fname, lang_dir=lang_dir)
    except Exception:
        pass
    return None


def _resolve_rapidocr_config(
    ocr_lang: str | None,
    *,
    lang_dir: Path | str | None = None,
    check_offline: bool = True,
) -> ResolvedRapidOCRLanguage:
    from rapidocr import LangRec

    packs, alias_map = get_language_registry(lang_dir)
    managed_rapid_dir = get_languages_dir(lang_dir) / "rapidocr"
    offline = check_offline and is_offline_mode()
    default_det_cached = _find_cached_rapidocr_det_model(lang_dir=lang_dir)

    def _require_offline_det(det_path: Path | None, lang_hint: str) -> None:
        if offline and (det_path is None or not det_path.is_file()):
            raise _offline_language_error(
                "PP-OCRv6_det_small.onnx",
                managed_rapid_dir / "PP-OCRv6_det_small.onnx",
                reason="is not cached",
                install_hint=f"pdf2csv-tables languages install {lang_hint}",
            )

    if is_auto_language(ocr_lang):
        en_ver, en_mtype = select_rapidocr_rec_version_and_model(LangRec.EN)
        en_cached = (
            _find_cached_rapidocr_rec_model(LangRec.EN, lang_dir=lang_dir)
            if (en_ver is not None and en_mtype is not None)
            else None
        )
        if offline and en_cached is None:
            raise _offline_language_error(
                "PP-OCRv6_rec_small.onnx",
                managed_rapid_dir / "PP-OCRv6_rec_small.onnx",
                reason="is not cached",
                install_hint="pdf2csv-tables languages install en",
            )
        _require_offline_det(default_det_cached, "en")
        return ResolvedRapidOCRLanguage(
            lang_rec=LangRec.EN,
            ocr_version=en_ver,
            model_type=en_mtype,
            model_path=en_cached,
            det_model_path=default_det_cached,
            model_root_dir=managed_rapid_dir,
            pack=packs.get("en"),
            warnings=(),
        )

    spec = _parse_language_tokens(ocr_lang, alias_map)
    warnings: list[str] = []

    # Prioritize non-English scripts for bilingual specs like "de,en" or "ru,en"
    # because RapidOCR's non-English/custom models also recognize ASCII digits & English.
    ordered = [c for c in spec.codes if c != "en"] + [c for c in spec.codes if c == "en"]

    for code in ordered:
        pack = packs.get(code)
        # 1. Custom ONNX/Torch recognition model from a registered/installed/plugin pack.
        if pack is not None and pack.model_path is not None:
            if not pack.model_path.is_file():
                warnings.append(
                    f"Language pack {pack.code!r} references missing ONNX model {pack.model_path}."
                )
                continue
            custom_lang_rec = (
                getattr(LangRec, pack.rapidocr_lang, LangRec.EN)
                if pack.rapidocr_lang
                else LangRec.EN
            )
            det_path = (
                pack.det_model_path if pack.det_model_path is not None else default_det_cached
            )
            _require_offline_det(det_path, "en")
            return ResolvedRapidOCRLanguage(
                lang_rec=custom_lang_rec,
                model_path=pack.model_path,
                keys_path=pack.keys_path,
                det_model_path=det_path,
                rec_img_shape=pack.rec_img_shape,
                rec_pad_mode=pack.rec_pad_mode,
                model_root_dir=managed_rapid_dir,
                pack=pack,
                warnings=tuple(warnings),
            )

        # 1b. Built-in external verified ONNX model (e.g. Hebrew SVTRv2 INT8 CTC, Apache-2.0).
        if pack is not None and pack.code in _BUILTIN_EXTERNAL_MODELS:
            ext_spec = _BUILTIN_EXTERNAL_MODELS[pack.code]
            cached_ext = _find_cached_external_model(pack.code, lang_dir=lang_dir)
            ext_model_path = cached_ext[0] if cached_ext is not None else None
            ext_keys_path = cached_ext[1] if cached_ext is not None else None
            det_path = (
                pack.det_model_path if pack.det_model_path is not None else default_det_cached
            )
            if offline and (ext_model_path is None or ext_keys_path is None):
                raise _offline_language_error(
                    ext_spec.model_filename,
                    managed_rapid_dir / ext_spec.model_filename,
                    reason="is not cached",
                    install_hint=f"pdf2csv-tables languages install {pack.code}",
                )
            _require_offline_det(det_path, pack.code)
            return ResolvedRapidOCRLanguage(
                lang_rec=LangRec.EN,
                model_path=ext_model_path,
                keys_path=ext_keys_path,
                det_model_path=det_path,
                rec_pad_mode=ext_spec.rec_pad_mode,
                external_model_code=pack.code,
                model_root_dir=managed_rapid_dir,
                pack=pack,
                warnings=tuple(warnings),
            )

        # 2. Built-in RapidOCR LangRec route (from pack or direct enum name).
        enum_name = (
            pack.rapidocr_lang if (pack is not None and pack.rapidocr_lang) else code.upper()
        )
        member = getattr(LangRec, enum_name, None)
        if member is not None:
            rec_ver, rec_mtype = select_rapidocr_rec_version_and_model(member)
            cached_path = (
                _find_cached_rapidocr_rec_model(member, lang_dir=lang_dir)
                if (rec_ver is not None and rec_mtype is not None)
                else None
            )
            det_path = (
                pack.det_model_path
                if (pack is not None and pack.det_model_path is not None)
                else default_det_cached
            )
            if offline and cached_path is None:
                info_tuple = _rapidocr_model_info_for_lang(member)
                fname = (
                    Path(info_tuple[2]["model_dir"]).name
                    if info_tuple is not None
                    else f"{code}_rec.onnx"
                )
                raise _offline_language_error(
                    fname,
                    managed_rapid_dir / fname,
                    reason="is not cached",
                    install_hint=f"pdf2csv-tables languages install {code}",
                )
            _require_offline_det(det_path, code)

            return ResolvedRapidOCRLanguage(
                lang_rec=member,
                ocr_version=rec_ver,
                model_type=rec_mtype,
                model_path=cached_path,
                keys_path=pack.keys_path if pack is not None else None,
                det_model_path=det_path,
                rec_img_shape=pack.rec_img_shape if pack is not None else None,
                rec_pad_mode=pack.rec_pad_mode if pack is not None else "zero",
                model_root_dir=managed_rapid_dir,
                pack=pack,
                warnings=tuple(warnings),
            )

    warnings.append(
        f"Language {spec.raw!r} is not built into RapidOCR; falling back to English. "
        f"Install a custom ONNX language pack with "
        f"`pdf2csv-tables languages add {spec.primary} --model <rec.onnx> [--dict <keys.txt>]` "
        "or run `pdf2csv-tables languages` to list available languages."
    )
    en_ver, en_mtype = select_rapidocr_rec_version_and_model(LangRec.EN)
    en_cached = (
        _find_cached_rapidocr_rec_model(LangRec.EN, lang_dir=lang_dir)
        if (en_ver is not None and en_mtype is not None)
        else None
    )
    if offline and en_cached is None:
        raise _offline_language_error(
            "PP-OCRv6_rec_small.onnx",
            managed_rapid_dir / "PP-OCRv6_rec_small.onnx",
            reason="is not cached",
            install_hint="pdf2csv-tables languages install en",
        )
    _require_offline_det(default_det_cached, "en")
    return ResolvedRapidOCRLanguage(
        lang_rec=LangRec.EN,
        ocr_version=en_ver,
        model_type=en_mtype,
        model_path=en_cached,
        det_model_path=default_det_cached,
        model_root_dir=managed_rapid_dir,
        pack=packs.get("en"),
        warnings=tuple(warnings),
    )


def resolve_rapidocr_config(
    ocr_lang: str | None,
    *,
    lang_dir: Path | str | None = None,
) -> ResolvedRapidOCRLanguage:
    """Resolve full RapidOCR recognition config (custom pack, pre-installed, or built-in)."""
    return _resolve_rapidocr_config(ocr_lang, lang_dir=lang_dir, check_offline=True)


def resolve_rapidocr_lang(
    ocr_lang: str | None,
    *,
    lang_dir: Path | str | None = None,
) -> tuple[Any, list[str]]:
    """Map user language spec to a RapidOCR `LangRec` enum value + optional warnings."""
    resolved = resolve_rapidocr_config(ocr_lang, lang_dir=lang_dir)
    return resolved.lang_rec, list(resolved.warnings)


def _ensure_no_symlinks_in_tree(root: Path) -> None:
    """Reject symlinks anywhere inside an untrusted language pack directory tree."""
    if root.is_symlink():
        raise ValueError(f"Symlinks are not allowed in language pack directory: {root}")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = current / name
            if entry.is_symlink():
                raise ValueError(f"Symlinks are not allowed in language pack directory: {entry}")


def _swap_directory_atomically(staged_dir: Path, dst_dir: Path) -> None:
    """Atomically replace `dst_dir` with `staged_dir` (rolling back on failure)."""
    backup_dir: Path | None = None
    if dst_dir.exists():
        backup_dir = dst_dir.parent / f".{dst_dir.name}_bak_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        _replace_file_with_retry(dst_dir, backup_dir)
    try:
        _replace_file_with_retry(staged_dir, dst_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not dst_dir.exists():
            _replace_file_with_retry(backup_dir, dst_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def add_custom_language(
    code: str,
    *,
    name: str = "",
    aliases: Sequence[str] = (),
    model_path: Path | str | None = None,
    keys_path: Path | str | None = None,
    det_model_path: Path | str | None = None,
    rec_img_shape: tuple[int, int, int] | None = None,
    rapidocr_lang: str | None = None,
    rtl: bool = False,
    description: str = "",
    copy_files: bool = True,
    lang_dir: Path | str | None = None,
) -> LanguagePack:
    """Install a custom user RapidOCR language pack into `<lang_dir>/packs/<code>/language.json`."""
    clean_code = code.strip().lower().replace("-", "_")
    if not _PACK_CODE_RE.match(clean_code):
        raise ValueError(
            f"Invalid language code {code!r}. Use lowercase letters, digits, '_' or '-'."
        )

    if not copy_files:
        raise ValueError(
            "`copy_files=False` is unsupported because installed language packs must keep all "
            "referenced model/dictionary files contained inside their pack directory."
        )

    if not model_path and not rapidocr_lang:
        raise ValueError(
            "Provide either `model_path` (path to a custom RapidOCR/PaddleOCR `.onnx` "
            "recognition model) or `rapidocr_lang` (a built-in RapidOCR script like 'LATIN')."
        )

    normalized_rapidocr_lang = (
        _validate_rapidocr_lang_name(rapidocr_lang) if rapidocr_lang else None
    )
    valid_rec_shape = _validate_rec_img_shape(rec_img_shape) if rec_img_shape is not None else None

    # Validate all source files BEFORE creating any directories on disk.
    def _validate_src(src: Path | str | None, label: str) -> Path | None:
        if src is None:
            return None
        src_path = Path(src).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"{label} file not found: {src_path}")
        return src_path

    valid_model = _validate_src(model_path, "ONNX recognition model")
    valid_keys = _validate_src(keys_path, "Character dictionary")
    valid_det = _validate_src(det_model_path, "ONNX detection model")

    packs_root = get_languages_dir(lang_dir) / "packs"
    packs_root.mkdir(parents=True, exist_ok=True)
    pack_dir = packs_root / clean_code

    # Stage into a sibling temporary directory so failures never leave partial/broken packs.
    staging_parent = Path(tempfile.mkdtemp(prefix=f".{clean_code}_add_", dir=packs_root))
    staged_dir = staging_parent / clean_code
    staged_dir.mkdir(parents=True, exist_ok=True)
    try:
        used_names: set[str] = {"language.json"}

        def _stage_file(src_path: Path | None, prefix: str) -> Path | None:
            if src_path is None:
                return None
            target_name = src_path.name
            if target_name in used_names:
                target_name = f"{prefix}_{target_name}"
            while target_name in used_names:
                target_name = f"{prefix}_{target_name}"
            used_names.add(target_name)
            shutil.copy2(src_path, staged_dir / target_name)
            return pack_dir / target_name

        staged_model = _stage_file(valid_model, "rec")
        staged_keys = _stage_file(valid_keys, "keys")
        staged_det = _stage_file(valid_det, "det")

        pack = LanguagePack(
            code=clean_code,
            name=name.strip() or clean_code,
            aliases=tuple(a.strip().lower() for a in aliases if a.strip()),
            source="installed",
            rapidocr_lang=normalized_rapidocr_lang,
            model_path=staged_model,
            keys_path=staged_keys,
            det_model_path=staged_det,
            rec_img_shape=valid_rec_shape,
            rtl=rtl,
            description=description.strip(),
            pack_dir=pack_dir,
        )

        manifest_path = staged_dir / "language.json"
        manifest_path.write_text(
            json.dumps(pack.to_dict(relative_to=pack_dir), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _swap_directory_atomically(staged_dir, pack_dir)
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)

    return pack


def install_language_pack_from_path(
    source: Path | str,
    *,
    lang_dir: Path | str | None = None,
) -> LanguagePack:
    """Install a custom language pack from a local folder or `.zip` containing `language.json`."""
    raw_src = Path(source).expanduser()
    if not raw_src.exists():
        raise FileNotFoundError(f"Language pack source not found: {raw_src}")
    if raw_src.is_symlink():
        raise ValueError(f"Symlinks are not allowed as language pack source: {raw_src}")
    src_path = raw_src.resolve()

    with tempfile.TemporaryDirectory(prefix="pdf2csv_langpack_") as tmp_dir:
        work_root = Path(tmp_dir).resolve()
        if src_path.is_file() and src_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(src_path, "r") as zf:
                members = zf.infolist()
                if len(members) > MAX_PACK_ZIP_FILES:
                    raise ValueError(
                        f"Language pack archive contains too many entries "
                        f"({len(members)} > {MAX_PACK_ZIP_FILES})."
                    )
                total_uncompressed = 0
                for member in members:
                    # Reject symlinks encoded in POSIX zip external attributes.
                    mode = member.external_attr >> 16
                    if stat.S_ISLNK(mode):
                        raise ValueError(
                            f"Symlinks are not allowed in language pack archive: {member.filename}"
                        )
                    if _is_unsafe_relative_path_str(member.filename):
                        raise ValueError(f"Unsafe path in language pack archive: {member.filename}")
                    norm_member_parts = [
                        part for part in member.filename.replace("\\", "/").split("/") if part
                    ]
                    target = (work_root / Path(*norm_member_parts)).resolve()
                    if not target.is_relative_to(work_root):
                        raise ValueError(f"Unsafe path in language pack archive: {member.filename}")
                    total_uncompressed += max(0, int(member.file_size))
                    if total_uncompressed > MAX_PACK_ZIP_UNCOMPRESSED_BYTES:
                        raise ValueError(
                            "Language pack archive exceeds maximum uncompressed size limit "
                            f"({MAX_PACK_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB)."
                        )

                actual_uncompressed = 0
                chunk_size = 64 * 1024
                for member in members:
                    norm_member_parts = [
                        part for part in member.filename.replace("\\", "/").split("/") if part
                    ]
                    target = (work_root / Path(*norm_member_parts)).resolve()
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    if target == work_root:
                        raise ValueError(f"Unsafe path in language pack archive: {member.filename}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src_stream, target.open("wb") as dst_stream:
                        while True:
                            chunk = src_stream.read(chunk_size)
                            if not chunk:
                                break
                            actual_uncompressed += len(chunk)
                            if actual_uncompressed > MAX_PACK_ZIP_UNCOMPRESSED_BYTES:
                                raise ValueError(
                                    "Language pack archive exceeds maximum uncompressed size limit "
                                    f"({MAX_PACK_ZIP_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB)."
                                )
                            dst_stream.write(chunk)
            _ensure_no_symlinks_in_tree(work_root)
            manifest_candidates = sorted(work_root.rglob("language.json"))
            if not manifest_candidates:
                raise ValueError(
                    f"Archive {src_path.name} does not contain a `language.json` file."
                )
            pack_src_dir = manifest_candidates[0].parent
        elif src_path.is_dir():
            _ensure_no_symlinks_in_tree(src_path)
            if not (src_path / "language.json").is_file():
                raise ValueError(f"Directory {src_path} does not contain a `language.json` file.")
            pack_src_dir = src_path
        else:
            raise ValueError(
                f"Expected a directory or .zip archive containing language.json, got: {src_path}"
            )

        manifest_data = json.loads((pack_src_dir / "language.json").read_text(encoding="utf-8"))
        if not isinstance(manifest_data, dict):
            raise ValueError("`language.json` must contain a JSON object.")
        parsed = LanguagePack.from_dict(
            manifest_data,
            base_dir=pack_src_dir,
            source="installed",
            strict_base_dir=True,
        )
        if not parsed.model_path and not parsed.rapidocr_lang:
            raise ValueError(
                "`language.json` must define at least one of `model_path` or `rapidocr_lang`."
            )

        for path_val, label in (
            (parsed.model_path, "model_path"),
            (parsed.keys_path, "keys_path"),
            (parsed.det_model_path, "det_model_path"),
        ):
            if path_val is not None and not path_val.is_file():
                raise FileNotFoundError(f"Language pack missing {label}: {path_val}")

        packs_root = get_languages_dir(lang_dir) / "packs"
        packs_root.mkdir(parents=True, exist_ok=True)
        resolved_packs_root = packs_root.resolve()
        dst_dir = (resolved_packs_root / parsed.code).resolve()
        if dst_dir == resolved_packs_root or not dst_dir.is_relative_to(resolved_packs_root):
            raise ValueError(f"Invalid language code {parsed.code!r}.")

        # Guard in-place reinstall when `source` already points to the installed pack directory.
        if pack_src_dir.resolve() == dst_dir:
            return parsed

        staging_parent = Path(
            tempfile.mkdtemp(prefix=f".{parsed.code}_inst_", dir=resolved_packs_root)
        )
        staged_dir = staging_parent / parsed.code
        try:
            shutil.copytree(pack_src_dir, staged_dir, symlinks=False)
            _swap_directory_atomically(staged_dir, dst_dir)
        finally:
            shutil.rmtree(staging_parent, ignore_errors=True)

        installed_data = json.loads((dst_dir / "language.json").read_text(encoding="utf-8"))
        return LanguagePack.from_dict(
            installed_data,
            base_dir=dst_dir,
            source="installed",
            strict_base_dir=True,
        )


def install_language(
    lang: str,
    *,
    lang_dir: Path | str | None = None,
    include_base_models: bool = True,
    engine: Literal["onnx", "torch", "both"] = "onnx",
) -> list[Path]:
    """Download & cache a RapidOCR language model (or install a local `.zip`/folder pack).

    Args:
        lang: Language code like `'de'`, `'ru'`, `'ja'`, OR path to a local pack folder/`.zip`.
        lang_dir: Optional directory to store downloaded models and packs.
        include_base_models: Also ensure shared RapidOCR det model exists in `lang_dir`
            for 100% offline use.
        engine: Weight backend(s) to pre-download: `'onnx'` (CPU/CUDA/MIGraphX), `'torch'`
            (ROCm/CUDA PyTorch fallback, falling back to ONNX for scripts without Torch weights),
            or `'both'`.
    """
    if engine not in ("onnx", "torch", "both"):
        raise ValueError(f"Unsupported engine {engine!r}. Expected 'onnx', 'torch', or 'both'.")
    if is_auto_language(lang):
        raise ValueError(
            "Cannot install 'auto' directly — specify concrete language codes to pre-download, "
            "e.g. `pdf2csv-tables languages install de ru he ar ja`."
        )

    # Check known language codes/aliases BEFORE CWD paths so a stray `./en` or `./de` file
    # in the working directory never shadows built-in language installation.
    _, alias_map = get_language_registry(lang_dir)
    clean_lang_key = lang.strip().lower().replace("-", "_")
    looks_like_path = (
        os.sep in lang
        or (os.altsep is not None and os.altsep in lang)
        or lang.startswith(".")
        or lang.lower().endswith(".zip")
    )
    if looks_like_path or clean_lang_key not in alias_map:
        maybe_path = Path(lang).expanduser()
        if maybe_path.exists():
            installed_pack = install_language_pack_from_path(maybe_path, lang_dir=lang_dir)
            return [installed_pack.pack_dir] if installed_pack.pack_dir else []

    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.typings import EngineType, LangDet, ModelType, OCRVersion, TaskType

    resolved = _resolve_rapidocr_config(lang, lang_dir=lang_dir, check_offline=False)
    if resolved.pack is not None and resolved.pack.model_path is not None:
        return [resolved.pack.model_path]
    if resolved.warnings:
        raise ValueError(" ".join(resolved.warnings))

    target_dir = get_languages_dir(lang_dir) / "rapidocr"
    install_hint = f"pdf2csv-tables languages install {lang}"

    downloaded: list[Path] = []
    seen_paths: set[Path] = set()

    def _download_entry(model_info: dict[str, str]) -> Path:
        save_path = target_dir / Path(model_info["model_dir"]).name
        _download_verified_file(
            model_info["model_dir"],
            model_info.get("SHA256"),
            save_path,
            max_bytes=DEFAULT_MAX_MODEL_BYTES,
            install_hint=install_hint,
        )
        if save_path not in seen_paths:
            seen_paths.add(save_path)
            downloaded.append(save_path)
        dict_url = model_info.get("dict_url")
        if dict_url:
            dict_path = target_dir / Path(dict_url).name
            _download_verified_file(
                dict_url,
                model_info.get("dict_SHA256") or None,
                dict_path,
                max_bytes=DEFAULT_MAX_DICT_BYTES,
                install_hint=install_hint,
            )
            if dict_path not in seen_paths:
                seen_paths.add(dict_path)
                downloaded.append(dict_path)
        return save_path

    if resolved.external_model_code is not None:
        ext_model, ext_keys = ensure_external_builtin_model(
            resolved.external_model_code, lang_dir=lang_dir
        )
        for p in (ext_model, ext_keys):
            if p not in seen_paths:
                seen_paths.add(p)
                downloaded.append(p)
    else:
        rec_infos: list[dict[str, str]] = []
        if engine in ("onnx", "both"):
            onnx_info = _rapidocr_model_info_for_lang(
                resolved.lang_rec, engine_type=EngineType.ONNXRUNTIME
            )
            if onnx_info is not None:
                rec_infos.append(onnx_info[2])
        if engine in ("torch", "both"):
            torch_info = _rapidocr_model_info_for_lang(
                resolved.lang_rec, engine_type=EngineType.TORCH
            )
            if torch_info is not None:
                rec_infos.append(torch_info[2])
            elif engine == "torch":
                # Scripts lacking Torch weights (e.g. el, th, eslav) fall back to ONNX at runtime.
                fallback_info = _rapidocr_model_info_for_lang(
                    resolved.lang_rec, engine_type=EngineType.ONNXRUNTIME
                )
                if fallback_info is not None:
                    rec_infos.append(fallback_info[2])

        if not rec_infos:
            raise ValueError(
                f"No downloadable RapidOCR {engine} model found for language {lang!r}."
            )

        for rec_info in rec_infos:
            _download_entry(rec_info)

    if include_base_models:
        # Global.use_cls is permanently disabled (table pages are oriented/deskewed at page level),
        # so only the shared text-detection base model is downloaded alongside recognition models.
        det_engines: list[Any] = []
        if engine in ("onnx", "both"):
            det_engines.append(EngineType.ONNXRUNTIME)
        if engine in ("torch", "both"):
            det_engines.append(EngineType.TORCH)
        for det_eng in det_engines:
            det_info = InferSession.get_model_url(
                FileInfo(
                    engine_type=det_eng,
                    ocr_version=OCRVersion.PPOCRV6,
                    task_type=TaskType.DET,
                    lang_type=LangDet.CH,
                    model_type=ModelType.SMALL,
                )
            )
            _download_entry(det_info)

    return downloaded


def remove_language(
    code: str,
    *,
    lang_dir: Path | str | None = None,
) -> bool:
    """Remove a user-installed custom pack or cached RapidOCR model for `code`."""
    packs, alias_map = get_language_registry(lang_dir)
    clean = code.strip().lower().replace("-", "_")
    canonical = alias_map.get(clean, clean)

    if not _PACK_CODE_RE.match(canonical):
        raise ValueError(
            f"Invalid language code {code!r}. Use lowercase letters, digits, '_' or '-'."
        )

    removed = False
    packs_root = (get_languages_dir(lang_dir) / "packs").resolve()
    pack_dir = (packs_root / canonical).resolve()
    if pack_dir == packs_root or not pack_dir.is_relative_to(packs_root):
        raise ValueError(f"Invalid language code {code!r}.")
    if pack_dir.is_dir():
        shutil.rmtree(pack_dir)
        removed = True

    with _REGISTERED_PACKS_LOCK:
        if canonical in _REGISTERED_PACKS:
            del _REGISTERED_PACKS[canonical]
            removed = True

    # Also remove managed downloaded built-in external models (e.g. Hebrew SVTRv2) if present.
    if canonical in _BUILTIN_EXTERNAL_MODELS:
        ext_spec = _BUILTIN_EXTERNAL_MODELS[canonical]
        rapid_dir = get_languages_dir(lang_dir) / "rapidocr"
        for fname in (ext_spec.model_filename, ext_spec.keys_filename):
            ext_file = rapid_dir / fname
            if ext_file.is_file():
                ext_file.unlink()
                removed = True

    # Also remove managed downloaded RapidOCR recognition models (ONNX & Torch + dicts) if present.
    pack = packs.get(canonical)
    if pack is not None and pack.rapidocr_lang:
        try:
            from rapidocr import EngineType, LangRec

            member = getattr(LangRec, pack.rapidocr_lang, None)
            if member is not None:
                rapid_dir = get_languages_dir(lang_dir) / "rapidocr"
                existing_files: list[Path] = []
                seen_paths: set[Path] = set()
                for eng in (EngineType.ONNXRUNTIME, EngineType.TORCH):
                    info_tuple = _rapidocr_model_info_for_lang(member, engine_type=eng)
                    if info_tuple is None:
                        continue
                    _, _, info = info_tuple
                    model_file = rapid_dir / Path(info["model_dir"]).name
                    dict_url = info.get("dict_url")
                    dict_file = (rapid_dir / Path(dict_url).name) if dict_url else None
                    for cand in (model_file, dict_file):
                        if cand is not None and cand not in seen_paths and cand.is_file():
                            seen_paths.add(cand)
                            existing_files.append(cand)

                if existing_files:
                    shared_others = [
                        p.code
                        for p in _BUILTIN_PACKS
                        if p.rapidocr_lang == pack.rapidocr_lang and p.code != canonical
                    ]
                    if shared_others:
                        _warnings.warn(
                            f"Removing cached RapidOCR {pack.rapidocr_lang} model for "
                            f"{canonical!r} also removes the shared model used by: "
                            f"{', '.join(shared_others[:6])}"
                            + ("..." if len(shared_others) > 6 else ""),
                            UserWarning,
                            stacklevel=2,
                        )
                    for path_to_remove in existing_files:
                        path_to_remove.unlink()
                        removed = True
        except Exception:
            pass

    return removed


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def list_languages(lang_dir: Path | str | None = None) -> list[LanguageStatus]:
    """Return full status inventory for built-in, plugin, installed, and registered languages."""
    from rapidocr import EngineType, LangRec

    packs, _ = get_language_registry(lang_dir)
    statuses: list[LanguageStatus] = []

    for pack in packs.values():
        rapid_target = "custom"
        installed = False
        model_file: str | None = None
        size_bytes = 0

        if pack.model_path is not None:
            rapid_target = f"custom: {pack.model_path.name}"
            installed = pack.model_path.is_file()
            model_file = str(pack.model_path) if installed else None
            if pack.pack_dir and pack.pack_dir.is_dir():
                size_bytes = _dir_size_bytes(pack.pack_dir)
            elif installed:
                size_bytes = pack.model_path.stat().st_size
        elif pack.code in _BUILTIN_EXTERNAL_MODELS:
            ext_spec = _BUILTIN_EXTERNAL_MODELS[pack.code]
            rapid_target = ext_spec.target_label
            cached_ext = _find_cached_external_model(pack.code, lang_dir=lang_dir)
            if cached_ext is not None:
                installed = True
                model_file = str(cached_ext[0])
                size_bytes = cached_ext[0].stat().st_size + cached_ext[1].stat().st_size
        elif pack.rapidocr_lang:
            rapid_target = pack.rapidocr_lang
            member = getattr(LangRec, pack.rapidocr_lang, None)
            if member is not None:
                try:
                    seen_cached: set[Path] = set()
                    for eng in (EngineType.ONNXRUNTIME, EngineType.TORCH):
                        info_tuple = _rapidocr_model_info_for_lang(member, engine_type=eng)
                        if info_tuple is None:
                            continue
                        _, _, info = info_tuple
                        fname = Path(info["model_dir"]).name
                        cached = _find_cached_rapidocr_model(fname, lang_dir=lang_dir)
                        if cached is not None and cached not in seen_cached:
                            seen_cached.add(cached)
                            installed = True
                            if model_file is None:
                                model_file = str(cached)
                            size_bytes += cached.stat().st_size
                except Exception:
                    pass

        statuses.append(
            LanguageStatus(
                code=pack.code,
                name=pack.name or pack.code,
                source=pack.source,
                aliases=pack.aliases,
                rapidocr_target=rapid_target,
                installed=installed,
                model_file=model_file,
                size_bytes=size_bytes,
                description=pack.description,
            )
        )
    return statuses
