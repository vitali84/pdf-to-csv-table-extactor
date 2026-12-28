"""Shared internal download, SHA-256 verification, offline-mode, and atomic replace utilities."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

DOWNLOAD_TIMEOUT_S: float = 60.0
DOWNLOAD_CHUNK_BYTES: int = 1024 * 1024
DEFAULT_MAX_MODEL_BYTES: int = 256 * 1024 * 1024
DEFAULT_MAX_DICT_BYTES: int = 16 * 1024 * 1024
_WIN_FS_RETRY_DELAYS_S: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08, 0.16)
_DEFAULT_URLOPEN: Any = urllib.request.urlopen


def is_offline_mode() -> bool:
    """Return True when `PDF2CSV_OFFLINE` enables strict offline execution."""
    return os.environ.get("PDF2CSV_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def sha256_file(path: Path, *, chunk_bytes: int = DOWNLOAD_CHUNK_BYTES) -> str:
    """Compute the lowercase hex SHA-256 digest of `path` using bounded chunked reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def replace_file_with_retry(src: Path, dst: Path) -> None:
    """Atomically replace `dst` with `src`, retrying transient Windows `PermissionError` locks."""
    for delay_s in _WIN_FS_RETRY_DELAYS_S:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(delay_s)
    os.replace(src, dst)


def unlink_file_with_retry(path: Path) -> bool:
    """Unlink `path` if present, retrying transient Windows `PermissionError` locks."""
    for delay_s in _WIN_FS_RETRY_DELAYS_S:
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except PermissionError:
            time.sleep(delay_s)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def _is_https_url(url: str) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


class StrictHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that rejects every non-HTTPS redirect hop before sending the request."""

    def __init__(self, target_label: str = "download") -> None:
        super().__init__()
        self._target_label = target_label

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not _is_https_url(newurl):
            with contextlib.suppress(Exception):
                fp.close()
            raise RuntimeError(
                f"Refusing non-HTTPS redirect target for {self._target_label}: {newurl!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https_request(
    req: urllib.request.Request,
    *,
    target_label: str,
    timeout: float = DOWNLOAD_TIMEOUT_S,
) -> Any:
    """Open an HTTPS request with hop-by-hop HTTPS-only redirect validation.

    Uses `build_opener(StrictHTTPSRedirectHandler(...))` during normal execution so every
    3xx redirect hop (including `https -> http -> https` downgrades) is rejected before the
    redirected request is sent. If a test monkeypatched `urllib.request.urlopen`, delegates to
    that patched callable while callers still enforce post-response `geturl()` validation.
    """
    if not _is_https_url(req.full_url):
        raise RuntimeError(f"Refusing non-HTTPS download URL for {target_label}: {req.full_url!r}")
    if urllib.request.urlopen is not _DEFAULT_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout)
    opener = urllib.request.build_opener(StrictHTTPSRedirectHandler(target_label))
    return opener.open(req, timeout=timeout)


def download_verified_file(
    url: str,
    final_path: Path,
    *,
    expected_sha256: str | None,
    max_bytes: int,
    target_label: str | None = None,
    timeout: float = DOWNLOAD_TIMEOUT_S,
    offline_error_factory: Callable[[], Exception] | None = None,
    mismatch_error_cls: type[Exception] = RuntimeError,
    mismatch_hint: str = "",
    size_hint: str = "",
    network_hint: str = "",
) -> Path:
    """Stream `url` over HTTPS into a sibling `.part` file, verify size & SHA-256, and replace.

    Enforces `PDF2CSV_OFFLINE`, HTTPS-only initial URL and every redirect hop, bounded streaming
    `max_bytes`, optional pinned SHA-256 integrity, atomic sibling replace, and cleanup of `.part`
    files on every error path. Defers `final_path.parent.mkdir(...)` until offline and URL checks
    succeed so read-only cache directories are never touched unnecessarily.
    """
    label = target_label or final_path.name
    if is_offline_mode():
        if offline_error_factory is not None:
            raise offline_error_factory()
        raise RuntimeError(
            f"Model file {label!r} is not cached at {final_path} and PDF2CSV_OFFLINE is enabled."
        )
    if not _is_https_url(url):
        raise RuntimeError(f"Refusing non-HTTPS download URL for {label}: {url!r}")

    final_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.part")
    expected = expected_sha256.strip().lower() if expected_sha256 else None
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "pdf-to-csv-table-extractor"},
    )
    digest = hashlib.sha256()
    total_bytes = 0
    try:
        with open_https_request(req, target_label=label, timeout=timeout) as resp:
            final_url = resp.geturl() if hasattr(resp, "geturl") else None
            if isinstance(final_url, str) and not _is_https_url(final_url):
                raise RuntimeError(f"Refusing non-HTTPS redirect target for {label}: {final_url!r}")
            with part_path.open("wb") as fh:
                while chunk := resp.read(DOWNLOAD_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise RuntimeError(
                            f"Download for {label} exceeded maximum allowed size "
                            f"({max_bytes} bytes).{size_hint}"
                        )
                    if expected is not None:
                        digest.update(chunk)
                    fh.write(chunk)
        if expected is not None:
            actual = digest.hexdigest()
            if actual != expected:
                raise mismatch_error_cls(
                    f"SHA-256 mismatch for {label}: expected {expected}, "
                    f"got {actual}.{mismatch_hint}"
                )
        replace_file_with_retry(part_path, final_path)
        return final_path
    except (RuntimeError, mismatch_error_cls):
        raise
    except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
        raise RuntimeError(f"Failed to download {label} from {url}: {exc}.{network_hint}") from exc
    finally:
        if part_path.exists():
            with contextlib.suppress(OSError):
                part_path.unlink()
