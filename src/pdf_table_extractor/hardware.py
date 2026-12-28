"""Hardware acceleration detection and routing for CPU, NVIDIA CUDA, and AMD ROCm."""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import os
import platform
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pdf_table_extractor.models import DeviceMode

ResolvedDevice = Literal["cpu", "cuda", "rocm"]
GpuVendor = Literal["nvidia", "amd", "none"]

CUDA_EP = "CUDAExecutionProvider"
MIGRAPHX_EP = "MIGraphXExecutionProvider"
ROCM_EP = "ROCMExecutionProvider"
CPU_EP = "CPUExecutionProvider"

_GPU_PROBE_CACHE_LOCK = threading.Lock()
_CUDA_PROBE_CACHE: dict[tuple[str | None, int], int] = {}
_ROCM_PROBE_CACHE: dict[tuple[str | None, str | None, int], int] = {}


def _clear_gpu_probe_cache() -> None:
    """Clear cached runtime CUDA/ROCm ctypes device counts (for tests)."""
    with _GPU_PROBE_CACHE_LOCK:
        _CUDA_PROBE_CACHE.clear()
        _ROCM_PROBE_CACHE.clear()


def _parse_visible_devices_limit(raw: str | None) -> int | None:
    """Parse `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`.

    Returns `None` if unset, `0` when GPUs are explicitly masked (`""`, `"-1"`, `"none"`,
    `"NoDevFiles"`), or the count of visible device tokens otherwise.
    """
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return 0
    count = 0
    for part in stripped.split(","):
        tok = part.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in ("none", "nodevfiles"):
            break
        try:
            if int(tok) < 0:
                break
        except ValueError:
            pass
        count += 1
    return count


def _rocm_visible_devices_limit() -> int | None:
    hip_limit = _parse_visible_devices_limit(os.environ.get("HIP_VISIBLE_DEVICES"))
    rocr_limit = _parse_visible_devices_limit(os.environ.get("ROCR_VISIBLE_DEVICES"))
    if hip_limit == 0 or rocr_limit == 0:
        return 0
    limits = [lim for lim in (hip_limit, rocr_limit) if lim is not None]
    return min(limits) if limits else None


def _probe_cuda_runtime_count() -> int:
    """Probe live NVIDIA CUDA device count via `libcuda` (`cuInit` + `cuDeviceGetCount`)."""
    env_raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    env_limit = _parse_visible_devices_limit(env_raw)
    if env_limit == 0:
        return 0

    cache_key = (env_raw, id(ctypes.CDLL))
    with _GPU_PROBE_CACHE_LOCK:
        cached = _CUDA_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    count = 0
    lib_names = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
    for lib_name in lib_names:
        try:
            lib = ctypes.CDLL(lib_name)
        except OSError:
            continue
        try:
            cu_init = lib.cuInit
            if hasattr(cu_init, "argtypes"):
                cu_init.argtypes = [ctypes.c_uint]
                cu_init.restype = ctypes.c_int
            if int(cu_init(0)) != 0:
                count = 0
                break
            cu_get_count = lib.cuDeviceGetCount
            if hasattr(cu_get_count, "argtypes"):
                cu_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
                cu_get_count.restype = ctypes.c_int
            c_cnt = ctypes.c_int(0)
            if int(cu_get_count(ctypes.byref(c_cnt))) == 0:
                count = max(0, int(c_cnt.value))
            break
        except (AttributeError, OSError, TypeError, ValueError):
            count = 0
            break

    if env_limit is not None:
        count = min(count, env_limit)

    with _GPU_PROBE_CACHE_LOCK:
        _CUDA_PROBE_CACHE[cache_key] = count
    return count


def _probe_rocm_runtime_count() -> int:
    """Probe live AMD ROCm/HIP device count via `libamdhip64` (`hipGetDeviceCount`)."""
    hip_raw = os.environ.get("HIP_VISIBLE_DEVICES")
    rocr_raw = os.environ.get("ROCR_VISIBLE_DEVICES")
    env_limit = _rocm_visible_devices_limit()
    if env_limit == 0:
        return 0

    cache_key = (hip_raw, rocr_raw, id(ctypes.CDLL))
    with _GPU_PROBE_CACHE_LOCK:
        cached = _ROCM_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    count = 0
    lib_names = (
        ("amdhip64.dll",)
        if sys.platform == "win32"
        else ("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5")
    )
    for lib_name in lib_names:
        try:
            lib = ctypes.CDLL(lib_name)
        except OSError:
            continue
        try:
            hip_get_count = lib.hipGetDeviceCount
            if hasattr(hip_get_count, "argtypes"):
                hip_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
                hip_get_count.restype = ctypes.c_int
            c_cnt = ctypes.c_int(0)
            if int(hip_get_count(ctypes.byref(c_cnt))) == 0:
                count = max(0, int(c_cnt.value))
            break
        except (AttributeError, OSError, TypeError, ValueError):
            count = 0
            break

    if env_limit is not None:
        count = min(count, env_limit)

    with _GPU_PROBE_CACHE_LOCK:
        _ROCM_PROBE_CACHE[cache_key] = count
    return count


@dataclass(frozen=True, slots=True)
class HardwareReport:
    """Snapshot of the local Python, ONNX Runtime, PyTorch, and GPU environment."""

    python_version: str
    platform: str
    onnxruntime_installed: bool
    onnxruntime_version: str | None
    onnxruntime_providers: tuple[str, ...]
    torch_installed: bool
    torch_version: str | None
    torch_cuda_available: bool
    torch_cuda_version: str | None
    torch_hip_version: str | None
    gpu_vendor: GpuVendor
    gpu_names: tuple[str, ...]
    recommended_device: ResolvedDevice
    available_backends: dict[str, bool] = field(default_factory=dict)
    gpu_count: int | None = None
    cuda_device_count: int | None = None
    rocm_device_count: int | None = None


@dataclass(frozen=True, slots=True)
class ResolvedAccelerator:
    """Resolved runtime execution settings for ONNX Runtime and PyTorch backends."""

    requested: DeviceMode
    resolved_device: ResolvedDevice
    gpu_id: int
    onnx_providers: tuple[str, ...]
    onnx_primary_provider: str
    torch_device: str
    warnings: tuple[str, ...] = ()

    @property
    def use_gpu(self) -> bool:
        return self.resolved_device != "cpu"

    @property
    def active_runtime(self) -> str:
        """Human-readable runtime provider actually executed by RapidOCR."""
        if (
            self.resolved_device == "cuda"
            and self.onnx_primary_provider != CUDA_EP
            and self.torch_device.startswith("cuda")
        ):
            return f"PyTorch CUDA ({self.torch_device})"
        if (
            self.resolved_device == "rocm"
            and self.onnx_primary_provider not in (MIGRAPHX_EP, ROCM_EP)
            and self.torch_device.startswith("cuda")
        ):
            return f"PyTorch ROCm HIP ({self.torch_device})"
        return self.onnx_primary_provider


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _read_cgroup_cpu_limit(
    *,
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_cpu_root: Path = Path("/sys/fs/cgroup/cpu"),
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Return integer CPU quota from Linux cgroup v2 or v1, or `None` when unlimited/unavailable.

    Walks cgroup v2 and v1 from the process's leaf cgroup (from `/proc/self/cgroup`) up to the
    cgroup mount root and takes the tightest finite quota. Fractional quotas (e.g. `150000 100000`
    = 1.5 CPUs) are conservatively floored (`>= 1`) to avoid ONNX Runtime thread oversubscription.
    """
    proc_lines: list[str] = []
    with contextlib.suppress(OSError):
        proc_lines = proc_cgroup_path.read_text(encoding="utf-8").splitlines()

    def _walk_dirs(root: Path, rel_path: str | None) -> list[Path]:
        try:
            resolved_root = root.resolve()
        except OSError:
            resolved_root = root
        dirs: list[Path] = []
        if rel_path:
            rel = rel_path.strip().lstrip("/")
            if rel:
                try:
                    leaf: Path | None = (resolved_root / rel).resolve()
                except OSError:
                    leaf = None
                if leaf is not None and leaf.is_relative_to(resolved_root):
                    cur = leaf
                    while True:
                        dirs.append(cur)
                        if cur == resolved_root or cur.parent == cur:
                            break
                        cur = cur.parent
        if resolved_root not in dirs:
            dirs.append(resolved_root)
        return dirs

    v2_rel: str | None = None
    v1_rel: str | None = None
    for line in proc_lines:
        parts = line.split(":", maxsplit=2)
        if len(parts) != 3:
            continue
        hier_id, controllers, rel = parts
        if hier_id == "0" and controllers == "":
            v2_rel = rel
        elif "cpu" in controllers.split(","):
            v1_rel = rel

    v2_limits: list[int] = []
    for cdir in _walk_dirs(cgroup_v2_root, v2_rel):
        try:
            raw = (cdir / "cpu.max").read_text(encoding="utf-8").strip().split()
            if len(raw) >= 2 and raw[0] != "max":
                quota = int(raw[0])
                period = int(raw[1])
                if quota > 0 and period > 0:
                    v2_limits.append(max(1, quota // period))
        except (OSError, ValueError):
            continue

    if v2_limits:
        return min(v2_limits)

    v1_limits: list[int] = []
    for cdir in _walk_dirs(cgroup_v1_cpu_root, v1_rel):
        try:
            quota = int((cdir / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
            period = int((cdir / "cpu.cfs_period_us").read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                v1_limits.append(max(1, quota // period))
        except (OSError, ValueError):
            continue

    if v1_limits:
        return min(v1_limits)

    return None


def detect_available_cpus(
    *,
    _read_cgroup_fn: Callable[[], int | None] | None = None,
) -> int:
    """Detect effective CPU budget from OS count, CPU affinity, and container cgroup quotas."""
    limits: list[int] = []
    os_count = os.cpu_count()
    if os_count is not None and os_count > 0:
        limits.append(os_count)

    getaffinity = getattr(os, "sched_getaffinity", None)
    if callable(getaffinity):
        try:
            aff_count = len(getaffinity(0))
            if aff_count > 0:
                limits.append(aff_count)
        except OSError:
            pass

    cgroup_fn = _read_cgroup_fn if _read_cgroup_fn is not None else _read_cgroup_cpu_limit
    cgroup_limit = cgroup_fn()
    if cgroup_limit is not None and cgroup_limit > 0:
        limits.append(cgroup_limit)

    return min(limits) if limits else 1


def compute_ort_intra_threads(
    num_workers: int = 1,
    *,
    _detect_cpus_fn: Callable[[], int] | None = None,
) -> int:
    """Pick an ONNX Runtime CPU intra-op thread count without oversubscribing containers or SMT."""
    detect_fn = _detect_cpus_fn if _detect_cpus_fn is not None else detect_available_cpus
    available = detect_fn()
    if num_workers <= 1:
        if available <= 4:
            return max(1, available)
        return max(4, min(12, available // 2))
    budget = available if available <= 4 else max(4, round((available * 2) / 3))
    return max(1, min(8, budget // num_workers))


def _probe_onnxruntime() -> tuple[bool, str | None, tuple[str, ...]]:
    try:
        import onnxruntime as ort
    except ImportError:
        return False, None, ()
    providers = tuple(ort.get_available_providers())
    version = getattr(ort, "__version__", None)
    return True, version, providers


def _probe_torch() -> tuple[bool, str | None, bool, str | None, str | None, tuple[str, ...], int]:
    try:
        import torch
    except ImportError:
        return False, None, False, None, None, (), 0

    version = getattr(torch, "__version__", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    hip_ver = getattr(torch.version, "hip", None)
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    gpu_names: list[str] = []
    device_count = 0
    if cuda_available:
        with contextlib.suppress(Exception):
            device_count = max(0, int(torch.cuda.device_count()))
        with contextlib.suppress(Exception):
            gpu_names.extend(str(torch.cuda.get_device_name(idx)) for idx in range(device_count))

    return True, version, cuda_available, cuda_ver, hip_ver, tuple(gpu_names), device_count


def probe_hardware() -> HardwareReport:
    """Inspect installed runtimes, execution providers, GPUs, and optional backends."""
    ort_installed, ort_version, ort_providers = _probe_onnxruntime()
    (
        torch_installed,
        torch_version,
        torch_cuda_available,
        torch_cuda_ver,
        torch_hip_ver,
        gpu_names,
        torch_device_count,
    ) = _probe_torch()

    cuda_env_limit = _parse_visible_devices_limit(os.environ.get("CUDA_VISIBLE_DEVICES"))
    rocm_env_limit = _rocm_visible_devices_limit()

    torch_has_rocm_build = torch_installed and bool(torch_hip_ver)
    torch_has_cuda_build = torch_installed and bool(torch_cuda_ver) and not bool(torch_hip_ver)

    has_torch_rocm = torch_cuda_available and bool(torch_hip_ver) and rocm_env_limit != 0
    has_torch_cuda = (
        torch_cuda_available
        and bool(torch_cuda_ver)
        and not bool(torch_hip_ver)
        and cuda_env_limit != 0
    )

    cuda_device_count: int | None = None
    if has_torch_cuda:
        cuda_device_count = max(len(gpu_names), torch_device_count)
        if cuda_env_limit is not None:
            cuda_device_count = min(cuda_device_count, cuda_env_limit)
    elif torch_has_cuda_build or cuda_env_limit == 0:
        cuda_device_count = 0
    elif CUDA_EP in ort_providers:
        cuda_device_count = _probe_cuda_runtime_count()

    rocm_device_count: int | None = None
    if has_torch_rocm:
        rocm_device_count = max(len(gpu_names), torch_device_count)
        if rocm_env_limit is not None:
            rocm_device_count = min(rocm_device_count, rocm_env_limit)
    elif torch_has_rocm_build or rocm_env_limit == 0:
        rocm_device_count = 0
    elif MIGRAPHX_EP in ort_providers or ROCM_EP in ort_providers:
        rocm_device_count = _probe_rocm_runtime_count()

    has_ort_cuda = (
        CUDA_EP in ort_providers
        and cuda_env_limit != 0
        and (cuda_device_count is None or cuda_device_count > 0)
    )
    has_ort_rocm = (
        (MIGRAPHX_EP in ort_providers or ROCM_EP in ort_providers)
        and rocm_env_limit != 0
        and (rocm_device_count is None or rocm_device_count > 0)
    )

    gpu_vendor: GpuVendor
    recommended: ResolvedDevice
    gpu_count: int | None
    if has_ort_cuda or has_torch_cuda:
        gpu_vendor = "nvidia"
        recommended = "cuda"
        gpu_count = cuda_device_count
    elif has_ort_rocm or has_torch_rocm:
        gpu_vendor = "amd"
        recommended = "rocm"
        gpu_count = rocm_device_count
    else:
        gpu_vendor = "none"
        recommended = "cpu"
        gpu_count = 0

    effective_gpu_names = gpu_names if (has_torch_cuda or has_torch_rocm) else ()

    available_backends = {
        "opencv": _module_available("cv2"),
        "rapidocr": _module_available("rapidocr"),
    }

    return HardwareReport(
        python_version=sys.version.split()[0],
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        onnxruntime_installed=ort_installed,
        onnxruntime_version=ort_version,
        onnxruntime_providers=ort_providers,
        torch_installed=torch_installed,
        torch_version=torch_version,
        torch_cuda_available=torch_cuda_available,
        torch_cuda_version=torch_cuda_ver,
        torch_hip_version=torch_hip_ver,
        gpu_vendor=gpu_vendor,
        gpu_names=effective_gpu_names,
        recommended_device=recommended,
        available_backends=available_backends,
        gpu_count=gpu_count,
        cuda_device_count=cuda_device_count,
        rocm_device_count=rocm_device_count,
    )


def gpu_install_hints() -> dict[str, str]:
    """Actionable installation commands for enabling NVIDIA CUDA or AMD ROCm acceleration."""
    return {
        "cuda": (
            "NVIDIA CUDA:\n"
            "  # Install package first, then swap CPU onnxruntime for onnxruntime-gpu:\n"
            "  pip install pdf-to-csv-table-extractor\n"
            "  pip uninstall -y onnxruntime && pip install 'onnxruntime-gpu>=1.18.0'"
        ),
        "rocm": (
            "AMD ROCm (Linux):\n"
            "  # Option A (Recommended): PyTorch ROCm HIP (powers RapidOCR's Torch engine):\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/rocm7.1\n"
            "  # Option B: ONNX Runtime via MIGraphX (ORT >= 1.23) matching host ROCm:\n"
            "  pip uninstall -y onnxruntime && pip install onnxruntime-migraphx"
        ),
    }


def resolve_accelerator(
    device: DeviceMode = "auto",
    *,
    gpu_id: int = 0,
    strict: bool = False,
    report: HardwareReport | None = None,
) -> ResolvedAccelerator:
    """Resolve user-requested device into concrete ONNX Runtime & PyTorch settings."""
    if gpu_id < 0:
        raise ValueError(f"gpu_id must be >= 0, got {gpu_id}")

    # Short-circuit explicit CPU mode before probing GPU drivers or importing torch.
    if device == "cpu":
        return ResolvedAccelerator(
            requested="cpu",
            resolved_device="cpu",
            gpu_id=gpu_id,
            onnx_providers=(CPU_EP,),
            onnx_primary_provider=CPU_EP,
            torch_device="cpu",
        )

    hw = report if report is not None else probe_hardware()
    providers = set(hw.onnxruntime_providers)
    warnings: list[str] = []

    cuda_env_limit = _parse_visible_devices_limit(os.environ.get("CUDA_VISIBLE_DEVICES"))
    rocm_env_limit = _rocm_visible_devices_limit()

    def _validate_gpu_id(target_device: Literal["cuda", "rocm"]) -> int:
        detected_count: int | None
        if hw.gpu_names:
            detected_count = len(hw.gpu_names)
        elif target_device == "cuda" and hw.cuda_device_count is not None:
            detected_count = hw.cuda_device_count
        elif target_device == "rocm" and hw.rocm_device_count is not None:
            detected_count = hw.rocm_device_count
        elif hw.gpu_count is not None:
            detected_count = hw.gpu_count
        else:
            detected_count = None

        env_limit = cuda_env_limit if target_device == "cuda" else rocm_env_limit
        if env_limit is not None and env_limit > 0:
            detected_count = env_limit if detected_count is None else min(detected_count, env_limit)

        if detected_count is not None and gpu_id >= detected_count:
            names_suffix = f": {', '.join(hw.gpu_names)}" if hw.gpu_names else ""
            msg = (
                f"Requested gpu_id={gpu_id} is out of range; detected {detected_count} "
                f"GPU(s){names_suffix}."
            )
            if strict:
                raise ValueError(msg)
            warnings.append(f"{msg} Falling back to gpu_id=0.")
            return 0
        return gpu_id

    torch_has_rocm_build = hw.torch_installed and bool(hw.torch_hip_version)
    torch_has_cuda_build = (
        hw.torch_installed and bool(hw.torch_cuda_version) and not bool(hw.torch_hip_version)
    )
    has_torch_rocm = hw.torch_cuda_available and bool(hw.torch_hip_version) and rocm_env_limit != 0
    has_torch_cuda = (
        hw.torch_cuda_available
        and bool(hw.torch_cuda_version)
        and not bool(hw.torch_hip_version)
        and cuda_env_limit != 0
    )

    cuda_runtime_ok = (
        cuda_env_limit != 0
        and not (torch_has_cuda_build and not hw.torch_cuda_available)
        and (hw.cuda_device_count is None or hw.cuda_device_count > 0)
        and (hw.gpu_count is None or hw.gpu_count > 0 or hw.cuda_device_count is not None)
    )
    rocm_runtime_ok = (
        rocm_env_limit != 0
        and not (torch_has_rocm_build and not hw.torch_cuda_available)
        and (hw.rocm_device_count is None or hw.rocm_device_count > 0)
        and (hw.gpu_count is None or hw.gpu_count > 0 or hw.rocm_device_count is not None)
    )

    has_ort_cuda = CUDA_EP in providers and cuda_runtime_ok
    has_ort_migraphx = MIGRAPHX_EP in providers and rocm_runtime_ok
    has_ort_rocm_legacy = ROCM_EP in providers and rocm_runtime_ok
    has_ort_rocm = has_ort_migraphx or has_ort_rocm_legacy

    if device == "auto":
        if has_ort_cuda or has_torch_cuda:
            eff_gpu = _validate_gpu_id("cuda")
            ort_list = (CUDA_EP, CPU_EP) if has_ort_cuda else (CPU_EP,)
            return ResolvedAccelerator(
                requested="auto",
                resolved_device="cuda",
                gpu_id=eff_gpu,
                onnx_providers=ort_list,
                onnx_primary_provider=ort_list[0],
                torch_device=f"cuda:{eff_gpu}" if has_torch_cuda else "cpu",
                warnings=tuple(warnings),
            )
        if has_ort_rocm or has_torch_rocm:
            eff_gpu = _validate_gpu_id("rocm")
            if has_ort_migraphx:
                ort_list = (MIGRAPHX_EP, CPU_EP)
            elif has_ort_rocm_legacy:
                ort_list = (ROCM_EP, CPU_EP)
            else:
                ort_list = (CPU_EP,)
            return ResolvedAccelerator(
                requested="auto",
                resolved_device="rocm",
                gpu_id=eff_gpu,
                onnx_providers=ort_list,
                onnx_primary_provider=ort_list[0],
                # PyTorch exposes AMD ROCm via its HIP/CUDA-compatible device API.
                torch_device=f"cuda:{eff_gpu}" if has_torch_rocm else "cpu",
                warnings=tuple(warnings),
            )
        return ResolvedAccelerator(
            requested="auto",
            resolved_device="cpu",
            gpu_id=gpu_id,
            onnx_providers=(CPU_EP,),
            onnx_primary_provider=CPU_EP,
            torch_device="cpu",
        )

    if device == "cuda":
        if has_ort_cuda or has_torch_cuda:
            eff_gpu = _validate_gpu_id("cuda")
            ort_list = (CUDA_EP, CPU_EP) if has_ort_cuda else (CPU_EP,)
            if not has_ort_cuda:
                warnings.append(
                    "Using PyTorch CUDA for RapidOCR's Torch engine; ONNX Runtime lacks "
                    "CUDAExecutionProvider (optional: swap onnxruntime for onnxruntime-gpu "
                    "to run ONNX Runtime directly on CUDA)."
                )
            return ResolvedAccelerator(
                requested="cuda",
                resolved_device="cuda",
                gpu_id=eff_gpu,
                onnx_providers=ort_list,
                onnx_primary_provider=ort_list[0],
                torch_device=f"cuda:{eff_gpu}" if has_torch_cuda else "cpu",
                warnings=tuple(warnings),
            )
        msg = (
            "NVIDIA CUDA was requested, but neither ONNX Runtime CUDAExecutionProvider "
            "nor PyTorch CUDA is available. "
            f"\n{gpu_install_hints()['cuda']}"
        )
        if strict:
            raise RuntimeError(msg)
        warnings.append(f"{msg}\nFalling back to CPU.")
        return ResolvedAccelerator(
            requested="cuda",
            resolved_device="cpu",
            gpu_id=gpu_id,
            onnx_providers=(CPU_EP,),
            onnx_primary_provider=CPU_EP,
            torch_device="cpu",
            warnings=tuple(warnings),
        )

    if device == "rocm":
        if has_ort_rocm or has_torch_rocm:
            eff_gpu = _validate_gpu_id("rocm")
            if has_ort_migraphx:
                ort_list = (MIGRAPHX_EP, CPU_EP)
            elif has_ort_rocm_legacy:
                ort_list = (ROCM_EP, CPU_EP)
            else:
                ort_list = (CPU_EP,)
                warnings.append(
                    "Using PyTorch ROCm/HIP for RapidOCR's Torch engine; ONNX Runtime lacks "
                    "MIGraphXExecutionProvider/ROCMExecutionProvider (optional: install "
                    "onnxruntime-migraphx to run ONNX Runtime directly on ROCm)."
                )
            return ResolvedAccelerator(
                requested="rocm",
                resolved_device="rocm",
                gpu_id=eff_gpu,
                onnx_providers=ort_list,
                onnx_primary_provider=ort_list[0],
                torch_device=f"cuda:{eff_gpu}" if has_torch_rocm else "cpu",
                warnings=tuple(warnings),
            )
        msg = (
            "AMD ROCm was requested, but neither ONNX Runtime MIGraphX/ROCm EP "
            "nor PyTorch ROCm/HIP is available. "
            f"\n{gpu_install_hints()['rocm']}"
        )
        if strict:
            raise RuntimeError(msg)
        warnings.append(f"{msg}\nFalling back to CPU.")
        return ResolvedAccelerator(
            requested="rocm",
            resolved_device="cpu",
            gpu_id=gpu_id,
            onnx_providers=(CPU_EP,),
            onnx_primary_provider=CPU_EP,
            torch_device="cpu",
            warnings=tuple(warnings),
        )

    raise ValueError(f"Unsupported device mode: {device!r}")
