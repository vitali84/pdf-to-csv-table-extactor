"""Tests for CPU, NVIDIA CUDA, and AMD ROCm hardware detection & routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from pdf_table_extractor.hardware import (
    CPU_EP,
    CUDA_EP,
    MIGRAPHX_EP,
    ROCM_EP,
    HardwareReport,
    gpu_install_hints,
    probe_hardware,
    resolve_accelerator,
)


def _make_report(
    *,
    ort_providers: tuple[str, ...] = (CPU_EP,),
    torch_cuda_available: bool = False,
    torch_cuda_version: str | None = None,
    torch_hip_version: str | None = None,
    gpu_names: tuple[str, ...] = (),
) -> HardwareReport:
    return HardwareReport(
        python_version="3.12.0",
        platform="Linux (x86_64)",
        onnxruntime_installed=True,
        onnxruntime_version="1.32.0",
        onnxruntime_providers=ort_providers,
        torch_installed=torch_cuda_available or bool(torch_cuda_version) or bool(torch_hip_version),
        torch_version="2.6.0" if (torch_cuda_available or torch_hip_version) else None,
        torch_cuda_available=torch_cuda_available,
        torch_cuda_version=torch_cuda_version,
        torch_hip_version=torch_hip_version,
        gpu_vendor="nvidia"
        if CUDA_EP in ort_providers
        else ("amd" if torch_hip_version else "none"),
        gpu_names=gpu_names,
        recommended_device="cpu",
        available_backends={"opencv": True, "rapidocr": True},
    )


def test_probe_hardware_live_smoke() -> None:
    report = probe_hardware()
    assert report.python_version
    assert report.onnxruntime_installed is True
    assert CPU_EP in report.onnxruntime_providers
    assert report.recommended_device in ("cpu", "cuda", "rocm")


def test_resolve_auto_cpu_only() -> None:
    acc = resolve_accelerator("auto", report=_make_report())
    assert acc.resolved_device == "cpu"
    assert acc.onnx_providers == (CPU_EP,)
    assert acc.torch_device == "cpu"
    assert acc.warnings == ()


def test_resolve_auto_nvidia_cuda() -> None:
    report = _make_report(
        ort_providers=(CUDA_EP, CPU_EP),
        torch_cuda_available=True,
        torch_cuda_version="12.4",
        gpu_names=("NVIDIA RTX 4090", "NVIDIA RTX 4080"),
    )
    acc = resolve_accelerator("auto", gpu_id=1, report=report)
    assert acc.resolved_device == "cuda"
    assert acc.onnx_primary_provider == CUDA_EP
    assert acc.torch_device == "cuda:1"
    assert acc.use_gpu is True
    assert acc.active_runtime == CUDA_EP
    assert acc.warnings == ()


def test_resolve_gpu_id_bounds_validation() -> None:
    single_gpu = _make_report(
        ort_providers=(CUDA_EP, CPU_EP),
        torch_cuda_available=True,
        torch_cuda_version="12.4",
        gpu_names=("NVIDIA RTX 4090",),
    )
    with pytest.raises(ValueError, match="gpu_id must be >= 0"):
        resolve_accelerator("cuda", gpu_id=-1, report=single_gpu)

    with pytest.raises(ValueError, match="out of range"):
        resolve_accelerator("cuda", gpu_id=2, strict=True, report=single_gpu)

    acc_fallback = resolve_accelerator("cuda", gpu_id=2, strict=False, report=single_gpu)
    assert acc_fallback.resolved_device == "cuda"
    assert acc_fallback.gpu_id == 0
    assert acc_fallback.torch_device == "cuda:0"
    assert any("out of range" in w for w in acc_fallback.warnings)


def test_resolve_auto_amd_rocm_migraphx() -> None:
    report = _make_report(
        ort_providers=(MIGRAPHX_EP, CPU_EP),
        torch_cuda_available=True,
        torch_hip_version="6.2.41133",
        gpu_names=("AMD Radeon RX 7900 XTX",),
    )
    acc = resolve_accelerator("auto", gpu_id=0, report=report)
    assert acc.resolved_device == "rocm"
    assert acc.onnx_primary_provider == MIGRAPHX_EP
    assert acc.torch_device == "cuda:0"  # PyTorch HIP routes through CUDA device API.
    assert acc.active_runtime == MIGRAPHX_EP


def test_resolve_amd_rocm_legacy_ep() -> None:
    report = _make_report(ort_providers=(ROCM_EP, CPU_EP))
    acc = resolve_accelerator("rocm", gpu_id=2, report=report)
    assert acc.resolved_device == "rocm"
    assert acc.onnx_primary_provider == ROCM_EP
    assert acc.torch_device == "cpu"
    assert acc.active_runtime == ROCM_EP


def test_resolve_amd_rocm_torch_only_emits_ort_hint() -> None:
    report = _make_report(
        ort_providers=(CPU_EP,),
        torch_cuda_available=True,
        torch_hip_version="6.2.0",
    )
    acc = resolve_accelerator("rocm", report=report)
    assert acc.resolved_device == "rocm"
    assert acc.onnx_primary_provider == CPU_EP
    assert acc.torch_device == "cuda:0"
    assert acc.active_runtime == "PyTorch ROCm HIP (cuda:0)"
    assert len(acc.warnings) == 1
    assert "onnxruntime-migraphx" in acc.warnings[0]


def test_resolve_cuda_fallback_and_strict() -> None:
    cpu_report = _make_report(ort_providers=(CPU_EP,))
    acc = resolve_accelerator("cuda", strict=False, report=cpu_report)
    assert acc.resolved_device == "cpu"
    assert len(acc.warnings) == 1
    assert "Falling back to CPU" in acc.warnings[0]

    with pytest.raises(RuntimeError, match="NVIDIA CUDA was requested"):
        resolve_accelerator("cuda", strict=True, report=cpu_report)


def test_resolve_rocm_fallback_and_strict() -> None:
    cpu_report = _make_report(ort_providers=(CPU_EP,))
    acc = resolve_accelerator("rocm", strict=False, report=cpu_report)
    assert acc.resolved_device == "cpu"
    assert len(acc.warnings) == 1
    assert "AMD ROCm" in acc.warnings[0]

    with pytest.raises(RuntimeError, match="AMD ROCm was requested"):
        resolve_accelerator("rocm", strict=True, report=cpu_report)


def test_resolve_explicit_cpu_ignores_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    gpu_report = _make_report(ort_providers=(CUDA_EP, CPU_EP), torch_cuda_available=True)
    acc = resolve_accelerator("cpu", report=gpu_report)
    assert acc.resolved_device == "cpu"
    assert acc.onnx_providers == (CPU_EP,)
    assert acc.torch_device == "cpu"

    # Explicit CPU mode must short-circuit WITHOUT calling probe_hardware() / importing torch.
    monkeypatch.setattr(
        "pdf_table_extractor.hardware.probe_hardware",
        lambda: (_ for _ in ()).throw(AssertionError("probe_hardware should not be called")),
    )
    acc_fast = resolve_accelerator("cpu")
    assert acc_fast.resolved_device == "cpu"


def test_gpu_install_hints_cover_cuda_and_rocm() -> None:
    hints = gpu_install_hints()
    assert "onnxruntime-gpu" in hints["cuda"]
    assert "onnxruntime-migraphx" in hints["rocm"]
    assert "rocm" in hints["rocm"].lower()


def test_resolve_invalid_device_and_cuda_torch_only() -> None:
    with pytest.raises(ValueError, match="Unsupported device mode"):
        resolve_accelerator("tpu", report=_make_report())  # type: ignore[arg-type]

    torch_only_cuda = _make_report(
        ort_providers=(CPU_EP,),
        torch_cuda_available=True,
        torch_cuda_version="12.4",
    )
    acc = resolve_accelerator("cuda", report=torch_only_cuda)
    assert acc.resolved_device == "cuda"
    assert acc.torch_device == "cuda:0"
    assert acc.onnx_primary_provider == CPU_EP
    assert acc.active_runtime == "PyTorch CUDA (cuda:0)"
    assert len(acc.warnings) == 1
    assert "onnxruntime-gpu" in acc.warnings[0]


def test_probe_hardware_mocked_torch_and_missing_ort(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import sys
    import types
    from typing import Any

    # 1. Mocked AMD ROCm PyTorch -> probe_hardware recommends `rocm` with GPU name.
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.13.0+rocm7.1"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda=None, hip="7.1.0")  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda _idx: "AMD Radeon RX 9070 XT",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    rep_rocm = probe_hardware()
    assert rep_rocm.torch_installed is True
    assert rep_rocm.gpu_vendor == "amd"
    assert rep_rocm.recommended_device == "rocm"
    assert rep_rocm.gpu_names == ("AMD Radeon RX 9070 XT",)

    # 2. Mocked NVIDIA CUDA PyTorch -> probe_hardware recommends `cuda`.
    fake_torch.version = types.SimpleNamespace(cuda="12.4", hip=None)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda _idx: "NVIDIA RTX 4090",
    )
    rep_cuda = probe_hardware()
    assert rep_cuda.gpu_vendor == "nvidia"
    assert rep_cuda.recommended_device == "cuda"
    monkeypatch.undo()

    # 3. Missing onnxruntime -> gracefully returns onnxruntime_installed=False.
    real_import = builtins.__import__

    def _block_ort(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime":
            raise ImportError("no ort")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ort)
    rep_no_ort = probe_hardware()
    assert rep_no_ort.onnxruntime_installed is False
    assert rep_no_ort.onnxruntime_providers == ()


def test_hardware_cpu_budget_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    from pdf_table_extractor import hardware as hw

    monkeypatch.setattr(hw.os, "cpu_count", lambda: 16)
    if hasattr(hw.os, "sched_getaffinity"):
        monkeypatch.setattr(hw.os, "sched_getaffinity", lambda _pid: set(range(16)))
    monkeypatch.setattr(hw, "_read_cgroup_cpu_limit", lambda: 2)
    assert hw.detect_available_cpus() == 2
    assert hw.compute_ort_intra_threads(1) == 2

    monkeypatch.setattr(hw, "_read_cgroup_cpu_limit", lambda: None)
    assert hw.detect_available_cpus() == 16
    assert hw.compute_ort_intra_threads(1) == 8


def test_hardware_visible_devices_masking_and_ort_torch_distrust(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #11: *_VISIBLE_DEVICES masking and distrusting ORT GPU EPs when PyTorch reports 0."""
    import sys
    import types

    from pdf_table_extractor import hardware as hw

    hw._clear_gpu_probe_cache()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)

    # 1. ORT reports CUDAExecutionProvider, but CUDA-built PyTorch reports is_available() == False.
    monkeypatch.setattr(hw, "_probe_onnxruntime", lambda: (True, "1.20.0", (CUDA_EP, CPU_EP)))
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.6.0+cu124"  # type: ignore[attr-defined]
    fake_torch.version = types.SimpleNamespace(cuda="12.4", hip=None)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        device_count=lambda: 0,
        get_device_name=lambda _idx: "",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    rep_no_cuda = probe_hardware()
    assert rep_no_cuda.gpu_vendor == "none"
    assert rep_no_cuda.recommended_device == "cpu"
    assert rep_no_cuda.cuda_device_count == 0
    assert resolve_accelerator("auto", report=rep_no_cuda).resolved_device == "cpu"
    with pytest.raises(RuntimeError, match="NVIDIA CUDA was requested"):
        resolve_accelerator("cuda", strict=True, report=rep_no_cuda)

    # 2. Same distrust for ROCm-built PyTorch reporting is_available() == False + MIGraphX/ROCm EP.
    monkeypatch.setattr(
        hw, "_probe_onnxruntime", lambda: (True, "1.23.0", (MIGRAPHX_EP, ROCM_EP, CPU_EP))
    )
    fake_torch.version = types.SimpleNamespace(cuda=None, hip="6.2.0")  # type: ignore[attr-defined]
    rep_no_rocm = probe_hardware()
    assert rep_no_rocm.gpu_vendor == "none"
    assert rep_no_rocm.recommended_device == "cpu"
    assert rep_no_rocm.rocm_device_count == 0
    assert resolve_accelerator("auto", report=rep_no_rocm).resolved_device == "cpu"
    with pytest.raises(RuntimeError, match="AMD ROCm was requested"):
        resolve_accelerator("rocm", strict=True, report=rep_no_rocm)

    # 3. CUDA_VISIBLE_DEVICES="" / "-1" / "NoDevFiles" masks CUDA even if PyTorch/ORT exist.
    monkeypatch.setattr(hw, "_probe_onnxruntime", lambda: (True, "1.20.0", (CUDA_EP, CPU_EP)))
    fake_torch.version = types.SimpleNamespace(cuda="12.4", hip=None)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_name=lambda idx: f"NVIDIA GPU {idx}",
    )
    for masked in ("", "-1", "NoDevFiles", "none"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", masked)
        rep_masked = probe_hardware()
        assert rep_masked.recommended_device == "cpu"
        assert rep_masked.gpu_vendor == "none"
        assert rep_masked.cuda_device_count == 0
        assert resolve_accelerator("auto", report=rep_masked).resolved_device == "cpu"
        with pytest.raises(RuntimeError, match="NVIDIA CUDA was requested"):
            resolve_accelerator("cuda", strict=True, report=rep_masked)

    # 4. HIP_VISIBLE_DEVICES="" and ROCR_VISIBLE_DEVICES="" mask AMD ROCm.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(hw, "_probe_onnxruntime", lambda: (True, "1.23.0", (MIGRAPHX_EP, CPU_EP)))
    fake_torch.version = types.SimpleNamespace(cuda=None, hip="6.2.0")  # type: ignore[attr-defined]
    for env_var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.setenv(env_var, "")
        rep_rocm_masked = probe_hardware()
        assert rep_rocm_masked.recommended_device == "cpu"
        assert rep_rocm_masked.rocm_device_count == 0
        with pytest.raises(RuntimeError, match="AMD ROCm was requested"):
            resolve_accelerator("rocm", strict=True, report=rep_rocm_masked)
        monkeypatch.delenv(env_var, raising=False)


def test_hardware_ctypes_runtime_probe_and_gpu_id_validation_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High #11 & Medium #13: ctypes CUDA/ROCm runtime probe & gpu_id validation without PyTorch."""
    import ctypes
    from typing import Any

    from pdf_table_extractor import hardware as hw

    hw._clear_gpu_probe_cache()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(hw, "_probe_torch", lambda: (False, None, False, None, None, (), 0))

    # 1. Missing libcuda on CPU-only container with onnxruntime-gpu -> CPU fallback & strict error.
    monkeypatch.setattr(hw, "_probe_onnxruntime", lambda: (True, "1.20.0", (CUDA_EP, CPU_EP)))

    def _missing_cdll(name: str) -> Any:
        raise OSError(f"cannot open shared object file: {name}")

    monkeypatch.setattr(ctypes, "CDLL", _missing_cdll)
    rep_missing = probe_hardware()
    assert rep_missing.gpu_vendor == "none"
    assert rep_missing.recommended_device == "cpu"
    assert rep_missing.cuda_device_count == 0
    assert resolve_accelerator("auto", report=rep_missing).resolved_device == "cpu"
    with pytest.raises(RuntimeError, match="NVIDIA CUDA was requested"):
        resolve_accelerator("cuda", strict=True, report=rep_missing)

    # 2. Live 2-GPU NVIDIA driver via ctypes (no PyTorch): cached probe + gpu_id bounds check!
    cdll_calls = 0

    class _FakeCudaLib:
        def cuInit(self, _flags: int) -> int:
            return 0

        def cuDeviceGetCount(self, out_ptr: Any) -> int:
            out_ptr._obj.value = 2
            return 0

    def _cuda_cdll(_name: str) -> Any:
        nonlocal cdll_calls
        cdll_calls += 1
        return _FakeCudaLib()

    monkeypatch.setattr(ctypes, "CDLL", _cuda_cdll)
    rep_2gpu = probe_hardware()
    assert rep_2gpu.gpu_vendor == "nvidia"
    assert rep_2gpu.recommended_device == "cuda"
    assert rep_2gpu.gpu_count == 2
    assert rep_2gpu.cuda_device_count == 2
    assert rep_2gpu.gpu_names == ()

    # Second probe_hardware() reuses the cached ctypes device count.
    rep_2gpu_cached = probe_hardware()
    assert rep_2gpu_cached.cuda_device_count == 2
    assert cdll_calls == 1

    # Valid gpu_id=1 succeeds; out-of-range gpu_id=99 raises under strict=True and falls back else.
    acc_ok = resolve_accelerator("cuda", gpu_id=1, strict=True, report=rep_2gpu)
    assert acc_ok.resolved_device == "cuda"
    assert acc_ok.gpu_id == 1

    with pytest.raises(ValueError, match="out of range.*detected 2 GPU"):
        resolve_accelerator("cuda", gpu_id=99, strict=True, report=rep_2gpu)

    acc_fb = resolve_accelerator("cuda", gpu_id=99, strict=False, report=rep_2gpu)
    assert acc_fb.resolved_device == "cuda"
    assert acc_fb.gpu_id == 0
    assert any("out of range" in w for w in acc_fb.warnings)

    # CUDA_VISIBLE_DEVICES="0" narrows effective device count from 2 to 1.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    rep_1gpu = probe_hardware()
    assert rep_1gpu.cuda_device_count == 1
    with pytest.raises(ValueError, match="out of range.*detected 1 GPU"):
        resolve_accelerator("cuda", gpu_id=1, strict=True, report=rep_1gpu)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # 3. AMD ROCm ctypes probe (hipGetDeviceCount -> 1) without PyTorch validates gpu_id bounds.
    monkeypatch.setattr(hw, "_probe_onnxruntime", lambda: (True, "1.23.0", (ROCM_EP, CPU_EP)))

    class _FakeHipLib:
        def hipGetDeviceCount(self, out_ptr: Any) -> int:
            out_ptr._obj.value = 1
            return 0

    monkeypatch.setattr(ctypes, "CDLL", lambda _name: _FakeHipLib())
    rep_rocm_1gpu = probe_hardware()
    assert rep_rocm_1gpu.gpu_vendor == "amd"
    assert rep_rocm_1gpu.recommended_device == "rocm"
    assert rep_rocm_1gpu.rocm_device_count == 1
    with pytest.raises(ValueError, match="out of range.*detected 1 GPU"):
        resolve_accelerator("rocm", gpu_id=1, strict=True, report=rep_rocm_1gpu)


def test_read_cgroup_cpu_limit_guards_leaf_resolve_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Low #11: PermissionError/OSError on leaf.resolve() falls back cleanly to root cgroup."""
    from pathlib import Path as _Path

    from pdf_table_extractor.hardware import _read_cgroup_cpu_limit

    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    (cg_root / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/restricted/pod\n", encoding="utf-8")

    real_resolve = _Path.resolve

    def _deny_leaf_resolve(self: _Path, strict: bool = False) -> _Path:
        if "restricted" in self.parts:
            raise PermissionError("access denied to leaf cgroup")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(_Path, "resolve", _deny_leaf_resolve)
    limit = _read_cgroup_cpu_limit(
        cgroup_v2_root=cg_root,
        cgroup_v1_cpu_root=tmp_path / "cgroup_v1",
        proc_cgroup_path=proc_cg,
    )
    assert limit == 2
