"""Tests for CPU, NVIDIA CUDA, and AMD ROCm hardware detection & routing."""

from __future__ import annotations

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
