"""Unit tests for CUDA-first device resolution with CPU fallback."""

from ai_assistant import device


def test_forced_cpu_profile() -> None:
    profile = device.resolve_hardware("cpu")
    assert profile.device == "cpu"
    assert profile.whisper_compute_type == "int8"
    assert profile.onnx_providers == ["CPUExecutionProvider"]


def test_auto_falls_back_to_cpu_when_no_cuda(monkeypatch) -> None:
    monkeypatch.setattr(device, "_has_onnx_cuda", lambda: False)
    monkeypatch.setattr(device, "_has_ctranslate2_cuda", lambda: False)

    profile = device.resolve_hardware("auto")
    assert profile.device == "cpu"
    assert profile.whisper_compute_type == "int8"
    assert profile.onnx_providers == ["CPUExecutionProvider"]


def test_auto_selects_cuda_when_available(monkeypatch) -> None:
    monkeypatch.setattr(device, "_has_onnx_cuda", lambda: True)
    monkeypatch.setattr(device, "_has_ctranslate2_cuda", lambda: True)

    profile = device.resolve_hardware("auto")
    assert profile.device == "cuda"
    assert profile.whisper_compute_type == "float16"
    assert profile.onnx_providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_missing_cublas_forces_whisper_cpu_fallback(monkeypatch) -> None:
    import ctranslate2

    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(device, "_can_load_cublas12", lambda: False)
    assert device._has_ctranslate2_cuda() is False
