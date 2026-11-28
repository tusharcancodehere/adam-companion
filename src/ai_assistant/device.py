"""Runtime hardware detection: prefers CUDA when available and falls back to CPU."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Resolved compute targets for ONNX Runtime and faster-whisper."""

    device: Literal["cuda", "cpu"]
    whisper_compute_type: Literal["float16", "int8"]
    onnx_providers: list[str]


def _has_onnx_cuda() -> bool:
    """Check whether ONNX Runtime exposes a usable CUDA provider."""
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _has_ctranslate2_cuda() -> bool:
    """Check whether CTranslate2 (faster-whisper backend) sees at least one CUDA GPU."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_hardware(preference: Literal["auto", "cuda", "cpu"] = "auto") -> HardwareProfile:
    """Select CUDA if requested/available, otherwise fall back cleanly to CPU.

    Even when preference is 'cuda', we still guard against missing GPU drivers or
    CPU-only wheels so the application degrades gracefully instead of crashing.
    """
    if preference == "cpu":
        return HardwareProfile(
            device="cpu",
            whisper_compute_type="int8",
            onnx_providers=["CPUExecutionProvider"],
        )

    onnx_cuda = _has_onnx_cuda()
    ct2_cuda = _has_ctranslate2_cuda()

    if onnx_cuda or ct2_cuda:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if onnx_cuda
            else ["CPUExecutionProvider"]
        )
        return HardwareProfile(
            device="cuda" if ct2_cuda else "cpu",
            whisper_compute_type="float16" if ct2_cuda else "int8",
            onnx_providers=providers,
        )

    return HardwareProfile(
        device="cpu",
        whisper_compute_type="int8",
        onnx_providers=["CPUExecutionProvider"],
    )


if __name__ == "__main__":
    auto_profile = resolve_hardware("auto")
    cpu_profile = resolve_hardware("cpu")
    print(f"Auto hardware profile: {auto_profile}")
    print(f"Forced CPU profile:    {cpu_profile}")
    assert cpu_profile.device == "cpu"
    assert cpu_profile.onnx_providers == ["CPUExecutionProvider"]
    print("device.py self-test passed.")
