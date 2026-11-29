# Runtime hardware detection: prefers CUDA when available and falls back to CPU
import ctypes
import os
import site
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_DLL_DIRS_REGISTERED = False


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    device: Literal["cuda", "cpu"]
    whisper_compute_type: Literal["float16", "int8"]
    onnx_providers: list[str]


def register_nvidia_dll_dirs() -> None:
    # Register nvidia/*/bin folders inside .venv so Windows finds cublas64_12.dll & cudnn64_9.dll
    global _DLL_DIRS_REGISTERED
    if _DLL_DIRS_REGISTERED or sys.platform != "win32":
        return
    _DLL_DIRS_REGISTERED = True

    added: list[str] = []
    for sp in site.getsitepackages():
        nvidia_root = Path(sp) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in nvidia_root.glob("*/bin"):
            if bin_dir.is_dir():
                os.add_dll_directory(str(bin_dir))
                added.append(str(bin_dir))

    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")


def _can_load_cublas12() -> bool:
    if sys.platform != "win32":
        return True
    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        return False


def _has_onnx_cuda() -> bool:
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        if sys.platform == "win32":
            capi_dir = Path(ort.__file__).resolve().parent / "capi"
            shared_dll = capi_dir / "onnxruntime_providers_shared.dll"
            cuda_dll = capi_dir / "onnxruntime_providers_cuda.dll"
            if shared_dll.is_file():
                ctypes.WinDLL(str(shared_dll))
            if cuda_dll.is_file():
                ctypes.WinDLL(str(cuda_dll))
        return True
    except Exception:
        return False


def _has_ctranslate2_cuda() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0 and _can_load_cublas12()
    except Exception:
        return False


def resolve_hardware(preference: Literal["auto", "cuda", "cpu"] = "auto") -> HardwareProfile:
    # Select CUDA if requested and DLLs are loadable, otherwise fall back cleanly to CPU
    register_nvidia_dll_dirs()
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
