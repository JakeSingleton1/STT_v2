"""
hardware.py — Detect available compute hardware and recommend the best
faster-whisper model size + compute type.

Detection priority:
  1. NVIDIA CUDA GPU     → float16, large-v2/large-v3 (based on VRAM)
  2. Apple Silicon CPU   → int8,    small (M-series is fast on CPU)
  3. Generic x86 CPU     → int8,    base  (conservative default)
"""

from __future__ import annotations

import platform
import subprocess
from typing import TypedDict


class HardwareInfo(TypedDict):
    device: str            # "cpu" | "cuda"
    compute_type: str      # "int8" | "float16" | "int8_float16"
    recommended_model: str # "tiny" | "base" | "small" | "medium" | "large-v2" | "large-v3"
    label: str             # Human-readable description
    vram_gb: float | None  # VRAM in GB, or None if CPU


def detect_hardware() -> HardwareInfo:
    """
    Probe the current system and return the best device/model configuration.
    Never raises — falls back to safe CPU defaults on any error.
    """
    # 1. Try CUDA
    cuda = _check_cuda()
    if cuda:
        return cuda

    # 2. Apple Silicon
    if _is_apple_silicon():
        return HardwareInfo(
            device="cpu",
            compute_type="int8",
            recommended_model="small",
            label="Apple Silicon (CPU · Metal not yet supported by CTranslate2)",
            vram_gb=None,
        )

    # 3. Generic CPU fallback
    cpu_label = _cpu_label()
    return HardwareInfo(
        device="cpu",
        compute_type="int8",
        recommended_model="base",
        label=f"CPU ({cpu_label})",
        vram_gb=None,
    )


# ── Internal helpers ───────────────────────────────────────────────────────────

def _check_cuda() -> HardwareInfo | None:
    """Return CUDA info if an NVIDIA GPU is available, else None."""
    try:
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        if n < 1:
            return None
    except Exception:
        return None

    vram = _get_cuda_vram_gb()
    model = _cuda_model_for_vram(vram)

    if vram is not None:
        label = f"NVIDIA GPU ({vram:.1f} GB VRAM)"
    else:
        label = "NVIDIA GPU"

    return HardwareInfo(
        device="cuda",
        compute_type="float16",
        recommended_model=model,
        label=label,
        vram_gb=vram,
    )


def _get_cuda_vram_gb() -> float | None:
    """Query nvidia-smi for total VRAM of the first GPU."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            first_line = result.stdout.strip().split("\n")[0]
            mb = float(first_line.strip())
            return mb / 1024.0
    except Exception:
        pass
    return None


def _cuda_model_for_vram(vram_gb: float | None) -> str:
    """Choose the largest model that comfortably fits in VRAM."""
    if vram_gb is None:
        return "base"
    if vram_gb >= 10.0:
        return "large-v3"
    if vram_gb >= 6.0:
        return "large-v2"
    if vram_gb >= 4.0:
        return "medium"
    if vram_gb >= 2.0:
        return "small"
    return "base"


def _is_apple_silicon() -> bool:
    return (
        platform.system() == "Darwin"
        and platform.machine() in ("arm64", "aarch64")
    )


def _cpu_label() -> str:
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
    except Exception:
        pass
    try:
        # macOS / Linux
        if platform.system() == "Darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                timeout=3,
            ).decode().strip()
            return out
        elif platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"
