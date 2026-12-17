from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def find_ffmpeg(name: str = "ffmpeg") -> str | None:
    env = os.environ.get("NG_FFMPEG_DIR")
    if env and (Path(env) / f"{name}.exe").exists():
        return str(Path(env) / f"{name}.exe")
    found = shutil.which(name)
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
    pattern = str(Path(local) / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg*" / "*" / "bin" / f"{name}.exe")
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else None


def gpu_stats() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")] if out.strip() else []
    if len(parts) < 6:
        return None
    name, total, used, free, util, temp = parts
    return {"name": name, "memory_total_mb": int(total), "memory_used_mb": int(used), "memory_free_mb": int(free),
            "utilization_pct": int(util), "temperature_c": int(temp)}


def ram_stats() -> dict[str, Any]:
    import psutil
    vm = psutil.virtual_memory()
    return {"total_gb": vm.total / 1e9, "used_gb": vm.used / 1e9, "available_gb": vm.available / 1e9,
            "percent": vm.percent, "cpu_percent": psutil.cpu_percent(interval=None)}


def gpu_has_room(min_free_mb: int) -> bool:
    g = gpu_stats()
    return bool(g) and g["memory_free_mb"] >= min_free_mb


def tool_status(settings: Any) -> dict[str, Any]:
    tools = Path(settings.tools_dir)
    voices = tools / "piper-voices"
    ckpts = sorted(p.name for p in (tools / "models" / "checkpoints").glob("*.safetensors"))
    return {
        "ffmpeg": find_ffmpeg(), "ffprobe": find_ffmpeg("ffprobe"),
        "comfyui_installed": (tools / "ComfyUI" / "main.py").exists(),
        "comfyui_checkpoints": ckpts,
        "comfyui_checkpoint_ready": settings.comfy_checkpoint in ckpts,
        "piper_voices": sorted(p.stem for p in voices.glob("*.onnx")),
        "whisper_model": settings.whisper_model, "whisper_device": settings.whisper_device,
    }
