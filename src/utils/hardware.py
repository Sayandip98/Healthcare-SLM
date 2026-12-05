"""Hardware inspection, memory measurement, and device helpers."""

from __future__ import annotations

import platform
from typing import Any

import psutil
import torch


def get_hardware_info() -> dict[str, Any]:
    """Collect real CPU, RAM, and CUDA GPU telemetry."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_processor": platform.processor() or "Unknown CPU",
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [],
    }

    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            info["gpus"].append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_vram_gb": round(total_bytes / (1024**3), 2),
                    "free_vram_gb": round(free_bytes / (1024**3), 2),
                    "allocated_vram_gb": round(torch.cuda.memory_allocated(idx) / (1024**3), 3),
                    "reserved_vram_gb": round(torch.cuda.memory_reserved(idx) / (1024**3), 3),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    return info


def get_gpu_memory_snapshot(device_index: int = 0) -> dict[str, float]:
    """Return current and peak PyTorch CUDA memory usage in GB."""
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "peak_allocated_gb": 0.0, "free_gb": 0.0}
    free_bytes, _ = torch.cuda.mem_get_info(device_index)
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(device_index) / (1024**3), 4),
        "reserved_gb": round(torch.cuda.memory_reserved(device_index) / (1024**3), 4),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(device_index) / (1024**3), 4),
        "free_gb": round(free_bytes / (1024**3), 4),
    }


def reset_peak_gpu_memory() -> None:
    """Reset peak CUDA memory statistics if CUDA is active."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
