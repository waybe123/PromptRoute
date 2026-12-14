"""Hardware resource detection, memory fitting, and single-VRAM model lifecycle management."""

from __future__ import annotations

import importlib.util
import platform
import subprocess
import time
from typing import Any

import psutil

from promptroute.registry import ModelRegistry
from promptroute.types import DeviceType, HardwareSnapshot, ModelRecord


def _detect_cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    return str(val).strip()
        except Exception:
            pass
    proc = platform.processor()
    return proc.strip() if proc else platform.machine()


def query_nvidia_gpu() -> tuple[bool, str | None, float, float]:
    """Query NVIDIA GPU availability and VRAM (total_mb, available_mb) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
        first_line = out.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            name = parts[0]
            total_mb = float(parts[1])
            free_mb = float(parts[2])
            return True, name, total_mb, free_mb
    except Exception:
        pass
    return False, None, 0.0, 0.0


def query_vram_used_mb() -> float | None:
    """Return current NVIDIA GPU memory.used in MiB if nvidia-smi is available."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        first = out.strip().splitlines()[0].strip()
        return float(first)
    except Exception:
        return None


class HardwareDetector:
    """Detect CPU, RAM, GPU, VRAM, CUDA, and installed backend availability."""

    def detect(self, *, check_optional_packages: bool = True) -> HardwareSnapshot:
        vm = psutil.virtual_memory()
        cuda_ok, gpu_name, vram_total, vram_free = query_nvidia_gpu()

        backends_avail: dict[str, bool] = {
            "openai_compatible": importlib.util.find_spec("httpx") is not None,
            "llamacpp_server": importlib.util.find_spec("httpx") is not None,
            "ollama": importlib.util.find_spec("httpx") is not None,
            "callable": True,
            "mock": True,
        }
        if check_optional_packages:
            backends_avail["llamacpp_python"] = importlib.util.find_spec("llama_cpp") is not None
            backends_avail["huggingface"] = (
                importlib.util.find_spec("transformers") is not None
                and importlib.util.find_spec("torch") is not None
            )
            backends_avail["sentence_transformers"] = (
                importlib.util.find_spec("sentence_transformers") is not None
            )

        return HardwareSnapshot(
            cpu_model=_detect_cpu_model(),
            cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
            cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
            ram_total_mb=round(vm.total / (1024 * 1024), 2),
            ram_available_mb=round(vm.available / (1024 * 1024), 2),
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
            vram_total_mb=round(vram_total, 2),
            vram_available_mb=round(vram_free, 2),
            available_backends=backends_avail,
        )


def check_model_hardware_fit(
    record: ModelRecord,
    snapshot: HardwareSnapshot,
    *,
    required_context: int = 512,
    ram_headroom_mb: float = 512.0,
    vram_headroom_mb: float = 350.0,
) -> tuple[bool, str]:
    """Check whether a registered model fits current hardware and context requirements."""
    if required_context > record.declared.context_window:
        return (
            False,
            f"Required context ({required_context}) exceeds model window ({record.declared.context_window}).",
        )

    needed_ram = record.declared.estimated_memory_mb
    if needed_ram > 0 and snapshot.ram_available_mb < (needed_ram + ram_headroom_mb):
        return (
            False,
            f"Insufficient RAM: needs ~{needed_ram:.0f} MB (+{ram_headroom_mb:.0f} MB headroom), "
            f"available {snapshot.ram_available_mb:.0f} MB.",
        )

    if record.device_type == DeviceType.CUDA:
        if not snapshot.cuda_available:
            return False, "CUDA GPU required by model config but CUDA is unavailable."
        needed_vram = record.declared.estimated_vram_mb or record.declared.estimated_memory_mb
        # Use total VRAM minus safety headroom if model is not currently loaded,
        # or available VRAM when switching.
        usable_vram = max(snapshot.vram_available_mb, snapshot.vram_total_mb - 900.0)
        if needed_vram > 0 and usable_vram < (needed_vram + vram_headroom_mb):
            return (
                False,
                f"Insufficient VRAM: needs ~{needed_vram:.0f} MB, usable ~{usable_vram:.0f} MB.",
            )

    return True, "fits_hardware"


class ModelLifecycleManager:
    """Manage controlled model loading/unloading to avoid simultaneous VRAM overload."""

    def __init__(self, registry: ModelRegistry, *, max_loaded_gpu_models: int = 1) -> None:
        self.registry = registry
        self.max_loaded_gpu_models = max(1, max_loaded_gpu_models)
        self._active_gpu_models: list[str] = []
        self.total_switch_overhead_ms: float = 0.0
        self.switch_count: int = 0

    @property
    def active_gpu_models(self) -> list[str]:
        return list(self._active_gpu_models)

    def prepare_model(self, model_name: str) -> float:
        """Ensure ``model_name`` is loaded while respecting single-GPU occupancy limits.

        Returns the measured switching/loading overhead in milliseconds.
        """
        entry = self.registry.get(model_name)
        backend = entry.backend
        record = entry.record
        caps = backend.capabilities

        if not caps.supports_load_unload:
            return 0.0

        t0 = time.perf_counter()
        switched = False
        is_gpu = record.device_type == DeviceType.CUDA or caps.device == DeviceType.CUDA

        if is_gpu and model_name not in self._active_gpu_models:
            while len(self._active_gpu_models) >= self.max_loaded_gpu_models:
                victim = self._active_gpu_models.pop(0)
                if victim != model_name and victim in self.registry:
                    victim_backend = self.registry.get_backend(victim)
                    if victim_backend.is_loaded:
                        victim_backend.unload()
                        switched = True

        if not backend.is_loaded:
            backend.load()
            switched = True

        if is_gpu:
            if model_name in self._active_gpu_models:
                self._active_gpu_models.remove(model_name)
            self._active_gpu_models.append(model_name)

        overhead_ms = (time.perf_counter() - t0) * 1000.0
        if switched:
            self.switch_count += 1
            self.total_switch_overhead_ms += overhead_ms
        return overhead_ms if switched else 0.0

    def unload_all(self) -> None:
        """Unload all load/unload-capable models cleanly."""
        for rec in self.registry.list_models(enabled_only=False):
            backend = self.registry.get_backend(rec.name)
            if backend.capabilities.supports_load_unload and backend.is_loaded:
                backend.unload()
        self._active_gpu_models.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "active_gpu_models": list(self._active_gpu_models),
            "switch_count": self.switch_count,
            "total_switch_overhead_ms": round(self.total_switch_overhead_ms, 2),
        }
