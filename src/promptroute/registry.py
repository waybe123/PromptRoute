"""Model registry separating user-declared capabilities from measured metrics."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from promptroute.backends.base import InferenceBackend
from promptroute.exceptions import ConfigurationError, ModelNotFoundError
from promptroute.types import (
    BackendCapabilities,
    BackendType,
    DeviceType,
    MeasuredModelMetrics,
    ModelRecord,
    TaskCategory,
    UserDeclaredCapabilities,
)


class ModelConfig(BaseModel):
    """Developer-friendly model registration specification."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    backend: InferenceBackend
    family: str = "unknown"
    version: str = "1.0"
    parameter_count: str = "unknown"
    parameters_b: float | None = Field(default=None, ge=0.0)
    quantization: str = "unknown"
    context_window: int = Field(default=4096, ge=128)
    supported_tasks: list[TaskCategory] = Field(default_factory=lambda: list(TaskCategory))
    estimated_memory_mb: float = Field(default=512.0, ge=0.0)
    estimated_vram_mb: float = Field(default=0.0, ge=0.0)
    device_type: DeviceType = DeviceType.CPU
    quality_prior: float = Field(default=0.5, ge=0.0, le=1.0)
    expected_latency_ms: float | None = Field(default=None, ge=0.0)
    enabled: bool = True
    tags: list[str] = Field(default_factory=list)

    def to_record(self, capabilities: BackendCapabilities | None = None) -> ModelRecord:
        """Convert to a serializable ModelRecord."""
        caps = capabilities or self.backend.capabilities
        return ModelRecord(
            name=self.name,
            backend_type=caps.backend_type,
            device_type=self.device_type,
            declared=UserDeclaredCapabilities(
                family=self.family,
                version=self.version,
                parameter_count=self.parameter_count,
                parameters_b=self.parameters_b,
                quantization=self.quantization,
                context_window=self.context_window,
                supported_tasks=list(self.supported_tasks),
                estimated_memory_mb=self.estimated_memory_mb,
                estimated_vram_mb=self.estimated_vram_mb,
                quality_prior=self.quality_prior,
                expected_latency_ms=self.expected_latency_ms,
            ),
            measured=MeasuredModelMetrics(),
            runtime_version=caps.runtime_version,
            enabled=self.enabled,
            tags=list(self.tags),
        )


class RegisteredModel:
    """Internal container linking a ModelRecord to its live backend instance."""

    def __init__(self, record: ModelRecord, backend: InferenceBackend) -> None:
        self.record = record
        self.backend = backend


class ModelRegistry:
    """Thread-safe in-memory registry for registered LLM models and measurements."""

    def __init__(self) -> None:
        self._models: dict[str, RegisteredModel] = {}

    def register(self, config: ModelConfig) -> ModelRecord:
        """Register a model and store declared capabilities separately from measurements."""
        if not config.name or not config.name.strip():
            raise ConfigurationError("Model name must be non-empty.")
        caps = config.backend.capabilities
        record = config.to_record(capabilities=caps)
        if config.name in self._models:
            # Preserve previously measured metrics only if version/backend/device still match
            existing = self._models[config.name].record
            if (
                existing.declared.version == record.declared.version
                and existing.declared.quantization == record.declared.quantization
                and existing.backend_type == record.backend_type
                and existing.device_type == record.device_type
            ):
                record.measured = existing.measured
        self._models[config.name] = RegisteredModel(record=record, backend=config.backend)
        return record

    def remove(self, name: str) -> None:
        """Remove a registered model by name."""
        if name not in self._models:
            raise ModelNotFoundError(f"Model '{name}' is not registered.")
        del self._models[name]

    def get(self, name: str) -> RegisteredModel:
        """Retrieve a registered model and its backend."""
        if name not in self._models:
            raise ModelNotFoundError(f"Model '{name}' is not registered.")
        return self._models[name]

    def get_record(self, name: str) -> ModelRecord:
        """Return the ModelRecord for a registered model."""
        return self.get(name).record

    def get_backend(self, name: str) -> InferenceBackend:
        """Return the InferenceBackend for a registered model."""
        return self.get(name).backend

    def list_models(
        self,
        *,
        enabled_only: bool = True,
        task: TaskCategory | None = None,
        device: DeviceType | None = None,
        backend_type: BackendType | None = None,
        exclude_mock: bool = False,
    ) -> list[ModelRecord]:
        """List registered models matching optional filters."""
        results: list[ModelRecord] = []
        for entry in self._models.values():
            rec = entry.record
            if enabled_only and not rec.enabled:
                continue
            if task is not None and task not in rec.declared.supported_tasks:
                continue
            if device is not None and rec.device_type != device:
                continue
            if backend_type is not None and rec.backend_type != backend_type:
                continue
            if exclude_mock and entry.backend.capabilities.is_mock:
                continue
            results.append(rec)
        return results

    def record_inference_measurement(
        self,
        name: str,
        *,
        latency_ms: float,
        throughput_tps: float | None = None,
        ttft_ms: float | None = None,
        load_time_ms: float | None = None,
        peak_ram_mb: float | None = None,
        peak_vram_mb: float | None = None,
        completed: bool = True,
    ) -> MeasuredModelMetrics:
        """Update running empirical averages for a registered model."""
        rec = self.get_record(name)
        m = rec.measured
        n = m.sample_count
        new_n = n + 1

        def _ema_avg(prev: float | None, val: float | None) -> float | None:
            if val is None:
                return prev
            if prev is None:
                return val
            return ((prev * n) + val) / new_n

        m.measured_latency_ms = _ema_avg(m.measured_latency_ms, latency_ms)
        m.measured_throughput_tps = _ema_avg(m.measured_throughput_tps, throughput_tps)
        m.measured_ttft_ms = _ema_avg(m.measured_ttft_ms, ttft_ms)
        if load_time_ms is not None:
            m.measured_load_time_ms = load_time_ms
        if peak_ram_mb is not None:
            m.measured_peak_ram_mb = max(m.measured_peak_ram_mb or 0.0, peak_ram_mb)
        if peak_vram_mb is not None:
            m.measured_peak_vram_mb = max(m.measured_peak_vram_mb or 0.0, peak_vram_mb)

        prev_comp = m.completion_rate if m.completion_rate is not None else 1.0
        m.completion_rate = ((prev_comp * n) + (1.0 if completed else 0.0)) / new_n
        m.sample_count = new_n
        m.last_measured_at = datetime.now(timezone.utc)
        m.measurement_device = rec.device_type
        return m

    def record_task_outcome(
        self,
        name: str,
        task: TaskCategory,
        success: bool,
        *,
        is_json_task: bool = False,
        json_valid: bool | None = None,
    ) -> None:
        """Update historical per-task performance for a model without overwriting declared priors."""
        rec = self.get_record(name)
        m = rec.measured
        key = task.value
        prev_samples = m.historical_task_samples.get(key, 0)
        prev_rate = m.historical_task_performance.get(key, 0.0)
        new_samples = prev_samples + 1
        m.historical_task_performance[key] = ((prev_rate * prev_samples) + (1.0 if success else 0.0)) / new_samples
        m.historical_task_samples[key] = new_samples

        if is_json_task and json_valid is not None:
            prev_valid = m.structured_output_validity_rate
            if prev_valid is None:
                m.structured_output_validity_rate = 1.0 if json_valid else 0.0
            else:
                m.structured_output_validity_rate = (
                    (prev_valid * max(prev_samples, 1)) + (1.0 if json_valid else 0.0)
                ) / (max(prev_samples, 1) + 1)

    def effective_latency_ms(self, name: str) -> float | None:
        """Return measured latency if available, otherwise declared expected latency."""
        rec = self.get_record(name)
        if rec.measured.measured_latency_ms is not None:
            return rec.measured.measured_latency_ms
        return rec.declared.expected_latency_ms

    def effective_task_quality(self, name: str, task: TaskCategory) -> tuple[float, str]:
        """Return (quality_score, source) preferring measured task history over user prior."""
        rec = self.get_record(name)
        key = task.value
        samples = rec.measured.historical_task_samples.get(key, 0)
        if samples > 0 and key in rec.measured.historical_task_performance:
            return rec.measured.historical_task_performance[key], f"measured({samples})"
        return rec.declared.quality_prior, "user_declared_prior"

    def export_json(self, path: str | Path) -> Path:
        """Export all registry records (declared + measured) to JSON."""
        out = Path(path)
        payload = [entry.record.model_dump(mode="json") for entry in self._models.values()]
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, name: str) -> bool:
        return name in self._models

    def summary(self) -> list[dict[str, Any]]:
        """Return compact summaries of registered models."""
        rows: list[dict[str, Any]] = []
        for entry in self._models.values():
            r = entry.record
            rows.append(
                {
                    "name": r.name,
                    "family": r.declared.family,
                    "parameters": r.declared.parameter_count,
                    "quantization": r.declared.quantization,
                    "backend": r.backend_type.value,
                    "device": r.device_type.value,
                    "verified_backend": entry.backend.capabilities.verified,
                    "is_mock": entry.backend.capabilities.is_mock,
                    "measured_latency_ms": r.measured.measured_latency_ms,
                    "measured_tps": r.measured.measured_throughput_tps,
                    "sample_count": r.measured.sample_count,
                }
            )
        return rows
