"""Tests for ModelRegistry and separation of declared vs measured capabilities."""

from __future__ import annotations

from promptroute import (
    DeviceType,
    MockBackend,
    ModelConfig,
    ModelNotFoundError,
    ModelRegistry,
    TaskCategory,
)


def test_registry_register_remove_and_declared_vs_measured() -> None:
    registry = ModelRegistry()
    backend = MockBackend("m1", simulated_latency_ms=10.0)
    rec = registry.register(
        ModelConfig(
            name="m1",
            backend=backend,
            family="Qwen2.5",
            version="2.5",
            parameter_count="1.5B",
            parameters_b=1.5,
            quantization="Q4_K_M",
            context_window=4096,
            supported_tasks=[TaskCategory.GENERAL_QA, TaskCategory.STRUCTURED_JSON],
            estimated_memory_mb=1200.0,
            estimated_vram_mb=1400.0,
            device_type=DeviceType.CUDA,
            quality_prior=0.72,
            expected_latency_ms=150.0,
        )
    )

    assert rec.declared.family == "Qwen2.5"
    assert rec.declared.quality_prior == 0.72
    assert rec.measured.sample_count == 0
    assert rec.measured.measured_latency_ms is None

    registry.record_inference_measurement(
        "m1",
        latency_ms=95.0,
        throughput_tps=110.0,
        ttft_ms=18.0,
        peak_ram_mb=400.0,
        peak_vram_mb=1500.0,
    )
    registry.record_task_outcome("m1", TaskCategory.STRUCTURED_JSON, True, is_json_task=True, json_valid=True)

    updated = registry.get_record("m1")
    # Declared values remain untouched
    assert updated.declared.expected_latency_ms == 150.0
    assert updated.declared.quality_prior == 0.72
    # Measured values updated separately
    assert updated.measured.sample_count == 1
    assert updated.measured.measured_latency_ms == 95.0
    assert updated.measured.measured_throughput_tps == 110.0
    assert updated.measured.structured_output_validity_rate == 1.0

    q, src = registry.effective_task_quality("m1", TaskCategory.STRUCTURED_JSON)
    assert q == 1.0
    assert src.startswith("measured")

    q_unseen, src_unseen = registry.effective_task_quality("m1", TaskCategory.MATHEMATICAL_REASONING)
    assert q_unseen == 0.72
    assert src_unseen == "user_declared_prior"

    registry.remove("m1")
    assert "m1" not in registry

    try:
        registry.remove("m1")
        raise AssertionError("Expected ModelNotFoundError")
    except ModelNotFoundError:
        pass
