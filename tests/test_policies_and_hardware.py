"""Tests for routing policies, optimization profiles, hardware awareness, and VRAM lifecycle."""

from __future__ import annotations

from promptroute import (
    DeviceType,
    HardwareDetector,
    HardwareSnapshot,
    MockBackend,
    ModelConfig,
    ModelLifecycleManager,
    ModelRegistry,
    OptimizationProfile,
    Router,
    RouterConfig,
    RoutingDecision,
    RoutingPolicy,
    TaskCategory,
)
from promptroute.policies import RoutingContext


def _make_router(policy: str = "balanced") -> Router:
    r = Router(
        config=RouterConfig(
            policy=policy,
            enable_hardware_awareness=False,
            seed=42,
        )
    )
    r.register_model(
        ModelConfig(
            name="small-fast",
            backend=MockBackend("small-fast", simulated_latency_ms=5.0),
            parameters_b=0.5,
            estimated_memory_mb=400.0,
            estimated_vram_mb=500.0,
            device_type=DeviceType.CPU,
            quality_prior=0.55,
            expected_latency_ms=40.0,
            supported_tasks=[TaskCategory.GENERAL_QA, TaskCategory.TEXT_CLASSIFICATION],
        )
    )
    r.register_model(
        ModelConfig(
            name="mid-balanced",
            backend=MockBackend("mid-balanced", simulated_latency_ms=10.0),
            parameters_b=1.5,
            estimated_memory_mb=1200.0,
            estimated_vram_mb=1400.0,
            device_type=DeviceType.CPU,
            quality_prior=0.75,
            expected_latency_ms=110.0,
        )
    )
    r.register_model(
        ModelConfig(
            name="large-strong",
            backend=MockBackend("large-strong", simulated_latency_ms=20.0),
            parameters_b=3.0,
            estimated_memory_mb=2400.0,
            estimated_vram_mb=2600.0,
            device_type=DeviceType.CPU,
            quality_prior=0.92,
            expected_latency_ms=260.0,
        )
    )
    return r


def test_all_built_in_policies_and_determinism() -> None:
    with _make_router() as r:
        # Fixed
        d_fix = r.inspect_decision("What is 2+2?", policy="fixed", preferred_model="mid-balanced")
        assert d_fix.selected_model == "mid-balanced"

        # Round-robin deterministic cycling across 3 models
        rr_picks = [r.inspect_decision("Classify: 'ok'", policy="round_robin").selected_model for _ in range(4)]
        assert len(set(rr_picks[:3])) == 3
        assert rr_picks[3] == rr_picks[0]

        # Task-based: code generation unsupported by small-fast, picks large-strong (highest prior)
        d_task = r.inspect_decision("Write a Python function def foo(): pass", policy="task_based")
        assert d_task.selected_model == "large-strong"
        assert "small-fast" in d_task.rejected_candidates

        # Complexity-based
        d_simple = r.inspect_decision("Classify as Positive or Negative: 'Good!'", policy="complexity_based")
        assert d_simple.selected_model == "small-fast"
        d_complex = r.inspect_decision(
            "1. Implement a Python LRUCache class.\n2. Solve 3x + 5 = 20.\n3. Return valid JSON schema.",
            policy="complexity_based",
        )
        assert d_complex.selected_model == "large-strong"

        # Latency-aware & Resource-aware
        assert r.inspect_decision("Hello?", policy="latency_aware").selected_model == "small-fast"
        assert r.inspect_decision("Hello?", policy="resource_aware").selected_model == "small-fast"

        # Quality-aware
        assert r.inspect_decision("Hello?", policy="quality_aware").selected_model == "large-strong"

        # Optimization profiles
        assert (
            r.inspect_decision(
                "What is the capital of Spain?",
                policy="hybrid",
                optimization_profile=OptimizationProfile.SPEED_FIRST,
            ).selected_model
            == "small-fast"
        )
        assert (
            r.inspect_decision(
                "What is the capital of Spain?",
                policy="hybrid",
                optimization_profile=OptimizationProfile.QUALITY_FIRST,
            ).selected_model
            == "large-strong"
        )

        # Deterministic repeatability
        d1 = r.inspect_decision("Summarize this paragraph.", policy="hybrid")
        d2 = r.inspect_decision("Summarize this paragraph.", policy="hybrid")
        assert d1.selected_model == d2.selected_model
        assert d1.scores == d2.scores


def test_custom_policy_registration() -> None:
    class AlwaysMidPolicy(RoutingPolicy):
        name = "always_mid"

        def select(self, ctx: RoutingContext) -> RoutingDecision:
            return RoutingDecision(
                selected_model="mid-balanced",
                task_category=ctx.task.category,
                task_confidence=ctx.task.confidence,
                estimated_complexity=ctx.complexity,
                available_candidates=[m.name for m in ctx.registry.list_models()],
                routing_policy=self.name,
                selection_reason="Custom policy selected mid-balanced.",
            )

    with _make_router() as r:
        r.register_policy("always_mid", AlwaysMidPolicy())
        dec = r.inspect_decision("Any prompt", policy="always_mid")
        assert dec.selected_model == "mid-balanced"


def test_hardware_detector_and_vram_fallback() -> None:
    snap = HardwareDetector().detect()
    assert snap.cpu_cores_logical >= 1
    assert snap.ram_total_mb > 0

    # Simulate low VRAM machine where CUDA 7B doesn't fit and must fall back to CPU model
    r = Router(config=RouterConfig(policy="quality_first", enable_hardware_awareness=True))
    r._cached_hardware = HardwareSnapshot(
        cpu_model="TestCPU",
        cpu_cores_physical=4,
        cpu_cores_logical=8,
        ram_total_mb=16384.0,
        ram_available_mb=10000.0,
        cuda_available=True,
        gpu_name="TestGPU 4GB",
        vram_total_mb=4096.0,
        vram_available_mb=3500.0,
    )
    r.register_model(
        ModelConfig(
            name="huge-cuda",
            backend=MockBackend("huge-cuda"),
            device_type=DeviceType.CUDA,
            estimated_memory_mb=6000.0,
            estimated_vram_mb=6000.0,
            quality_prior=0.95,
        )
    )
    r.register_model(
        ModelConfig(
            name="small-cpu",
            backend=MockBackend("small-cpu"),
            device_type=DeviceType.CPU,
            estimated_memory_mb=800.0,
            quality_prior=0.60,
        )
    )
    dec = r.inspect_decision("What is 2+2?", refresh_hardware=False)
    assert dec.selected_model == "small-cpu"
    assert "huge-cuda" in dec.rejected_candidates
    r.close()


def test_lifecycle_manager_unloads_previous_gpu_model_and_tracks_switch_time() -> None:
    reg = ModelRegistry()
    b1 = MockBackend("gpu1", load_delay_ms=12.0)
    b2 = MockBackend("gpu2", load_delay_ms=12.0)
    b1.unload()
    b2.unload()
    reg.register(ModelConfig(name="gpu1", backend=b1, device_type=DeviceType.CUDA))
    reg.register(ModelConfig(name="gpu2", backend=b2, device_type=DeviceType.CUDA))

    lm = ModelLifecycleManager(reg, max_loaded_gpu_models=1)
    sw1 = lm.prepare_model("gpu1")
    assert sw1 > 0
    assert b1.is_loaded is True
    assert b2.is_loaded is False

    # Preparing gpu2 must unload gpu1 first
    sw2 = lm.prepare_model("gpu2")
    assert sw2 > 0
    assert b1.is_loaded is False
    assert b2.is_loaded is True
    assert lm.active_gpu_models == ["gpu2"]
    assert lm.switch_count == 2
