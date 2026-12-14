"""Tests for model profiling, SQLite storage, version invalidation, and learned router leakage."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptroute import (
    ComplexityEstimate,
    ComplexityLevel,
    DeviceType,
    LeakageError,
    LearnedRoutingPolicy,
    LearnedTrainingSample,
    MockBackend,
    ModelConfig,
    ProfileStore,
    Router,
    RouterConfig,
    TaskCategory,
    check_split_leakage,
)
from promptroute.types import ComplexityFeatures


def test_profiler_sqlite_cpu_gpu_separation_and_version_invalidation(tmp_path: Path) -> None:
    db = tmp_path / "profiles.sqlite"
    with Router(
        config=RouterConfig(enable_hardware_awareness=False),
        profile_store_path=db,
    ) as r:
        r.register_model(
            ModelConfig(
                name="qwen-1.5b",
                backend=MockBackend("qwen-1.5b", responses={
                    "Answer with one city name: What is the capital of France?": "Paris",
                    "Compute 18 * 7. Respond with the final numeric answer only.": "126",
                    'Return a valid JSON object with keys "language" and "paradigm" for Python.': '{"language": "Python", "paradigm": "multi"}',
                    "Classify the sentiment as Positive or Negative: 'The battery lasted all week and setup took two minutes.'": "Positive",
                }),
                version="1.0",
                quantization="Q4_K_M",
                device_type=DeviceType.CPU,
            )
        )
        profiles = r.profile_models()
        assert len(profiles) == 1
        p = profiles[0]
        assert p.task_accuracy == 1.0
        assert p.structured_output_validity == 1.0
        assert p.completion_rate == 1.0
        assert r.profile_store.is_valid(r.registry.get_record("qwen-1.5b")) is True

        # Updating model version invalidates stored profile fingerprint
        r.register_model(
            ModelConfig(
                name="qwen-1.5b",
                backend=MockBackend("qwen-1.5b"),
                version="2.0",
                quantization="Q4_K_M",
                device_type=DeviceType.CPU,
            )
        )
        assert r.profile_store.is_valid(r.registry.get_record("qwen-1.5b")) is False

        exported = r.profile_store.export_json(tmp_path / "profiles.json")
        assert exported.exists()

    # Re-open SQLite store to confirm persistence
    reopened = ProfileStore(db)
    assert reopened.get("qwen-1.5b", DeviceType.CPU) is not None
    assert reopened.get("qwen-1.5b", DeviceType.CUDA) is None
    reopened.close()


def _make_sample(prompt: str, task: TaskCategory, model: str, params: float, succ: bool, lat: float) -> LearnedTrainingSample:
    comp = ComplexityEstimate(
        score=0.25 if params < 2.0 else 0.70,
        level=ComplexityLevel.SIMPLE if params < 2.0 else ComplexityLevel.COMPLEX,
        features=ComplexityFeatures(
            estimated_tokens=len(prompt.split()),
            char_count=len(prompt),
            instruction_count=1,
            requested_output_tokens=64,
            context_length=0,
            math_expression_count=1 if task == TaskCategory.MATHEMATICAL_REASONING else 0,
            code_indicator_count=1 if task == TaskCategory.CODE_GENERATION else 0,
            requires_structured_output=task == TaskCategory.STRUCTURED_JSON,
            subtask_count=1,
            task_category=task,
        ),
    )
    return LearnedTrainingSample(
        prompt=prompt,
        task_category=task,
        complexity=comp,
        model_name=model,
        model_parameters_b=params,
        model_memory_mb=1000.0 * params,
        model_quality_prior=0.6 if params < 2.0 else 0.9,
        historical_task_rate=0.6 if params < 2.0 else 0.9,
        historical_latency_ms=lat,
        success=succ,
        observed_latency_ms=lat,
    )


def test_learned_router_leakage_prevention_and_json_roundtrip(tmp_path: Path) -> None:
    with pytest.raises(LeakageError):
        check_split_leakage(
            ["What is the capital city of Canada?"],
            ["What is the capital city of Canada"],
        )

    with pytest.raises(LeakageError):
        check_split_leakage(
            ["Calculate 15 percent of 240 and return the final number."],
            ["Calculate 15 percent of 240 and return the final number!"],
        )

    samples = [
        _make_sample("Capital of France?", TaskCategory.GENERAL_QA, "small", 1.5, True, 40.0),
        _make_sample("Capital of Italy?", TaskCategory.GENERAL_QA, "small", 1.5, True, 45.0),
        _make_sample("Capital of Japan?", TaskCategory.GENERAL_QA, "large", 3.0, True, 180.0),
        _make_sample("Classify sentiment positive", TaskCategory.TEXT_CLASSIFICATION, "small", 1.5, True, 38.0),
        _make_sample("Solve 3x+7=28 and find x*y", TaskCategory.MATHEMATICAL_REASONING, "small", 1.5, False, 50.0),
        _make_sample("Solve 4x-5=19 and find x", TaskCategory.MATHEMATICAL_REASONING, "small", 1.5, False, 52.0),
        _make_sample("Solve 3x+7=28 and find x*y", TaskCategory.MATHEMATICAL_REASONING, "large", 3.0, True, 190.0),
        _make_sample("Write Python LRU cache class", TaskCategory.CODE_GENERATION, "small", 1.5, False, 55.0),
        _make_sample("Write Python LRU cache class", TaskCategory.CODE_GENERATION, "large", 3.0, True, 210.0),
        _make_sample("Extract email from text", TaskCategory.INFORMATION_EXTRACTION, "small", 1.5, True, 42.0),
    ]

    policy = LearnedRoutingPolicy(min_samples_non_experimental=50)
    policy.fit(samples, held_out_test_prompts=["Completely unrelated astronomy question about pulsars."])
    assert policy.is_fitted is True
    assert policy.is_experimental is True

    saved = policy.save_json(tmp_path / "learned.json")
    loaded = LearnedRoutingPolicy.load_json(saved)
    assert loaded.is_fitted is True

    with Router(config=RouterConfig(policy="learned", enable_hardware_awareness=False)) as r:
        r.register_policy("learned", loaded)
        r.register_model(ModelConfig(name="small", backend=MockBackend("small"), parameters_b=1.5, expected_latency_ms=40.0, quality_prior=0.6))
        r.register_model(ModelConfig(name="large", backend=MockBackend("large"), parameters_b=3.0, expected_latency_ms=190.0, quality_prior=0.9))
        dec = r.inspect_decision("Solve 2x + 9 = 31", policy="learned")
        assert dec.experimental is True
        assert dec.selected_model in {"small", "large"}
