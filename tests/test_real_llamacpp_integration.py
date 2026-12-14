"""Integration tests running real local llama.cpp models on CPU/GPU if available."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptroute import (
    DeviceType,
    LlamaCppServerBackend,
    ModelConfig,
    Router,
    RouterConfig,
)

_ROOT = Path(__file__).resolve().parents[1]
_SERVER_BIN = _ROOT / ".runtime" / "llama-cuda" / "llama-server.exe"
_MODEL_15B = _ROOT.parent / ".tools" / "test_models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
_MODEL_3B = _ROOT.parent / ".tools" / "test_models" / "qwen2.5-3b-instruct-q4_k_m.gguf"

_REAL_MODELS_AVAILABLE = _SERVER_BIN.exists() and _MODEL_15B.exists() and _MODEL_3B.exists()


@pytest.mark.integration
@pytest.mark.skipif(not _REAL_MODELS_AVAILABLE, reason="Local llama-server or GGUF models not present.")
def test_real_local_llamacpp_routing_and_switching() -> None:
    b_15b = LlamaCppServerBackend(
        "qwen2.5-1.5b-instruct",
        server_binary=_SERVER_BIN,
        model_path=_MODEL_15B,
        n_gpu_layers=-1,
        ctx_size=2048,
        device=DeviceType.CUDA,
    )
    b_3b = LlamaCppServerBackend(
        "qwen2.5-3b-instruct",
        server_binary=_SERVER_BIN,
        model_path=_MODEL_3B,
        n_gpu_layers=-1,
        ctx_size=2048,
        device=DeviceType.CUDA,
    )

    with Router(config=RouterConfig(policy="balanced", max_loaded_gpu_models=1)) as router:
        router.register_model(
            ModelConfig(
                name="qwen2.5-1.5b-cuda",
                backend=b_15b,
                family="Qwen2.5",
                version="2.5",
                parameter_count="1.5B",
                parameters_b=1.5,
                quantization="Q4_K_M",
                estimated_memory_mb=1300.0,
                estimated_vram_mb=1400.0,
                device_type=DeviceType.CUDA,
                quality_prior=0.68,
                expected_latency_ms=250.0,
            )
        )
        router.register_model(
            ModelConfig(
                name="qwen2.5-3b-cuda",
                backend=b_3b,
                family="Qwen2.5",
                version="2.5",
                parameter_count="3B",
                parameters_b=3.0,
                quantization="Q4_K_M",
                estimated_memory_mb=2400.0,
                estimated_vram_mb=2500.0,
                device_type=DeviceType.CUDA,
                quality_prior=0.88,
                expected_latency_ms=450.0,
            )
        )

        # Simple prompt -> routes to 1.5B
        res_simple = router.generate(
            "What is the capital of Canada? Answer with one word.",
            max_new_tokens=24,
        )
        assert res_simple.selected_model == "qwen2.5-1.5b-cuda"
        assert "ottawa" in res_simple.text.lower()
        assert res_simple.latency_ms > 0
        assert b_15b.capabilities.verified is True

        # Complex prompt -> routes to 3B and unloads 1.5B cleanly before loading 3B
        res_complex = router.generate(
            "1. Solve the system x + y = 25 and x - y = 9.\n"
            "2. Compute x * y.\n"
            "3. End with 'Answer: <number>'.",
            max_new_tokens=220,
        )
        assert res_complex.selected_model == "qwen2.5-3b-cuda"
        assert "136" in res_complex.text
        assert res_complex.model_switch_ms > 0
        assert b_15b.is_loaded is False
        assert b_3b.is_loaded is True
