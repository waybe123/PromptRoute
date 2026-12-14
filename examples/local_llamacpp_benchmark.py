"""Example demonstrating live local llama.cpp routing between Qwen2.5-1.5B and 3B."""

from __future__ import annotations

from pathlib import Path

from promptroute import (
    DeviceType,
    LlamaCppServerBackend,
    ModelConfig,
    Router,
    RouterConfig,
)

ROOT = Path(__file__).resolve().parents[1]
SERVER_BIN = ROOT / ".runtime" / "llama-cuda" / "llama-server.exe"
MODEL_15B = ROOT.parent / ".tools" / "test_models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_3B = ROOT.parent / ".tools" / "test_models" / "qwen2.5-3b-instruct-q4_k_m.gguf"


def main() -> None:
    if not (SERVER_BIN.exists() and MODEL_15B.exists() and MODEL_3B.exists()):
        print("Local llama-server binary or GGUF models not found; skipping live example.")
        return

    with Router(config=RouterConfig(policy="balanced", max_loaded_gpu_models=1)) as router:
        router.register_model(
            ModelConfig(
                name="qwen2.5-1.5b-cuda",
                backend=LlamaCppServerBackend(
                    "qwen2.5-1.5b",
                    server_binary=SERVER_BIN,
                    model_path=MODEL_15B,
                    n_gpu_layers=-1,
                    device=DeviceType.CUDA,
                ),
                parameters_b=1.5,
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
                backend=LlamaCppServerBackend(
                    "qwen2.5-3b",
                    server_binary=SERVER_BIN,
                    model_path=MODEL_3B,
                    n_gpu_layers=-1,
                    device=DeviceType.CUDA,
                ),
                parameters_b=3.0,
                estimated_memory_mb=2400.0,
                estimated_vram_mb=2500.0,
                device_type=DeviceType.CUDA,
                quality_prior=0.88,
                expected_latency_ms=450.0,
            )
        )

        for prompt in [
            "What is the capital of Canada?",
            "1. Solve x + y = 25 and x - y = 9. 2. Return valid JSON with keys x, y, product.",
        ]:
            res = router.generate(prompt, max_new_tokens=160)
            print(f"\nPrompt: {prompt}")
            print(f"Model: {res.selected_model} | Latency: {res.latency_ms:.1f} ms | Switch: {res.model_switch_ms:.1f} ms")
            print(f"Reason: {res.routing_reason}")
            print(f"Output: {res.text.strip()}")


if __name__ == "__main__":
    main()
