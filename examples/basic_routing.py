"""Basic PromptRoute SDK usage example using deterministic mock backends."""

from promptroute import MockBackend, ModelConfig, Router

router = Router(policy="balanced")

router.register_model(
    ModelConfig(
        name="small-model",
        backend=MockBackend(
            "small-model",
            simulated_latency_ms=15.0,
            default_response="Paris is the capital of France.",
        ),
        parameter_count="1.5B",
        parameters_b=1.5,
        estimated_memory_mb=1100.0,
        quality_prior=0.65,
        expected_latency_ms=120.0,
    )
)

router.register_model(
    ModelConfig(
        name="medium-model",
        backend=MockBackend(
            "medium-model",
            simulated_latency_ms=45.0,
            default_response="Step-by-step verified solution.",
        ),
        parameter_count="3B",
        parameters_b=3.0,
        estimated_memory_mb=2200.0,
        quality_prior=0.85,
        expected_latency_ms=260.0,
    )
)

result = router.generate(
    prompt="Summarize the key points of modular software architecture in two sentences.",
    max_new_tokens=100,
)

print("Text:", result.text)
print("Selected model:", result.selected_model)
print("Routing reason:", result.routing_reason)
print("Latency (ms):", round(result.latency_ms, 2))
router.close()
