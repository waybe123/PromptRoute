"""Model cascading with JSON schema validation."""

from promptroute import (
    CascadeConfig,
    JsonSchemaValidator,
    MockBackend,
    ModelConfig,
    Router,
)

router = Router(policy="speed_first")

router.register_model(
    ModelConfig(
        name="fast-1.5b",
        backend=MockBackend("fast-1.5b", default_response="Sorry, I am not sure."),
        parameters_b=1.5,
        quality_prior=0.55,
        expected_latency_ms=80.0,
    )
)
router.register_model(
    ModelConfig(
        name="strong-3b",
        backend=MockBackend("strong-3b", default_response='{"language": "Python", "year": 1991}'),
        parameters_b=3.0,
        quality_prior=0.88,
        expected_latency_ms=200.0,
    )
)

validator = JsonSchemaValidator(
    {
        "type": "object",
        "required": ["language", "year"],
        "properties": {
            "language": {"type": "string"},
            "year": {"type": "integer"},
        },
    }
)

res = router.generate(
    'Return a JSON object with keys "language" and "year" for Python.',
    cascade=True,
    cascade_config=CascadeConfig(max_escalations=1, max_token_budget=512),
    validator=validator,
)

print("Final text:", res.text)
print("Selected model:", res.selected_model)
print("Escalated:", res.escalated, "Calls:", res.inference_calls)
router.close()
