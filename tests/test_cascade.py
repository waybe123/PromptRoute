"""Tests for model cascading, validation failure escalation, budgets, and fallback."""

from __future__ import annotations

import pytest

from promptroute import (
    CascadeConfig,
    CascadeExhaustedError,
    JsonSyntaxValidator,
    MockBackend,
    ModelConfig,
    Router,
    RouterConfig,
    ValidationStatus,
)


def test_cascade_escalates_from_small_to_strong_on_validation_failure() -> None:
    with Router(config=RouterConfig(policy="speed_first", enable_hardware_awareness=False)) as r:
        r.register_model(
            ModelConfig(
                name="small-bad-json",
                backend=MockBackend("small-bad-json", default_response="Not valid JSON!", simulated_latency_ms=5.0),
                parameters_b=0.5,
                quality_prior=0.4,
                expected_latency_ms=30.0,
            )
        )
        r.register_model(
            ModelConfig(
                name="large-good-json",
                backend=MockBackend("large-good-json", default_response='{"ok": true}', simulated_latency_ms=15.0),
                parameters_b=3.0,
                quality_prior=0.9,
                expected_latency_ms=150.0,
            )
        )

        res = r.generate(
            'Return valid JSON {"ok": true}',
            cascade=True,
            cascade_config=CascadeConfig(max_escalations=1, max_token_budget=500),
            validator=JsonSyntaxValidator(),
        )

        assert res.cascade_used is True
        assert res.escalated is True
        assert res.escalation_count == 1
        assert res.inference_calls == 2
        assert res.selected_model == "large-good-json"
        assert res.validation is not None
        assert res.validation.status == ValidationStatus.PASSED


def test_cascade_recovers_from_backend_error_and_respects_max_depth() -> None:
    with Router(config=RouterConfig(policy="speed_first", enable_hardware_awareness=False)) as r:
        r.register_model(
            ModelConfig(
                name="broken-small",
                backend=MockBackend("broken-small", fail_with="connection reset"),
                parameters_b=0.5,
                quality_prior=0.5,
                expected_latency_ms=20.0,
            )
        )
        r.register_model(
            ModelConfig(
                name="healthy-mid",
                backend=MockBackend("healthy-mid", default_response='{"status": "ok"}'),
                parameters_b=1.5,
                quality_prior=0.7,
                expected_latency_ms=80.0,
            )
        )
        r.register_model(
            ModelConfig(
                name="healthy-large",
                backend=MockBackend("healthy-large", default_response='{"status": "ok"}'),
                parameters_b=3.0,
                quality_prior=0.9,
                expected_latency_ms=160.0,
            )
        )

        res = r.generate(
            'Return JSON {"status": "ok"}',
            cascade=True,
            cascade_config=CascadeConfig(max_escalations=1),
            validator=JsonSyntaxValidator(),
        )
        assert res.selected_model == "healthy-mid"
        assert res.inference_calls == 2


def test_cascade_token_budget_and_exhaustion() -> None:
    with Router(config=RouterConfig(policy="speed_first", enable_hardware_awareness=False)) as r:
        r.register_model(
            ModelConfig(
                name="m1",
                backend=MockBackend("m1", default_response="one two three four five six seven eight nine ten"),
                parameters_b=0.5,
                expected_latency_ms=20.0,
            )
        )
        r.register_model(
            ModelConfig(
                name="m2",
                backend=MockBackend("m2", default_response="still not json"),
                parameters_b=3.0,
                expected_latency_ms=80.0,
            )
        )

        # Tiny token budget stops before second call
        res_budget = r.generate(
            "Return JSON",
            cascade=True,
            cascade_config=CascadeConfig(max_escalations=2, max_token_budget=5),
            validator=JsonSyntaxValidator(),
        )
        assert res_budget.inference_calls == 1

        # raise_on_exhausted raises CascadeExhaustedError when all fail
        with pytest.raises(CascadeExhaustedError):
            r.generate(
                "Return JSON",
                cascade=True,
                cascade_config=CascadeConfig(max_escalations=1, raise_on_exhausted=True),
                validator=JsonSyntaxValidator(),
            )
