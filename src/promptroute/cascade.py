"""Model cascading execution with validation, escalation limits, and fallback handling."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from promptroute.confidence import ConfidenceEstimator
from promptroute.exceptions import BackendError, CascadeExhaustedError
from promptroute.hardware import ModelLifecycleManager
from promptroute.registry import ModelRegistry
from promptroute.types import (
    BackendResponse,
    CascadeAttempt,
    ComplexityEstimate,
    GenerationResult,
    RoutingDecision,
    TaskClassificationResult,
    ValidationResult,
    ValidationStatus,
)
from promptroute.validation import ResponseValidator, UnverifiedFreeTextValidator


class CascadeConfig(BaseModel):
    """Configuration controlling model cascade escalation and budgets."""

    cascade_order: list[str] | None = None
    max_escalations: int = Field(default=2, ge=0, le=10)
    max_duration_s: float = Field(default=120.0, gt=0.0)
    max_token_budget: int = Field(default=2048, ge=1)
    fallback_model: str | None = None
    escalate_on_unverified: bool = False
    raise_on_exhausted: bool = False


class ModelCascadeExecutor:
    """Execute small-to-large model cascade with task-specific response validation.

    Note: Escalating to a larger model does not guarantee that a failed response
    will be corrected.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        lifecycle: ModelLifecycleManager,
        confidence_estimator: ConfidenceEstimator | None = None,
    ) -> None:
        self.registry = registry
        self.lifecycle = lifecycle
        self.confidence_estimator = confidence_estimator or ConfidenceEstimator()

    def _resolve_order(
        self, initial_model: str, available_candidates: list[str], config: CascadeConfig
    ) -> list[str]:
        if config.cascade_order:
            order = [m for m in config.cascade_order if m in self.registry]
            if initial_model in order:
                idx = order.index(initial_model)
                order = order[idx:]
            elif initial_model in self.registry:
                order = [initial_model, *order]
        else:
            # Order candidates from smallest/fastest to largest/strongest
            recs = [self.registry.get_record(m) for m in available_candidates if m in self.registry]
            recs.sort(key=lambda r: (r.declared.parameters_b or 0.0, r.declared.quality_prior, r.name))
            order = [r.name for r in recs]
            if initial_model in order:
                order.remove(initial_model)
            order.insert(0, initial_model)

        if config.fallback_model and config.fallback_model in self.registry and config.fallback_model not in order:
            order.append(config.fallback_model)
        return order

    def execute(
        self,
        *,
        prompt: str,
        decision: RoutingDecision,
        task: TaskClassificationResult,
        complexity: ComplexityEstimate,
        validator: ResponseValidator | None,
        config: CascadeConfig,
        max_new_tokens: int,
        temperature: float,
        timeout_s: float,
        logprobs: bool = False,
        **kwargs: Any,
    ) -> GenerationResult:
        order = self._resolve_order(
            decision.selected_model, decision.available_candidates, config
        )
        max_attempts = min(len(order), 1 + config.max_escalations)
        active_validator = validator or UnverifiedFreeTextValidator()

        attempts: list[CascadeAttempt] = []
        total_tokens = 0
        total_latency_ms = 0.0
        total_switch_ms = 0.0
        start_wall = time.perf_counter()
        last_good_response: tuple[str, BackendResponse, ValidationResult] | None = None

        for idx in range(max_attempts):
            elapsed_wall = time.perf_counter() - start_wall
            if elapsed_wall >= config.max_duration_s:
                break
            if total_tokens >= config.max_token_budget:
                break

            model_name = order[idx]
            remaining_tokens = min(max_new_tokens, config.max_token_budget - total_tokens)
            remaining_time = min(timeout_s, max(1.0, config.max_duration_s - elapsed_wall))

            switch_ms = 0.0
            try:
                switch_ms = self.lifecycle.prepare_model(model_name)
                backend = self.registry.get_backend(model_name)
                resp = backend.generate(
                    prompt,
                    max_new_tokens=remaining_tokens,
                    temperature=temperature,
                    timeout_s=remaining_time,
                    logprobs=logprobs,
                    **kwargs,
                )
            except (BackendError, Exception) as exc:
                err_val = ValidationResult(
                    status=ValidationStatus.FAILED,
                    validator_name=active_validator.name,
                    reason=f"Execution failed: {exc}",
                )
                attempts.append(
                    CascadeAttempt(
                        attempt_index=idx,
                        model_name=model_name,
                        text="",
                        validation=err_val,
                        latency_ms=switch_ms,
                        model_switch_ms=switch_ms,
                        error=str(exc),
                    )
                )
                total_switch_ms += switch_ms
                total_latency_ms += switch_ms
                self.registry.record_inference_measurement(
                    model_name, latency_ms=switch_ms, completed=False
                )
                continue

            step_latency = resp.latency_ms + switch_ms
            total_switch_ms += switch_ms
            total_latency_ms += step_latency
            total_tokens += resp.total_tokens

            val_res = active_validator.validate(resp.text)
            hist_q, _ = self.registry.effective_task_quality(model_name, task.category)
            conf = self.confidence_estimator.estimate(
                resp,
                validation=val_res,
                historical_task_rate=hist_q if self.registry.get_record(model_name).measured.sample_count > 0 else None,
            )

            self.registry.record_inference_measurement(
                model_name,
                latency_ms=step_latency,
                throughput_tps=resp.tokens_per_second,
                ttft_ms=resp.ttft_ms,
                completed=True,
            )

            attempts.append(
                CascadeAttempt(
                    attempt_index=idx,
                    model_name=model_name,
                    text=resp.text,
                    validation=val_res,
                    confidence=conf,
                    latency_ms=step_latency,
                    model_switch_ms=switch_ms,
                    completion_tokens=resp.completion_tokens,
                )
            )
            last_good_response = (model_name, resp, val_res)

            accepted = val_res.status == ValidationStatus.PASSED or (
                val_res.status == ValidationStatus.UNVERIFIED and not config.escalate_on_unverified
            )
            if accepted:
                return GenerationResult(
                    text=resp.text,
                    selected_model=model_name,
                    routing_reason=(
                        f"{decision.selection_reason} [cascade step {idx + 1}/{max_attempts}: accepted]"
                    ),
                    task_category=task.category,
                    complexity_level=complexity.level,
                    complexity_score=complexity.score,
                    latency_ms=total_latency_ms,
                    ttft_ms=resp.ttft_ms,
                    model_switch_ms=total_switch_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    total_tokens=total_tokens,
                    tokens_per_second=resp.tokens_per_second,
                    decision=decision,
                    validation=val_res,
                    confidence=conf,
                    cascade_used=True,
                    escalated=idx > 0,
                    escalation_count=idx,
                    inference_calls=len(attempts),
                    cascade_attempts=attempts,
                )

        # Fallback model execution if all cascade attempts failed and fallback wasn't tried yet
        if (
            config.fallback_model
            and config.fallback_model in self.registry
            and all(a.model_name != config.fallback_model for a in attempts)
        ):
            fb = config.fallback_model
            try:
                switch_ms = self.lifecycle.prepare_model(fb)
                resp = self.registry.get_backend(fb).generate(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    timeout_s=timeout_s,
                    logprobs=logprobs,
                    **kwargs,
                )
                val_res = active_validator.validate(resp.text)
                conf = self.confidence_estimator.estimate(resp, validation=val_res)
                step_lat = resp.latency_ms + switch_ms
                total_latency_ms += step_lat
                total_switch_ms += switch_ms
                total_tokens += resp.total_tokens
                attempts.append(
                    CascadeAttempt(
                        attempt_index=len(attempts),
                        model_name=fb,
                        text=resp.text,
                        validation=val_res,
                        confidence=conf,
                        latency_ms=step_lat,
                        model_switch_ms=switch_ms,
                        completion_tokens=resp.completion_tokens,
                    )
                )
                last_good_response = (fb, resp, val_res)
            except Exception:
                pass

        if last_good_response is None:
            raise CascadeExhaustedError(
                f"Model cascade exhausted all {len(attempts)} attempt(s) without a valid backend response."
            )

        if config.raise_on_exhausted:
            raise CascadeExhaustedError(
                f"Model cascade exhausted after {len(attempts)} attempt(s) without passing validation."
            )

        final_model, final_resp, final_val = last_good_response
        final_conf = attempts[-1].confidence
        return GenerationResult(
            text=final_resp.text,
            selected_model=final_model,
            routing_reason=(
                f"{decision.selection_reason} [cascade exhausted after {len(attempts)} attempt(s)]"
            ),
            task_category=task.category,
            complexity_level=complexity.level,
            complexity_score=complexity.score,
            latency_ms=total_latency_ms,
            ttft_ms=final_resp.ttft_ms,
            model_switch_ms=total_switch_ms,
            prompt_tokens=final_resp.prompt_tokens,
            completion_tokens=final_resp.completion_tokens,
            total_tokens=total_tokens,
            tokens_per_second=final_resp.tokens_per_second,
            decision=decision,
            validation=final_val,
            confidence=final_conf,
            cascade_used=True,
            escalated=len(attempts) > 1,
            escalation_count=max(0, len(attempts) - 1),
            inference_calls=len(attempts),
            cascade_attempts=attempts,
        )
