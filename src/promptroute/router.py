"""Public Router SDK unifying classification, complexity, hardware awareness, routing, and cascade."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from promptroute.cascade import CascadeConfig, ModelCascadeExecutor
from promptroute.classification import (
    HybridTaskClassifier,
    RuleBasedTaskClassifier,
    SklearnTaskClassifier,
)
from promptroute.complexity import PromptComplexityEstimator
from promptroute.confidence import ConfidenceEstimator
from promptroute.exceptions import BackendError, NoSuitableModelError
from promptroute.hardware import HardwareDetector, ModelLifecycleManager
from promptroute.logging_config import configure_logging
from promptroute.policies import PolicyRegistry, RoutingContext, RoutingPolicy
from promptroute.profiling import ModelProfiler, ModelProfileRecord, ProfileStore
from promptroute.registry import ModelConfig, ModelRegistry
from promptroute.security import enforce_prompt_limits
from promptroute.types import (
    ComplexityEstimate,
    GenerationResult,
    HardwareSnapshot,
    ModelRecord,
    OptimizationProfile,
    RouterConfig,
    RoutingDecision,
    TaskCategory,
    TaskClassificationResult,
    ValidationStatus,
)
from promptroute.validation import ResponseValidator, UnverifiedFreeTextValidator

_PROFILE_ALIASES: dict[str, OptimizationProfile] = {
    "quality_first": OptimizationProfile.QUALITY_FIRST,
    "speed_first": OptimizationProfile.SPEED_FIRST,
    "balanced": OptimizationProfile.BALANCED,
    "low_memory": OptimizationProfile.LOW_MEMORY,
    "custom": OptimizationProfile.CUSTOM,
}


class Router:
    """Adaptive, hardware-aware LLM router and cascade orchestrator."""

    def __init__(
        self,
        *,
        policy: str = "balanced",
        config: RouterConfig | None = None,
        classifier: RuleBasedTaskClassifier | HybridTaskClassifier | None = None,
        sklearn_classifier: SklearnTaskClassifier | None = None,
        complexity_estimator: PromptComplexityEstimator | None = None,
        confidence_estimator: ConfidenceEstimator | None = None,
        profile_store_path: str | Path = ":memory:",
    ) -> None:
        self.config = config or RouterConfig(policy=policy)
        if policy != "balanced" and config is None:
            self.config.policy = policy
        if self.config.policy.lower() in _PROFILE_ALIASES and config is None:
            self.config.optimization_profile = _PROFILE_ALIASES[self.config.policy.lower()]

        self.logger = configure_logging()
        self.registry = ModelRegistry()
        self.hardware_detector = HardwareDetector()
        self.lifecycle = ModelLifecycleManager(
            self.registry, max_loaded_gpu_models=self.config.max_loaded_gpu_models
        )
        self.policy_registry = PolicyRegistry()
        self.classifier = classifier or HybridTaskClassifier(
            rule_classifier=RuleBasedTaskClassifier(),
            ml_classifier=sklearn_classifier,
        )
        self.complexity_estimator = complexity_estimator or PromptComplexityEstimator()
        self.confidence_estimator = confidence_estimator or ConfidenceEstimator()
        self.cascade_executor = ModelCascadeExecutor(
            self.registry, self.lifecycle, self.confidence_estimator
        )
        self.profile_store = ProfileStore(profile_store_path)
        self.profiler = ModelProfiler(self.registry, self.lifecycle, self.profile_store)
        self._decision_history: list[RoutingDecision] = []
        self._cached_hardware: HardwareSnapshot | None = None

    def register_model(self, config: ModelConfig) -> ModelRecord:
        """Register an inference model with user-declared capabilities."""
        return self.registry.register(config)

    def remove_model(self, name: str) -> None:
        """Unregister a model and unload it if currently loaded."""
        if name in self.registry:
            backend = self.registry.get_backend(name)
            if backend.capabilities.supports_load_unload and backend.is_loaded:
                backend.unload()
        self.registry.remove(name)

    def list_models(self, *, enabled_only: bool = True) -> list[ModelRecord]:
        """List registered models."""
        return self.registry.list_models(enabled_only=enabled_only)

    def register_policy(self, name: str, policy: RoutingPolicy) -> None:
        """Register a custom RoutingPolicy."""
        self.policy_registry.register(name, policy)

    def detect_hardware(self, *, refresh: bool = True) -> HardwareSnapshot:
        """Detect current CPU, RAM, GPU, VRAM, and backend availability."""
        if refresh or self._cached_hardware is None:
            self._cached_hardware = self.hardware_detector.detect()
        return self._cached_hardware

    def classify(self, prompt: str) -> TaskClassificationResult:
        """Classify the task category of an input prompt."""
        enforce_prompt_limits(prompt, self.config.max_prompt_chars)
        return self.classifier.classify(prompt)

    def estimate_complexity(
        self,
        prompt: str,
        *,
        task: TaskCategory | None = None,
        max_new_tokens: int | None = None,
    ) -> ComplexityEstimate:
        """Estimate prompt difficulty using structural and task features."""
        enforce_prompt_limits(prompt, self.config.max_prompt_chars)
        resolved_task = task or self.classifier.classify(prompt).category
        return self.complexity_estimator.estimate(
            prompt,
            task_category=resolved_task,
            max_new_tokens=max_new_tokens or self.config.default_max_new_tokens,
        )

    def inspect_decision(
        self,
        prompt: str,
        *,
        policy: str | None = None,
        optimization_profile: OptimizationProfile | None = None,
        preferred_model: str | None = None,
        max_new_tokens: int | None = None,
        excluded_models: set[str] | None = None,
        refresh_hardware: bool = False,
    ) -> RoutingDecision:
        """Run routing decision logic without executing inference."""
        enforce_prompt_limits(prompt, self.config.max_prompt_chars)
        task_res = self.classifier.classify(prompt)
        complexity = self.complexity_estimator.estimate(
            prompt,
            task_category=task_res.category,
            max_new_tokens=max_new_tokens or self.config.default_max_new_tokens,
        )
        policy_name = policy or self.config.policy
        active_profile = optimization_profile or _PROFILE_ALIASES.get(
            policy_name.lower(), self.config.optimization_profile
        )
        hw = (
            self.detect_hardware(refresh=refresh_hardware or self._cached_hardware is None)
            if self.config.enable_hardware_awareness
            else None
        )
        ctx = RoutingContext(
            prompt=prompt,
            task=task_res,
            complexity=complexity,
            registry=self.registry,
            hardware=hw,
            required_context=complexity.features.estimated_tokens + (max_new_tokens or self.config.default_max_new_tokens),
            optimization_profile=active_profile,
            quality_weight=self.config.quality_weight,
            latency_weight=self.config.latency_weight,
            memory_weight=self.config.memory_weight,
            seed=self.config.seed,
            preferred_model=preferred_model,
            excluded_models=excluded_models or set(),
            enable_hardware_awareness=self.config.enable_hardware_awareness,
        )
        policy_obj = self.policy_registry.get(policy_name)
        return policy_obj.select(ctx)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        timeout_s: float | None = None,
        policy: str | None = None,
        optimization_profile: OptimizationProfile | None = None,
        preferred_model: str | None = None,
        cascade: bool = False,
        cascade_config: CascadeConfig | None = None,
        validator: ResponseValidator | None = None,
        logprobs: bool = False,
        **kwargs: Any,
    ) -> GenerationResult:
        """Route a prompt and execute synchronous inference (optionally with cascading)."""
        tokens_budget = max_new_tokens or self.config.default_max_new_tokens
        req_timeout = timeout_s or self.config.default_timeout_s

        if self.config.log_prompts:
            self.logger.info("Routing prompt (%d chars)", len(prompt))

        decision = self.inspect_decision(
            prompt,
            policy=policy,
            optimization_profile=optimization_profile,
            preferred_model=preferred_model,
            max_new_tokens=tokens_budget,
        )
        self._decision_history.append(decision)
        task_res = TaskClassificationResult(
            category=decision.task_category,
            confidence=decision.task_confidence,
            classifier_name=self.classifier.name,
        )

        if cascade:
            cfg = cascade_config or CascadeConfig(fallback_model=self.config.fallback_model)
            return self.cascade_executor.execute(
                prompt=prompt,
                decision=decision,
                task=task_res,
                complexity=decision.estimated_complexity,
                validator=validator,
                config=cfg,
                max_new_tokens=tokens_budget,
                temperature=temperature,
                timeout_s=req_timeout,
                logprobs=logprobs,
                **kwargs,
            )

        selected = decision.selected_model
        switch_ms = 0.0
        try:
            switch_ms = self.lifecycle.prepare_model(selected)
            backend = self.registry.get_backend(selected)
            resp = backend.generate(
                prompt,
                max_new_tokens=tokens_budget,
                temperature=temperature,
                timeout_s=req_timeout,
                logprobs=logprobs,
                **kwargs,
            )
        except BackendError as exc:
            fb = self.config.fallback_model
            if fb and fb != selected and fb in self.registry:
                switch_ms += self.lifecycle.prepare_model(fb)
                resp = self.registry.get_backend(fb).generate(
                    prompt,
                    max_new_tokens=tokens_budget,
                    temperature=temperature,
                    timeout_s=req_timeout,
                    logprobs=logprobs,
                    **kwargs,
                )
                selected = fb
                decision.selection_reason += f" [fallback to '{fb}' after error: {exc}]"
            else:
                self.registry.record_inference_measurement(selected, latency_ms=switch_ms, completed=False)
                raise

        total_latency_ms = resp.latency_ms + switch_ms
        active_val = validator or UnverifiedFreeTextValidator()
        val_res = active_val.validate(resp.text)
        hist_q, _ = self.registry.effective_task_quality(selected, decision.task_category)
        has_hist = self.registry.get_record(selected).measured.sample_count > 0
        conf = self.confidence_estimator.estimate(
            resp,
            validation=val_res,
            historical_task_rate=hist_q if has_hist else None,
        )
        self.registry.record_inference_measurement(
            selected,
            latency_ms=total_latency_ms,
            throughput_tps=resp.tokens_per_second,
            ttft_ms=resp.ttft_ms,
            completed=True,
        )
        if val_res.status != ValidationStatus.UNVERIFIED and decision.task_category == TaskCategory.STRUCTURED_JSON:
            self.registry.record_task_outcome(
                selected,
                decision.task_category,
                val_res.status == ValidationStatus.PASSED,
                is_json_task=True,
                json_valid=val_res.status == ValidationStatus.PASSED,
            )

        return GenerationResult(
            text=resp.text,
            selected_model=selected,
            routing_reason=decision.selection_reason,
            task_category=decision.task_category,
            complexity_level=decision.estimated_complexity.level,
            complexity_score=decision.estimated_complexity.score,
            latency_ms=total_latency_ms,
            ttft_ms=resp.ttft_ms,
            model_switch_ms=switch_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            tokens_per_second=resp.tokens_per_second,
            decision=decision,
            validation=val_res,
            confidence=conf,
            cascade_used=False,
            escalated=False,
            escalation_count=0,
            inference_calls=1,
        )

    async def agenerate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        timeout_s: float | None = None,
        policy: str | None = None,
        optimization_profile: OptimizationProfile | None = None,
        preferred_model: str | None = None,
        validator: ResponseValidator | None = None,
        logprobs: bool = False,
        **kwargs: Any,
    ) -> GenerationResult:
        """Route a prompt and execute asynchronous inference."""
        tokens_budget = max_new_tokens or self.config.default_max_new_tokens
        req_timeout = timeout_s or self.config.default_timeout_s

        decision = self.inspect_decision(
            prompt,
            policy=policy,
            optimization_profile=optimization_profile,
            preferred_model=preferred_model,
            max_new_tokens=tokens_budget,
        )
        self._decision_history.append(decision)
        selected = decision.selected_model
        t0 = time.perf_counter()
        switch_ms = self.lifecycle.prepare_model(selected)
        backend = self.registry.get_backend(selected)
        resp = await backend.agenerate(
            prompt,
            max_new_tokens=tokens_budget,
            temperature=temperature,
            timeout_s=req_timeout,
            logprobs=logprobs,
            **kwargs,
        )
        total_latency_ms = max(resp.latency_ms + switch_ms, (time.perf_counter() - t0) * 1000.0)
        val_res = (validator or UnverifiedFreeTextValidator()).validate(resp.text)
        conf = self.confidence_estimator.estimate(resp, validation=val_res)
        self.registry.record_inference_measurement(
            selected,
            latency_ms=total_latency_ms,
            throughput_tps=resp.tokens_per_second,
            ttft_ms=resp.ttft_ms,
            completed=True,
        )
        return GenerationResult(
            text=resp.text,
            selected_model=selected,
            routing_reason=decision.selection_reason,
            task_category=decision.task_category,
            complexity_level=decision.estimated_complexity.level,
            complexity_score=decision.estimated_complexity.score,
            latency_ms=total_latency_ms,
            ttft_ms=resp.ttft_ms,
            model_switch_ms=switch_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            total_tokens=resp.total_tokens,
            tokens_per_second=resp.tokens_per_second,
            decision=decision,
            validation=val_res,
            confidence=conf,
        )

    def profile_models(
        self,
        model_names: list[str] | None = None,
        *,
        prompts: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 96,
    ) -> list[ModelProfileRecord]:
        """Run empirical profiling on specified or all enabled registered models."""
        targets = model_names or [m.name for m in self.registry.list_models(enabled_only=True)]
        if not targets:
            raise NoSuitableModelError("No models registered to profile.")
        return [
            self.profiler.profile_model(name, prompts=prompts, max_new_tokens=max_new_tokens)
            for name in targets
        ]

    def export_stats(self, path: str | Path) -> Path:
        """Export anonymized routing statistics, registry metrics, and lifecycle counts to JSON."""
        out = Path(path)
        payload = {
            "policy": self.config.policy,
            "optimization_profile": self.config.optimization_profile.value,
            "total_decisions": len(self._decision_history),
            "lifecycle": self.lifecycle.stats(),
            "models": self.registry.summary(),
            "recent_decisions": [
                {
                    "selected_model": d.selected_model,
                    "task_category": d.task_category.value,
                    "complexity_level": d.estimated_complexity.level.value,
                    "complexity_score": d.estimated_complexity.score,
                    "routing_policy": d.routing_policy,
                    "selection_reason": d.selection_reason,
                    "timestamp": d.timestamp.isoformat(),
                }
                for d in self._decision_history[-50:]
            ],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def unload_models(self) -> None:
        """Unload any loaded backends cleanly."""
        self.lifecycle.unload_all()

    def close(self) -> None:
        """Release models and close SQLite profile store."""
        self.unload_models()
        self.profile_store.close()

    def __enter__(self) -> Router:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
