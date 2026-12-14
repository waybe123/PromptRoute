"""Routing policies, optimization profiles, and deterministic selection logic."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from promptroute.exceptions import ConfigurationError, NoSuitableModelError
from promptroute.hardware import check_model_hardware_fit
from promptroute.registry import ModelRegistry
from promptroute.types import (
    ComplexityEstimate,
    ComplexityLevel,
    DeviceType,
    HardwareSnapshot,
    ModelRecord,
    OptimizationProfile,
    RoutingDecision,
    TaskCategory,
    TaskClassificationResult,
)


@dataclass
class RoutingContext:
    """Inputs supplied to a routing policy for selecting a model."""

    prompt: str
    task: TaskClassificationResult
    complexity: ComplexityEstimate
    registry: ModelRegistry
    hardware: HardwareSnapshot | None = None
    required_context: int = 512
    optimization_profile: OptimizationProfile = OptimizationProfile.BALANCED
    quality_weight: float = 0.50
    latency_weight: float = 0.35
    memory_weight: float = 0.15
    seed: int = 42
    preferred_model: str | None = None
    excluded_models: set[str] = field(default_factory=set)
    enable_hardware_awareness: bool = True


def resolve_profile_weights(
    profile: OptimizationProfile,
    quality_weight: float,
    latency_weight: float,
    memory_weight: float,
) -> tuple[float, float, float]:
    """Return normalized (quality, latency, memory) weights for an optimization profile."""
    presets: dict[OptimizationProfile, tuple[float, float, float]] = {
        OptimizationProfile.QUALITY_FIRST: (0.75, 0.15, 0.10),
        OptimizationProfile.SPEED_FIRST: (0.20, 0.70, 0.10),
        OptimizationProfile.BALANCED: (0.50, 0.35, 0.15),
        OptimizationProfile.LOW_MEMORY: (0.25, 0.25, 0.50),
    }
    if profile in presets:
        return presets[profile]
    total = quality_weight + latency_weight + memory_weight
    if total <= 0:
        return (0.50, 0.35, 0.15)
    return (quality_weight / total, latency_weight / total, memory_weight / total)


def _filter_candidates(ctx: RoutingContext) -> tuple[list[ModelRecord], dict[str, str]]:
    """Filter models by enablement, exclusion, task support, and hardware constraints."""
    all_models = ctx.registry.list_models(enabled_only=True)
    rejected: dict[str, str] = {}
    task_matched: list[ModelRecord] = []

    for rec in all_models:
        if rec.name in ctx.excluded_models:
            rejected[rec.name] = "excluded"
            continue
        if (
            ctx.task.category != TaskCategory.UNKNOWN
            and ctx.task.category not in rec.declared.supported_tasks
        ):
            rejected[rec.name] = f"unsupported_task:{ctx.task.category.value}"
            continue
        task_matched.append(rec)

    # If strict task filtering eliminated everything, allow models supporting UNKNOWN
    if not task_matched:
        task_matched = [
            rec
            for rec in all_models
            if rec.name not in ctx.excluded_models
        ]

    if not ctx.enable_hardware_awareness or ctx.hardware is None:
        if not task_matched:
            raise NoSuitableModelError("No enabled models available for routing.")
        return task_matched, rejected

    hw_fitted: list[ModelRecord] = []
    for rec in task_matched:
        ok, reason = check_model_hardware_fit(
            rec, ctx.hardware, required_context=ctx.required_context
        )
        if ok:
            hw_fitted.append(rec)
        else:
            rejected[rec.name] = reason

    # Hardware fallback: if GPU models didn't fit VRAM, keep CPU candidates if any exist
    if not hw_fitted:
        cpu_fallback = [
            rec for rec in task_matched if rec.device_type == DeviceType.CPU
        ]
        if cpu_fallback:
            return cpu_fallback, rejected
        raise NoSuitableModelError(
            f"No registered model satisfies hardware constraints. Rejected: {rejected}"
        )

    return hw_fitted, rejected


def _model_latency_estimate(registry: ModelRegistry, rec: ModelRecord) -> float:
    lat = registry.effective_latency_ms(rec.name)
    if lat is not None:
        return lat
    # Heuristic fallback only when neither measured nor declared latency exists
    params = rec.declared.parameters_b or 1.0
    base = 120.0 * params
    return base * (1.8 if rec.device_type == DeviceType.CPU else 1.0)


def _model_memory_cost(rec: ModelRecord) -> float:
    return float(max(rec.declared.estimated_vram_mb, rec.declared.estimated_memory_mb))


def _min_max_normalize(values: dict[str, float], *, invert: bool = False) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    span = hi - lo
    out: dict[str, float] = {}
    for k, v in values.items():
        norm = 0.5 if span < 1e-9 else (v - lo) / span
        out[k] = round(1.0 - norm if invert else norm, 4)
    return out


class RoutingPolicy(ABC):
    """Abstract base class for PromptRoute model selection policies."""

    name: str = "base"

    @abstractmethod
    def select(self, ctx: RoutingContext) -> RoutingDecision:
        """Choose a model and return a fully populated RoutingDecision."""


class FixedPolicy(RoutingPolicy):
    """Always route requests to a specified fixed model (or first candidate)."""

    name = "fixed"

    def __init__(self, target_model: str | None = None) -> None:
        self.target_model = target_model

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        chosen_name = ctx.preferred_model or self.target_model
        by_name = {c.name: c for c in candidates}
        if chosen_name and chosen_name in by_name:
            selected = by_name[chosen_name]
            reason = f"FixedPolicy selected configured model '{selected.name}'."
        else:
            selected = sorted(candidates, key=lambda c: c.name)[0]
            reason = (
                f"FixedPolicy target '{chosen_name}' unavailable; fell back to '{selected.name}'."
                if chosen_name
                else f"FixedPolicy selected '{selected.name}'."
            )
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=reason,
            estimated_latency_ms=_model_latency_estimate(ctx.registry, selected),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores={c.name: 1.0 if c.name == selected.name else 0.0 for c in candidates},
            seed=ctx.seed,
        )


class RoundRobinPolicy(RoutingPolicy):
    """Deterministic round-robin rotation across available candidates."""

    name = "round_robin"

    def __init__(self) -> None:
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        ordered = sorted(candidates, key=lambda c: c.name)
        idx = self._cursor % len(ordered)
        selected = ordered[idx]
        self._cursor += 1
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in ordered],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=f"RoundRobinPolicy rotation index {idx} of {len(ordered)}.",
            estimated_latency_ms=_model_latency_estimate(ctx.registry, selected),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores={c.name: 1.0 if c.name == selected.name else 0.0 for c in ordered},
            seed=ctx.seed,
        )


class TaskBasedPolicy(RoutingPolicy):
    """Select the model with highest historical or declared capability for the detected task."""

    name = "task_based"

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        scores: dict[str, float] = {}
        sources: dict[str, str] = {}
        for rec in candidates:
            q, src = ctx.registry.effective_task_quality(rec.name, ctx.task.category)
            # Slight deterministic tie-break favoring faster model when quality ties
            lat = _model_latency_estimate(ctx.registry, rec)
            tie_bonus = max(0.0, 0.02 - lat / 1_000_000.0)
            scores[rec.name] = round(q + tie_bonus, 6)
            sources[rec.name] = src

        selected = max(candidates, key=lambda c: (scores[c.name], c.name))
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=(
                f"TaskBasedPolicy matched task '{ctx.task.category.value}' using "
                f"{sources[selected.name]} (score={scores[selected.name]:.3f})."
            ),
            estimated_latency_ms=_model_latency_estimate(ctx.registry, selected),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=scores,
            seed=ctx.seed,
        )


class ComplexityBasedPolicy(RoutingPolicy):
    """Route SIMPLE prompts to lightweight models and COMPLEX prompts to stronger models."""

    name = "complexity_based"

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        # Rank candidates by capability/parameter scale
        ranked_by_strength = sorted(
            candidates,
            key=lambda c: (
                c.declared.quality_prior,
                c.declared.parameters_b or 0.0,
                -_model_latency_estimate(ctx.registry, c),
                c.name,
            ),
        )
        n = len(ranked_by_strength)
        if ctx.complexity.level == ComplexityLevel.SIMPLE:
            selected = ranked_by_strength[0]
            tier = "smallest/fastest"
        elif ctx.complexity.level == ComplexityLevel.MODERATE:
            selected = ranked_by_strength[n // 2] if n >= 3 else ranked_by_strength[0]
            tier = "mid-tier"
        else:
            selected = ranked_by_strength[-1]
            tier = "highest-capacity"

        scores = {
            c.name: round((idx + 1) / n, 4) for idx, c in enumerate(ranked_by_strength)
        }
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=(
                f"ComplexityBasedPolicy mapped '{ctx.complexity.level.value}' "
                f"(score={ctx.complexity.score:.2f}) to {tier} candidate '{selected.name}'."
            ),
            estimated_latency_ms=_model_latency_estimate(ctx.registry, selected),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=scores,
            seed=ctx.seed,
        )


class LatencyAwarePolicy(RoutingPolicy):
    """Prefer lowest measured or estimated inference latency among candidates."""

    name = "latency_aware"

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        latencies = {c.name: _model_latency_estimate(ctx.registry, c) for c in candidates}
        scores = _min_max_normalize(latencies, invert=True)
        selected = min(candidates, key=lambda c: (latencies[c.name], c.name))
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=(
                f"LatencyAwarePolicy selected lowest latency candidate '{selected.name}' "
                f"(est={latencies[selected.name]:.1f} ms)."
            ),
            estimated_latency_ms=latencies[selected.name],
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=scores,
            seed=ctx.seed,
        )


class ResourceAwarePolicy(RoutingPolicy):
    """Prefer models with lowest RAM/VRAM footprint and safe hardware headroom."""

    name = "resource_aware"

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        mem_costs = {c.name: _model_memory_cost(c) for c in candidates}
        scores = _min_max_normalize(mem_costs, invert=True)
        selected = min(candidates, key=lambda c: (mem_costs[c.name], c.name))
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=(
                f"ResourceAwarePolicy selected lowest memory candidate '{selected.name}' "
                f"(est={mem_costs[selected.name]:.0f} MB)."
            ),
            estimated_latency_ms=_model_latency_estimate(ctx.registry, selected),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=scores,
            seed=ctx.seed,
        )


class QualityAwarePolicy(RoutingPolicy):
    """Maximize expected task quality using historical task accuracy and quality priors."""

    name = "quality_aware"

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        raw_q: dict[str, float] = {}
        for rec in candidates:
            q, _ = ctx.registry.effective_task_quality(rec.name, ctx.task.category)
            raw_q[rec.name] = q
        selected = max(candidates, key=lambda c: (raw_q[c.name], c.declared.parameters_b or 0.0, c.name))
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=(
                f"QualityAwarePolicy selected '{selected.name}' for '{ctx.task.category.value}' "
                f"(quality={raw_q[selected.name]:.3f})."
            ),
            estimated_latency_ms=_model_latency_estimate(ctx.registry, selected),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=raw_q,
            seed=ctx.seed,
        )


class HybridPolicy(RoutingPolicy):
    """Multi-objective routing combining task capability, complexity gating, latency, and memory."""

    name = "hybrid"

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        w_q, w_l, w_m = resolve_profile_weights(
            ctx.optimization_profile,
            ctx.quality_weight,
            ctx.latency_weight,
            ctx.memory_weight,
        )

        # Complexity-modulated effective weights:
        # Simple prompts emphasize speed/memory; complex prompts emphasize quality.
        if ctx.optimization_profile == OptimizationProfile.BALANCED:
            if ctx.complexity.level == ComplexityLevel.SIMPLE:
                w_q, w_l, w_m = 0.25, 0.55, 0.20
            elif ctx.complexity.level == ComplexityLevel.COMPLEX:
                w_q, w_l, w_m = 0.72, 0.20, 0.08

        raw_quality: dict[str, float] = {}
        raw_latency: dict[str, float] = {}
        raw_memory: dict[str, float] = {}

        for rec in candidates:
            q, _ = ctx.registry.effective_task_quality(rec.name, ctx.task.category)
            # Adjust quality expectation slightly for complex tasks on very small models
            if (
                ctx.complexity.level == ComplexityLevel.COMPLEX
                and rec.declared.parameters_b is not None
                and rec.declared.parameters_b < 2.0
                and ctx.task.category
                in {
                    TaskCategory.MATHEMATICAL_REASONING,
                    TaskCategory.LOGICAL_REASONING,
                    TaskCategory.CODE_GENERATION,
                    TaskCategory.STRUCTURED_JSON,
                }
            ):
                q = max(0.0, q - 0.12)
            raw_quality[rec.name] = q
            raw_latency[rec.name] = _model_latency_estimate(ctx.registry, rec)
            raw_memory[rec.name] = _model_memory_cost(rec)

        norm_q = _min_max_normalize(raw_quality, invert=False)
        norm_l = _min_max_normalize(raw_latency, invert=True)
        norm_m = _min_max_normalize(raw_memory, invert=True)

        total_scores: dict[str, float] = {}
        for rec in candidates:
            n = rec.name
            total_scores[n] = round(
                w_q * norm_q[n] + w_l * norm_l[n] + w_m * norm_m[n],
                4,
            )

        selected = max(candidates, key=lambda c: (total_scores[c.name], raw_quality[c.name], c.name))
        return RoutingDecision(
            selected_model=selected.name,
            task_category=ctx.task.category,
            task_confidence=ctx.task.confidence,
            estimated_complexity=ctx.complexity,
            available_candidates=[c.name for c in candidates],
            rejected_candidates=rejected,
            routing_policy=self.name,
            optimization_profile=ctx.optimization_profile,
            selection_reason=(
                f"HybridPolicy[{ctx.optimization_profile.value}] selected '{selected.name}' "
                f"(score={total_scores[selected.name]:.3f}, task={ctx.task.category.value}, "
                f"complexity={ctx.complexity.level.value}, weights=Q:{w_q:.2f}/L:{w_l:.2f}/M:{w_m:.2f})."
            ),
            estimated_latency_ms=raw_latency[selected.name],
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=total_scores,
            seed=ctx.seed,
        )


class PolicyRegistry:
    """Registry mapping policy names (including aliases and custom policies) to instances."""

    def __init__(self) -> None:
        self._policies: dict[str, RoutingPolicy] = {}
        self.register("fixed", FixedPolicy())
        self.register("round_robin", RoundRobinPolicy())
        self.register("task_based", TaskBasedPolicy())
        self.register("complexity_based", ComplexityBasedPolicy())
        self.register("latency_aware", LatencyAwarePolicy())
        self.register("resource_aware", ResourceAwarePolicy())
        self.register("quality_aware", QualityAwarePolicy())
        self.register("hybrid", HybridPolicy())
        # Profile convenience aliases map directly to HybridPolicy
        for alias in ("balanced", "quality_first", "speed_first", "low_memory"):
            self.register(alias, HybridPolicy())

    def register(self, name: str, policy: RoutingPolicy) -> None:
        self._policies[name.lower()] = policy

    def get(self, name: str) -> RoutingPolicy:
        key = name.lower()
        if key not in self._policies:
            raise ConfigurationError(
                f"Unknown routing policy '{name}'. Available: {sorted(self._policies)}"
            )
        return self._policies[key]

    def list_names(self) -> list[str]:
        return sorted(self._policies.keys())
