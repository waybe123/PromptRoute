"""Benchmark evaluation engine, retrospective Oracle reference, and Pareto analysis."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
import psutil
from pydantic import BaseModel, Field

from promptroute.cascade import CascadeConfig
from promptroute.hardware import query_vram_used_mb
from promptroute.types import TaskCategory, ValidationResult, ValidationStatus
from promptroute.validation import (
    JsonSchemaValidator,
    JsonSyntaxValidator,
    MultipleChoiceValidator,
    NumericAnswerValidator,
    RegexFormatValidator,
    RequiredFieldValidator,
    ResponseValidator,
    UnverifiedFreeTextValidator,
)


class BenchmarkItem(BaseModel):
    """Single labeled benchmark prompt with split and objective validation specification."""

    id: str
    prompt: str
    task_category: TaskCategory
    expected_output: str | float | int | None = None
    validation_method: Literal[
        "numeric",
        "multiple_choice",
        "json_schema",
        "json_syntax",
        "required_fields",
        "exact_match",
        "substring",
        "regex",
        "unverified",
    ] = "unverified"
    validation_params: dict[str, Any] = Field(default_factory=dict)
    difficulty: Literal["simple", "moderate", "complex"] = "moderate"
    split: Literal["classifier_train", "router_train", "validation", "test"] = "test"
    source: str = "original_curated"


class ItemRunRecord(BaseModel):
    """Observed evaluation result for one benchmark prompt under one strategy."""

    item_id: str
    task_category: TaskCategory
    selected_model: str
    passed: bool
    unverified: bool = False
    json_valid: bool | None = None
    latency_ms: float
    model_switch_ms: float = 0.0
    inference_calls: int = 1
    escalated: bool = False
    completion_tokens: int = 0
    response_preview: str = ""


class StrategyBenchmarkSummary(BaseModel):
    """Aggregate benchmark metrics for a single routing strategy or fixed model."""

    strategy_name: str
    sample_count: int
    verifiable_count: int
    overall_accuracy: float
    macro_average_accuracy: float
    per_task_accuracy: dict[str, float]
    json_validity_rate: float | None = None
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    model_selection_distribution: dict[str, int]
    escalation_rate: float
    avg_inference_calls_per_request: float
    total_generated_tokens: int
    total_model_switching_overhead_ms: float
    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    is_theoretical_oracle: bool = False
    notes: str = ""


def build_validator_for_item(
    item: BenchmarkItem, *, include_ground_truth: bool = True
) -> ResponseValidator:
    """Construct a ResponseValidator for a BenchmarkItem.

    When ``include_ground_truth=False`` (e.g. during production/cascade execution),
    only structural/format validators are built—never ground-truth answer checks.
    """
    m = item.validation_method
    p = item.validation_params
    if m == "json_schema" and "schema" in p:
        return JsonSchemaValidator(p["schema"])
    if m == "required_fields" and "fields" in p:
        return RequiredFieldValidator(p["fields"])
    if m == "json_syntax":
        return JsonSyntaxValidator()
    if m == "regex" and "pattern" in p and not include_ground_truth:
        return UnverifiedFreeTextValidator()

    if not include_ground_truth:
        return UnverifiedFreeTextValidator()

    if m == "numeric" and item.expected_output is not None:
        return NumericAnswerValidator(
            float(item.expected_output),
            tolerance=float(p.get("tolerance", 1e-3)),
        )
    if m == "multiple_choice":
        choices = p.get("choices", [])
        expected = str(item.expected_output) if item.expected_output is not None else None
        return MultipleChoiceValidator(choices=choices, expected=expected)
    if m == "regex" and "pattern" in p:
        return RegexFormatValidator(p["pattern"])
    if m == "exact_match" and item.expected_output is not None:
        exp = str(item.expected_output).strip().lower()
        return RegexFormatValidator(rf"(?:^|\b){re.escape(exp)}(?:\b|$)")
    if m == "substring" and item.expected_output is not None:
        exp = str(item.expected_output).strip()
        return RegexFormatValidator(re.escape(exp))
    return UnverifiedFreeTextValidator()


def evaluate_item_response(item: BenchmarkItem, text: str) -> tuple[ValidationResult, bool | None]:
    """Evaluate a model output against a benchmark item's objective criteria."""
    validator = build_validator_for_item(item, include_ground_truth=True)
    res = validator.validate(text)

    json_valid: bool | None = None
    if item.task_category == TaskCategory.STRUCTURED_JSON or item.validation_method in {
        "json_syntax",
        "json_schema",
        "required_fields",
    }:
        jres = JsonSyntaxValidator().validate(text)
        json_valid = jres.status == ValidationStatus.PASSED
        # Also verify expected fields/values if provided in validation_params["expected_values"]
        if res.status == ValidationStatus.PASSED and "expected_values" in item.validation_params:
            from promptroute.validation import extract_json_candidate

            try:
                parsed = json.loads(extract_json_candidate(text))
                for k, expected_v in item.validation_params["expected_values"].items():
                    actual_v = parsed.get(k)
                    if isinstance(expected_v, str):
                        if str(actual_v).strip().lower() != expected_v.strip().lower():
                            res = ValidationResult(
                                status=ValidationStatus.FAILED,
                                validator_name="json_expected_value",
                                reason=f"Key '{k}': got {actual_v!r}, expected {expected_v!r}",
                                semantic_verified=True,
                            )
                            break
                    elif actual_v != expected_v:
                        res = ValidationResult(
                            status=ValidationStatus.FAILED,
                            validator_name="json_expected_value",
                            reason=f"Key '{k}': got {actual_v!r}, expected {expected_v!r}",
                            semantic_verified=True,
                        )
                        break
                else:
                    res.semantic_verified = True
            except Exception:
                pass
    return res, json_valid


def summarize_strategy_runs(
    strategy_name: str,
    runs: list[ItemRunRecord],
    *,
    peak_ram_mb: float | None = None,
    peak_vram_mb: float | None = None,
    is_theoretical_oracle: bool = False,
    notes: str = "",
) -> StrategyBenchmarkSummary:
    """Compute exact aggregate benchmark metrics from per-item run records."""
    verifiable = [r for r in runs if not r.unverified]
    overall_acc = (
        sum(1 for r in verifiable if r.passed) / len(verifiable) if verifiable else 0.0
    )

    by_task: dict[str, list[bool]] = {}
    for r in verifiable:
        by_task.setdefault(r.task_category.value, []).append(r.passed)
    per_task_acc = {
        k: round(sum(1 for x in vals if x) / len(vals), 4)
        for k, vals in sorted(by_task.items())
    }
    macro_acc = float(np.mean(list(per_task_acc.values()))) if per_task_acc else 0.0

    json_runs = [r for r in runs if r.json_valid is not None]
    json_rate = (
        round(sum(1 for r in json_runs if r.json_valid) / len(json_runs), 4)
        if json_runs
        else None
    )

    latencies = [r.latency_ms for r in runs]
    dist = dict(Counter(r.selected_model for r in runs))
    esc_rate = sum(1 for r in runs if r.escalated) / max(len(runs), 1)
    avg_calls = sum(r.inference_calls for r in runs) / max(len(runs), 1)
    total_tokens = sum(r.completion_tokens for r in runs)
    total_switch_ms = sum(r.model_switch_ms for r in runs)

    return StrategyBenchmarkSummary(
        strategy_name=strategy_name,
        sample_count=len(runs),
        verifiable_count=len(verifiable),
        overall_accuracy=round(overall_acc, 4),
        macro_average_accuracy=round(macro_acc, 4),
        per_task_accuracy=per_task_acc,
        json_validity_rate=json_rate,
        mean_latency_ms=round(float(np.mean(latencies)) if latencies else 0.0, 2),
        p50_latency_ms=round(float(np.percentile(latencies, 50)) if latencies else 0.0, 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)) if latencies else 0.0, 2),
        model_selection_distribution=dist,
        escalation_rate=round(esc_rate, 4),
        avg_inference_calls_per_request=round(avg_calls, 4),
        total_generated_tokens=total_tokens,
        total_model_switching_overhead_ms=round(total_switch_ms, 2),
        peak_ram_mb=round(peak_ram_mb, 2) if peak_ram_mb is not None else None,
        peak_vram_mb=round(peak_vram_mb, 2) if peak_vram_mb is not None else None,
        is_theoretical_oracle=is_theoretical_oracle,
        notes=notes,
    )


def compute_oracle_reference(
    per_model_runs: dict[str, dict[str, ItemRunRecord]],
    items: list[BenchmarkItem],
) -> StrategyBenchmarkSummary:
    """Compute a retrospective theoretical Oracle reference from per-model outputs.

    For each verifiable item, picks the fastest model that answered correctly
    (or the fastest model overall if none answered correctly).
    Never used as production routing and never fed ground truth during routing.
    """
    oracle_runs: list[ItemRunRecord] = []
    for item in items:
        candidates = [
            runs_by_id[item.id]
            for runs_by_id in per_model_runs.values()
            if item.id in runs_by_id
        ]
        if not candidates:
            continue
        passing = [c for c in candidates if c.passed and not c.unverified]
        chosen = (
            min(passing, key=lambda c: c.latency_ms)
            if passing
            else min(candidates, key=lambda c: c.latency_ms)
        )
        oracle_runs.append(chosen)

    return summarize_strategy_runs(
        "retrospective_oracle",
        oracle_runs,
        is_theoretical_oracle=True,
        notes=(
            "Retrospective theoretical upper bound computed post-hoc from per-model ground-truth "
            "evaluations; not achievable in production without prior answer knowledge."
        ),
    )


def compute_pareto_frontier(summaries: list[StrategyBenchmarkSummary]) -> list[str]:
    """Return names of non-dominated strategies optimizing (higher overall_accuracy, lower mean_latency_ms)."""
    real_strategies = [s for s in summaries if not s.is_theoretical_oracle]
    frontier: list[str] = []
    for cand in real_strategies:
        dominated = False
        for other in real_strategies:
            if other.strategy_name == cand.strategy_name:
                continue
            better_or_eq_acc = other.overall_accuracy >= cand.overall_accuracy
            better_or_eq_lat = other.mean_latency_ms <= cand.mean_latency_ms
            strictly_better = (
                other.overall_accuracy > cand.overall_accuracy
                or other.mean_latency_ms < cand.mean_latency_ms
            )
            if better_or_eq_acc and better_or_eq_lat and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cand.strategy_name)
    return frontier


class BenchmarkRunner:
    """Run reproducible routing benchmarks using a configured Router instance."""

    def __init__(self, router: Any) -> None:
        self.router = router

    def evaluate_strategy(
        self,
        strategy_name: str,
        items: list[BenchmarkItem],
        *,
        policy: str,
        preferred_model: str | None = None,
        cascade: bool = False,
        cascade_config: CascadeConfig | None = None,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> tuple[StrategyBenchmarkSummary, list[ItemRunRecord]]:
        runs: list[ItemRunRecord] = []
        proc = psutil.Process()
        peak_ram: float = 0.0
        peak_vram: float | None = None

        for item in items:
            struct_validator = (
                build_validator_for_item(item, include_ground_truth=False)
                if cascade
                else None
            )
            res = self.router.generate(
                item.prompt,
                policy=policy,
                preferred_model=preferred_model,
                cascade=cascade,
                cascade_config=cascade_config,
                validator=struct_validator,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            val_res, json_valid = evaluate_item_response(item, res.text)
            is_unverified = val_res.status == ValidationStatus.UNVERIFIED
            passed = val_res.status == ValidationStatus.PASSED

            ram_now = proc.memory_info().rss / (1024 * 1024)
            peak_ram = max(peak_ram, ram_now)
            vram_now = query_vram_used_mb()
            if vram_now is not None:
                peak_vram = max(peak_vram or 0.0, vram_now)

            runs.append(
                ItemRunRecord(
                    item_id=item.id,
                    task_category=item.task_category,
                    selected_model=res.selected_model,
                    passed=passed,
                    unverified=is_unverified,
                    json_valid=json_valid,
                    latency_ms=round(res.latency_ms, 2),
                    model_switch_ms=round(res.model_switch_ms, 2),
                    inference_calls=res.inference_calls,
                    escalated=res.escalated,
                    completion_tokens=res.completion_tokens,
                    response_preview=res.text[:160],
                )
            )

        summary = summarize_strategy_runs(
            strategy_name,
            runs,
            peak_ram_mb=peak_ram,
            peak_vram_mb=peak_vram,
        )
        return summary, runs

    def export_report(
        self,
        summaries: list[StrategyBenchmarkSummary],
        path: str | Path,
        *,
        pareto_frontier: list[str] | None = None,
    ) -> Path:
        out = Path(path)
        payload = {
            "pareto_frontier": pareto_frontier or compute_pareto_frontier(summaries),
            "strategies": [s.model_dump(mode="json") for s in summaries],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out
