"""Learned routing model with dataset leakage checks and JSON persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import cosine_similarity

from promptroute.exceptions import ConfigurationError, LeakageError
from promptroute.policies import (
    RoutingContext,
    RoutingPolicy,
    _filter_candidates,
    _model_latency_estimate,
)
from promptroute.types import (
    ComplexityEstimate,
    ModelRecord,
    RoutingDecision,
    TaskCategory,
)

_TASK_INDEX: dict[TaskCategory, int] = {cat: idx for idx, cat in enumerate(TaskCategory)}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def check_split_leakage(
    train_prompts: list[str],
    test_prompts: list[str],
    *,
    similarity_threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Detect exact or near-duplicate paraphrase leakage between train and test prompts.

    Returns an empty list when clean, or raises ``LeakageError`` when duplicates/near-duplicates
    exceed ``similarity_threshold``.
    """
    if not train_prompts or not test_prompts:
        return []

    norm_train = {_normalize_text(p): i for i, p in enumerate(train_prompts)}
    leaks: list[dict[str, Any]] = []
    for j, tp in enumerate(test_prompts):
        nt = _normalize_text(tp)
        if nt in norm_train:
            leaks.append(
                {
                    "train_index": norm_train[nt],
                    "test_index": j,
                    "similarity": 1.0,
                    "reason": "exact_normalized_match",
                }
            )

    if not leaks:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        all_texts = list(train_prompts) + list(test_prompts)
        mat = vec.fit_transform(all_texts)
        train_mat = mat[: len(train_prompts)]
        test_mat = mat[len(train_prompts) :]
        sims = cosine_similarity(train_mat, test_mat)
        for i in range(sims.shape[0]):
            for j in range(sims.shape[1]):
                score = float(sims[i, j])
                if score >= similarity_threshold:
                    leaks.append(
                        {
                            "train_index": i,
                            "test_index": j,
                            "similarity": round(score, 4),
                            "reason": "near_duplicate_char_ngram",
                        }
                    )

    if leaks:
        raise LeakageError(
            f"Detected {len(leaks)} train/test leakage pair(s) (threshold={similarity_threshold}). "
            f"First example: {leaks[0]}"
        )
    return leaks


class LearnedTrainingSample(BaseModel):
    """Single historical routing evaluation sample for training the learned router."""

    prompt: str
    task_category: TaskCategory
    complexity: ComplexityEstimate
    model_name: str
    model_parameters_b: float = 1.0
    model_memory_mb: float = 512.0
    model_quality_prior: float = 0.5
    historical_task_rate: float = 0.5
    historical_latency_ms: float = 100.0
    success: bool
    observed_latency_ms: float = Field(ge=0.0)


def build_feature_vector(
    *,
    task_category: TaskCategory,
    complexity: ComplexityEstimate,
    model_record: ModelRecord,
    historical_task_rate: float,
    historical_latency_ms: float,
) -> list[float]:
    """Build numeric feature vector combining prompt, task, complexity, and model signals."""
    f = complexity.features
    task_one_hot = [1.0 if cat == task_category else 0.0 for cat in TaskCategory]
    numeric = [
        complexity.score,
        min(1.0, f.estimated_tokens / 512.0),
        min(1.0, f.instruction_count / 6.0),
        min(1.0, f.math_expression_count / 4.0),
        min(1.0, f.code_indicator_count / 4.0),
        1.0 if f.requires_structured_output else 0.0,
        float(model_record.declared.parameters_b or 1.0) / 10.0,
        float(model_record.declared.estimated_memory_mb) / 8192.0,
        float(model_record.declared.quality_prior),
        float(historical_task_rate),
        min(1.0, float(historical_latency_ms) / 5000.0),
    ]
    return task_one_hot + numeric


def _build_sample_vector(sample: LearnedTrainingSample) -> list[float]:
    f = sample.complexity.features
    task_one_hot = [1.0 if cat == sample.task_category else 0.0 for cat in TaskCategory]
    numeric = [
        sample.complexity.score,
        min(1.0, f.estimated_tokens / 512.0),
        min(1.0, f.instruction_count / 6.0),
        min(1.0, f.math_expression_count / 4.0),
        min(1.0, f.code_indicator_count / 4.0),
        1.0 if f.requires_structured_output else 0.0,
        float(sample.model_parameters_b) / 10.0,
        float(sample.model_memory_mb) / 8192.0,
        float(sample.model_quality_prior),
        float(sample.historical_task_rate),
        min(1.0, float(sample.historical_latency_ms) / 5000.0),
    ]
    return task_one_hot + numeric


class LearnedRoutingPolicy(RoutingPolicy):
    """Scikit-learn learned router predicting per-model success probability and latency.

    Labeled ``experimental=True`` when training sample count is below
    ``min_samples_non_experimental``.
    """

    name = "learned"

    def __init__(
        self,
        *,
        latency_penalty_weight: float = 0.25,
        min_samples_non_experimental: int = 80,
    ) -> None:
        self.latency_penalty_weight = latency_penalty_weight
        self.min_samples_non_experimental = min_samples_non_experimental
        self._success_clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        self._latency_reg = Ridge(alpha=1.0, random_state=42)
        self._is_fitted = False
        self._constant_success_prob: float | None = None
        self._train_sample_count = 0
        self._train_prompts: list[str] = []

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def is_experimental(self) -> bool:
        return self._train_sample_count < self.min_samples_non_experimental

    def fit(
        self,
        samples: list[LearnedTrainingSample],
        *,
        held_out_test_prompts: list[str] | None = None,
    ) -> LearnedRoutingPolicy:
        """Fit success classifier and latency regressor after verifying zero train/test leakage."""
        if len(samples) < 8:
            raise ConfigurationError("LearnedRoutingPolicy requires at least 8 training samples.")

        train_prompts = [s.prompt for s in samples]
        if held_out_test_prompts:
            check_split_leakage(train_prompts, held_out_test_prompts)

        x = np.asarray([_build_sample_vector(s) for s in samples], dtype=np.float64)
        y_succ = np.asarray([1 if s.success else 0 for s in samples], dtype=np.int32)
        y_lat = np.asarray([s.observed_latency_ms for s in samples], dtype=np.float64)

        if len(set(y_succ.tolist())) < 2:
            self._constant_success_prob = float(np.mean(y_succ))
        else:
            self._constant_success_prob = None
            self._success_clf.fit(x, y_succ)

        self._latency_reg.fit(x, y_lat)
        self._is_fitted = True
        self._train_sample_count = len(samples)
        self._train_prompts = list(set(train_prompts))
        return self

    def predict_for_candidate(
        self, ctx: RoutingContext, rec: ModelRecord
    ) -> tuple[float, float]:
        """Return (estimated_success_prob, estimated_latency_ms) for a candidate model."""
        if not self._is_fitted:
            raise ConfigurationError("LearnedRoutingPolicy must be fitted before routing.")
        hist_q, _ = ctx.registry.effective_task_quality(rec.name, ctx.task.category)
        hist_lat = _model_latency_estimate(ctx.registry, rec)
        vec = np.asarray(
            [
                build_feature_vector(
                    task_category=ctx.task.category,
                    complexity=ctx.complexity,
                    model_record=rec,
                    historical_task_rate=hist_q,
                    historical_latency_ms=hist_lat,
                )
            ],
            dtype=np.float64,
        )
        if self._constant_success_prob is not None:
            succ_prob = self._constant_success_prob
        else:
            succ_prob = float(self._success_clf.predict_proba(vec)[0][1])
        pred_lat = max(1.0, float(self._latency_reg.predict(vec)[0]))
        return succ_prob, pred_lat

    def select(self, ctx: RoutingContext) -> RoutingDecision:
        candidates, rejected = _filter_candidates(ctx)
        preds = {rec.name: self.predict_for_candidate(ctx, rec) for rec in candidates}
        max_lat = max((lat for _, lat in preds.values()), default=1.0) or 1.0

        scores: dict[str, float] = {}
        for name, (succ_p, pred_lat) in preds.items():
            norm_lat = pred_lat / max_lat
            utility = succ_p - self.latency_penalty_weight * norm_lat
            scores[name] = round(utility, 4)

        selected = max(candidates, key=lambda c: (scores[c.name], preds[c.name][0], c.name))
        est_succ, est_lat = preds[selected.name]
        exp_tag = " [EXPERIMENTAL: limited training data]" if self.is_experimental else ""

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
                f"LearnedRoutingPolicy{exp_tag} selected '{selected.name}' "
                f"(est_success={est_succ:.3f}, est_latency={est_lat:.1f}ms, utility={scores[selected.name]:.3f})."
            ),
            estimated_latency_ms=round(est_lat, 2),
            estimated_memory_mb=selected.declared.estimated_memory_mb,
            estimated_vram_mb=selected.declared.estimated_vram_mb,
            scores=scores,
            seed=ctx.seed,
            experimental=self.is_experimental,
        )

    def save_json(self, path: str | Path) -> Path:
        """Persist learned router weights in safe JSON format (no pickle)."""
        if not self._is_fitted:
            raise ConfigurationError("Cannot save an unfitted LearnedRoutingPolicy.")
        payload: dict[str, Any] = {
            "format": "promptroute-learned-router-v1",
            "latency_penalty_weight": self.latency_penalty_weight,
            "min_samples_non_experimental": self.min_samples_non_experimental,
            "train_sample_count": self._train_sample_count,
            "constant_success_prob": self._constant_success_prob,
            "latency_coef": self._latency_reg.coef_.tolist(),
            "latency_intercept": float(self._latency_reg.intercept_),
        }
        if self._constant_success_prob is None:
            payload["success_coef"] = self._success_clf.coef_.tolist()
            payload["success_intercept"] = self._success_clf.intercept_.tolist()
            payload["success_classes"] = self._success_clf.classes_.tolist()
        out = Path(path)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> LearnedRoutingPolicy:
        """Load a JSON-serialized LearnedRoutingPolicy."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("format") != "promptroute-learned-router-v1":
            raise ConfigurationError("Invalid learned router JSON format.")
        obj = cls(
            latency_penalty_weight=float(raw["latency_penalty_weight"]),
            min_samples_non_experimental=int(raw["min_samples_non_experimental"]),
        )
        obj._train_sample_count = int(raw["train_sample_count"])
        obj._constant_success_prob = raw["constant_success_prob"]
        obj._latency_reg.coef_ = np.asarray(raw["latency_coef"], dtype=np.float64)
        obj._latency_reg.intercept_ = float(raw["latency_intercept"])
        if obj._constant_success_prob is None:
            obj._success_clf.coef_ = np.asarray(raw["success_coef"], dtype=np.float64)
            obj._success_clf.intercept_ = np.asarray(raw["success_intercept"], dtype=np.float64)
            obj._success_clf.classes_ = np.asarray(raw["success_classes"], dtype=np.int32)
        obj._is_fitted = True
        return obj
