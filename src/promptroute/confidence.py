"""Confidence estimation and probability calibration utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from promptroute.exceptions import ConfigurationError
from promptroute.types import (
    BackendResponse,
    ConfidenceEstimate,
    ValidationResult,
    ValidationStatus,
)


def compute_token_entropy(token_logprobs: list[float]) -> float | None:
    """Approximate average per-token surprisal/entropy (-mean(logprob)) from chosen token logprobs."""
    if not token_logprobs:
        return None
    # Bound extreme negative logprobs for numerical stability
    clamped = [max(-20.0, min(0.0, float(lp))) for lp in token_logprobs]
    return float(-np.mean(clamped))


def response_consistency_score(responses: list[str]) -> float | None:
    """Compute normalized pairwise token overlap consistency across multiple sampled responses."""
    cleaned = [r.strip().lower() for r in responses if r.strip()]
    if len(cleaned) < 2:
        return None
    token_sets = [set(r.split()) for r in cleaned]
    sims: list[float] = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            union = len(token_sets[i] | token_sets[j])
            inter = len(token_sets[i] & token_sets[j])
            sims.append(inter / union if union > 0 else 1.0)
    return float(np.mean(sims)) if sims else 1.0


def brier_score(probs: list[float], outcomes: list[int | bool]) -> float:
    """Compute Brier score (mean squared error between predicted probs and binary outcomes)."""
    if len(probs) != len(outcomes) or not probs:
        raise ConfigurationError("probs and outcomes must be non-empty and equal length.")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray([1.0 if bool(o) else 0.0 for o in outcomes], dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def reliability_diagram_data(
    probs: list[float], outcomes: list[int | bool], n_bins: int = 10
) -> list[dict[str, Any]]:
    """Compute reliability diagram bin statistics (accuracy vs mean confidence per bin)."""
    if len(probs) != len(outcomes) or not probs:
        raise ConfigurationError("probs and outcomes must be non-empty and equal length.")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray([1.0 if bool(o) else 0.0 for o in outcomes], dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (p >= lo) & (p <= hi) if idx == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append(
                {
                    "bin_lower": round(lo, 4),
                    "bin_upper": round(hi, 4),
                    "count": 0,
                    "avg_confidence": None,
                    "empirical_accuracy": None,
                }
            )
        else:
            bins.append(
                {
                    "bin_lower": round(lo, 4),
                    "bin_upper": round(hi, 4),
                    "count": count,
                    "avg_confidence": round(float(np.mean(p[mask])), 4),
                    "empirical_accuracy": round(float(np.mean(y[mask])), 4),
                }
            )
    return bins


def expected_calibration_error(
    probs: list[float], outcomes: list[int | bool], n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    bins = reliability_diagram_data(probs, outcomes, n_bins=n_bins)
    total = len(probs)
    ece = 0.0
    for b in bins:
        if b["count"] > 0 and b["avg_confidence"] is not None and b["empirical_accuracy"] is not None:
            ece += (b["count"] / total) * abs(b["empirical_accuracy"] - b["avg_confidence"])
    return float(ece)


class ConfidenceCalibrator:
    """Platt-scaling confidence calibrator fitted on held-out validation correctness labels."""

    def __init__(self) -> None:
        self._model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, raw_scores: list[float], is_correct: list[int | bool]) -> ConfidenceCalibrator:
        if len(raw_scores) != len(is_correct) or len(raw_scores) < 10:
            raise ConfigurationError("Need at least 10 labeled samples to fit calibrator.")
        y = np.asarray([1 if bool(v) else 0 for v in is_correct], dtype=np.int32)
        if len(set(y.tolist())) < 2:
            raise ConfigurationError("Calibration data must contain both positive and negative outcomes.")
        x = np.asarray(raw_scores, dtype=np.float64).reshape(-1, 1)
        self._model.fit(x, y)
        self._is_fitted = True
        return self

    def calibrate(self, raw_score: float) -> float:
        if not self._is_fitted:
            raise ConfigurationError("ConfidenceCalibrator is not fitted.")
        prob = float(self._model.predict_proba(np.array([[raw_score]], dtype=np.float64))[0][1])
        return round(min(1.0, max(0.0, prob)), 4)


class ConfidenceEstimator:
    """Estimate response confidence from logprobs, entropy, validation, history, and consistency.

    Uncalibrated scores are explicitly marked ``is_calibrated=False`` and
    ``label="heuristic_score"``.
    """

    def __init__(self, calibrator: ConfidenceCalibrator | None = None) -> None:
        self.calibrator = calibrator

    def estimate(
        self,
        response: BackendResponse,
        *,
        validation: ValidationResult | None = None,
        historical_task_rate: float | None = None,
        alternate_responses: list[str] | None = None,
    ) -> ConfidenceEstimate:
        signals: list[str] = []
        weighted_parts: list[tuple[float, float]] = []

        mean_lp: float | None = None
        entropy: float | None = None
        if response.token_logprobs:
            mean_lp = float(np.mean(response.token_logprobs))
            entropy = compute_token_entropy(response.token_logprobs)
            # Map mean logprob [-4.0, 0.0] -> probability-like [0.02, 1.0]
            lp_prob = min(1.0, max(0.0, math.exp(max(-4.0, mean_lp))))
            weighted_parts.append((lp_prob, 0.40))
            signals.append("token_logprobs")

        val_bonus = 0.0
        if validation is not None:
            signals.append(f"validator:{validation.status.value}")
            if validation.status == ValidationStatus.PASSED:
                val_score = 0.88 if validation.semantic_verified else 0.70
                val_bonus = 0.15
                weighted_parts.append((val_score, 0.30))
            elif validation.status == ValidationStatus.FAILED:
                val_bonus = -0.35
                weighted_parts.append((0.12, 0.45))
            else:
                weighted_parts.append((0.50, 0.15))

        if historical_task_rate is not None:
            signals.append("historical_task_rate")
            weighted_parts.append((float(historical_task_rate), 0.25))

        consistency: float | None = None
        if alternate_responses:
            consistency = response_consistency_score([response.text, *alternate_responses])
            if consistency is not None:
                signals.append("response_consistency")
                weighted_parts.append((consistency, 0.20))

        if not weighted_parts:
            # Conservative fallback heuristic when no logprobs/validator/history exist
            non_empty = 0.55 if response.text.strip() else 0.05
            raw_score = non_empty
            signals.append("non_empty_heuristic")
        else:
            total_w = sum(w for _, w in weighted_parts)
            raw_score = sum(v * w for v, w in weighted_parts) / total_w

        raw_score = round(min(1.0, max(0.0, raw_score)), 4)

        is_calibrated = bool(self.calibrator and self.calibrator.is_fitted)
        final_score = self.calibrator.calibrate(raw_score) if is_calibrated and self.calibrator else raw_score

        return ConfidenceEstimate(
            score=final_score,
            is_calibrated=is_calibrated,
            label="calibrated_probability" if is_calibrated else "heuristic_score",
            mean_token_logprob=round(mean_lp, 4) if mean_lp is not None else None,
            output_entropy=round(entropy, 4) if entropy is not None else None,
            validator_bonus=val_bonus,
            historical_task_rate=round(historical_task_rate, 4) if historical_task_rate is not None else None,
            consistency_score=round(consistency, 4) if consistency is not None else None,
            signals_used=signals,
        )
