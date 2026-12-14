"""Tests for confidence estimation and probability calibration metrics."""

from __future__ import annotations

from promptroute import (
    BackendResponse,
    ConfidenceCalibrator,
    ConfidenceEstimator,
    ValidationResult,
    ValidationStatus,
    brier_score,
    expected_calibration_error,
    reliability_diagram_data,
)


def test_uncalibrated_confidence_is_marked_heuristic() -> None:
    est = ConfidenceEstimator()
    resp = BackendResponse(
        text="Paris",
        model_name="m1",
        token_logprobs=[-0.05, -0.08, -0.04],
    )
    val = ValidationResult(
        status=ValidationStatus.PASSED,
        validator_name="exact",
        semantic_verified=True,
    )
    conf = est.estimate(
        resp,
        validation=val,
        historical_task_rate=0.9,
        alternate_responses=["Paris", "Paris"],
    )
    assert conf.is_calibrated is False
    assert conf.label == "heuristic_score"
    assert conf.score > 0.75
    assert conf.output_entropy is not None
    assert conf.consistency_score == 1.0


def test_calibration_metrics_and_platt_calibrator() -> None:
    raw_scores = [0.1, 0.2, 0.25, 0.3, 0.4, 0.65, 0.7, 0.8, 0.85, 0.92, 0.95, 0.98]
    outcomes = [0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1]

    bs = brier_score(raw_scores, outcomes)
    ece = expected_calibration_error(raw_scores, outcomes, n_bins=5)
    bins = reliability_diagram_data(raw_scores, outcomes, n_bins=5)

    assert 0.0 <= bs <= 1.0
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 5

    cal = ConfidenceCalibrator().fit(raw_scores, outcomes)
    assert cal.is_fitted is True
    p_low = cal.calibrate(0.15)
    p_high = cal.calibrate(0.95)
    assert p_high > p_low

    est = ConfidenceEstimator(calibrator=cal)
    resp = BackendResponse(text="Paris", model_name="m1", token_logprobs=[-0.02, -0.03])
    c = est.estimate(resp)
    assert c.is_calibrated is True
    assert c.label == "calibrated_probability"
