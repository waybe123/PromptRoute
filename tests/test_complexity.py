"""Tests for PromptComplexityEstimator ensuring length alone does not define difficulty."""

from __future__ import annotations

from promptroute import ComplexityLevel, PromptComplexityEstimator, TaskCategory


def test_complexity_not_determined_by_length_alone() -> None:
    est = PromptComplexityEstimator()

    # Long but simple classification/QA prompt
    long_simple = (
        "Classify the sentiment as Positive or Negative for this short note: "
        + "The product arrived on time and worked as described. " * 25
    )
    res_long_simple = est.estimate(
        long_simple, task_category=TaskCategory.TEXT_CLASSIFICATION, max_new_tokens=16
    )

    # Short but mathematically/structurally demanding prompt
    short_hard = (
        "1. Solve the system 3x + 2y = 19 and x - y = 3.\n"
        "2. Verify both roots.\n"
        "3. Return valid JSON with keys x, y, product."
    )
    res_short_hard = est.estimate(
        short_hard, task_category=TaskCategory.MATHEMATICAL_REASONING, max_new_tokens=256
    )

    assert res_short_hard.score > res_long_simple.score
    assert res_short_hard.level in {ComplexityLevel.MODERATE, ComplexityLevel.COMPLEX}
    assert "does not guarantee" in res_short_hard.disclaimer.lower()


def test_complexity_levels() -> None:
    est = PromptComplexityEstimator()
    simple = est.estimate("Classify as Positive or Negative: 'Great!'", task_category=TaskCategory.TEXT_CLASSIFICATION)
    complex_p = est.estimate(
        "1. Implement a Python class LRUCache with get and put in O(1).\n"
        "2. Compute 2^10 + 3*4.\n"
        "3. Output a JSON schema report.\n```python\nclass Node:\n    pass\n```",
        task_category=TaskCategory.CODE_GENERATION,
        max_new_tokens=512,
        historical_failure_rate=0.6,
    )
    assert simple.level == ComplexityLevel.SIMPLE
    assert complex_p.level == ComplexityLevel.COMPLEX
