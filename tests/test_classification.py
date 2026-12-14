"""Tests for rule-based, sklearn, and optional embedding task classifiers."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
from benchmarks.dataset import get_split

from promptroute import (
    EmbeddingTaskClassifier,
    HybridTaskClassifier,
    OptionalDependencyError,
    RuleBasedTaskClassifier,
    SklearnTaskClassifier,
    TaskCategory,
)


def test_rule_based_classifier_covers_all_categories() -> None:
    clf = RuleBasedTaskClassifier()
    cases = [
        ("What is the capital of Norway?", TaskCategory.GENERAL_QA),
        ("Summarize the following article in two sentences.", TaskCategory.SUMMARIZATION),
        ("Classify the sentiment as Positive or Negative: 'Great app!'", TaskCategory.TEXT_CLASSIFICATION),
        ("Extract the email address from this message.", TaskCategory.INFORMATION_EXTRACTION),
        ('Return valid JSON with keys "name" and "age".', TaskCategory.STRUCTURED_JSON),
        ("Translate this paragraph from English to Spanish.", TaskCategory.TRANSLATION),
        ("Calculate 15 percent of 320 and solve for x.", TaskCategory.MATHEMATICAL_REASONING),
        ("If all A are B and some B are C, deduce what must be true.", TaskCategory.LOGICAL_REASONING),
        ("Write a Python function def merge(a, b) to merge two sorted lists.", TaskCategory.CODE_GENERATION),
        ("Explain what this code does and its time complexity.", TaskCategory.CODE_EXPLANATION),
        ("Write a short poem about winter stars.", TaskCategory.CREATIVE_WRITING),
        ("zzzz blorb qqq", TaskCategory.UNKNOWN),
    ]
    for prompt, expected in cases:
        res = clf.classify(prompt)
        assert res.category == expected, f"Failed for '{prompt}': got {res.category}"


@pytest.mark.parametrize("algorithm", ["logistic_regression", "linear_svm", "naive_bayes"])
def test_sklearn_classifier_train_eval_and_json_roundtrip(
    tmp_path: Path, algorithm: str
) -> None:
    train_items = get_split("classifier_train") + get_split("router_train")
    test_items = get_split("test")

    clf = SklearnTaskClassifier(algorithm=algorithm)  # type: ignore[arg-type]
    clf.fit([i.prompt for i in train_items], [i.task_category for i in train_items])
    metrics = clf.evaluate([i.prompt for i in test_items], [i.task_category for i in test_items])

    assert metrics["sample_count"] == len(test_items)
    assert metrics["accuracy"] >= 0.65
    assert metrics["macro_f1"] >= 0.60

    if algorithm in {"logistic_regression", "naive_bayes"}:
        saved = clf.save_json(tmp_path / f"{algorithm}.json")
        loaded = SklearnTaskClassifier.load_json(saved)
        for item in test_items[:8]:
            assert loaded.classify(item.prompt).category == clf.classify(item.prompt).category


def test_hybrid_classifier_combines_rules_and_ml() -> None:
    train_items = get_split("classifier_train")
    ml = SklearnTaskClassifier("logistic_regression").fit(
        [i.prompt for i in train_items], [i.task_category for i in train_items]
    )
    hybrid = HybridTaskClassifier(RuleBasedTaskClassifier(), ml)
    res = hybrid.classify("Return valid JSON with keys status and code.")
    assert res.category == TaskCategory.STRUCTURED_JSON
    assert res.confidence > 0.5


def test_embedding_classifier_optional_dependency() -> None:
    emb = EmbeddingTaskClassifier()
    with contextlib.suppress(OptionalDependencyError):
        emb.fit(["hello"], [TaskCategory.GENERAL_QA])
