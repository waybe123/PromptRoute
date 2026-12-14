"""Tests for task-specific response validators."""

from __future__ import annotations

from promptroute import (
    CompositeValidator,
    CustomCallableValidator,
    JsonSchemaValidator,
    JsonSyntaxValidator,
    LengthValidator,
    MultipleChoiceValidator,
    NumericAnswerValidator,
    RegexFormatValidator,
    RequiredFieldValidator,
    UnverifiedFreeTextValidator,
    ValidationStatus,
)


def test_json_validators_do_not_claim_semantic_correctness() -> None:
    v_syn = JsonSyntaxValidator()
    ok = v_syn.validate('```json\n{"city": "Atlantis"}\n```')
    assert ok.status == ValidationStatus.PASSED
    assert ok.semantic_verified is False

    bad = v_syn.validate("{not json}")
    assert bad.status == ValidationStatus.FAILED

    v_schema = JsonSchemaValidator(
        {
            "type": "object",
            "required": ["name", "age"],
            "properties": {
                "name": {"type": "string", "minLength": 2},
                "age": {"type": "integer", "minimum": 0},
            },
        }
    )
    assert v_schema.validate('{"name": "Ada", "age": 36}').status == ValidationStatus.PASSED
    assert v_schema.validate('{"name": "Ada", "age": "36"}').status == ValidationStatus.FAILED
    assert v_schema.validate('{"name": "A", "age": 36}').status == ValidationStatus.FAILED

    v_req = RequiredFieldValidator(["a", "b"])
    assert v_req.validate('{"a": 1, "b": 2}').status == ValidationStatus.PASSED
    assert v_req.validate('{"a": 1, "b": ""}').status == ValidationStatus.FAILED


def test_numeric_mcq_length_regex_custom_and_unverified() -> None:
    assert NumericAnswerValidator(42.0).validate("Therefore Answer: 42").status == ValidationStatus.PASSED
    assert NumericAnswerValidator(42.0).validate("Answer: 41").status == ValidationStatus.FAILED

    mcq = MultipleChoiceValidator(["Positive", "Negative"], expected="Positive")
    assert mcq.validate("The sentiment is Positive.").status == ValidationStatus.PASSED
    assert mcq.validate("The sentiment is Negative.").status == ValidationStatus.FAILED

    lv = LengthValidator(min_words=2, max_words=5)
    assert lv.validate("one two three").status == ValidationStatus.PASSED
    assert lv.validate("one").status == ValidationStatus.FAILED

    rv = RegexFormatValidator(r"def\s+foo\(")
    assert rv.validate("def foo(x): return x").status == ValidationStatus.PASSED
    assert rv.validate("bar").status == ValidationStatus.FAILED

    cv = CustomCallableValidator(lambda t: "ok" in t.lower())
    assert cv.validate("All ok").status == ValidationStatus.PASSED

    uv = UnverifiedFreeTextValidator().validate("A creative essay about clouds.")
    assert uv.status == ValidationStatus.UNVERIFIED
    assert uv.semantic_verified is False

    comp = CompositeValidator([lv, rv])
    assert comp.validate("def foo(x): return x").status == ValidationStatus.PASSED
