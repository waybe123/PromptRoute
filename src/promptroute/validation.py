"""Task-specific response validators with strict separation of syntax vs semantic truth."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from promptroute.types import ValidationResult, ValidationStatus


def extract_json_candidate(text: str) -> str:
    """Extract JSON payload from plain text or fenced markdown code blocks."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    # Fallback: locate outermost {...} or [...]
    obj_start = stripped.find("{")
    obj_end = stripped.rfind("}")
    arr_start = stripped.find("[")
    arr_end = stripped.rfind("]")
    if obj_start != -1 and obj_end > obj_start and (arr_start == -1 or obj_start < arr_start):
        return stripped[obj_start : obj_end + 1]
    if arr_start != -1 and arr_end > arr_start:
        return stripped[arr_start : arr_end + 1]
    return stripped


class ResponseValidator(ABC):
    """Abstract base class for response validators."""

    name: str = "base_validator"

    @abstractmethod
    def validate(self, text: str) -> ValidationResult:
        """Validate a generated response string."""


class JsonSyntaxValidator(ResponseValidator):
    """Validate that response contains syntactically valid JSON.

    Note: Valid JSON syntax does NOT imply semantic correctness.
    """

    name = "json_syntax"

    def validate(self, text: str) -> ValidationResult:
        candidate = extract_json_candidate(text)
        try:
            parsed = json.loads(candidate)
            return ValidationResult(
                status=ValidationStatus.PASSED,
                validator_name=self.name,
                reason="Valid JSON syntax (semantic correctness not verified).",
                details={"parsed_type": type(parsed).__name__},
                semantic_verified=False,
            )
        except json.JSONDecodeError as exc:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Invalid JSON syntax: {exc.msg}",
                semantic_verified=False,
            )


class JsonSchemaValidator(ResponseValidator):
    """Lightweight pure-Python JSON Schema subset validator."""

    name = "json_schema"

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema

    def _check_type(self, value: Any, expected: str) -> bool:
        mapping: dict[str, tuple[type[Any], ...]] = {
            "object": (dict,),
            "array": (list,),
            "string": (str,),
            "integer": (int,),
            "number": (int, float),
            "boolean": (bool,),
            "null": (type(None),),
        }
        if expected == "integer" and isinstance(value, bool):
            return False
        if expected == "number" and isinstance(value, bool):
            return False
        types = mapping.get(expected)
        return isinstance(value, types) if types else True

    def _validate_node(self, value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
        errors: list[str] = []
        expected_type = schema.get("type")
        if expected_type and not self._check_type(value, expected_type):
            errors.append(f"{path}: expected type '{expected_type}', got {type(value).__name__}")
            return errors

        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                errors.append(f"{path}: string length < minLength {schema['minLength']}")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                errors.append(f"{path}: string length > maxLength {schema['maxLength']}")

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                errors.append(f"{path}: value {value} < minimum {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                errors.append(f"{path}: value {value} > maximum {schema['maximum']}")

        if isinstance(value, dict):
            for req in schema.get("required", []):
                if req not in value:
                    errors.append(f"{path}: missing required key '{req}'")
            props = schema.get("properties", {})
            for key, sub_schema in props.items():
                if key in value and isinstance(sub_schema, dict):
                    errors.extend(self._validate_node(value[key], sub_schema, f"{path}.{key}"))

        if isinstance(value, list) and isinstance(schema.get("items"), dict):
            for idx, item in enumerate(value):
                errors.extend(self._validate_node(item, schema["items"], f"{path}[{idx}]"))
        return errors

    def validate(self, text: str) -> ValidationResult:
        candidate = extract_json_candidate(text)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Invalid JSON syntax: {exc.msg}",
                semantic_verified=False,
            )
        errors = self._validate_node(parsed, self.schema)
        if errors:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason="; ".join(errors[:5]),
                details={"errors": errors},
                semantic_verified=False,
            )
        return ValidationResult(
            status=ValidationStatus.PASSED,
            validator_name=self.name,
            reason="JSON matches schema structure (semantic accuracy not guaranteed).",
            details={"parsed": parsed},
            semantic_verified=False,
        )


class RequiredFieldValidator(ResponseValidator):
    """Validate that JSON output is an object containing all required keys."""

    name = "required_fields"

    def __init__(self, required_fields: list[str]) -> None:
        self.required_fields = list(required_fields)

    def validate(self, text: str) -> ValidationResult:
        candidate = extract_json_candidate(text)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Invalid JSON: {exc.msg}",
            )
        if not isinstance(parsed, dict):
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason="Expected top-level JSON object.",
            )
        missing = [k for k in self.required_fields if k not in parsed or parsed[k] in (None, "")]
        if missing:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Missing or empty required fields: {missing}",
                details={"missing": missing},
            )
        return ValidationResult(
            status=ValidationStatus.PASSED,
            validator_name=self.name,
            reason="All required fields present.",
            details={"fields": self.required_fields},
        )


def extract_numeric_answer(text: str) -> float | None:
    """Extract the final numeric value from a math/QA response."""
    # Prefer explicit "Answer: X" or "\boxed{X}" patterns first
    boxed = re.findall(r"\\boxed\{([\-+]?\d[\d,]*(?:\.\d+)?)\}", text)
    if boxed:
        return float(boxed[-1].replace(",", ""))
    ans_line = re.findall(
        r"(?:final\s+answer|answer|result|total)\s*(?:is|=|:)\s*\$?([\-+]?\d[\d,]*(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if ans_line:
        return float(ans_line[-1].replace(",", ""))
    nums = re.findall(r"[\-+]?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


class NumericAnswerValidator(ResponseValidator):
    """Evaluation-only validator comparing extracted numeric output to ground truth."""

    name = "numeric_answer"

    def __init__(self, expected: float, tolerance: float = 1e-3) -> None:
        self.expected = float(expected)
        self.tolerance = tolerance

    def validate(self, text: str) -> ValidationResult:
        extracted = extract_numeric_answer(text)
        if extracted is None:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason="No numeric answer found in response.",
                semantic_verified=True,
            )
        passed = abs(extracted - self.expected) <= self.tolerance
        return ValidationResult(
            status=ValidationStatus.PASSED if passed else ValidationStatus.FAILED,
            validator_name=self.name,
            reason=f"Extracted {extracted} vs expected {self.expected}",
            details={"extracted": extracted, "expected": self.expected},
            semantic_verified=True,
        )


class MultipleChoiceValidator(ResponseValidator):
    """Validate multiple-choice label extraction (optionally against expected label in eval)."""

    name = "multiple_choice"

    def __init__(self, choices: list[str], expected: str | None = None) -> None:
        self.choices = [c.strip().lower() for c in choices]
        self.expected = expected.strip().lower() if expected is not None else None

    def validate(self, text: str) -> ValidationResult:
        lower = text.strip().lower()
        found: str | None = None
        for c in self.choices:
            if re.search(rf"\b{re.escape(c)}\b", lower):
                found = c
                break
        if found is None:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Response did not match allowed choices {self.choices}.",
            )
        if self.expected is None:
            return ValidationResult(
                status=ValidationStatus.PASSED,
                validator_name=self.name,
                reason=f"Matched valid choice '{found}' (ground truth not provided).",
                details={"matched": found},
                semantic_verified=False,
            )
        ok = found == self.expected
        return ValidationResult(
            status=ValidationStatus.PASSED if ok else ValidationStatus.FAILED,
            validator_name=self.name,
            reason=f"Matched '{found}' vs expected '{self.expected}'.",
            details={"matched": found, "expected": self.expected},
            semantic_verified=True,
        )


class LengthValidator(ResponseValidator):
    """Validate response length in characters or words."""

    name = "length"

    def __init__(
        self,
        *,
        min_chars: int = 1,
        max_chars: int | None = None,
        min_words: int = 1,
        max_words: int | None = None,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_words = min_words
        self.max_words = max_words

    def validate(self, text: str) -> ValidationResult:
        stripped = text.strip()
        chars = len(stripped)
        words = len(stripped.split())
        if chars < self.min_chars or words < self.min_words:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Response too short ({words} words, {chars} chars).",
            )
        if self.max_chars is not None and chars > self.max_chars:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Response exceeds max_chars ({chars} > {self.max_chars}).",
            )
        if self.max_words is not None and words > self.max_words:
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason=f"Response exceeds max_words ({words} > {self.max_words}).",
            )
        return ValidationResult(
            status=ValidationStatus.PASSED,
            validator_name=self.name,
            reason="Length constraints satisfied.",
            details={"chars": chars, "words": words},
        )


class RegexFormatValidator(ResponseValidator):
    """Validate response matches a required regular expression."""

    name = "regex_format"

    def __init__(self, pattern: str, flags: int = re.IGNORECASE | re.DOTALL) -> None:
        self.pattern_str = pattern
        self._regex = re.compile(pattern, flags)

    def validate(self, text: str) -> ValidationResult:
        if self._regex.search(text):
            return ValidationResult(
                status=ValidationStatus.PASSED,
                validator_name=self.name,
                reason=f"Matched required pattern '{self.pattern_str}'.",
            )
        return ValidationResult(
            status=ValidationStatus.FAILED,
            validator_name=self.name,
            reason=f"Did not match required pattern '{self.pattern_str}'.",
        )


class CustomCallableValidator(ResponseValidator):
    """Wrap a user-provided Python callable as a ResponseValidator."""

    name = "custom_callable"

    def __init__(self, fn: Callable[[str], bool | ValidationResult], name: str = "custom") -> None:
        self._fn = fn
        self.name = name

    def validate(self, text: str) -> ValidationResult:
        res = self._fn(text)
        if isinstance(res, ValidationResult):
            return res
        return ValidationResult(
            status=ValidationStatus.PASSED if bool(res) else ValidationStatus.FAILED,
            validator_name=self.name,
            reason="Custom validator passed." if res else "Custom validator failed.",
        )


class UnverifiedFreeTextValidator(ResponseValidator):
    """Explicitly marks open-ended free-text outputs as unverified when non-empty."""

    name = "unverified_free_text"

    def validate(self, text: str) -> ValidationResult:
        if not text.strip():
            return ValidationResult(
                status=ValidationStatus.FAILED,
                validator_name=self.name,
                reason="Empty response.",
            )
        return ValidationResult(
            status=ValidationStatus.UNVERIFIED,
            validator_name=self.name,
            reason="Free-text semantic accuracy cannot be automatically verified without ground truth.",
            semantic_verified=False,
        )


class CompositeValidator(ResponseValidator):
    """Run multiple validators in sequence and require all non-unverified checks to pass."""

    name = "composite"

    def __init__(self, validators: list[ResponseValidator]) -> None:
        self.validators = validators

    def validate(self, text: str) -> ValidationResult:
        if not self.validators:
            return UnverifiedFreeTextValidator().validate(text)
        any_unverified = False
        reasons: list[str] = []
        for val in self.validators:
            res = val.validate(text)
            if res.status == ValidationStatus.FAILED:
                return res
            if res.status == ValidationStatus.UNVERIFIED:
                any_unverified = True
            reasons.append(f"{val.name}:{res.status.value}")
        return ValidationResult(
            status=ValidationStatus.UNVERIFIED if any_unverified else ValidationStatus.PASSED,
            validator_name=self.name,
            reason="; ".join(reasons),
        )
