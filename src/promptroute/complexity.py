"""Multi-feature prompt complexity estimation."""

from __future__ import annotations

import re

from promptroute.types import (
    ComplexityEstimate,
    ComplexityFeatures,
    ComplexityLevel,
    TaskCategory,
)

_MATH_PATTERN = re.compile(
    r"(?:\d+\s*[\+\-\*/\^=]\s*\d+|\\frac|\\sum|\bequation\b|\bsolve\b|\bprobability\b|\bintegral\b|\bderivative\b|\bpercent\b|\bratio\b)",
    re.IGNORECASE,
)
_CODE_PATTERN = re.compile(
    r"(?:```|\bdef\s+\w+|\bclass\s+\w+|\bimport\s+\w+|\bselect\b.+\bfrom\b|\bfunction\b|\breturn\b|\basync\b|\bawait\b|=>|\{\s*\n)",
    re.IGNORECASE | re.DOTALL,
)
_STRUCTURED_PATTERN = re.compile(
    r"(?:\bjson\b|\bschema\b|\byaml\b|\bcsv\b|\btable\b|\bkeys?\s*:|\bfields?\s*:)",
    re.IGNORECASE,
)
_STEP_PATTERN = re.compile(
    r"(?:^\s*(?:\d+[\.\)]|[-*])\s+|\bfirst\b|\bsecond\b|\bthen\b|\bfinally\b|\band\s+also\b|\badditionally\b)",
    re.IGNORECASE | re.MULTILINE,
)
_OUTPUT_LENGTH_PATTERN = re.compile(
    r"\b(\d{2,4})\s+(?:words?|tokens?|sentences?|lines?|paragraphs?)\b",
    re.IGNORECASE,
)

_TASK_DIFFICULTY_PRIOR: dict[TaskCategory, float] = {
    TaskCategory.TEXT_CLASSIFICATION: 0.18,
    TaskCategory.GENERAL_QA: 0.28,
    TaskCategory.TRANSLATION: 0.30,
    TaskCategory.SUMMARIZATION: 0.35,
    TaskCategory.INFORMATION_EXTRACTION: 0.38,
    TaskCategory.CREATIVE_WRITING: 0.42,
    TaskCategory.STRUCTURED_JSON: 0.48,
    TaskCategory.CODE_EXPLANATION: 0.52,
    TaskCategory.CODE_GENERATION: 0.65,
    TaskCategory.MATHEMATICAL_REASONING: 0.70,
    TaskCategory.LOGICAL_REASONING: 0.72,
    TaskCategory.UNKNOWN: 0.45,
}


class PromptComplexityEstimator:
    """Estimate prompt difficulty using structural, linguistic, and task priors.

    Prompt length alone is explicitly bounded in weight so short reasoning or
    math problems are not misclassified as trivial merely due to low token count.
    """

    def extract_features(
        self,
        prompt: str,
        *,
        task_category: TaskCategory = TaskCategory.UNKNOWN,
        max_new_tokens: int = 256,
        historical_failure_rate: float | None = None,
    ) -> ComplexityFeatures:
        char_count = len(prompt)
        word_count = len(prompt.split())
        estimated_tokens = max(1, int(round(max(char_count / 4.0, word_count * 1.3))))

        step_matches = _STEP_PATTERN.findall(prompt)
        sentence_breaks = max(1, len(re.findall(r"[.!?]+(?:\s|$)", prompt)))
        instruction_count = max(1, len(step_matches) if step_matches else sentence_breaks)
        subtask_count = max(1, len(step_matches) if step_matches else 1)

        requested_output_tokens = max_new_tokens
        len_match = _OUTPUT_LENGTH_PATTERN.search(prompt)
        if len_match:
            val = int(len_match.group(1))
            unit = len_match.group(0).lower()
            if "word" in unit:
                requested_output_tokens = int(val * 1.35)
            elif "sentence" in unit:
                requested_output_tokens = val * 25
            elif "paragraph" in unit:
                requested_output_tokens = val * 110
            else:
                requested_output_tokens = val

        # Context length approximates embedded passage text (newlines / quoted blocks)
        lines = [ln for ln in prompt.splitlines() if ln.strip()]
        context_length = len(prompt) if len(lines) >= 3 or char_count > 350 else 0

        math_count = len(_MATH_PATTERN.findall(prompt))
        code_count = len(_CODE_PATTERN.findall(prompt))
        requires_structured = bool(_STRUCTURED_PATTERN.search(prompt))

        return ComplexityFeatures(
            estimated_tokens=estimated_tokens,
            char_count=char_count,
            instruction_count=instruction_count,
            requested_output_tokens=requested_output_tokens,
            context_length=context_length,
            math_expression_count=math_count,
            code_indicator_count=code_count,
            requires_structured_output=requires_structured,
            subtask_count=subtask_count,
            task_category=task_category,
            historical_failure_rate=historical_failure_rate,
        )

    def estimate(
        self,
        prompt: str,
        *,
        task_category: TaskCategory = TaskCategory.UNKNOWN,
        max_new_tokens: int = 256,
        historical_failure_rate: float | None = None,
    ) -> ComplexityEstimate:
        """Compute bounded [0, 1] complexity score and SIMPLE/MODERATE/COMPLEX label."""
        f = self.extract_features(
            prompt,
            task_category=task_category,
            max_new_tokens=max_new_tokens,
            historical_failure_rate=historical_failure_rate,
        )

        # Length contributes at most 0.14 so short hard problems stay moderate/complex
        token_term = min(1.0, f.estimated_tokens / 600.0) * 0.14
        output_term = min(1.0, f.requested_output_tokens / 1024.0) * 0.08
        subtask_term = min(1.0, (f.subtask_count - 1) / 4.0) * 0.16
        math_term = min(1.0, f.math_expression_count / 3.0) * 0.18
        code_term = min(1.0, f.code_indicator_count / 3.0) * 0.16
        structured_term = 0.08 if f.requires_structured_output else 0.0
        task_prior = _TASK_DIFFICULTY_PRIOR.get(task_category, 0.45) * 0.30
        history_term = (f.historical_failure_rate or 0.0) * 0.12

        raw_score = (
            token_term
            + output_term
            + subtask_term
            + math_term
            + code_term
            + structured_term
            + task_prior
            + history_term
        )
        score = round(min(1.0, max(0.0, raw_score)), 4)

        if score < 0.30:
            level = ComplexityLevel.SIMPLE
        elif score < 0.48:
            level = ComplexityLevel.MODERATE
        else:
            level = ComplexityLevel.COMPLEX

        return ComplexityEstimate(score=score, level=level, features=f)
