# Confidence Estimation and Calibration

## Token Log Probabilities vs. Semantic Correctness

A common pitfall in LLM routing is treating high token log probability (`mean_token_logprob`) or low token entropy as proof that an answer is factually or logically correct.

- **Token log probability** measures *lexical/distributional likelihood* under the model's own weights—how predictable the generated token sequence is given the prefix.
- **Semantic correctness** measures whether the claim, calculation, or extracted value matches ground truth in the real world.
- Small models frequently produce fluent, high-probability hallucinations (e.g., confident arithmetic mistakes or plausible-looking wrong facts).

Therefore, PromptRoute:
1. Combines multiple signals (`token_logprobs`, `output_entropy`, `validator_results`, `historical_task_rate`, and `response_consistency`) rather than relying on model self-reported confidence.
2. Labels any uncalibrated combination as `is_calibrated=False` and `label="heuristic_score"`.
3. Provides `ConfidenceCalibrator` (Platt scaling), `brier_score()`, `expected_calibration_error()`, and `reliability_diagram_data()` so empirical calibration can be fitted and audited on a separate validation split before claiming calibrated probabilities.
