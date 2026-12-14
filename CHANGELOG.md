# Changelog

All notable changes to PromptRoute are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-14

### Added
- Provider-independent `InferenceBackend` interface with `OpenAICompatibleBackend`, `LlamaCppServerBackend`, `OllamaBackend`, `HuggingFaceBackend` (optional), `CallableBackend`, and `MockBackend`.
- `ModelRegistry` separating user-declared capabilities from empirically measured runtime metrics.
- Two-stage `TaskClassificationEngine` (`RuleBasedTaskClassifier` + JSON-serialized `SklearnTaskClassifier` and optional `EmbeddingTaskClassifier`) covering 12 task categories.
- Multi-feature `PromptComplexityEstimator` (`simple`, `moderate`, `complex`).
- Routing policies: `fixed`, `round_robin`, `task_based`, `complexity_based`, `latency_aware`, `resource_aware`, `quality_aware`, `hybrid`, and experimental `learned` policy, plus optimization profiles (`quality_first`, `speed_first`, `balanced`, `low_memory`, `custom`).
- `ModelCascadeExecutor` with configurable escalation order, depth limit, duration budget, token budget, and fallback handling.
- Task-specific `ResponseValidator` suite (JSON syntax/schema, required fields, numeric, multiple-choice, length, regex, custom callables).
- Confidence estimation (`ConfidenceEstimator`) and calibration utilities (Brier score, ECE, reliability diagram bins).
- Hardware-aware selection (`HardwareDetector`) and controlled `ModelLifecycleManager` ensuring single-model VRAM occupancy and tracking switching overhead.
- SQLite/JSON `ModelProfiler` with CPU vs GPU separation and version-based profile invalidation.
- Public Python SDK (`Router`), CLI (`promptroute`), 120-prompt benchmark dataset, retrospective Oracle reference, and real local LLM benchmarks.
