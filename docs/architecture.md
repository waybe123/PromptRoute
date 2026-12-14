# PromptRoute Architecture

PromptRoute is structured as a modular, provider-independent routing pipeline that decouples **prompt analysis**, **hardware state**, **policy evaluation**, **inference execution**, and **empirical profiling**.

## Request Lifecycle

1. **Security & Limits (`security.py`)**: Validates prompt length (`max_prompt_chars`) and enforces loopback-only endpoints unless `allow_remote_backends=True`.
2. **Task Classification (`classification.py`)**: Stage-1 `RuleBasedTaskClassifier` + optional Stage-2 `SklearnTaskClassifier` (TF-IDF + LogisticRegression / LinearSVC / MultinomialNB, JSON-serialized without pickle).
3. **Complexity Estimation (`complexity.py`)**: Extracts structural signals (token count, instruction/subtask count, math expressions, code indicators, JSON schema cues, task prior) to assign a `[0.0, 1.0]` score and `simple | moderate | complex` tier.
4. **Hardware Awareness (`hardware.py`)**: Reads CPU cores, free RAM, CUDA GPU, and free VRAM (`nvidia-smi` + `psutil`). Filters incompatible candidates and prevents multiple heavy models from occupying VRAM simultaneously via `ModelLifecycleManager`.
5. **Policy Selection (`policies.py`, `learned.py`)**: Scores surviving candidates deterministically and records a `RoutingDecision` with rejected candidates and human-readable selection reasons.
6. **Execution & Cascade (`router.py`, `cascade.py`)**: Executes inference through `InferenceBackend` (`LlamaCppServerBackend`, `OpenAICompatibleBackend`, `OllamaBackend`, `HuggingFaceBackend`, `CallableBackend`, or `MockBackend`). When `cascade=True`, validates output structurally and escalates within `max_escalations`, `max_duration_s`, and `max_token_budget`.
7. **Profiling & Registry (`registry.py`, `profiling.py`)**: User-declared capabilities remain separate from empirically measured latency, TTFT, throughput, RAM/VRAM peaks, and per-task accuracy stored in SQLite/JSON.
