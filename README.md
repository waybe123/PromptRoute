<p align="center">
  <img src="docs/assets/logo.svg" alt="PromptRoute Logo" width="600">
</p>

# PromptRoute

**An adaptive, hardware-aware LLM routing SDK featuring task-aware model selection, resource-aware inference, model cascading, and reproducible quality–latency benchmarks.**

PromptRoute is a lightweight, provider-independent Python SDK that routes inference requests across differently sized Large Language Models based on task category, structural prompt complexity, hardware availability (RAM/VRAM/CUDA), empirical profiling history, and configurable quality–latency trade-offs.

---

## Architecture

```mermaid
flowchart LR
    P["Incoming Prompt"] --> S["Security & Limits<br/>(size, localhost policy)"]
    S --> C["Task Classifier<br/>(Rule-Based + Sklearn TF-IDF)"]
    S --> X["Complexity Estimator<br/>(structural, math, code, subtasks)"]
    H["Hardware Detector<br/>(CPU, RAM, GPU, VRAM, CUDA)"] --> R["Routing Policy Engine"]
    C --> R
    X --> R
    Reg["Model Registry<br/>(Declared vs. Measured Metrics)"] --> R
    R -->|"Single Pass"| LM["Lifecycle Manager<br/>(Single-GPU VRAM Isolation)"]
    R -->|"cascade=True"| Cas["Cascade Executor<br/>(Budget, Depth, Timeout)"]
    Cas --> Val["Response Validator<br/>(JSON Schema, Numeric, Format)"]
    Val -->|"Fail & Budget Left"| Cas
    LM --> B["Inference Backends<br/>(llama.cpp, OpenAI-compat, Ollama, HF, Callable, Mock)"]
    B --> Conf["Confidence & Calibration<br/>(Logprobs, Entropy, Platt/Brier/ECE)"]
    B --> Prof["SQLite/JSON Profiler<br/>(CPU vs GPU, Version Fingerprint)"]
```

---

## Key Features

- **Provider-Independent Backend Interface**: Supports `LlamaCppServerBackend` (external or managed local `llama-server` subprocess), `OpenAICompatibleBackend`, `OllamaBackend`, `HuggingFaceBackend` (optional), `CallableBackend`, and `MockBackend` (testing/simulation only).
- **Model Registry**: Separates user-declared model capabilities from empirically measured runtime metrics (`latency`, `TTFT`, `tokens/sec`, `peak RAM/VRAM`, `per-task accuracy`).
- **Two-Stage Task Classification**: Fast deterministic `RuleBasedTaskClassifier` combined with JSON-serialized `SklearnTaskClassifier` (`logistic_regression`, `linear_svm`, `naive_bayes`) and optional `EmbeddingTaskClassifier` across 12 task categories.
- **Multi-Feature Complexity Estimation**: Estimates `simple`, `moderate`, or `complex` difficulty using token count, instruction/subtask count, math/code density, structured output requirements, and task priors—without equating prompt length alone to difficulty.
- **8 Routing Policies + 5 Optimization Profiles**: `fixed`, `round_robin`, `task_based`, `complexity_based`, `latency_aware`, `resource_aware`, `quality_aware`, `hybrid` (`quality_first`, `speed_first`, `balanced`, `low_memory`, `custom`), plus experimental `learned` routing and custom user policies.
- **Model Cascading & Validation**: Small-to-large escalation governed by `max_escalations`, `max_duration_s`, `max_token_budget`, fallback handling, and structural/format validators (`JsonSyntaxValidator`, `JsonSchemaValidator`, `RequiredFieldValidator`, `LengthValidator`, `RegexFormatValidator`, `NumericAnswerValidator`, `MultipleChoiceValidator`, `CustomCallableValidator`).
- **Hardware-Aware Lifecycle Management**: Detects CPU, RAM, GPU, VRAM, and CUDA availability (`psutil` + `nvidia-smi`), falls back to CPU when VRAM is insufficient, enforces single-model GPU occupancy, and includes actual model-switching time in latency measurements.
- **Privacy & Security by Design**: Zero telemetry, localhost-only HTTP backends by default, prompt logging disabled by default, safe JSON/TOML config loading (no `eval`, `exec`, or `pickle`), and no automatic execution of generated code.

---

## Installation

### Core SDK (minimal dependencies, Python 3.10–3.12)

```bash
pip install git+https://github.com/waybe123/PromptRoute.git@v1.0.0
```

Or from a local clone or wheel:

```bash
pip install .
```

### Optional Dependency Groups

Heavy inference and visualization libraries are kept optional so the core routing engine stays lightweight:

```bash
pip install "promptroute[llamacpp]"      # llama-cpp-python
pip install "promptroute[transformers]"  # Hugging Face Transformers + PyTorch
pip install "promptroute[embeddings]"    # sentence-transformers classifier
pip install "promptroute[plots]"         # matplotlib chart generation
pip install "promptroute[dev]"           # pytest, pytest-cov, ruff, build
```

---

## Quick Start (Python SDK)

```python
from promptroute import MockBackend, ModelConfig, Router

with Router(policy="balanced") as router:
    router.register_model(
        ModelConfig(
            name="small-model",
            backend=MockBackend("small-model", simulated_latency_ms=15.0),
            parameters_b=1.5,
            estimated_memory_mb=1300.0,
            quality_prior=0.68,
            expected_latency_ms=250.0,
        )
    )
    router.register_model(
        ModelConfig(
            name="medium-model",
            backend=MockBackend("medium-model", simulated_latency_ms=45.0),
            parameters_b=3.0,
            estimated_memory_mb=2400.0,
            quality_prior=0.88,
            expected_latency_ms=520.0,
        )
    )

    result = router.generate(
        prompt="Summarize the following text.",
        max_new_tokens=100,
    )

    print(result.text)
    print(result.selected_model)
    print(result.routing_reason)
    print(result.latency_ms)
```

See [examples/basic_routing.py](examples/basic_routing.py), [examples/cascade_and_validation.py](examples/cascade_and_validation.py), and [examples/local_llamacpp_benchmark.py](examples/local_llamacpp_benchmark.py) for complete runnable scripts.

---

## CLI Usage

PromptRoute installs the `promptroute` console command and loads model configs strictly from `.json` or `.toml` files (see [examples/models_example.toml](examples/models_example.toml)):

```bash
promptroute --version
promptroute models --config examples/models_example.toml
promptroute classify "Return valid JSON with keys status and code."
promptroute inspect "Solve 3x + 7 = 28" --policy balanced --config examples/models_example.toml
promptroute generate "What is the capital of Canada?" --policy speed_first --config examples/models_example.toml
promptroute profile --config examples/models_example.toml --output profiles.json
promptroute benchmark --policy hybrid --config examples/models_example.toml
promptroute compare --policies round_robin,task_based,complexity_based,hybrid --config examples/models_example.toml
```

---

## Backend Compatibility

| Backend | Class | Verification Status on Test Hardware | Notes |
|---|---|---|---|
| llama.cpp server | `LlamaCppServerBackend` | **Verified live** (CPU & CUDA) | Managed subprocess load/unload + streaming TTFT |
| OpenAI-compatible HTTP | `OpenAICompatibleBackend` | Unit-tested via `httpx.MockTransport` | Localhost enforced unless `allow_remote=True` |
| Ollama HTTP | `OllamaBackend` | Interface implemented, not live-tested here | Localhost `127.0.0.1:11434` default |
| Hugging Face Transformers | `HuggingFaceBackend` | Optional dependency test only | Lazy-imports `transformers` and `torch` |
| Python Callable | `CallableBackend` | Unit-tested (sync & async) | Wraps arbitrary Python callables |
| Mock Backend | `MockBackend` | Unit-tested | Deterministic testing/simulation only |

---

## Real Local LLM Benchmark Results

All benchmarks below were executed live on local hardware with zero fabricated data:
- **Hardware**: Intel Core i7-12700H (14C / 20T), 15.7 GiB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB VRAM)
- **Models**: `Qwen2.5-1.5B-Instruct` (`Q4_K_M`, 1.5B) and `Qwen2.5-3B-Instruct` (`Q4_K_M`, 3B) via `llama-server` (`llama.cpp`)
- **Dataset**: 120 original prompts across 8 task categories (`classifier_train=32`, `router_train=24`, `validation=16`, held-out `test=48`), verified clean of train/test n-gram leakage.

### Task Classification (Held-Out Test Split, n = 48)

| Classifier | Accuracy | Macro F1 |
|---|---|---|
| `RuleBasedTaskClassifier` | 68.75% | 0.6068 |
| `SklearnTaskClassifier` (`logistic_regression`) | 89.58% | 0.8755 |
| `SklearnTaskClassifier` (`linear_svm`) | 89.58% | **0.8948** |
| `SklearnTaskClassifier` (`naive_bayes`) | **91.67%** | 0.8917 |
| `HybridTaskClassifier` (Rule + LogReg) | 89.58% | 0.8294 |

### Model Profiling (CPU vs. CUDA GPU)

| Model Config | Device | Load Time (ms) | Mean TTFT (ms) | Mean Latency (ms) | Throughput (tok/s) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `qwen2.5-1.5b-cpu` | CPU | 1800.98 | 551.72 | 837.07 | 33.18 | — |
| `qwen2.5-1.5b-cuda` | CUDA | 1791.58 | 300.34 | 348.00 | 128.20 | 1935.0 |
| `qwen2.5-3b-cuda` | CUDA | 2979.27 | 344.91 | 614.76 | 83.26 | 2867.0 |

### Routing Strategy Comparison (Held-Out Test Split, n = 48)

| Strategy | Overall Acc. | Macro Acc. | JSON Valid | Mean Latency (ms) | P50 (ms) | P95 (ms) | Switch Overhead (ms) | Model Picks (1.5B / 3B) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `always_small_1.5b` | 79.17% | 79.63% | 100% | 721.61 | 487.22 | 1464.18 | 1990.94 | 48 / 0 |
| `always_large_3b` | 81.25% | 79.63% | 100% | 1130.87 | 774.44 | 2393.83 | 2647.73 | 0 / 48 |
| `round_robin` | 79.17% | 77.78% | 100% | 3153.33 | 3086.86 | 4762.01 | 110852.45 | 24 / 24 |
| `task_based` | 77.08% | 77.78% | 100% | 1271.56 | 893.59 | 3343.82 | 25100.23 | 33 / 15 |
| `complexity_based` | 79.17% | 79.63% | 100% | **708.83** | 461.25 | 1445.22 | 1795.09 | 48 / 0 |
| `hybrid_balanced` | 79.17% | 79.63% | 100% | 818.97 | 485.95 | 1977.81 | 6642.20 | 47 / 1 |
| `learned_experimental` | 79.17% | 79.63% | 100% | 813.84 | 469.06 | 1965.53 | 6555.95 | 47 / 1 |
| `model_cascade` | 79.17% | 79.63% | 100% | 816.85 | 467.60 | 1912.24 | 6517.66 | 47 / 1 |
| `retrospective_oracle` *(theoretical)* | *87.50%* | *87.04%* | *100%* | *754.52* | *488.36* | *1485.00* | *1990.94* | *39 / 9* |

<p align="center">
  <img src="docs/assets/pareto_tradeoff.png" alt="Quality-Latency Pareto Trade-off" width="760">
</p>

<p align="center">
  <img src="docs/assets/per_task_accuracy.png" alt="Per-Task Accuracy Comparison" width="760">
</p>

<p align="center">
  <img src="docs/assets/latency_overhead.png" alt="Latency vs Model Switching Overhead" width="760">
</p>

---

## Documentation & Policies

- [Architecture Overview](docs/architecture.md)
- [Routing Policies & Optimization Profiles](docs/routing_policies.md)
- [Confidence Estimation & Calibration](docs/confidence_and_calibration.md)
- [Security Policy](SECURITY.md)

---

## Known Limitations

- **VRAM Model-Switching Overhead**: On a single-GPU 6 GB VRAM device where two models cannot safely remain resident simultaneously, alternating models per request (as in `round_robin`) adds ~2.3 seconds of unload/reload latency per switch (`110.85 s` total across 48 requests). Batching or affinity-aware scheduling is recommended when switching between large local models.
- **Structural vs. Semantic Cascade Validation**: In production without ground truth, `JsonSyntaxValidator` and `JsonSchemaValidator` verify structural formatting rather than factual or arithmetic correctness. Because `Qwen2.5-1.5B` achieved 100% valid JSON syntax on the test split, the cascade did not escalate math/logic semantic errors (`escalation_rate = 0.0%`).
- **Learned Router Status**: With 48 training samples (`24 router_train prompts × 2 models`), `LearnedRoutingPolicy` is automatically flagged `experimental=True` until trained on larger multi-model evaluation corpora (`>= 80` samples).
- **Larger Model Superiority Is Not Uniform**: `Qwen2.5-3B` doubled `mathematical_reasoning` accuracy (`66.67%` vs `33.33%`) and improved `logical_reasoning` (`66.67%` vs `50.0%`), whereas `Qwen2.5-1.5B` outperformed `3B` on `code_explanation` (`100%` vs `66.67%`) under the 200-token budget because the 3B model generated more verbose explanations.
- **Backend Verification Scope**: `LlamaCppServerBackend` (CPU and CUDA), `CallableBackend`, and `MockBackend` were verified live; `OpenAICompatibleBackend` was tested via `httpx.MockTransport`; `OllamaBackend` and `HuggingFaceBackend` were not live-tested against local daemon/GPU PyTorch installations on this host.

---

## License

MIT License — see [LICENSE](LICENSE).
