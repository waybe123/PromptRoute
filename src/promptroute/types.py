"""Core Pydantic data models and enumerations for PromptRoute."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskCategory(str, Enum):
    """Supported prompt task categories."""

    GENERAL_QA = "general_qa"
    SUMMARIZATION = "summarization"
    TEXT_CLASSIFICATION = "text_classification"
    INFORMATION_EXTRACTION = "information_extraction"
    STRUCTURED_JSON = "structured_json"
    TRANSLATION = "translation"
    MATHEMATICAL_REASONING = "mathematical_reasoning"
    LOGICAL_REASONING = "logical_reasoning"
    CODE_GENERATION = "code_generation"
    CODE_EXPLANATION = "code_explanation"
    CREATIVE_WRITING = "creative_writing"
    UNKNOWN = "unknown"


class ComplexityLevel(str, Enum):
    """Estimated prompt complexity levels."""

    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class OptimizationProfile(str, Enum):
    """Routing optimization profiles."""

    QUALITY_FIRST = "quality_first"
    SPEED_FIRST = "speed_first"
    BALANCED = "balanced"
    LOW_MEMORY = "low_memory"
    CUSTOM = "custom"


class ValidationStatus(str, Enum):
    """Outcome of task-specific response validation."""

    PASSED = "passed"
    FAILED = "failed"
    UNVERIFIED = "unverified"


class BackendType(str, Enum):
    """Supported inference backend types."""

    OPENAI_COMPATIBLE = "openai_compatible"
    LLAMACPP_SERVER = "llamacpp_server"
    LLAMACPP_PYTHON = "llamacpp_python"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    CALLABLE = "callable"
    MOCK = "mock"


class DeviceType(str, Enum):
    """Execution device types."""

    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    AUTO = "auto"


class BackendCapabilities(BaseModel):
    """Capabilities detected or declared for an inference backend."""

    backend_type: BackendType
    supports_async: bool = True
    supports_streaming: bool = False
    supports_logprobs: bool = False
    supports_json_mode: bool = False
    supports_load_unload: bool = False
    verified: bool = False
    is_mock: bool = False
    device: DeviceType = DeviceType.CPU
    runtime_version: str = "unknown"
    max_context_window: int | None = None
    notes: str = ""


class TaskClassificationResult(BaseModel):
    """Result from a task classifier."""

    category: TaskCategory
    confidence: float = Field(ge=0.0, le=1.0)
    classifier_name: str
    scores: dict[str, float] = Field(default_factory=dict)
    matched_signals: list[str] = Field(default_factory=list)


class ComplexityFeatures(BaseModel):
    """Extracted features used for prompt complexity estimation."""

    estimated_tokens: int = Field(ge=0)
    char_count: int = Field(ge=0)
    instruction_count: int = Field(ge=0)
    requested_output_tokens: int = Field(ge=0)
    context_length: int = Field(ge=0)
    math_expression_count: int = Field(ge=0)
    code_indicator_count: int = Field(ge=0)
    requires_structured_output: bool = False
    subtask_count: int = Field(ge=1)
    task_category: TaskCategory = TaskCategory.UNKNOWN
    historical_failure_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class ComplexityEstimate(BaseModel):
    """Estimated prompt complexity score and level.

    Note: The complexity score is a heuristic estimate and does not guarantee
    actual model success or failure.
    """

    score: float = Field(ge=0.0, le=1.0)
    level: ComplexityLevel
    features: ComplexityFeatures
    disclaimer: str = (
        "Complexity score is a heuristic pre-inference estimate and does not guarantee model success."
    )


class ValidationResult(BaseModel):
    """Outcome of response validation."""

    status: ValidationStatus
    validator_name: str
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    semantic_verified: bool = False


class ConfidenceEstimate(BaseModel):
    """Estimated confidence for a generated response."""

    score: float = Field(ge=0.0, le=1.0)
    is_calibrated: bool = False
    label: str = "heuristic_score"
    mean_token_logprob: float | None = None
    output_entropy: float | None = None
    validator_bonus: float = 0.0
    historical_task_rate: float | None = None
    consistency_score: float | None = None
    signals_used: list[str] = Field(default_factory=list)
    notes: str = (
        "Token log probabilities measure lexical likelihood, not guaranteed semantic correctness."
    )


class UserDeclaredCapabilities(BaseModel):
    """Capabilities explicitly entered by the user when registering a model."""

    family: str = "unknown"
    version: str = "1.0"
    parameter_count: str = "unknown"
    parameters_b: float | None = Field(default=None, ge=0.0)
    quantization: str = "unknown"
    context_window: int = Field(default=4096, ge=128)
    supported_tasks: list[TaskCategory] = Field(default_factory=lambda: list(TaskCategory))
    estimated_memory_mb: float = Field(default=512.0, ge=0.0)
    estimated_vram_mb: float = Field(default=0.0, ge=0.0)
    quality_prior: float = Field(default=0.5, ge=0.0, le=1.0)
    expected_latency_ms: float | None = Field(default=None, ge=0.0)


class MeasuredModelMetrics(BaseModel):
    """Empirically measured metrics stored separately from user declarations."""

    sample_count: int = Field(default=0, ge=0)
    measured_load_time_ms: float | None = Field(default=None, ge=0.0)
    measured_ttft_ms: float | None = Field(default=None, ge=0.0)
    measured_latency_ms: float | None = Field(default=None, ge=0.0)
    measured_throughput_tps: float | None = Field(default=None, ge=0.0)
    measured_peak_ram_mb: float | None = Field(default=None, ge=0.0)
    measured_peak_vram_mb: float | None = Field(default=None, ge=0.0)
    historical_task_performance: dict[str, float] = Field(default_factory=dict)
    historical_task_samples: dict[str, int] = Field(default_factory=dict)
    structured_output_validity_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    completion_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    last_measured_at: datetime | None = None
    measurement_device: DeviceType | None = None


class ModelRecord(BaseModel):
    """Full registry record for a model."""

    name: str
    backend_type: BackendType
    device_type: DeviceType = DeviceType.CPU
    declared: UserDeclaredCapabilities = Field(default_factory=UserDeclaredCapabilities)
    measured: MeasuredModelMetrics = Field(default_factory=MeasuredModelMetrics)
    runtime_version: str = "unknown"
    enabled: bool = True
    tags: list[str] = Field(default_factory=list)


class HardwareSnapshot(BaseModel):
    """Snapshot of detected system hardware resources."""

    cpu_model: str = "unknown"
    cpu_cores_physical: int = 1
    cpu_cores_logical: int = 1
    ram_total_mb: float = 0.0
    ram_available_mb: float = 0.0
    cuda_available: bool = False
    gpu_name: str | None = None
    vram_total_mb: float = 0.0
    vram_available_mb: float = 0.0
    available_backends: dict[str, bool] = Field(default_factory=dict)
    captured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BackendResponse(BaseModel):
    """Raw normalized response from an inference backend."""

    text: str
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    token_logprobs: list[float] | None = None
    finish_reason: str = "stop"
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class RoutingDecision(BaseModel):
    """Audit record of a single routing decision."""

    selected_model: str
    task_category: TaskCategory
    task_confidence: float = Field(ge=0.0, le=1.0)
    estimated_complexity: ComplexityEstimate
    available_candidates: list[str]
    rejected_candidates: dict[str, str] = Field(default_factory=dict)
    routing_policy: str
    optimization_profile: OptimizationProfile = OptimizationProfile.BALANCED
    selection_reason: str
    estimated_latency_ms: float | None = None
    estimated_memory_mb: float | None = None
    estimated_vram_mb: float | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    seed: int | None = None
    experimental: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CascadeAttempt(BaseModel):
    """Record of one step in a model cascade."""

    attempt_index: int
    model_name: str
    text: str
    validation: ValidationResult
    confidence: ConfidenceEstimate | None = None
    latency_ms: float = 0.0
    model_switch_ms: float = 0.0
    completion_tokens: int = 0
    error: str | None = None


class GenerationResult(BaseModel):
    """Public return object from Router.generate and Router.agenerate."""

    text: str
    selected_model: str
    routing_reason: str
    task_category: TaskCategory
    complexity_level: ComplexityLevel
    complexity_score: float
    latency_ms: float
    ttft_ms: float | None = None
    model_switch_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: float | None = None
    decision: RoutingDecision
    validation: ValidationResult | None = None
    confidence: ConfidenceEstimate | None = None
    cascade_used: bool = False
    escalated: bool = False
    escalation_count: int = 0
    inference_calls: int = 1
    cascade_attempts: list[CascadeAttempt] = Field(default_factory=list)
    hardware_fallback_used: bool = False


class RouterConfig(BaseModel):
    """Top-level configuration and security controls for Router."""

    policy: str = "balanced"
    optimization_profile: OptimizationProfile = OptimizationProfile.BALANCED
    quality_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    latency_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    memory_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    seed: int = 42
    max_prompt_chars: int = Field(default=32_000, ge=1)
    default_max_new_tokens: int = Field(default=256, ge=1, le=32_768)
    default_timeout_s: float = Field(default=60.0, gt=0.0)
    allow_remote_backends: bool = False
    log_prompts: bool = False
    max_loaded_gpu_models: int = Field(default=1, ge=1)
    enable_hardware_awareness: bool = True
    fallback_model: str | None = None
