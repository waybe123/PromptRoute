"""Deterministic mock backend for unit tests, simulation, and controlled benchmarks."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Any

from promptroute.backends.base import InferenceBackend
from promptroute.exceptions import BackendError, BackendTimeoutError
from promptroute.types import BackendCapabilities, BackendResponse, BackendType, DeviceType


class MockBackend(InferenceBackend):
    """Deterministic mock backend.

    Intended strictly for unit testing, simulation, and controlled routing experiments.
    Always sets ``capabilities.is_mock = True``.
    """

    def __init__(
        self,
        model_name: str = "mock-model",
        *,
        responses: dict[str, str] | None = None,
        responder: Callable[[str, dict[str, Any]], str] | None = None,
        default_response: str = "Mock response.",
        simulated_latency_ms: float = 10.0,
        simulated_tps: float = 80.0,
        token_logprobs: list[float] | None = None,
        fail_with: str | None = None,
        simulate_timeout: bool = False,
        supports_logprobs: bool = True,
        supports_load_unload: bool = True,
        load_delay_ms: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.responses = dict(responses or {})
        self.responder = responder
        self.default_response = default_response
        self.simulated_latency_ms = simulated_latency_ms
        self.simulated_tps = simulated_tps
        self.token_logprobs = token_logprobs
        self.fail_with = fail_with
        self.simulate_timeout = simulate_timeout
        self.load_delay_ms = load_delay_ms
        self._loaded = True
        self.call_count = 0
        self._caps = BackendCapabilities(
            backend_type=BackendType.MOCK,
            supports_async=True,
            supports_streaming=False,
            supports_logprobs=supports_logprobs,
            supports_json_mode=True,
            supports_load_unload=supports_load_unload,
            verified=True,
            is_mock=True,
            device=DeviceType.CPU,
            runtime_version="mock-1.0.0",
            max_context_window=8192,
            notes="Deterministic mock backend for tests and controlled simulations only.",
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> float:
        t0 = time.perf_counter()
        if self.load_delay_ms > 0:
            time.sleep(self.load_delay_ms / 1000.0)
        self._loaded = True
        return (time.perf_counter() - t0) * 1000.0

    def unload(self) -> None:
        self._loaded = False

    def detect_capabilities(self) -> BackendCapabilities:
        return self._caps

    def health_check(self) -> bool:
        return self.fail_with is None

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        stop: list[str] | None = None,
        logprobs: bool = False,
        **kwargs: Any,
    ) -> BackendResponse:
        self.call_count += 1
        if self.simulate_timeout:
            raise BackendTimeoutError(
                f"MockBackend '{self.model_name}' timed out after {timeout_s:.2f}s."
            )
        if self.fail_with is not None:
            raise BackendError(f"MockBackend '{self.model_name}' failed: {self.fail_with}")

        t0 = time.perf_counter()
        if self.simulated_latency_ms > 0:
            sleep_s = min(self.simulated_latency_ms / 1000.0, timeout_s)
            time.sleep(sleep_s)

        if prompt in self.responses:
            text = self.responses[prompt]
        elif self.responder is not None:
            text = self.responder(prompt, {"max_new_tokens": max_new_tokens, "temperature": temperature, **kwargs})
        else:
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
            text = f"{self.default_response} [id={digest}]"

        words = text.split()
        if len(words) > max_new_tokens:
            text = " ".join(words[:max_new_tokens])

        prompt_tokens = max(1, len(prompt.split()))
        completion_tokens = max(1, len(text.split()))
        elapsed_ms = max((time.perf_counter() - t0) * 1000.0, self.simulated_latency_ms)
        tps = self.simulated_tps if self.simulated_tps > 0 else (completion_tokens / max(elapsed_ms / 1000.0, 1e-6))

        returned_logprobs: list[float] | None = None
        if logprobs and self._caps.supports_logprobs:
            returned_logprobs = (
                list(self.token_logprobs)
                if self.token_logprobs is not None
                else [-0.15] * min(completion_tokens, 16)
            )

        return BackendResponse(
            text=text,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=elapsed_ms,
            ttft_ms=elapsed_ms * 0.2,
            tokens_per_second=tps,
            token_logprobs=returned_logprobs,
            finish_reason="stop",
            raw_metadata={"is_mock": True},
        )
