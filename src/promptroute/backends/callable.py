"""Custom Python callable inference backend."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from typing import Any

from promptroute.backends.base import InferenceBackend
from promptroute.exceptions import BackendError
from promptroute.types import BackendCapabilities, BackendResponse, BackendType, DeviceType


class CallableBackend(InferenceBackend):
    """Wrap any synchronous or asynchronous Python callable as an inference backend."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        model_name: str = "custom-callable",
        device: DeviceType = DeviceType.CPU,
        verified: bool = True,
    ) -> None:
        self._fn = fn
        self.model_name = model_name
        self._is_async = inspect.iscoroutinefunction(fn)
        self._caps = BackendCapabilities(
            backend_type=BackendType.CALLABLE,
            supports_async=True,
            supports_streaming=False,
            supports_logprobs=False,
            supports_json_mode=False,
            supports_load_unload=False,
            verified=verified,
            is_mock=False,
            device=device,
            runtime_version="python-callable",
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def detect_capabilities(self) -> BackendCapabilities:
        return self._caps

    def health_check(self) -> bool:
        return callable(self._fn)

    def _normalize(self, raw: Any, prompt: str, elapsed_ms: float) -> BackendResponse:
        if isinstance(raw, BackendResponse):
            return raw
        if isinstance(raw, dict):
            text = str(raw.get("text", ""))
            return BackendResponse(
                text=text,
                model_name=self.model_name,
                prompt_tokens=int(raw.get("prompt_tokens", max(1, len(prompt.split())))),
                completion_tokens=int(raw.get("completion_tokens", max(1, len(text.split())))),
                total_tokens=int(
                    raw.get(
                        "total_tokens",
                        max(1, len(prompt.split())) + max(1, len(text.split())),
                    )
                ),
                latency_ms=float(raw.get("latency_ms", elapsed_ms)),
                ttft_ms=raw.get("ttft_ms"),
                tokens_per_second=raw.get("tokens_per_second"),
                token_logprobs=raw.get("token_logprobs"),
            )
        text = str(raw)
        ptok = max(1, len(prompt.split()))
        ctok = max(1, len(text.split()))
        return BackendResponse(
            text=text,
            model_name=self.model_name,
            prompt_tokens=ptok,
            completion_tokens=ctok,
            total_tokens=ptok + ctok,
            latency_ms=elapsed_ms,
            tokens_per_second=ctok / max(elapsed_ms / 1000.0, 1e-6),
        )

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
        if self._is_async:
            raise BackendError(
                f"CallableBackend '{self.model_name}' wraps an async function; call agenerate() instead."
            )
        t0 = time.perf_counter()
        try:
            raw = self._fn(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                stop=stop,
                **kwargs,
            )
        except TypeError:
            raw = self._fn(prompt)
        except Exception as exc:
            raise BackendError(f"CallableBackend '{self.model_name}' error: {exc}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._normalize(raw, prompt, elapsed_ms)

    async def agenerate(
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
        if not self._is_async:
            return await super().agenerate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
                stop=stop,
                logprobs=logprobs,
                **kwargs,
            )
        t0 = time.perf_counter()
        try:
            try:
                raw = await self._fn(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    stop=stop,
                    **kwargs,
                )
            except TypeError:
                raw = await self._fn(prompt)
        except Exception as exc:
            raise BackendError(f"CallableBackend '{self.model_name}' async error: {exc}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._normalize(raw, prompt, elapsed_ms)
