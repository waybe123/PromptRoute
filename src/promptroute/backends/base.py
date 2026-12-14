"""Provider-independent abstract inference backend interface."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from promptroute.types import BackendCapabilities, BackendResponse


class InferenceBackend(ABC):
    """Abstract base class for all PromptRoute inference backends."""

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return declared/detected capabilities for this backend."""

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying model/runtime is currently loaded in memory."""
        return True

    def load(self) -> float:
        """Load the model into memory/VRAM if supported. Returns load time in ms."""
        return 0.0

    def unload(self) -> None:
        """Unload the model from memory/VRAM if supported."""
        return None

    async def aload(self) -> float:
        """Async load wrapper."""
        return await asyncio.to_thread(self.load)

    async def aunload(self) -> None:
        """Async unload wrapper."""
        await asyncio.to_thread(self.unload)

    @abstractmethod
    def detect_capabilities(self) -> BackendCapabilities:
        """Probe the backend and update detected capabilities without fabricating verification."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the backend is reachable/ready for inference."""

    @abstractmethod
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
        """Execute synchronous text generation."""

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
        """Execute asynchronous text generation (defaults to thread offload)."""
        return await asyncio.to_thread(
            self.generate,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
            stop=stop,
            logprobs=logprobs,
            **kwargs,
        )
