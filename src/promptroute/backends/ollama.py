"""Ollama local inference backend."""

from __future__ import annotations

import time
from typing import Any

import httpx

from promptroute.backends.base import InferenceBackend
from promptroute.exceptions import BackendError, BackendTimeoutError
from promptroute.security import validate_endpoint_url
from promptroute.types import BackendCapabilities, BackendResponse, BackendType, DeviceType


class OllamaBackend(InferenceBackend):
    """HTTP backend for a local Ollama daemon (default http://127.0.0.1:11434)."""

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        allow_remote: bool = False,
        device: DeviceType = DeviceType.AUTO,
    ) -> None:
        self.model_name = model_name
        self.base_url = validate_endpoint_url(base_url, allow_remote=allow_remote)
        self._caps = BackendCapabilities(
            backend_type=BackendType.OLLAMA,
            supports_async=True,
            supports_streaming=True,
            supports_logprobs=False,
            supports_json_mode=True,
            supports_load_unload=True,
            verified=False,
            is_mock=False,
            device=device,
            runtime_version="ollama",
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def detect_capabilities(self) -> BackendCapabilities:
        try:
            with httpx.Client(timeout=3.0) as client:
                ver_resp = client.get(f"{self.base_url}/api/version")
                if ver_resp.status_code == 200:
                    ver = ver_resp.json().get("version", "unknown")
                    self._caps.runtime_version = f"ollama-{ver}"
                    self._caps.verified = True
        except httpx.HTTPError:
            self._caps.verified = False
        return self._caps

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                ok = resp.status_code == 200
                if ok:
                    self._caps.verified = True
                return ok
        except httpx.HTTPError:
            return False

    def unload(self) -> None:
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model_name, "keep_alive": 0},
                )
        except httpx.HTTPError:
            pass

    def _parse(self, data: dict[str, Any], elapsed_ms: float) -> BackendResponse:
        text = str(data.get("response", ""))
        ptok = int(data.get("prompt_eval_count", 0))
        ctok = int(data.get("eval_count", max(1, len(text.split()))))
        eval_ns = data.get("eval_duration")
        tps = (ctok / (eval_ns / 1e9)) if eval_ns and eval_ns > 0 else None
        return BackendResponse(
            text=text,
            model_name=self.model_name,
            prompt_tokens=ptok,
            completion_tokens=ctok,
            total_tokens=ptok + ctok,
            latency_ms=elapsed_ms,
            tokens_per_second=tps,
            finish_reason="stop" if data.get("done", True) else "length",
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
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_new_tokens,
                "temperature": temperature,
            },
        }
        if stop:
            payload["options"]["stop"] = stop
        if kwargs.get("json_mode"):
            payload["format"] = "json"
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._caps.verified = True
                return self._parse(resp.json(), elapsed_ms)
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(f"OllamaBackend timed out after {timeout_s}s.") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"OllamaBackend HTTP error: {exc}") from exc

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
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_new_tokens, "temperature": temperature},
        }
        if stop:
            payload["options"]["stop"] = stop
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(f"{self.base_url}/api/generate", json=payload)
                resp.raise_for_status()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._caps.verified = True
                return self._parse(resp.json(), elapsed_ms)
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(f"OllamaBackend async timed out after {timeout_s}s.") from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"OllamaBackend async HTTP error: {exc}") from exc
