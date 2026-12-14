"""Local OpenAI-compatible HTTP inference backend."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from promptroute.backends.base import InferenceBackend
from promptroute.exceptions import BackendError, BackendTimeoutError
from promptroute.security import validate_endpoint_url
from promptroute.types import BackendCapabilities, BackendResponse, BackendType, DeviceType


class OpenAICompatibleBackend(InferenceBackend):
    """HTTP client backend for local OpenAI-compatible servers (vLLM, LM Studio, llama-server, etc.)."""

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        allow_remote: bool = False,
        device: DeviceType = DeviceType.AUTO,
        system_prompt: str | None = None,
        measure_ttft: bool = False,
    ) -> None:
        self.model_name = model_name
        self.base_url = validate_endpoint_url(base_url, allow_remote=allow_remote)
        self._api_key = api_key
        self.system_prompt = system_prompt
        self.measure_ttft = measure_ttft
        self._caps = BackendCapabilities(
            backend_type=BackendType.OPENAI_COMPATIBLE,
            supports_async=True,
            supports_streaming=True,
            supports_logprobs=True,
            supports_json_mode=True,
            supports_load_unload=False,
            verified=False,
            is_mock=False,
            device=device,
            runtime_version="openai-compat-v1",
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_payload(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        stop: list[str] | None,
        logprobs: bool,
        stream: bool,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if stop:
            payload["stop"] = stop
        if logprobs:
            payload["logprobs"] = True
        if extra.get("json_mode"):
            payload["response_format"] = {"type": "json_object"}
        return payload

    def detect_capabilities(self) -> BackendCapabilities:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/v1/models", headers=self._headers())
                if resp.status_code == 200:
                    self._caps.verified = True
        except httpx.HTTPError:
            self._caps.verified = False
        return self._caps

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/v1/models", headers=self._headers())
                ok = resp.status_code == 200
                if ok:
                    self._caps.verified = True
                return ok
        except httpx.HTTPError:
            return False

    def _parse_non_stream(self, data: dict[str, Any], elapsed_ms: float) -> BackendResponse:
        choices = data.get("choices") or []
        if not choices:
            raise BackendError(f"OpenAI-compatible response missing choices: {data}")
        choice = choices[0]
        message = choice.get("message") or {}
        text = str(message.get("content") if "content" in message else choice.get("text", ""))
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", max(1, len(text.split()))))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        token_logprobs: list[float] | None = None
        lp_data = choice.get("logprobs")
        if isinstance(lp_data, dict):
            content_lp = lp_data.get("content")
            if isinstance(content_lp, list):
                token_logprobs = [
                    float(item["logprob"])
                    for item in content_lp
                    if isinstance(item, dict) and "logprob" in item
                ]
            elif isinstance(lp_data.get("token_logprobs"), list):
                token_logprobs = [
                    float(v) for v in lp_data["token_logprobs"] if v is not None
                ]

        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        tps = timings.get("predicted_per_second")
        if tps is None and completion_tokens > 0 and elapsed_ms > 0:
            tps = completion_tokens / (elapsed_ms / 1000.0)

        return BackendResponse(
            text=text,
            model_name=str(data.get("model", self.model_name)),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=elapsed_ms,
            ttft_ms=None,
            tokens_per_second=float(tps) if tps is not None else None,
            token_logprobs=token_logprobs if token_logprobs else None,
            finish_reason=str(choice.get("finish_reason", "stop") or "stop"),
            raw_metadata={"timings": timings} if timings else {},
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
        use_stream = bool(kwargs.pop("stream", self.measure_ttft)) and not logprobs
        payload = self._build_payload(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop=stop,
            logprobs=logprobs,
            stream=use_stream,
            extra=kwargs,
        )
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=timeout_s) as client:
                if not use_stream:
                    resp = client.post(
                        f"{self.base_url}/v1/chat/completions",
                        headers=self._headers(),
                        json=payload,
                    )
                    resp.raise_for_status()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._caps.verified = True
                    return self._parse_non_stream(resp.json(), elapsed_ms)

                chunks: list[str] = []
                ttft_ms: float | None = None
                finish_reason = "stop"
                usage: dict[str, Any] = {}
                with client.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        event = json.loads(raw)
                        if "usage" in event and isinstance(event["usage"], dict):
                            usage = event["usage"]
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            chunks.append(str(piece))
                        if choices[0].get("finish_reason"):
                            finish_reason = str(choices[0]["finish_reason"])
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._caps.verified = True
                text = "".join(chunks)
                ptok = int(usage.get("prompt_tokens", max(1, len(prompt.split()))))
                ctok = int(usage.get("completion_tokens", max(1, len(chunks))))
                return BackendResponse(
                    text=text,
                    model_name=self.model_name,
                    prompt_tokens=ptok,
                    completion_tokens=ctok,
                    total_tokens=int(usage.get("total_tokens", ptok + ctok)),
                    latency_ms=elapsed_ms,
                    ttft_ms=ttft_ms,
                    tokens_per_second=ctok / max((elapsed_ms - (ttft_ms or 0.0)) / 1000.0, 1e-6),
                    finish_reason=finish_reason,
                )
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(
                f"OpenAICompatibleBackend request timed out after {timeout_s}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"OpenAICompatibleBackend HTTP error: {exc}") from exc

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
        payload = self._build_payload(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop=stop,
            logprobs=logprobs,
            stream=False,
            extra=kwargs,
        )
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                resp.raise_for_status()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._caps.verified = True
                return self._parse_non_stream(resp.json(), elapsed_ms)
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError(
                f"OpenAICompatibleBackend async request timed out after {timeout_s}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise BackendError(f"OpenAICompatibleBackend async HTTP error: {exc}") from exc
