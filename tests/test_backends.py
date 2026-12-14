"""Tests for inference backends, capability detection, timeouts, and error handling."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from promptroute import (
    BackendError,
    BackendTimeoutError,
    CallableBackend,
    HuggingFaceBackend,
    LlamaCppServerBackend,
    MockBackend,
    OllamaBackend,
    OpenAICompatibleBackend,
    OptionalDependencyError,
    SecurityError,
)


def test_mock_backend_generation_and_failures() -> None:
    b = MockBackend("m-test", responses={"hi": "hello"}, simulated_latency_ms=5.0)
    assert b.capabilities.is_mock is True
    assert b.health_check() is True

    resp = b.generate("hi", logprobs=True)
    assert resp.text == "hello"
    assert resp.token_logprobs is not None

    b_err = MockBackend("err", fail_with="OOM")
    assert b_err.health_check() is False
    with pytest.raises(BackendError):
        b_err.generate("test")

    b_to = MockBackend("to", simulate_timeout=True)
    with pytest.raises(BackendTimeoutError):
        b_to.generate("test", timeout_s=0.1)


def test_callable_backend_sync_and_async() -> None:
    sync_b = CallableBackend(lambda prompt, **kw: f"ECHO:{prompt}", model_name="echo")
    assert sync_b.health_check() is True
    assert sync_b.generate("abc").text == "ECHO:abc"

    async def _async_fn(prompt: str, **kw: object) -> str:
        return f"ASYNC:{prompt}"

    async_b = CallableBackend(_async_fn, model_name="aecho")
    with pytest.raises(BackendError):
        async_b.generate("abc")
    res = asyncio.run(async_b.agenerate("abc"))
    assert res.text == "ASYNC:abc"


def test_openai_compatible_privacy_and_unverified_by_default() -> None:
    with pytest.raises(SecurityError):
        OpenAICompatibleBackend("m", base_url="https://api.example.com", allow_remote=False)

    b = OpenAICompatibleBackend("m", base_url="http://127.0.0.1:59999")
    assert b.capabilities.verified is False
    assert b.health_check() is False


def test_openai_compatible_with_mocked_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local-qwen"}]})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "model": "local-qwen",
                    "choices": [
                        {
                            "message": {"content": "42"},
                            "finish_reason": "stop",
                            "logprobs": {"content": [{"token": "42", "logprob": -0.05}]},
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    class PatchedClient(httpx.Client):
        def __init__(self, *args: object, **kwargs: object) -> None:
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "Client", PatchedClient)
    try:
        b = OpenAICompatibleBackend("local-qwen", base_url="http://127.0.0.1:8000")
        assert b.detect_capabilities().verified is True
        resp = b.generate("6 * 7?", logprobs=True)
        assert resp.text == "42"
        assert resp.token_logprobs == [-0.05]
        assert resp.total_tokens == 6
    finally:
        monkeypatch.setattr(httpx, "Client", orig_client)


def test_ollama_and_llamacpp_and_hf_unverified_without_runtime() -> None:
    ol = OllamaBackend("qwen2.5:1.5b", base_url="http://127.0.0.1:59998")
    assert ol.capabilities.verified is False
    assert ol.health_check() is False

    lc = LlamaCppServerBackend("qwen2.5-1.5b", base_url="http://127.0.0.1:59997")
    assert lc.capabilities.verified is False
    assert lc.health_check() is False

    hf = HuggingFaceBackend("Qwen/Qwen2.5-0.5B")
    assert hf.capabilities.verified is False
    # Depending on whether transformers is installed, either health_check returns False or True,
    # and if missing, load() raises OptionalDependencyError.
    if not hf.health_check():
        with pytest.raises(OptionalDependencyError):
            hf.load()
    assert json.loads(hf.capabilities.model_dump_json())["backend_type"] == "huggingface"
