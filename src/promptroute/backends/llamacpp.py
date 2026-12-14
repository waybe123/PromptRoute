"""llama.cpp server backend supporting external or managed local server processes."""

from __future__ import annotations

import contextlib
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from promptroute.backends.openai_compat import OpenAICompatibleBackend
from promptroute.exceptions import BackendError, ConfigurationError
from promptroute.types import BackendCapabilities, BackendResponse, BackendType, DeviceType


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class LlamaCppServerBackend(OpenAICompatibleBackend):
    """Inference backend for llama.cpp ``llama-server``.

    Can connect to an already-running local ``llama-server`` URL or manage the
    lifecycle of a local ``llama-server`` subprocess (for controlled load/unload
    and VRAM isolation).
    """

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str | None = None,
        server_binary: str | Path | None = None,
        model_path: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        n_gpu_layers: int = -1,
        ctx_size: int = 2048,
        threads: int | None = None,
        startup_timeout_s: float = 45.0,
        allow_remote: bool = False,
        device: DeviceType = DeviceType.CUDA,
        system_prompt: str | None = None,
        measure_ttft: bool = True,
    ) -> None:
        self._managed = server_binary is not None and model_path is not None
        if base_url is None and not self._managed:
            base_url = "http://127.0.0.1:8080"
        if self._managed:
            chosen_port = port if port is not None else _find_free_port(host)
            base_url = f"http://{host}:{chosen_port}"
        else:
            chosen_port = port or 8080

        super().__init__(
            model_name=model_name,
            base_url=base_url or "http://127.0.0.1:8080",
            allow_remote=allow_remote,
            device=device,
            system_prompt=system_prompt,
            measure_ttft=measure_ttft,
        )
        self.server_binary = Path(server_binary) if server_binary else None
        self.model_path = Path(model_path) if model_path else None
        self.host = host
        self.port = chosen_port
        self.n_gpu_layers = n_gpu_layers
        self.ctx_size = ctx_size
        self.threads = threads
        self.startup_timeout_s = startup_timeout_s
        self._process: subprocess.Popen[bytes] | None = None
        self._caps = BackendCapabilities(
            backend_type=BackendType.LLAMACPP_SERVER,
            supports_async=True,
            supports_streaming=True,
            supports_logprobs=True,
            supports_json_mode=True,
            supports_load_unload=self._managed,
            verified=False,
            is_mock=False,
            device=device,
            runtime_version="llama.cpp-server",
            max_context_window=ctx_size,
        )

    @property
    def is_loaded(self) -> bool:
        if not self._managed:
            return self.health_check()
        return self._process is not None and self._process.poll() is None

    def load(self) -> float:
        """Start managed llama-server if not already running and wait for /health."""
        if not self._managed:
            return 0.0
        if self.is_loaded:
            return 0.0
        assert self.server_binary is not None and self.model_path is not None
        if not self.server_binary.exists():
            raise ConfigurationError(f"llama-server binary not found: {self.server_binary}")
        if not self.model_path.exists():
            raise ConfigurationError(f"GGUF model file not found: {self.model_path}")

        self.port = _find_free_port(self.host)
        self.base_url = f"http://{self.host}:{self.port}"
        cmd = [
            str(self.server_binary),
            "-m",
            str(self.model_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-c",
            str(self.ctx_size),
            "-ngl",
            str(self.n_gpu_layers),
        ]
        if self.threads is not None:
            cmd.extend(["-t", str(self.threads)])

        t0 = time.perf_counter()
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.perf_counter() + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if self._process.poll() is not None:
                stderr_tail = ""
                if self._process.stderr is not None:
                    stderr_tail = self._process.stderr.read().decode("utf-8", errors="replace")[-600:]
                self._process = None
                raise BackendError(
                    f"llama-server exited prematurely during startup: {stderr_tail}"
                )
            if self.health_check():
                load_ms = (time.perf_counter() - t0) * 1000.0
                self.detect_capabilities()
                return load_ms
            time.sleep(0.25)

        self.unload()
        raise BackendError(
            f"llama-server failed to become healthy within {self.startup_timeout_s}s."
        )

    def unload(self) -> None:
        """Terminate managed llama-server to release RAM/VRAM."""
        if self._process is None:
            return
        proc = self._process
        self._process = None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if proc.stderr is not None:
            proc.stderr.close()

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{self.base_url}/health")
                if resp.status_code == 200:
                    self._caps.verified = True
                    return True
        except httpx.HTTPError:
            pass
        return False

    def detect_capabilities(self) -> BackendCapabilities:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/props")
                if resp.status_code == 200:
                    data = resp.json()
                    self._caps.verified = True
                    build_info = data.get("build_info")
                    if build_info:
                        self._caps.runtime_version = f"llama.cpp ({build_info})"
                    default_gen = data.get("default_generation_settings") or {}
                    if "n_ctx" in default_gen:
                        self._caps.max_context_window = int(default_gen["n_ctx"])
        except httpx.HTTPError:
            self._caps.verified = False
        return self._caps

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
        if self._managed and not self.is_loaded:
            self.load()
        return super().generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
            stop=stop,
            logprobs=logprobs,
            **kwargs,
        )

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.unload()
