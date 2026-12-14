"""Optional Hugging Face Transformers local inference backend."""

from __future__ import annotations

import gc
import time
from typing import Any

from promptroute.backends.base import InferenceBackend
from promptroute.exceptions import BackendError, OptionalDependencyError
from promptroute.types import BackendCapabilities, BackendResponse, BackendType, DeviceType


def _import_transformers() -> tuple[Any, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OptionalDependencyError(
            "HuggingFaceBackend requires optional dependencies. "
            "Install with: pip install 'promptroute[transformers]'"
        ) from exc
    return torch, transformers


class HuggingFaceBackend(InferenceBackend):
    """Optional local Transformers backend (lazy-loads ``transformers`` and ``torch``)."""

    def __init__(
        self,
        model_id_or_path: str,
        *,
        device: DeviceType = DeviceType.AUTO,
        local_files_only: bool = True,
    ) -> None:
        self.model_id_or_path = model_id_or_path
        self.local_files_only = local_files_only
        self._model: Any = None
        self._tokenizer: Any = None
        self._caps = BackendCapabilities(
            backend_type=BackendType.HUGGINGFACE,
            supports_async=True,
            supports_streaming=False,
            supports_logprobs=False,
            supports_json_mode=False,
            supports_load_unload=True,
            verified=False,
            is_mock=False,
            device=device,
            runtime_version="transformers-optional",
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._caps

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def detect_capabilities(self) -> BackendCapabilities:
        try:
            torch, transformers = _import_transformers()
            self._caps.runtime_version = f"transformers-{transformers.__version__}"
            if self._caps.device == DeviceType.AUTO:
                self._caps.device = DeviceType.CUDA if torch.cuda.is_available() else DeviceType.CPU
        except OptionalDependencyError:
            pass
        return self._caps

    def health_check(self) -> bool:
        try:
            _import_transformers()
            return True
        except OptionalDependencyError:
            return False

    def load(self) -> float:
        if self.is_loaded:
            return 0.0
        torch, transformers = _import_transformers()
        t0 = time.perf_counter()
        target_device = (
            "cuda"
            if (
                self._caps.device == DeviceType.CUDA
                or (self._caps.device == DeviceType.AUTO and torch.cuda.is_available())
            )
            else "cpu"
        )
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_id_or_path, local_files_only=self.local_files_only
        )
        self._model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_id_or_path, local_files_only=self.local_files_only
        ).to(target_device)
        self._caps.device = DeviceType.CUDA if target_device == "cuda" else DeviceType.CPU
        self._caps.verified = True
        return (time.perf_counter() - t0) * 1000.0

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            torch, _ = _import_transformers()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except OptionalDependencyError:
            pass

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
        if not self.is_loaded:
            self.load()
        torch, _ = _import_transformers()
        t0 = time.perf_counter()
        try:
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0.0,
                    temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                )
            gen_ids = output_ids[0][prompt_tokens:]
            text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
            completion_tokens = int(len(gen_ids))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return BackendResponse(
                text=text,
                model_name=self.model_id_or_path,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=elapsed_ms,
                tokens_per_second=completion_tokens / max(elapsed_ms / 1000.0, 1e-6),
            )
        except Exception as exc:
            raise BackendError(f"HuggingFaceBackend generation failed: {exc}") from exc
