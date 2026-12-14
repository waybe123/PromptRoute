"""Inference backend implementations for PromptRoute."""

from promptroute.backends.base import InferenceBackend
from promptroute.backends.callable import CallableBackend
from promptroute.backends.huggingface import HuggingFaceBackend
from promptroute.backends.llamacpp import LlamaCppServerBackend
from promptroute.backends.mock import MockBackend
from promptroute.backends.ollama import OllamaBackend
from promptroute.backends.openai_compat import OpenAICompatibleBackend

__all__ = [
    "InferenceBackend",
    "CallableBackend",
    "HuggingFaceBackend",
    "LlamaCppServerBackend",
    "MockBackend",
    "OllamaBackend",
    "OpenAICompatibleBackend",
]
