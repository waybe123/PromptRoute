"""Security helpers for safe config loading, URL checks, and request limits."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from promptroute.exceptions import ConfigurationError, SecurityError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})


def validate_endpoint_url(url: str, *, allow_remote: bool = False) -> str:
    """Validate that an inference endpoint uses HTTP(S) and obeys localhost policy."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise SecurityError(f"Unsupported URL scheme '{parsed.scheme}' for endpoint: {url}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ConfigurationError(f"Endpoint URL missing hostname: {url}")
    if not allow_remote and host not in _LOCALHOST_HOSTS:
        raise SecurityError(
            f"Remote backend host '{host}' blocked by default privacy policy. "
            "Set allow_remote=True explicitly to permit non-localhost endpoints."
        )
    return url.rstrip("/")


def enforce_prompt_limits(prompt: str, max_prompt_chars: int) -> None:
    """Ensure prompt is a non-empty string within configured character limits."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ConfigurationError("Prompt must be a non-empty string.")
    if len(prompt) > max_prompt_chars:
        raise SecurityError(
            f"Prompt length ({len(prompt)} chars) exceeds max_prompt_chars ({max_prompt_chars})."
        )


def load_safe_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON or TOML configuration file without executing any code.

    Pickle and Python configuration files are explicitly rejected.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigurationError(f"Configuration file not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON config '{file_path}': {exc}") from exc
    elif suffix == ".toml":
        try:
            with file_path.open("rb") as fh:
                data = tomllib.load(fh)
        except Exception as exc:
            raise ConfigurationError(f"Invalid TOML config '{file_path}': {exc}") from exc
    else:
        raise SecurityError(
            f"Unsupported configuration format '{suffix}'. Only .json and .toml are allowed."
        )
    if not isinstance(data, dict):
        raise ConfigurationError(f"Top-level config in '{file_path}' must be a mapping/object.")
    return data
