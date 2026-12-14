"""Custom exceptions for PromptRoute."""

from __future__ import annotations


class PromptRouteError(Exception):
    """Base exception for all PromptRoute errors."""


class ConfigurationError(PromptRouteError):
    """Raised when a model or router configuration is invalid or unsafe."""


class SecurityError(PromptRouteError):
    """Raised when a security or privacy policy is violated."""


class ModelNotFoundError(PromptRouteError):
    """Raised when a requested model is not registered."""


class NoSuitableModelError(PromptRouteError):
    """Raised when no registered model satisfies routing or hardware constraints."""


class BackendError(PromptRouteError):
    """Raised when an inference backend fails to load, connect, or generate."""


class BackendTimeoutError(BackendError):
    """Raised when a backend request exceeds its configured timeout."""


class OptionalDependencyError(PromptRouteError):
    """Raised when an optional dependency group is required but not installed."""


class ValidationError(PromptRouteError):
    """Raised when response validation configuration or execution fails."""


class CascadeExhaustedError(PromptRouteError):
    """Raised when model cascade exhausts depth, time, or token budgets without fallback."""


class LeakageError(PromptRouteError):
    """Raised when train/test dataset leakage is detected."""
