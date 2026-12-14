"""Privacy-aware logging configuration for PromptRoute."""

from __future__ import annotations

import logging
import re
from typing import Any

_CREDENTIAL_PATTERN = re.compile(
    r"(api[_-]?key|token|secret|password|authorization)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{6,})['\"]?",
    re.IGNORECASE,
)


class RedactingFilter(logging.Filter):
    """Logging filter that redacts potential credentials from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _CREDENTIAL_PATTERN.sub(r"\1=[REDACTED]", record.msg)
        if record.args:
            redacted_args: list[Any] = []
            for arg in record.args if isinstance(record.args, tuple) else (record.args,):
                if isinstance(arg, str):
                    redacted_args.append(_CREDENTIAL_PATTERN.sub(r"\1=[REDACTED]", arg))
                else:
                    redacted_args.append(arg)
            record.args = tuple(redacted_args)
        return True


def configure_logging(level: int | str = logging.WARNING) -> logging.Logger:
    """Configure the ``promptroute`` logger with credential redaction.

    Prompt logging remains disabled unless explicitly enabled on RouterConfig.
    """
    logger = logging.getLogger("promptroute")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(RedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
