# Contributing to PromptRoute

Thank you for your interest in contributing to PromptRoute!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running Checks

```bash
ruff check src tests benchmarks examples
pytest -m "not integration"
```

## Guidelines

- Target Python 3.10–3.12 compatibility with full type hints.
- Keep core routing dependencies minimal; place heavy ML/runtime libraries behind optional dependency groups in `pyproject.toml`.
- Never commit model weights, `.gguf` files, API credentials, or fabricated benchmark data.
- Keep all code, docstrings, comments, and documentation in English.
- Add unit tests for all new policies, validators, classifiers, and backend features.
