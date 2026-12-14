"""Command-line interface for PromptRoute using safe JSON/TOML configuration loading."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from promptroute import __version__
from promptroute.backends import (
    LlamaCppServerBackend,
    MockBackend,
    OllamaBackend,
    OpenAICompatibleBackend,
)
from promptroute.benchmark import BenchmarkItem, BenchmarkRunner, compute_pareto_frontier
from promptroute.cascade import CascadeConfig
from promptroute.exceptions import PromptRouteError
from promptroute.registry import ModelConfig
from promptroute.router import Router
from promptroute.security import load_safe_config
from promptroute.types import DeviceType, RouterConfig, TaskCategory


def _build_backend_from_spec(spec: dict[str, Any], *, allow_remote: bool = False) -> Any:
    btype = str(spec.get("backend_type", "mock")).lower()
    name = str(spec.get("name", "model"))
    device = DeviceType(str(spec.get("device_type", "cpu")).lower())

    if btype == "mock":
        return MockBackend(
            model_name=name,
            simulated_latency_ms=float(spec.get("simulated_latency_ms", 15.0)),
            default_response=str(spec.get("default_response", f"Mock response from {name}.")),
        )
    if btype == "openai_compatible":
        return OpenAICompatibleBackend(
            model_name=str(spec.get("model_id", name)),
            base_url=str(spec.get("base_url", "http://127.0.0.1:8000")),
            allow_remote=allow_remote,
            device=device,
        )
    if btype == "llamacpp_server":
        return LlamaCppServerBackend(
            model_name=str(spec.get("model_id", name)),
            base_url=spec.get("base_url"),
            server_binary=spec.get("server_binary"),
            model_path=spec.get("model_path"),
            n_gpu_layers=int(spec.get("n_gpu_layers", -1 if device == DeviceType.CUDA else 0)),
            ctx_size=int(spec.get("context_window", 2048)),
            allow_remote=allow_remote,
            device=device,
        )
    if btype == "ollama":
        return OllamaBackend(
            model_name=str(spec.get("model_id", name)),
            base_url=str(spec.get("base_url", "http://127.0.0.1:11434")),
            allow_remote=allow_remote,
            device=device,
        )
    raise ValueError(f"Unsupported backend_type in config: '{btype}'")


def load_router_from_config(config_path: str | Path | None, *, policy: str = "balanced") -> Router:
    """Instantiate a Router and register models safely from JSON or TOML (no code execution)."""
    if config_path is None:
        router = Router(policy=policy)
        # Provide lightweight mock defaults only when user doesn't pass a config for inspect/classify
        router.register_model(
            ModelConfig(
                name="small-default",
                backend=MockBackend("small-default", simulated_latency_ms=15.0),
                family="mock",
                parameter_count="0.5B",
                parameters_b=0.5,
                estimated_memory_mb=512.0,
                quality_prior=0.55,
                expected_latency_ms=40.0,
            )
        )
        router.register_model(
            ModelConfig(
                name="medium-default",
                backend=MockBackend("medium-default", simulated_latency_ms=45.0),
                family="mock",
                parameter_count="3B",
                parameters_b=3.0,
                estimated_memory_mb=2048.0,
                quality_prior=0.82,
                expected_latency_ms=180.0,
            )
        )
        return router

    raw = load_safe_config(config_path)
    router_raw = raw.get("router", {})
    allow_remote = bool(router_raw.get("allow_remote_backends", False))
    r_cfg = RouterConfig(
        policy=policy or str(router_raw.get("policy", "balanced")),
        seed=int(router_raw.get("seed", 42)),
        allow_remote_backends=allow_remote,
        default_max_new_tokens=int(router_raw.get("default_max_new_tokens", 256)),
        default_timeout_s=float(router_raw.get("default_timeout_s", 60.0)),
        enable_hardware_awareness=bool(router_raw.get("enable_hardware_awareness", True)),
        fallback_model=router_raw.get("fallback_model"),
    )
    router = Router(config=r_cfg)

    models_list = raw.get("models", [])
    for spec in models_list:
        backend = _build_backend_from_spec(spec, allow_remote=allow_remote)
        tasks = [TaskCategory(t) for t in spec.get("supported_tasks", [c.value for c in TaskCategory])]
        router.register_model(
            ModelConfig(
                name=str(spec["name"]),
                backend=backend,
                family=str(spec.get("family", "unknown")),
                version=str(spec.get("version", "1.0")),
                parameter_count=str(spec.get("parameter_count", "unknown")),
                parameters_b=spec.get("parameters_b"),
                quantization=str(spec.get("quantization", "unknown")),
                context_window=int(spec.get("context_window", 4096)),
                supported_tasks=tasks,
                estimated_memory_mb=float(spec.get("estimated_memory_mb", 512.0)),
                estimated_vram_mb=float(spec.get("estimated_vram_mb", 0.0)),
                device_type=DeviceType(str(spec.get("device_type", "cpu")).lower()),
                quality_prior=float(spec.get("quality_prior", 0.5)),
                expected_latency_ms=spec.get("expected_latency_ms"),
                tags=list(spec.get("tags", [])),
            )
        )
    return router


def _default_cli_benchmark_items() -> list[BenchmarkItem]:
    return [
        BenchmarkItem(
            id="cli-qa-1",
            prompt="What is the capital of Japan? Answer with one word.",
            task_category=TaskCategory.GENERAL_QA,
            expected_output="Tokyo",
            validation_method="substring",
            difficulty="simple",
            split="test",
        ),
        BenchmarkItem(
            id="cli-math-1",
            prompt="Compute 24 * 15. Reply with the final number only.",
            task_category=TaskCategory.MATHEMATICAL_REASONING,
            expected_output=360,
            validation_method="numeric",
            difficulty="simple",
            split="test",
        ),
        BenchmarkItem(
            id="cli-json-1",
            prompt='Return valid JSON with keys "language" and "creator" for Python.',
            task_category=TaskCategory.STRUCTURED_JSON,
            validation_method="required_fields",
            validation_params={"fields": ["language", "creator"]},
            difficulty="moderate",
            split="test",
        ),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptroute",
        description="PromptRoute: adaptive, hardware-aware LLM routing CLI.",
    )
    parser.add_argument("--version", action="version", version=f"promptroute {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_models = sub.add_parser("models", help="List configured models and hardware snapshot.")
    p_models.add_argument("--config", type=str, default=None, help="Path to JSON or TOML config.")

    p_cls = sub.add_parser("classify", help="Classify prompt task category and complexity.")
    p_cls.add_argument("prompt", type=str, help="Prompt string to classify.")

    p_ins = sub.add_parser("inspect", help="Inspect routing decision without running inference.")
    p_ins.add_argument("prompt", type=str, help="Prompt string to inspect.")
    p_ins.add_argument("--policy", type=str, default="balanced")
    p_ins.add_argument("--config", type=str, default=None)

    p_gen = sub.add_parser("generate", help="Route and generate response for a prompt.")
    p_gen.add_argument("prompt", type=str, help="Prompt string.")
    p_gen.add_argument("--policy", type=str, default="balanced")
    p_gen.add_argument("--config", type=str, default=None)
    p_gen.add_argument("--max-tokens", type=int, default=160)
    p_gen.add_argument("--cascade", action="store_true")

    p_prof = sub.add_parser("profile", help="Run profiling suite on registered models.")
    p_prof.add_argument("--config", type=str, default=None)
    p_prof.add_argument("--output", type=str, default=None)

    p_bench = sub.add_parser("benchmark", help="Run benchmark suite on a policy.")
    p_bench.add_argument("--config", type=str, default=None)
    p_bench.add_argument("--policy", type=str, default="balanced")
    p_bench.add_argument("--dataset", type=str, default=None, help="Optional JSON dataset file.")
    p_bench.add_argument("--output", type=str, default=None)

    p_cmp = sub.add_parser("compare", help="Compare multiple routing policies on benchmark items.")
    p_cmp.add_argument("--config", type=str, default=None)
    p_cmp.add_argument(
        "--policies",
        type=str,
        default="round_robin,task_based,complexity_based,hybrid",
        help="Comma-separated list of policies.",
    )
    p_cmp.add_argument("--dataset", type=str, default=None)
    p_cmp.add_argument("--output", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "classify":
            with Router() as router:
                task = router.classify(args.prompt)
                comp = router.estimate_complexity(args.prompt, task=task.category)
                print(
                    json.dumps(
                        {
                            "task": task.model_dump(mode="json"),
                            "complexity": comp.model_dump(mode="json"),
                        },
                        indent=2,
                    )
                )
            return 0

        if args.command == "models":
            with load_router_from_config(args.config) as router:
                hw = router.detect_hardware()
                print(
                    json.dumps(
                        {
                            "hardware": hw.model_dump(mode="json"),
                            "models": router.registry.summary(),
                        },
                        indent=2,
                    )
                )
            return 0

        if args.command == "inspect":
            with load_router_from_config(args.config, policy=args.policy) as router:
                dec = router.inspect_decision(args.prompt, policy=args.policy)
                print(json.dumps(dec.model_dump(mode="json"), indent=2))
            return 0

        if args.command == "generate":
            with load_router_from_config(args.config, policy=args.policy) as router:
                res = router.generate(
                    args.prompt,
                    policy=args.policy,
                    max_new_tokens=args.max_tokens,
                    cascade=args.cascade,
                    cascade_config=CascadeConfig() if args.cascade else None,
                )
                print(json.dumps(res.model_dump(mode="json"), indent=2))
            return 0

        if args.command == "profile":
            with load_router_from_config(args.config) as router:
                profiles = router.profile_models()
                out = [p.model_dump(mode="json") for p in profiles]
                if args.output:
                    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
                print(json.dumps(out, indent=2))
            return 0

        if args.command in {"benchmark", "compare"}:
            items = _default_cli_benchmark_items()
            if getattr(args, "dataset", None):
                raw_ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
                items = [BenchmarkItem.model_validate(x) for x in raw_ds]

            with load_router_from_config(args.config) as router:
                runner = BenchmarkRunner(router)
                if args.command == "benchmark":
                    summary, _ = runner.evaluate_strategy(
                        args.policy, items, policy=args.policy
                    )
                    payload = summary.model_dump(mode="json")
                else:
                    pol_names = [p.strip() for p in args.policies.split(",") if p.strip()]
                    summaries = []
                    for p in pol_names:
                        s, _ = runner.evaluate_strategy(p, items, policy=p)
                        summaries.append(s)
                    payload = {
                        "pareto_frontier": compute_pareto_frontier(summaries),
                        "strategies": [s.model_dump(mode="json") for s in summaries],
                    }
                if args.output:
                    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(json.dumps(payload, indent=2))
            return 0

    except PromptRouteError as exc:
        print(f"PromptRoute error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"CLI error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
