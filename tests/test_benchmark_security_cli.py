"""Tests for benchmark metrics, Oracle reference, security limits, async generation, and CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from benchmarks.dataset import get_benchmark_dataset, get_split

from promptroute import (
    MockBackend,
    ModelConfig,
    Router,
    RouterConfig,
    SecurityError,
    TaskCategory,
    check_split_leakage,
    compute_oracle_reference,
    compute_pareto_frontier,
)
from promptroute.benchmark import ItemRunRecord, summarize_strategy_runs
from promptroute.cli import main as cli_main
from promptroute.security import load_safe_config


def test_dataset_has_at_least_80_prompts_and_no_split_leakage() -> None:
    ds = get_benchmark_dataset()
    assert len(ds) >= 80
    train_p = [i.prompt for i in get_split("classifier_train") + get_split("router_train")]
    test_p = [i.prompt for i in get_split("test")]
    assert len(test_p) >= 40
    assert check_split_leakage(train_p, test_p, similarity_threshold=0.85) == []


def test_oracle_and_pareto_and_benchmark_metrics() -> None:
    items = get_split("test")[:6]
    per_model = {
        "small": {
            items[0].id: ItemRunRecord(item_id=items[0].id, task_category=items[0].task_category, selected_model="small", passed=True, latency_ms=20.0),
            items[1].id: ItemRunRecord(item_id=items[1].id, task_category=items[1].task_category, selected_model="small", passed=False, latency_ms=25.0),
        },
        "large": {
            items[0].id: ItemRunRecord(item_id=items[0].id, task_category=items[0].task_category, selected_model="large", passed=True, latency_ms=90.0),
            items[1].id: ItemRunRecord(item_id=items[1].id, task_category=items[1].task_category, selected_model="large", passed=True, latency_ms=100.0),
        },
    }
    oracle = compute_oracle_reference(per_model, items[:2])
    assert oracle.is_theoretical_oracle is True
    assert oracle.overall_accuracy == 1.0
    # Oracle picks small (20ms) for item 0 and large (100ms) for item 1 -> mean 60ms
    assert oracle.mean_latency_ms == 60.0

    s_fast = summarize_strategy_runs("fast", list(per_model["small"].values()))
    s_acc = summarize_strategy_runs("accurate", list(per_model["large"].values()))
    frontier = compute_pareto_frontier([s_fast, s_acc, oracle])
    assert set(frontier) == {"fast", "accurate"}


def test_security_limits_and_async_generation(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.py"
    bad_cfg.write_text("import os\n", encoding="utf-8")
    with pytest.raises(SecurityError):
        load_safe_config(bad_cfg)

    with Router(config=RouterConfig(max_prompt_chars=20, enable_hardware_awareness=False)) as r:
        r.register_model(ModelConfig(name="m", backend=MockBackend("m", default_response="ok")))
        with pytest.raises(SecurityError):
            r.generate("A" * 50)

        res = asyncio.run(r.agenerate("Hello?"))
        assert res.text.startswith("ok")


def test_cli_commands_and_runner(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["classify", "Compute 12 + 8"]) == 0
    cls_out = json.loads(capsys.readouterr().out)
    assert cls_out["task"]["category"] == TaskCategory.MATHEMATICAL_REASONING.value

    assert cli_main(["models"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    assert len(models_out["models"]) == 2

    assert cli_main(["inspect", "What is the capital of Spain?"]) == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert "selected_model" in ins_out

    assert cli_main(["generate", "What is the capital of Spain?"]) == 0
    gen_out = json.loads(capsys.readouterr().out)
    assert "text" in gen_out

    assert cli_main(["profile"]) == 0
    capsys.readouterr()

    cmp_file = tmp_path / "cmp.json"
    assert cli_main(["compare", "--policies", "round_robin,hybrid", "--output", str(cmp_file)]) == 0
    assert cmp_file.exists()
    capsys.readouterr()

    # Also test BenchmarkRunner directly with TOML example
    assert cli_main(["models", "--config", "examples/models_example.toml"]) == 0
    toml_out = json.loads(capsys.readouterr().out)
    assert toml_out["models"][0]["name"] == "qwen2.5-1.5b-mock"

    from promptroute import BenchmarkRunner

    with Router(config=RouterConfig(enable_hardware_awareness=False)) as r:
        r.register_model(ModelConfig(name="s", backend=MockBackend("s", default_response="Tokyo")))
        runner = BenchmarkRunner(r)
        s, _ = runner.evaluate_strategy("fixed", get_split("test")[:2], policy="fixed")
        assert s.sample_count == 2
