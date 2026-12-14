"""Reproducible real-model benchmark runner for PromptRoute using local llama.cpp."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from benchmarks.dataset import get_benchmark_dataset, get_split

from promptroute import (
    BenchmarkRunner,
    CascadeConfig,
    ConfidenceCalibrator,
    DeviceType,
    HardwareDetector,
    HybridTaskClassifier,
    LearnedRoutingPolicy,
    LearnedTrainingSample,
    LlamaCppServerBackend,
    ModelConfig,
    Router,
    RouterConfig,
    RuleBasedTaskClassifier,
    SklearnTaskClassifier,
    StrategyBenchmarkSummary,
    TaskCategory,
    brier_score,
    check_split_leakage,
    compute_oracle_reference,
    compute_pareto_frontier,
    expected_calibration_error,
)
from promptroute.benchmark import ItemRunRecord, evaluate_item_response
from promptroute.types import ValidationStatus

ROOT = Path(__file__).resolve().parents[1]
SERVER_BIN = ROOT / ".runtime" / "llama-cuda" / "llama-server.exe"
MODEL_15B = ROOT.parent / ".tools" / "test_models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_3B = ROOT.parent / ".tools" / "test_models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
RESULTS_DIR = ROOT / "benchmarks" / "results"
ASSETS_DIR = ROOT / "docs" / "assets"


def _make_15b_cuda() -> LlamaCppServerBackend:
    return LlamaCppServerBackend(
        "qwen2.5-1.5b-instruct",
        server_binary=SERVER_BIN,
        model_path=MODEL_15B,
        n_gpu_layers=-1,
        ctx_size=2048,
        device=DeviceType.CUDA,
        measure_ttft=True,
    )


def _make_15b_cpu() -> LlamaCppServerBackend:
    return LlamaCppServerBackend(
        "qwen2.5-1.5b-instruct-cpu",
        server_binary=SERVER_BIN,
        model_path=MODEL_15B,
        n_gpu_layers=0,
        ctx_size=2048,
        threads=8,
        device=DeviceType.CPU,
        measure_ttft=True,
    )


def _make_3b_cuda() -> LlamaCppServerBackend:
    return LlamaCppServerBackend(
        "qwen2.5-3b-instruct",
        server_binary=SERVER_BIN,
        model_path=MODEL_3B,
        n_gpu_layers=-1,
        ctx_size=2048,
        device=DeviceType.CUDA,
        measure_ttft=True,
    )


def _register_cuda_pair(router: Router) -> None:
    router.register_model(
        ModelConfig(
            name="qwen2.5-1.5b-cuda",
            backend=_make_15b_cuda(),
            family="Qwen2.5",
            version="2.5",
            parameter_count="1.5B",
            parameters_b=1.5,
            quantization="Q4_K_M",
            context_window=2048,
            estimated_memory_mb=1300.0,
            estimated_vram_mb=1400.0,
            device_type=DeviceType.CUDA,
            quality_prior=0.68,
            expected_latency_ms=260.0,
        )
    )
    router.register_model(
        ModelConfig(
            name="qwen2.5-3b-cuda",
            backend=_make_3b_cuda(),
            family="Qwen2.5",
            version="2.5",
            parameter_count="3B",
            parameters_b=3.0,
            quantization="Q4_K_M",
            context_window=2048,
            estimated_memory_mb=2400.0,
            estimated_vram_mb=2500.0,
            device_type=DeviceType.CUDA,
            quality_prior=0.88,
            expected_latency_ms=520.0,
        )
    )


def _generate_charts(
    summaries: list[StrategyBenchmarkSummary],
    frontier: list[str],
    assets_dir: Path,
) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Quality vs Latency Pareto Trade-Off
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=160)
    non_oracle = [s for s in summaries if not s.is_theoretical_oracle]
    oracle = next((s for s in summaries if s.is_theoretical_oracle), None)

    offsets: dict[str, tuple[int, int]] = {
        "complexity_based": (-30, -24),
        "always_small_1.5b": (-28, 22),
        "learned_experimental": (26, -24),
        "model_cascade": (26, 20),
        "hybrid_balanced": (34, -2),
        "always_large_3b": (10, 6),
        "task_based": (10, 5),
        "round_robin": (-45, 10),
    }

    for s in non_oracle:
        is_pareto = s.strategy_name in frontier
        color = "#0284c7" if is_pareto else "#64748b"
        marker = "D" if is_pareto else "o"
        ax.scatter(
            s.mean_latency_ms,
            s.overall_accuracy * 100.0,
            s=110 if is_pareto else 80,
            color=color,
            marker=marker,
            zorder=4,
            edgecolors="#0f172a",
            linewidths=0.8,
        )
        dx, dy = offsets.get(s.strategy_name, (6, 5))
        ax.annotate(
            s.strategy_name,
            (s.mean_latency_ms, s.overall_accuracy * 100.0),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            fontweight="bold" if is_pareto else "normal",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6} if abs(dy) > 10 else None,
        )

    pareto_pts = sorted(
        [s for s in non_oracle if s.strategy_name in frontier],
        key=lambda x: x.mean_latency_ms,
    )
    if len(pareto_pts) >= 2:
        ax.plot(
            [p.mean_latency_ms for p in pareto_pts],
            [p.overall_accuracy * 100.0 for p in pareto_pts],
            linestyle="--",
            color="#0284c7",
            linewidth=1.5,
            label="Pareto Frontier (Empirical)",
        )

    if oracle is not None:
        ax.scatter(
            oracle.mean_latency_ms,
            oracle.overall_accuracy * 100.0,
            s=140,
            color="#16a34a",
            marker="*",
            zorder=5,
            label="Retrospective Oracle (Theoretical)",
        )

    ax.set_title("PromptRoute Quality–Latency Trade-Off (Held-Out Test Split, Real Local LLMs)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Mean End-to-End Latency per Request (ms, incl. switching)", fontsize=10)
    ax.set_ylabel("Overall Verifiable Accuracy (%)", fontsize=10)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(assets_dir / "pareto_tradeoff.png")
    plt.close(fig)

    # 2. Per-Task Accuracy Comparison
    focus_names = ["always_small_1.5b", "always_large_3b", "hybrid_balanced", "model_cascade"]
    selected_sums = [s for s in summaries if s.strategy_name in focus_names]
    if selected_sums:
        tasks = sorted(selected_sums[0].per_task_accuracy.keys())
        x = np.arange(len(tasks))
        width = 0.19
        fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
        palette = ["#38bdf8", "#0369a1", "#22c55e", "#f59e0b"]
        for i, s in enumerate(selected_sums):
            vals = [s.per_task_accuracy.get(t, 0.0) * 100.0 for t in tasks]
            ax.bar(
                x + (i - (len(selected_sums) - 1) / 2) * width,
                vals,
                width,
                label=s.strategy_name,
                color=palette[i % len(palette)],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("_", "\n") for t in tasks], fontsize=8.5)
        ax.set_ylabel("Accuracy (%)", fontsize=10)
        ax.set_ylim(0, 120)
        ax.set_title("Per-Task Accuracy by Strategy (Qwen2.5-1.5B vs 3B vs Hybrid vs Cascade)", fontsize=11.5, fontweight="bold")
        ax.legend(loc="upper center", ncol=4, frameon=True)
        plt.tight_layout()
        fig.savefig(assets_dir / "per_task_accuracy.png")
        plt.close(fig)

    # 3. Latency & Switching Overhead Breakdown
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=160)
    names = [s.strategy_name for s in non_oracle]
    mean_switch = [s.total_model_switching_overhead_ms / max(s.sample_count, 1) for s in non_oracle]
    mean_infer = [max(0.0, s.mean_latency_ms - sw) for s, sw in zip(non_oracle, mean_switch, strict=True)]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, mean_infer, color="#0ea5e9", label="Mean Inference Latency (ms)")
    ax.barh(y_pos, mean_switch, left=mean_infer, color="#f97316", label="Mean Model-Switching Overhead (ms)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Milliseconds per Request", fontsize=10)
    ax.set_title("Mean Inference Latency vs. VRAM Model-Switching Overhead", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(assets_dir / "latency_overhead.png")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = get_benchmark_dataset()
    cls_train = get_split("classifier_train")
    router_train = get_split("router_train")
    val_split = get_split("validation")
    test_split = get_split("test")

    # 1. Leakage check
    all_train_prompts = [i.prompt for i in cls_train + router_train + val_split]
    test_prompts = [i.prompt for i in test_split]
    check_split_leakage(all_train_prompts, test_prompts, similarity_threshold=0.85)

    # 2. Task classification accuracy & macro F1 on held-out test split
    rule_clf = RuleBasedTaskClassifier()
    rule_preds = [rule_clf.classify(i.prompt).category.value for i in test_split]
    test_labels = [i.task_category.value for i in test_split]
    from sklearn.metrics import accuracy_score, f1_score

    rule_metrics = {
        "classifier": "rule_based",
        "accuracy": round(float(accuracy_score(test_labels, rule_preds)), 4),
        "macro_f1": round(float(f1_score(test_labels, rule_preds, average="macro", zero_division=0)), 4),
        "sample_count": len(test_split),
    }

    sklearn_results: dict[str, Any] = {}
    train_cls_items = cls_train + router_train
    best_ml: SklearnTaskClassifier | None = None
    for algo in ("logistic_regression", "linear_svm", "naive_bayes"):
        clf = SklearnTaskClassifier(algorithm=algo)  # type: ignore[arg-type]
        clf.fit([i.prompt for i in train_cls_items], [i.task_category for i in train_cls_items])
        ev = clf.evaluate([i.prompt for i in test_split], [i.task_category for i in test_split])
        sklearn_results[algo] = {
            "accuracy": ev["accuracy"],
            "macro_f1": ev["macro_f1"],
            "sample_count": ev["sample_count"],
        }
        if algo == "logistic_regression":
            best_ml = clf

    hybrid_clf = HybridTaskClassifier(rule_clf, best_ml)
    hybrid_preds = [hybrid_clf.classify(i.prompt).category.value for i in test_split]
    hybrid_cls_metrics = {
        "classifier": "hybrid_rule_plus_logreg",
        "accuracy": round(float(accuracy_score(test_labels, hybrid_preds)), 4),
        "macro_f1": round(float(f1_score(test_labels, hybrid_preds, average="macro", zero_division=0)), 4),
        "sample_count": len(test_split),
    }

    # 3. Hardware snapshot + CPU vs GPU Profiling
    hw = HardwareDetector().detect()
    with Router(
        config=RouterConfig(policy="balanced", max_loaded_gpu_models=1),
        profile_store_path=RESULTS_DIR / "profiles.sqlite",
    ) as prof_router:
        prof_router.register_model(
            ModelConfig(
                name="qwen2.5-1.5b-cpu",
                backend=_make_15b_cpu(),
                family="Qwen2.5",
                version="2.5",
                parameter_count="1.5B",
                parameters_b=1.5,
                quantization="Q4_K_M",
                estimated_memory_mb=1300.0,
                device_type=DeviceType.CPU,
            )
        )
        _register_cuda_pair(prof_router)
        profiles = prof_router.profile_models(max_new_tokens=96)
        prof_router.profile_store.export_json(RESULTS_DIR / "profiles.json")
        profiles_dump = [p.model_dump(mode="json") for p in profiles]

    # 4. Train Router History & Learned Router on router_train + validation (disjoint from test)
    learned_samples: list[LearnedTrainingSample] = []
    cal_raw: list[float] = []
    cal_y: list[int] = []
    task_history_records: dict[str, dict[str, tuple[int, int]]] = {
        "qwen2.5-1.5b-cuda": {},
        "qwen2.5-3b-cuda": {},
    }

    with Router(
        config=RouterConfig(policy="fixed", max_loaded_gpu_models=1),
        sklearn_classifier=best_ml,
    ) as train_router:
        _register_cuda_pair(train_router)
        for model_name in ("qwen2.5-1.5b-cuda", "qwen2.5-3b-cuda"):
            for item in router_train + val_split:
                res = train_router.generate(
                    item.prompt,
                    policy="fixed",
                    preferred_model=model_name,
                    max_new_tokens=200,
                    temperature=0.0,
                )
                val_res, _ = evaluate_item_response(item, res.text)
                ok = val_res.status == ValidationStatus.PASSED
                if item.split == "router_train":
                    rec = train_router.registry.get_record(model_name)
                    tkey = item.task_category.value
                    prev_ok, prev_n = task_history_records[model_name].get(tkey, (0, 0))
                    task_history_records[model_name][tkey] = (
                        prev_ok + (1 if ok else 0),
                        prev_n + 1,
                    )
                    learned_samples.append(
                        LearnedTrainingSample(
                            prompt=item.prompt,
                            task_category=item.task_category,
                            complexity=res.decision.estimated_complexity,
                            model_name=model_name,
                            model_parameters_b=rec.declared.parameters_b or 1.5,
                            model_memory_mb=rec.declared.estimated_memory_mb,
                            model_quality_prior=rec.declared.quality_prior,
                            historical_task_rate=rec.declared.quality_prior,
                            historical_latency_ms=res.latency_ms,
                            success=ok,
                            observed_latency_ms=res.latency_ms,
                        )
                    )
                else:
                    if res.confidence is not None:
                        cal_raw.append(res.confidence.score)
                        cal_y.append(1 if ok else 0)

    learned_policy = LearnedRoutingPolicy(min_samples_non_experimental=80)
    learned_policy.fit(learned_samples, held_out_test_prompts=test_prompts)
    learned_policy.save_json(RESULTS_DIR / "learned_router.json")

    calibrator: ConfidenceCalibrator | None = None
    cal_summary: dict[str, Any] = {"fitted": False}
    if len(cal_raw) >= 10 and len(set(cal_y)) == 2:
        calibrator = ConfidenceCalibrator().fit(cal_raw, cal_y)
        cal_probs = [calibrator.calibrate(s) for s in cal_raw]
        cal_summary = {
            "fitted": True,
            "val_samples": len(cal_raw),
            "val_brier_before": round(brier_score(cal_raw, cal_y), 4),
            "val_brier_after": round(brier_score(cal_probs, cal_y), 4),
            "val_ece_before": round(expected_calibration_error(cal_raw, cal_y, n_bins=5), 4),
            "val_ece_after": round(expected_calibration_error(cal_probs, cal_y, n_bins=5), 4),
        }

    # 5. Evaluate all routing strategies live on held-out test split (48 prompts)
    summaries: list[StrategyBenchmarkSummary] = []
    per_model_runs: dict[str, dict[str, ItemRunRecord]] = {}

    def _seed_router_history(r: Router) -> None:
        for m_name, tdict in task_history_records.items():
            for t_str, (ok_cnt, n_cnt) in tdict.items():
                for idx in range(n_cnt):
                    r.registry.record_task_outcome(m_name, TaskCategory(t_str), idx < ok_cnt)
        # Seed empirical mean latency from profiles so routing policies see real speeds
        for prof in profiles_dump:
            if prof["model_name"] in r.registry:
                r.registry.record_inference_measurement(
                    prof["model_name"],
                    latency_ms=float(prof["mean_latency_ms"]),
                    throughput_tps=prof.get("tokens_per_second"),
                    ttft_ms=prof.get("ttft_ms"),
                )

    strategy_specs: list[tuple[str, str, str | None, bool]] = [
        ("always_small_1.5b", "fixed", "qwen2.5-1.5b-cuda", False),
        ("always_large_3b", "fixed", "qwen2.5-3b-cuda", False),
        ("round_robin", "round_robin", None, False),
        ("task_based", "task_based", None, False),
        ("complexity_based", "complexity_based", None, False),
        ("hybrid_balanced", "hybrid", None, False),
        ("learned_experimental", "learned", None, False),
        ("model_cascade", "speed_first", None, True),
    ]

    t_bench_start = time.perf_counter()
    for strat_name, policy_name, pref_model, use_cascade in strategy_specs:
        with Router(
            config=RouterConfig(
                policy=policy_name,
                max_loaded_gpu_models=1,
                fallback_model="qwen2.5-3b-cuda",
            ),
            sklearn_classifier=best_ml,
        ) as r:
            _register_cuda_pair(r)
            _seed_router_history(r)
            r.register_policy("learned", learned_policy)
            runner = BenchmarkRunner(r)
            summary, runs = runner.evaluate_strategy(
                strat_name,
                test_split,
                policy=policy_name,
                preferred_model=pref_model,
                cascade=use_cascade,
                cascade_config=CascadeConfig(
                    cascade_order=["qwen2.5-1.5b-cuda", "qwen2.5-3b-cuda"],
                    max_escalations=1,
                    max_token_budget=512,
                    fallback_model="qwen2.5-3b-cuda",
                )
                if use_cascade
                else None,
                max_new_tokens=200,
                temperature=0.0,
            )
            summaries.append(summary)
            if strat_name in {"always_small_1.5b", "always_large_3b"}:
                per_model_runs[strat_name] = {run.item_id: run for run in runs}

    oracle = compute_oracle_reference(per_model_runs, test_split)
    summaries.append(oracle)
    frontier = compute_pareto_frontier(summaries)

    total_bench_s = round(time.perf_counter() - t_bench_start, 2)

    _generate_charts(summaries, frontier, ASSETS_DIR)

    report = {
        "hardware": hw.model_dump(mode="json"),
        "dataset": {
            "total_prompts": len(dataset),
            "classifier_train": len(cls_train),
            "router_train": len(router_train),
            "validation": len(val_split),
            "test": len(test_split),
            "leakage_verified_clean": True,
        },
        "task_classification": {
            "rule_based": rule_metrics,
            "sklearn": sklearn_results,
            "hybrid": hybrid_cls_metrics,
        },
        "profiles": profiles_dump,
        "learned_router": {
            "train_samples": len(learned_samples),
            "experimental": learned_policy.is_experimental,
        },
        "confidence_calibration": cal_summary,
        "pareto_frontier": frontier,
        "total_benchmark_wall_seconds": total_bench_s,
        "strategies": [s.model_dump(mode="json") for s in summaries],
    }

    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Benchmark completed in {total_bench_s}s. Saved to {RESULTS_DIR / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
