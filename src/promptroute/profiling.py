"""Model profiling suite with SQLite/JSON storage, CPU/GPU separation, and version invalidation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from pydantic import BaseModel, Field

from promptroute.hardware import ModelLifecycleManager, query_vram_used_mb
from promptroute.registry import ModelRegistry
from promptroute.types import DeviceType, ModelRecord, ValidationStatus
from promptroute.validation import JsonSyntaxValidator, ResponseValidator


def compute_model_fingerprint(record: ModelRecord) -> str:
    """Compute a stable fingerprint for version/quantization/runtime invalidation."""
    raw = "|".join(
        [
            record.name,
            record.declared.version,
            record.declared.quantization,
            record.backend_type.value,
            record.device_type.value,
            record.runtime_version,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ModelProfileRecord(BaseModel):
    """Empirical profiling report for a single model on a specific device."""

    model_name: str
    device_type: DeviceType
    model_version: str
    quantization: str
    backend_type: str
    runtime_version: str
    fingerprint: str
    sample_count: int
    load_time_ms: float | None = None
    ttft_ms: float | None = None
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    tokens_per_second: float | None = None
    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    task_accuracy: float | None = None
    structured_output_validity: float | None = None
    completion_rate: float = 1.0
    per_task_accuracy: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProfileStore:
    """SQLite and JSON persistence for model profiles (separated by CPU vs GPU)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_profiles (
                model_name TEXT NOT NULL,
                device_type TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (model_name, device_type)
            )
            """
        )
        self._conn.commit()

    def save(self, profile: ModelProfileRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO model_profiles (model_name, device_type, fingerprint, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(model_name, device_type) DO UPDATE SET
                fingerprint = excluded.fingerprint,
                payload_json = excluded.payload_json,
                created_at = excluded.created_at
            """,
            (
                profile.model_name,
                profile.device_type.value,
                profile.fingerprint,
                profile.model_dump_json(),
                profile.created_at.isoformat(),
            ),
        )
        self._conn.commit()

    def get(self, model_name: str, device_type: DeviceType) -> ModelProfileRecord | None:
        cur = self._conn.execute(
            "SELECT payload_json FROM model_profiles WHERE model_name = ? AND device_type = ?",
            (model_name, device_type.value),
        )
        row = cur.fetchone()
        if not row:
            return None
        return ModelProfileRecord.model_validate_json(row[0])

    def list_all(self) -> list[ModelProfileRecord]:
        cur = self._conn.execute("SELECT payload_json FROM model_profiles ORDER BY model_name, device_type")
        return [ModelProfileRecord.model_validate_json(r[0]) for r in cur.fetchall()]

    def is_valid(self, record: ModelRecord) -> bool:
        """Return True only if a stored profile exists for this device AND fingerprint matches."""
        stored = self.get(record.name, record.device_type)
        if stored is None:
            return False
        return stored.fingerprint == compute_model_fingerprint(record)

    def export_json(self, path: str | Path) -> Path:
        out = Path(path)
        data = [p.model_dump(mode="json") for p in self.list_all()]
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return out

    def close(self) -> None:
        self._conn.close()


DEFAULT_PROFILING_PROMPTS: list[dict[str, Any]] = [
    {
        "prompt": "Answer with one city name: What is the capital of France?",
        "task": "general_qa",
        "expected_substring": "paris",
    },
    {
        "prompt": "Compute 18 * 7. Respond with the final numeric answer only.",
        "task": "mathematical_reasoning",
        "expected_substring": "126",
    },
    {
        "prompt": 'Return a valid JSON object with keys "language" and "paradigm" for Python.',
        "task": "structured_json",
        "json_check": True,
    },
    {
        "prompt": "Classify the sentiment as Positive or Negative: 'The battery lasted all week and setup took two minutes.'",
        "task": "text_classification",
        "expected_substring": "positive",
    },
]


class ModelProfiler:
    """Run controlled profiling suites across registered models."""

    def __init__(
        self,
        registry: ModelRegistry,
        lifecycle: ModelLifecycleManager,
        store: ProfileStore | None = None,
    ) -> None:
        self.registry = registry
        self.lifecycle = lifecycle
        self.store = store or ProfileStore()

    def profile_model(
        self,
        model_name: str,
        *,
        prompts: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 96,
        timeout_s: float = 60.0,
    ) -> ModelProfileRecord:
        """Profile a single registered model and persist CPU/GPU measurements."""
        entry = self.registry.get(model_name)
        record = entry.record
        backend = entry.backend

        # Measure cold load time explicitly when supported
        if backend.capabilities.supports_load_unload and backend.is_loaded:
            backend.unload()
        load_ms = self.lifecycle.prepare_model(model_name)

        suite = prompts or DEFAULT_PROFILING_PROMPTS
        latencies: list[float] = []
        ttfts: list[float] = []
        tps_list: list[float] = []
        ram_samples: list[float] = []
        vram_samples: list[float] = []
        completed_count = 0
        eval_hits = 0
        eval_total = 0
        json_hits = 0
        json_total = 0
        per_task_hits: dict[str, list[bool]] = {}
        json_validator = JsonSyntaxValidator()
        proc = psutil.Process()

        for item in suite:
            prompt_text = str(item["prompt"])
            task_key = str(item.get("task", "unknown"))
            try:
                resp = backend.generate(
                    prompt_text,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    timeout_s=timeout_s,
                )
                completed_count += 1
                latencies.append(resp.latency_ms)
                if resp.ttft_ms is not None:
                    ttfts.append(resp.ttft_ms)
                if resp.tokens_per_second is not None:
                    tps_list.append(resp.tokens_per_second)

                ram_mb = proc.memory_info().rss / (1024 * 1024)
                ram_samples.append(ram_mb)
                if record.device_type == DeviceType.CUDA:
                    vram = query_vram_used_mb()
                    if vram is not None:
                        vram_samples.append(vram)

                if item.get("json_check"):
                    json_total += 1
                    jres = json_validator.validate(resp.text)
                    ok = jres.status == ValidationStatus.PASSED
                    if ok:
                        json_hits += 1
                    per_task_hits.setdefault(task_key, []).append(ok)
                elif "validator" in item and isinstance(item["validator"], ResponseValidator):
                    eval_total += 1
                    vres = item["validator"].validate(resp.text)
                    ok = vres.status == ValidationStatus.PASSED
                    if ok:
                        eval_hits += 1
                    per_task_hits.setdefault(task_key, []).append(ok)
                elif "expected_substring" in item:
                    eval_total += 1
                    ok = str(item["expected_substring"]).lower() in resp.text.lower()
                    if ok:
                        eval_hits += 1
                    per_task_hits.setdefault(task_key, []).append(ok)
            except Exception:
                per_task_hits.setdefault(task_key, []).append(False)

        mean_lat = float(np.mean(latencies)) if latencies else 0.0
        p50_lat = float(np.percentile(latencies, 50)) if latencies else 0.0
        p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
        mean_ttft = float(np.mean(ttfts)) if ttfts else None
        mean_tps = float(np.mean(tps_list)) if tps_list else None
        peak_ram = max(ram_samples) if ram_samples else None
        peak_vram = max(vram_samples) if vram_samples else None
        task_acc = (eval_hits / eval_total) if eval_total > 0 else None
        json_rate = (json_hits / json_total) if json_total > 0 else None
        comp_rate = completed_count / max(len(suite), 1)
        per_task_acc = {
            k: round(sum(1 for x in vals if x) / len(vals), 4)
            for k, vals in per_task_hits.items()
            if vals
        }

        self.registry.record_inference_measurement(
            model_name,
            latency_ms=mean_lat,
            throughput_tps=mean_tps,
            ttft_ms=mean_ttft,
            load_time_ms=load_ms if load_ms > 0 else None,
            peak_ram_mb=peak_ram,
            peak_vram_mb=peak_vram,
            completed=comp_rate > 0,
        )

        profile = ModelProfileRecord(
            model_name=model_name,
            device_type=record.device_type,
            model_version=record.declared.version,
            quantization=record.declared.quantization,
            backend_type=record.backend_type.value,
            runtime_version=record.runtime_version,
            fingerprint=compute_model_fingerprint(record),
            sample_count=len(suite),
            load_time_ms=round(load_ms, 2) if load_ms > 0 else None,
            ttft_ms=round(mean_ttft, 2) if mean_ttft is not None else None,
            mean_latency_ms=round(mean_lat, 2),
            p50_latency_ms=round(p50_lat, 2),
            p95_latency_ms=round(p95_lat, 2),
            tokens_per_second=round(mean_tps, 2) if mean_tps is not None else None,
            peak_ram_mb=round(peak_ram, 2) if peak_ram is not None else None,
            peak_vram_mb=round(peak_vram, 2) if peak_vram is not None else None,
            task_accuracy=round(task_acc, 4) if task_acc is not None else None,
            structured_output_validity=round(json_rate, 4) if json_rate is not None else None,
            completion_rate=round(comp_rate, 4),
            per_task_accuracy=per_task_acc,
        )
        self.store.save(profile)
        return profile
