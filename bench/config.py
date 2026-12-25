"""Canonical configuration loader for the NVIDIA A100 (80GB) >=32B benchmark."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_PATH = ROOT / "configs" / "models.json"
BENCHMARK_PATH = ROOT / "configs" / "benchmark.json"
TASKS_PATH = ROOT / "configs" / "tasks.jsonl"


def load_models_config():
    return json.loads(MODELS_PATH.read_text(encoding="utf-8"))


def load_benchmark_config():
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def cohorts():
    return load_models_config().get("cohorts", {})


def models(enabled_only=True, cohort=None):
    items = load_models_config().get("models", [])
    out = []
    for m in items:
        if enabled_only and not m.get("enabled", True):
            continue
        if cohort and m.get("cohort") != cohort:
            continue
        out.append(m)
    return out


def model_by_arm(arm):
    for m in load_models_config().get("models", []):
        if m.get("arm") == arm or m.get("id") == arm:
            return m
    raise KeyError(f"Unknown model arm: {arm}")


def load_tasks(path=None):
    p = Path(path) if path else TASKS_PATH
    tasks = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            tasks.append(json.loads(line))
    return tasks
