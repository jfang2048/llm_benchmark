#!/usr/bin/env python3
"""Validate canonical NVIDIA A100 (80GB) >=32B benchmark configuration and data."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "configs" / "models.json"
BENCHMARK = ROOT / "configs" / "benchmark.json"
TASKS = ROOT / "configs" / "tasks.jsonl"
CURRENT = ROOT / "results" / "current" / "a100-80gb"

errors = []


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as e:
        errors.append(f"{path}: invalid JSON: {e}")
        return None


def main():
    models = load_json(MODELS)
    bench = load_json(BENCHMARK)
    cohorts = set()

    if models is not None:
        cohorts = set(models.get("cohorts", {}).keys())
        items = models.get("models", [])
        if not items:
            errors.append("models.json: no models configured")
        ids = [m.get("id") for m in items]
        arms = [m.get("arm") for m in items]
        if len(ids) != len(set(ids)):
            errors.append("models.json: duplicate model ids")
        if len(arms) != len(set(arms)):
            errors.append("models.json: duplicate model arms")
        for m in items:
            mid = m.get("id")
            for req in ("id", "arm", "display_name", "cohort", "hf_repo", "upstream_repo",
                        "quantization", "load_mode", "compute_dtype", "license"):
                if not m.get(req):
                    errors.append(f"models.json: model {mid} missing '{req}'")
            if m.get("cohort") not in cohorts:
                errors.append(f"models.json: model {mid} unknown cohort '{m.get('cohort')}'")
            pc = m.get("actual_parameter_count")
            if not isinstance(pc, int) or pc < 30_000_000_000:
                errors.append(f"models.json: model {mid} must have integer actual_parameter_count >= 30B (got {pc})")
            if "enabled" not in m or "primary" not in m:
                errors.append(f"models.json: model {mid} missing enabled/primary booleans")

    defined_profiles = set()
    if bench is not None:
        bc = bench.get("batch_capacity", {})
        if not isinstance(bc.get("isl"), int) or not isinstance(bc.get("osl"), int):
            errors.append("benchmark.json: batch_capacity missing integer isl/osl")
        if not bc.get("batch_sizes"):
            errors.append("benchmark.json: batch_capacity missing batch_sizes")
        sp = bench.get("shape_profiles", {})
        order = sp.get("order", [])
        profiles = sp.get("profiles", {})
        if sorted(order) != sorted(profiles.keys()):
            errors.append("benchmark.json: shape_profiles.order does not match profiles keys")
        for name, p in profiles.items():
            defined_profiles.add(name)
            if not isinstance(p.get("isl"), int) or not isinstance(p.get("osl"), int):
                errors.append(f"benchmark.json: profile '{name}' missing integer isl/osl")

    if not TASKS.exists():
        errors.append("configs/tasks.jsonl: missing")
    else:
        t_ids = []
        valid_cats = {"json_extraction", "code_generation", "math_reasoning", "instruction_following"}
        for idx, ln in enumerate(TASKS.read_text(encoding="utf-8").splitlines(), 1):
            if not ln.strip():
                continue
            try:
                t = json.loads(ln)
            except Exception as e:
                errors.append(f"tasks.jsonl:{idx}: invalid JSON: {e}")
                continue
            t_ids.append(t.get("id"))
            if t.get("category") not in valid_cats:
                errors.append(f"tasks.jsonl:{idx}: invalid category {t.get('category')}")
            if not t.get("prompt") or not isinstance(t.get("verifier"), dict):
                errors.append(f"tasks.jsonl:{idx}: missing prompt or verifier")
        if len(t_ids) != len(set(t_ids)):
            errors.append("tasks.jsonl: duplicate task ids")

    shape_tsv = CURRENT / "shape_aggregate.tsv"
    if shape_tsv.exists():
        with shape_tsv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                prof = r.get("profile")
                if prof not in defined_profiles:
                    errors.append(f"shape_aggregate.tsv references undefined profile '{prof}'")

    if errors:
        print("config validation FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print("config validation PASSED")
    print(f"  >=32B model arms: {len(models['models'])} (cohorts: {', '.join(sorted(cohorts))})")
    print(f"  shape profiles:   {', '.join(sorted(defined_profiles))}")


if __name__ == "__main__":
    main()
