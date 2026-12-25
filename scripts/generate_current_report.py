#!/usr/bin/env python3
"""Generate the NVIDIA A100 (80GB) >=32B interactive dashboard, JSON dataset, and figures.

Reads:
  - configs/models.json
  - configs/benchmark.json
  - results/current/a100-80gb/*.tsv + manifest.json

Writes:
  - docs/data/current.json
  - docs/index.html
  - docs/assets/figures/*.svg + *.png
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench import config  # noqa: E402
from current_figures import generate_all_figures  # noqa: E402

RESULT_DIR = ROOT / "results" / "current" / "a100-80gb"
DOCS_DIR = ROOT / "docs"
DATA_PATH = DOCS_DIR / "data" / "current.json"
FIG_DIR = DOCS_DIR / "assets" / "figures"
PLOTLY_JS = DOCS_DIR / "assets" / "plotly.min.js"


def _load_tsv(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _cast_row(row, int_keys=(), float_keys=()):
    out = dict(row)
    for k in int_keys:
        if k in out and out[k] != "":
            out[k] = int(float(out[k]))
    for k in float_keys:
        if k in out and out[k] != "":
            out[k] = float(out[k])
    return out


def build_dataset():
    mcfg = config.load_models_config()
    bcfg = config.load_benchmark_config()
    manifest_path = RESULT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    plotly_sha = ""
    if PLOTLY_JS.exists():
        plotly_sha = hashlib.sha256(PLOTLY_JS.read_bytes()).hexdigest()

    summaries = [
        _cast_row(
            r,
            int_keys=("tasks_total", "tasks_strict_pass", "tasks_recovered_pass"),
            float_keys=(
                "params_b", "load_time_s", "resident_vram_mib", "weights_allocated_mib",
                "bs1_peak_vram_mib", "bs8_peak_vram_mib", "bs1_ttft_ms", "bs1_decode_tps",
                "bs1_output_tps", "bs8_output_tps", "batch_scaling_factor",
                "mlperf_offline_tps", "mlperf_server_tps", "mlperf_singlestream_tps",
                "mlperf_singlestream_ttft_p90_ms", "mlperf_singlestream_tpot_p90_ms",
                "tasks_strict_pct", "tasks_recovered_pct",
            ),
        )
        for r in _load_tsv(RESULT_DIR / "models_summary.tsv")
    ]
    completed_arms = {s["arm"] for s in summaries}

    models_out = []
    for m in mcfg.get("models", []):
        if not m.get("enabled", True):
            continue
        if completed_arms and m["arm"] not in completed_arms:
            continue
        models_out.append({
            "id": m["id"],
            "arm": m["arm"],
            "display_name": m["display_name"],
            "family": m.get("family", ""),
            "specialization": m.get("specialization", ""),
            "cohort": m["cohort"],
            "hf_repo": m["hf_repo"],
            "upstream_repo": m["upstream_repo"],
            "params_b": round(m["actual_parameter_count"] / 1e9, 2),
            "quantization": m["quantization"],
            "compute_dtype": m["compute_dtype"],
            "license": m["license"],
            "role": m.get("role", ""),
            "is_reference": m.get("role") == "reference",
            "is_reasoning_model": bool(m.get("is_reasoning_model", False)),
            "color": m.get("color", "#0072B2"),
        })

    batch_agg = [
        _cast_row(
            r,
            int_keys=("batch_size", "isl", "osl", "repeats"),
            float_keys=(
                "ttft_ms_mean", "ttft_ms_sd", "itl_ms_mean", "itl_ms_sd",
                "e2e_latency_ms_mean", "e2e_latency_ms_sd", "prefill_tps_mean",
                "stream_decode_tps_mean", "stream_decode_tps_sd",
                "aggregate_decode_tps_mean", "output_tps_mean", "output_tps_sd",
                "peak_vram_mib", "avg_power_w", "peak_power_w",
                "avg_gpu_util_pct", "peak_temp_c", "j_per_output_token",
            ),
        )
        for r in _load_tsv(RESULT_DIR / "batch_capacity_aggregate.tsv")
    ]
    batch_rep = [
        _cast_row(
            r,
            int_keys=("batch_size", "repeat", "isl", "osl"),
            float_keys=(
                "ttft_ms", "itl_ms", "e2e_latency_ms", "prefill_tps",
                "stream_decode_tps", "aggregate_decode_tps", "output_tps",
                "peak_vram_mib", "avg_power_w", "peak_power_w",
                "avg_gpu_util_pct", "peak_temp_c", "gpu_energy_j", "j_per_output_token",
            ),
        )
        for r in _load_tsv(RESULT_DIR / "batch_capacity_repeats.tsv")
    ]

    shape_agg = [
        _cast_row(
            r,
            int_keys=("isl", "osl", "repeats"),
            float_keys=(
                "ttft_ms_mean", "ttft_ms_sd", "itl_ms_mean", "e2e_latency_ms_mean",
                "prefill_tps_mean", "stream_decode_tps_mean", "output_tps_mean",
                "peak_vram_mib", "avg_power_w", "j_per_output_token",
            ),
        )
        for r in _load_tsv(RESULT_DIR / "shape_aggregate.tsv")
    ]

    tasks_sum = [
        _cast_row(
            r,
            int_keys=("total", "strict_pass", "recovered_pass"),
            float_keys=(
                "strict_pct", "recovered_pct", "wilson_lo_pct", "wilson_hi_pct",
                "mean_output_tps", "mean_latency_s",
            ),
        )
        for r in _load_tsv(RESULT_DIR / "tasks_summary.tsv")
    ]
    tasks_det = [
        _cast_row(
            r,
            int_keys=("input_tokens", "output_tokens", "strict_pass", "recovered_pass", "emitted_thinking"),
            float_keys=("ttft_ms", "latency_s", "output_tps", "peak_vram_mib"),
        )
        for r in _load_tsv(RESULT_DIR / "tasks_details.tsv")
    ]

    mlperf_rows = [
        _cast_row(
            r,
            int_keys=("isl", "osl", "queries", "max_batch_size", "slo_ttft_met", "slo_tpot_met"),
            float_keys=(
                "target_qps", "wall_time_s", "tokens_per_sec", "samples_per_sec",
                "latency_p50_ms", "latency_p90_ms", "latency_p99_ms",
                "ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms", "ttft_p99_ms",
                "tpot_mean_ms", "tpot_p50_ms", "tpot_p90_ms", "tpot_p99_ms",
                "ttft_slo_ms", "tpot_slo_ms", "peak_vram_mib", "avg_power_w", "gpu_energy_j",
            ),
        )
        for r in _load_tsv(RESULT_DIR / "mlperf_scenarios.tsv")
    ]

    return {
        "meta": {
            "title": "NVIDIA A100 (80GB) Large-Scale Open-Weight LLM Benchmark",
            "branch": "feature/A100",
            "generated_at": manifest.get("generated_at", ""),
            "hardware": manifest.get("hardware", bcfg.get("hardware_target", {})),
            "software": manifest.get("software", {}),
            "counts": manifest.get("counts", {}),
            "plotly_version": "3.2.0",
            "plotly_sha256": plotly_sha,
        },
        "cohorts": mcfg.get("cohorts", {}),
        "config": {
            "batch_capacity": bcfg.get("batch_capacity", {}),
            "shape_order": bcfg.get("shape_profiles", {}).get("order", []),
            "shape_profiles": bcfg.get("shape_profiles", {}).get("profiles", {}),
            "mlperf": bcfg.get("mlperf", {}),
        },
        "models": models_out,
        "summaries": summaries,
        "batch_capacity": {
            "aggregate": batch_agg,
            "repeats": batch_rep,
        },
        "shape": {
            "aggregate": shape_agg,
        },
        "mlperf": {
            "scenarios": mlperf_rows,
        },
        "tasks": {
            "summary": tasks_sum,
            "details": tasks_det,
        },
    }


def write_html(dataset: dict, out_html: Path):
    embedded = json.dumps(dataset, ensure_ascii=True).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NVIDIA A100 (80GB) Large-Scale LLM Benchmark (32B-72B)</title>
<link rel="stylesheet" href="assets/dashboard.css">
<script src="assets/plotly.min.js"></script>
</head>
<body>
<div id="app"><div class="loading">Loading NVIDIA A100 (80GB) 32B&ndash;72B benchmark data&hellip;</div></div>
<script id="bench-data" type="application/json">{embedded}</script>
<script src="assets/dashboard.js"></script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Build A100 80GB >=32B benchmark dashboard and figures.")
    ap.add_argument("--out", default=str(DOCS_DIR / "index.html"), help="Output HTML path.")
    args = ap.parse_args()

    dataset = build_dataset()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps(dataset, indent=2, ensure_ascii=True), encoding="utf-8")
    generate_all_figures(dataset, FIG_DIR)
    write_html(dataset, Path(args.out))
    print(f"Generated {DATA_PATH}, figures in {FIG_DIR}, and dashboard {args.out}")


if __name__ == "__main__":
    main()
