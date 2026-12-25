#!/usr/bin/env python3
"""NVIDIA A100 (80GB) >=32B Open-Weight Benchmark Runner.

Executes three reproducible benchmark suites per >=32B model deployment:
  1. batch_capacity  - Token-controlled (ISL=128, OSL=128) batch concurrency sweep
                       across batch_size in [1, 2, 4, 8] with exact TTFT, prefill tok/s,
                       inter-token latency (ITL), steady-state decode tok/s, aggregate
                       output tok/s, and 10 Hz NVML GPU power/energy/VRAM telemetry.
  2. shape           - Context and generation shape sweep (128->128, 512->192,
                       2048->128, 256->384) isolating prefill scaling vs decode cost.
  3. tasks           - 16 deterministic multi-domain capability tasks (bilingual EN/ZH
                       JSON extraction with strict vs fence/think recovery, unit-tested
                       Python coding, mathematical reasoning, and strict instruction
                       constraints).

Each model arm runs in an isolated child process (`--single-arm <arm>`) so CUDA driver
contexts and HBM2e allocations return to 0 MiB between models. Curated TSV and JSON
artifacts are checkpointed after each model under `results/current/a100-80gb/`.
"""
import argparse
import csv
import datetime as dt
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import config, mlperf, stats, tasks, telemetry  # noqa: E402

OUT_DIR = ROOT / "results" / "current" / "a100-80gb"

SYNTHETIC_PASSAGE = (
    "Large-scale transformer inference on high-bandwidth HBM2e memory systems separates "
    "into two distinct hardware regimes: compute-bound prefill and memory-bandwidth-bound "
    "autoregressive decoding. During prefill, batched matrix multiplications saturate "
    "Ampere Tensor Cores across thousands of tokens in parallel. During decoding, each "
    "generated token streams model weights and key-value cache blocks from HBM2e into SRAM, "
    "making effective memory bandwidth, weight quantization format, and batch concurrency "
    "the primary determinants of token throughput and energy efficiency per token. "
)


def _utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_tsv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_tsv(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _build_exact_token_batch(tokenizer, isl, batch_size):
    import torch
    base_ids = tokenizer.encode(SYNTHETIC_PASSAGE, add_special_tokens=False)
    if not base_ids:
        base_ids = [100, 101, 102, 103]
    tiled = (base_ids * ((isl // len(base_ids)) + 3))[:isl]
    row = list(tiled)
    input_ids = torch.tensor([row for _ in range(batch_size)], dtype=torch.long, device="cuda")
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device="cuda")
    return input_ids, attention_mask


def _load_model_and_tokenizer(model_cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    hf_repo = model_cfg["hf_repo"]
    load_mode = model_cfg["load_mode"]
    compute_dtype = torch.bfloat16 if model_cfg.get("compute_dtype") == "bfloat16" else torch.float16

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_vram = telemetry.current_nvml_vram_mib()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs = {
        "device_map": {"": 0},
        "attn_implementation": "sdpa",
        "dtype": compute_dtype,
    }
    if load_mode == "bnb_nf4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif load_mode == "prequant_bnb_nf4":
        # Pre-quantized NF4 repo already carries quantization_config in config.json
        pass
    elif load_mode == "bf16":
        pass
    else:
        raise ValueError(f"Unsupported load_mode: {load_mode}")

    model = AutoModelForCausalLM.from_pretrained(hf_repo, **kwargs)
    model.eval()
    torch.cuda.synchronize()
    load_time_s = time.perf_counter() - t0
    resident_vram = telemetry.current_nvml_vram_mib()
    torch_resident_mib = torch.cuda.memory_allocated(0) / (1024 * 1024)
    revision = getattr(model.config, "_commit_hash", None) or "main"

    return model, tokenizer, {
        "load_time_s": round(load_time_s, 2),
        "baseline_vram_mib": round(baseline_vram, 2),
        "resident_vram_mib": round(max(resident_vram, torch_resident_mib), 2),
        "weights_allocated_mib": round(torch_resident_mib, 2),
        "hf_commit": str(revision),
    }


def _run_timed_generation(model, tokenizer, input_ids, attention_mask, osl, sample_interval=0.1):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class FirstTokenTimer(LogitsProcessor):
        def __init__(self):
            self.first_token_ts = None
            self.steps = 0

        def __call__(self, ids, scores):
            if self.steps == 0:
                torch.cuda.synchronize()
                self.first_token_ts = time.perf_counter()
            self.steps += 1
            return scores

    timer = FirstTokenTimer()
    batch_size, isl = input_ids.shape
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    torch.cuda.synchronize()
    with telemetry.GpuTelemetrySampler(interval_sec=sample_interval) as sampler:
        t_start = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                min_new_tokens=osl,
                max_new_tokens=osl,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
                use_cache=True,
                logits_processor=LogitsProcessorList([timer]),
            )
        torch.cuda.synchronize()
        t_end = time.perf_counter()

    hw = sampler.summary()
    gen_per_seq = int(outputs.shape[1] - isl)
    total_output_tokens = batch_size * gen_per_seq
    total_input_tokens = batch_size * isl

    e2e_s = max(t_end - t_start, 1e-6)
    first_ts = timer.first_token_ts if timer.first_token_ts is not None else t_start
    prefill_s = max(first_ts - t_start, 1e-6)
    decode_s = max(t_end - first_ts, 1e-6)
    decode_steps = max(gen_per_seq - 1, 1)

    ttft_ms = prefill_s * 1000.0
    itl_ms = (decode_s * 1000.0) / decode_steps
    prefill_tps = total_input_tokens / prefill_s
    stream_decode_tps = decode_steps / decode_s
    agg_decode_tps = (batch_size * decode_steps) / decode_s
    agg_output_tps = total_output_tokens / e2e_s
    energy_per_tok = hw["gpu_energy_j"] / total_output_tokens if total_output_tokens > 0 else 0.0

    del outputs
    return {
        "isl": isl,
        "osl": gen_per_seq,
        "batch_size": batch_size,
        "ttft_ms": round(ttft_ms, 2),
        "itl_ms": round(itl_ms, 2),
        "e2e_latency_ms": round(e2e_s * 1000.0, 2),
        "prefill_tps": round(prefill_tps, 2),
        "stream_decode_tps": round(stream_decode_tps, 2),
        "aggregate_decode_tps": round(agg_decode_tps, 2),
        "output_tps": round(agg_output_tps, 2),
        "peak_vram_mib": hw["peak_vram_mib"],
        "avg_power_w": hw["avg_power_w"],
        "peak_power_w": hw["peak_power_w"],
        "avg_gpu_util_pct": hw["avg_gpu_util_pct"],
        "peak_temp_c": hw["peak_temp_c"],
        "gpu_energy_j": hw["gpu_energy_j"],
        "j_per_output_token": round(energy_per_tok, 4),
    }


def _extract_mlperf_summary_fields(mlperf_rows):
    by_scen = {r["scenario"]: r for r in (mlperf_rows or [])}
    return {
        "mlperf_offline_tps": by_scen.get("Offline", {}).get("tokens_per_sec", 0.0),
        "mlperf_server_tps": by_scen.get("Server", {}).get("tokens_per_sec", 0.0),
        "mlperf_singlestream_tps": by_scen.get("SingleStream", {}).get("tokens_per_sec", 0.0),
        "mlperf_singlestream_ttft_p90_ms": by_scen.get("SingleStream", {}).get("ttft_p90_ms", 0.0),
        "mlperf_singlestream_tpot_p90_ms": by_scen.get("SingleStream", {}).get("tpot_p90_ms", 0.0),
    }


def run_single_arm(arm, out_dir=OUT_DIR, mlperf_only=False):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    mcfg = config.model_by_arm(arm)
    bcfg = config.load_benchmark_config()
    task_list = config.load_tasks()
    sample_interval = float(bcfg.get("telemetry", {}).get("sample_interval_sec", 0.1))
    arm_dir = Path(out_dir) / "arms"
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = arm_dir / f"{arm}.json"

    print(f"\n{'=' * 72}\n[A100 RUNNER] Loading {mcfg['display_name']} ({mcfg['hf_repo']}) | mode={mcfg['load_mode']}\n{'=' * 72}", flush=True)
    model, tokenizer, load_meta = _load_model_and_tokenizer(mcfg)
    print(f"[LOADED] {arm}: load_time={load_meta['load_time_s']}s | resident_vram={load_meta['resident_vram_mib']} MiB", flush=True)

    # Warmup pass
    w_ids, w_mask = _build_exact_token_batch(tokenizer, 64, 1)
    _ = _run_timed_generation(model, tokenizer, w_ids, w_mask, bcfg["batch_capacity"]["warmup_tokens"], sample_interval)
    del w_ids, w_mask
    torch.cuda.empty_cache()

    if mlperf_only and ckpt_path.exists():
        existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
        mlperf_rows = mlperf.run_mlperf_suite(model, tokenizer, arm, bcfg.get("mlperf", {}), sample_interval)
        existing["mlperf_rows"] = mlperf_rows
        existing["summary"].update(_extract_mlperf_summary_fields(mlperf_rows))
        ckpt_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"[MLPERF BACKFILLED {arm}] scenarios={len(mlperf_rows)}", flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        return

    # 1. Suite: batch_capacity
    cap_cfg = bcfg["batch_capacity"]
    batch_rows = []
    for bs in cap_cfg["batch_sizes"]:
        for rep in range(1, cap_cfg["repeats"] + 1):
            ids, mask = _build_exact_token_batch(tokenizer, cap_cfg["isl"], bs)
            metrics = _run_timed_generation(model, tokenizer, ids, mask, cap_cfg["osl"], sample_interval)
            del ids, mask
            row = {
                "arm": arm,
                "suite": "batch_capacity",
                "batch_size": bs,
                "repeat": rep,
                "status": "PASS",
                **metrics,
            }
            batch_rows.append(row)
            print(
                f"  [batch_capacity] bs={bs} rep={rep}: output_tps={metrics['output_tps']} tok/s | "
                f"stream_decode={metrics['stream_decode_tps']} tok/s | ttft={metrics['ttft_ms']} ms | "
                f"vram={metrics['peak_vram_mib']} MiB | power={metrics['avg_power_w']} W",
                flush=True,
            )

    # 2. Suite: shape
    shape_cfg = bcfg["shape_profiles"]
    shape_rows = []
    for prof_name in shape_cfg["order"]:
        prof = shape_cfg["profiles"][prof_name]
        for rep in range(1, shape_cfg["repeats"] + 1):
            ids, mask = _build_exact_token_batch(tokenizer, prof["isl"], 1)
            metrics = _run_timed_generation(model, tokenizer, ids, mask, prof["osl"], sample_interval)
            del ids, mask
            row = {
                "arm": arm,
                "suite": f"shape_{prof_name}",
                "profile": prof_name,
                "repeat": rep,
                "status": "PASS",
                **metrics,
            }
            shape_rows.append(row)
            print(
                f"  [shape:{prof_name}] ({prof['isl']}->{prof['osl']}) rep={rep}: "
                f"ttft={metrics['ttft_ms']} ms (prefill {metrics['prefill_tps']} tok/s) | "
                f"decode={metrics['stream_decode_tps']} tok/s | vram={metrics['peak_vram_mib']} MiB",
                flush=True,
            )

    # 3. Suite: tasks (16 verifiable multi-domain capability tasks)
    tcfg = bcfg["task_evaluation"]
    max_new = tcfg["max_new_tokens_reasoning"] if mcfg.get("is_reasoning_model") else tcfg["max_new_tokens_standard"]
    chat_kwargs = dict(mcfg.get("chat_template_kwargs") or {})
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    task_rows = []
    for t in task_list:
        messages = [{"role": "user", "content": t["prompt"]}]
        try:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **chat_kwargs
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        enc = tokenizer(prompt_str, return_tensors="pt").to("cuda")
        in_len = int(enc["input_ids"].shape[1])

        class TaskFirstTokenTimer(LogitsProcessor):
            def __init__(self):
                self.first_ts = None
                self.steps = 0

            def __call__(self, ids, scores):
                if self.steps == 0:
                    torch.cuda.synchronize()
                    self.first_ts = time.perf_counter()
                self.steps += 1
                return scores

        ttimer = TaskFirstTokenTimer()
        torch.cuda.synchronize()
        with telemetry.GpuTelemetrySampler(interval_sec=sample_interval) as sampler:
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_id,
                    use_cache=True,
                    logits_processor=LogitsProcessorList([ttimer]),
                )
            torch.cuda.synchronize()
            t1 = time.perf_counter()

        hw = sampler.summary()
        gen_ids = out[0][in_len:]
        gen_toks = int(gen_ids.shape[0])
        reply_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        verdict = tasks.evaluate_task_output(t, reply_text, timeout_sec=tcfg["code_timeout_sec"])

        elapsed_s = max(t1 - t0, 1e-6)
        ttft_ms = ((ttimer.first_ts - t0) * 1000.0) if ttimer.first_ts else 0.0
        tok_s = gen_toks / elapsed_s

        trow = {
            "arm": arm,
            "task_id": t["id"],
            "category": t["category"],
            "title": t["title"],
            "input_tokens": in_len,
            "output_tokens": gen_toks,
            "ttft_ms": round(ttft_ms, 2),
            "latency_s": round(elapsed_s, 3),
            "output_tps": round(tok_s, 2),
            "peak_vram_mib": hw["peak_vram_mib"],
            "strict_pass": int(verdict["strict_pass"]),
            "recovered_pass": int(verdict["recovered_pass"]),
            "emitted_thinking": int(verdict["emitted_thinking"]),
            "note": verdict["note"],
        }
        task_rows.append(trow)
        print(
            f"  [task:{t['id']}] ({t['category']}) strict={verdict['strict_pass']} "
            f"recovered={verdict['recovered_pass']} | toks={gen_toks} ({tok_s:.1f} tok/s) | note={verdict['note']}",
            flush=True,
        )
        del enc, out

    # 4. Suite: Official MLPerf Inference LoadGen (Offline, SingleStream, Server)
    mlperf_rows = mlperf.run_mlperf_suite(model, tokenizer, arm, bcfg.get("mlperf", {}), sample_interval)

    strict_hits = sum(r["strict_pass"] for r in task_rows)
    rec_hits = sum(r["recovered_pass"] for r in task_rows)
    bs1_rows = [r for r in batch_rows if r["batch_size"] == 1]
    bs8_rows = [r for r in batch_rows if r["batch_size"] == 8]

    arm_summary = {
        "arm": arm,
        "id": mcfg["id"],
        "display_name": mcfg["display_name"],
        "cohort": mcfg["cohort"],
        "hf_repo": mcfg["hf_repo"],
        "upstream_repo": mcfg["upstream_repo"],
        "hf_commit": load_meta["hf_commit"],
        "params_b": round(mcfg["actual_parameter_count"] / 1e9, 2),
        "quantization": mcfg["quantization"],
        "compute_dtype": mcfg["compute_dtype"],
        "load_time_s": load_meta["load_time_s"],
        "resident_vram_mib": load_meta["resident_vram_mib"],
        "weights_allocated_mib": load_meta["weights_allocated_mib"],
        "bs1_peak_vram_mib": round(max(r["peak_vram_mib"] for r in bs1_rows), 2),
        "bs8_peak_vram_mib": round(max(r["peak_vram_mib"] for r in bs8_rows), 2),
        "bs1_ttft_ms": round(sum(r["ttft_ms"] for r in bs1_rows) / len(bs1_rows), 2),
        "bs1_decode_tps": round(sum(r["stream_decode_tps"] for r in bs1_rows) / len(bs1_rows), 2),
        "bs1_output_tps": round(sum(r["output_tps"] for r in bs1_rows) / len(bs1_rows), 2),
        "bs8_output_tps": round(sum(r["output_tps"] for r in bs8_rows) / len(bs8_rows), 2),
        "batch_scaling_factor": round(
            (sum(r["output_tps"] for r in bs8_rows) / len(bs8_rows))
            / max(sum(r["output_tps"] for r in bs1_rows) / len(bs1_rows), 1e-6),
            2,
        ),
        **_extract_mlperf_summary_fields(mlperf_rows),
        "tasks_total": len(task_rows),
        "tasks_strict_pass": strict_hits,
        "tasks_recovered_pass": rec_hits,
        "tasks_strict_pct": round(100.0 * strict_hits / len(task_rows), 1),
        "tasks_recovered_pct": round(100.0 * rec_hits / len(task_rows), 1),
        "completed_at": _utc_now(),
    }

    arm_payload = {
        "summary": arm_summary,
        "batch_rows": batch_rows,
        "shape_rows": shape_rows,
        "task_rows": task_rows,
        "mlperf_rows": mlperf_rows,
    }
    ckpt_path.write_text(json.dumps(arm_payload, indent=2), encoding="utf-8")
    print(
        f"[COMPLETED {arm}] strict={strict_hits}/{len(task_rows)} | recovered={rec_hits}/{len(task_rows)} | "
        f"bs1={arm_summary['bs1_output_tps']} tok/s -> bs8={arm_summary['bs8_output_tps']} tok/s",
        flush=True,
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def aggregate_all_arms(out_dir=OUT_DIR):
    """Compile per-arm checkpoints into canonical TSVs and manifest.json."""
    import transformers
    import bitsandbytes as bnb

    out_dir = Path(out_dir)
    arm_dir = out_dir / "arms"
    enabled_models = config.models(enabled_only=True)

    summaries = []
    all_batch = []
    all_shape = []
    all_tasks = []
    all_mlperf = []

    for m in enabled_models:
        p = arm_dir / f"{m['arm']}.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        m_rows = payload.get("mlperf_rows", [])
        summ = dict(payload["summary"])
        for k, v in _extract_mlperf_summary_fields(m_rows).items():
            summ.setdefault(k, v)
        summaries.append(summ)
        all_batch.extend(payload["batch_rows"])
        all_shape.extend(payload["shape_rows"])
        all_tasks.extend(payload["task_rows"])
        all_mlperf.extend(m_rows)

    if not summaries:
        print("No completed arm payloads found to aggregate.")
        return

    # Aggregate batch_capacity by (arm, batch_size)
    batch_agg = []
    seen_bs = []
    for r in all_batch:
        key = (r["arm"], int(r["batch_size"]))
        if key not in seen_bs:
            seen_bs.append(key)
    for arm, bs in seen_bs:
        grp = [r for r in all_batch if r["arm"] == arm and int(r["batch_size"]) == bs]
        ttft_m, _, ttft_sd = stats.mean_median_stddev([r["ttft_ms"] for r in grp])
        itl_m, _, itl_sd = stats.mean_median_stddev([r["itl_ms"] for r in grp])
        e2e_m, _, e2e_sd = stats.mean_median_stddev([r["e2e_latency_ms"] for r in grp])
        pref_m, _, _ = stats.mean_median_stddev([r["prefill_tps"] for r in grp])
        sdec_m, _, sdec_sd = stats.mean_median_stddev([r["stream_decode_tps"] for r in grp])
        adec_m, _, _ = stats.mean_median_stddev([r["aggregate_decode_tps"] for r in grp])
        out_m, _, out_sd = stats.mean_median_stddev([r["output_tps"] for r in grp])
        batch_agg.append({
            "arm": arm,
            "suite": "batch_capacity",
            "batch_size": bs,
            "isl": grp[0]["isl"],
            "osl": grp[0]["osl"],
            "repeats": len(grp),
            "status": "PASS",
            "ttft_ms_mean": round(ttft_m, 2),
            "ttft_ms_sd": round(ttft_sd, 2),
            "itl_ms_mean": round(itl_m, 2),
            "itl_ms_sd": round(itl_sd, 2),
            "e2e_latency_ms_mean": round(e2e_m, 2),
            "e2e_latency_ms_sd": round(e2e_sd, 2),
            "prefill_tps_mean": round(pref_m, 2),
            "stream_decode_tps_mean": round(sdec_m, 2),
            "stream_decode_tps_sd": round(sdec_sd, 2),
            "aggregate_decode_tps_mean": round(adec_m, 2),
            "output_tps_mean": round(out_m, 2),
            "output_tps_sd": round(out_sd, 2),
            "peak_vram_mib": round(max(r["peak_vram_mib"] for r in grp), 2),
            "avg_power_w": round(sum(r["avg_power_w"] for r in grp) / len(grp), 2),
            "peak_power_w": round(max(r["peak_power_w"] for r in grp), 2),
            "avg_gpu_util_pct": round(sum(r["avg_gpu_util_pct"] for r in grp) / len(grp), 2),
            "peak_temp_c": round(max(r["peak_temp_c"] for r in grp), 1),
            "j_per_output_token": round(sum(r["j_per_output_token"] for r in grp) / len(grp), 4),
        })

    # Aggregate shape by (arm, profile)
    shape_agg = []
    seen_sh = []
    for r in all_shape:
        key = (r["arm"], r["profile"])
        if key not in seen_sh:
            seen_sh.append(key)
    for arm, prof in seen_sh:
        grp = [r for r in all_shape if r["arm"] == arm and r["profile"] == prof]
        ttft_m, _, ttft_sd = stats.mean_median_stddev([r["ttft_ms"] for r in grp])
        itl_m, _, _ = stats.mean_median_stddev([r["itl_ms"] for r in grp])
        e2e_m, _, _ = stats.mean_median_stddev([r["e2e_latency_ms"] for r in grp])
        pref_m, _, _ = stats.mean_median_stddev([r["prefill_tps"] for r in grp])
        sdec_m, _, _ = stats.mean_median_stddev([r["stream_decode_tps"] for r in grp])
        out_m, _, _ = stats.mean_median_stddev([r["output_tps"] for r in grp])
        shape_agg.append({
            "arm": arm,
            "suite": f"shape_{prof}",
            "profile": prof,
            "isl": grp[0]["isl"],
            "osl": grp[0]["osl"],
            "repeats": len(grp),
            "status": "PASS",
            "ttft_ms_mean": round(ttft_m, 2),
            "ttft_ms_sd": round(ttft_sd, 2),
            "itl_ms_mean": round(itl_m, 2),
            "e2e_latency_ms_mean": round(e2e_m, 2),
            "prefill_tps_mean": round(pref_m, 2),
            "stream_decode_tps_mean": round(sdec_m, 2),
            "output_tps_mean": round(out_m, 2),
            "peak_vram_mib": round(max(r["peak_vram_mib"] for r in grp), 2),
            "avg_power_w": round(sum(r["avg_power_w"] for r in grp) / len(grp), 2),
            "j_per_output_token": round(sum(r["j_per_output_token"] for r in grp) / len(grp), 4),
        })

    # Aggregate tasks by (arm, category) + overall
    task_cat_rows = []
    categories = ["json_extraction", "code_generation", "math_reasoning", "instruction_following"]
    for s in summaries:
        arm = s["arm"]
        arm_t = [r for r in all_tasks if r["arm"] == arm]
        for cat in categories + ["OVERALL"]:
            sub = arm_t if cat == "OVERALL" else [r for r in arm_t if r["category"] == cat]
            if not sub:
                continue
            n = len(sub)
            st_ok = sum(int(r["strict_pass"]) for r in sub)
            rc_ok = sum(int(r["recovered_pass"]) for r in sub)
            lo, hi = stats.wilson_interval(rc_ok, n)
            task_cat_rows.append({
                "arm": arm,
                "category": cat,
                "total": n,
                "strict_pass": st_ok,
                "recovered_pass": rc_ok,
                "strict_pct": round(100.0 * st_ok / n, 1),
                "recovered_pct": round(100.0 * rc_ok / n, 1),
                "wilson_lo_pct": round(100.0 * lo, 1),
                "wilson_hi_pct": round(100.0 * hi, 1),
                "mean_output_tps": round(sum(float(r["output_tps"]) for r in sub) / n, 2),
                "mean_latency_s": round(sum(float(r["latency_s"]) for r in sub) / n, 3),
            })

    summary_keys = [
        "arm", "id", "display_name", "cohort", "hf_repo", "upstream_repo", "hf_commit",
        "params_b", "quantization", "compute_dtype", "load_time_s", "resident_vram_mib",
        "weights_allocated_mib", "bs1_peak_vram_mib", "bs8_peak_vram_mib", "bs1_ttft_ms",
        "bs1_decode_tps", "bs1_output_tps", "bs8_output_tps", "batch_scaling_factor",
        "mlperf_offline_tps", "mlperf_server_tps", "mlperf_singlestream_tps",
        "mlperf_singlestream_ttft_p90_ms", "mlperf_singlestream_tpot_p90_ms",
        "tasks_total", "tasks_strict_pass", "tasks_recovered_pass",
        "tasks_strict_pct", "tasks_recovered_pct", "completed_at",
    ]
    _write_tsv(out_dir / "models_summary.tsv", summary_keys, summaries)
    _write_tsv(out_dir / "batch_capacity_repeats.tsv", list(all_batch[0].keys()), all_batch)
    _write_tsv(out_dir / "batch_capacity_aggregate.tsv", list(batch_agg[0].keys()), batch_agg)
    _write_tsv(out_dir / "shape_repeats.tsv", list(all_shape[0].keys()), all_shape)
    _write_tsv(out_dir / "shape_aggregate.tsv", list(shape_agg[0].keys()), shape_agg)
    _write_tsv(out_dir / "tasks_summary.tsv", list(task_cat_rows[0].keys()), task_cat_rows)
    _write_tsv(out_dir / "tasks_details.tsv", list(all_tasks[0].keys()), all_tasks)
    if all_mlperf:
        _write_tsv(out_dir / "mlperf_scenarios.tsv", list(all_mlperf[0].keys()), all_mlperf)

    hw_info = telemetry.gpu_static_info()
    manifest = {
        "schema_version": 2,
        "generated_at": _utc_now(),
        "hardware": hw_info,
        "software": {
            "python": sys.version.split()[0],
            "torch": hw_info["torch_version"],
            "cuda": hw_info["cuda_version"],
            "transformers": transformers.__version__,
            "bitsandbytes": bnb.__version__,
            "mlcommons_loadgen": "6.0.17",
            "attention_backend": "PyTorch Flash SDPA",
        },
        "arms_completed": [s["arm"] for s in summaries],
        "counts": {
            "models": len(summaries),
            "batch_repeats": len(all_batch),
            "shape_repeats": len(all_shape),
            "task_evaluations": len(all_tasks),
            "mlperf_scenario_runs": len(all_mlperf),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[AGGREGATED] {len(summaries)} model arms -> {out_dir}", flush=True)


def _maybe_prune_hf_cache(completed_repos, upcoming_repos, min_free_gib=35.0):
    """Ensure NVMe scratch retains comfortable headroom before large 70B/72B downloads."""
    hf_cache = Path("/root/.cache/huggingface/hub")
    target = hf_cache.resolve() if hf_cache.exists() else Path("/mnt/local-scratch/hf_cache/hub")
    if not target.exists():
        return
    free_gib = shutil.disk_usage(target).free / (1024 ** 3)
    if free_gib >= min_free_gib:
        return
    print(f"[DISK GUARD] Free scratch space is {free_gib:.1f} GiB (< {min_free_gib} GiB); pruning completed model caches...", flush=True)
    for repo in completed_repos:
        if repo in upcoming_repos:
            continue
        folder = target / ("models--" + repo.replace("/", "--"))
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
            print(f"  Pruned HF cache for finished repo: {repo}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run NVIDIA A100 80GB >=32B LLM benchmarks.")
    ap.add_argument("--single-arm", help="Run a single model arm directly in this process.")
    ap.add_argument("--arms", nargs="*", help="Subset of model arms to orchestrate.")
    ap.add_argument("--mlperf-only", action="store_true", help="Backfill only MLPerf LoadGen scenarios into existing checkpoints.")
    ap.add_argument("--skip-completed", action="store_true", help="Skip arms that already have a checkpoint JSON.")
    ap.add_argument("--aggregate-only", action="store_true", help="Only aggregate existing arm checkpoints.")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="Output results directory.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.aggregate_only:
        aggregate_all_arms(out_dir)
        return

    if args.single_arm:
        run_single_arm(args.single_arm, out_dir, mlperf_only=args.mlperf_only)
        aggregate_all_arms(out_dir)
        return

    # Order arms so shared HF repos (Qwen/Qwen2.5-32B-Instruct for NF4 & BF16) execute consecutively
    all_enabled = config.models(enabled_only=True)
    if args.arms:
        wanted = set(args.arms)
        selected = [m for m in all_enabled if m["arm"] in wanted]
    else:
        preferred_order = [
            "qwen25_32b",
            "qwen25_32b_bf16",
            "qwen3_32b",
            "qwen25_coder_32b",
            "deepseek_r1_32b",
            "llama33_70b",
            "qwen25_72b",
        ]
        by_arm = {m["arm"]: m for m in all_enabled}
        selected = [by_arm[a] for a in preferred_order if a in by_arm]
        for m in all_enabled:
            if m["arm"] not in {x["arm"] for x in selected}:
                selected.append(m)

    completed_repos = []
    for idx, m in enumerate(selected):
        arm = m["arm"]
        ckpt = out_dir / "arms" / f"{arm}.json"
        if args.skip_completed and ckpt.exists() and not args.mlperf_only:
            print(f"[SKIP] {arm} already completed at {ckpt}", flush=True)
            completed_repos.append(m["hf_repo"])
            continue

        upcoming_repos = {x["hf_repo"] for x in selected[idx:]}
        _maybe_prune_hf_cache(completed_repos, upcoming_repos)

        cmd = [sys.executable, "-m", "bench.runner", "--single-arm", arm, "--out-dir", str(out_dir)]
        if args.mlperf_only:
            cmd.append("--mlperf-only")
        print(f"\n>>> Launching isolated A100 benchmark subprocess ({idx + 1}/{len(selected)}): {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode != 0:
            raise RuntimeError(f"Benchmark subprocess failed for arm '{arm}' with exit code {proc.returncode}")
        completed_repos.append(m["hf_repo"])

    aggregate_all_arms(out_dir)


if __name__ == "__main__":
    main()
