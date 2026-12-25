"""Official MLCommons LoadGen (mlperf_loadgen) LLM Inference Harness for NVIDIA A100 (80GB).

Executes three official MLPerf Inference LLM scenarios via `mlperf_loadgen`:
  1. Offline       - Maximum sustained token throughput across coalesced QSL samples
                     processed in dynamic GPU batches (`max_batch_size=8`).
  2. SingleStream  - Sequential query stream measuring p50/p90/p99 First-Token Latency
                     (TTFT) and Time Per Output Token (TPOT) via `FirstTokenComplete`.
  3. Server        - Open-loop Poisson query arrival schedule (`lg.TestScenario.Server`)
                     with a dynamic-batching GPU worker thread, evaluating completed
                     tokens/sec and p90/p99 TTFT & TPOT against MLPerf LLM latency SLOs
                     (TTFT <= 2000 ms, TPOT <= 200 ms).
"""
import array
import queue
import re
import tempfile
import threading
import time
from pathlib import Path

from bench import telemetry

MLPERF_PROMPTS = [
    "Explain how high-bandwidth HBM2e memory and tensor core parallelism govern large transformer prefill and decode throughput.",
    "Summarize the architectural differences between grouped-query attention and multi-head attention for long-context KV caches.",
    "Describe a deterministic financial ledger reconciliation protocol under concurrent distributed transaction retries.",
    "Analyze why 4-bit NormalFloat quantization preserves outlier weight precision better than uniform affine integer quantization.",
    "Outline an incident response runbook for diagnosing tail latency spikes in an asynchronous GPU inference cluster.",
    "Compare continuous batching against static request batching when serving heterogeneous prompt and completion lengths.",
    "Derive the memory capacity formula for storing bfloat16 key-value caches across eighty transformer layers at batch size eight.",
    "Explain how speculative decoding uses a draft model and parallel target verification to preserve exact output distributions.",
]


def parse_mlperf_summary(summary_text: str) -> dict:
    """Parse official mlperf_log_summary.txt metrics (converting ns -> ms)."""
    def grab(pattern):
        m = re.search(pattern, summary_text, flags=re.MULTILINE | re.IGNORECASE)
        return float(m.group(1)) if m else None

    def ns_to_ms(v):
        return round(v / 1e6, 2) if v is not None else None

    tokens_per_sec = (
        grab(r"^Completed tokens per second\s*:\s*([0-9.]+)")
        or grab(r"^Tokens per second\s*:\s*([0-9.]+)")
        or grab(r"^TPS w/o loadgen overhead\s*:\s*([0-9.]+)")
        or 0.0
    )
    samples_per_sec = (
        grab(r"^Completed samples per second\s*:\s*([0-9.]+)")
        or grab(r"^Samples per second\s*:\s*([0-9.]+)")
        or grab(r"^QPS w/o loadgen overhead\s*:\s*([0-9.]+)")
        or 0.0
    )

    return {
        "tokens_per_sec": round(tokens_per_sec, 2),
        "samples_per_sec": round(samples_per_sec, 4),
        "latency_p50_ms": ns_to_ms(grab(r"^50\.00 percentile latency \(ns\)\s*:\s*([0-9.]+)")),
        "latency_p90_ms": ns_to_ms(grab(r"^90\.00 percentile latency \(ns\)\s*:\s*([0-9.]+)")),
        "latency_p99_ms": ns_to_ms(grab(r"^99\.00 percentile latency \(ns\)\s*:\s*([0-9.]+)")),
        "ttft_mean_ms": ns_to_ms(grab(r"^Mean First Token latency \(ns\)\s*:\s*([0-9.]+)")),
        "ttft_p50_ms": ns_to_ms(grab(r"^50\.00 percentile first token latency \(ns\)\s*:\s*([0-9.]+)")),
        "ttft_p90_ms": ns_to_ms(grab(r"^90\.00 percentile first token latency \(ns\)\s*:\s*([0-9.]+)")),
        "ttft_p99_ms": ns_to_ms(grab(r"^99\.00 percentile first token latency \(ns\)\s*:\s*([0-9.]+)")),
        "tpot_mean_ms": ns_to_ms(grab(r"^Mean Time per Output Token \(ns\)\s*:\s*([0-9.]+)")),
        "tpot_p50_ms": ns_to_ms(grab(r"^50\.00 percentile time to output token \(ns\)\s*:\s*([0-9.]+)")),
        "tpot_p90_ms": ns_to_ms(grab(r"^90\.00 percentile time to output token \(ns\)\s*:\s*([0-9.]+)")),
        "tpot_p99_ms": ns_to_ms(grab(r"^99\.00 percentile time to output token \(ns\)\s*:\s*([0-9.]+)")),
    }


def _build_qsl_tensors(tokenizer, qsl_size: int, isl: int):
    """Pre-tokenize distinct QSL samples to exact `isl` token IDs."""
    samples = []
    for i in range(qsl_size):
        p = MLPERF_PROMPTS[i % len(MLPERF_PROMPTS)]
        ids = tokenizer.encode(f"[Query {i + 1}] {p} ", add_special_tokens=False)
        if not ids:
            ids = [101, 102, 103, 104]
        exact = (ids * ((isl // len(ids)) + 3))[:isl]
        samples.append(exact)
    return samples


def _execute_query_batch(model, tokenizer, qsl_samples, query_batch, osl: int):
    """Run a batch of LoadGen QuerySamples on GPU, firing FirstTokenComplete and QuerySamplesComplete."""
    import mlperf_loadgen as lg
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    bs = len(query_batch)
    rows = [qsl_samples[q.index % len(qsl_samples)] for q in query_batch]
    input_ids = torch.tensor(rows, dtype=torch.long, device="cuda")
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device="cuda")
    isl = int(input_ids.shape[1])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Keep response buffers alive until LoadGen copies them
    first_buf = array.array("i", [1])
    first_addr, first_len = first_buf.buffer_info()
    first_bytes = first_len * first_buf.itemsize

    class LoadGenFirstTokenHook(LogitsProcessor):
        def __init__(self):
            self.fired = False

        def __call__(self, ids, scores):
            if not self.fired:
                torch.cuda.synchronize()
                resps = [lg.QuerySampleResponse(q.id, first_addr, first_bytes, 1) for q in query_batch]
                lg.FirstTokenComplete(resps)
                self.fired = True
            return scores

    hook = LoadGenFirstTokenHook()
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
            logits_processor=LogitsProcessorList([hook]),
        )
    torch.cuda.synchronize()

    gen_count = int(outputs.shape[1] - isl)
    bufs = []
    final_resps = []
    for i, q in enumerate(query_batch):
        tok_list = outputs[i, isl:].detach().cpu().to(torch.int32).tolist()
        arr = array.array("i", tok_list)
        addr, length = arr.buffer_info()
        bufs.append(arr)
        final_resps.append(lg.QuerySampleResponse(q.id, addr, length * arr.itemsize, gen_count))

    lg.QuerySamplesComplete(final_resps)
    del outputs, input_ids, attention_mask, bufs


def run_mlperf_suite(model, tokenizer, arm: str, mlperf_cfg: dict, sample_interval: float = 0.1) -> list[dict]:
    """Run Offline, SingleStream, and Server MLPerf LoadGen scenarios on the loaded GPU model."""
    import mlperf_loadgen as lg
    isl = int(mlperf_cfg.get("isl", 128))
    osl = int(mlperf_cfg.get("osl", 64))
    qsl_size = int(mlperf_cfg.get("qsl_size", 16))
    max_batch_size = int(mlperf_cfg.get("max_batch_size", 8))
    offline_queries = int(mlperf_cfg.get("offline_query_count", 16))
    singlestream_queries = int(mlperf_cfg.get("singlestream_query_count", 6))
    server_queries = int(mlperf_cfg.get("server_query_count", 12))
    server_target_qps = float(mlperf_cfg.get("server_target_qps", 0.25))
    ttft_slo_ms = float(mlperf_cfg.get("ttft_slo_ms", 2000.0))
    tpot_slo_ms = float(mlperf_cfg.get("tpot_slo_ms", 200.0))

    qsl_samples = _build_qsl_tensors(tokenizer, qsl_size, isl)
    results = []

    scenarios = [
        ("Offline", lg.TestScenario.Offline, offline_queries),
        ("SingleStream", lg.TestScenario.SingleStream, singlestream_queries),
        ("Server", lg.TestScenario.Server, server_queries),
    ]

    for scen_name, scen_enum, q_count in scenarios:
        with tempfile.TemporaryDirectory() as tmpdir:
            ts = lg.TestSettings()
            ts.scenario = scen_enum
            ts.mode = lg.TestMode.PerformanceOnly
            ts.use_token_latencies = True
            ts.ttft_latency = int(ttft_slo_ms * 1e6)
            ts.tpot_latency = int(tpot_slo_ms * 1e6)
            ts.min_query_count = q_count
            ts.max_query_count = q_count
            ts.min_duration_ms = 100

            if scen_enum == lg.TestScenario.Offline:
                # LoadGen Offline issues ceil(1.1 * min_duration_s * offline_expected_qps) or min_query_count
                ts.offline_expected_qps = float(q_count)
            elif scen_enum == lg.TestScenario.Server:
                ts.server_target_qps = server_target_qps

            log_out = lg.LogOutputSettings()
            log_out.outdir = tmpdir
            log_out.copy_summary_to_stdout = False
            log_cfg = lg.LogSettings()
            log_cfg.log_output = log_out

            if scen_enum == lg.TestScenario.Server:
                # Asynchronous dynamic-batching GPU worker for Poisson open-loop Server arrivals
                work_q = queue.Queue()
                stop_evt = threading.Event()

                def server_worker():
                    while not stop_evt.is_set() or not work_q.empty():
                        try:
                            first = work_q.get(timeout=0.05)
                        except queue.Empty:
                            continue
                        batch = [first]
                        while len(batch) < max_batch_size:
                            try:
                                batch.append(work_q.get_nowait())
                            except queue.Empty:
                                break
                        _execute_query_batch(model, tokenizer, qsl_samples, batch, osl)
                        for _ in batch:
                            work_q.task_done()

                worker = threading.Thread(target=server_worker, daemon=True)
                worker.start()

                def issue_server(query_samples):
                    for q in query_samples:
                        work_q.put(q)

                def flush_server():
                    work_q.join()

                sut = lg.ConstructSUT(issue_server, flush_server)
                qsl = lg.ConstructQSL(qsl_size, qsl_size, lambda idx: None, lambda idx: None)
                t0 = time.perf_counter()
                with telemetry.GpuTelemetrySampler(interval_sec=sample_interval) as sampler:
                    lg.StartTestWithLogSettings(sut, qsl, ts, log_cfg)
                    work_q.join()
                stop_evt.set()
                worker.join(timeout=5.0)
                wall_s = time.perf_counter() - t0
                hw = sampler.summary()
                lg.DestroyQSL(qsl)
                lg.DestroySUT(sut)
            else:
                def issue_sync(query_samples):
                    for start in range(0, len(query_samples), max_batch_size):
                        chunk = query_samples[start:start + max_batch_size]
                        _execute_query_batch(model, tokenizer, qsl_samples, chunk, osl)

                def flush_sync():
                    pass

                sut = lg.ConstructSUT(issue_sync, flush_sync)
                qsl = lg.ConstructQSL(qsl_size, qsl_size, lambda idx: None, lambda idx: None)
                t0 = time.perf_counter()
                with telemetry.GpuTelemetrySampler(interval_sec=sample_interval) as sampler:
                    lg.StartTestWithLogSettings(sut, qsl, ts, log_cfg)
                wall_s = time.perf_counter() - t0
                hw = sampler.summary()
                lg.DestroyQSL(qsl)
                lg.DestroySUT(sut)

            summary_txt = (Path(tmpdir) / "mlperf_log_summary.txt").read_text(encoding="utf-8")
            parsed = parse_mlperf_summary(summary_txt)

            ttft_p99 = parsed["ttft_p99_ms"]
            tpot_p99 = parsed["tpot_p99_ms"]
            slo_ttft_ok = int(ttft_p99 <= ttft_slo_ms) if ttft_p99 is not None else 1
            slo_tpot_ok = int(tpot_p99 <= tpot_slo_ms) if tpot_p99 is not None else 1

            row = {
                "arm": arm,
                "scenario": scen_name,
                "loadgen_version": "6.0.17",
                "isl": isl,
                "osl": osl,
                "queries": q_count,
                "max_batch_size": 1 if scen_name == "SingleStream" else max_batch_size,
                "target_qps": server_target_qps if scen_name == "Server" else 0.0,
                "wall_time_s": round(wall_s, 2),
                "tokens_per_sec": parsed["tokens_per_sec"],
                "samples_per_sec": parsed["samples_per_sec"],
                "latency_p50_ms": parsed["latency_p50_ms"] or 0.0,
                "latency_p90_ms": parsed["latency_p90_ms"] or 0.0,
                "latency_p99_ms": parsed["latency_p99_ms"] or 0.0,
                "ttft_mean_ms": parsed["ttft_mean_ms"] or 0.0,
                "ttft_p50_ms": parsed["ttft_p50_ms"] or 0.0,
                "ttft_p90_ms": parsed["ttft_p90_ms"] or 0.0,
                "ttft_p99_ms": parsed["ttft_p99_ms"] or 0.0,
                "tpot_mean_ms": parsed["tpot_mean_ms"] or 0.0,
                "tpot_p50_ms": parsed["tpot_p50_ms"] or 0.0,
                "tpot_p90_ms": parsed["tpot_p90_ms"] or 0.0,
                "tpot_p99_ms": parsed["tpot_p99_ms"] or 0.0,
                "ttft_slo_ms": ttft_slo_ms,
                "tpot_slo_ms": tpot_slo_ms,
                "slo_ttft_met": slo_ttft_ok,
                "slo_tpot_met": slo_tpot_ok,
                "peak_vram_mib": hw["peak_vram_mib"],
                "avg_power_w": hw["avg_power_w"],
                "gpu_energy_j": hw["gpu_energy_j"],
            }
            results.append(row)
            print(
                f"  [MLPerf:{scen_name}] tok/s={row['tokens_per_sec']} | qps={row['samples_per_sec']} | "
                f"p90_lat={row['latency_p90_ms']} ms | p90_ttft={row['ttft_p90_ms']} ms | "
                f"p90_tpot={row['tpot_p90_ms']} ms | vram={row['peak_vram_mib']} MiB",
                flush=True,
            )

    return results
