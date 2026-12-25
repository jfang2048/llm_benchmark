# Benchmark Methodology (`feature/A100`)

## 1. Design Principles

Moving from a 6 GiB consumer laptop GPU to an **80 GiB NVIDIA A100-SXM4** shifts the interesting engineering questions completely:

- Models below 32B parameters are excluded; every evaluated checkpoint has **32.8B to 122.6B (123B) parameters**.
- Instead of struggling to fit a single 4B–8B quantized stream in 6 GiB, 80 GiB HBM2e allows us to compare:
  1. **Architectural & domain specialization at 32.8B scale** (`Qwen2.5-32B-Instruct`, `Qwen3-32B`, `Qwen2.5-Coder-32B-Instruct`, `DeepSeek-R1-Distill-Qwen-32B`).
  2. **Scaling from 32.8B to 70.6B, 72.7B, and 122.6B (123B) dense flagships** (`Llama-3.3-70B-Instruct`, `Qwen2.5-72B-Instruct`, `Mistral-Large-2407 123B`) on a single GPU without tensor-parallel communication overhead.
  3. **Native 16-bit `bfloat16` (~63 GiB VRAM) vs 4-bit `NF4` (~20 GiB VRAM)** on identical `Qwen2.5-32B-Instruct` weights.
  4. **Official MLPerf Inference LoadGen (`Offline`, `SingleStream`, `Server` Poisson arrivals)** alongside **concurrent batch scaling (`batch_size = 1, 2, 4, 8`)** and **prefill vs decode workload shapes**.

Serving metrics and task capability metrics are kept strictly separate and never collapsed into a composite score.

## 2. Subprocess Isolation & Cold-Start Measurement

Sequential in-process loading of multiple 32B–72B models in Python leaves behind CUDA caching-allocator blocks and C++ quantization buffers that distort resident VRAM measurements. `bench/runner.py` spawns a fresh OS child process (`--single-arm <arm>`) for every deployment arm:

- `baseline_vram_mib` is verified near `0 MiB` before `AutoModelForCausalLM.from_pretrained`.
- `load_time_s` measures end-to-end weight loading and GPU placement (`torch.cuda.synchronize()`).
- `resident_vram_mib` records physical NVML GPU memory occupied by the loaded model prior to inference.
- A warmup generation executes and clears transient buffers before timed trials begin.

## 3. Exact Token-Controlled Serving Suites

### First-Token & Decode Instrumentation (`FirstTokenTimer`)

Inside `model.generate`, a custom `LogitsProcessor` calls `torch.cuda.synchronize()` and records `first_token_ts` immediately upon completion of step 0 (the prefill forward pass producing the first output token's logits):

- **Time To First Token (`ttft_ms`)**: `(first_token_ts - t_start) * 1000`
- **Prefill Throughput (`prefill_tps`)**: `(batch_size * isl) / (first_token_ts - t_start)`
- **Inter-Token Latency (`itl_ms`)**: `(t_end - first_token_ts) * 1000 / (osl - 1)`
- **Per-Stream Decode Speed (`stream_decode_tps`)**: `(osl - 1) / (t_end - first_token_ts)`
- **Aggregate Output Throughput (`output_tps`)**: `(batch_size * osl) / (t_end - t_start)`

Token counts are strictly controlled: input tensors are sliced to exact `isl` token IDs across every batch row, and generation enforces `min_new_tokens = osl`, `max_new_tokens = osl`, `do_sample = False`.

### Suite A: `batch_capacity`

- Fixed `ISL = 128`, `OSL = 128`, `repeats = 2` across `batch_size` $\in \{1, 2, 4, 8\}$.
- Quantifies how A100 HBM2e bandwidth amortizes weight reads across concurrent sequences and where compute saturation increases TTFT.

### Suite B: `shape`

- Fixed `batch_size = 1` across four `ISL -> OSL` profiles:
  - `short_chat` (`128 -> 128`)
  - `structured_extract` (`512 -> 192`)
  - `long_context_rag` (`2048 -> 128`)
  - `long_generation` (`256 -> 384`)

### Suite C: Official MLPerf Inference (`mlcommons-loadgen 6.0.17`)

- Executes `TestScenario.Offline`, `TestScenario.SingleStream`, and `TestScenario.Server` (Poisson arrival schedule drained by a dynamic-batching GPU worker thread) with `use_token_latencies = True` and `FirstTokenComplete` token-level callbacks. See [mlperf.md](mlperf.md) for the full SUT/QSL design and SLO definitions (`TTFT <= 2000 ms`, `TPOT <= 200 ms`).

## 4. 10 Hz NVML Hardware & Energy Telemetry

During every timed generation window, `GpuTelemetrySampler` polls `pynvml` every `100 ms` for instantaneous board power (`W`), physical memory used (`MiB`), SM utilization (`%`), and GPU temperature (`°C`). Total GPU energy (`gpu_energy_j`) is computed via trapezoidal integration of power over time, yielding **Joules per generated output token (`j_per_output_token`)**.

## 5. Multi-Domain Verifiable Capability Suite (16 Tasks)

Each deployment runs 16 deterministic (`do_sample = False`) tasks across four categories (`configs/tasks.jsonl`):

1. **Bilingual Nested JSON Extraction (`json_01`..`json_04`, EN & ZH)** — Verifies exact schema keys, nested array ordering/lengths, and multi-line invoice/contract arithmetic.
2. **Executable Python Software Engineering (`code_01`..`code_04`)** — Synthesizes data structures and algorithms (`TTLCache`, lexicographical cycle-detecting topological sort, $O(N \log N)$ weighted interval scheduling, exact sliding-window medians), graded by executing isolated `unittest`/assertion suites in `subprocess.run`.
3. **Mathematical Reasoning (`math_01`..`math_04`)** — Multi-step combinatorics, cluster goodput volume, Bayesian posterior precision, and modular exponentiation.
4. **Strict Structural & Lexical Constraints (`inst_01`..`inst_04`, EN & ZH)** — Exact non-empty line counts, mandatory line prefixes, required domain terms, forbidden words, and word-count ceilings.

### Strict Raw Contract vs Adapter Recovery

Every task is scored twice:
- **Strict Raw (`strict_pass`)**: Grades the raw string directly against the prompt's formatting contract (e.g., raw `json.loads` with no code fences, or `FINAL_ANSWER: <num>` with no preamble).
- **Adapter Recovered (`recovered_pass`)**: Strips `<think>...</think>` reasoning blocks and unwraps a single Markdown code fence before running the exact same programmatic verifier. This quantifies how much capability is hidden behind reasoning traces or Markdown habits.
