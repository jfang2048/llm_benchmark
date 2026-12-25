# What Runs Best on an 80 GiB NVIDIA A100? (32B to 123B Open-Weight Benchmark)

> **Dedicated High-VRAM Branch (`feature/A100`)** — This standalone branch benchmarks **32.8B to 122.6B (123B)** open-weight LLMs natively on an **NVIDIA A100-SXM4-80GB** (`81,920 MiB` HBM2e). Consumer 6 GiB laptop experiments live separately on `main` and are intentionally not merged with this branch.

Removing the 6–24 GiB consumer VRAM ceiling changes which models you can run and how they behave. On a single **80 GiB A100**, we ran eight large open-weight deployments spanning **32.8B, 70.6B, 72.7B, and 122.6B parameters** across **MLCommons LoadGen (`mlcommons-loadgen 6.0.17`)**, concurrent batch scaling (`Batch 1 -> 8`), context/output workload shapes (up to `2,048` prefill tokens), 10 Hz NVML power & energy telemetry, **native 16-bit `bfloat16` vs 4-bit `NF4`**, and **16 verifiable multi-domain tasks**.

![NVIDIA A100 80GB Capability vs VRAM and Batch Throughput](docs/assets/figures/a100-overview-pareto.svg)

*Left: 16-task capability pass rate versus peak HBM2e memory (hollow circle = strict raw output, solid marker = after `<think>` / code-fence adapter recovery). Right: single-stream (`Batch=1`) versus concurrent (`Batch=8`) token throughput.*

---

## Headline Findings

1. **Generation quality beats raw parameter count on 16 verifiable tasks.** At `19.7 GiB` peak VRAM, **`Qwen3-32B` (NF4)** achieved the highest overall score (**`68.8%`, 11/16**), solving **3 of 4** multi-step math problems and **4 of 4** strict structural constraints — edging out **`Llama-3.3-70B-Instruct`** (**`62.5%`, 10/16** at `38.8 GiB`) and **`Mistral-Large-2407 (123B)`** (**`50.0%`, 8/16** at `62.6 GiB`).
2. **Native 16-bit `bfloat16` is 55% faster than 4-bit `NF4` when 80 GiB HBM2e fits the weights.** Running `Qwen2.5-32B-Instruct` in unquantized `BF16` (`63.0 GiB` VRAM) delivered **`107.16 tok/s` at Batch=8** (`107.01 tok/s` in MLPerf `Offline`) versus `69.11 tok/s` in BitsAndBytes `NF4`, cut single-stream TTFT by **48%** (`81.7 ms` vs `156.6 ms`), and reduced GPU energy per token by **39%** (`2.26` vs `3.72 J/tok`) by avoiding per-layer software NF4 dequantization kernels.
3. **Single-GPU 70B–123B serving works without tensor-parallel overhead.** `Llama-3.3-70B` (`39.3 GiB`), `Qwen2.5-72B` (`40.9 GiB`), and **`Mistral-Large-2407 123B` (`63.4 GiB`)** all run up to `Batch=8` and `2,048`-token context entirely inside one A100's HBM2e, reaching `43.7`, `43.3`, and `30.3 tok/s` respectively.
4. **Parser contracts make or break reasoning and coding models.** `DeepSeek-R1-Distill-Qwen-32B` scored **`0/16` (`0%`)** under strict raw parsing because every reply begins with `<think>...</think>`, yet adapter recovery unlocked **`8/16` (`50.0%`)** and the top **Bilingual JSON Extraction** score (**`75%`, 3/4**). Conversely, **`Qwen2.5-Coder-32B-Instruct`** achieved the highest strict unadapted score (**`56.2%`, 9/16**), emitting clean executable Python that passed unit tests directly.

---

## Summary Scorecard (NVIDIA A100-SXM4-80GB)

| Deployment | Params | Precision | Peak VRAM (BS=1 / 8) | BS=1 &rarr; BS=8 `tok/s` | MLPerf Offline / SingleStream | p90 TTFT / TPOT | 16-Task Strict &rarr; Recovered |
|---|---:|---|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32.8B | NF4 | 19.7 / 20.2 GiB | 7.81 &rarr; 57.29 | 57.53 / 7.86 tok/s | 171 / 128 ms | 43.8% &rarr; **68.8%** (11/16) |
| **Llama-3.3-70B-Instruct** | 70.6B | NF4 | 38.8 / 39.3 GiB | 7.71 &rarr; 43.70 | 42.60 / 7.68 tok/s | 288 / 130 ms | 37.5% &rarr; **62.5%** (10/16) |
| **Qwen2.5-32B-Instruct (BF16)** | 32.8B | **BF16** | **62.4 / 63.0 GiB** | **13.91 &rarr; 107.16** | **107.01 / 14.10 tok/s** | **77 / 72 ms** | 43.8% &rarr; **62.5%** (10/16) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | NF4 | 19.6 / 20.4 GiB | 9.79 &rarr; 70.13 | 69.17 / 9.74 tok/s | 150 / 103 ms | **56.2%** &rarr; 56.2% (9/16) |
| **Qwen2.5-32B-Instruct** | 32.8B | NF4 | 19.9 / 20.5 GiB | 9.56 &rarr; 69.11 | 69.13 / 9.77 tok/s | 152 / 103 ms | 37.5% &rarr; 56.2% (9/16) |
| **DeepSeek-R1-Distill-Qwen-32B** | 32.8B | NF4 | 19.6 / 20.4 GiB | 9.87 &rarr; 70.35 | 68.58 / 9.76 tok/s | 153 / 105 ms | 0.0% &rarr; 50.0% (8/16) |
| **Qwen2.5-72B-Instruct** | 72.7B | NF4 | 40.3 / 40.9 GiB | 7.54 &rarr; 43.30 | 42.22 / 7.45 tok/s | 289 / 132 ms | 43.8% &rarr; 50.0% (8/16) |
| **Mistral-Large-2407 (123B)** | **122.6B** | NF4 | **62.6 / 63.4 GiB** | 6.90 &rarr; 30.27 | 29.32 / 6.84 tok/s | 483 / 141 ms | 25.0% &rarr; 50.0% (8/16) |

---

## MLPerf Inference (`mlcommons-loadgen 6.0`) & Batch Scaling

Every model was benchmarked through official C++ `mlperf_loadgen` bindings across **`Offline`** (coalesced max throughput), **`SingleStream`** (sequential token latency), and **`Server`** (open-loop Poisson arrivals at `0.25 QPS` with dynamic GPU batching and `FirstTokenComplete` token hooks):

![MLPerf LoadGen Scenarios on A100 80GB](docs/assets/figures/a100-mlperf-scenarios.svg)

![Batch Concurrency Scaling on A100 80GB](docs/assets/figures/a100-batch-scaling.svg)

All eight deployments — up to **123B Mistral-Large** (`483.0 ms` p90 TTFT, `141.2 ms` p90 TPOT) — meet MLPerf's `TTFT <= 2000 ms` and `TPOT <= 200 ms` interactive targets in `SingleStream`, while `Batch=8` concurrency slashes GPU energy cost per generated token by **3.6&times; to 7.4&times;**.

---

## Precision & Multi-Domain Capability Visuals

![Qwen2.5-32B Native BF16 vs 4-bit NF4 Precision Study](docs/assets/figures/a100-precision-bf16-vs-nf4.svg)

![16-Task Multi-Domain Capability Breakdown](docs/assets/figures/a100-capability-domains.svg)

---

## Quick Start & Reproduction

```bash
# 1. Validate >=32B registry, benchmark config, and run unit tests
make validate test

# 2. Execute resumable 32B-123B + MLPerf LoadGen suite on NVIDIA A100 80GB
make benchmark

# 3. Regenerate SVG/PNG figures, docs/data/current.json, and docs/index.html
make report

# 4. Run repository security & hygiene gate
make security
```

## Documentation & Artifacts

- **Interactive Webpage**: [`docs/index.html`](docs/index.html) (static client-side Plotly dashboard; open locally or serve `docs/`)
- **English Docs**: [Full Results](docs/results.md) &middot; [MLPerf LoadGen Integration](docs/mlperf.md) &middot; [Methodology](docs/methodology.md) &middot; [Model Selection (32B–123B)](docs/model-selection.md) &middot; [Hardware Environment](docs/environment.md) &middot; [Architecture](docs/architecture.md) &middot; [Troubleshooting](docs/troubleshooting.md) &middot; [References](docs/references.md) &middot; [Docs Index](docs/README.md)
- **中文文档**: [A100 80GB 实测结果深度分析](docs/zh/results-analysis.md) &middot; [工程清理与架构重构总结](docs/zh/problems-and-solutions.md)
- **Curated Data**: [`results/current/a100-80gb/`](results/current/a100-80gb/) (`models_summary.tsv`, `mlperf_scenarios.tsv`, `batch_capacity_aggregate.tsv`, `shape_aggregate.tsv`, `tasks_summary.tsv`, `tasks_details.tsv`, `manifest.json`)

Model weights remain governed by their respective [upstream publisher licenses](docs/model-selection.md).
