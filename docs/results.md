# Measured Benchmark Results (`feature/A100`: 32.8B to 122.6B on NVIDIA A100 80GB)

All numbers below come directly from live hardware runs on a single **NVIDIA A100-SXM4-80GB** (`81,920 MiB` HBM2e, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130` with Flash SDPA, Transformers `5.24.1`, BitsAndBytes `0.51.0`, and MLCommons LoadGen `6.0.17`). Raw tables and per-model checkpoints live under [`../results/current/a100-80gb/`](../results/current/a100-80gb/).

For interactive filtering by cohort, workload shape, and per-task output verdicts, open the static Plotly dashboard at [`index.html`](index.html).

---

## 1. Executive Scorecard Across All Eight Deployments

![NVIDIA A100 80GB Pareto Overview](assets/figures/a100-overview-pareto.svg)

| Deployment | Params | Precision | Peak VRAM (BS=1 / BS=8) | BS=1 Decode | BS=8 Output | Scaling | MLPerf Offline | 16-Task Strict | 16-Task Recovered |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32.76B | NF4 | 19.65 / 20.20 GiB | 7.83 tok/s | 57.29 tok/s | 7.34&times; | 57.53 tok/s | 43.8% (7/16) | **68.8% (11/16)** |
| **Llama-3.3-70B-Instruct** | 70.55B | NF4 | 38.76 / 39.27 GiB | 7.79 tok/s | 43.70 tok/s | 5.67&times; | 42.60 tok/s | 37.5% (6/16) | **62.5% (10/16)** |
| **Qwen2.5-32B-Instruct (BF16)** | 32.76B | **BF16** | **62.40 / 63.01 GiB** | **13.92 tok/s** | **107.16 tok/s** | **7.70&times;** | **107.01 tok/s** | 43.8% (7/16) | **62.5% (10/16)** |
| **Qwen2.5-Coder-32B-Instruct** | 32.76B | NF4 | 19.57 / 20.42 GiB | 9.83 tok/s | 70.13 tok/s | 7.16&times; | 69.17 tok/s | **56.2% (9/16)** | 56.2% (9/16) |
| **Qwen2.5-32B-Instruct** | 32.76B | NF4 | 19.89 / 20.48 GiB | 9.60 tok/s | 69.11 tok/s | 7.23&times; | 69.13 tok/s | 37.5% (6/16) | 56.2% (9/16) |
| **DeepSeek-R1-Distill-Qwen-32B** | 32.76B | NF4 | 19.57 / 20.42 GiB | 9.90 tok/s | 70.35 tok/s | 7.13&times; | 68.58 tok/s | 0.0% (0/16) | 50.0% (8/16) |
| **Qwen2.5-72B-Instruct** | 72.71B | NF4 | 40.34 / 40.87 GiB | 7.61 tok/s | 43.30 tok/s | 5.74&times; | 42.22 tok/s | 43.8% (7/16) | 50.0% (8/16) |
| **Mistral-Large-2407 (123B)** | **122.61B** | NF4 | **62.64 / 63.39 GiB** | 7.03 tok/s | 30.27 tok/s | 4.39&times; | 29.32 tok/s | 25.0% (4/16) | 50.0% (8/16) |

### Key Takeaways

1. **Single-GPU 32B to 123B Envelope**: An 80 GiB A100 comfortably serves 32.8B NF4 models (`~20 GiB`), 70B–72B NF4 flagships (`~39–41 GiB`), and even a **122.6B dense frontier checkpoint (`Mistral-Large-2407 123B` at `63.4 GiB` peak VRAM)** up to `batch_size = 8` without CPU offload or multi-GPU tensor-parallel overhead.
2. **Native BF16 Outruns BitsAndBytes NF4 by 55% on High-Bandwidth HBM2e**: When memory fits (`63.0 GiB` of 80 GiB), unquantized `bfloat16` (`Qwen2.5-32B-Instruct BF16`) reaches **`107.16 tok/s` at Batch=8** versus `69.11 tok/s` for 4-bit NF4 on the exact same checkpoint, while cutting single-stream TTFT nearly in half (`81.7 ms` vs `156.6 ms`).
3. **Generation Upgrade vs Parameter Count**: At 32.8B parameters, `Qwen3-32B` (`11/16`, `68.8%`) outperforms larger earlier-generation dense checkpoints on our 16-task suite, led by its `75%` accuracy on multi-step mathematical reasoning.

---

## 2. Official MLPerf Inference Results (`mlcommons-loadgen 6.0.17`)

Each model was tested under three official MLCommons LoadGen LLM scenarios (`ISL = 128`, `OSL = 64`, `use_token_latencies = True`, `FirstTokenComplete` enabled). Full protocol details appear in [`mlperf.md`](mlperf.md).

![MLPerf LoadGen Scenarios on NVIDIA A100 80GB](assets/figures/a100-mlperf-scenarios.svg)

| Deployment | Offline (`tok/s`) | SingleStream (`tok/s`) | SingleStream p90 TTFT | SingleStream p90 TPOT | Server (`tok/s` @ 0.25 QPS) | Server p90 TPOT | SingleStream SLO (`<=2s` / `<=200ms`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen2.5-32B-Instruct (BF16)** | **107.01** | **14.10** | **76.8 ms** | **72.1 ms** | **15.62** | **71.9 ms** | PASS / PASS |
| **Qwen2.5-Coder-32B-Instruct** | 69.17 | 9.74 | 149.8 ms | 103.2 ms | 14.63 | 101.9 ms | PASS / PASS |
| **Qwen2.5-32B-Instruct (NF4)** | 69.13 | 9.77 | 151.5 ms | 102.7 ms | 14.60 | 102.2 ms | PASS / PASS |
| **DeepSeek-R1-Distill-Qwen-32B** | 68.58 | 9.76 | 152.5 ms | 104.9 ms | 14.63 | 101.5 ms | PASS / PASS |
| **Qwen3-32B** | 57.53 | 7.86 | 171.3 ms | 127.6 ms | 13.54 | 126.6 ms | PASS / PASS |
| **Llama-3.3-70B-Instruct** | 42.60 | 7.68 | 287.7 ms | 130.4 ms | 12.37 | 171.9 ms | PASS / PASS |
| **Qwen2.5-72B-Instruct** | 42.22 | 7.45 | 288.6 ms | 132.3 ms | 13.81 | 175.1 ms | PASS / PASS |
| **Mistral-Large-2407 (123B)** | 29.32 | 6.84 | 483.0 ms | 141.2 ms | 11.72 | 250.5 ms | PASS / PASS |

- **SingleStream Interactive Compliance**: Every deployment — including **123B Mistral-Large (`483.0 ms` TTFT, `141.2 ms` TPOT)** — satisfies MLPerf's `TTFT <= 2000 ms` and `TPOT <= 200 ms` interactive token-latency thresholds in `SingleStream`.
- **Poisson Open-Loop Queueing (`Server` at `0.25 QPS`)**: Under bursty Poisson arrivals without continuous page-level preemption, queued arrivals push `p90 TTFT` above `2.0 s` while dynamic batching keeps `p90 TPOT` under `200 ms` for all 32B–72B models (`71.9 ms` to `175.1 ms`), crossing `250.5 ms` only on the 123B checkpoint.

---

## 3. Batch Concurrency Scaling & Energy Amortization

Controlled token sweep (`ISL = 128`, exact `OSL = 128`) across `batch_size` $\in \{1, 2, 4, 8\}$ with 10 Hz NVML board power integration:

![A100 Batch Throughput and TTFT Scaling](assets/figures/a100-batch-scaling.svg)

| Deployment | BS=1 `tok/s` | BS=2 `tok/s` | BS=4 `tok/s` | BS=8 `tok/s` | BS=1 &rarr; BS=8 TTFT | BS=1 Energy | BS=8 Energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-32B-Instruct (BF16)** | 13.91 | 27.68 | 55.73 | **107.16** | 81.7 &rarr; 302.5 ms | 16.62 J/tok | **2.26 J/tok** |
| **DeepSeek-R1-Distill-Qwen-32B** | 9.87 | 19.52 | 38.63 | 70.35 | 147.3 &rarr; 366.1 ms | 14.24 J/tok | 3.71 J/tok |
| **Qwen2.5-Coder-32B-Instruct** | 9.79 | 19.47 | 38.48 | 70.13 | 143.6 &rarr; 363.5 ms | 14.22 J/tok | 3.69 J/tok |
| **Qwen2.5-32B-Instruct (NF4)** | 9.56 | 18.43 | 36.48 | 69.11 | 156.6 &rarr; 362.4 ms | 13.89 J/tok | 3.72 J/tok |
| **Qwen3-32B** | 7.81 | 15.54 | 30.73 | 57.29 | 174.1 &rarr; 394.0 ms | 13.94 J/tok | 3.92 J/tok |
| **Llama-3.3-70B-Instruct** | 7.71 | 15.24 | 22.93 | 43.70 | 287.6 &rarr; 786.7 ms | 25.60 J/tok | 5.27 J/tok |
| **Qwen2.5-72B-Instruct** | 7.54 | 14.85 | 22.73 | 43.30 | 289.4 &rarr; 799.4 ms | 26.29 J/tok | 5.35 J/tok |
| **Mistral-Large-2407 (123B)** | 6.90 | 11.36 | 16.00 | 30.27 | 483.7 &rarr; 1367.0 ms | 38.22 J/tok | 8.57 J/tok |

Batching 8 concurrent requests amortizes HBM2e weight reads across sequences, reducing GPU energy per generated token by **3.6&times; to 7.4&times;** while adding less than `1.0 GiB` of extra KV-cache VRAM on GQA architectures.

---

## 4. Context & Workload Shape Scaling (Up to 2,048 Prefill Tokens)

![Prefill Speed and Energy by Workload Shape](assets/figures/a100-shape-prefill-decode.svg)

| Deployment | `128->128` Prefill | `512->192` Prefill | `2048->128` Prefill | `2048->128` TTFT | `256->384` Decode | `2048` Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-32B-Instruct (BF16)** | 1,567 tok/s | 3,219 tok/s | **3,433 tok/s** | **596.6 ms** | **14.05 tok/s** | 63.43 GiB |
| **Qwen2.5-32B-Instruct (NF4)** | 779 tok/s | 2,229 tok/s | 3,132 tok/s | 653.9 ms | 9.63 tok/s | 20.74 GiB |
| **Qwen2.5-Coder-32B-Instruct** | 892 tok/s | 2,287 tok/s | 3,122 tok/s | 656.0 ms | 9.77 tok/s | 20.69 GiB |
| **DeepSeek-R1-Distill-Qwen-32B** | 898 tok/s | 2,313 tok/s | 3,122 tok/s | 656.1 ms | 9.84 tok/s | 20.69 GiB |
| **Qwen3-32B** | 737 tok/s | 2,044 tok/s | 2,842 tok/s | 720.8 ms | 6.81 tok/s | 20.69 GiB |
| **Llama-3.3-70B-Instruct** | 448 tok/s | 1,047 tok/s | 1,452 tok/s | 1,410.6 ms | 7.86 tok/s | 40.15 GiB |
| **Qwen2.5-72B-Instruct** | 442 tok/s | 1,032 tok/s | 1,412 tok/s | 1,450.8 ms | 7.51 tok/s | 41.77 GiB |
| **Mistral-Large-2407 (123B)** | 266 tok/s | 619 tok/s | 827 tok/s | 2,477.2 ms | 7.09 tok/s | 64.04 GiB |

With Flash SDPA enabled on Ampere SM80, increasing prompt length 16&times; (`128 -> 2,048` tokens) increases prefill Tensor Core efficiency by **3.1&times; to 4.0&times;**, keeping 2,048-token prefill TTFT around `0.60–0.72 s` on 32B models and `1.41–1.45 s` on 70B–72B models.

---

## 5. Precision Study: Native 16-bit BF16 vs 4-bit NF4 (`Qwen2.5-32B-Instruct`)

![BF16 vs NF4 Precision Study on A100 80GB](assets/figures/a100-precision-bf16-vs-nf4.svg)

| Metric | 4-bit `NF4` (`bfloat16` compute) | Native 16-bit `BF16` | Delta (`BF16` vs `NF4`) |
|---|---:|---:|---:|
| Resident Model VRAM | 19.54 GiB | 62.20 GiB | +3.18&times; HBM2e |
| Batch=8 Peak VRAM | 20.48 GiB | 63.01 GiB | +3.08&times; HBM2e |
| Cold Weight Load Time | 145.9 s (on-the-fly quant) | **26.3 s** (direct mmap) | **5.5&times; faster load** |
| Single-Stream TTFT (`128` tok) | 156.6 ms | **81.7 ms** | **48% lower latency** |
| Single-Stream Decode Speed | 9.60 tok/s | **13.92 tok/s** | **+45% faster decode** |
| Batch=8 Output Throughput | 69.11 tok/s | **107.16 tok/s** | **+55% higher throughput** |
| Batch=8 Energy per Token | 3.72 J/tok | **2.26 J/tok** | **39% lower energy/tok** |
| 16-Task Capability (Recovered) | 56.2% (9/16) | **62.5% (10/16)** | **+6.3 pp (+1 math task)** |

**Why is 16-bit faster than 4-bit here?** On PyTorch + `bitsandbytes`, 4-bit NF4 launches software dequantization kernels before matrix multiplications. While fused W4A16 production kernels (such as Marlin/AWQ) recover memory-bandwidth speedups, under standard Hugging Face `transformers` execution an 80 GiB A100 runs a single 32B model substantially faster and more energy-efficiently in native `bfloat16` — whereas NF4 remains indispensable once model size crosses 70B–123B (`140–245 GiB` unquantized).

---

## 6. Multi-Domain Capability Breakdown & Format Recovery

![16-Task Multi-Domain Capability Breakdown](assets/figures/a100-capability-domains.svg)

| Deployment | Bilingual JSON (4) | Python Coding (4) | Math Reasoning (4) | Strict Constraints (4) | Strict Raw Total | Adapter Recovered Total |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 50% (2/4) | 50% (2/4) | **75% (3/4)** | **100% (4/4)** | 43.8% (7/16) | **68.8% (11/16)** |
| **Llama-3.3-70B-Instruct** | 50% (2/4) | **75% (3/4)** | 25% (1/4) | **100% (4/4)** | 37.5% (6/16) | **62.5% (10/16)** |
| **Qwen2.5-32B-Instruct (BF16)** | 50% (2/4) | **75% (3/4)** | 25% (1/4) | **100% (4/4)** | 43.8% (7/16) | **62.5% (10/16)** |
| **Qwen2.5-Coder-32B-Instruct** | 50% (2/4) | **75% (3/4)** | 0% (0/4) | **100% (4/4)** | **56.2% (9/16)** | 56.2% (9/16) |
| **Qwen2.5-32B-Instruct (NF4)** | 50% (2/4) | **75% (3/4)** | 0% (0/4) | **100% (4/4)** | 37.5% (6/16) | 56.2% (9/16) |
| **DeepSeek-R1-Distill-Qwen-32B** | **75% (3/4)** | 0% (0/4)* | 25% (1/4) | **100% (4/4)** | 0.0% (0/16) | 50.0% (8/16) |
| **Qwen2.5-72B-Instruct** | 50% (2/4) | **75% (3/4)** | 0% (0/4) | 75% (3/4) | 43.8% (7/16) | 50.0% (8/16) |
| **Mistral-Large-2407 (123B)** | 50% (2/4) | 50% (2/4) | 0% (0/4) | **100% (4/4)** | 25.0% (4/16) | 50.0% (8/16) |

*\*Note on `DeepSeek-R1-Distill-Qwen-32B`*: Every response opens with a `<think>...</think>` chain-of-thought block. Without an adapter stripping `<think>` and Markdown fences, strict raw parsing scores `0/16`. With the adapter enabled, R1 leads all tested models on **Bilingual JSON Schema & Arithmetic Reconciliation (`75%`, `3/4`)** and achieves `100%` (`4/4`) on strict structural constraints, though verbose multi-hundred-token `<think>` traces on coding tasks hit the 640-token budget ceiling before closing the code block (averaging `54.4 s` per task vs `6.9–9.5 s` on direct-answer 32B models).
