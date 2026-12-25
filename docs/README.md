# Documentation Index (`feature/A100`)

This standalone branch (`feature/A100`) benchmarks **large-scale open-weight LLMs (32.8B to 72.7B parameters)** natively on an **NVIDIA A100-SXM4-80GB** (`81,920 MiB` HBM2e) GPU. It is intentionally maintained separately from `main` (which targets constrained 6 GiB laptop inference) and is **not intended to be merged into `main`**.

Two orthogonal evaluation layers are measured on identical hardware and reported without combining them into an artificial single score:

1. **Serving & Hardware Telemetry Layer** — Measures batch concurrency scaling (`batch_size` 1 to 8), workload context/output shapes (up to 2,048-token prefill and 384-token generation), exact prefill Time To First Token (`TTFT`), Inter-Token Latency (`ITL`), steady-state decode speed, 10 Hz NVML board power (`W`), integrated energy per token (`J/tok`), and HBM2e memory footprint (`MiB`), plus a native **16-bit BF16 vs 4-bit NF4** precision study.
2. **Verifiable Multi-Domain Capability Layer** — Evaluates deterministic greedy outputs across 16 programmatic tasks spanning **Bilingual (EN/ZH) Nested JSON Extraction**, **Unit-Tested Python Software Engineering**, **Mathematical Reasoning**, and **Strict Structural Instruction Constraints**, comparing strict raw output compliance against adapter recovery (stripping `<think>` reasoning traces and Markdown code fences).

## Core Documentation (English)

| Document | Coverage |
|---|---|
| [results.md](results.md) | Complete measured findings across all 32B–123B deployments, MLPerf Inference scenarios, batch scaling, BF16 vs NF4 precision, and 16-task capability tables. |
| [mlperf.md](mlperf.md) | Official MLCommons LoadGen (`mlcommons-loadgen 6.0`) LLM integration (`Offline`, `SingleStream`, `Server` Poisson arrivals, `FirstTokenComplete` TTFT & TPOT). |
| [methodology.md](methodology.md) | Experimental protocol, token-controlled batch/shape sweeps, LogitsProcessor TTFT timing, NVML energy integration, and task verifiers. |
| [model-selection.md](model-selection.md) | Selection rationale, parameter counts, quantization modes, and licenses for the 32.8B–72.7B cohort. |
| [environment.md](environment.md) | NVIDIA A100-SXM4-80GB hardware specs, NVMe scratch storage layout, CUDA/PyTorch/Flash-SDPA software stack, and reproduction commands. |
| [architecture.md](architecture.md) | Repository architecture, subprocess-isolated GPU execution flow, and data-to-dashboard pipeline. |
| [troubleshooting.md](troubleshooting.md) | High-VRAM engineering pitfalls and fixes (Transformers v5 `BatchEncoding`, NVMe cache routing, CUDA fragmentation, `<think>` token budgets). |
| [references.md](references.md) | Cited systems and quantization literature (NF4/QLoRA, FlashAttention-2, roofline prefill vs decode analysis, reasoning distillation). |

## Interactive Dashboard & Figures

- **Static Interactive Webpage**: [index.html](index.html) (rendered client-side with vendored `assets/plotly.min.js` from `data/current.json`)
- **Vector & High-DPI Figures**: `assets/figures/a100-*.svg` and `assets/figures/a100-*.png`

## 中文文档 (Chinese)

| 文档 | 内容说明 |
|---|---|
| [zh/results-analysis.md](zh/results-analysis.md) | A100 80GB 环境下 32B–72B 开源大模型实测结果深度分析（吞吐扩展、显存/能耗、BF16 vs NF4 精度对比及四领域能力拆解）。 |
| [zh/problems-and-solutions.md](zh/problems-and-solutions.md) | 从 6 GiB 笔记本迁移至 A100 80GB 的工程清理、磁盘扩容、进程级显存隔离与评测架构重构总结。 |
