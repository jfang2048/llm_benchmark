# Benchmark Results (`feature/A100`)

This directory stores curated, machine-readable telemetry and evaluation outputs measured on an **NVIDIA A100-SXM4-80GB** (`81,920 MiB` HBM2e) GPU across **32.8B to 72.7B** open-weight models.

All legacy 6 GiB laptop / GGUF / Docker result trees from `main` have been removed on this standalone `feature/A100` branch so every file reflects native A100 80GB execution.

## Layout

- `current/a100-80gb/` — Canonical curated dataset feeding `docs/data/current.json`, `docs/index.html`, and `docs/assets/figures/*.svg`:
  - `manifest.json` — Hardware, NVIDIA driver, CUDA, PyTorch, Transformers, BitsAndBytes versions, and run counts.
  - `models_summary.tsv` — Per-deployment overview (parameters, quantization, cold load time, resident & peak VRAM at Batch=1 and Batch=8, TTFT, throughput, and 16-task strict/recovered scores).
  - `batch_capacity_aggregate.tsv` & `batch_capacity_repeats.tsv` — Controlled token-length (`ISL=128`, `OSL=128`) batch concurrency sweep across `batch_size` in `{1, 2, 4, 8}`.
  - `shape_aggregate.tsv` & `shape_repeats.tsv` — Context and generation shape profiles (`128->128`, `512->192`, `2048->128`, `256->384`).
  - `tasks_summary.tsv` & `tasks_details.tsv` — Domain-level Wilson intervals and per-task verdicts across all 16 verifiable tasks.
  - `mlperf_scenarios.tsv` — Official MLCommons LoadGen (`mlperf_loadgen 6.0.17`) metrics across `Offline`, `SingleStream`, and `Server` (Poisson arrival) scenarios.
  - `arms/<arm>.json` — Resumable per-arm checkpoint payloads produced by isolated child processes.
