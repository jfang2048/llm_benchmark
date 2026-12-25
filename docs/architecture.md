# Repository Architecture (`feature/A100`)

The `feature/A100` branch replaces the legacy Docker/GGUF laptop harness with a native PyTorch + Flash SDPA + BitsAndBytes + NVML execution pipeline designed specifically for **NVIDIA A100-SXM4-80GB** (`80 GiB` HBM2e) and **32B–72B** parameter checkpoints.

```mermaid
flowchart TD
    A["configs/models.json + benchmark.json + tasks.jsonl"] --> B["bench/runner.py (Parent Orchestrator)"]
    B -->|"Isolated subprocess per arm (--single-arm)"| C["PyTorch + Transformers + Flash SDPA + BitsAndBytes"]
    C --> D["NVIDIA A100-SXM4-80GB (80 GiB HBM2e)"]
    D -->|"10 Hz NVML thread"| E["bench/telemetry.py (VRAM, Power W, Energy J, Util %, Temp C)"]
    C -->|"Suite 1: batch_capacity (BS 1..8)"| F["results/current/a100-80gb/arms/<arm>.json"]
    C -->|"Suite 2: shape (128..2048 ISL)"| F
    C -->|"Suite 3: 16 tasks -> bench/tasks.py"| F
    C -->|"Suite 4: MLPerf LoadGen -> bench/mlperf.py"| F
    F --> G["Curated TSVs + manifest.json"]
    G --> H["scripts/generate_current_report.py"]
    H --> I["docs/data/current.json"]
    H --> J["docs/assets/figures/a100-*.svg & .png"]
    H --> K["docs/index.html + docs/assets/dashboard.js"]
```

## Directory Structure

- `configs/` — Single source of truth for the benchmark:
  - `models.json` — Registry of 32.8B–72.7B deployments across `flagship_32b`, `flagship_70b`, and `precision_bf16`.
  - `benchmark.json` — Controlled `ISL`/`OSL` token targets, batch sizes (`1, 2, 4, 8`), workload shape profiles, and telemetry sampling interval.
  - `tasks.jsonl` — 16 pure-ASCII JSONL task prompts and deterministic verifiers across 4 capability domains.
- `bench/` — Core execution package:
  - `config.py` — Registry and JSONL task loader.
  - `telemetry.py` — 10 Hz `pynvml` + `torch.cuda` hardware sampler with trapezoidal power-to-energy integration.
  - `mlperf.py` — Official MLCommons LoadGen (`mlcommons-loadgen 6.0.17`) SUT & QSL harness (`Offline`, `SingleStream`, and `Server` Poisson scenarios with `FirstTokenComplete` TTFT/TPOT tracking).
  - `tasks.py` — Deterministic evaluators for bilingual JSON schemas (strict + fence/`<think>` recovery), isolated subprocess Python unit testing, numeric math verification, and structural constraints.
  - `stats.py` — Mean/median/stddev, percentiles, and Wilson binomial confidence intervals.
  - `runner.py` — Subprocess-isolated GPU benchmark runner and TSV/manifest aggregator.
- `results/current/a100-80gb/` — Curated TSV summaries, `manifest.json`, and resumable per-arm JSON checkpoints.
- `scripts/` — Validation, figure generation, dashboard compilation, and security gate:
  - `validate_config.py` — Enforces schema integrity and verifies every registered model is `>= 30B` parameters.
  - `current_figures.py` — Builds 5 publication-grade `.svg` and `.png` charts from `current.json`.
  - `generate_current_report.py` — Compiles `docs/data/current.json`, all figures, and the self-contained `docs/index.html` dashboard.
  - `security_check.sh` — Pre-push gate blocking model binaries, oversized files, secrets, private paths, and unexpected non-ASCII artifacts.
  - `reproduce.sh` — End-to-end validation, execution, reporting, and security check.
- `docs/` — Technical documentation (English + `docs/zh/` Chinese) and static Plotly dashboard (`docs/index.html`).
- `tests/` — Fast unit test suite (`test_a100_bench.py`) verifying config rules, task evaluators, and statistics.
