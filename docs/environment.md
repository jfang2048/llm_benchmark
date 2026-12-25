# Hardware & Software Environment

All measurements on `feature/A100` are captured directly on an **NVIDIA A100-SXM4-80GB** accelerator with high-speed local NVMe scratch storage. Exact runtime versions are recorded automatically in `results/current/a100-80gb/manifest.json`.

## Hardware Profile

| Component | Specification |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB (Ampere SM80) |
| GPU Memory | 81,920 MiB (80 GiB HBM2e, ~2.0 TB/s memory bandwidth) |
| GPU TDP / Power Cap | 400 W (monitored at 10 Hz via NVML) |
| Precision Support | Native `bfloat16` Tensor Cores + INT4/NF4 weight dequantization |
| Model Cache Storage | Local NVMe scratch (`/mnt/local-scratch/hf_cache`, 369 GiB capacity) |

## Software Stack

| Layer | Version / Configuration |
|---|---|
| OS / Kernel | Linux x86_64 |
| NVIDIA Driver / CUDA | Driver `580.82.07`, CUDA `13.0` (`torch` `+cu130`) |
| PyTorch | `2.14.1+cu130` (`torch.backends.cuda.flash_sdp_enabled() == True`) |
| Attention Kernel | PyTorch Flash SDPA (`attn_implementation="sdpa"`) |
| Transformers | `5.24.1` |
| Quantization Backend | `bitsandbytes 0.51.0` (4-bit NF4, double quantization, `bfloat16` compute) |
| Hardware Telemetry | `nvidia-ml-py` (`pynvml`) sampling at 100 ms intervals |

## Storage Hygiene for 32B–72B Weights

A full 32B–72B model sweep downloads ~190 GiB of safetensors shards. Storing Hugging Face blobs on a small root overlay filesystem quickly triggers `ENOSPC`. On this machine:

1. `HF_HOME` (and `/root/.cache/huggingface`) is routed to `/mnt/local-scratch/hf_cache` on the dedicated 369 GiB NVMe scratch volume.
2. `bench/runner.py` includes an automatic disk-headroom guard (`_maybe_prune_hf_cache`) that prunes completed model caches if free scratch space drops below 75 GiB before pulling 70B/72B weights.
3. Each model runs in a dedicated child process (`python3 -m bench.runner --single-arm <arm>`), guaranteeing that GPU HBM2e returns to `0 MiB` before the next model loads.

## Reproducing the Benchmark

```bash
# 1. Validate configs and run unit tests
make validate test

# 2. Run all 32B-72B benchmarks on NVIDIA A100 80GB (resumable per arm)
make benchmark

# 3. Rebuild figures (SVG + PNG) and static interactive dashboard (docs/index.html)
make report

# 4. Run repository hygiene & security gate
make security
```
