# Model Selection (`feature/A100`: 32.8B to 72.7B Open-Weight Cohort)

All models below 32B parameters were removed on `feature/A100` to focus exclusively on high-capacity open-weight checkpoints enabled by the **80 GiB HBM2e** memory of the **NVIDIA A100-SXM4-80GB**.

## Registered Deployments (`configs/models.json`)

| Arm | Display Name | Upstream Checkpoint | Params | Quant / Compute | Cohort | Specialization | License |
|---|---|---|---|---|---|---|---|
| `qwen25_32b` | Qwen2.5-32B-Instruct | `Qwen/Qwen2.5-32B-Instruct` | 32.76B | NF4 (`bfloat16`) | `flagship_32b` | General Instruct Baseline | Apache-2.0 |
| `qwen3_32b` | Qwen3-32B | `Qwen/Qwen3-32B` | 32.76B | NF4 (`bfloat16`) | `flagship_32b` | Next-Gen Hybrid (Direct Mode) | Apache-2.0 |
| `qwen25_coder_32b` | Qwen2.5-Coder-32B-Instruct | `Qwen/Qwen2.5-Coder-32B-Instruct` | 32.76B | NF4 (`bfloat16`) | `flagship_32b` | Code & Software Engineering | Apache-2.0 |
| `deepseek_r1_32b` | DeepSeek-R1-Distill-Qwen-32B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | 32.76B | NF4 (`bfloat16`) | `flagship_32b` | Chain-of-Thought Reasoning | MIT |
| `llama33_70b` | Llama-3.3-70B-Instruct | `meta-llama/Llama-3.3-70B-Instruct` | 70.55B | NF4 (`bfloat16`) | `flagship_70b` | 70B Dense Flagship (Llama Family) | Llama-3.3 |
| `qwen25_72b` | Qwen2.5-72B-Instruct | `Qwen/Qwen2.5-72B-Instruct` | 72.71B | NF4 (`bfloat16`) | `flagship_70b` | 72B Dense Flagship (Qwen Family) | Qwen |
| `mistral_large_123b` | Mistral-Large-2407 (123B) | `mistralai/Mistral-Large-Instruct-2407` | 122.61B | NF4 (`bfloat16`) | `ultra_123b` | 123B Ultra-Scale Frontier Flagship (~65 GiB) | Mistral-Research |
| `qwen25_32b_bf16` | Qwen2.5-32B-Instruct (BF16) | `Qwen/Qwen2.5-32B-Instruct` | 32.76B | Native `BF16` | `precision_bf16` | Unquantized 16-bit Reference (~63 GiB) | Apache-2.0 |

## Cohort Rationale

1. **Controlled 32.8B Architecture & Post-Training Comparison (`flagship_32b`)**:
   Holding parameter count fixed at ~32.8B under uniform 4-bit NF4 quantization isolates post-training and generational differences across generalist (`Qwen2.5-32B-Instruct`), next-generation (`Qwen3-32B` with `enable_thinking=False` for matched non-CoT latency), code-specialized (`Qwen2.5-Coder-32B-Instruct`), and reasoning-distilled (`DeepSeek-R1-Distill-Qwen-32B`) checkpoints.
2. **Single-GPU 70B–72B Flagship Scaling (`flagship_70b`)**:
   70B+ models exceed 24 GiB and 32 GiB consumer GPUs even at 4-bit (~39–43 GiB resident + KV cache). On an 80 GiB A100, both `Llama-3.3-70B-Instruct` and `Qwen2.5-72B-Instruct` run entirely in single-GPU HBM2e up to `batch_size = 8`, providing a direct cross-family comparison between Meta's Llama 3.3 and Qwen 2.5 at 70B+ scale.
3. **Full-Precision 16-bit Reference (`precision_bf16`)**:
   An 80 GiB A100 is large enough to host `Qwen2.5-32B-Instruct` in native unquantized `torch.bfloat16` (~62–65 GiB HBM2e). Benchmarking `qwen25_32b_bf16` alongside `qwen25_32b` (`NF4`) directly measures the throughput trade-off between BitsAndBytes on-the-fly NF4 dequantization overhead and 4× larger BF16 HBM2e weight traffic.
