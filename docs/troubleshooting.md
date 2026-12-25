# Troubleshooting & Operational Knowledge Base (A100 80GB)

## 1. Transformers v5 `apply_chat_template` `BatchEncoding` Breakage

- **Symptom**: Calling `inputs = tokenizer.apply_chat_template(messages, return_tensors="pt").to("cuda")` followed by `model.generate(inputs)` or `len(inputs[0])` raises `KeyError: 0` or `ValueError` under `transformers >= 5.0`.
- **Root Cause**: In `transformers 5.x`, `apply_chat_template` defaults to `return_dict=True`, returning a `BatchEncoding` mapping (`{"input_ids": ..., "attention_mask": ...}`) rather than a raw `torch.Tensor`.
- **Fix**: Format text first via `prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)` and tokenize explicitly with `enc = tokenizer(prompt, return_tensors="pt").to("cuda")`, passing `**enc` to `model.generate`.

## 2. Root Overlay Disk Exhaustion (`ENOSPC`) During 32B–72B Downloads

- **Symptom**: Downloading multiple 32B/72B checkpoints fills `/` (`overlay`, ~236 GiB) to 95–100%, causing truncated safetensors downloads and runtime failures.
- **Root Cause**: Default `~/.cache/huggingface` writes to the container overlay root disk rather than the dedicated high-capacity NVMe scratch mount (`/mnt/local-scratch`).
- **Fix**: Redirect `/root/.cache/huggingface` (or `HF_HOME`) to `/mnt/local-scratch/hf_cache` (369 GiB NVMe) and run `bench/runner.py`, whose `_maybe_prune_hf_cache` guard automatically prunes finished model caches when free scratch space drops below 75 GiB.

## 3. Residual VRAM Contamination Across Sequential Large Models

- **Symptom**: Loading a 72B NF4 or 32B BF16 (~63 GiB) model in the same Python process after prior 32B models triggers unexpected CUDA OOM or inflates reported `peak_vram_mib`.
- **Root Cause**: Python object references, IPython output history (`Out`), CUDA caching-allocator pools, and C++ quantization workspaces retain HBM2e reservations even after `torch.cuda.empty_cache()`.
- **Fix**: Execute every model deployment in an isolated child process (`python3 -m bench.runner --single-arm <arm>`), ensuring OS-level teardown returns NVML memory usage to `0 MiB` between models.

## 4. Reasoning Models (`<think>`) Failing Strict JSON / Constraint Parsers

- **Symptom**: `DeepSeek-R1-Distill-Qwen-32B` emits `<think>...</think>` chain-of-thought tokens before outputting valid JSON or code, causing naive `json.loads(raw_output)` checks to score `0%`, or truncating mid-thought if `max_new_tokens` is too small (`128`–`256`).
- **Fix**: Allocate an adequate token budget (`max_new_tokens_reasoning = 1024`) for reasoning checkpoints and evaluate both `strict_pass` (raw contract) and `recovered_pass` (stripping closed `<think>...</think>` blocks and unwrapping a single Markdown code fence in `bench/tasks.py`).

## 5. Pre-Quantized BitsAndBytes Checkpoints Warning on Duplicate `quantization_config`

- **Symptom**: Passing a new `BitsAndBytesConfig` when loading pre-quantized repositories (`*-bnb-4bit`) logs config-override warnings or re-initializes quantization metadata unnecessarily.
- **Fix**: Distinguish `load_mode: "bnb_nf4"` (on-the-fly quantization from BF16 upstream weights) from `load_mode: "prequant_bnb_nf4"` (which honors the checkpoint's embedded `config.json` NF4 `bfloat16` configuration directly).
