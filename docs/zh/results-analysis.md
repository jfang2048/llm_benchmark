# NVIDIA A100 (80GB) 大规模开源模型（32.8B–122.6B）实测结果深度分析

本文档汇总并解读 `feature/A100` 独立分支在单张 **NVIDIA A100-SXM4-80GB**（`81,920 MiB` HBM2e）上的全部真实硬件测试数据。评测覆盖 **32.8B、70.6B、72.7B 直至 122.6B（123B）** 共 8 组开源权重部署，包含官方 **MLCommons LoadGen (`mlcommons-loadgen 6.0.17`)** 三大场景、并发 Batch 扩展、长上下文 Prefill、10 Hz NVML 功耗焦耳积分、原生 16-bit BF16 与 4-bit NF4 精度对照，以及 16 项可程序化验证的多领域能力评测。

完整交互式图表可直接在浏览器打开静态看板 [`../index.html`](../index.html) 查看，原始 TSV 数据位于 [`../../results/current/a100-80gb/`](../../results/current/a100-80gb/)。

---

## 1. 八组 32B–123B 部署全景总览

![A100 80GB 能力与显存/吞吐权衡总览](../assets/figures/a100-overview-pareto.svg)

| 部署模型 | 参数量 | 量化/精度 | 峰值显存 (BS=1 / BS=8) | BS=1 解码速度 | BS=8 总吞吐 | 并发扩展比 | MLPerf Offline | 16 题严格通过 | 16 题恢复后通过 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32.76B | NF4 | 19.65 / 20.20 GiB | 7.83 tok/s | 57.29 tok/s | 7.34&times; | 57.53 tok/s | 43.8% (7/16) | **68.8% (11/16)** |
| **Llama-3.3-70B-Instruct** | 70.55B | NF4 | 38.76 / 39.27 GiB | 7.79 tok/s | 43.70 tok/s | 5.67&times; | 42.60 tok/s | 37.5% (6/16) | **62.5% (10/16)** |
| **Qwen2.5-32B-Instruct (BF16)** | 32.76B | **原生 BF16** | **62.40 / 63.01 GiB** | **13.92 tok/s** | **107.16 tok/s** | **7.70&times;** | **107.01 tok/s** | 43.8% (7/16) | **62.5% (10/16)** |
| **Qwen2.5-Coder-32B-Instruct** | 32.76B | NF4 | 19.57 / 20.42 GiB | 9.83 tok/s | 70.13 tok/s | 7.16&times; | 69.17 tok/s | **56.2% (9/16)** | 56.2% (9/16) |
| **Qwen2.5-32B-Instruct** | 32.76B | NF4 | 19.89 / 20.48 GiB | 9.60 tok/s | 69.11 tok/s | 7.23&times; | 69.13 tok/s | 37.5% (6/16) | 56.2% (9/16) |
| **DeepSeek-R1-Distill-Qwen-32B** | 32.76B | NF4 | 19.57 / 20.42 GiB | 9.90 tok/s | 70.35 tok/s | 7.13&times; | 68.58 tok/s | 0.0% (0/16) | 50.0% (8/16) |
| **Qwen2.5-72B-Instruct** | 72.71B | NF4 | 40.34 / 40.87 GiB | 7.61 tok/s | 43.30 tok/s | 5.74&times; | 42.22 tok/s | 43.8% (7/16) | 50.0% (8/16) |
| **Mistral-Large-2407 (123B)** | **122.61B** | NF4 | **62.64 / 63.39 GiB** | 7.03 tok/s | 30.27 tok/s | 4.39&times; | 29.32 tok/s | 25.0% (4/16) | 50.0% (8/16) |

---

## 2. 四项关键工程发现（第一性原理解读）

### 发现一：单卡 80 GiB HBM2e 的真实边界——直达 123B 稠密模型与 Batch=8 并发

- **32.8B 梯队（NF4）**：显存稳定在 `19.6–20.5 GiB`。消费级 16 GiB 显卡完全无法加载，24 GiB 显卡仅够勉强塞下极限单并发；而在 A100 80GB 上，`Batch=1 -> Batch=8` 仅增加约 `0.6 GiB` KV Cache 显存，总吞吐却呈近似线性放大（**`7.13×–7.34×`**，最高达 `70.35 tok/s`）。
- **70B–72B 旗舰梯队（NF4）**：`Llama-3.3-70B` 与 `Qwen2.5-72B` 峰值显存为 `38.8–41.8 GiB`，超越 24/32 GiB 消费卡上限，但在单张 A100 上无需多卡张量并行（避免 PCIe/NVLink All-Reduce 同步开销），即可跑出 `43.3–43.7 tok/s` 的 8 并发吞吐。
- **123B 超大规模极限（`Mistral-Large-2407 123B` NF4）**：峰值显存达 **`62.6–64.1 GiB`**（连 48 GiB 专业卡 L40S / RTX 6000 Ada 也会 OOM），在单张 80 GiB A100 上不仅零 Offload 稳定运行，且在 `Batch=8` 下仍保持 **`30.27 tok/s`** 的有效生成吞吐。

### 发现二：反直觉真相——在 PyTorch/Transformers 原生路径下，16-bit BF16 比 4-bit NF4 快 55%

![Qwen2.5-32B 原生 BF16 与 4-bit NF4 精度研究](../assets/figures/a100-precision-bf16-vs-nf4.svg)

直觉上，4-bit 权重体积只有 16-bit 的 1/4，似乎应该更快。然而在同一权重 `Qwen2.5-32B-Instruct` 的严格对照中：

- **原生 16-bit `BF16`（63.0 GiB 显存）** 在 `Batch=1` 下达到 **`13.91 tok/s`**（NF4 为 `9.56 tok/s`），在 `Batch=8` 下达到 **`107.16 tok/s`**（NF4 为 `69.11 tok/s`，**快出 55%**）；
- 首字延迟 `TTFT` 从 `156.6 ms` 降至 **`81.7 ms`（降低 48%）**；
- `Batch=8` 下每生成 1 个 Token 的 GPU 真实能耗从 `3.72 J/tok` 降至 **`2.26 J/tok`（节能 39%）**，且 16 题能力评测多做对 1 道数学推理题（`62.5%` vs `56.2%`）。

**原因何在？** A100 SXM4 拥有高达 **2.0 TB/s** 的 HBM2e 显存带宽和原生 Ampere `bfloat16` Tensor Core。在标准 `bitsandbytes` NF4 路径中，每一层线性计算前都需在 GPU 上执行动态反量化（Dequantization）内核，其内核启动与反量化开销抵消了节省的带宽。因此：**当单卡 80 GiB 放得下原生 BF16（如 32B 模型）且使用原生 Transformers 推理时，优先跑 BF16；当模型跨入 70B–123B（BF16 需 140–245 GiB）或需留出超大并发 KV Cache 时，4-bit NF4 则是单卡运行的唯一钥匙。**

### 发现三：官方 MLPerf Inference (`mlcommons-loadgen 6.0`) 场景表现

![MLPerf LoadGen 三大官方场景吞吐与延迟](../assets/figures/a100-mlperf-scenarios.svg)

通过集成官方 C++ 绑定的 `mlperf_loadgen` 并挂载 `FirstTokenComplete` 逐 Token 回调：

- **`SingleStream` 交互延迟达标率 100%**：从 32.8B 直至 **122.6B（`p90 TTFT = 483.0 ms`，`p90 TPOT = 141.2 ms`）**，全部 8 组部署在单流交互场景下均轻松满足 MLPerf 设定的 `TTFT <= 2000 ms` 与 `TPOT <= 200 ms` 延迟指标。
- **`Server` 泊松到达与动态批处理**：在 `0.25 QPS` 泊松随机突发流量下，后台动态凑批（Dynamic Batching）使所有 32B–72B 模型的生成步延迟 `p90 TPOT` 稳定维持在 `71.9–175.1 ms` 达标线以内，而排队等待前序 Batch 完成则主导了尾部的 `p90 TTFT`——这清晰揭示了高负载在线服务为何需要 Continuous Paged Batching（如 vLLM/SGLang 的 Chunked Prefill）。

### 发现四：能力拆解与思维链（`<think>`）/ 代码块解析契约的关键影响

![四领域能力拆解与解析适配器恢复效果](../assets/figures/a100-capability-domains.svg)

1. **代际跃升胜过单纯堆参数**：同为 32.8B NF4，新一代 **`Qwen3-32B`** 以 **`68.8%`（11/16）** 夺得全场能力第一（数学推理达 `75%`），超越了 70B–123B 的早一代稠密模型；**`Llama-3.3-70B-Instruct`** 与 **`Qwen2.5-32B (BF16)`** 以 **`62.5%`（10/16）** 并列第二。
2. **代码专项模型的严格契约优势**：**`Qwen2.5-Coder-32B-Instruct`** 在**不借助任何代码块剥离**的严格原始输出下拿到全场最高的 **`56.2%`（9/16 Strict = 9/16 Recovered）**，直接输出可独立通过单元测试的纯净 Python 代码（代码专项通过率 `75%`）。
3. **推理模型的格式陷阱**：**`DeepSeek-R1-Distill-Qwen-32B`** 因强制前置输出 `<think>...</think>` 思考过程，在严格原始解析下得分为 **`0%`（0/16）**；一旦启用思维链与代码块剥离适配器，其总分立即恢复至 **`50.0%`（8/16）**，并在**中英文复杂嵌套 JSON 提取与发票对账**任务上拿到全场最高分（**`75%`，3/4**），但平均单题耗时也因冗长思维链增至 `54.4 秒`（常规 32B 模型仅需 `6.9–9.5 秒`）。
