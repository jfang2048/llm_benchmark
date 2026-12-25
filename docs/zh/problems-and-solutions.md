# 从 6 GiB 笔记本迁移至 NVIDIA A100 (80GB) 的工程清理与架构重构

本文档记录 `feature/A100` 独立分支的清理背景、关键工程问题及解决方案。该分支专门服务于 **NVIDIA A100-SXM4-80GB** 上的 **32B–72B 开源大模型评测**，与面向 6 GiB 笔记本的 `main` 分支保持物理隔离（默认不合入 `main`）。

## 1. 历史遗留问题与清理范围

在本次重构之前，仓库及运行环境存在四类典型问题：

1. **分支混杂大量 6 GiB 笔记本遗产**：包含仅适用于消费级小显存的 Docker `llama.cpp`（CUDA arch 86）构建文件、0.8B–9B GGUF 模型配置、Prometheus/Grafana 容器编排以及旧版 `v1`/`v2` 静态历史页面。
2. **根分区磁盘空间耗尽（95% 占用）**：先前下载的 8B/14B/32B/72B 权重全部堆积在根分区 `/root/.cache/huggingface`（占用 221 GiB，仅剩 15 GiB），而挂载在 `/mnt/local-scratch` 的 369 GiB 高速 NVMe 本地盘却处于闲置状态。
3. **API 兼容错误与不良提交记录**：先前脚本在 `transformers 5.x` 下因 `apply_chat_template` 默认返回 `BatchEncoding` 字典而触发运行报错，随后在旧提交中混入了模拟数据、机械全局替换产生的 `"A100 Laptop 6 GiB"` 错误文本以及临时邮箱身份。
4. **Notebook 内核驻留显存污染**：交互式内核中残留的 8B 模型占用了约 6 GiB 显存，影响 80 GiB 全容量基准测试。

## 2. 核心工程解决方案

### 方案 A：Git 分支历史净室重置（仅限 `feature/A100`）

- 保持 `main` 分支与提交完全不动；将 `feature/A100` 硬重置回干净分叉基线，彻底抹除包含错误替换、失败记录与模拟数据的旧提交链，并同步强制更新远端 `origin/feature/A100`。
- 移除所有 32B 以下的小模型配置、Docker/GGUF 脚本、6 GiB 旧图表及历史目录，使 `feature/A100` 成为纯粹的 A100 80GB 大模型基准分支。

### 方案 B：NVMe 高速缓存路由与自动磁盘水位守护

- 清理旧的 8B/14B 缓存文件，将 `/root/.cache/huggingface` 软链接至拥有 **350 GiB 可用空间**的 `/mnt/local-scratch/hf_cache`。
- 在 `bench/runner.py` 中实现 `_maybe_prune_hf_cache` 自动水位守护：在拉取 70B/72B 大权重前检查剩余空间，若低于安全阈值则自动回收已完成评测的模型缓存，彻底杜绝 `ENOSPC`。

### 方案 C：子进程级 CUDA 显存零残留隔离

- 连续在同一 Python 进程中加载多个 32B–72B 模型（尤其是 63 GiB 的原生 BF16 32B 模型）极易产生显存碎片。
- `bench/runner.py` 对每个模型部署采用独立子进程（`--single-arm <arm>`）执行：进程退出后操作系统与 NVIDIA 驱动自动将 HBM2e 显存归零（`0 MiB / 81920 MiB`），保证每个模型的加载耗时、常驻显存与峰值显存完全独立、精确可复现。

### 方案 D：精确首 Token 延迟（TTFT）与双轨格式评分

- **LogitsProcessor 硬件同步计时**：通过自定义 `FirstTokenTimer(LogitsProcessor)` 在第 0 步 Prefill 结束瞬间执行 `torch.cuda.synchronize()`，精确分离 Prefill 吞吐（`prefill_tps`）、首字延迟（`ttft_ms`）与稳态自回归解码速度（`stream_decode_tps` / `itl_ms`）。
- **10 Hz NVML 功耗积分**：后台线程以 100 ms 间隔采集 A100 板卡实时功耗（W）、显存与温度，用梯形积分计算每生成 1 个 Token 的真实焦耳能耗（`J/tok`）。
- **严格契约 vs 适配器恢复评分**：针对 `DeepSeek-R1-Distill-Qwen-32B` 等推理模型的 `<think>...</think>` 思维链及常见的 Markdown 代码块包裹习惯，同时记录原始严格通过率（`strict_pass`）与剥离思维链/代码块后的恢复通过率（`recovered_pass`），客观呈现模型真实能力与格式遵循度。
