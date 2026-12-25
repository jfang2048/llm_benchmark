# MLPerf Inference Evaluation (`mlcommons-loadgen 6.0`)

To ground our serving measurements in an industry-standard load generation specification, `feature/A100` integrates the official **MLCommons LoadGen (`mlcommons-loadgen 6.0.17`, `mlperf_loadgen`)** C++ harness directly into `bench/mlperf.py`.

## Evaluated MLPerf LLM Scenarios

Every 32.8B to 122.6B deployment is exercised across three official `mlperf_loadgen` scenarios (`use_token_latencies = True`, `ISL = 128`, `OSL = 64`):

| Scenario | LoadGen Enum | Traffic Arrival Pattern | Primary MLPerf Metrics |
|---|---|---|---|
| **Offline** | `TestScenario.Offline` | All QSL samples arrive simultaneously (`16` samples coalesced into dynamic GPU batches up to `batch_size = 8`). | `Tokens per second`, `Samples per second` |
| **SingleStream** | `TestScenario.SingleStream` | Strictly sequential back-to-back queries (`batch_size = 1`, `6` queries). | `p50 / p90 / p99 First-Token Latency (TTFT)`, `p50 / p90 / p99 Time Per Output Token (TPOT)`, `TPS w/o loadgen overhead` |
| **Server** | `TestScenario.Server` | Open-loop **Poisson arrival stream** (`server_target_qps = 0.25`, `12` queries) drained by an asynchronous dynamic-batching GPU worker thread (`max_batch_size = 8`). | `Completed tokens per second`, `p90 / p99 TTFT & TPOT`, SLO compliance against `TTFT <= 2000 ms` and `TPOT <= 200 ms` |

## Token-Level Instrumentation (`FirstTokenComplete`)

Standard request-only harnesses only report final completion timestamps. Our SUT registers a `LogitsProcessor` hook (`LoadGenFirstTokenHook`) inside PyTorch `model.generate`:

1. **Step 0 (Prefill Completion)**: Calls `torch.cuda.synchronize()` immediately after the initial prefill pass produces first-token logits and invokes `mlperf_loadgen.FirstTokenComplete(...)` with the exact hardware timestamp.
2. **Final Decode Step**: Transfers generated token IDs to pinned host `array('i')` buffers and invokes `mlperf_loadgen.QuerySamplesComplete(...)` with the exact generated token count.
3. **Summary Parsing**: `parse_mlperf_summary()` reads LoadGen's generated `mlperf_log_summary.txt` directly, converting nanosecond percentiles into milliseconds without hand-rolled approximations.

## Machine-Readable Output

All MLPerf scenario rows are written to `results/current/a100-80gb/mlperf_scenarios.tsv`, embedded in `docs/data/current.json`, plotted in `docs/assets/figures/a100-mlperf-scenarios.svg`, and interactively browsable under the **MLPerf Inference** tab in `docs/index.html`.
