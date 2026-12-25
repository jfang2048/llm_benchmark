"""Unit tests for the NVIDIA A100 (80GB) >=32B benchmark configuration and evaluators."""
import json
import unittest

from bench import config, mlperf, stats, tasks


class TestA100Config(unittest.TestCase):
    def test_all_models_are_32b_or_larger(self):
        ms = config.models(enabled_only=False)
        self.assertGreaterEqual(len(ms), 5)
        for m in ms:
            self.assertGreaterEqual(
                m["actual_parameter_count"],
                30_000_000_000,
                f"Model {m['id']} is smaller than 32B class!",
            )

    def test_tasks_schema(self):
        tlist = config.load_tasks()
        self.assertEqual(len(tlist), 16)
        cats = {t["category"] for t in tlist}
        self.assertEqual(
            cats,
            {"json_extraction", "code_generation", "math_reasoning", "instruction_following"},
        )


class TestTaskEvaluators(unittest.TestCase):
    def test_json_strict_vs_think_fence_recovery(self):
        t = [x for x in config.load_tasks() if x["id"] == "json_01"][0]
        payload = json.dumps({
            "incident_id": "INC-2026-0842",
            "region": "eu-west-4",
            "root_cause_service": "kv-router-proxy",
            "duration_minutes": 47,
            "peak_error_pct": 18.4,
            "rollback_commit": "7f3a91c",
            "affected_clusters": ["prod-alpha", "prod-gamma", "analytics-eu"],
        })
        r_strict = tasks.evaluate_task_output(t, payload)
        self.assertTrue(r_strict["strict_pass"])
        self.assertTrue(r_strict["recovered_pass"])

        wrapped = f"<think>Let me compute 14:59 - 14:12 = 47 mins.</think>\n```json\n{payload}\n```"
        r_rec = tasks.evaluate_task_output(t, wrapped)
        self.assertFalse(r_rec["strict_pass"])
        self.assertTrue(r_rec["recovered_pass"])
        self.assertTrue(r_rec["emitted_thinking"])

    def test_code_evaluator(self):
        t = [x for x in config.load_tasks() if x["id"] == "code_04"][0]
        sol = (
            "```python\n"
            "def sliding_window_medians(nums: list[int], k: int) -> list[float]:\n"
            "    if not nums:\n"
            "        return []\n"
            "    out = []\n"
            "    for i in range(len(nums) - k + 1):\n"
            "        w = sorted(nums[i:i+k])\n"
            "        mid = k // 2\n"
            "        out.append(float(w[mid]) if k % 2 == 1 else (w[mid - 1] + w[mid]) / 2.0)\n"
            "    return out\n"
            "```"
        )
        res = tasks.evaluate_task_output(t, sol)
        self.assertFalse(res["strict_pass"])
        self.assertTrue(res["recovered_pass"])

    def test_math_evaluator(self):
        t = [x for x in config.load_tasks() if x["id"] == "math_04"][0]
        res = tasks.evaluate_task_output(t, "FINAL_ANSWER: 26")
        self.assertTrue(res["strict_pass"])
        self.assertTrue(res["recovered_pass"])

    def test_instruction_evaluator(self):
        t = [x for x in config.load_tasks() if x["id"] == "inst_03"][0]
        reply = (
            "METRIC | TTFT measures prefill latency to the first generated token.\n"
            "METRIC | Goodput counts completed requests meeting service latency targets.\n"
            "METRIC | NVML exposes hardware telemetry for power and memory tracking."
        )
        res = tasks.evaluate_task_output(t, reply)
        self.assertTrue(res["strict_pass"])
        self.assertTrue(res["recovered_pass"])

    def test_stats_helpers(self):
        m, med, sd = stats.mean_median_stddev([10.0, 20.0, 30.0])
        self.assertAlmostEqual(m, 20.0)
        self.assertAlmostEqual(med, 20.0)
        self.assertGreater(sd, 0.0)
        lo, hi = stats.wilson_interval(14, 16)
        self.assertGreater(lo, 0.6)
        self.assertLessEqual(hi, 1.0)

    def test_mlperf_summary_parser(self):
        sample_log = (
            "Scenario : Server\n"
            "Completed samples per second    : 0.42\n"
            "Completed tokens per second: 26.88\n"
            "50.00 percentile latency (ns)   : 6500000000\n"
            "90.00 percentile latency (ns)   : 8200000000\n"
            "99.00 percentile latency (ns)   : 9100000000\n"
            "Mean First Token latency (ns)               : 210000000\n"
            "50.00 percentile first token latency (ns)   : 195000000\n"
            "90.00 percentile first token latency (ns)   : 260000000\n"
            "99.00 percentile first token latency (ns)   : 310000000\n"
            "Mean Time per Output Token (ns)               : 105000000\n"
            "50.00 percentile time to output token (ns)   : 102000000\n"
            "90.00 percentile time to output token (ns)   : 118000000\n"
            "99.00 percentile time to output token (ns)   : 125000000\n"
        )
        parsed = mlperf.parse_mlperf_summary(sample_log)
        self.assertAlmostEqual(parsed["tokens_per_sec"], 26.88)
        self.assertAlmostEqual(parsed["samples_per_sec"], 0.42)
        self.assertAlmostEqual(parsed["ttft_p90_ms"], 260.0)
        self.assertAlmostEqual(parsed["tpot_p90_ms"], 118.0)


if __name__ == "__main__":
    unittest.main()
