#!/usr/bin/env python3
"""Publication SVG + PNG figure builders for the NVIDIA A100 (80GB) >=32B benchmark."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Keep text selectable as clean SVG text nodes rather than outlined paths
plt.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#eef2f6",
    "grid.linestyle": "-",
    "grid.linewidth": 0.8,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})


def _save_both(fig, fig_dir: Path, stem: str):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.svg", format="svg", bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.png", format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _short_label(m):
    name = m["display_name"].replace("-Instruct", "")
    return name


def generate_all_figures(dataset: dict, fig_dir: Path):
    models = dataset["models"]
    if not models:
        return
    model_map = {m["arm"]: m for m in models}
    summaries = {s["arm"]: s for s in dataset["summaries"] if s["arm"] in model_map}
    ordered_arms = [m["arm"] for m in models if m["arm"] in summaries]
    if not ordered_arms:
        return

    # 1. Lead Overview Pareto & Batch-1 vs Batch-8 Throughput
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for arm in ordered_arms:
        m = model_map[arm]
        s = summaries[arm]
        vram_gib = s["bs1_peak_vram_mib"] / 1024.0
        rec = s["tasks_recovered_pct"]
        st = s["tasks_strict_pct"]
        marker = "D" if m["quantization"] == "BF16" else "o"
        if abs(rec - st) >= 1.0:
            ax1.plot([vram_gib, vram_gib], [st, rec], color=m["color"], linestyle=":", linewidth=1.6, alpha=0.75)
            ax1.scatter([vram_gib], [st], color=m["color"], marker="o", s=34, facecolors="none", linewidths=1.4, zorder=4)
        ax1.scatter([vram_gib], [rec], color=m["color"], marker=marker, s=95, zorder=5, label=_short_label(m))
        ax1.annotate(
            _short_label(m),
            (vram_gib, rec),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color="#1f2933",
        )

    for budget_gib, lbl in [(24, "24 GiB GPU"), (48, "48 GiB GPU"), (80, "80 GiB A100")]:
        ax1.axvline(budget_gib, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax1.text(budget_gib - 0.8, 8, lbl, rotation=90, va="bottom", ha="right", fontsize=8, color="#64748b")

    ax1.set_xlim(10, 84)
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("Peak HBM2e Memory at Batch=1 (GiB)")
    ax1.set_ylabel("16-Task Capability Pass Rate (%)")
    ax1.set_title("Capability vs Peak VRAM (Hollow = Strict, Solid = Recovered)")

    y_pos = np.arange(len(ordered_arms))
    bs1_vals = [summaries[a]["bs1_output_tps"] for a in ordered_arms]
    bs8_vals = [summaries[a]["bs8_output_tps"] for a in ordered_arms]
    colors = [model_map[a]["color"] for a in ordered_arms]
    labels = [_short_label(model_map[a]) for a in ordered_arms]

    h = 0.36
    bars1 = ax2.barh(y_pos + h / 2, bs1_vals, height=h, color=colors, alpha=0.55, label="Batch = 1")
    bars8 = ax2.barh(y_pos - h / 2, bs8_vals, height=h, color=colors, alpha=0.95, label="Batch = 8")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Aggregate Output Throughput (tokens / sec)")
    ax2.set_title("Single-Stream (Batch=1) vs Concurrent (Batch=8) Throughput")
    max_x = max(bs8_vals + bs1_vals + [10.0])
    ax2.set_xlim(0, max_x * 1.18)
    for b in bars8:
        w = b.get_width()
        ax2.text(w + max_x * 0.015, b.get_y() + b.get_height() / 2, f"{w:.1f}", va="center", fontsize=8.3, fontweight="bold")
    for b in bars1:
        w = b.get_width()
        ax2.text(w + max_x * 0.015, b.get_y() + b.get_height() / 2, f"{w:.1f}", va="center", fontsize=8, color="#475569")
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff")

    fig.suptitle("NVIDIA A100-SXM4-80GB: >=32B Open-Weight Model Trade-offs", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_both(fig, fig_dir, "a100-overview-pareto")

    # 2. Batch Concurrency Scaling (Throughput & TTFT)
    batch_rows = dataset["batch_capacity"]["aggregate"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    for arm in ordered_arms:
        m = model_map[arm]
        sub = sorted([r for r in batch_rows if r["arm"] == arm], key=lambda x: x["batch_size"])
        if not sub:
            continue
        xs = [r["batch_size"] for r in sub]
        ys_tps = [r["output_tps_mean"] for r in sub]
        ys_ttft = [r["ttft_ms_mean"] for r in sub]
        ls = "--" if m["quantization"] == "BF16" else "-"
        ax1.plot(xs, ys_tps, marker="o", linewidth=2.1, linestyle=ls, color=m["color"], label=_short_label(m))
        ax2.plot(xs, ys_ttft, marker="s", linewidth=2.0, linestyle=ls, color=m["color"], label=_short_label(m))

    ax1.set_xticks([1, 2, 4, 8])
    ax1.set_xlabel("Concurrent Batch Size (ISL=128, OSL=128)")
    ax1.set_ylabel("Aggregate Output Throughput (tokens / sec)")
    ax1.set_title("Batch Throughput Scaling on 80 GiB HBM2e")
    ax1.legend(fontsize=8.3, loc="upper left", frameon=True)

    ax2.set_xticks([1, 2, 4, 8])
    ax2.set_xlabel("Concurrent Batch Size (ISL=128, OSL=128)")
    ax2.set_ylabel("Time To First Token — TTFT (ms)")
    ax2.set_title("Prefill Latency (TTFT) Growth Across Batch Sizes")
    fig.tight_layout()
    _save_both(fig, fig_dir, "a100-batch-scaling")

    # 3. Workload Shape & Energy Efficiency
    shape_rows = dataset["shape"]["aggregate"]
    prof_order = dataset["config"]["shape_order"]
    prof_labels = [p.replace("_", "\n") for p in prof_order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    x = np.arange(len(prof_order))
    width = 0.8 / max(len(ordered_arms), 1)

    for idx, arm in enumerate(ordered_arms):
        m = model_map[arm]
        by_p = {r["profile"]: r for r in shape_rows if r["arm"] == arm}
        pref_vals = [by_p.get(p, {}).get("prefill_tps_mean", 0.0) for p in prof_order]
        j_vals = [by_p.get(p, {}).get("j_per_output_token", 0.0) for p in prof_order]
        offset = (idx - (len(ordered_arms) - 1) / 2) * width
        ax1.bar(x + offset, pref_vals, width=width, color=m["color"], label=_short_label(m))
        ax2.bar(x + offset, j_vals, width=width, color=m["color"], label=_short_label(m))

    ax1.set_xticks(x)
    ax1.set_xticklabels(prof_labels, fontsize=8.8)
    ax1.set_ylabel("Prefill Throughput (input tokens / sec)")
    ax1.set_title("Ampere Tensor Core Prefill Speed by Workload Shape")
    ax1.legend(fontsize=8, ncol=2, frameon=True)

    ax2.set_xticks(x)
    ax2.set_xticklabels(prof_labels, fontsize=8.8)
    ax2.set_ylabel("GPU Energy per Output Token (Joules / tok)")
    ax2.set_title("NVML Measured Energy Cost per Generated Token")
    fig.tight_layout()
    _save_both(fig, fig_dir, "a100-shape-prefill-decode")

    # 4. Multi-Domain Capability Breakdown
    task_sum = dataset["tasks"]["summary"]
    cats = ["json_extraction", "code_generation", "math_reasoning", "instruction_following"]
    cat_titles = ["Bilingual JSON\nExtraction", "Executable Python\nCoding", "Mathematical\nReasoning", "Strict Instruction\nConstraints"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))
    xc = np.arange(len(cats))
    w = 0.8 / max(len(ordered_arms), 1)
    for idx, arm in enumerate(ordered_arms):
        m = model_map[arm]
        by_c = {r["category"]: r for r in task_sum if r["arm"] == arm}
        vals = [by_c.get(c, {}).get("recovered_pct", 0.0) for c in cats]
        offset = (idx - (len(ordered_arms) - 1) / 2) * w
        ax1.bar(xc + offset, vals, width=w, color=m["color"], label=_short_label(m))

    ax1.set_xticks(xc)
    ax1.set_xticklabels(cat_titles, fontsize=8.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Domain Pass Rate (%)")
    ax1.set_title("Multi-Domain Capability Breakdown (Recovered)")
    ax1.legend(fontsize=8, ncol=2, frameon=True)

    ya = np.arange(len(ordered_arms))
    st_vals = [summaries[a]["tasks_strict_pct"] for a in ordered_arms]
    rc_vals = [summaries[a]["tasks_recovered_pct"] for a in ordered_arms]
    ax2.barh(ya + 0.17, st_vals, height=0.32, color="#94a3b8", label="Strict Raw Contract")
    ax2.barh(ya - 0.17, rc_vals, height=0.32, color=[model_map[a]["color"] for a in ordered_arms], label="After Fence / <think> Adapter")
    ax2.set_yticks(ya)
    ax2.set_yticklabels([_short_label(model_map[a]) for a in ordered_arms], fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Overall 16-Task Pass Rate (%)")
    ax2.set_title("Format Contract Impact: Strict Raw vs Adapter Recovery")
    ax2.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save_both(fig, fig_dir, "a100-capability-domains")

    # 5. BF16 vs NF4 Precision Comparison (if both qwen25_32b and qwen25_32b_bf16 are present)
    if "qwen25_32b" in summaries and "qwen25_32b_bf16" in summaries:
        s_nf4 = summaries["qwen25_32b"]
        s_bf16 = summaries["qwen25_32b_bf16"]
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))

        # Panel A: VRAM GiB
        v_nf4 = [s_nf4["bs1_peak_vram_mib"] / 1024.0, s_nf4["bs8_peak_vram_mib"] / 1024.0]
        v_bf16 = [s_bf16["bs1_peak_vram_mib"] / 1024.0, s_bf16["bs8_peak_vram_mib"] / 1024.0]
        xp = np.arange(2)
        axes[0].bar(xp - 0.17, v_nf4, width=0.32, color="#0072B2", label="NF4 (4-bit)")
        axes[0].bar(xp + 0.17, v_bf16, width=0.32, color="#CC79A7", label="Native BF16 (16-bit)")
        axes[0].axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.0, label="80 GiB Limit")
        axes[0].set_xticks(xp)
        axes[0].set_xticklabels(["Batch = 1", "Batch = 8"])
        axes[0].set_ylabel("Peak HBM2e Memory (GiB)")
        axes[0].set_title("HBM2e Memory Footprint")
        axes[0].legend(fontsize=8)

        # Panel B: Throughput
        t_nf4 = [s_nf4["bs1_output_tps"], s_nf4["bs8_output_tps"]]
        t_bf16 = [s_bf16["bs1_output_tps"], s_bf16["bs8_output_tps"]]
        axes[1].bar(xp - 0.17, t_nf4, width=0.32, color="#0072B2", label="NF4 (4-bit)")
        axes[1].bar(xp + 0.17, t_bf16, width=0.32, color="#CC79A7", label="Native BF16 (16-bit)")
        axes[1].set_xticks(xp)
        axes[1].set_xticklabels(["Batch = 1", "Batch = 8"])
        axes[1].set_ylabel("Output Throughput (tokens / sec)")
        axes[1].set_title("Throughput: Bandwidth vs Dequant Cost")

        # Panel C: Accuracy
        a_nf4 = [s_nf4["tasks_strict_pct"], s_nf4["tasks_recovered_pct"]]
        a_bf16 = [s_bf16["tasks_strict_pct"], s_bf16["tasks_recovered_pct"]]
        axes[2].bar(xp - 0.17, a_nf4, width=0.32, color="#0072B2", label="NF4 (4-bit)")
        axes[2].bar(xp + 0.17, a_bf16, width=0.32, color="#CC79A7", label="Native BF16 (16-bit)")
        axes[2].set_xticks(xp)
        axes[2].set_xticklabels(["Strict Raw", "Recovered"])
        axes[2].set_ylim(0, 110)
        axes[2].set_ylabel("16-Task Pass Rate (%)")
        axes[2].set_title("Task Quality Retention")

        fig.suptitle("Qwen2.5-32B-Instruct Precision Study on A100 80GB: 4-bit NF4 vs Native 16-bit BF16", fontsize=12, fontweight="bold", y=1.03)
        fig.tight_layout()
        _save_both(fig, fig_dir, "a100-precision-bf16-vs-nf4")

    # 6. Official MLPerf Inference LoadGen Scenarios (Offline, Server, SingleStream)
    mlperf_rows = dataset.get("mlperf", {}).get("scenarios", [])
    if mlperf_rows:
        arms_with_mlp = [a for a in ordered_arms if any(r["arm"] == a for r in mlperf_rows)]
        if arms_with_mlp:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0))
            xm = np.arange(len(arms_with_mlp))
            w = 0.25
            scens = [
                ("Offline", "#0072B2", "Offline (Coalesced Max Throughput)"),
                ("Server", "#009E73", "Server (Poisson Arrival + Dynamic Batch)"),
                ("SingleStream", "#E69F00", "SingleStream (Sequential Latency)"),
            ]
            for idx, (sc, col, lbl) in enumerate(scens):
                vals = []
                for a in arms_with_mlp:
                    hit = [r for r in mlperf_rows if r["arm"] == a and r["scenario"] == sc]
                    vals.append(hit[0]["tokens_per_sec"] if hit else 0.0)
                ax1.bar(xm + (idx - 1) * w, vals, width=w, color=col, label=lbl)

            ax1.set_xticks(xm)
            ax1.set_xticklabels([_short_label(model_map[a]) for a in arms_with_mlp], rotation=20, ha="right", fontsize=8.5)
            ax1.set_ylabel("MLPerf LoadGen Throughput (tokens / sec)")
            ax1.set_title("MLPerf Inference Token Throughput Across Official Scenarios")
            ax1.legend(fontsize=8, frameon=True)

            ss_ttft = []
            sv_ttft = []
            ss_tpot = []
            for a in arms_with_mlp:
                ss = [r for r in mlperf_rows if r["arm"] == a and r["scenario"] == "SingleStream"]
                sv = [r for r in mlperf_rows if r["arm"] == a and r["scenario"] == "Server"]
                ss_ttft.append(ss[0]["ttft_p90_ms"] if ss else 0.0)
                sv_ttft.append(sv[0]["ttft_p90_ms"] if sv else 0.0)
                ss_tpot.append(ss[0]["tpot_p90_ms"] if ss else 0.0)

            ax2.bar(xm - w, ss_ttft, width=w, color="#7542A8", label="SingleStream p90 TTFT (ms)")
            ax2.bar(xm, sv_ttft, width=w, color="#56B4E9", label="Server p90 TTFT (ms)")
            ax2.bar(xm + w, ss_tpot, width=w, color="#D55E00", label="SingleStream p90 TPOT (ms/tok)")
            ax2.axhline(2000.0, color="#64748b", linestyle="--", linewidth=1.0, label="MLPerf TTFT Target (2000 ms)")
            ax2.axhline(200.0, color="#dc2626", linestyle=":", linewidth=1.1, label="MLPerf TPOT Target (200 ms)")
            ax2.set_xticks(xm)
            ax2.set_xticklabels([_short_label(model_map[a]) for a in arms_with_mlp], rotation=20, ha="right", fontsize=8.5)
            ax2.set_ylabel("p90 Token Latency (ms)")
            ax2.set_title("MLPerf Token Latencies (FirstTokenComplete & TPOT)")
            ax2.legend(fontsize=7.8, frameon=True)

            fig.suptitle("MLCommons LoadGen (mlperf_loadgen 6.0) LLM Inference Results on NVIDIA A100 80GB", fontsize=12.5, fontweight="bold", y=1.03)
            fig.tight_layout()
            _save_both(fig, fig_dir, "a100-mlperf-scenarios")
