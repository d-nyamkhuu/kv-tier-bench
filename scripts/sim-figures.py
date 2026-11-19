#!/usr/bin/env python3
"""Draws the two figures in web/README.md from the simulator's own catalog and math, in a light and a dark version.

    uv run python scripts/sim-figures.py

Runs scripts/sim-figure-data.mjs with node to get the numbers, so the figures match what KV Cache Studio computes.
Same style as scripts/report-figures.py: a title that states the takeaway, gray by default, direct labels.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("report_figures", ROOT / "scripts" / "report-figures.py")
rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf)
plt = rf.plt

GIB = 2**30
MIB = 2**20

# name in the catalog -> (short note, emphasized). Standard attention is gray, newer designs blue.
ARCH = {
    "Llama-3.1-70B": ("standard attention", False),
    "Qwen3-32B": ("standard attention", False),
    "Qwen3-235B": ("standard attention", False),
    "Qwen3-8B": ("standard attention", False),
    "Qwen3.8-27B": ("hybrid: 1 in 4 layers keeps a cache", True),
    "DeepSeek-V3": ("compressed latent cache (MLA), FP8", True),
    "Kimi-K3": ("hybrid with latent cache, FP4", True),
    "DeepSeek-V4.1": ("compressed sparse attention, FP4", True),
}


def sim_data() -> dict:
    out = subprocess.run(["node", str(ROOT / "scripts" / "sim-figure-data.mjs")], check=True, capture_output=True)
    return json.loads(out.stdout)


def fig_kv_sizes(th: dict, path: Path, models: list[dict]) -> None:
    by_name = {m["name"]: m for m in models}
    rows = [by_name[n] for n in ARCH]
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    for i, m in enumerate(rows):
        note, new = ARCH[m["name"]]
        gib = m["bytes"] / GIB
        ax.barh(i, gib, height=0.62, color=th["good"] if new else th["context"], linewidth=0, zorder=2)
        ax.text(gib + 0.5, i, f"{gib:.2f} GiB" if gib < 1 else f"{gib:.1f} GiB", va="center", fontsize=9.5)
    labels = []
    for m in rows:
        note, _ = ARCH[m["name"]]
        size = f"{m['kibPerToken']:.3g} KiB/token"
        if m["fixedBytes"]:
            size += f" + {m['fixedBytes'] / MIB:.0f} MiB state"
        labels.append(f"{m['name']}\n{note} · {size}")
    ax.set_yticks(range(len(rows)), labels, fontsize=8.5, color=th["fg"], linespacing=1.3)
    for lab in ax.get_yticklabels():
        lab.set_multialignment("right")
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 46)
    ax.set_xticks([0, 10, 20, 30, 40], ["0", "10 GiB", "20 GiB", "30 GiB", "40 GiB"])
    ax.grid(axis="x", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    rf.headline(
        fig,
        "Newer attention designs shrink a 128K-token request's KV cache from 40 GiB to as little as 0.1 GiB",
        "KV cache of one 128K-token request in the simulator's catalog, BF16 unless noted. The smallest also store FP8 or FP4.",
        th,
    )
    rf.save(fig, path, top=0.93)


def fig_fetch(th: dict, path: Path, d: dict) -> None:
    xs = d["lengths"]
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    series = [("Recompute", list(zip(xs, d["recompute"])), th["fg"], True, True)]
    for t in d["tiers"]:
        slow = t["label"].endswith("10GbE")
        series.append((t["label"], list(zip(xs, t["seconds"])), th["bad"] if slow else th["context"], slow, False))
    # Two tiers run at the same 12.5 GB/s and draw the same line: label them once.
    same = [s for s in series if s[0] in ("S3 Express", "Another node over 100GbE")]
    series = [s for s in series if s not in same] + [("S3 Express, or another node over 100GbE", *same[0][1:])]
    rf.log_lines(
        ax,
        series,
        th,
        (5e-4, 60),
        [1e-3, 1e-2, 0.1, 1, 10],
        lambda v: f"{v * 1000:g} ms" if v < 1 else f"{v:g} s",
        xs,
    )
    ax.set_xlabel("prompt length, tokens", fontsize=9)
    ax.set_ylabel("time to get the cache back (log)", fontsize=9)
    rf.headline(
        fig,
        "Fetching a cached prompt beats recomputing it, unless the network is slow",
        f"Theoretical time for one {d['model']} request ({d['kibPerToken']:g} KiB/token) on 4× H100, "
        "recompute at peak GPU speed",
        th,
    )
    rf.save(fig, path, top=0.93)


def main() -> None:
    data = sim_data()
    for mode, th in rf.THEMES.items():
        rf.style(th)
        fig_kv_sizes(th, rf.OUT / f"sim-kv-architecture-scaling-{mode}.svg", data["models"])
        fig_fetch(th, rf.OUT / f"sim-recompute-vs-fetch-{mode}.svg", data["fetch"])
    for p in sorted(rf.OUT.glob("sim-*.svg")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
