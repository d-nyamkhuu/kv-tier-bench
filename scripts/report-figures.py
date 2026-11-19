#!/usr/bin/env python3
"""Draws the figures for README.md and docs/report.md from results/report/*.json, in a light and a dark version.

    uv run python scripts/export-report-data.py   # first, if the results changed
    uv run python scripts/report-figures.py

Writes docs/figures/<name>-light.svg and <name>-dark.svg. The pages show the one matching the reader's GitHub
theme with a <picture> element. Text is stored as outlines, so the figures look the same without the font.

Style, after Storytelling with Data: every figure has a title that states its one takeaway and a subtitle that says
what is plotted. Everything is gray by default, and color marks only what the title is about: orange for the thing
that loses or doesn't improve, blue for what wins. Lines and bars are labeled directly, so there is no legend.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "report"
OUT = ROOT / "docs" / "figures"

TIERS = ["gpu", "cpu", "p2p", "obj", "obj-std", "fs", "fs-shared"]
LABEL = {
    "gpu": "GPU memory",
    "cpu": "CPU memory",
    "p2p": "Another VM's memory",
    "obj": "Object Storage, Enhanced",
    "obj-std": "Object Storage, Standard",
    "fs": "Network disk",
    "fs-shared": "Shared filesystem",
}
MODEL = {
    "qwen3.8-27b": "Qwen3.8-27B (hybrid, 64 KiB/token)",
    "qwen3-vl-32b": "Qwen3-VL-32B (standard, 256 KiB/token)",
    "qwen3-8b": "Qwen3-8B (standard, 144 KiB/token)",
    "qwen3.5-9b": "Qwen3.5-9B (hybrid, 32 KiB/token)",
}

THEMES = {
    "light": {
        "fg": "#1f2328",
        "muted": "#59636e",
        "grid": "#eceff2",
        "axis": "#c8ced5",
        "context": "#a8b0b9",
        "bg": "#ffffff",
        "cell": "#f3f4f6",
        "good": "#2a78d6",
        "bad": "#e0592a",
    },
    "dark": {
        "fg": "#f0f6fc",
        "muted": "#9198a1",
        "grid": "#21262d",
        "axis": "#3d444d",
        "context": "#5d6670",
        "bg": "#0d1117",
        "cell": "#161b22",
        "good": "#4a94ec",
        "bad": "#e8693a",
    },
}


def load(name: str) -> list[dict]:
    return json.loads((DATA / f"{name}.json").read_text())


def target(p: int) -> int:
    return 2 ** round(math.log2(p))


def plabel(p: int) -> str:
    t = target(p)
    return f"{t // 1024}K" if t >= 1024 else str(t)


def style(th: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "Lato",
            "font.size": 10,
            "svg.fonttype": "path",
            "text.color": th["fg"],
            "axes.labelcolor": th["muted"],
            "axes.edgecolor": th["axis"],
            "xtick.color": th["muted"],
            "ytick.color": th["muted"],
            "axes.facecolor": "none",
            "figure.facecolor": "none",
            "savefig.facecolor": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
        }
    )


def mix(c: str, bg: str, a: float) -> tuple:
    c, bg = to_rgb(c), to_rgb(bg)
    return tuple(a * x + (1 - a) * y for x, y in zip(c, bg))


def headline(fig, title: str, subtitle: str, th: dict) -> None:
    """The takeaway as the figure's title, and what is plotted as a muted subtitle under it."""
    fig.suptitle(title, x=0.012, y=1.0, ha="left", va="bottom", fontsize=13.5, fontweight="bold", color=th["fg"])
    fig.text(0.012, 0.995, subtitle, ha="left", va="top", fontsize=10, color=th["muted"])


def panel_title(ax, text: str, th: dict, pad: float = 8) -> None:
    ax.set_title(text, loc="left", fontsize=10.5, color=th["fg"], pad=pad, fontweight="bold")


def save(fig, path: Path, top: float = 0.95) -> None:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def end_labels(ax, items: list[tuple[str, float, float, str, bool]], th: dict, min_gap: float = 0.075) -> None:
    """Direct labels at line ends, nudged apart in log-y axis fraction so they never overlap."""
    lo, hi = (math.log10(v) for v in ax.get_ylim())
    pts = sorted(((math.log10(y) - lo) / (hi - lo), x, label, c, bold) for label, x, y, c, bold in items)
    for i in range(1, len(pts)):
        if pts[i][0] - pts[i - 1][0] < min_gap:
            pts[i] = (pts[i - 1][0] + min_gap, *pts[i][1:])
    over = pts[-1][0] - 0.98 if pts else 0
    if over > 0:
        pts = [(f - over, *rest) for f, *rest in pts]
    for f, x, label, c, bold in pts:
        ax.annotate(
            label,
            xy=(x, 10 ** (lo + f * (hi - lo))),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if bold else "normal",
            color=c if bold else th["muted"],
            annotation_clip=False,
        )


def log_lines(ax, series, th, ylim, yticks, y_fmt, xs) -> None:
    """series: (label, [(x, y)], color, emphasized, dashed)."""
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks, [y_fmt(v) for v in yticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(xs, [plabel(v) for v in xs])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(xs[0] / 1.15, xs[-1] * 1.15)
    ax.grid(axis="y", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    labels = []
    for label, pts, c, strong, dashed in series:
        x, y = zip(*pts)
        ax.plot(
            x,
            y,
            color=c,
            linewidth=2.6 if strong else 1.8,
            linestyle=(0, (4, 3)) if dashed else "-",
            solid_capstyle="round",
            zorder=3 if strong else 2,
        )
        labels.append((label, x[-1], y[-1], c, strong))
    end_labels(ax, labels, th)


def fig_s1_speedup(th: dict, path: Path) -> None:
    """README's lead figure: times faster than recompute, per tier. The disk is the only tier that dips below 1x."""
    s1 = load("s1")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, m in zip(axes, ["qwen3.8-27b", "qwen3-vl-32b"]):
        rows = [r for r in s1 if r["model"] == m]
        xs = sorted({target(r["prefix_tokens"]) for r in rows})
        ax.axhspan(0.3, 1, color=mix(th["bad"], th["bg"], 0.07), linewidth=0, zorder=0)
        ax.text(xs[-1], 0.45, "slower than recomputing", ha="right", va="center", fontsize=9, color=th["muted"])
        series = [("Recompute (1×)", [(x, 1.0) for x in xs], th["fg"], False, True)]
        for t in ["gpu", "cpu", "p2p", "obj", "fs"]:
            pts = sorted((target(r["prefix_tokens"]), r["recompute_s"] / r["read_s"]) for r in rows if r["tier"] == t)
            strong = t == "fs"
            series.append((LABEL[t], pts, th["bad"] if strong else th["context"], strong, False))
        log_lines(ax, series, th, (0.3, 600), [1, 3, 10, 30, 100, 300], lambda v: f"{v:g}×", xs)
        panel_title(ax, MODEL[m], th)
        ax.set_xlabel("prompt length, tokens", fontsize=9)
    headline(
        fig,
        "Loading a cached prompt beats recomputing it, often by 10–300×",
        "How many times faster than recomputing, one request at a time. Of these five tiers, only the network disk lost.",
        th,
    )
    save(fig, path)


def fig_s1(th: dict, path: Path) -> None:
    """Load time against prefix length, per tier, with recompute as the one emphasized line."""
    s1 = load("s1")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, m in zip(axes, ["qwen3.8-27b", "qwen3-vl-32b"]):
        rows = [r for r in s1 if r["model"] == m]
        xs = sorted({target(r["prefix_tokens"]) for r in rows})
        by_p: dict[int, list[float]] = {}
        for r in rows:
            by_p.setdefault(target(r["prefix_tokens"]), []).append(r["recompute_s"])
        series = [("Recompute", sorted((p, sorted(v)[len(v) // 2]) for p, v in by_p.items()), th["bad"], True, False)]
        for t in ["gpu", "cpu", "p2p", "obj", "fs"]:
            pts = sorted((target(r["prefix_tokens"]), r["read_s"]) for r in rows if r["tier"] == t)
            series.append((LABEL[t], pts, th["context"], False, False))
        log_lines(
            ax,
            series,
            th,
            (0.03, 60),
            [0.03, 0.1, 0.3, 1, 3, 10, 30],
            lambda v: f"{v:g} s" if v >= 1 else f"{round(v * 1000)} ms",
            xs,
        )
        panel_title(ax, MODEL[m], th)
        ax.set_xlabel("prompt length, tokens", fontsize=9)
    axes[0].set_ylabel("time to first token", fontsize=9)
    headline(
        fig,
        "Recomputing a long prompt takes 26–29 s; loading it from memory takes 1 s or less",
        "Time to first token, one request at a time (log scales)",
        th,
    )
    save(fig, path)


def fig_s2_batching(th: dict, path: Path, prefix: int = 32768, c: int = 8) -> None:
    """Dumbbells: tokens/s with 1 request (hollow) and with c requests (filled), per tier."""
    s2 = load("s2")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    cats = ["recompute", *TIERS]
    for ax, m in zip(axes, ["qwen3.5-9b", "qwen3-8b"]):
        rows = {
            (r["tier"], r["concurrency"]): r for r in s2 if r["model"] == m and target(r["prefix_tokens"]) == prefix
        }
        val = {t: (rows[(t, 1)]["tokens_per_s"], rows[(t, c)]["tokens_per_s"]) for t in TIERS if (t, c) in rows}
        val["recompute"] = (rows[("gpu", 1)]["recompute_tokens_per_s"], rows[("gpu", c)]["recompute_tokens_per_s"])
        ax.set_xscale("log")
        ax.set_xlim(5e3, 6e6)
        ax.set_xticks([1e4, 1e5, 1e6], ["10K", "100K", "1M"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.grid(axis="x", color=th["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        for i, t in enumerate(cats):
            a, b = val[t]
            gain = b / a
            col = th["bad"] if t == "recompute" or gain < 0.95 else th["good"] if gain > 1.05 else th["muted"]
            ax.plot([a, b], [i, i], color=col, linewidth=2.4, solid_capstyle="round", zorder=2)
            ax.scatter([a], [i], s=42, color=th["bg"], edgecolor=col, linewidth=1.8, zorder=3)
            ax.scatter([b], [i], s=42, color=col, edgecolor=col, linewidth=1.8, zorder=3)
            note = (
                "no gain"
                if abs(gain - 1) < 0.05
                else (f"{gain:.1f}× faster" if gain > 1 else f"{1 / gain:.1f}× slower")
            )
            ax.annotate(
                note,
                xy=(max(a, b), i),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=9,
                color=th["fg"] if t == "recompute" else th["muted"],
                fontweight="bold" if t == "recompute" else "normal",
            )
        ax.set_yticks(range(len(cats)), ["Recompute"] + [LABEL[t] for t in TIERS], fontsize=9.5)
        for lab in ax.get_yticklabels()[:1]:
            lab.set_fontweight("bold")
        ax.set_ylim(len(cats) - 0.5, -0.6)
        ax.spines["bottom"].set_visible(False)
        panel_title(ax, MODEL[m], th)
        ax.set_xlabel("prompt tokens served per second (log)", fontsize=9)
    headline(
        fig,
        "Batching speeds up loading from cache, but not recomputing",
        f"Tokens served per second with 1 request (○) and {c} requests at once (●), {plabel(prefix)}-token prompts",
        th,
    )
    save(fig, path)


def fig_savings_bars(th: dict, path: Path, prefix: int = 16384) -> None:
    """Modelled saving at one prefix length and one request, per tier, for the hybrid and the standard model."""
    s2 = load("s2")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, m in zip(axes, ["qwen3.5-9b", "qwen3-8b"]):
        sav = {
            r["tier"]: 100 * r["saving_vs_recompute"]
            for r in s2
            if r["model"] == m and target(r["prefix_tokens"]) == prefix and r["concurrency"] == 1
        }
        for i, t in enumerate(TIERS):
            v = sav[t]
            ax.barh(i, v, height=0.62, color=th["good"] if v >= 0 else th["bad"], linewidth=0, zorder=2)
            ax.annotate(
                f"{v:+.0f}%".replace("-", "−"),
                xy=(v, i),
                xytext=(5 if v >= 0 else -5, 0),
                textcoords="offset points",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=9,
                color=th["fg"],
            )
        ax.axvline(0, color=th["axis"], linewidth=1)
        ax.set_xlim(-260, 135)
        ax.set_xticks([])
        ax.set_yticks(range(len(TIERS)), [LABEL[t] for t in TIERS], fontsize=9.5)
        ax.set_ylim(len(TIERS) - 0.5, -0.6)
        ax.spines["bottom"].set_visible(False)
        panel_title(ax, MODEL[m], th)
        ax.set_xlabel("← costs more than recomputing  |  saves money →", fontsize=9)
    headline(
        fig,
        "Fewer bytes per token make storage tiers pay off",
        f"Money saved against recomputing a {plabel(prefix)}-token prompt, one request, stored for one hour",
        th,
    )
    save(fig, path)


def fig_savings(th: dict, path: Path) -> None:
    """Report detail: the modelled saving at every point, as a heatmap."""
    s2 = load("s2")
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), gridspec_kw={"hspace": 0.62})
    for ax, m in zip(axes, ["qwen3-8b", "qwen3.5-9b"]):
        rows = [r for r in s2 if r["model"] == m]
        cols = sorted({(r["prefix_tokens"], r["concurrency"]) for r in rows})
        cell = {(r["tier"], r["prefix_tokens"], r["concurrency"]): r for r in rows}
        xpos, x, prev = [], 0.0, None
        for p, _ in cols:
            if prev is not None and p != prev:
                x += 0.45
            xpos.append(x)
            x += 1
            prev = p
        for i, t in enumerate(TIERS):
            for (p, c), cx in zip(cols, xpos):
                r = cell.get((t, p, c))
                if not r:
                    continue
                v = r["saving_vs_recompute"]
                fill = mix(th["good"] if v >= 0 else th["bad"], th["cell"], min(1.0, abs(v)) * 0.75)
                ax.add_patch(plt.Rectangle((cx + 0.04, i + 0.06), 0.92, 0.88, color=fill, linewidth=0))
                ax.text(
                    cx + 0.5,
                    i + 0.5,
                    ("−" if v < 0 else "") + f"{abs(round(v * 100))}",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    color=th["fg"],
                )
        ax.set_xlim(-0.05, x + 0.05)
        ax.set_ylim(len(TIERS), 0)
        ax.set_yticks([i + 0.5 for i in range(len(TIERS))], [LABEL[t] for t in TIERS], fontsize=8.5)
        ax.set_xticks([cx + 0.5 for cx in xpos], [f"×{c}" for _, c in cols], fontsize=7.5)
        ax.xaxis.tick_top()
        for p in sorted({p for p, _ in cols}):
            xs = [cx for (q, _), cx in zip(cols, xpos) if q == p]
            ax.text((xs[0] + xs[-1] + 1) / 2, -0.95, plabel(p), ha="center", va="bottom", fontsize=9, fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
        panel_title(ax, MODEL[m], th, pad=38)
    headline(
        fig,
        "On the standard model, storage tiers lose money on short prompts",
        "% saved against recomputing, by prompt length and requests per batch (×1–×16). Blue saves, orange loses.",
        th,
    )
    fig.subplots_adjust(top=0.86)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, th in THEMES.items():
        style(th)
        fig_s1_speedup(th, OUT / f"s1-speedup-{mode}.svg")
        fig_s1(th, OUT / f"s1-load-time-{mode}.svg")
        fig_s2_batching(th, OUT / f"s2-batching-{mode}.svg")
        fig_savings_bars(th, OUT / f"s2-savings-16k-{mode}.svg")
        fig_savings(th, OUT / f"s2-savings-{mode}.svg")
    for p in sorted(OUT.glob("*.svg")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
