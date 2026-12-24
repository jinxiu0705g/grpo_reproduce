"""Render the public study figures from the verified 12-run archive."""
import argparse
from statistics import mean
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, NullLocator

from llm.study import ROOT, SEEDS, load

INK, MUTED, GRID = "#112d42", "#445f70", "#dce5ea"
STYLES = {
    "base":       ("Sequence  1.20", "#245caa", "-", "o"),
    "high":       ("Sequence  1.28", "#bc5125", (0, (4, 1.7)), "s"),
    "token":      ("Token  1.20", "#007e70", "-", "D"),
    "high_token": ("Token  1.28", "#844693", (0, (4, 1.7)), "^"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRID, "pdf.fonttype": 42, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6,
    "ytick.major.pad": 5, "lines.solid_capstyle": "round",
})


def curves(runs, name, metric):
    """Equal seed weights. Use full, right-aligned ten-rollout windows."""
    if metric == "dev":
        points = [[(r["step"], r["acc"]) for r in runs[name, s][1]
                   if r["split"] == "dev"] for s in SEEDS]
        return [p[0] for p in points[0]], [mean(v for _, v in col) for col in zip(*points)]
    values = [mean(r[metric] for r in rows) for rows in zip(*(runs[name, s][0] for s in SEEDS))]
    return list(range(10, len(values)+1)), [mean(values[i-10:i]) for i in range(10, len(values)+1)]


def line_panel(ax, runs, metric, step_ticks, thin=False):
    for name, (_, color, line, marker) in STYLES.items():
        x, y = curves(runs, name, metric)
        points = metric == "dev"
        ax.plot(x, y, color=color, ls=line, lw=1.5 if thin else 1.75,
                marker=marker if points else None, ms=4.6, mec="white", mew=0.5)
    ax.set_xticks(step_ticks)
    ax.set_xlim((-2 if metric == "dev" else 9), 152)
    ax.grid(axis="y", color=GRID, lw=0.7)
    if metric in ("dev", "reward", "truncated", "clip_high"):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=int(metric == "clip_high")))


def overview(runs):
    fig = plt.figure(figsize=(11, 3.4))
    for x, title, sub in [
        (.062, "Training reward", "Trailing 10 steps  /  mean of three seeds"),
        (.492, "GSM8K test accuracy at step 150", "Three dots per row  /  mean shown at right"),
    ]:
        fig.text(x, .876, title, size=14, weight="bold")
        fig.text(x, .783, sub, size=10.5, color=MUTED)
    ax = fig.add_axes([.062, .207, .368, .494])
    line_panel(ax, runs, "reward", [10, 50, 100, 150])
    ax.set_xlabel("Rollout step", labelpad=5)
    ax = fig.add_axes([.678, .207, .225, .494])
    ax.set(ylim=(-.5, 3.5), xlim=(48, 52.45), yticks=[], xticks=[48, 49, 50, 51, 52])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color=GRID, lw=.7)
    for i, (key, (label, col, style, _)) in enumerate(STYLES.items()):
        y = 3 - i
        scores = [100*runs[key, s][1][-1]["acc"] for s in SEEDS]
        tr = ax.get_yaxis_transform()
        ax.plot([-.825, -.71], [y, y], color=col, ls=style, lw=2.2, transform=tr, clip_on=False)
        ax.text(-.65, y, label, transform=tr, va="center", fontsize=10.8)
        ax.plot([min(scores), max(scores)], [y, y], color=col, lw=1.5, alpha=.6)
        # Fixed vertical offsets keep near-ties visible. All x values are exact.
        ax.scatter(scores, [y+.123, y, y-.123], s=46, color=col, ec="white", lw=.75, zorder=3)
        ax.text(1.05, y, f"{mean(scores):.2f}%", transform=tr, va="center",
                weight="bold", fontsize=11, color=col)
    ax.set_xlabel("1,319 questions", labelpad=5)
    return fig


def legend(fig, y):
    handles = [Line2D([], [], c=col, ls=ls, marker=m, ms=5, lw=2, label=name)
               for name, col, ls, m in STYLES.values()]
    fig.legend(handles=handles, loc="center", ncol=4, bbox_to_anchor=(.5, y),
               frameon=False, columnspacing=2, fontsize=11)



def training(runs):
    fig, axes = plt.subplots(3, 2, figsize=(10.8, 8.9))
    fig.subplots_adjust(top=.85, bottom=.08, left=.09, right=.97, hspace=.67, wspace=.24)
    fig.text(.09, .946, "GRPO training dynamics", fontsize=16, weight="bold")
    fig.text(.97, .946, "Qwen2.5-0.5B-Instruct   /   GSM8K", ha="right", color=MUTED, fontsize=11)
    legend(fig, .903)
    for ax, (metric, title) in zip(axes.flat, [
        ("dev", "Dev accuracy  ·  256 held-out questions"),
        ("reward", "Training reward"),
        ("len", "Completion length  ·  tokens"),
        ("entropy", "Entropy  ·  nats per token"),
        ("clip_high", "Upper clipping  ·  all token visits"),
        ("truncated", "Completions at the length limit"),
    ]):
        ticks = [0, 25, 50, 75, 100, 125, 150]
        line_panel(ax, runs, metric, ticks if metric == "dev" else [10, *ticks[1:]], thin=True)
        ax.set_title(title, fontsize=11.5, loc="left", pad=8, weight="bold")
    fig.text(.5, .016, "Rollout step    /    Three-seed means. Dev measured every 25 steps. Other metrics use trailing 10-step means.",
             color=MUTED, ha="center", fontsize=10)
    return fig


def stability(runs):
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 5.65), sharex=True)
    fig.subplots_adjust(top=.78, bottom=.15, left=.093, right=.964, hspace=.38)
    fig.text(.093, .91, "Stability across all 1,800 steps", fontsize=15, weight="bold")
    legend(fig, .841)
    for ax, metric, title in zip(axes, ("kl", "gnorm"),
                                  ("Sampled KL  ·  mean over token visits", "Pre-clip gradient norm  ·  mean of eight updates")):
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11, weight="bold", loc="left", pad=7)
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(1, ls="--", color=MUTED, lw=.9)
        ax.set_xlim(0, 151)
        for (name, seed), (tr, _) in runs.items():
            _, col, _, marker = STYLES[name]
            ax.scatter([r["step"] for r in tr], [r[metric] for r in tr], color=col,
                       s=6, alpha=.38, marker=marker, lw=0)
            for r in tr:
                if r["kl"] > 1:
                    ax.scatter(r["step"], r[metric], color=col, s=34, marker=marker, lw=0, zorder=4)
        largest = max((r[metric], r["step"], name, s) for (name, s), (tr, _) in runs.items() for r in tr)
        value, step, key, seed = largest
        ax.annotate(f"  {value:,.2f}   /   {key}_s{seed}   /   step {step}", xy=(step, value),
                    xytext=(3, -3), textcoords="offset points", fontsize=10, color=STYLES[key][1])
    axes[0].set_yticks([.001, .1, 1, 10, 1000], ["0.001", "0.1", "1", "10", "1,000"])
    axes[1].set_yticks([1, 100, 10000, 1000000], ["1", "100", "10k", "1M"])
    axes[1].set_xticks([1, 25, 50, 75, 100, 125, 150])
    fig.text(.5, .04, "Rollout step    /    Log scales. Large symbols mark the same 11 steps with sampled KL above 1.",
             color=MUTED, ha="center")
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, data = load()
    for render in (overview, training, stability):
        plot = render(data)
        plot.savefig(args.out / f"{render.__name__}.png", dpi=args.dpi, facecolor="white")
        plot.savefig(args.out / f"{render.__name__}.pdf", metadata={"CreationDate": None})
        plt.close(plot)
