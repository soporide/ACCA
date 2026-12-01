"""Render figures for the standby timing report."""

from pathlib import Path
import argparse
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

INK = "#1c3740"
SUB = "#496267"
GRID = "#d6e1db"
PAPER = "#fffefa"
TEAL = "#08685f"
OCHRE = "#a34e22"
PURPLE = "#725a87"
ICE = "#eaf3ef"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": SUB,
        "ytick.color": INK,
        "text.color": INK,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
    }
)


def save_effect(metrics, path):
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    fig.subplots_adjust(left=0.145, right=0.95, bottom=0.23, top=0.78)
    by = {c["av"]: c for c in metrics["cells"] if c["mode"] == "refit"}
    ax.axhspan(-0.46, 0.46, color=ICE)
    ax.axvline(0, color="#536d6e", lw=1.5)
    vals = []
    styles = [
        ("count", "Link-change count", OCHRE, "D", -0.2),
        ("sensor", "Sensor rule", TEAL, "o", 0),
        ("self", "Self-only embeddings", PURPLE, "s", 0.2),
    ]
    for row, key in enumerate(["all", "AV0", "AV1", "AV2", "AV3"]):
        for k, label, color, marker, offset in styles:
            c = by[key]["savings"][k]
            y = row + offset
            lo, hi = c["lo"], c["hi"]
            ax.hlines(y, lo, hi, color=color, lw=1.55)
            ax.vlines([lo, hi], y - 0.055, y + 0.055, color=color, lw=1)
            ax.plot(
                c["saved_ms"], y, marker=marker, color=color, mec=PAPER, mew=0.65, ms=7
            )
            vals += [lo, hi]
    bound = 5 * np.ceil((max(abs(np.asarray(vals))) + 1) / 5)
    ax.set_xlim(-bound, bound)
    ax.set_ylim(4.5, -0.5)
    ax.set_yticks(range(5), ["All groups", "AV0", "AV1", "AV2", "AV3"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Line2D([], [], color=c, marker=m, lw=1.4, label=l)
            for _, l, c, m, _ in styles
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.04),
        ncol=3,
        frameon=False,
        fontsize=9.3,
    )
    ax.set_xlabel("Mean downtime saved by full embeddings (ms per window)", labelpad=9)
    ax.text(
        0.01,
        -0.28,
        "← Comparator has less downtime",
        transform=ax.transAxes,
        color=SUB,
        fontsize=9,
    )
    ax.text(
        0.99,
        -0.28,
        "Full embeddings have less downtime →",
        transform=ax.transAxes,
        color=SUB,
        fontsize=9,
        ha="right",
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def save_distributions(audit, path):
    dist = audit["physical"]["test"]["candidate_distributions"]
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6))
    fig.subplots_adjust(left=0.09, right=0.97, wspace=0.28, bottom=0.22, top=0.73)
    for ax, prefix, label, title in zip(
        axes,
        ("count", "fraction"),
        (
            "Replaced links per appointment",
            "Net cross-zone links gained per replaced link",
        ),
        ("How many links changed", "Which links changed"),
    ):
        for name, color, style in [("regional", TEAL, "-"), ("local", OCHRE, "--")]:
            d = dist[name]
            freq = np.array(d[prefix + "_freq"], float)
            edges = d[prefix + "_bins"]
            freq *= 100 / freq.sum()
            ax.stairs(freq, edges, color=color, linewidth=2.05, linestyle=style)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
        ax.set_xlabel(label, fontsize=9.5)
        ax.tick_params(length=0, pad=4, labelsize=9)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Appointments (%)")
    axes[0].set_xlim(0, 100)
    axes[1].set_xlim(-1, 1)
    fig.legend(
        handles=[
            Line2D([], [], lw=2, color=TEAL, label="Regional handoff"),
            Line2D([], [], lw=2, ls="--", color=OCHRE, label="Local refresh"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.08, 1.01),
        ncol=2,
        frameon=False,
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def save_trace(metrics, audit, path):
    ex = metrics["example"]
    trace = audit["example"]
    t = trace["time_ms"]
    a, b = ex["slot_ms"]
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(9.2, 6.6),
        sharex=True,
        gridspec_kw={"height_ratios": [0.85, 0.85, 0.85, 1.75]},
    )
    fig.subplots_adjust(left=0.20, right=0.975, bottom=0.13, top=0.94, hspace=0.87)
    for axis in axes:
        axis.axvline(a, color=SUB, lw=0.9, ls=":")
        axis.axvline(b, color=SUB, lw=0.9, ls=":")
        axis.set_xlim(0, 1300)
        axis.tick_params(length=0, labelsize=9, pad=4)
    axes[0].set_title(
        "Average absolute change in the ten node readings",
        loc="left",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[0].plot(t, trace["mean_abs_node_step"], color=PURPLE, marker=".", ms=4, lw=1.5)
    axes[0].set_ylabel("Input units", fontsize=9)
    axes[1].set_title(
        "Links replaced since the preceding scan",
        loc="left",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[1].bar(t, trace["lost"], width=23, color="#639283")
    axes[1].set_ylabel("Links", fontsize=9)
    axes[2].set_title(
        "Net change in cross-zone links per replaced link",
        loc="left",
        fontweight="bold",
        fontsize=10.5,
    )
    axes[2].axhline(0, color=GRID)
    axes[2].plot(t, trace["cross_mix"], color=OCHRE, lw=1.4, marker=".", ms=4)
    axes[2].set_ylim(-1.12, 1.12)
    axes[2].set_yticks([-1, 0, 1])
    ax = axes[-1]
    start = ex["onset_ms"]
    ax.axvspan(start, start + ex["duration_ms"], color="#d5e1d7", zorder=0)
    rules = [
        ("full", "Full embeddings", TEAL),
        ("self", "Self-only", PURPLE),
        ("sensor", "Sensor", SUB),
        ("count", "Link count", OCHRE),
        ("geographic_mix", "Cross-zone rule", "#3f777d"),
    ]
    for row, (key, label, color) in enumerate(rules):
        issue = ex["slot_ms"][ex["chosen"]["refit/" + key]]
        ax.hlines(row, issue + 10, issue + 260, color=color, lw=4)
        ax.plot(issue, row, marker="o", mec=color, mfc=PAPER, ms=5, zorder=3)
    ax.set_yticks(range(len(rules)), [v[1] for v in rules])
    ax.set_ylim(len(rules) - 0.45, -0.6)
    ax.set_title(
        f'Standby reservations and primary pause ({start}–{start+ex["duration_ms"]} ms)',
        loc="left",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.set_xlabel("Elapsed time (ms)")
    fig.legend(
        handles=[
            Line2D(
                [], [], marker="o", mec=INK, mfc=PAPER, ls="none", label="Issue grant"
            ),
            Line2D([], [], color=TEAL, lw=4, label="Standby active"),
            Patch(color="#d5e1d7", label="Primary paused"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.55, 0.01),
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


def render(folder, output):
    output.mkdir(exist_ok=True, parents=True)
    m = json.loads((folder / "metrics.json").read_text())
    a = json.loads((folder / "audit.json").read_text())
    save_effect(m, output / "fresh_graph_effects.png")
    save_distributions(a, output / "fresh_graph_cues.png")
    save_trace(m, a, output / "fresh_graph_example.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(a.results, a.out)
