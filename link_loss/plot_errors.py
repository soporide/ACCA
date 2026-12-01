"""Plot MAE and episode-bootstrap intervals from the result table."""

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory


_PANELS = {"cv": "5-fold episode cross-validation", "held_out": "One environment held out"}
_SERIES = (
    ("persistence", "Persistence", "#46596b", "s", "--"),
    ("summary", "Summary regression", "#a85712", "^", "-."),
    ("gcn_no_neighbors", "GCN without neighbors", "#76528e", "D", ":"),
    ("gcn", "ACCA GCN", "#00796e", "o", "-"),
)


def _observations(metrics_path):
    values = {}
    with Path(metrics_path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] != "overall":
                continue
            key = (row["protocol"], row["model"], int(row["delay_steps"]))
            if key in values:
                raise ValueError(f"Duplicate overall MAE cell: {key}")
            estimate, low, high = (float(row[col]) for col in ("mae_pp", "mae_lo_pp", "mae_hi_pp"))
            if (not all(math.isfinite(v) and 0 <= v <= 100 for v in (estimate, low, high))
                    or low > high):
                raise ValueError(f"Invalid MAE or confidence interval: {key}")
            values[key] = (estimate, low, high)
    expected = {(protocol, model, delay) for protocol in _PANELS
                for model, *_ in _SERIES for delay in (0, 1, 2)}
    if values.keys() != expected:
        raise ValueError("Expected all four models at each of three delays for both evaluations")
    return values


def write_error_plot(metrics_path, output_png):
    """Write a headless PNG with shared axes and the intervals stored in metrics.csv."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    output = Path(output_png)
    if output.suffix.lower() != ".png":
        raise ValueError("The error plot output must be a .png file")
    values = _observations(metrics_path)
    minimum = min(min(cell) for cell in values.values())
    maximum = max(max(cell) for cell in values.values())
    margin = max((maximum - minimum) * 0.12, 0.1)

    with rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": False}):
        figure = Figure(figsize=(10.5, 5.7), dpi=200, facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2, sharey=True)
        figure.subplots_adjust(left=0.085, right=0.975, top=0.725, bottom=0.20, wspace=0.12)
        figure.text(0.085, 0.95, "Link-loss forecast error by observation delay",
                    fontsize=20, weight="bold", va="top", color="#182833")
        handles = []
        for panel, (protocol, title) in zip(axes, _PANELS.items()):
            panel.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
            for index, (model, label, color, marker, style) in enumerate(_SERIES):
                offset = (index - 1.5) * 0.055
                x = [delay + offset for delay in (0, 1, 2)]
                cells = [values[protocol, model, delay] for delay in (0, 1, 2)]
                means, lows, highs = zip(*cells)
                panel.vlines(x, lows, highs, colors=color, lw=1.2, zorder=2)
                for xi, lower, upper in zip(x, lows, highs):
                    panel.hlines([lower, upper], xi - 0.018, xi + 0.018, colors=color, lw=1.2)
                line, = panel.plot(x, means, color=color, marker=marker, linestyle=style,
                                   markersize=5.5, lw=1.7, label=label, zorder=3,
                                   markeredgecolor="white", markeredgewidth=0.5)
                if protocol == "cv":
                    handles.append(line)
            panel.set_xlim(-0.23, 2.23)
            panel.set_ylim(max(0.0, minimum - margin), maximum + margin)
            panel.set_xticks([0, 1, 2])
            panel.yaxis.set_major_locator(MaxNLocator(nbins=6))
            panel.tick_params(axis="both", length=0, pad=7, labelsize=10, colors="#38454e")
            panel.set_axisbelow(True)
            panel.grid(axis="y", color="#dce1e5", linewidth=0.7)
            for name, spine in panel.spines.items():
                spine.set_visible(name == "bottom")
                spine.set_color("#84909a")
        axes[0].set_ylabel("MAE (percentage points)", fontsize=11, labelpad=9)
        figure.legend(handles=handles, loc="center left", bbox_to_anchor=(0.076, 0.82),
                      ncol=4, frameon=False, columnspacing=1.8, fontsize=10)
        figure.text(0.53, 0.105, "Observation delay (sampling intervals)", ha="center", fontsize=11)
        figure.text(0.085, 0.035,
                    "Environments weighted equally. Bars show 95% episode-bootstrap intervals. "
                    "Markers offset within each delay for legibility.",
                    fontsize=8.5, color="#46535d")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            image = Path(staging) / "errors.png"
            figure.savefig(image, format="png", dpi=200)
            image.replace(output)
    return output
