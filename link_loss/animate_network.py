"""Replay saved sensor graphs and an aligned, out-of-environment ACCA GCN forecast."""
import csv
import gzip
import json
import math
import os
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dataset import endpoint_link_loss


def _edges(snapshot):
    return {(left, right) for left, right, _ in snapshot["links"]}


def _components(snapshot):
    remaining = set(snapshot["active_nodes"])
    adjacent = {node: set() for node in remaining}
    for left, right, _ in snapshot["links"]:
        adjacent[left].add(right)
        adjacent[right].add(left)
    groups = []
    while remaining:
        first = min(remaining)
        group = {first}
        queue = [first]
        remaining.remove(first)
        while queue:
            unseen = adjacent[queue.pop()] & remaining
            group.update(unseen)
            remaining.difference_update(unseen)
            queue.extend(unseen)
        groups.append(sorted(group))
    return sorted(groups, key=lambda group: (-len(group), group))


def _largest(groups):
    return len(groups[0]) if groups else 0


def _select_episode(archive, warmup):
    """Largest one-step drop in connected nodes, then net loss of links, then ID/time."""
    best_key = None
    selected = None
    for name in sorted(n for n in archive.namelist() if n.startswith("episodes/")):
        episode = json.loads(archive.read(name))
        snapshots = episode["snapshots"]
        before = _largest(_components(snapshots[warmup]))
        for k in range(warmup, len(snapshots) - 1):
            after = _largest(_components(snapshots[k + 1]))
            link_count = len(snapshots[k]["links"])
            if link_count:
                key = (after - before, len(snapshots[k + 1]["links"]) - link_count,
                       episode["episode_id"], k)
                if best_key is None or key < best_key:
                    best_key, selected = key, (episode, k)
            before = after
    if selected is None:
        raise ValueError("No scored interval with starting links exists for the replay")
    return selected


def _read_forecasts(results, episode, warmup, splits, seed):
    episode_id, condition = episode["episode_id"], episode["condition"]
    splits = [f for f in splits
              if f["protocol"] == "held_out" and episode_id in f["test"]]
    if len(splits) != 1 or splits[0]["held_out_condition"] != condition:
        raise ValueError("Episode is missing from its held-out test condition")
    split = splits[0]
    if episode_id in split["train"] or episode_id in split["validation"]:
        raise ValueError("Illustrated episode overlaps a fitting partition")
    graphs = [_edges(snapshot) for snapshot in episode["snapshots"]]
    targets = {k: endpoint_link_loss(graphs[k], graphs[k + 1]).fraction
               for k in range(warmup, len(graphs) - 1) if graphs[k]}
    predictions = {}
    with gzip.open(results / "predictions.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["protocol"] != "held_out" or row["episode_id"] != episode_id
                    or int(row["seed"]) != seed or int(row["delay_steps"]) != 0):
                continue
            k = int(row["start_index"])
            if (int(row["fold"]) != split["fold"] or row["condition"] != condition
                    or k not in targets or k in predictions):
                raise ValueError("Unexpected or duplicated forecast in selected test episode")
            if not math.isclose(float(row["target"]), targets[k], abs_tol=1e-12, rel_tol=0):
                raise ValueError("Target in CSV disagrees with recorded interval endpoints")
            value = float(row["gcn"])
            if not 0 <= value <= 1:
                raise ValueError("GCN forecast must be a finite fraction in [0, 1]")
            predictions[k] = value
    if set(predictions) != set(targets):
        raise ValueError("Missing held-out GCN predictions for scored intervals")
    return predictions, targets, seed, split["fold"]


# The fixed layout groups nodes by connected component at the selected endpoint.
# It is a drawing coordinate system, not estimated physical sensor positions.
def _layout(groups, all_nodes):
    groups = list(groups)
    missing = sorted(set(all_nodes).difference(node for group in groups for node in group))
    if missing:
        groups.append(missing)
    points = {}
    count = len(groups)
    for i, group in enumerate(groups):
        if count == 1:
            cx, cy, rx, ry = 257, 301, 188, 121
        elif count == 2:
            cx, cy = ((157, 282), (367, 319))[i]
            rx, ry = ((110, 100), (75, 82))[i]
        else:
            angle = i * math.tau / count - math.pi / 2
            cx, cy = 257 + 157 * math.cos(angle), 300 + 75 * math.sin(angle)
            rx = min(44, 110 / math.sqrt(count))
            ry = rx
        for j, node in enumerate(group):
            angle = math.tau * j / len(group) - math.pi / 2
            offset = 0 if len(group) == 1 else 1
            points[node] = (round(cx + rx * offset * math.cos(angle)),
                            round(cy + ry * offset * math.sin(angle)))
    return points


@lru_cache(maxsize=None)
def _font(size, bold=False):
    for filename in (("DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else
                     ("DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


BG, PANEL, GRID, WHITE, MUTED = "#101b29", "#192939", "#34485b", "#f2f5f5", "#adc2cf"
MINT, AMBER, BLUE = "#6cddba", "#ffb36e", "#85b8ff"


def _text(draw, xy, value, size=15, color=WHITE, bold=False, anchor="la"):
    draw.text(xy, value, font=_font(size, bold), fill=color, anchor=anchor)


def _draw_graph(draw, snapshot, positions):
    groups = _components(snapshot)
    biggest = set(groups[0]) if groups else set()
    active = set(snapshot["active_nodes"])
    connected = set()
    for a, b, _ in snapshot["links"]:
        connected.update((a, b))
        draw.line((positions[a], positions[b]), fill="#426a70" if a in biggest else "#866754",
                  width=2)
    for node, (x, y) in positions.items():
        color = MINT if node in biggest else AMBER
        box = (x - 6, y - 6, x + 6, y + 6)
        if node not in active:
            draw.line((x - 4, y - 4, x + 4, y + 4), fill=MUTED, width=2)
            draw.line((x - 4, y + 4, x + 4, y - 4), fill=MUTED, width=2)
        elif node not in connected:
            draw.ellipse(box, fill=PANEL, outline=AMBER, width=2)
        else:
            draw.ellipse(box, fill=color, outline=BG, width=2)
    _text(draw, (45, 444), f"{len(active)} active    {len(snapshot['links'])} links"
          f"    {len(groups)} component{'s' if len(groups) != 1 else ''}", 16, bold=True)
    _text(draw, (45, 472), f"Largest connected component    {_largest(groups)} / {len(positions)} nodes",
          15, MUTED)
    for x, color, label in ((47, MINT, "Largest"), (143, AMBER, "Other")):
        draw.ellipse((x, 513, x + 10, 523), fill=color)
        _text(draw, (x + 15, 509), label, 13)
    draw.ellipse((223, 513, 233, 523), outline=AMBER, width=2)
    _text(draw, (239, 509), "Isolated", 13)
    _text(draw, (321, 509), "×  Inactive", 13, MUTED)


def _draw_trace(draw, k, revealed, snapshots, predictions, targets, first, stop, ymax):
    x0, y0, x1, y1 = 580, 354, 899, 464
    t0, t1 = (snapshots[i]["time_ms"] for i in (first, stop))
    def pos(i, y):
        t = snapshots[i + 1]["time_ms"]
        return (round(x0 + (t - t0) / (t1 - t0) * (x1 - x0)),
                round(y1 - y / ymax * (y1 - y0)))
    for frac in (0, 0.5, 1):
        y = round(y1 - frac * (y1 - y0))
        draw.line((x0, y, x1, y), fill=GRID)
        _text(draw, (x0 - 6, y), f"{frac * ymax:.0%}", 12, MUTED, anchor="rm")
    for values, color, end in ((predictions, BLUE, k), (targets, AMBER, k if revealed else k - 1)):
        prev = None
        for i in range(first, end + 1):
            if i not in values:
                prev = None
                continue
            x, y = pos(i, values[i])
            if prev:
                draw.line((prev, (x, y)), fill=color, width=2)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
            prev = (x, y)
    for x, t, anchor in ((x0, t0, "la"), (x1, t1, "ra")):
        _text(draw, (x, y1 + 7), f"{t/1000:.2f} s", 13, MUTED, anchor=anchor)
    _text(draw, (580, 509), "●  Forecast", 13, BLUE)
    _text(draw, (697, 509), "●  Observed", 13, AMBER)


def _frame(episode, snapshots, positions, predictions, targets, seed, k, revealed,
           first, stop, ymax):
    frame = Image.new("RGB", (944, 606), BG)
    draw = ImageDraw.Draw(frame)
    _text(draw, (26, 14), "Sensor network connectivity", 32, bold=True)
    _text(draw, (26, 59), f"Sample data   /   {episode['episode_id']}"
          f"   /   held-out environment   /   delay 0   /   training seed {seed}", 15, MUTED)
    for box in ((24, 97, 492, 548), (508, 97, 920, 548)):
        draw.rounded_rectangle(box, 14, fill=PANEL, outline=GRID, width=1)
    index = k + int(revealed)
    timestamp = snapshots[index]["time_ms"] / 1000
    _text(draw, (45, 116), "Observed topology", 20, bold=True)
    _text(draw, (470, 120), f"t = {timestamp:.2f} s", 17, MINT, True, "ra")
    _text(draw, (45, 145), "Fixed layout grouped at the selected endpoint", 14, MUTED)
    _draw_graph(draw, snapshots[index], positions)
    _text(draw, (529, 116), "Links lost over the next interval", 20, bold=True)
    t0, t1 = (snapshots[i]["time_ms"] / 1000 for i in (k, k + 1))
    phase = "endpoint observed" if revealed else "forecast issued"
    _text(draw, (529, 151), f"{t0:.2f} → {t1:.2f} s   /   {phase}", 16, MUTED)
    _text(draw, (529, 199), "ACCA GCN", 15, BLUE, True)
    _text(draw, (735, 199), "OBSERVED", 15, AMBER, True)
    _text(draw, (527, 224), f"{predictions[k]:.1%}" if k in predictions else "n/a", 34, BLUE, True)
    actual = (f"{targets[k]:.1%}" if k in targets else "n/a") if revealed else "Pending"
    _text(draw, (733, 224), actual, 34, AMBER, True)
    draw.line((529, 288, 899, 288), fill=GRID)
    _text(draw, (529, 308), "Loss by interval end time", 17, bold=True)
    _draw_trace(draw, k, revealed, snapshots, predictions, targets, first, stop, ymax)
    _text(draw, (26, 565), "Illustrative episode selected by the largest one-step decrease in largest component size.",
          15, MUTED)
    return frame


def write_network_gif(samples_zip, results_dir, output_gif, seed):
    """Write and validate a GIF from recorded graphs and scored GCN predictions."""
    destination = Path(output_gif)
    if destination.suffix.lower() != ".gif":
        raise ValueError("Expected a .gif destination")
    with zipfile.ZipFile(samples_zip) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        splits = json.loads(archive.read("splits.json"))
        warmup = manifest["warmup_snapshots"]
        episode, split_at = _select_episode(archive, warmup)
    predictions, targets, seed, fold = _read_forecasts(results_dir, episode, warmup, splits, seed)
    snapshots = episode["snapshots"]
    stop = min(len(snapshots) - 1, max(warmup, split_at - 3) + 12)
    first = max(warmup, stop - 12)
    groups = _components(snapshots[split_at + 1])
    positions = _layout(groups, range(manifest["node_count"]))
    visible = [series[k] for series in (targets, predictions)
               for k in range(first, stop) if k in series]
    ymax = max(0.10, math.ceil(max(visible) * 10) / 10)
    frames, durations = [], []
    for k in range(first, stop):
        for revealed in (False, True):
            frames.append(_frame(episode, snapshots, positions, predictions, targets, seed,
                                 k, revealed, first, stop, ymax))
            durations.append(1700 if k == split_at else 530 if revealed else 380)
    durations[-1] = max(1800, durations[-1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "replay.gif"
        frames[0].save(staged, save_all=True, append_images=frames[1:], duration=durations,
                       loop=0, optimize=True)
        with Image.open(staged) as decoded:
            if decoded.n_frames != len(frames) or decoded.size != frames[0].size:
                raise ValueError("Encoded GIF does not match the source replay")
            for i, duration in enumerate(durations):
                decoded.seek(i)
                decoded.load()
                if decoded.info["duration"] != duration:
                    raise ValueError("Encoded GIF timing differs from the source replay")
        os.replace(staged, destination)
    before_size = _largest(_components(snapshots[split_at]))
    recovered_at_ms = None
    if _largest(groups) < before_size:
        recovered_at_ms = next((s["time_ms"] for s in snapshots[split_at + 2:stop + 1]
                                if _largest(_components(s)) >= before_size), None)
    return {"profile": manifest["profile"],
            "episode_id": episode["episode_id"], "condition": episode["condition"],
            "protocol": "held_out", "fold": fold, "training_seed": seed, "delay_steps": 0,
            "selection": "largest one-step drop in largest component size; then net link loss, episode ID, index",
            "selected_start_index": split_at, "node_count": len(positions),
            "largest_component_before": before_size, "recovered_at_ms": recovered_at_ms,
            "largest_component_after": _largest(groups), "endpoint_component_sizes": list(map(len, groups)),
            "selected_time_ms": [snapshots[k]["time_ms"] for k in (split_at, split_at + 1)],
            "selected_observed_loss": targets[split_at], "selected_gcn_forecast": predictions[split_at],
            "validated_episode_targets": len(targets), "first_index": first,
            "last_snapshot_index": stop, "frames": len(frames)}
