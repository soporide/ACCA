"""Episode-paired MAE, model contrasts, and delay contrasts for sensor forecasts."""

import csv
from collections import defaultdict
from dataclasses import dataclass, field
import io
import math

import numpy as np


MODELS = ("persistence", "summary", "gcn", "gcn_no_neighbors")
DELAYS = (0, 1, 2)
PROTOCOL_LABELS = ("cv", "held_out")

@dataclass
class _Episode:
    condition: str
    fold: str
    targets: dict = field(default_factory=dict)
    errors: dict = field(default_factory=lambda: defaultdict(dict))

    def average(self, seeds):
        """Give seeds equal weight after averaging matched intervals in each cell."""
        indices = sorted(self.targets)
        result = np.zeros((len(DELAYS), len(MODELS)), dtype=np.float64)
        for seed in seeds:
            for delay in DELAYS:
                values = self.errors.get((seed, delay), {})
                if values.keys() != self.targets.keys():
                    raise ValueError("A seed/delay cell has missing or unmatched intervals")
                result[delay] += np.mean([values[i] for i in indices], axis=0)
        return result / len(seeds)


def _collect(rows):
    episodes = defaultdict(dict)
    seeds = set()
    for row in rows:
        protocol, episode_id, condition = row["protocol"], row["episode_id"], row["condition"]
        if protocol not in PROTOCOL_LABELS or not episode_id or not condition or condition == "overall":
            raise ValueError("Invalid protocol, episode ID or condition")
        seed, index, delay = int(row["seed"]), int(row["start_index"]), int(row["delay_steps"])
        if delay not in DELAYS:
            raise ValueError(f"Unexpected delay {delay}")
        seeds.add(seed)
        fold = str(row["fold"])
        if episode_id not in episodes[protocol]:
            episodes[protocol][episode_id] = _Episode(condition, fold)
        episode = episodes[protocol][episode_id]
        if (episode.condition, episode.fold) != (condition, fold):
            raise ValueError(f"Episode {episode_id} changes condition or test fold")

        target = float(row["target"])
        values = [float(row[name]) for name in MODELS]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in [target, *values]):
            raise ValueError("Invalid target or prediction")
        if episode.targets.setdefault(index, target) != target:
            raise ValueError(f"Targets differ across delay or seed in {episode_id} interval {index}")
        cell = episode.errors[seed, delay]
        if index in cell:
            raise ValueError(f"Duplicate prediction in {episode_id}, seed {seed}, delay {delay}")
        cell[index] = tuple(100 * abs(value - target) for value in values)
    if not episodes:
        raise ValueError("No predictions supplied")
    if set(episodes) == set(PROTOCOL_LABELS):
        known, held = episodes["cv"], episodes["held_out"]
        if known.keys() != held.keys() or any(known[i].condition != held[i].condition or
                                               known[i].targets != held[i].targets for i in known):
            raise ValueError("Protocols evaluate different episodes or interval targets")
    held_folds = {(ep.condition, ep.fold) for ep in episodes.get("held_out", {}).values()}
    if (len({condition for condition, _ in held_folds}) != len(held_folds)
            or len({fold for _, fold in held_folds}) != len(held_folds)):
        raise ValueError("Held-out test folds must each correspond to a single distinct condition")
    return episodes, sorted(seeds)


def _metrics(mae):
    """Operate on the last two axes, delay and model; retain bootstrap pairing."""
    summary = MODELS.index("summary")
    ablated = MODELS.index("gcn_no_neighbors")
    previous = MODELS.index("persistence")
    return (
        ("mae", mae),
        ("improvement", mae[..., summary:summary + 1] - mae),
        ("gain_vs_persistence", mae[..., previous:previous + 1] - mae),
        ("gain_vs_ablation", mae[..., ablated:ablated + 1] - mae),
        ("delay_change", mae - mae[..., 0:1, :]),
    )


def _result_rows(protocol, condition, point, draws, episodes, intervals, seeds):
    rows = [[{"protocol": protocol, "condition": condition, "delay_steps": delay,
              "model": model, "episodes": episodes, "intervals": intervals, "seeds": seeds}
             for model in MODELS] for delay in DELAYS]
    for (metric, means), (_, samples) in zip(_metrics(point), _metrics(draws)):
        lower, upper = np.quantile(samples, [0.025, 0.975], axis=0)
        for d, by_model in enumerate(rows):
            for m, row in enumerate(by_model):
                row[f"{metric}_pp"] = float(means[d, m])
                row[f"{metric}_lo_pp"] = float(lower[d, m])
                row[f"{metric}_hi_pp"] = float(upper[d, m])
    return [row for by_model in rows for row in by_model]


def analyze_predictions(rows, *, bootstrap_seed=20261129, replicates=10000):
    """Return percentage-point estimates with stratified episode-bootstrap percentile CIs."""
    if not isinstance(replicates, int) or replicates < 5000:
        raise ValueError("At least 5,000 bootstrap replicates are required")
    data, seeds = _collect(rows)
    reference = next(iter(data.values()))
    groups = defaultdict(list)
    for key in sorted(reference):
        groups[reference[key].condition].append(key)
    rng = np.random.default_rng(bootstrap_seed)
    # One resample applies to every model, delay, and protocol for the same condition.
    indices = {c: rng.integers(len(ids), size=(replicates, len(ids)))
               for c, ids in sorted(groups.items())}
    results = []
    for protocol in PROTOCOL_LABELS:
        if protocol not in data:
            continue
        episodes = data[protocol]
        overall_point = np.zeros((len(DELAYS), len(MODELS)))
        overall_draws = np.zeros((replicates, len(DELAYS), len(MODELS)))
        total_intervals = 0
        for condition, ids in sorted(groups.items()):
            per_episode = np.stack([episodes[key].average(seeds) for key in ids])
            count = sum(len(episodes[key].targets) for key in ids)
            point = per_episode.mean(axis=0)
            draws = per_episode[indices[condition]].mean(axis=1)
            results.extend(_result_rows(protocol, condition, point, draws, len(ids), count, len(seeds)))
            overall_point += point / len(groups)
            overall_draws += draws / len(groups)
            total_intervals += count
        results.extend(_result_rows(protocol, "overall", overall_point, overall_draws,
                                     len(episodes), total_intervals, len(seeds)))
    return results


def tables_csv(results):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    return out.getvalue()


