"""Independent checks from raw radio observations, saved calibration and service times."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

TAGS = ("train", "validation", "test")
I, J = np.triu_indices(34, 1)
T = np.arange(25) * 50


def open_tape(folder, split):
    with np.load(folder / (split + ".npz"), allow_pickle=False) as z:
        frames = (
            np.add.accumulate(z["field_delta"].astype(np.int32), axis=1).astype(
                np.float32
            )
            / 1000
        )
        packs = np.bitwise_xor.accumulate(z["edge_flip"], axis=1)
        edges = np.unpackbits(packs, axis=2, bitorder="little")[:, :, : len(I)].astype(
            bool
        )
        return (
            frames,
            edges,
            {k: z[k] for k in ("av", "graph", "replica", "slots", "active_n")},
        )


def scan_counts(x):
    return {
        "n": int(len(x)),
        "min": float(np.min(x)),
        "p25": float(np.percentile(x, 25)),
        "median": float(np.median(x)),
        "p75": float(np.percentile(x, 75)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
    }


def dynamics(study, split):
    fields, edges, meta = open_tape(study / "data", split)
    with np.load(study / "data" / (split + "_service.npz")) as lab:
        regional = lab["regional_slot"]
        target = lab["pause_slot"]
        nwin = len(target)
        lag = lab["lag_ms"]
        duration = lab["duration_ms"]
        assert np.all(lag >= 0) and np.all((duration == 0) == (target < 0))
    row = np.arange(nwin)
    slots = meta["slots"].astype(int)
    prev = edges[:, :-1]
    nxt = edges[:, 1:]
    removals = np.sum(prev & ~nxt, axis=2)
    physical_change = fields[:, 1:] - fields[:, :-1]
    mean_field_change = np.abs(physical_change).sum(axis=(2, 3)) / (
        meta["active_n"].astype(float)[:, None] * 10
    )
    normal = np.ones((nwin, 24), bool)
    normal[row, slots[:, 0] - 1] = False
    normal[row, slots[:, 1] - 1] = False
    regional_k = slots[row, regional] - 1
    local_k = slots[row, 1 - regional] - 1
    assert np.all(slots[:, 0] < slots[:, 1])
    result = dict(
        graphs=nwin // 4,
        windows=nwin,
        ordinary_intervals=int(normal.sum()),
        ordinary_joint_changes=int(
            np.count_nonzero(normal & (removals > 0) & (mean_field_change > 0))
        ),
        ordinary_lost_links=scan_counts(removals[normal]),
        ordinary_abs_sensor_step=scan_counts(mean_field_change[normal]),
        regional_lost_links=scan_counts(removals[row, regional_k]),
        local_lost_links=scan_counts(removals[row, local_k]),
        pauses=int((target >= 0).sum()),
        aligned=int((target == regional).sum()),
        no_pause=int((target < 0).sum()),
    )
    if split != "test":
        return result, None
    cross = (fields[:, 0, I, 0] >= 0.5) != (fields[:, 0, J, 0] >= 0.5)
    warnings = {}
    for kind, col in [("regional", regional), ("local", 1 - regional)]:
        tick = slots[row, col]
        frac = (
            (edges[row, tick] & cross).sum(axis=1)
            - (edges[row, tick - 1] & cross).sum(axis=1)
        ) / removals[row, tick - 1]
        counts = removals[row, tick - 1]
        bins = np.arange(0, 105, 5)
        mix_bins = np.linspace(-1, 1, 21)
        warnings[kind] = {
            "edge_count": scan_counts(counts),
            "cross_zone_fraction": scan_counts(frac),
            "count_bins": bins.tolist(),
            "count_freq": np.histogram(counts, bins)[0].tolist(),
            "fraction_bins": mix_bins.tolist(),
            "fraction_freq": np.histogram(frac, mix_bins)[0].tolist(),
        }
    result["candidate_distributions"] = warnings
    first = int(np.flatnonzero(target >= 0)[0])
    n = int(meta["active_n"][first])
    cross = (fields[first, 0, I, 0] >= 0.5) != (fields[first, 0, J, 0] >= 0.5)
    mixing = (nxt[first].astype(int) - prev[first].astype(int))[:, cross].sum(
        axis=1
    ) / removals[first]
    example = dict(
        time_ms=T[1:].tolist(),
        mean_abs_node_step=mean_field_change[first].tolist(),
        lost=removals[first].tolist(),
        cross_mix=mixing.tolist(),
        n=n,
        index=first,
    )
    return result, example


def ref_metrics(fields, edges, rssi, n, tick):
    s = []
    tele = []
    for j in range(tick + 1):
        mask = edges[j]
        f = fields[j]
        radio = rssi[j, mask].astype(float) * 0.25
        row = np.array([len(radio), 2 * len(radio) / n, radio.mean(), radio.std()])
        s.append(row)
        active = f[:n].astype(float)
        tele.append(np.r_[row, active.mean(0), active.std(0)])
    s = np.asarray(s)
    tele = np.asarray(tele)
    t = 50 * tick
    delta = np.abs(fields[tick, :n].astype(float) - fields[tick - 1, :n])
    primary = np.r_[t, tele[-1], tele[-2], tele[0], tele.mean(0), delta.mean(0)]
    historical = np.r_[t, s[-1], s[-2], s[0], s.mean(0), s.min(0), s.max(0)]
    losses = lambda a, b: int(np.count_nonzero(a & ~b))
    recent = np.array([losses(edges[k], edges[k + 1]) for k in range(tick)])
    counts = np.array(
        [recent[-1], losses(edges[0], edges[tick]), recent[-1] - recent[:-1].mean()]
    )
    loc = fields[0, :, 0] > 0.5
    cross = loc[I] != loc[J]
    mix = (int(edges[tick, cross].sum()) - int(edges[tick - 1, cross].sum())) / recent[
        -1
    ]
    return primary, historical, counts, mix


def learned_score(raw, n, fit):
    per_node = (raw[:n].astype(float) / np.asarray(fit["rms_scale"])) @ fit["weight"]
    top = np.sort(per_node)[-4:]
    return float(top.mean() + fit["bias"])


def audit(study, features, out):
    dynamic = {}
    trace = None
    for split in TAGS:
        dyn, ex = dynamics(study, split)
        dynamic[split] = dyn
        if ex:
            trace = ex
    fields, edges, meta = open_tape(study / "data", "test")
    with np.load(study / "data/test_service.npz", allow_pickle=False) as z:
        labels = dict(z)
    with np.load(study / "data/test.npz", allow_pickle=False) as z:
        radio = z["rssi_quarter_dbm"]
    with np.load(features / "test_features.npz") as z:
        signal = dict(z)
    prior = json.loads((study / "models/prior_rules.json").read_text())
    state = json.loads((out / "fits.json").read_text())
    summary = json.loads((out / "metrics.json").read_text())
    target = labels["pause_slot"]
    av = meta["av"]
    graph = meta["graph"]
    max_feature = 0.0
    n = len(av)
    for i in range(n):
        check = ref_metrics(
            fields[i],
            edges[i],
            radio[i],
            int(meta["active_n"][i]),
            int(meta["slots"][i, 0]),
        )
        for k, v in zip(("sensor", "prior_sensor", "counts", "mix"), check):
            max_feature = max(max_feature, float(np.max(np.abs(signal[k][i] - v))))
    assert max_feature < 1e-9, max_feature
    max_score = 0.0
    discrepancies = 0
    max_time = 0
    recorded = defaultdict(dict)
    grid = np.arange(0, 1500, 10)
    with (out / "choices.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["window"])
            m = row["method"]
            mode = row["mode"]
            k = (mode, m)
            assert i not in recorded[k]
            g = int(av[i])
            nn = int(meta["active_n"][i])
            if mode == "refit":
                rule = state[f"AV{g}/{m}"]
                cut = rule["cutoff"]
                if m in ("full", "self", "full_initial"):
                    raw = signal["initial" if m == "full_initial" else "adjacent"][
                        i, int(m == "self")
                    ]
                    score = learned_score(raw, nn, rule)
                elif m == "geographic_mix":
                    score = signal["mix"][i]
                elif m == "count":
                    score = rule["sign"] * signal["counts"][i, rule["reference"]]
                elif m == "any_change":
                    score = signal["counts"][i, 0]
                else:
                    score = (
                        (signal["sensor"][i] - rule["mean"]) / rule["scale"]
                    ) @ rule["coefficients"] + rule["intercept"]
            else:
                name = {
                    "full": "full_embedding",
                    "self": "self_embedding",
                    "sensor": "sensor",
                    "count": "edge_turnover",
                }[m]
                rule = prior[f"linked/AV{g}/{name}"]
                cut = rule.get("validation_cutoff", rule.get("cutoff"))
                if m in ("full", "self"):
                    score = learned_score(
                        signal["initial"][i, int(m == "self")], nn, rule
                    )
                elif m == "sensor":
                    score = (
                        (signal["prior_sensor"][i] - rule["mean"]) / rule["scale"]
                    ) @ rule["coefficients"] + rule["intercept"]
                else:
                    score = signal["counts"][i, 1]
            assert float(row["cutoff"]) == cut
            gap = abs(score - float(row["score"]))
            max_score = max(max_score, gap)
            which = int(score < cut)
            if which != int(row["issued_slot"]):
                if abs(cut - score) > 1e-10:
                    raise ValueError("Choice mismatch")
                discrepancies += 1
                which = int(row["issued_slot"])
            issue = int(meta["slots"][i, which]) * 50
            assert (
                int(row["issue_ms"]) == issue
                and int(row["standby_start_ms"]) == issue + 10
                and int(row["standby_end_ms"]) == issue + 260
            )
            onset = -1
            if target[i] >= 0:
                onset = int(meta["slots"][i, target[i]]) * 50 + int(
                    labels["lag_ms"][i, target[i]]
                )
            down = (
                (grid >= onset)
                & (grid < onset + int(labels["duration_ms"][i]))
                & (target[i] >= 0)
            )
            reserve = (grid >= issue + 10) & (grid < issue + 260)
            uncovered = int(10 * np.count_nonzero(down & ~reserve))
            assert int(reserve.sum()) == 25 and int(row["onset_ms"]) == onset
            max_time = max(max_time, abs(uncovered - int(row["uncovered_ms"])))
            recorded[k][i] = (uncovered, int(which == target[i]))
    assert (
        max_time == 0
        and max_score < 1e-9
        and sum(map(len, recorded.values())) == 11 * n
    )
    rng = np.random.default_rng(8391107)
    vectors = []
    for g in range(4):
        ids = np.unique(graph[av == g])
        assert len(ids) == 32
        vectors.append(rng.choice(ids, size=(10000, len(ids)), replace=True))
    max_ci = 0.0
    count = 0
    for cell in summary["cells"]:
        mode = cell["mode"]
        me = cell["av"]
        group_ids = range(4) if me == "all" else [int(me[-1])]
        mask = np.isin(av, list(group_ids))
        keys = np.flatnonzero(mask)
        full = np.array([recorded[(mode, "full")][i][0] for i in range(n)])
        for m, stats in cell["methods"].items():
            vals = np.array([recorded[(mode, m)][i] for i in range(n)])
            assert (
                np.mean(vals[keys, 0]) == stats["down_ms"]
                and np.sum(vals[keys, 1]) == stats["hits"]
            )
            if m == "full":
                continue
            delta = vals[:, 0] - full
            draw = []
            for g in group_ids:
                per = np.array(
                    [
                        delta[(av == g) & (graph == i)].mean()
                        for i in np.unique(graph[av == g])
                    ]
                )
                draw.append(per[vectors[g]])
            low, high = np.percentile(
                np.concatenate(draw, axis=1).mean(axis=1), [2.5, 97.5]
            )
            v = cell["savings"][m]
            max_ci = max(
                max_ci,
                abs(low - v["lo"]),
                abs(high - v["hi"]),
                abs(delta[keys].mean() - v["saved_ms"]),
            )
            count += 1
    assert max_ci < 1e-10
    balanced_expected = labels["duration_ms"].mean() / 2
    assert all(
        abs(v - balanced_expected) < 1e-10 for v in summary["null_means_ms"].values()
    )
    full_path = signal["adjacent"][:, 0]
    self_path = signal["adjacent"][:, 1]
    return dict(
        physical=dynamic,
        example=trace,
        decisions=n * len(recorded),
        maximum_score_difference=max_score,
        independent_threshold_roundoff_ties=discrepancies,
        maximum_sensor_count_feature_difference=max_feature,
        max_binned_downtime_difference_ms=max_time,
        paired_intervals=count,
        maximum_interval_discrepancy_ms=max_ci,
        control_checks=dict(
            counterbalanced_mean_ms=float(balanced_expected),
            methods_checked=len(recorded),
        ),
        nonzero_adjacent_full=int(np.any(full_path != 0, axis=(1, 2)).sum()),
        nonzero_adjacent_self=int(np.any(self_path != 0, axis=(1, 2)).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "features", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    result = audit(a.study, a.features, a.out)
    (a.out / "audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Verified",
        result["decisions"],
        "choices and",
        result["paired_intervals"],
        "paired intervals.",
        flush=True,
    )
