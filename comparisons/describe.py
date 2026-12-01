"""Summarize fixed Sample data by environment and study."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
GROUPS = ("AV0", "AV1", "AV2", "AV3")


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def write_table(study, name, records):
    path = BASE / study / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def edge_mask(record, prefix):
    active = np.array(json.loads(record[prefix + "alive_mask_json"]), dtype=bool)
    edges = np.array(json.loads(record[prefix + "adjacency_json"])) > 0.5
    return np.triu(edges & active[:, None] & active[None, :], k=1)


def recorded():
    records = []
    intervals = []
    for av in GROUPS:
        stats = Counter()
        episodes = set()
        for row in rows(BASE / "recorded" / "data" / (av + ".csv.gz")):
            before = edge_mask(row, "")
            after = edge_mask(row, "next_")
            n_before = int(before.sum())
            n_after = int(after.sum())
            shared = int((before & after).sum())
            episodes.add(row["episode_id"])
            stats["intervals"] += 1
            stats["eligible_for_loss_rate"] += int(n_before > 0)
            stats["positive_to_zero"] += int(n_before > 0 and n_after == 0)
            stats["retained_at_least_one"] += int(shared > 0)
            intervals.append(dict(av=av, episode=row["episode_id"], step=row["step_index"],
                                  time_s=row["time"], next_time_s=row["next_time"],
                                  links_before=n_before, links_after=n_after, shared_links=shared))
        records.append(dict(av=av, episodes=len(episodes), **stats))
    write_table("recorded", "summary.csv", records)
    write_table("recorded", "intervals.csv", intervals)


def availability():
    methods = {"primary": "primary_link_count", "fixed": "fixed_link_count",
               "acca": "acca_link_count", "equal_budget": "equal_budget_link_count"}
    by_group = defaultdict(list)
    for row in rows(BASE / "availability/data/per_tick.csv.gz"):
        if int(row["time_ms"]) > 0:
            by_group[row["group"]].append(row)
    records = []
    for av in GROUPS:
        group = by_group[av]
        for method, column in methods.items():
            affected = [r for r in group if int(r[column]) == 0]
            records.append(dict(av=av, method=method, endpoints=len(group),
                                zero_link_endpoints=len(affected),
                                episodes_with_zero=len({(r["template"], r["run_id"]) for r in affected}),
                                availability_pct=100 * (1 - len(affected) / len(group))))
    write_table("availability", "summary.csv", records)


def matched():
    records = []
    for av in ("AV1", "AV3"):
        root = BASE / "matched" / "data"
        ticks = {(r["template"], r["run_id"], int(r["elapsed_ms"])): r
                 for r in rows(root / (av + "-ticks.csv.gz"))}
        for layer, count, nodes in (("physical", "physical_links", "physical_nodes"),
                                     ("service", "service_links", "awake_radios")):
            qualifying = set()
            for (template, run, t), row in ticks.items():
                if t == 0:
                    continue
                previous = ticks[template, run, t - 10]
                if (int(previous[count]) > 0 and int(row[count]) == 0
                        and min(int(previous[nodes]), int(row[nodes])) >= 2):
                    qualifying.add((template, run, t))
            pairs = [p for p in rows(root / (av + "-pairs.csv.gz")) if p["layer"] == layer]
            earliest = {}
            for template, run, t in sorted(qualifying):
                earliest.setdefault((template, run), t)
            for pair in pairs:
                template, t = pair["template"], int(pair["elapsed_ms"])
                retained = ticks[template, pair["retained_run_id"], t]
                if earliest.get((template, pair["loss_run_id"])) != t or int(retained[layer + "_shared_links"]) < 1:
                    raise ValueError(f"Invalid matched interval in {av} at {t} ms")
            equal_count = 0
            if layer == "service":
                expected = {(p["template"],p["loss_run_id"],p["retained_run_id"],int(p["elapsed_ms"])) for p in pairs}
                supported = {k for k in expected if ticks[k[0], k[1], k[3]]["awake_radios"] == ticks[k[0], k[2], k[3]]["awake_radios"]}
                supplied = {(p["template"],p["loss_run_id"],p["retained_run_id"],int(p["elapsed_ms"]))
                            for p in rows(root / (av + "-equal-roster-pairs.csv.gz"))}
                if supplied != supported:
                    raise ValueError(f"Equal-roster matches disagree for {av}")
                equal_count = len(supplied)
            records.append(dict(av=av, layer=layer, intervals=sum(t > 0 for _, _, t in ticks),
                                qualifying_losses=len(qualifying), loss_episodes=len(earliest),
                                matched_pairs=len(pairs), equal_roster_pairs=equal_count))
    write_table("matched", "summary.csv", records)


if __name__ == "__main__":
    recorded()
    availability()
    matched()
