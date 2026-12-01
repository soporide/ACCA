"""Episode partitions and training-only preprocessing for the performance comparison."""

import json
import zipfile
from dataclasses import dataclass

import torch

from delayed_inputs import build_episode_views, model_input
from models import tensorize, training_target_median
from observation_timing import TimingCounts, episode_timing
from prepared_data import SUMMARY_FIELDS, _fit_summary_scaler


ROLES = ("train", "validation", "test")


@dataclass
class RoleData:
    keys: list
    targets: torch.Tensor
    inputs: object


def validate_partition(split, conditions):
    if split["protocol"] not in ("cv", "held_out"):
        raise ValueError("Expected a CV or held-out-environment split")
    seen = set()
    for role in ROLES:
        ids = split[role]
        if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"Empty or overlapping {role} episode assignment")
        seen.update(ids)
    if seen != set(conditions):
        raise ValueError("Split omits episodes or references unknown episodes")
    if split["protocol"] == "held_out":
        held_out = split["held_out_condition"]
        expected = {key for key, value in conditions.items() if value == held_out}
        if set(split["test"]) != expected:
            raise ValueError("Held-out condition must occupy exactly the test role")
        known = set(conditions.values()) - {held_out}
        for role in ("train", "validation"):
            if {conditions[key] for key in split[role]} != known:
                raise ValueError(f"{role} role must cover every known condition")


class PerformanceData:
    """Read each sample episode once and share observed frames across delay views."""

    def __init__(self, prepared_path):
        self.conditions = {}
        self._rows = {}
        self._summary_rows = {}
        with zipfile.ZipFile(prepared_path) as archive:
            self.manifest = json.loads(archive.read("manifest.json"))
            self.splits = json.loads(archive.read("splits.json"))
            timing = {name: TimingCounts(self.manifest["delay_steps"]) for name in self.manifest["conditions"]}
            for name in sorted(n for n in archive.namelist() if n.startswith("episodes/")):
                episode = json.loads(archive.read(name))
                key = episode["episode_id"]
                if key in self.conditions or name != f"episodes/{key}.json":
                    raise ValueError(f"Duplicate or inconsistent episode ID {key}")
                self.conditions[key] = episode["condition"]
                timing[episode["condition"]].merge(episode_timing(episode, self.manifest["delay_steps"]))
                self._load_episode(build_episode_views(episode, self.manifest))
        for split in self.splits:
            validate_partition(split, self.conditions)
        total = TimingCounts(self.manifest["delay_steps"])
        for group in timing.values():
            total.merge(group)
        self.timing = {"profile": self.manifest["profile"], "total": total.report(),
                       "by_condition": {key: group.report() for key, group in timing.items()}}

    def _load_episode(self, episode):
        episode_id = episode["episode_id"]
        rows, summary_rows, graphs = [], [], {}
        for interval in episode["intervals"]:
            target = interval["target_fraction"]
            if target is None:
                continue
            for view in interval["views"]:
                delay, source = view["delay_steps"], view["source_index"]
                predictors = model_input(episode, interval, delay)
                # Every reference to this delivered frame shares immutable graph
                # data. Causal per-view summary fields (in particular age) stay local.
                if source not in graphs:
                    graphs[source] = (tuple(predictors["active_nodes"]),
                                      tuple(tuple(link) for link in predictors["links"]))
                predictors["active_nodes"], predictors["links"] = graphs[source]
                key = episode_id, interval["start_index"], delay
                rows.append((key, predictors, target))
                summary_rows.append(tuple(predictors[field] for field in SUMMARY_FIELDS))
        self._rows[episode_id], self._summary_rows[episode_id] = rows, summary_rows

    def role_data(self, split, requested_roles=ROLES):
        validate_partition(split, self.conditions)
        train_ids = split["train"]
        scaler = _fit_summary_scaler(train_ids, self._summary_rows)
        fallback = training_target_median(row for key in train_ids for row in self._rows[key])
        roles = {}
        for role in requested_roles:
            rows = [row for key in split[role] for row in self._rows[key]]
            if not rows:
                raise ValueError(f"No eligible {role} examples for split {split['fold']}")
            batch = tensorize((predictors for _, predictors, _ in rows), scaler, fallback)
            roles[role] = RoleData([key for key, _, _ in rows],
                                   torch.tensor([target for _, _, target in rows], dtype=torch.float64),
                                   batch)
        return roles, scaler, fallback
