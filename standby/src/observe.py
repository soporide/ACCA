"""Current-only observations and frozen ACCA node embeddings for standby monitoring."""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from sample import MAX_NODES, UPPER, STEP_MS, unpack

CAPACITY = 64
HIDDEN = 32


class FrozenNodePath(nn.Module):
    """Frozen node-embedding layers used by both ACCA readers."""

    def __init__(self, weights):
        super().__init__()
        self.feature_encoder = nn.Sequential(
            nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 32)
        )
        self.entanglement_proj = nn.Linear(32, 32)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Linear(32, 32), nn.Linear(32, 32)])
        self.load_state_dict(
            {k: torch.from_numpy(weights[k]) for k in self.state_dict()}, strict=True
        )
        self.requires_grad_(False).eval()

    def forward(self, adjacency, features, alive, inter_node):
        mask = torch.from_numpy(alive)
        x = torch.from_numpy(features).clamp(-10, 10) * mask[:, None]
        edges = torch.from_numpy(np.array(np.nonzero(adjacency))).long()
        degree = torch.tensor(adjacency.sum(1), dtype=x.dtype)
        if not inter_node:
            edges = edges[:, :0]
        projected = (
            torch.tanh(self.entanglement_proj(self.feature_encoder(x) * mask[:, None]))
            * mask[:, None]
        )
        context = torch.zeros_like(projected)
        if edges.numel():
            context.index_add_(0, edges[0], projected[edges[1]])
            context = context / degree.clamp_min(1)[:, None]
        x = (projected + context) * mask[:, None]
        active = torch.nonzero(mask, as_tuple=False).flatten()
        indices = torch.cat([edges, torch.stack([active, active])], dim=1)
        degree = (
            torch.bincount(indices[0], minlength=len(mask)).to(x.dtype).clamp_min(1)
        )
        norms = (degree[indices[0]] * degree[indices[1]]).rsqrt()
        graph = torch.sparse_coo_tensor(
            indices, norms, (len(mask), len(mask))
        ).coalesce()
        for layer in self.encoder.layers:
            x = torch.tanh(torch.sparse.mm(graph, layer(x))) * mask[:, None]
        return x.numpy().copy()[:MAX_NODES]


def snapshot_for_encoder(edges, features, n):
    adj = np.zeros((CAPACITY, CAPACITY), bool)
    adj[UPPER] = edges
    adj |= adj.T.copy()
    values = np.zeros((CAPACITY, 10), np.float32)
    values[:n] = features[:n]
    return adj, values, np.arange(CAPACITY) < n


def sensor_data(history, edges, radio, n, tick):
    total = edges.sum(axis=1)
    avg = (radio * edges).sum(axis=1, dtype=np.float64) / total
    std = np.sqrt(
        (np.square(radio - avg[:, None]) * edges).sum(axis=1, dtype=np.float64) / total
    )
    scalars = np.column_stack((total, 2 * total / n, avg, std))
    local = history[:, :n].astype(float)
    telemetry = np.concatenate((scalars, local.mean(axis=1), local.std(axis=1)), axis=1)
    recent = np.abs(local[-1] - local[-2]).mean(axis=0)
    sensor = np.concatenate(
        (
            [tick * STEP_MS],
            telemetry[-1],
            telemetry[-2],
            telemetry[0],
            telemetry.mean(axis=0),
            recent,
        )
    )
    archived = np.concatenate(
        (
            [tick * STEP_MS],
            scalars[-1],
            scalars[-2],
            scalars[0],
            scalars.mean(axis=0),
            scalars.min(axis=0),
            scalars.max(axis=0),
        )
    )
    lost = (edges[:-1] & ~edges[1:]).sum(axis=1)
    base_lost = int((edges[0] & ~edges[-1]).sum())
    counts = np.array([lost[-1], base_lost, lost[-1] - lost[:-1].mean()], float)
    cross = (history[0, UPPER[0], 0] >= 0.5) != (history[0, UPPER[1], 0] >= 0.5)
    growth = np.count_nonzero(cross & edges[-1]) - np.count_nonzero(cross & edges[-2])
    mixing = growth / max(1, int(lost[-1]))
    return sensor, archived, counts, mixing


def prefix_features(field_history, edge_history, radio, n, tick, hidden):
    # The caller physically slices both tapes at the decision before entering this function.
    if len(field_history) != tick + 1 or len(edge_history) != tick + 1:
        raise ValueError("Prefix must end at decision")
    sensor, archived, counts, mix = sensor_data(
        field_history, edge_history, radio, n, tick
    )
    states = []
    for i in [0, tick - 1, tick]:
        states.append(
            hidden(*snapshot_for_encoder(edge_history[i], field_history[i], n))
        )
    h = np.asarray(states).astype(np.float64)
    return {
        "adjacent": np.abs(h[2] - h[1]),
        "initial": np.abs(h[2] - h[0]),
        "sensor": sensor,
        "prior_sensor": archived,
        "counts": counts,
        "mix": mix,
    }


@torch.inference_mode()
def extract(data_path, weights_path, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(weights_path, allow_pickle=False) as weights:
        model = FrozenNodePath(weights)

    def hidden(adjacency, features, mask):
        return [
            model(adjacency, features, mask, neighbors) for neighbors in (True, False)
        ]

    with np.load(data_path, allow_pickle=False) as packed:
        fields, edges = unpack(packed)
        radio = packed["rssi_quarter_dbm"].astype(np.float32) * 0.25
        slots = packed["slots"][:, 0]
        ns = packed["active_n"]
    result = {}
    for i, t in enumerate(slots.astype(int)):
        row = prefix_features(
            fields[i, : t + 1],
            edges[i, : t + 1],
            radio[i, : t + 1],
            int(ns[i]),
            t,
            hidden,
        )
        for key, value in row.items():
            result.setdefault(key, []).append(value)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in result.items()})
    print(f"Read {len(ns)} observation windows.", flush=True)
