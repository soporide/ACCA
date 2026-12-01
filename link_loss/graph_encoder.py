"""Batched ACCA observation encoder for passive sensor-network snapshots."""

import math

import torch
from torch import nn


def graph_tensors(predictors, node_count):
    """Build two node features and a symmetric graph from one delivered snapshot.

    The columns are degree divided by the maximum possible active degree, and
    mean incident RSSI in units of 100 dBm. An isolated node has two zeros.
    """
    if type(node_count) is not int or node_count < 1:
        raise ValueError("Expected at least one node slot")
    active = [False] * node_count
    for node in predictors["active_nodes"]:
        if type(node) is not int or not 0 <= node < node_count or active[node]:
            raise ValueError("Invalid or repeated active node")
        active[node] = True
    adjacency = [[False] * node_count for _ in active]
    degree = [0] * node_count
    signal_sum = [0.0] * node_count
    for left, right, rssi in predictors["links"]:
        if (type(left) is not int or type(right) is not int or not 0 <= left < right < node_count
                or not active[left] or not active[right] or adjacency[left][right]
                or not math.isfinite(rssi)):
            raise ValueError("Expected a unique observed link between two active nodes with finite RSSI")
        adjacency[left][right] = adjacency[right][left] = True
        degree[left] += 1
        degree[right] += 1
        signal_sum[left] += rssi
        signal_sum[right] += rssi
    possible = max(1, sum(active) - 1)
    features = [[count / possible, total / (100 * max(1, count))]
                for count, total in zip(degree, signal_sum)]
    return (torch.tensor(features, dtype=torch.float32),
            torch.tensor(adjacency, dtype=torch.bool),
            torch.tensor(active, dtype=torch.bool))


class _GraphConvolutions(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(2)])

    def forward(self, features, normalized, mask):
        for layer in self.layers:
            messages = layer(features)
            if normalized is not None:
                messages = torch.bmm(normalized, messages)
            features = torch.tanh(messages) * mask
        return features


class ObservationGCN(nn.Module):
    """Map [batch, slots, 2] observed features to masked per-node embeddings."""

    def __init__(self, hidden_dim=32, aggregate_neighbors=True):
        super().__init__()
        self.aggregate_neighbors = aggregate_neighbors
        # Keep reference parameter names so weights can be copied by name.
        self.feature_encoder = nn.Sequential(nn.Linear(2, hidden_dim), nn.Tanh(),
                                             nn.Linear(hidden_dim, hidden_dim))
        self.entanglement_proj = nn.Linear(hidden_dim, hidden_dim)
        self.encoder = _GraphConvolutions(hidden_dim)

    def forward(self, node_features, adjacency, active_mask):
        if (node_features.ndim != 3 or node_features.shape[-1] != 2
                or active_mask.shape != node_features.shape[:2]
                or adjacency.shape != (*active_mask.shape, active_mask.shape[1])):
            raise ValueError("Expected features [B,N,2], adjacency [B,N,N] and active nodes [B,N]")
        active = active_mask.bool()
        mask = active.unsqueeze(-1)
        features = torch.nan_to_num(node_features).clamp(-10, 10) * mask
        base = self.feature_encoder(features) * mask
        projected = torch.tanh(self.entanglement_proj(base)) * mask
        if not self.aggregate_neighbors:
            # Both the projected neighbor mean and the two convolutional neighbor
            # sums disappear. Every linear layer still acts on each active node.
            return self.encoder(projected, None, mask)

        edges = adjacency > 0.5
        edges = (edges | edges.transpose(1, 2)) & mask & mask.transpose(1, 2)
        edges = edges.masked_fill(torch.diag_embed(active), False).to(features.dtype)
        degree = edges.sum(dim=2, keepdim=True)
        context = torch.bmm(edges, projected) / degree.clamp_min(1)

        with_self = edges + torch.diag_embed(active.to(features.dtype))
        self_degree = with_self.sum(dim=2, keepdim=True).clamp_min(1)
        normalized = with_self * (self_degree * self_degree.transpose(1, 2)).rsqrt()
        return self.encoder(projected + context, normalized, mask)

    @staticmethod
    def pool(embeddings, active_mask):
        """Concatenate active-node mean and maximum, returning zeros for an empty graph."""
        active = active_mask.bool().unsqueeze(-1)
        mean = (embeddings * active).sum(dim=1) / active.sum(dim=1).clamp_min(1)
        maximum = embeddings.masked_fill(~active, -torch.inf).amax(dim=1)
        maximum = torch.where(active.any(dim=1), maximum, 0.0)
        return torch.cat([mean, maximum], dim=1)
