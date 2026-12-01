"""Bounded link-loss predictors for the prepared, delayed observation inputs."""

import math
import statistics
from dataclasses import dataclass

import torch
from torch import nn

from graph_encoder import ObservationGCN, graph_tensors
from prepared_data import SUMMARY_FIELDS, standardized_summary


MODEL_NAMES = ("persistence", "summary", "gcn", "gcn_no_neighbors")
SUMMARY_WIDTH = len(SUMMARY_FIELDS) + 1  # An extra flag identifies missing mean RSSI.


def training_target_median(train_examples):
    """Use each eligible training interval once, irrespective of its delay views."""
    targets = {}
    for (episode, interval, _delay), _predictors, target in train_examples:
        if target is None:
            continue
        if not math.isfinite(target) or not 0 <= target <= 1:
            raise ValueError("Expected a training target between zero and one")
        key = episode, interval
        if key in targets and targets[key] != target:
            raise ValueError("Delay views disagree on the training target")
        targets[key] = target
    if not targets:
        raise ValueError("No eligible training intervals for the persistence fallback")
    return statistics.median(targets.values())


@dataclass
class ModelBatch:
    summary: torch.Tensor
    persistence: torch.Tensor
    node_features: torch.Tensor
    adjacency: torch.Tensor
    active_mask: torch.Tensor

    def __len__(self):
        return self.summary.shape[0]

    def select(self, indices):
        """Select rows with a slice or a vector of row indices."""
        return ModelBatch(self.summary[indices], self.persistence[indices],
                          self.node_features[indices], self.adjacency[indices],
                          self.active_mask[indices])


def tensorize(predictors, scaler, fallback):
    """Convert only the model-facing records to CPU tensors, before minibatching."""
    if not math.isfinite(fallback) or not 0 <= fallback <= 1:
        raise ValueError("Expected a training fallback between zero and one")
    summary_rows, previous_values = [], []
    # Several delayed examples use the exact same observation at different ages.
    # Cache only by the observed graph; summary values still belong to each example.
    unique_graphs, graph_indices, indices_by_graph = [], [], {}
    node_count = 1
    for observed in predictors:
        previous = observed["previous_loss_fraction"]
        if previous is None:
            previous = fallback
        if not math.isfinite(previous) or not 0 <= previous <= 1:
            raise ValueError("Expected a previous loss fraction between zero and one")
        previous_values.append(previous)
        scalars = {field: observed[field] for field in SUMMARY_FIELDS}
        scalars["previous_loss_fraction"] = previous
        standardized = standardized_summary(scalars, scaler)
        vector = [0.0 if standardized[field] is None else standardized[field]
                  for field in SUMMARY_FIELDS]
        vector.append(float(observed["mean_rssi_dbm"] is None))
        summary_rows.append(vector)

        active_nodes = tuple(observed["active_nodes"])
        links = tuple(tuple(link) for link in observed["links"])
        signature = active_nodes, links
        graph_index = indices_by_graph.get(signature)
        if graph_index is None:
            graph_index = len(unique_graphs)
            indices_by_graph[signature] = graph_index
            unique_graphs.append({"active_nodes": active_nodes, "links": links})
            if active_nodes:
                node_count = max(node_count, max(active_nodes) + 1)
        graph_indices.append(graph_index)

    if not summary_rows:
        raise ValueError("Cannot make a model batch from an empty input sequence")
    graphs = [graph_tensors(graph, node_count) for graph in unique_graphs]
    graph_rows = torch.tensor(graph_indices, dtype=torch.long)
    node_features, adjacency, active_mask = (
        torch.stack(values).index_select(0, graph_rows) for values in zip(*graphs)
    )
    return ModelBatch(torch.tensor(summary_rows, dtype=torch.float32),
                      torch.tensor(previous_values, dtype=torch.float32),
                      node_features, adjacency, active_mask)


class Persistence(nn.Module):
    def forward(self, batch):
        return batch.persistence


class SummaryRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(SUMMARY_WIDTH, 1)

    def forward(self, batch):
        return self.head(batch.summary).squeeze(-1).sigmoid()


class GraphRegression(nn.Module):
    def __init__(self, hidden_dim, aggregate_neighbors):
        super().__init__()
        self.encoder = ObservationGCN(hidden_dim=hidden_dim, aggregate_neighbors=aggregate_neighbors)
        self.head = nn.Linear(SUMMARY_WIDTH + 2 * hidden_dim, 1)

    def forward(self, batch):
        nodes = self.encoder(batch.node_features, batch.adjacency, batch.active_mask)
        pooled = self.encoder.pool(nodes, batch.active_mask)
        combined = torch.cat((batch.summary, pooled), dim=-1)
        return self.head(combined).squeeze(-1).sigmoid()


def make_model(name, hidden_dim=16):
    if name == "persistence":
        return Persistence()
    if name == "summary":
        return SummaryRegression()
    if name in ("gcn", "gcn_no_neighbors"):
        return GraphRegression(hidden_dim=hidden_dim, aggregate_neighbors=(name == "gcn"))
    raise ValueError(f"Unknown comparison model {name!r}")
