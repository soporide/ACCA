"""Train a single observed-graph predictor using episode-level validation MAE."""

import copy
import math
from collections import Counter

import torch

from models import make_model


GRAPH_BATCH_SIZE = 128
INITIAL_LR = 0.005
MIN_GAIN = 0.0001
PATIENCE = 6
MAX_REDUCTIONS = 2
LR_FACTOR = 0.3
MAX_EPOCHS = 240


class _GroupedObservations:
    """Evaluate an observed graph once per minibatch, retaining each distinct delayed label."""

    def __init__(self, role):
        if not role.keys or len(role.keys) != len(role.inputs) or role.targets.shape != (len(role.keys),):
            raise ValueError("Expected at least one aligned input, key and target")
        groups = {}
        episodes = Counter()
        for row, (episode, anchor, delay) in enumerate(role.keys):
            groups.setdefault((episode, anchor - delay), []).append(row)
            episodes[episode] += 1
        rows = list(groups.values())
        first = torch.tensor([members[0] for members in rows])
        maximum = max(map(len, rows))
        self.rows = torch.tensor([members + [-1] * (maximum - len(members)) for members in rows])
        self.node_features = role.inputs.node_features[first]
        self.adjacency = role.inputs.adjacency[first]
        self.active = role.inputs.active_mask[first]
        self.summary = role.inputs.summary
        self.targets = role.targets
        self.episode_weights = torch.tensor(
            [1.0 / (len(episodes) * episodes[episode]) for episode, _, _ in role.keys],
            dtype=torch.float64,
        )

    def forward(self, model, groups):
        mapped = self.rows[groups]
        local, slot = torch.where(mapped >= 0)
        rows = mapped[local, slot]
        inputs = self.summary[rows]
        if hasattr(model, "encoder"):
            active = self.active[groups]
            nodes = model.encoder(self.node_features[groups], self.adjacency[groups], active)
            pooled = model.encoder.pool(nodes, active)
            inputs = torch.cat((inputs, pooled[local]), dim=-1)
        return model.head(inputs).squeeze(-1).sigmoid(), rows

    @torch.no_grad()
    def validation_mae(self, model):
        model.eval()
        error = torch.zeros((), dtype=torch.float64)
        for groups in torch.arange(len(self.rows)).split(GRAPH_BATCH_SIZE):
            predictions, rows = self.forward(model, groups)
            error += ((predictions - self.targets[rows]).abs() * self.episode_weights[rows]).sum()
        return error.item()


def fit_one(name, train, validation, seed, fallback, hidden_dim=16):
    """Return the best validation checkpoint; test examples are never accepted here."""
    if not math.isfinite(fallback) or not 0.0 <= fallback <= 1.0:
        raise ValueError("Expected an eligible training-target median")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = make_model(name, hidden_dim=hidden_dim)
    if name == "persistence":
        return model.eval(), {"selected_epoch": 0, "epochs_run": 0, "stop_reason": "fixed_predictor"}

    # Start every learned head at the same training-only constant predictor.
    clipped = min(max(fallback, 1e-5), 1.0 - 1e-5)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(math.log(clipped / (1.0 - clipped)))
    learning = _GroupedObservations(train)
    selection = _GroupedObservations(validation)
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LR)
    order_rng = torch.Generator().manual_seed(seed)
    best = selection.validation_mae(model)
    if not math.isfinite(best):
        raise ValueError("Non-finite initial validation MAE")
    reference = best
    best_epoch = stagnant = 0
    reductions, history = [], [best]
    weights = copy.deepcopy(model.state_dict())
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for groups in torch.randperm(len(learning.rows), generator=order_rng).split(GRAPH_BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            predictions, rows = learning.forward(model, groups)
            loss = (predictions - learning.targets[rows].to(predictions.dtype)).abs().mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training MAE")
            loss.backward()
            optimizer.step()
        score = selection.validation_mae(model)
        if not math.isfinite(score):
            raise ValueError("Non-finite validation MAE")
        history.append(score)
        if score < best:
            best, best_epoch = score, epoch
            weights = copy.deepcopy(model.state_dict())
        if reference - best >= MIN_GAIN:
            reference = best
            stagnant = 0
        else:
            stagnant += 1
        if stagnant >= PATIENCE:
            if len(reductions) == MAX_REDUCTIONS:
                break
            reductions.append(epoch)
            for group in optimizer.param_groups:
                group["lr"] *= LR_FACTOR
            stagnant = 0
            reference = best
    else:
        raise RuntimeError(f"{name} seed {seed} reached {MAX_EPOCHS} epochs before validation plateau")
    model.load_state_dict(weights)
    model.eval()
    return model, {
        "selected_epoch": best_epoch, "epochs_run": epoch, "stop_reason": "validation_plateau",
        "best_validation_mae": best, "validation_mae": history, "history_starts_at_epoch": 0,
        "lr_reduction_epochs": reductions, "max_epochs": MAX_EPOCHS, "minimum_gain": MIN_GAIN,
        "patience": PATIENCE, "lr_factor": LR_FACTOR, "initial_lr": INITIAL_LR,
        "graph_batch_size": GRAPH_BATCH_SIZE, "optimizer": "Adam", "loss": "MAE",
    }
