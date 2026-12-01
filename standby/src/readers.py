"""Timing heads, sensor regression and validation cutoffs."""

import numpy as np

import torch

from torch.nn import functional as F


def window_scores(x, mask, weights, bias):
    node_scores = torch.matmul(x, weights)
    ordered = torch.sort(
        node_scores.masked_fill(~mask, -torch.inf), dim=1, descending=True, stable=True
    ).values[:, :4]
    n = mask.sum(dim=1).clamp(max=4)
    if torch.any(n == 0):
        raise ValueError("Standby windows must contain at least one active sensor.")
    return torch.where(torch.isfinite(ordered), ordered, 0.0).sum(dim=1) / n + bias


def train_reader(raw, active, early):
    x = torch.from_numpy(raw)
    mask = torch.from_numpy(active)
    rms = torch.sqrt(torch.mean(x[mask].square(), dim=0))
    scale = torch.where(rms < 1e-8, 1.0, rms)
    x = x / scale
    w = torch.full((x.shape[-1],), 0.01, dtype=x.dtype, requires_grad=True)
    b = torch.zeros((), dtype=x.dtype, requires_grad=True)
    y = torch.tensor(early, dtype=x.dtype)
    opt = torch.optim.Adam([w, b], lr=0.02)
    for _ in range(400):
        opt.zero_grad()
        score = window_scores(x, mask, w, b)
        loss = F.binary_cross_entropy_with_logits(score, y) + 0.01 * w.square().mean()
        loss.backward()
        opt.step()
    return {
        "rms_scale": scale.tolist(),
        "weight": w.detach().tolist(),
        "bias": b.item(),
        "steps": 400,
    }


def evaluate(raw, active, fit):
    # Use the same arithmetic to set validation cutoffs and to replay decisions.
    with torch.no_grad():
        x = torch.from_numpy(raw) / torch.tensor(fit["rms_scale"], dtype=torch.float64)
        w = torch.tensor(fit["weight"], dtype=torch.float64)
        scores = window_scores(x, torch.from_numpy(active), w, fit["bias"])
    return scores.numpy()


def train_ridge(x, target):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    norm = (x - mean) / scale
    center = target.mean()
    coefs = np.linalg.solve(
        norm.T @ norm + np.eye(x.shape[1]), norm.T @ (target - center)
    )
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coefficients=coefs.tolist(),
        intercept=float(center),
    )


def predict(x, fit):
    return (x - fit["mean"]) / fit["scale"] @ fit["coefficients"] + fit["intercept"]


def choose_cutoff(score, early_cost, late_cost, anchor):
    unique = np.unique(score)
    candidates = np.unique(
        np.r_[
            np.nextafter(unique[0], -np.inf),
            (unique[:-1] + unique[1:]) / 2,
            np.nextafter(unique[-1], np.inf),
            anchor,
            unique,
        ]
    )
    return float(
        min(
            candidates,
            key=lambda b: (
                np.where(score >= b, early_cost, late_cost).sum(),
                abs(b - anchor),
                b,
            ),
        )
    )
