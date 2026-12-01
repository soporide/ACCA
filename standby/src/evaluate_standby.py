"""Train without the test split, then evaluate each frozen standby rule on identical windows."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sample import MAX_NODES, STEP_MS
from readers import train_reader, evaluate, train_ridge, predict, choose_cutoff

REFIT = (
    "full",
    "self",
    "sensor",
    "count",
    "geographic_mix",
    "full_initial",
    "any_change",
)
TRANSFER = ("full", "self", "sensor", "count")
COUNT_NAMES = (
    "adjacent lost edges",
    "lost since start",
    "excess versus previous ordinary scans",
)
BOOT = 10000
CI_SEED = 8391107


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def metadata(data, split):
    with np.load(data / (split + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in ("av", "graph", "replica", "active_n", "slots")}


def branch_features(values, name):
    return values["initial" if name == "full_initial" else "adjacent"][
        :, int(name == "self")
    ]


def costs(labels):
    y = labels["pause_slot"]
    duration = labels["duration_ms"].astype(float)
    return (duration * (y == 1), duration * (y == 0))


def apply_fit(name, values, mask, fit):
    if name in ("full", "self", "full_initial"):
        return evaluate(branch_features(values, name).astype(float), mask, fit)
    if name == "sensor":
        return predict(values["sensor"], fit)
    if name == "count":
        return fit["sign"] * values["counts"][:, fit["reference"]]
    if name == "geographic_mix":
        return values["mix"]
    if name == "any_change":
        return values["counts"][:, 0]
    raise KeyError(name)


def subset(values, indices):
    return {name: x[indices] for name, x in values.items()}


def train_set(data, features):
    inputs = []
    for split in ("train", "validation"):
        meta = metadata(data, split)
        labels = read_npz(data / (split + "_service.npz"))
        arrays = read_npz(features / (split + "_features.npz"))
        mask = np.arange(MAX_NODES) < meta["active_n"][:, None]
        inputs.append((meta, labels, arrays, mask))
    fits = {}
    tr, va = inputs
    for g in range(4):
        train = (tr[0]["av"] == g) & (tr[1]["pause_slot"] >= 0)
        val = va[0]["av"] == g
        xtrain = subset(tr[2], train)
        xval = subset(va[2], val)
        y = tr[1]["pause_slot"][train] == 0
        early, late = [z[val] for z in costs(va[1])]
        for name in REFIT:
            if name in ("full", "self", "full_initial"):
                fit = train_reader(
                    branch_features(xtrain, name).astype(float), tr[3][train], y
                )
                anchor = 0.0
            elif name == "sensor":
                fit = train_ridge(xtrain["sensor"], y.astype(float))
                anchor = 0.5
            elif name == "count":
                alternatives = []
                for j in range(len(COUNT_NAMES)):
                    for sign in (1, -1):
                        score = sign * xval["counts"][:, j]
                        b = choose_cutoff(score, early, late, 0.0)
                        cost = np.where(score >= b, early, late).sum()
                        alternatives.append((float(cost), j, int(sign < 0), b, sign))
                _, j, _, cut, sign = min(alternatives)
                fit = {
                    "reference": j,
                    "reference_name": COUNT_NAMES[j],
                    "sign": sign,
                    "cutoff": cut,
                }
            elif name == "any_change":
                fit = {"cutoff": 1.0}
            else:
                fit = {}
                anchor = 0.0
            score = apply_fit(name, xval, va[3][val], fit)
            if "cutoff" not in fit:
                fit["cutoff"] = choose_cutoff(score, early, late, anchor)
            fit["training_windows_with_pause"] = int(train.sum())
            fit["validation_windows"] = int(val.sum())
            fits[f"AV{g}/{name}"] = fit
    return fits


def fit_phase(study, features, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    fits = train_set(study / "data", features)
    write_json(out / "fits.json", fits)
    paths = [
        study / "data" / n
        for n in (
            "train.npz",
            "validation.npz",
            "train_service.npz",
            "validation_service.npz",
        )
    ]
    paths.extend(
        study / "models" / n for n in ("prior_rules.json", "encoder_node_path.npz")
    )
    receipt = {p.name: digest(p) for p in paths}
    receipt["fits.json"] = digest(out / "fits.json")
    for name in ("sample", "observe", "readers", "evaluate_standby"):
        p = Path(__file__).parent / (name + ".py")
        receipt[p.name] = digest(p)
    write_json(out / "freeze.json", receipt)
    print(
        "Locked 4 AV-specific sets of rules; fits SHA-256",
        receipt["fits.json"],
        flush=True,
    )


def predict_blind(meta, values, fits, old):
    mask = np.arange(MAX_NODES) < meta["active_n"][:, None]
    n = len(mask)
    decisions = {}
    for mode, names in [("refit", REFIT), ("transfer", TRANSFER)]:
        for name in names:
            score = np.empty(n)
            cut = np.empty(n)
            for g in range(4):
                subset_g = meta["av"] == g
                av = f"AV{g}"
                x = subset(values, subset_g)
                m = mask[subset_g]
                if mode == "refit":
                    fit = fits[av + "/" + name]
                    pred = apply_fit(name, x, m, fit)
                    b = fit["cutoff"]
                else:
                    history_name = {
                        "full": "full_embedding",
                        "self": "self_embedding",
                        "count": "edge_turnover",
                        "sensor": "sensor",
                    }[name]
                    fit = old["linked/" + av + "/" + history_name]
                    if name in ("full", "self"):
                        pred = evaluate(
                            x["initial"][:, int(name == "self")].astype(float), m, fit
                        )
                        b = fit["cutoff"]
                    elif name == "sensor":
                        pred = predict(x["prior_sensor"], fit)
                        b = fit["validation_cutoff"]
                    else:
                        pred = x["counts"][:, 1]
                        b = fit["validation_cutoff"]
                score[subset_g] = pred
                cut[subset_g] = b
            decisions[(mode, name)] = (score, cut, (score < cut).astype(int))
    return decisions


def outcome_ms(which, slots, labels):
    row = np.arange(len(which))
    y = labels["pause_slot"]
    length = labels["duration_ms"].astype(int)
    issue = slots[row, which].astype(int) * STEP_MS
    source = np.maximum(y, 0)
    onset = slots[row, source].astype(int) * STEP_MS + labels["lag_ms"][
        row, source
    ].astype(int)
    covered = np.maximum(
        0, np.minimum(onset + length, issue + 260) - np.maximum(onset, issue + 10)
    )
    return issue, np.where(y >= 0, onset, -1), length - covered


def describe(x):
    return {
        "min": float(np.min(x)),
        "median": float(np.median(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
    }


def summarize(meta, labels, decisions):
    av = meta["av"]
    graph = meta["graph"]
    y = labels["pause_slot"]
    means = {}
    for key, (_, _, which) in decisions.items():
        _, _, loss = outcome_ms(which, meta["slots"], labels)
        means[key] = loss
    rng = np.random.default_rng(CI_SEED)
    ids = [np.unique(graph[av == g]) for g in range(4)]
    draws = [rng.integers(0, len(k), size=(BOOT, len(k))) for k in ids]
    cells = []
    for mode, methods in [("transfer", TRANSFER), ("refit", REFIT)]:
        for g in [-1, 0, 1, 2, 3]:
            group = np.ones(len(y), bool) if g == -1 else av == g
            with_pause = group & (y >= 0)
            estimates = {}
            boot = {}
            comparisons = {}
            for m in methods:
                k = (mode, m)
                loss = means[k]
                which = decisions[k][2]
                estimates[m] = dict(
                    down_ms=float(loss[group].mean()),
                    hits=int(np.count_nonzero(which[with_pause] == y[with_pause])),
                    events=int(with_pause.sum()),
                    early_grants=int((which[group] == 0).sum()),
                    windows=int(group.sum()),
                )
                pieces = []
                for gi in range(4):
                    if g != -1 and gi != g:
                        continue
                    per_graph = np.array(
                        [loss[(av == gi) & (graph == i)].mean() for i in ids[gi]]
                    )
                    pieces.append(per_graph[draws[gi]])
                boot[m] = np.concatenate(pieces, axis=1).mean(axis=1)
            for m in methods:
                if m == "full":
                    continue
                low, high = np.percentile(boot[m] - boot["full"], [2.5, 97.5])
                comparisons[m] = dict(
                    saved_ms=estimates[m]["down_ms"] - estimates["full"]["down_ms"],
                    lo=float(low),
                    hi=float(high),
                )
            cells.append(
                dict(
                    mode=mode,
                    av=("all" if g == -1 else f"AV{g}"),
                    graphs=sum(len(ids[gi]) for gi in range(4) if g in (-1, gi)),
                    windows=int(group.sum()),
                    pauses=int(with_pause.sum()),
                    methods=estimates,
                    savings=comparisons,
                )
            )
    return cells


def save_choices(path, meta, labels, decisions):
    rows = []
    for (mode, name), (scores, cut, chosen) in decisions.items():
        issue, onset, loss = outcome_ms(chosen, meta["slots"], labels)
        for i in range(len(issue)):
            rows.append(
                dict(
                    mode=mode,
                    method=name,
                    window=i,
                    av="AV" + str(meta["av"][i]),
                    graph=int(meta["graph"][i]),
                    replica=int(meta["replica"][i]),
                    slot0_ms=int(meta["slots"][i, 0]) * STEP_MS,
                    slot1_ms=int(meta["slots"][i, 1]) * STEP_MS,
                    score=float(scores[i]),
                    cutoff=float(cut[i]),
                    issued_slot=int(chosen[i]),
                    issue_ms=int(issue[i]),
                    standby_start_ms=int(issue[i] + 10),
                    standby_end_ms=int(issue[i] + 260),
                    pause_slot=int(labels["pause_slot"][i]),
                    onset_ms=int(onset[i]),
                    duration_ms=int(labels["duration_ms"][i]),
                    uncovered_ms=int(loss[i]),
                )
            )
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score_phase(study, features, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    freeze = json.loads((out / "freeze.json").read_text())
    assert digest(out / "fits.json") == freeze["fits.json"]
    fits = json.loads((out / "fits.json").read_text())
    old = json.loads((study / "models/prior_rules.json").read_text())
    meta = metadata(study / "data", "test")
    x = read_npz(features / "test_features.npz")
    # Service outcomes are read only after choices have been finalized.
    decisions = predict_blind(meta, x, fits, old)
    labels = read_npz(study / "data/test_service.npz")
    cells = summarize(meta, labels, decisions)
    save_choices(out / "choices.csv", meta, labels, decisions)
    present = labels["pause_slot"] >= 0
    associated = labels["pause_slot"] == labels["regional_slot"]
    null_means = {}
    for key, (_, _, chosen) in decisions.items():
        losses = [
            outcome_ms(
                chosen,
                meta["slots"],
                {**labels, "pause_slot": np.where(present, slot, -1)},
            )[2]
            for slot in (0, 1)
        ]
        null_means["/".join(key)] = float(np.mean(losses))
    example = int(np.flatnonzero(present)[0])
    first = dict(
        index=example,
        av=int(meta["av"][example]),
        graph=int(meta["graph"][example]),
        replica=int(meta["replica"][example]),
        slot_ms=(meta["slots"][example].astype(int) * STEP_MS).tolist(),
        pause_slot=int(labels["pause_slot"][example]),
        onset_ms=int(meta["slots"][example, labels["pause_slot"][example]]) * STEP_MS
        + int(labels["lag_ms"][example, labels["pause_slot"][example]]),
        duration_ms=int(labels["duration_ms"][example]),
        regional_slot=int(labels["regional_slot"][example]),
        chosen={k[0] + "/" + k[1]: int(v[2][example]) for k, v in decisions.items()},
    )
    receipt = dict(
        cells=cells,
        test=dict(
            windows=len(present),
            events=int(present.sum()),
            null=int((~present).sum()),
            aligned_events=int((associated & present).sum()),
            early_pauses=int((labels["pause_slot"] == 0).sum()),
        ),
        null_means_ms=null_means,
        example=first,
        fit_sha256=freeze["fits.json"],
    )
    write_json(out / "metrics.json", receipt)
    print(
        "Scored", len(present), "test windows on", len(decisions), "rules", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "score"))
    for a in ("study", "features", "out"):
        p.add_argument("--" + a, type=Path, required=True)
    a = p.parse_args()
    (fit_phase if a.stage == "fit" else score_phase)(a.study, a.features, a.out)
