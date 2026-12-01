"""Prepare causal model inputs and shared endpoint labels for a sensor episode."""

from statistics import fmean

from dataset import endpoint_link_loss


def _observed_history(snapshots):
    """At source j, history ends with the measured transition from j-1 to j."""
    observations, summaries, labels = [], [], []
    previous_edges = None
    previous_time = None
    previous_loss = None
    for snapshot in snapshots:
        time_ms = snapshot["time_ms"]
        links = [[left, right, signal] for left, right, signal in snapshot["links"]]
        edges = {(left, right) for left, right, _ in links}
        if previous_edges is not None:
            label = endpoint_link_loss(previous_edges, edges)
            labels.append(label)
            if label.fraction is not None:
                previous_loss = label.fraction
        observations.append({"active_nodes": list(snapshot["active_nodes"]), "links": links})
        summaries.append({
            "previous_interval_ms": None if previous_time is None else time_ms - previous_time,
            "previous_loss_fraction": previous_loss,
            "link_count": len(links),
            "mean_rssi_dbm": fmean(signal for _, _, signal in links) if links else None,
        })
        previous_edges, previous_time = edges, time_ms
    return observations, summaries, labels


def build_episode_views(episode: dict, manifest: dict) -> dict:
    """Prepare a single target per scored interval and a graph reference per delay."""
    snapshots = episode["snapshots"]
    delays = manifest["delay_steps"]
    warmup = manifest["warmup_snapshots"]
    if delays != [0, 1, 2] or warmup < max(delays):
        raise ValueError("Expected delay steps 0, 1, 2 and sufficient warmup snapshots")
    if len(snapshots) != warmup + manifest["prediction_intervals"] + 1:
        raise ValueError("Snapshot count differs from the manifest")
    times = [snapshot["time_ms"] for snapshot in snapshots]
    if any(end <= start for start, end in zip(times, times[1:])):
        raise ValueError("Snapshot times must increase strictly")
    # The archive records arrivals even for warmup frames. Checking every frame
    # guarantees the entire history through j has arrived when its summaries are used.
    for index, snapshot in enumerate(snapshots):
        expected = [times[index + d] if index + d < len(times) else None for d in delays]
        if snapshot["arrival_ms"] != expected:
            raise ValueError(f"Incorrect arrival schedule at source snapshot {index}")

    observations, summaries, labels = _observed_history(snapshots)
    intervals = []
    for index in range(warmup, len(snapshots) - 1):
        cutoff = times[index]
        views = []
        for delay in delays:
            source = index - delay
            age_ms = cutoff - times[source]
            views.append({
                "delay_steps": delay, "source_index": source, "source_ms": times[source],
                "arrival_ms": snapshots[source]["arrival_ms"][delay],
                "age_ms": age_ms, "age_seconds": age_ms / 1000,
                **summaries[source],
            })
        label = labels[index]
        intervals.append({
            "start_index": index, "start_ms": cutoff, "end_ms": times[index + 1],
            "initial_links": label.initial_links, "lost_links": label.lost_links,
            "target_fraction": label.fraction, "views": views,
        })
    return {"episode_id": episode["episode_id"], "condition": episode["condition"],
            "observations": observations, "intervals": intervals}


def model_input(episode_views: dict, interval: dict, delay_steps: int) -> dict:
    """Select a single available graph and its observed predictors for a model."""
    if type(delay_steps) is not int or delay_steps not in (0, 1, 2):
        raise ValueError("Expected delay step 0, 1, or 2")
    view = interval["views"][delay_steps]
    source = view["source_index"]
    cutoff = interval["start_ms"]
    if (view["delay_steps"] != delay_steps or source < 0
            or source != interval["start_index"] - delay_steps
            or view["arrival_ms"] != cutoff or view["source_ms"] > cutoff
            or view["age_ms"] != cutoff - view["source_ms"]):
        raise ValueError("View does not match the prediction cutoff and delay")
    observation = episode_views["observations"][source]
    return {
        "active_nodes": list(observation["active_nodes"]),
        "links": [list(link) for link in observation["links"]],
        "age_ms": view["age_ms"],
        "previous_interval_ms": view["previous_interval_ms"],
        "previous_loss_fraction": view["previous_loss_fraction"],
        "link_count": view["link_count"],
        "mean_rssi_dbm": view["mean_rssi_dbm"],
    }
