"""Training-only normalization for delivered observations."""

import math
import statistics

SUMMARY_FIELDS = ("previous_loss_fraction", "link_count", "mean_rssi_dbm",
                  "previous_interval_ms", "age_ms")


def _fit_summary_scaler(train_ids, rows_by_episode):
    rows = [row for episode_id in train_ids for row in rows_by_episode[episode_id]]
    if not rows:
        raise ValueError("No eligible training observations in fold")
    fields = {}
    for index, field in enumerate(SUMMARY_FIELDS):
        values = [row[index] for row in rows if row[index] is not None]
        mean = statistics.fmean(values) if values else None
        scale = None
        if values:
            scale = math.sqrt(statistics.fmean((value - mean) ** 2 for value in values)) or 1.0
        fields[field] = {"count": len(values), "mean": mean, "scale": scale}
    return {"training_views": len(rows), "fields": fields}


def standardized_summary(predictors, scaler):
    """Standardize available scalars with a single fold's stored training statistics."""
    result = {}
    for field, parameters in scaler["fields"].items():
        value = predictors[field]
        result[field] = None
        if value is not None and parameters["mean"] is not None:
            result[field] = (value - parameters["mean"]) / parameters["scale"]
    return result
