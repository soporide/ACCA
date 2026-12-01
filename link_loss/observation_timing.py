"""Match passive observations of a closed outage to its arrival at each replay delay."""

import math
from bisect import bisect_left
from collections import Counter

def _percentile(values, fraction):
    index = (len(values) - 1) * fraction
    left = math.floor(index)
    return values[left] + (index - left) * (values[math.ceil(index)] - values[left])


class TimingCounts:
    def __init__(self, delays):
        self.episodes = 0
        self.completed = 0
        self.missed = 0
        self.open = 0
        self.lags = {delay: [] for delay in delays}
        self.censored_delivery = Counter()
        self.after_recovery = Counter()

    def merge(self, other):
        self.episodes += other.episodes
        self.completed += other.completed
        self.missed += other.missed
        self.open += other.open
        for delay in self.lags:
            self.lags[delay].extend(other.lags[delay])
        self.censored_delivery.update(other.censored_delivery)
        self.after_recovery.update(other.after_recovery)

    def report(self):
        counts = {"episodes": self.episodes, "down_events": self.completed + self.open,
                  "completed_outages": self.completed, "missed_completed_outages": self.missed,
                  "open_outages_at_end": self.open, "by_delay": {}}
        for delay, lags in self.lags.items():
            sorted_lags = sorted(lags)
            if len(lags) + self.censored_delivery[delay] + self.missed != self.completed:
                raise ValueError("Closed-outage counts do not reconcile")
            counts["by_delay"][str(delay)] = {
                "detected": len(lags), "capture_without_delivery": self.censored_delivery[delay],
                "missed": self.missed, "arrival_at_or_after_recovery": self.after_recovery[delay],
                "detected_delay_ms": {
                    "p50": _percentile(sorted_lags, 0.5) if sorted_lags else None,
                    "p95": _percentile(sorted_lags, 0.95) if sorted_lags else None,
                },
            }
        return counts


def episode_timing(episode, delays):
    """Use actual capture in [down, recovery) and actual, possibly later, arrival."""
    stats = TimingCounts(delays)
    stats.episodes = 1
    snapshots = episode["snapshots"]
    times = [frame["time_ms"] for frame in snapshots]
    pending = {}
    for stamp, left, right, kind, _ in episode["events"]:
        pair = left, right
        if kind == "down":
            if pair in pending:
                raise ValueError("Two consecutive disconnections on one link")
            pending[pair] = stamp
        elif kind == "up" and pair in pending:
            down = pending.pop(pair)
            if stamp <= down:
                raise ValueError("Expected recovery strictly after disconnection")
            stats.completed += 1
            index = bisect_left(times, down)
            if index == len(times) or times[index] >= stamp:
                stats.missed += 1
                continue
            # The verified replay has ordered arrivals at every delay, with
            # undelivered trailing snapshots marked null. Thus the earliest
            # capture is also the first possible arrival for this outage.
            for delay, arrival in zip(delays, snapshots[index]["arrival_ms"]):
                if arrival is None:
                    stats.censored_delivery[delay] += 1
                else:
                    if arrival < times[index]:
                        raise ValueError("Delivery precedes capture")
                    stats.lags[delay].append(arrival - down)
                    if arrival >= stamp:
                        stats.after_recovery[delay] += 1
    stats.open = len(pending)
    return stats
