"""Recompute comparisons from the packaged Sample data."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], check=True)


def main():
    run("describe.py")
    timing = ROOT / "timing" / "results"
    timing.mkdir(exist_ok=True)
    for action in ("fit", "score"):
        run("timing/analysis/score_timing.py", action, timing)
    run("timing/analysis/sensitivity.py", timing)
    neighbors = ROOT / "neighbors"
    run("neighbors/analysis/score_standby.py", neighbors / "data", neighbors / "results")
    run("embeddings/analysis/fit_embeddings.py", "--previous", neighbors,
        "--embeddings", ROOT / "embeddings/data/embeddings.npz", "--out", ROOT / "embeddings/results")
    with (ROOT / "reference.json").open() as file:
        reference = json.load(file)
    for name, sections in reference.items():
        if name.endswith(".csv"):
            with (ROOT / name).open(newline="") as file:
                rows = list(csv.DictReader(file))
            if len(rows) != len(sections):
                raise ValueError(f"Row count differs for {name}")
            for row, expected in zip(rows, sections):
                for field, value in expected.items():
                    if row[field] != str(value):
                        raise ValueError(f"Result differs for {name}, {field}")
            continue
        with (ROOT / name).open() as file:
            results = json.load(file)
        for section, expected in sections.items():
            if results[section] != expected:
                raise ValueError(f"Results differ from the reference for {name}, {section}")
    print("Verified all six comparison tables against their references.")


if __name__ == "__main__":
    main()
