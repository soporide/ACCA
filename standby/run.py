"""Read Sample data, fit timing rules, and verify results on the fixed test split."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def check_outputs(folder, reference):
    metrics = json.loads((folder / "metrics.json").read_text())
    selected = {k: metrics[k] for k in ("cells", "null_means_ms", "example", "test")}
    if fingerprint(selected) != reference["metrics"]:
        raise ValueError("Reported estimates or intervals differ from the reference.")
    with (folder / "choices.csv").open(newline="") as stream:
        choices = [
            [value for key, value in row.items() if key not in ("score", "cutoff")]
            for row in csv.DictReader(stream)
        ]
    if fingerprint(choices) != reference["decisions"]:
        raise ValueError("Individual decisions differ from the reference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=HERE / "results", help="Result directory"
    )
    args = parser.parse_args()
    destination = args.out.resolve()
    inputs = json.loads((HERE / "reference.json").read_text())
    for name, expected in inputs["inputs"].items():
        with (HERE / name).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Input checksum mismatch for {name}.")

    from audit import audit
    from evaluate_standby import fit_phase, score_phase, write_json
    from observe import extract

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="standby-") as work:
        scratch = Path(work)
        os.environ.setdefault("MPLCONFIGDIR", str(scratch / "matplotlib"))
        from plot_results import render

        staging = scratch / "results"
        weights = HERE / "models" / "encoder_node_path.npz"
        for split in ("train", "validation"):
            extract(
                HERE / "data" / (split + ".npz"),
                weights,
                scratch / (split + "_features.npz"),
            )
        fit_phase(HERE, scratch, staging)
        extract(HERE / "data/test.npz", weights, scratch / "test_features.npz")
        score_phase(HERE, scratch, staging)
        summary = audit(HERE, scratch, staging)
        write_json(staging / "audit.json", summary)
        check_outputs(staging, inputs)
        render(staging, staging / "figures")
        for path in staging.rglob("*"):
            if path.is_file():
                target = destination / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False
                ) as handle:
                    staged_file = Path(handle.name)
                try:
                    shutil.copyfile(path, staged_file)
                    staged_file.chmod(0o644)
                    staged_file.replace(target)
                finally:
                    staged_file.unlink(missing_ok=True)
    print(
        f'Verified {summary["decisions"]:,} decisions and {summary["paired_intervals"]} paired intervals.'
    )
    print(f"Results saved to {destination}")


if __name__ == "__main__":
    main()
