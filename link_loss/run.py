"""Evaluate link-loss predictors on the packaged Sample data."""
import argparse
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

import torch

from animate_network import write_network_gif
from models import MODEL_NAMES, make_model
from performance_data import PerformanceData, ROLES
from performance_stats import analyze_predictions, tables_csv
from performance_train import fit_one
from plot_errors import write_error_plot


ROOT = Path(__file__).resolve().parent
HEADER = ("protocol", "fold", "seed", "episode_id", "condition", "start_index",
          "delay_steps", "target", *MODEL_NAMES)


@torch.inference_mode()
def predict(model, test):
    model.eval()
    batches = [model(test.inputs.select(slice(i, i + 128))) for i in range(0, len(test.keys), 128)]
    values = torch.cat(batches)
    if values.shape != test.targets.shape or not torch.all((values >= 0) & (values <= 1)):
        raise ValueError("Invalid held-out predictions")
    return values.tolist()


def write_predictions(corpus, weights, settings, stage, refit):
    fits = []
    with gzip.open(stage / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for split in corpus.splits:
            roles, _, fallback = corpus.role_data(split, ROLES if refit else ("test",))
            test = roles["test"]
            for seed in settings["seeds"]:
                protocol, fold = split["protocol"], split["fold"]
                states = {}
                if not refit:
                    payload = weights.read(f"weights/{protocol}-{fold}-{seed}.pt")
                    states = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                diagnostics, forecasts = {}, {}
                for name in MODEL_NAMES:
                    if refit:
                        model, diagnostics[name] = fit_one(name, roles["train"], roles["validation"],
                                                           seed, fallback, settings["hidden_dim"])
                    else:
                        model = make_model(name, settings["hidden_dim"])
                        if name != "persistence":
                            model.load_state_dict(states[name])
                    forecasts[name] = predict(model, test)
                if refit:
                    fits.append({"protocol": protocol, "fold": fold, "seed": seed,
                                 "held_out_condition": split["held_out_condition"], "models": diagnostics})
                for i, (episode, anchor, delay) in enumerate(test.keys):
                    writer.writerow([protocol, fold, seed, episode, corpus.conditions[episode],
                                     anchor, delay, test.targets[i].item(),
                                     *(forecasts[name][i] for name in MODEL_NAMES)])
    return fits if refit else json.loads(weights.read("fits.json"))


def check_metrics(rows, reference):
    """Compare every metric and interval boundary to its released reference."""
    keys = ("protocol", "condition", "delay_steps", "model")
    expected = {tuple(row[k] for k in keys): row for row in reference}
    for row in rows:
        prior = expected.pop(tuple(str(row[k]) for k in keys))
        for field, value in row.items():
            if field not in keys and not math.isclose(value, float(prior[field]), abs_tol=2e-5, rel_tol=0):
                raise ValueError(f"Reference result differs at {row['protocol']}/{row['model']}/{field}")
    if expected:
        raise ValueError("Reference contains additional cells")


def write_markdown(rows, destination, profile):
    lines = [f"# Link-loss results ({profile})", "", "Sample data. Errors and gains are in percentage points. "
             "Brackets give paired 95% intervals from 10,000 episode bootstrap draws within condition. "
             "Each condition has equal weight in the overall estimate. Positive gain means lower MAE.", ""]
    labels = {"mae": "MAE", "improvement": "Gain vs. summary", "gain_vs_persistence": "Gain vs. persistence",
              "gain_vs_ablation": "Gain vs. GCN without neighbors", "delay_change": "Change from delay 0"}
    for protocol, title in (("cv", "Five-fold episode evaluation"), ("held_out", "Held-out condition")):
        lines.extend([f"## {title}", "",
                      "| Condition | Delay | Model | " + " | ".join(labels.values()) + " |",
                      "| --- | ---: | --- |" + " ---: |" * len(labels)])
        for row in rows:
            if row["protocol"] == protocol:
                values = [f"{row[k+'_pp']:.3f} [{row[k+'_lo_pp']:.3f}, {row[k+'_hi_pp']:.3f}]"
                          for k in labels]
                lines.append(f"| {row['condition']} | {row['delay_steps']} | {row['model']} | "
                             + " | ".join(values) + " |")
        lines.append("")
    destination.write_text("\n".join(lines), encoding="utf-8")


def save_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(profile, destination, refit=False):
    torch.set_num_threads(1)
    sample = ROOT / "data" / f"{profile}.zip"
    corpus = PerformanceData(sample)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp, zipfile.ZipFile(ROOT / "weights" / f"{profile}.zip") as weights:
        stage = Path(temp)
        os.environ.setdefault("MPLCONFIGDIR", str(stage / "mpl"))
        settings = json.loads(weights.read("settings.json"))
        fits = write_predictions(corpus, weights, settings, stage, refit)
        with gzip.open(stage / "predictions.csv.gz", "rt", newline="") as stream:
            rows = analyze_predictions(csv.DictReader(stream), bootstrap_seed=settings["bootstrap_seed"],
                                       replicates=settings["bootstrap_replicates"])
        check_metrics(rows, csv.DictReader(io.StringIO(weights.read("metrics.csv").decode())))
        (stage / "metrics.csv").write_bytes(tables_csv(rows).encode())
        write_markdown(rows, stage / "metrics.md", profile)
        save_json(stage / "observation_timing.json", corpus.timing)
        save_json(stage / "fits.json", fits)
        write_error_plot(stage / "metrics.csv", stage / "delay-mae.png")
        example = write_network_gif(sample, stage, stage / "network.gif", settings["seeds"][0])
        save_json(stage / "network.json", example)
        with gzip.open(stage / "predictions.csv.gz", "rt", newline="") as stream:
            count = sum(1 for _ in csv.DictReader(stream))
        expected = sum(r["intervals"] for r in rows if r["model"] == "gcn" and r["condition"] == "overall")
        if count != expected * len(settings["seeds"]):
            raise ValueError("Prediction row count differs from the evaluation table")
        save_json(stage / "verification.json", {"profile": profile, "data": "Sample data",
                  "episodes": len(corpus.conditions), "predictions": count, "metric_rows": len(rows),
                  "reference_metric_fields_per_row": 15, "max_allowed_error_pp": 0.00002,
                  "training_seeds": settings["seeds"], "refitted": refit})
        for path in sorted(stage.iterdir()):
            if path.is_file():
                path.replace(destination / path.name)
    print(f"{profile}: verified {len(rows)} metric rows and {count:,} predictions. Results in {destination}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", choices=("smoke", "pilot"), default="pilot")
    cli.add_argument("--out", type=Path, help="Directory for this profile's results")
    cli.add_argument("--refit", action="store_true", help="Refit all learned models on the stored partitions")
    args = cli.parse_args()
    evaluate(args.profile, args.out or ROOT / "results" / args.profile, args.refit)
