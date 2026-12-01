# ACCA experiments

[Open the results report in your browser](https://soporide.github.io/ACCA/). Choose **Save report offline** at the top of the report to keep the tables, charts, animated GIFs and downloadable results in a single HTML file. You can also open [result.html](result.html) directly after saving it to your computer.

The analysis reads the bundled **Sample data**. Results describe performance on the included samples.

## Run

With Python 3.11, from this directory:

```sh
python -m pip install -r requirements.txt
python run.py
```

The complete run evaluates both link-loss profiles, fits and evaluates the timing comparisons, checks reference results and rebuilds the report. After installing the dependencies, the run works offline. All paths are relative to this folder.

| Command | Output |
|---|---|
| `python run.py --check-inputs` | Verify the checksums of the Sample data, model inputs and reference files. |
| `python link_loss/run.py --profile smoke` | Small link-loss comparison with a results table, predictions, graph and animation. |
| `python link_loss/run.py --profile pilot` | Full link-loss comparison, replayed with the supplied model weights. Add `--refit` to repeat training. |
| `python comparisons/run.py` | Recorded connectivity, paired availability, matched link loss and the earlier timing comparisons. |
| `python standby/run.py` | Fit and evaluate the AV0–AV3 standby timing readers. |
| `python report.py` | Rebuild the single-file English report from the packaged results and media. |

## Sample data

| Directory | Contents | Coverage |
|---|---|---|
| [Recorded intervals](comparisons/recorded/data/) | AV-indexed compressed CSV files. Each row includes the episode, timestamps in seconds, current and next node and link observations, and the recorded action. | AV0–AV3, 80 episodes, 4,800 intervals |
| [Link-loss forecast](link_loss/README.md) | Episode observations, RSSI in dBm, link events and episode assignments. The delay is measured in observation steps. | Pilot 80 episodes, 4,800 scored intervals. Smoke 20 episodes, 160 scored intervals. |
| [Standby timing](standby/DATA.md) | Window-level node observations, links, received signal strength, timing opportunities and outcomes. Times are in ms. | AV0–AV3, 384 graphs, 1,536 windows, 38,400 scans |
| [Timing schedules](comparisons/timing/data/) | Per-condition features, clocks and timing outcomes. | AV0–AV3, 320 windows, three views per window |
| [Paired neighborhoods](comparisons/neighbors/data/) and [node embeddings](comparisons/embeddings/data/) | Matched observations, link-change counts and per-node features. | AV0–AV3, 320 pairs, 96 held-out pairs |
| [Service availability](comparisons/availability/data/) | Per-tick service link counts and equal-budget comparisons. | AV0–AV3, 320 episodes, 19,200 scored endpoints |
| [Matched link intervals](comparisons/matched/data/) | Per-tick physical and service link counts and same-time case/peer indices. | AV1 and AV3, 320 episodes, 96,000 intervals |

## Reading the results

Link-loss MAE and improvements are in percentage points. Timing errors are milliseconds of a service pause left uncovered. Both comparisons use lower values for better performance. The report identifies the reference model and the unit used for each confidence interval. Recorded actions and offline predictions are separate quantities.

Per-window choices, predictions and numeric tables are available in the individual studies' `results/` directories. Supplementary tables and historical illustrations are included as saved results and labeled in the report.
