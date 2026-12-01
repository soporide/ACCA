# Link-loss forecast

The four predictors estimate the fraction of starting links absent at the next observation. Each forecast uses the graph available at delay 0, 1 or 2 at the decision time. Times are in milliseconds and signal strengths in dBm.

## Sample data

| Profile | Episodes | Conditions | Sensors per episode | Scored intervals | Observation-delay views |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smoke | 20 | 4 | 24 | 160 | 480 |
| Pilot | 80 | 4 | 24 | 4,800 | 14,400 |

Each ZIP in `data/` contains episode records, timestamps, active-node IDs, undirected links, RSSI, event records and episode assignments. Its manifest lists the profile and observation counts. Five-fold episode evaluation and four held-out-condition evaluations use complete episodes. Within each profile all four predictors share the same target intervals.

## Run

From the release root, run either command.

```sh
python link_loss/run.py --profile smoke
python link_loss/run.py --profile pilot
```

The default run loads each validation-selected checkpoint, computes fresh predictions, checks the resulting estimates and interval boundaries against the reference table, and renders the figures. Add `--refit` to retrain the learned models from the packaged data. Use `--out DIRECTORY` to choose the results location.

Each profile's directory under `link_loss/results/` contains the prediction table (`predictions.csv.gz`), performance tables (`metrics.csv` and `metrics.md`), training diagnostics, event timing, delay graph and connectivity replay. Gains use the named reference model's MAE minus the evaluated model's MAE. The 95% intervals resample complete episodes within each condition. MAE and gains are in percentage points. The held-out connectivity replay uses one episode and a delay-zero forecast from training seed 7.
