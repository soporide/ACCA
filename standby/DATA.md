# Sample data

Each window belongs to one graph in one AV group and one split. Four windows share each graph. Each window has 25 observations at 50 ms intervals, ten fields per active sensor, and two reservation opportunities. The graph identifier is local to its AV group and split.

| Split | Graphs | Windows | Active sensors per window | Early pause | Late pause | No pause |
|---|---:|---:|---:|---:|---:|---:|
| Training | 192 | 768 | 16–34 | 321 | 332 | 115 |
| Validation | 64 | 256 | 16–33 | 117 | 106 | 33 |
| Test | 128 | 512 | 16–34 | 218 | 206 | 88 |

## Data files

| File or field | Description |
|---|---|
| `data/windows.csv` | Index of every window with its split, AV group, graph, replica, active sensor count, opportunity times and outcome. Times and durations are in milliseconds. |
| `data/{split}.npz` | Window observations. The first array dimension follows the window index within the split. |
| `field_delta` | Node readings in thousandths of an input unit. Cumulative summation over time recovers the ten fields for each of 34 node slots. Fields 0–1 give normalized horizontal and vertical position, 2–3 are local wind components, and 4–9 are unitless environmental readings. |
| `edge_flip` | Packed undirected links, ordered by upper-triangular node pairs. Decode with `src/sample.py`. |
| `rssi_quarter_dbm` | Per-link received signal strength in quarter-dBm units. Read values only for present links. |
| `av`, `graph`, `replica`, `active_n`, `slots` | AV index, graph ID, within-graph window ID, active sensor count and two opportunity indices. Multiply an opportunity index by 50 for milliseconds. |
| `data/{split}_service.npz` | Outcome variables. `pause_slot` is 0 for early, 1 for late and −1 for uninterrupted service. `duration_ms` gives the pause length. `lag_ms` gives start offsets at each opportunity. `regional_slot` identifies the regional event. |

## Result measures

A timing rule sees observations up to and including the first opportunity. It uses one 250 ms standby reservation at the early or late opportunity, with a 10 ms activation delay. Mean uncovered time averages pause milliseconds outside the reservation over every test window. Timing hits count correct appointments among windows with a pause. Positive savings mean the full ACCA embedding reader has less uncovered time than the comparator. The 95% intervals use paired comparisons at the graph level within each AV group.

The full and self-only embedding readers use the frozen 32-dimensional node encoder. The refit results use training windows to fit timing models and validation windows to choose cutoffs. Transfer results use the supplied prior model parameters. The reported outcomes concern standby timing on these Sample data.
