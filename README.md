# bio-meets-x

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Results viewer

`results_app.py` is a Streamlit app that reads an optimizer result file (JSON) and shows
the Pareto front, a network map you can step through window by window (open/closed
connections and condition ZK1–ZK5) and the repair schedule as a Gantt chart and a table.

```bash
streamlit run results_app.py           # opens http://localhost:8501
```

Most elements are clickable and drive each other:

| Click on | Effect |
|---|---|
| Pareto point | selects that solution |
| Gantt bar or table row | jumps to the repair's start window and focuses the connection |
| Bar in the load chart / point in the condition chart | jumps to that window |
| Connection on the map | focuses it (highlighted on the map, in the Gantt and in the table) |

▶ Play steps through the windows automatically; ⏮ / ⏭ jump to the previous / next window
in which a repair starts or a connection reopens. The theme lives in `.streamlit/config.toml`.

### Optimizer results

Every `result*.json` below `output_data/` or `src/output_data/` shows up in the app's sidebar.

The optimizer is run through one module per example area; all share `src/example_network.run_example`:

| Module | Area | Population / generations |
|---|---|---|
| `src/version1_small.py` | Brugg/Baden bounding box | 20 / 10 |
| `src/version1_medium.py` | Greater Zurich (8.10, 47.25, 8.80, 47.65) | 100 / 60 |
| `src/version1_ch.py` | all of Switzerland, no bounding box | 100 / 60 |

```bash
python src/version1_small.py                 # --graph-only, --rebuild-graph, --generations, ... see --help
```

The station graph is built from OSM once and cached as CSV plus a PNG in `src/output_data/graphs/`
(`<label>_stations.csv`, `<label>_connections.csv`, `<label>_graph.png`). A run writes
`nsga2_history_<label>.json`, `pareto_front_<label>.csv`, the hypervolume curve and the network it
used (`stations_<label>.csv`, `connections_<label>.csv`) to `src/output_data/nsga2/`, where `<label>`
is `v1_small`, `v1_medium` or `v1_ch`. The history keeps, per generation, the 10 Pareto members with the
largest crowding distance and the whole final front. To turn a run into a result file:

```bash
python -m src.nsga2_import --run-dir src/output_data/nsga2 --version v1_small   # -> result_v1_small.json
```

The converter recomputes the initial conditions from the run's seed and condition weights and
checks every solution against the stored fitness, so it fails rather than showing a mismatched
picture. The run's condition weights are carried into the result file, so the viewer's condition
chart uses the same scores as the optimizer.

Without an upload the app shows the sample. Another result file can be loaded from the sidebar.
The file format (schema v2) is described and validated in `src/result_view.py`; `sample_data/sample_result.json`
is a complete example (static; its generator was removed with the old scheduling model). The sample is synthetic (approximate coordinates, random-search
solutions standing in for NSGA-II).
