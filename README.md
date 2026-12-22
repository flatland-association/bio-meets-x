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

Every `result*.json` below `output_data/` shows up in the app's sidebar. `src/first_attempt.py`
writes a run as `nsga2_history_<v>.json` plus the network it used (`stations_<v>.csv`,
`connections_<v>.csv`), where `<v>` is derived from the bounding box. To turn it into a result file:

```bash
python -m src.nsga2_import                  # the only run in output_data/nsga2/ -> result_<v>.json
python -m src.nsga2_import --version 123    # pick one run if the folder holds several
```

The converter recomputes the initial conditions from the run's seed and condition weights and
checks every solution against the stored fitness, so it fails rather than showing a mismatched
picture. The run's condition weights are carried into the result file, so the viewer's condition
chart uses the same scores as the optimizer.

Without an upload the app shows the sample. Another result file can be loaded from the sidebar.
The file format (schema v2) is described and validated in `src/result_view.py`; `sample_data/sample_result.json`
is a complete example (static; its generator was removed with the old scheduling model). The sample is synthetic (approximate coordinates, random-search
solutions standing in for NSGA-II).
