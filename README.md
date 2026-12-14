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
python generate_sample_result.py      # writes sample_data/sample_result.json
streamlit run results_app.py           # opens http://localhost:8501
```

Without an upload the app shows the sample. Another result file can be loaded from the sidebar.
The file format is described and validated in `src/result_view.py`; `sample_data/sample_result.json`
is a complete example. The sample is synthetic (approximate coordinates, random-search
solutions standing in for NSGA-II).
