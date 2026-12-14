"""Streamlit viewer for optimizer results: Pareto picker, network map with a
time-window stepper, repair Gantt chart and repair table.

Run with:  streamlit run results_app.py
"""

from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src import result_view as rv

SAMPLE_RESULT = Path(__file__).resolve().parent / "sample_data" / "sample_result.json"

# Ordinal blue ramp (validated: monotone lightness, single hue): darker = worse condition.
CONDITION_COLORS = {
    "ZK1": "#84b9f3",
    "ZK2": "#519ced",
    "ZK3": "#2370cd",
    "ZK4": "#1757ac",
    "ZK5": "#0e3d7e",
}
# Status "critical": reserved for closures, always paired with a text label.
CLOSED_COLOR = "#dc3c3d"
CLOSED_LABEL = "⛔ Closed (under repair)"
# Categorical slots 1 and 2.
REPAIR_COLORS = {"Full (2 windows → ZK1)": "#257de0", "Light (1 window → ZK2)": "#f47230"}
STATION_COLOR = "#191919"
SECONDARY_INK = "#666666"
CURRENT_WINDOW_FILL = "rgba(25, 25, 25, 0.10)"

MAP_STYLES = {
    "OpenStreetMap (muted)": "carto-positron",
    "OpenStreetMap": "open-street-map",
    "Schematic (no tiles)": "white-bg",
}

st.set_page_config(page_title="BioX repair schedule", layout="wide")


@st.cache_data
def _load(raw: bytes | None, path: str) -> dict:
    if raw is not None:
        import io

        return rv.load_result(io.StringIO(raw.decode("utf-8")))
    return rv.load_result(path)


# --- Data source -----------------------------------------------------------
with st.sidebar:
    st.header("Result file")
    upload = st.file_uploader("Load a result JSON", type="json")
    st.caption("Without an upload the sample in `sample_data/sample_result.json` is shown.")
    map_style_label = st.selectbox("Map background", list(MAP_STYLES))

try:
    result = _load(upload.getvalue() if upload else None, str(SAMPLE_RESULT))
except (OSError, ValueError, KeyError) as error:
    st.error(f"Could not load result file: {error}")
    st.stop()

window_count = rv.window_count_of(result)
stations = {station["station_id"]: station for station in result["network"]["stations"]}
assets = result["network"]["assets"]

st.title(f"Repair schedule · {result['network']['name']}")
if note := result.get("meta", {}).get("note"):
    st.info(note, icon="🧪")

# --- Pareto front / solution picker ----------------------------------------
solutions_df = pd.DataFrame(
    [
        {
            "id": solution["id"],
            "Total cost": solution["objectives"]["total_cost"],
            "Condition score": solution["objectives"]["network_condition_score"],
            "Peak repairs / window": solution["objectives"]["peak_repairs_per_window"],
            "Repairs": len(solution["actions"]),
        }
        for solution in result["solutions"]
    ]
)

st.subheader("1 · Pick a solution from the Pareto front")
default_index = len(solutions_df) // 2
solution_id = st.selectbox(
    "Solution",
    solutions_df["id"].tolist(),
    index=default_index,
    format_func=lambda sid: (
        f"#{sid} · cost {rv.solution_by_id(result, sid)['objectives']['total_cost']:g} · "
        f"condition {rv.solution_by_id(result, sid)['objectives']['network_condition_score']:.3f} · "
        f"peak {rv.solution_by_id(result, sid)['objectives']['peak_repairs_per_window']}"
    ),
)
solution = rv.solution_by_id(result, solution_id)

pareto_col, table_col = st.columns([3, 2])
with pareto_col:
    pareto = go.Figure()
    pareto.add_trace(
        go.Scatter(
            x=solutions_df["Total cost"],
            y=solutions_df["Condition score"],
            mode="markers",
            marker={"size": 10, "color": "#257de0", "line": {"width": 2, "color": "#ffffff"}},
            customdata=solutions_df[["id", "Peak repairs / window", "Repairs"]],
            hovertemplate=(
                "Solution #%{customdata[0]}<br>Cost %{x:g}<br>Condition %{y:.3f}"
                "<br>Peak repairs/window %{customdata[1]}<br>Repairs %{customdata[2]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    selected = solutions_df.loc[solutions_df["id"] == solution_id]
    pareto.add_trace(
        go.Scatter(
            x=selected["Total cost"],
            y=selected["Condition score"],
            mode="markers+text",
            marker={"size": 18, "color": "rgba(0,0,0,0)", "line": {"width": 2, "color": STATION_COLOR}},
            text=[f"#{solution_id}"],
            textposition="top right",
            textfont={"color": STATION_COLOR},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    pareto.update_layout(
        height=320,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title="Total cost (lower is better)",
        yaxis_title="Network condition score (lower is better)",
        plot_bgcolor="#ffffff",
    )
    pareto.update_xaxes(gridcolor="#e7e7e7", zeroline=False)
    pareto.update_yaxes(gridcolor="#e7e7e7", zeroline=False)
    st.plotly_chart(pareto, width="stretch")
with table_col:
    st.dataframe(solutions_df, hide_index=True, width="stretch", height=320)

metric_cols = st.columns(4)
metric_cols[0].metric("Total cost", f"{solution['objectives']['total_cost']:g}")
metric_cols[1].metric("Final condition score", f"{solution['objectives']['network_condition_score']:.3f}")
metric_cols[2].metric("Peak repairs / window", solution["objectives"]["peak_repairs_per_window"])
metric_cols[3].metric("Repairs", len(solution["actions"]))

# --- Window stepper --------------------------------------------------------
st.subheader("2 · Step through the time windows")

if "window" not in st.session_state:
    st.session_state.window = 0


def _shift_window(delta: int) -> None:
    st.session_state.window = min(window_count - 1, max(0, st.session_state.window + delta))


def _jump_to_next_change(direction: int) -> None:
    boundaries = sorted(
        {action["start_window"] for action in solution["actions"]}
        | {action["start_window"] + action["duration_windows"] for action in solution["actions"]}
    )
    boundaries = [b for b in boundaries if b < window_count]
    current = st.session_state.window
    candidates = [b for b in boundaries if (b > current if direction > 0 else b < current)]
    if candidates:
        st.session_state.window = candidates[0] if direction > 0 else candidates[-1]


step_cols = st.columns([1, 1, 1, 1, 8])
step_cols[0].button("⏮", on_click=_jump_to_next_change, args=(-1,), help="Previous window where something starts or ends")
step_cols[1].button("◀", on_click=_shift_window, args=(-1,), help="Previous window")
step_cols[2].button("▶", on_click=_shift_window, args=(1,), help="Next window")
step_cols[3].button("⏭", on_click=_jump_to_next_change, args=(1,), help="Next window where something starts or ends")
with step_cols[4]:
    st.slider("Window", 0, window_count - 1, key="window", label_visibility="collapsed")

window = st.session_state.window
states = rv.asset_states_at(result, solution, window)
load = rv.repairs_per_window(result, solution)
closed_now = sum(state["closed"] for state in states.values())
st.markdown(f"**{rv.window_label(result, window)}** — {closed_now} connection(s) closed")


def _asset_geometry(asset: dict) -> list[list[float]]:
    if asset.get("geometry"):
        return asset["geometry"]
    return [
        [stations[asset["station_a"]]["lon"], stations[asset["station_a"]]["lat"]],
        [stations[asset["station_b"]]["lon"], stations[asset["station_b"]]["lat"]],
    ]


def _build_map(states: dict[str, dict]) -> go.Figure:
    figure = go.Figure()
    categories = [(condition, f"{condition}", CONDITION_COLORS[condition], 4) for condition in rv.CONDITIONS]
    categories.append(("closed", CLOSED_LABEL, CLOSED_COLOR, 7))

    for key, label, color, width in categories:
        lons, lats = [], []
        for asset in assets:
            state = states[asset["asset_id"]]
            category = "closed" if state["closed"] else state["condition"]
            if category != key:
                continue
            for lon, lat in _asset_geometry(asset):
                lons.append(lon)
                lats.append(lat)
            lons.append(None)
            lats.append(None)
        # Keep every category in the legend even when empty, so it does not jump between windows.
        figure.add_trace(
            go.Scattermap(
                lon=lons or [None],
                lat=lats or [None],
                mode="lines",
                line={"color": color, "width": width},
                name=label,
                hoverinfo="skip",
                legendgroup=key,
            )
        )

    # Midpoint markers carry the per-connection hover.
    mid_lon, mid_lat, mid_color, mid_text = [], [], [], []
    for asset in assets:
        geometry = _asset_geometry(asset)
        middle = geometry[len(geometry) // 2] if len(geometry) > 2 else [
            (geometry[0][0] + geometry[-1][0]) / 2,
            (geometry[0][1] + geometry[-1][1]) / 2,
        ]
        state = states[asset["asset_id"]]
        mid_lon.append(middle[0])
        mid_lat.append(middle[1])
        mid_color.append(CLOSED_COLOR if state["closed"] else CONDITION_COLORS[state["condition"]])
        mid_text.append(
            f"<b>{rv.connection_label(result, asset)}</b><br>{asset['asset_id']} · {asset['distance_m'] / 1000:.1f} km"
            f"<br>{'CLOSED – under repair' if state['closed'] else 'open'}"
            f"<br>Condition now: {state['condition']} (start: {asset['condition']})<br>Repair: {state['status']}"
        )
    figure.add_trace(
        go.Scattermap(
            lon=mid_lon,
            lat=mid_lat,
            mode="markers",
            marker={"size": 9, "color": mid_color},
            hovertext=mid_text,
            hoverinfo="text",
            showlegend=False,
        )
    )

    figure.add_trace(
        go.Scattermap(
            lon=[station["lon"] for station in stations.values()],
            lat=[station["lat"] for station in stations.values()],
            mode="markers+text",
            marker={"size": 8, "color": STATION_COLOR},
            text=[station["name"] for station in stations.values()],
            textposition="top right",
            textfont={"color": STATION_COLOR, "size": 11},
            hovertext=[f"{station['name']}<br>{station['station_id']}" for station in stations.values()],
            hoverinfo="text",
            name="Station",
        )
    )

    all_lons = [station["lon"] for station in stations.values()]
    all_lats = [station["lat"] for station in stations.values()]
    figure.update_layout(
        map={
            "style": MAP_STYLES[map_style_label],
            "center": {"lon": sum(all_lons) / len(all_lons), "lat": sum(all_lats) / len(all_lats)},
            "zoom": 10.8,
        },
        height=560,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"title": {"text": "Connection state"}, "bgcolor": "rgba(255,255,255,0.85)", "x": 0.01, "y": 0.99},
        # Keep zoom/pan when stepping between windows.
        uirevision="network-map",
    )
    return figure


st.plotly_chart(_build_map(states), width="stretch", key="network-map")

# --- Gantt + load ----------------------------------------------------------
st.subheader("3 · Repair schedule")
rows = rv.action_rows(result, solution, window)

if not rows:
    st.write("This solution schedules no repairs.")
else:
    rows_df = pd.DataFrame(rows)
    current_start = rv.window_start(result, window)
    current_end = rv.window_end(result, window)

    gantt = px.timeline(
        rows_df,
        x_start="start",
        x_end="end",
        y="connection",
        color="repair",
        color_discrete_map=REPAIR_COLORS,
        hover_data={"asset_id": True, "shifts": True, "condition_before": True, "condition_after": True, "cost": True},
    )
    # Gantt (top) and repair load (bottom) share one time axis so they line up.
    gantt_rows = len(rows_df)
    gantt_height = max(160, 30 * gantt_rows + 40)
    load_height = 120
    schedule_fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[gantt_height, load_height],
        subplot_titles=("", "Repairs in progress per window (disruption)"),
    )
    for trace in gantt.data:
        schedule_fig.add_trace(trace, row=1, col=1)
    schedule_fig.add_trace(
        go.Bar(
            x=[rv.window_start(result, w) + timedelta(hours=rv.WINDOW_HOURS / 2) for w in range(window_count)],
            y=load,
            width=rv.WINDOW_HOURS * 3600 * 1000 * 0.85,
            marker={"color": "#257de0"},
            customdata=[rv.window_label(result, w) for w in range(window_count)],
            hovertemplate="%{customdata}<br>%{y} repair(s)<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    schedule_fig.update_traces(marker_line_color="#ffffff", marker_line_width=2, row=1, col=1)
    for row in (1, 2):
        schedule_fig.add_vrect(
            x0=current_start, x1=current_end, fillcolor=CURRENT_WINDOW_FILL, line_width=0, layer="below", row=row, col=1
        )
    schedule_fig.update_xaxes(
        type="date",
        range=[rv.window_start(result, 0), rv.window_end(result, window_count - 1)],
        gridcolor="#e7e7e7",
    )
    schedule_fig.update_yaxes(autorange="reversed", title=None, row=1, col=1)
    schedule_fig.update_yaxes(dtick=1, gridcolor="#e7e7e7", rangemode="tozero", row=2, col=1)
    schedule_fig.update_annotations(font={"size": 13, "color": SECONDARY_INK}, xanchor="left", x=0)
    schedule_fig.update_layout(
        height=gantt_height + load_height + 110,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={"title": None, "orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0},
        plot_bgcolor="#ffffff",
        barmode="overlay",
    )
    st.plotly_chart(schedule_fig, width="stretch")

    table_df = rows_df.rename(
        columns={
            "connection": "Connection",
            "asset_id": "Asset",
            "repair": "Repair",
            "shifts": "Shifts",
            "start": "Start",
            "end": "End",
            "condition_before": "Before",
            "condition_after": "After",
            "cost": "Cost",
            "status": "Status at window",
        }
    )[["Status at window", "Connection", "Asset", "Repair", "Shifts", "Start", "End", "Before", "After", "Cost"]]

    def _highlight(row: pd.Series) -> list[str]:
        style = "background-color: rgba(220, 60, 61, 0.12)" if row["Status at window"] == rv.STATUS_IN_PROGRESS else ""
        return [style] * len(row)

    st.dataframe(
        table_df.style.apply(_highlight, axis=1),
        hide_index=True,
        width="stretch",
        column_config={
            "Start": st.column_config.DatetimeColumn(format="ddd DD MMM HH:mm"),
            "End": st.column_config.DatetimeColumn(format="ddd DD MMM HH:mm"),
            "Cost": st.column_config.NumberColumn(format="%.1f"),
        },
    )

st.caption("Map data © OpenStreetMap contributors · © CARTO")
