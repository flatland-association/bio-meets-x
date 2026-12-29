"""Streamlit viewer for optimizer results.

Pick a Pareto solution, then step (or play) through the time windows: the map
shows which connections are closed and the condition of the others, the
timeline shows the repair schedule and the repair load. Most elements are
clickable and drive each other:

- Pareto point            -> select that solution
- Gantt bar / table row    -> jump to the repair's start window, focus the connection
- Load bar / condition dot -> jump to that window
- Connection on the map    -> focus it (highlighted on map, Gantt and table)

Run with:  streamlit run results_app.py
"""

import io
import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

from src import result_view as rv

ROOT = Path(__file__).resolve().parent
SAMPLE_RESULT = ROOT / "sample_data" / "sample_result.json"
# Optimizer runs: every result*.json below these folders is offered in the sidebar. The version1_* runs write to
# src/output_data/ (example_network.OUTPUT_ROOT); output_data/ holds older runs.
RESULTS_DIRS = [ROOT / "output_data", ROOT / "src" / "output_data"]
PLAY_INTERVAL_SECONDS = 1.0

# --- Visual system -----------------------------------------------------------
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
PRIMARY = "#257de0"
# Ordinal blue ramp (validated: monotone lightness, single hue): darker = worse condition.
CONDITION_COLORS = {"ZK1": "#84b9f3", "ZK2": "#519ced", "ZK3": "#2370cd", "ZK4": "#1757ac", "ZK5": "#0e3d7e"}
# Status "critical": reserved for closures, always paired with a label.
CLOSED_COLOR = "#dc3c3d"
CLOSED_LABEL = "Closed (under repair)"
# Categorical slots 1-4 in fixed order, by how many condition steps a repair gains.
STEP_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
NOW_FILL = "rgba(37, 125, 224, 0.13)"
FOCUS_FILL = "rgba(25, 25, 25, 0.06)"
FOCUS_HALO = "rgba(25, 25, 25, 0.28)"
FONT_FAMILY = '"Source Sans Pro", "Source Sans 3", "Source Sans", sans-serif'

MAP_STYLES = {
    "OpenStreetMap (muted)": "carto-positron",
    "OpenStreetMap": "open-street-map",
    "Schematic (no tiles)": "white-bg",
}

_axis = {"gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "tickfont": {"color": INK_SECONDARY}, "title": {"font": {"color": INK_SECONDARY}}}
pio.templates["biox"] = go.layout.Template(
    layout={
        "font": {"family": FONT_FAMILY, "size": 12, "color": INK},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "xaxis": _axis,
        "yaxis": _axis,
        "hoverlabel": {"bgcolor": "#ffffff", "bordercolor": AXIS, "font": {"family": FONT_FAMILY, "color": INK, "size": 12}},
        "legend": {"font": {"color": INK_SECONDARY}},
        "margin": {"l": 8, "r": 8, "t": 8, "b": 8},
    }
)
pio.templates.default = "plotly_white+biox"

st.set_page_config(page_title="BioX repair schedule", page_icon="🛤️", layout="wide")
st.markdown(
    f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1500px; }}
h1 {{ font-size: 1.9rem !important; margin-bottom: 0 !important; }}
h3 {{ font-size: 1.1rem !important; }}
[data-testid="stMetricValue"] {{ font-size: 1.55rem; }}
[data-testid="stMetricLabel"] p {{ color: {INK_SECONDARY}; }}
.biox-sub {{ color: {INK_SECONDARY}; margin-bottom: 0.8rem; }}
.biox-badge {{ display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.78rem;
    background: #fff4e5; color: #8a4b00; border: 1px solid #f6d8ad; margin-left: 8px; vertical-align: middle; }}
.biox-window {{ font-size: 1.05rem; font-weight: 600; }}
.biox-muted {{ color: {INK_SECONDARY}; font-size: 0.9rem; }}
.biox-chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px; margin: 0 6px 6px 0;
    border-radius: 999px; border: 1px solid #e3e6ea; background: #fff; font-size: 0.88rem; }}
.biox-dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
.biox-legend {{ display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 0.85rem; color: {INK_SECONDARY}; margin-top: 4px; }}
.biox-swatch {{ display: inline-block; width: 18px; height: 5px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
</style>
""",
    unsafe_allow_html=True,
)


# --- Data --------------------------------------------------------------------
@st.cache_data
def _load(raw: bytes | None, path: str, modified: float) -> dict:
    # ``modified`` only keys the cache, so a re-converted file is picked up.
    if raw is not None:
        return rv.load_result(io.StringIO(raw.decode("utf-8")))
    return rv.load_result(path)


def _result_files() -> dict[str, Path]:
    files = {str(path.relative_to(ROOT)): path for folder in RESULTS_DIRS for path in sorted(folder.glob("**/result*.json"))}
    files[f"{SAMPLE_RESULT.relative_to(ROOT)} (synthetic sample)"] = SAMPLE_RESULT
    return files


with st.sidebar:
    st.header("Result")
    result_files = _result_files()
    chosen_file = st.selectbox("Result file", list(result_files), help="Every result*.json below " + " and ".join(f"{folder.relative_to(ROOT)}/" for folder in RESULTS_DIRS))
    upload = st.file_uploader("…or upload a result JSON", type="json")
    map_style_label = st.selectbox("Map background", list(MAP_STYLES))

try:
    result_path = result_files[chosen_file]
    result = _load(upload.getvalue() if upload else None, str(result_path), result_path.stat().st_mtime)
except (OSError, ValueError, KeyError) as error:
    st.error(f"Could not load result file: {error}")
    st.stop()

window_count = rv.window_count_of(result)
stations = {station["station_id"]: station for station in result["network"]["stations"]}
assets = result["network"]["assets"]
assets_by_id = {asset["asset_id"]: asset for asset in assets}
solution_ids = [solution["id"] for solution in result["solutions"]]

# --- Session state & callbacks -------------------------------------------------
state = st.session_state
state.setdefault("solution_id", solution_ids[len(solution_ids) // 2])
if state.solution_id not in solution_ids:
    state.solution_id = solution_ids[len(solution_ids) // 2]
state.setdefault("window", 0)
state.setdefault("playing", False)
state.setdefault("focus_asset", None)
if state.focus_asset not in assets_by_id:
    state.focus_asset = None


def _first_custom(key: str) -> list | None:
    """customdata of the first clicked point that carries any (decoration traces carry none)."""
    event = state.get(key)
    points = event["selection"]["points"] if event else []
    return next((point["customdata"] for point in points if point.get("customdata")), None)


def _set_window(window: int) -> None:
    state.window = min(window_count - 1, max(0, int(window)))
    state.playing = False


def on_pareto_select() -> None:
    if custom := _first_custom("pareto_chart"):
        state.solution_id = int(custom[0])


def on_timeline_select() -> None:
    if custom := _first_custom("timeline_chart"):
        kind, window, asset_id = custom[:3]
        _set_window(window)
        if kind == "action":
            state.focus_asset = asset_id


def on_condition_select() -> None:
    if custom := _first_custom("condition_chart"):
        _set_window(custom[0])


def on_map_select() -> None:
    if custom := _first_custom("network_map"):
        state.focus_asset = custom[0]


def on_table_select() -> None:
    event = state.get("repair_table")
    rows = event["selection"]["rows"] if event else []
    if rows:
        asset_id, start_window = state["_table_index"][rows[0]]
        state.focus_asset = asset_id
        _set_window(start_window)


def shift_window(delta: int) -> None:
    _set_window(state.window + delta)


def jump_to_change(direction: int) -> None:
    solution = rv.solution_by_id(result, state.solution_id)
    changes = rv.change_windows(result, solution)
    if direction > 0:
        targets = [window for window in changes if window > state.window]
    else:
        targets = [window for window in changes if window < state.window]
    if targets:
        _set_window(targets[0] if direction > 0 else targets[-1])


def stop_playing() -> None:
    state.playing = False


def focus(asset_id: str | None) -> None:
    state.focus_asset = asset_id


# --- Header --------------------------------------------------------------------
meta = result.get("meta", {})
badge = '<span class="biox-badge">sample data</span>' if meta.get("source") == "sample" else ""
st.markdown(f"# Repair schedule{badge}", unsafe_allow_html=True)
start = rv.window_start(result, 0)
end = rv.window_end(result, window_count - 1)
st.markdown(
    f'<div class="biox-sub">{result["network"]["name"]} · {len(assets)} connections · '
    f'{start:%d %b %Y} – {end:%d %b %Y} · {window_count} windows (day / night)</div>',
    unsafe_allow_html=True,
)
if meta.get("note"):
    with st.expander("About this data"):
        st.write(meta["note"])

# --- Solution picker -------------------------------------------------------------
solution = rv.solution_by_id(result, state.solution_id)
objective_keys = list(result["solutions"][0]["objectives"])
x_key = "total_cost" if "total_cost" in objective_keys else objective_keys[0]
y_key = "network_condition_score" if "network_condition_score" in objective_keys else objective_keys[min(1, len(objective_keys) - 1)]
baseline_score = rv.condition_score_timeline(result, {"actions": []})[0]

with st.container(border=True):
    pareto_col, kpi_col = st.columns([5, 4], gap="large")
    with pareto_col:
        st.markdown("### Pareto front")
        st.markdown('<div class="biox-muted">Click a point to choose a solution. Lower is better on both axes.</div>', unsafe_allow_html=True)
        objectives = pd.DataFrame(
            [
                {"id": item["id"], **item["objectives"], "repairs": len(item["actions"]),
                 "equivalent": item.get("equivalent_schedules", 1)}
                for item in result["solutions"]
            ]
        )
        hover_lines = [f"{rv.objective_label(result, key)} %{{customdata[{3 + index}]:.4g}}" for index, key in enumerate(objective_keys)]
        hover_lines.append("Repairs %{customdata[1]}")
        if (objectives["equivalent"] > 1).any():
            hover_lines.append("Equivalent schedules %{customdata[2]}")
        pareto = go.Figure(
            go.Scatter(
                x=objectives[x_key],
                y=objectives[y_key],
                mode="markers",
                marker={"size": 12, "color": PRIMARY, "line": {"width": 2, "color": "#ffffff"}},
                customdata=objectives[["id", "repairs", "equivalent", *objective_keys]].values.tolist(),
                hovertemplate="<b>Solution #%{customdata[0]}</b><br>" + "<br>".join(hover_lines) + "<extra></extra>",
                selected={"marker": {"opacity": 1}},
                unselected={"marker": {"opacity": 1}},
            )
        )
        chosen = objectives[objectives["id"] == solution["id"]]
        pareto.add_trace(
            go.Scatter(
                x=chosen[x_key],
                y=chosen[y_key],
                mode="markers+text",
                marker={"size": 22, "color": "rgba(0,0,0,0)", "line": {"width": 2.5, "color": INK}},
                text=[f"#{solution['id']}"],
                textposition="top right",
                hoverinfo="skip",
            )
        )
        pareto.update_layout(
            height=250, showlegend=False,
            xaxis_title=rv.objective_label(result, x_key), yaxis_title=rv.objective_label(result, y_key),
        )
        st.plotly_chart(
            pareto, key="pareto_chart", on_select=on_pareto_select, selection_mode="points",
            theme=None, width="stretch", config={"displayModeBar": False},
        )
    with kpi_col:
        st.selectbox(
            "Solution",
            solution_ids,
            key="solution_id",
            format_func=lambda sid: f"#{sid} · " + " · ".join(
                f"{rv.objective_label(result, key).lower()} {rv.solution_by_id(result, sid)['objectives'][key]:.4g}"
                for key in (x_key, y_key)
            ),
        )
        tiles = [(rv.objective_label(result, key), solution["objectives"][key], key) for key in objective_keys]
        tiles.append(("Repairs", len(solution["actions"]), None))
        for start_index in range(0, len(tiles), 2):
            for column, (label, value, key) in zip(st.columns(2), tiles[start_index:start_index + 2]):
                delta = None
                if key == "network_condition_score":
                    delta = f"{value - baseline_score:+.3f} vs today"
                column.metric(label, f"{value:.4g}", delta=delta, delta_color="inverse", border=True)


# --- Window-dependent views (fragment, so playing only reruns this part) --------------
def _asset_geometry(asset: dict) -> list[list[float]]:
    if asset.get("geometry"):
        return asset["geometry"]
    a, b = stations[asset["station_a"]], stations[asset["station_b"]]
    return [[a["lon"], a["lat"]], [b["lon"], b["lat"]]]


def _midpoint(geometry: list[list[float]]) -> list[float]:
    if len(geometry) > 2:
        return geometry[len(geometry) // 2]
    return [(geometry[0][0] + geometry[-1][0]) / 2, (geometry[0][1] + geometry[-1][1]) / 2]


def build_map(states: dict[str, dict]) -> go.Figure:
    figure = go.Figure()

    if state.focus_asset:
        geometry = _asset_geometry(assets_by_id[state.focus_asset])
        figure.add_trace(
            go.Scattermap(
                lon=[point[0] for point in geometry], lat=[point[1] for point in geometry],
                mode="lines", line={"color": FOCUS_HALO, "width": 16}, hoverinfo="skip", showlegend=False,
            )
        )

    categories = [(condition, CONDITION_COLORS[condition], 4) for condition in rv.CONDITIONS]
    categories.append(("closed", CLOSED_COLOR, 7))
    for key, color, width in categories:
        lons, lats = [], []
        for asset in assets:
            asset_state = states[asset["asset_id"]]
            if ("closed" if asset_state["closed"] else asset_state["condition"]) != key:
                continue
            for lon, lat in _asset_geometry(asset):
                lons.append(lon)
                lats.append(lat)
            lons.append(None)
            lats.append(None)
        figure.add_trace(
            go.Scattermap(lon=lons or [None], lat=lats or [None], mode="lines",
                          line={"color": color, "width": width}, hoverinfo="skip", showlegend=False)
        )

    mid_lon, mid_lat, colors, texts, custom = [], [], [], [], []
    for asset in assets:
        asset_state = states[asset["asset_id"]]
        lon, lat = _midpoint(_asset_geometry(asset))
        mid_lon.append(lon)
        mid_lat.append(lat)
        colors.append(CLOSED_COLOR if asset_state["closed"] else CONDITION_COLORS[asset_state["condition"]])
        custom.append([asset["asset_id"]])
        texts.append(
            f"<b>{rv.connection_label(result, asset)}</b><br>{asset['asset_id']} · {asset['distance_m'] / 1000:.1f} km<br>"
            + ("<b>CLOSED</b> – under repair" if asset_state["closed"] else "Open")
            + f"<br>Condition {asset_state['condition']} (today {asset['condition']})<br>Repair: {asset_state['status']}"
            + "<br><i>Click to focus</i>"
        )
    figure.add_trace(
        go.Scattermap(
            lon=mid_lon, lat=mid_lat, mode="markers", marker={"size": 13, "color": colors},
            hovertext=texts, hoverinfo="text", customdata=custom, showlegend=False,
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
        )
    )
    figure.add_trace(
        go.Scattermap(
            lon=[station["lon"] for station in stations.values()],
            lat=[station["lat"] for station in stations.values()],
            mode="markers+text",
            marker={"size": 7, "color": INK},
            text=[station["name"] for station in stations.values()],
            textposition="top right",
            textfont={"color": INK, "size": 11},
            hoverinfo="skip",
            showlegend=False,
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
        )
    )
    lons = [station["lon"] for station in stations.values()]
    lats = [station["lat"] for station in stations.values()]
    figure.update_layout(
        map={
            "style": MAP_STYLES[map_style_label],
            "center": {"lon": (min(lons) + max(lons)) / 2, "lat": (min(lats) + max(lats)) / 2},
            "zoom": 10.6,
        },
        height=520,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        uirevision="network-map",
    )
    return figure


def map_legend_html() -> str:
    items = [f'<span><span class="biox-swatch" style="background:{CONDITION_COLORS[c]}"></span>{c}</span>' for c in rv.CONDITIONS]
    items.append(f'<span><span class="biox-swatch" style="background:{CLOSED_COLOR};height:7px"></span>⛔ {CLOSED_LABEL}</span>')
    items.append('<span>Condition: ZK1 best → ZK5 worst · click a connection to focus it</span>')
    return f'<div class="biox-legend">{"".join(items)}</div>'


def build_condition_chart(timeline: list[float], window: int) -> go.Figure:
    windows = list(range(len(timeline)))
    labels = [rv.window_label(result, w) if w < window_count else "After the last window" for w in windows]
    figure = go.Figure(
        go.Scatter(
            x=windows, y=timeline, mode="lines+markers", line={"color": PRIMARY, "width": 2, "shape": "hv"},
            marker={"size": 10, "color": "rgba(0,0,0,0)"}, customdata=[[min(w, window_count - 1), label] for w, label in zip(windows, labels)],
            hovertemplate="%{customdata[1]}<br>Condition score %{y:.3f}<extra></extra>",
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
        )
    )
    figure.add_vrect(x0=window - 0.5, x1=window + 0.5, fillcolor=NOW_FILL, line_width=0, layer="below")
    figure.add_trace(
        go.Scatter(x=[window], y=[timeline[window]], mode="markers", marker={"size": 13, "color": INK, "line": {"width": 2, "color": "#fff"}},
                   hoverinfo="skip")
    )
    figure.update_layout(height=170, showlegend=False, xaxis_title="Window", yaxis_title="Score")
    figure.update_xaxes(range=[-0.8, len(timeline) - 0.2])
    return figure


def build_timeline(rows: pd.DataFrame, load: list[int], window: int) -> go.Figure:
    gantt_height = max(140, 30 * len(rows) + 30)
    load_height = 110
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
        row_heights=[gantt_height, load_height],
        subplot_titles=("Repairs (click a bar to jump to it)", "Repairs in progress per window (click a bar to jump)"),
    )
    repair_kinds = sorted(set(rows["repair"]), key=lambda label: int(label.split()[0]))
    for repair in repair_kinds:
        color = STEP_COLORS[min(int(repair.split()[0]), len(STEP_COLORS)) - 1]
        subset = rows[rows["repair"] == repair]
        figure.add_trace(
            go.Bar(
                orientation="h",
                y=subset["connection"],
                base=[value.isoformat() for value in subset["start"]],
                x=[(e - s).total_seconds() * 1000 for s, e in zip(subset["start"], subset["end"])],
                name=repair,
                marker={"color": color, "line": {"color": "#ffffff", "width": 1}},
                customdata=[
                    ["action", w, a, s, b, f]
                    for w, a, s, b, f in zip(subset["start_window"], subset["asset_id"], subset["shifts"],
                                             subset["condition_before"], subset["condition_after"])
                ],
                hovertemplate=(
                    "<b>%{y}</b><br>%{customdata[2]} · %{customdata[3]}<br>%{customdata[4]} → %{customdata[5]}"
                    "<br>Starts window %{customdata[1]}<extra>" + repair + "</extra>"
                ),
                selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
            ),
            row=1, col=1,
        )
    centers = [rv.window_start(result, w) + timedelta(hours=rv.WINDOW_HOURS / 2) for w in range(window_count)]
    bar_width = rv.WINDOW_HOURS * 3600 * 1000 * 0.85
    figure.add_trace(
        go.Bar(
            x=centers, y=load, width=bar_width,
            marker={"color": [INK if w == window else PRIMARY for w in range(window_count)]},
            hoverinfo="skip", showlegend=False,
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
        ),
        row=2, col=1,
    )
    # Transparent full-height bars on top: every window is clickable, also those without repairs.
    figure.add_trace(
        go.Bar(
            x=centers, y=[max(max(load), 1)] * window_count, width=bar_width,
            marker={"color": "rgba(0,0,0,0)"},
            customdata=[["window", w, None, rv.window_label(result, w), load[w]] for w in range(window_count)],
            hovertemplate="%{customdata[3]}<br>%{customdata[4]} repair(s)<extra></extra>",
            showlegend=False,
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 1}},
        ),
        row=2, col=1,
    )
    now_start, now_end = rv.window_start(result, window), rv.window_end(result, window)
    for row in (1, 2):
        figure.add_vrect(x0=now_start, x1=now_end, fillcolor=NOW_FILL, line_width=0, layer="below", row=row, col=1)
    order = list(dict.fromkeys(rows["connection"]))
    if state.focus_asset in set(rows["asset_id"]):
        index = order.index(rv.connection_label(result, assets_by_id[state.focus_asset]))
        figure.add_hrect(y0=index - 0.5, y1=index + 0.5, fillcolor=FOCUS_FILL, line_width=0, layer="below", row=1, col=1)
    figure.update_xaxes(type="date", range=[rv.window_start(result, 0), rv.window_end(result, window_count - 1)])
    figure.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed", row=1, col=1)
    figure.update_yaxes(dtick=1, rangemode="tozero", row=2, col=1)
    figure.update_annotations(font={"size": 12, "color": INK_SECONDARY}, xanchor="left", x=0)
    figure.update_layout(
        height=gantt_height + load_height + 110, barmode="overlay",
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 1, "xanchor": "right"},
        margin={"l": 8, "r": 8, "t": 50, "b": 8},
    )
    return figure


def render_window_views() -> None:
    # A running timer is only switched off by a full rerun.
    if state.get("_timer_on") and not state.playing:
        st.rerun(scope="app")
    if state.playing:
        if state.window >= window_count - 1:
            state.playing = False
            st.rerun(scope="app")
        elif state.get("_advance_on_tick"):
            state.window += 1
    state._advance_on_tick = True

    solution = rv.solution_by_id(result, state.solution_id)
    window = state.window
    states = rv.asset_states_at(result, solution, window)
    timeline = rv.condition_score_timeline(result, solution)
    closed = [asset_id for asset_id, item in states.items() if item["closed"]]

    # Stepper
    with st.container(border=True):
        controls = st.columns([1.3, 0.7, 0.7, 0.7, 0.7, 9], vertical_alignment="center")
        play_label = "⏸ Pause" if state.playing else "▶ Play"
        if controls[0].button(play_label, type="primary", width="stretch"):
            if not state.playing and state.window >= window_count - 1:
                state.window = 0
            state.playing = not state.playing
            state._advance_on_tick = False
            st.rerun(scope="app")
        controls[1].button("⏮", on_click=jump_to_change, args=(-1,), help="Previous change (a repair starts or ends)", width="stretch")
        controls[2].button("◀", on_click=shift_window, args=(-1,), help="Previous window", width="stretch")
        controls[3].button("▶", on_click=shift_window, args=(1,), help="Next window", width="stretch")
        controls[4].button("⏭", on_click=jump_to_change, args=(1,), help="Next change (a repair starts or ends)", width="stretch")
        controls[5].slider("Window", 0, window_count - 1, key="window", on_change=stop_playing, label_visibility="collapsed")
        st.markdown(
            f'<span class="biox-window">{rv.window_label(result, window)}</span>'
            f'&nbsp;&nbsp;<span class="biox-chip"><span class="biox-dot" style="background:{CLOSED_COLOR}"></span>{len(closed)} closed</span>'
            f'<span class="biox-chip">condition score {timeline[window]:.3f}</span>',
            unsafe_allow_html=True,
        )

    map_col, side_col = st.columns([3, 2], gap="medium")
    with map_col:
        with st.container(border=True):
            st.plotly_chart(
                build_map(states), key="network_map", on_select=on_map_select, selection_mode="points",
                theme=None, width="stretch", config={"displayModeBar": False, "scrollZoom": True},
            )
            st.markdown(map_legend_html(), unsafe_allow_html=True)

    with side_col:
        with st.container(border=True):
            st.markdown("### This window")
            if closed:
                st.markdown(
                    "".join(
                        f'<span class="biox-chip"><span class="biox-dot" style="background:{CLOSED_COLOR}"></span>'
                        f"{rv.connection_label(result, assets_by_id[asset_id])}</span>"
                        for asset_id in closed
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div class="biox-muted">All connections open.</div>', unsafe_allow_html=True)
            upcoming = [w for w in rv.change_windows(result, solution) if w > window]
            if upcoming:
                events = rv.events_at(result, solution, upcoming[0])
                summary = "; ".join(f"{event['connection']} {event['event']}" for event in events)
                st.caption(f"Next change in window {upcoming[0]}: {summary}")
            else:
                st.caption("No further changes in the horizon.")

        with st.container(border=True):
            st.markdown("### Network condition over time")
            st.plotly_chart(
                build_condition_chart(timeline, window), key="condition_chart", on_select=on_condition_select,
                selection_mode="points", theme=None, width="stretch", config={"displayModeBar": False},
            )

        with st.container(border=True):
            if state.focus_asset:
                asset = assets_by_id[state.focus_asset]
                asset_state = states[state.focus_asset]
                focus_rows = [row for row in rv.action_rows(result, solution, window) if row["asset_id"] == state.focus_asset]
                st.markdown(f"### {rv.connection_label(result, asset)}")
                status = "⛔ Closed – under repair" if asset_state["closed"] else "Open"
                lines = [
                    f"{asset['asset_id']} · {asset['distance_m'] / 1000:.1f} km · {status}",
                    f"Condition now **{asset_state['condition']}** (today {asset['condition']})",
                ]
                for row in focus_rows:
                    lines.append(
                        f"Repair {row['condition_before']} → {row['condition_after']} ({row['status']}): "
                        f"{rv.window_label(result, row['start_window'])}"
                        + (f" + {row['duration_windows'] - 1} more window(s)" if row["duration_windows"] > 1 else "")
                    )
                if not focus_rows:
                    lines.append("Not repaired in this solution.")
                st.markdown("  \n".join(lines))
                buttons = st.columns(2)
                upcoming_rows = [row for row in focus_rows if row["status"] != rv.STATUS_DONE] or focus_rows
                if upcoming_rows:
                    buttons[0].button("Jump to repair", on_click=_set_window, args=(upcoming_rows[0]["start_window"],), width="stretch")
                buttons[1].button("Clear focus", on_click=focus, args=(None,), width="stretch")
            else:
                st.markdown("### Focus")
                st.markdown('<div class="biox-muted">Click a connection on the map, a bar in the schedule or a table row.</div>', unsafe_allow_html=True)

    # Schedule
    rows = rv.action_rows(result, solution, window)
    with st.container(border=True):
        st.markdown("### Repair schedule")
        if not rows:
            st.markdown('<div class="biox-muted">This solution schedules no repairs.</div>', unsafe_allow_html=True)
            return
        rows_df = pd.DataFrame(rows)
        timeline_tab, table_tab = st.tabs(["Timeline", "Table"])
        with timeline_tab:
            st.plotly_chart(
                build_timeline(rows_df, rv.repairs_per_window(result, solution), window), key="timeline_chart",
                on_select=on_timeline_select, selection_mode="points", theme=None, width="stretch",
                config={"displayModeBar": False},
            )
        with table_tab:
            state["_table_index"] = list(zip(rows_df["asset_id"], rows_df["start_window"]))
            table = rows_df.rename(
                columns={
                    "status": "Status", "connection": "Connection", "asset_id": "Asset", "repair": "Repair",
                    "shifts": "Shifts", "start": "Start", "end": "End", "condition_before": "Before",
                    "condition_after": "After", "cost": "Cost",
                }
            )[["Status", "Connection", "Asset", "Repair", "Shifts", "Start", "End", "Before", "After", "Cost"]]

            def _row_style(row: pd.Series) -> list[str]:
                if row["Status"] == rv.STATUS_IN_PROGRESS:
                    return ["background-color: rgba(220, 60, 61, 0.12)"] * len(row)
                if row["Asset"] == state.focus_asset:
                    return [f"background-color: {NOW_FILL}"] * len(row)
                return [""] * len(row)

            st.dataframe(
                table.style.apply(_row_style, axis=1), key="repair_table", on_select=on_table_select,
                selection_mode="single-row", hide_index=True, width="stretch",
                column_config={
                    "Status": st.column_config.TextColumn(width=100),
                    "Start": st.column_config.DatetimeColumn(format="ddd DD MMM HH:mm"),
                    "End": st.column_config.DatetimeColumn(format="ddd DD MMM HH:mm"),
                    "Cost": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.markdown('<div class="biox-muted">Select a row to jump to that repair. Red rows are in progress in the current window.</div>', unsafe_allow_html=True)


# Keeps the map's zoom and position across windows. Streamlit identifies a chart by its whole figure, not by its key,
# so every window with other states mounts a new map and uirevision has nothing to keep; Python gets no zoom events.
# This script (installed once per page) remembers the view on every pan and zoom and applies it to each new map. The
# view is forgotten when another result file is chosen (another network).
MAP_VIEW_SCRIPT = """<script>
(() => {
  const key = %s;
  if (window.__bioxMapKey !== key) { window.__bioxMapKey = key; window.__bioxMapView = null; }
  if (window.__bioxMapViewInstalled) return;
  window.__bioxMapViewInstalled = true;
  const attach = (gd) => {
    const subplot = gd._fullLayout && gd._fullLayout.map && gd._fullLayout.map._subplot;
    if (!subplot || subplot.__bioxView) return;
    subplot.__bioxView = true;
    // MapLibre directly: Plotly follows the map's moves into its layout, and Plotly.relayout fails while the style
    // loads. Only the user's moves (with an originalEvent: wheel, drag, double click) are remembered; any other move
    // is Plotly applying the figure's own center and zoom after an update, which is undone.
    const map = subplot.map;
    const restore = () => {
      const view = window.__bioxMapView;
      if (!view) return;
      const center = map.getCenter();
      if (Math.abs(map.getZoom() - view.zoom) < 1e-6 && Math.abs(center.lng - view.center.lon) < 1e-9
          && Math.abs(center.lat - view.center.lat) < 1e-9) return;
      map.jumpTo({center: [view.center.lon, view.center.lat], zoom: view.zoom});
    };
    map.on("moveend", (event) => {
      if (!event.originalEvent) return restore();
      const center = map.getCenter();
      window.__bioxMapView = {center: {lon: center.lng, lat: center.lat}, zoom: map.getZoom()};
    });
    restore();
    map.once("idle", restore);
  };
  const scan = () => document.querySelectorAll(".js-plotly-plot").forEach(attach);
  new MutationObserver(scan).observe(document.body, {childList: true, subtree: true});
  scan();
})();
</script>"""
st.html(MAP_VIEW_SCRIPT % json.dumps(chosen_file), unsafe_allow_javascript=True)

state._timer_on = state.playing
state._advance_on_tick = False
st.fragment(run_every=PLAY_INTERVAL_SECONDS if state.playing else None)(render_window_views)()

st.caption("Map data © OpenStreetMap contributors · © CARTO")
