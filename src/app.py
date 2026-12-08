import random
from pathlib import Path

import folium
import streamlit as st
from streamlit_folium import st_folium

from src.osm_pipeline import load_rail_geojson


DEFAULT_GEOJSON = Path(
    r"C:\Users\sean\Desktop\flock_labs_data\BioX_data\rail_ways.geojson"
)

CONDITION_COLORS = {
    "ZK1": "#1a9850",
    "ZK2": "#91cf60",
    "ZK3": "#fee08b",
    "ZK4": "#fc8d59",
    "ZK5": "#d73027",
}

CONDITION_PROBABILITIES = {
    "ZK1": 0.25,
    "ZK2": 0.40,
    "ZK3": 0.17,
    "ZK4": 0.14,
    "ZK5": 0.04,
}


st.set_page_config(page_title="BioX Rail Network", layout="wide")
st.title("BioX rail network")

uploaded_file = st.sidebar.file_uploader(
    "Rail GeoJSON",
    type=["geojson", "json"],
    help="Upload a GeoJSON FeatureCollection exported from the rail OSM extract.",
)
synthetic_conditions = st.sidebar.toggle(
    "Show synthetic ZK conditions",
    value=False,
)
seed = st.sidebar.number_input("Snapshot seed", min_value=0, value=42, step=1)

source = uploaded_file if uploaded_file is not None else DEFAULT_GEOJSON

try:
    features = load_rail_geojson(source)
except (OSError, ValueError) as error:
    st.error(f"Could not load the rail network: {error}")
    st.stop()

if synthetic_conditions:
    generator = random.Random(seed)
    states = tuple(CONDITION_PROBABILITIES)
    weights = tuple(CONDITION_PROBABILITIES.values())
else:
    generator = None
    states = ()
    weights = ()

all_coordinates = []
for feature in features:
    if feature.geometry_type == "LineString":
        all_coordinates.extend(feature.coordinates)
    else:
        for line in feature.coordinates:
            all_coordinates.extend(line)

if all_coordinates:
    latitudes = [coordinate[1] for coordinate in all_coordinates]
    longitudes = [coordinate[0] for coordinate in all_coordinates]
    center = (sum(latitudes) / len(latitudes), sum(longitudes) / len(longitudes))
else:
    center = (47.45, 8.30)

rail_map = folium.Map(location=center, zoom_start=11, tiles="OpenStreetMap")

for feature in features:
    if feature.geometry_type == "LineString":
        locations = [(latitude, longitude) for longitude, latitude in feature.coordinates]
    else:
        locations = [
            [(latitude, longitude) for longitude, latitude in line]
            for line in feature.coordinates
        ]

    synthetic_state = (
        generator.choices(states, weights=weights, k=1)[0]
        if generator is not None
        else None
    )
    color = CONDITION_COLORS[synthetic_state] if synthetic_state else "#2b6cb0"

    tooltip_text = "<br>".join(
        f"<b>{key}</b>: {value}"
        for key, value in sorted(feature.properties.items())
    )
    if synthetic_state:
        tooltip_text += f"<br><b>synthetic_ZK</b>: {synthetic_state}"

    folium.PolyLine(
        locations=locations,
        color=color,
        weight=4,
        opacity=0.82,
        tooltip=folium.Tooltip(tooltip_text or "Rail way"),
    ).add_to(rail_map)

st_folium(rail_map, width=None, height=650, use_container_width=True)

left, right = st.columns(2)
with left:
    st.metric("Rail line features", len(features))
with right:
    st.caption("OSM © OpenStreetMap contributors")

if synthetic_conditions:
    st.subheader("Synthetic condition legend")
    st.caption("Generated for visualization only; not observed infrastructure condition.")
    legend_columns = st.columns(5)
    for column, (state, color) in zip(legend_columns, CONDITION_COLORS.items(), strict=True):
        column.markdown(
            f'<span style="color:{color}; font-size:1.5rem">&#9632;</span> {state}',
            unsafe_allow_html=True,
        )
