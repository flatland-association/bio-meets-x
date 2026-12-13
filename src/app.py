import subprocess

import streamlit as st

from src.example_network import build_swiss_example_graph
from src.graph_visualization import build_station_graph_figure, connection_table_rows


st.set_page_config(page_title="BioX Rail Network", layout="wide")
st.title("Rail station graph")
st.caption(
    "Stations are positioned at their OSM coordinates. Straight lines show direct graph edges; "
    "edge distance is measured along the OSM rail route."
)

try:
    graph = build_swiss_example_graph()
except (FileNotFoundError, OSError, ValueError, subprocess.CalledProcessError) as error:
    st.error(f"Could not build the station graph: {error}")
    st.stop()

st.pyplot(build_station_graph_figure(graph), use_container_width=True)

metric_columns = st.columns(2)
metric_columns[0].metric("Stations", len(graph.stations))
metric_columns[1].metric("Direct rail connections", len(graph.edges))

st.dataframe(
    connection_table_rows(graph),
    hide_index=True,
    use_container_width=True,
)
st.caption("OSM data © OpenStreetMap contributors")
