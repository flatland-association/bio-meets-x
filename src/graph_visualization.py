import math

from matplotlib.figure import Figure

from src.station_graph import StationGraph


METERS_PER_DEGREE = 111_320.0


def _project_coordinates(graph: StationGraph) -> dict[str, tuple[float, float]]:
    center_latitude = sum(station.latitude for station in graph.stations) / len(graph.stations)
    center_longitude = sum(station.longitude for station in graph.stations) / len(graph.stations)
    longitude_scale = METERS_PER_DEGREE * math.cos(math.radians(center_latitude)) / 1000
    latitude_scale = METERS_PER_DEGREE / 1000
    return {
        station.station_id: (
            (station.longitude - center_longitude) * longitude_scale,
            (station.latitude - center_latitude) * latitude_scale,
        )
        for station in graph.stations
    }


def build_station_graph_figure(graph: StationGraph) -> Figure:
    """Draw a coordinate-positioned station graph without a map background."""
    figure = Figure(figsize=(13, 8), dpi=120, constrained_layout=True)
    axis = figure.subplots()
    axis.set_facecolor("#fbfcfc")
    figure.patch.set_facecolor("#fbfcfc")

    if not graph.stations:
        axis.text(0.5, 0.5, "No stations in this bounding box", ha="center", va="center")
        axis.set_axis_off()
        return figure

    coordinates = _project_coordinates(graph)
    stations_by_id = {station.station_id: station for station in graph.stations}

    for edge in graph.edges:
        x_a, y_a = coordinates[edge.station_a]
        x_b, y_b = coordinates[edge.station_b]
        axis.plot((x_a, x_b), (y_a, y_b), color="#657d80", linewidth=1.5, alpha=0.62, zorder=1)

    axis.scatter(
        [coordinates[station.station_id][0] for station in graph.stations],
        [coordinates[station.station_id][1] for station in graph.stations],
        s=54,
        color="#168b87",
        edgecolors="#075b66",
        linewidths=1.1,
        zorder=3,
    )

    for station in graph.stations:
        x, y = coordinates[station.station_id]
        axis.annotate(
            station.name,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color="#19383c",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.82},
            zorder=4,
        )

    axis.set_xlabel("East-West offset from graph center (km)")
    axis.set_ylabel("North-South offset from graph center (km)")
    axis.grid(color="#dce4e5", linewidth=0.7, alpha=0.8)
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.14)
    return figure


def connection_table_rows(graph: StationGraph) -> list[dict[str, str | float]]:
    station_names = {station.station_id: station.name for station in graph.stations}
    rows = [
        {
            "From": station_names[edge.station_a],
            "To": station_names[edge.station_b],
            "Rail route distance (km)": round(edge.distance_m / 1000, 2),
        }
        for edge in graph.edges
    ]
    return sorted(rows, key=lambda row: (row["From"], row["To"]))
