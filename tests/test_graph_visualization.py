from src.graph_visualization import build_station_graph_figure, connection_table_rows
from src.station_graph import Station, StationConnection, StationGraph


def test_coordinate_graph_positions_station_labels_and_connection_line():
    graph = StationGraph(
        stations=(
            Station("station:a", "Alpha", 8.2, 47.4, ("1",)),
            Station("station:b", "Beta", 8.22, 47.42, ("2",)),
        ),
        edges=(StationConnection("station:a", "station:b", 3750.0),),
    )

    figure = build_station_graph_figure(graph)
    axis = figure.axes[0]

    assert axis.get_xlabel() == "East-West offset from graph center (km)"
    assert axis.get_ylabel() == "North-South offset from graph center (km)"
    assert {text.get_text() for text in axis.texts} == {"Alpha", "Beta"}
    assert len(axis.lines) == 1
    assert connection_table_rows(graph) == [
        {"From": "Alpha", "To": "Beta", "Rail route distance (km)": 3.75}
    ]


def test_coordinate_graph_handles_no_stations():
    graph = StationGraph(stations=(), edges=())

    figure = build_station_graph_figure(graph)

    assert figure.axes[0].texts[0].get_text() == "No stations in this bounding box"