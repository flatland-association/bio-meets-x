import io

import pytest

from osm_extract import BoundingBox
from station_graph import (
    Station,
    StationConnection,
    StationGraph,
    build_station_graph_from_xml,
    read_station_graph_csv,
)


def write_graph(graph, directory):
    stations = graph.write_stations_csv(directory / "stations.csv")
    connections = graph.write_connections_csv(directory / "connections.csv")
    return stations, connections


def test_csv_round_trip_of_built_graph_is_equal(tmp_path):
    xml = (
        "<osm>"
        '<node id="1" lon="8.200" lat="47.450"><tag k="railway" v="station" /><tag k="name" v="Alpha" /></node>'
        '<node id="2" lon="8.210" lat="47.450" />'
        '<node id="3" lon="8.220" lat="47.450"><tag k="railway" v="station" /><tag k="name" v="Beta" /></node>'
        '<node id="4" lon="8.230" lat="47.450" />'
        '<node id="5" lon="8.240" lat="47.450"><tag k="railway" v="station" /><tag k="name" v="Gamma" /></node>'
        '<way id="10"><nd ref="1" /><nd ref="2" /><nd ref="3" /><nd ref="4" /><nd ref="5" />'
        '<tag k="railway" v="rail" /></way>'
        "</osm>"
    )
    graph = build_station_graph_from_xml(io.StringIO(xml), BoundingBox(8.19, 47.44, 8.25, 47.46))
    assert len(graph.edges) == 2

    loaded = read_station_graph_csv(*write_graph(graph, tmp_path))

    assert loaded == graph


def test_csv_round_trip_preserves_awkward_values_and_order(tmp_path):
    graph = StationGraph(
        stations=(
            Station("name:a", 'Zürich, "HB"', 8.540191654321987, 47.37802312345678, ("11", "12", "13")),
            Station("osm:7", "Unnamed station 7", 8.1, 47.1, ()),
            Station("uic:300", "Baden", 8.30777, 47.47634, ("30",)),
        ),
        edges=(
            StationConnection("name:a", "osm:7", 1234.5678901234567),
            StationConnection("name:a", "uic:300", 0.1),
            StationConnection("osm:7", "uic:300", 98765.4321),
        ),
    )

    loaded = read_station_graph_csv(*write_graph(graph, tmp_path))

    assert loaded == graph
    assert loaded.stations[0].name == 'Zürich, "HB"'
    assert loaded.stations[1].osm_node_ids == ()
    assert [edge.distance_m for edge in loaded.edges] == [1234.5678901234567, 0.1, 98765.4321]


def test_csv_reader_rejects_missing_column(tmp_path):
    stations = tmp_path / "stations.csv"
    connections = tmp_path / "connections.csv"
    stations.write_text("station_id,name,longitude\nuic:1,A,8.2\n", encoding="utf-8")
    connections.write_text("asset_id,station_a,station_b,distance_m\n", encoding="utf-8")

    with pytest.raises(ValueError, match="latitude"):
        read_station_graph_csv(stations, connections)


def test_csv_reader_rejects_unknown_station_reference(tmp_path):
    stations = tmp_path / "stations.csv"
    connections = tmp_path / "connections.csv"
    stations.write_text(
        "station_id,name,longitude,latitude,osm_node_ids\nuic:1,A,8.2,47.4,1\n",
        encoding="utf-8",
    )
    connections.write_text(
        "asset_id,station_a,station_b,distance_m\nrail-segment-1,uic:1,uic:2,10.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown station"):
        read_station_graph_csv(stations, connections)
