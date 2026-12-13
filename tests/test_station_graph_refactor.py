import csv

import pytest

from osm_extract import BoundingBox
from src import example_network
from src.station_graph import Station, StationConnection, StationGraph


def test_station_graph_writes_stations_csv(tmp_path):
    graph = StationGraph(
        stations=(
            Station("uic:100", "Alpha", 8.20, 47.40, ("1", "2")),
            Station("uic:200", "Beta", 8.22, 47.42, ("3",)),
        ),
        edges=(),
    )

    output = tmp_path / "stations.csv"
    graph.write_stations_csv(output)

    with output.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    assert rows == [
        {
            "station_id": "uic:100",
            "name": "Alpha",
            "longitude": "8.2",
            "latitude": "47.4",
            "osm_node_ids": "1;2",
        },
        {
            "station_id": "uic:200",
            "name": "Beta",
            "longitude": "8.22",
            "latitude": "47.42",
            "osm_node_ids": "3",
        },
    ]


def test_station_graph_writes_connections_csv(tmp_path):
    graph = StationGraph(
        stations=(
            Station("uic:100", "Alpha", 8.20, 47.40, ("1",)),
            Station("uic:200", "Beta", 8.22, 47.42, ("2",)),
        ),
        edges=(StationConnection("uic:100", "uic:200", 3750.0),),
    )

    output = tmp_path / "connections.csv"
    graph.write_connections_csv(output)

    with output.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    assert rows == [
        {
            "asset_id": "rail-segment-1",
            "station_a": "uic:100",
            "station_b": "uic:200",
            "distance_m": "3750.0",
        }
    ]


def test_station_graph_converts_to_networkx():
    graph = StationGraph(
        stations=(
            Station("station:a", "Alpha", 8.20, 47.40, ("1",)),
            Station("station:b", "Beta", 8.22, 47.42, ("2",)),
        ),
        edges=(StationConnection("station:a", "station:b", 3750.0),),
    )

    network = graph.to_networkx()

    assert network.number_of_nodes() == 2
    assert network.number_of_edges() == 1
    assert network.nodes["station:a"] == {
        "name": "Alpha",
        "longitude": 8.20,
        "latitude": 47.40,
        "osm_node_ids": ("1",),
    }
    assert network.nodes["station:b"] == {
        "name": "Beta",
        "longitude": 8.22,
        "latitude": 47.42,
        "osm_node_ids": ("2",),
    }
    assert network.edges["station:a", "station:b"] == {"distance_m": 3750.0}


def test_station_graph_writes_networkx_plot(tmp_path):
    graph = StationGraph(
        stations=(
            Station("station:a", "Alpha", 8.20, 47.40, ("1",)),
            Station("station:b", "Beta", 8.22, 47.42, ("2",)),
        ),
        edges=(StationConnection("station:a", "station:b", 3750.0),),
    )

    output = tmp_path / "station_graph.png"
    graph.write_networkx_plot(output)

    assert output.is_file()
    assert output.stat().st_size > 100
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_build_swiss_example_graph_injects_paths(tmp_path, monkeypatch):
    source_pbf = tmp_path / "switzerland.osm.pbf"
    osmium = tmp_path / "osmium.exe"
    expected_graph = StationGraph(stations=(), edges=())
    captured = {}

    def fake_builder(pbf_path, bbox, *, osmium):
        captured.update(pbf_path=pbf_path, bbox=bbox, osmium=osmium)
        return expected_graph

    monkeypatch.setattr(example_network, "build_station_graph_from_pbf", fake_builder)

    graph = example_network.build_swiss_example_graph(source_pbf, osmium=osmium)

    assert graph is expected_graph
    assert captured["pbf_path"] == source_pbf
    assert captured["osmium"] == osmium
    assert isinstance(captured["bbox"], BoundingBox)
    assert captured["bbox"].west < captured["bbox"].east
    assert captured["bbox"].south < captured["bbox"].north
