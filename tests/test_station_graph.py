import io
import math
from pathlib import Path

import pytest

from osm_extract import BoundingBox
from src.station_graph import build_station_graph_from_pbf, build_station_graph_from_xml


def osm_xml(nodes, ways):
    node_lines = []
    for node_id, lon, lat, tags in nodes:
        tag_lines = "".join(
            f'<tag k="{key}" v="{value}" />' for key, value in tags.items()
        )
        node_lines.append(
            f'<node id="{node_id}" lon="{lon}" lat="{lat}">{tag_lines}</node>'
        )

    way_lines = []
    for way_id, refs, tags in ways:
        ref_lines = "".join(f'<nd ref="{node_id}" />' for node_id in refs)
        tag_lines = "".join(
            f'<tag k="{key}" v="{value}" />' for key, value in tags.items()
        )
        way_lines.append(f'<way id="{way_id}">{ref_lines}{tag_lines}</way>')

    return "<osm>" + "".join(node_lines + way_lines) + "</osm>"


def basic_station_line():
    return osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "station", "name": "Alpha", "uic_ref": "100"}),
            ("2", 8.210, 47.450, {}),
            ("3", 8.220, 47.450, {"railway": "station", "name": "Beta", "uic_ref": "200"}),
        ],
        [("10", ["1", "2", "3"], {"railway": "rail"})],
    )


def test_builds_station_nodes_and_direct_connection_distance():
    xml = basic_station_line()

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.23, 47.46),
    )

    assert [station.name for station in graph.stations] == ["Alpha", "Beta"]
    assert len(graph.edges) == 1
    edge = graph.edges[0]
    assert {edge.station_a, edge.station_b} == {"uic:100", "uic:200"}
    one_segment = (
        math.radians(0.01)
        * 6_371_008.8
        * math.cos(math.radians(47.45))
    )
    assert edge.distance_m == pytest.approx(2 * one_segment, rel=0.001)


def test_station_inside_box_is_kept_but_outside_station_is_excluded():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "station", "name": "Inside"}),
            ("2", 8.210, 47.450, {}),
            ("3", 8.220, 47.450, {"railway": "station", "name": "Outside"}),
        ],
        [("10", ["1", "2", "3"], {"railway": "rail"})],
    )

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.215, 47.46),
    )

    assert [station.name for station in graph.stations] == ["Inside"]
    assert graph.edges == ()


def test_way_crossing_or_touching_box_boundary_is_excluded():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "station", "name": "Alpha"}),
            ("2", 8.210, 47.450, {}),
            ("3", 8.230, 47.450, {"railway": "station", "name": "Beta"}),
            ("4", 8.190, 47.450, {}),
        ],
        [
            ("10", ["1", "2", "3"], {"railway": "rail"}),
            ("11", ["4", "1"], {"railway": "rail"}),
        ],
    )

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.24, 47.46),
    )

    assert len(graph.edges) == 1
    one_segment = (
        math.radians(0.01)
        * 6_371_008.8
        * math.cos(math.radians(47.45))
    )
    assert graph.edges[0].distance_m == pytest.approx(3 * one_segment, rel=0.001)


def test_intermediate_station_splits_connection_into_direct_edges():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "station", "name": "Alpha"}),
            ("2", 8.210, 47.450, {}),
            ("3", 8.220, 47.450, {"railway": "station", "name": "Beta"}),
            ("4", 8.230, 47.450, {}),
            ("5", 8.240, 47.450, {"railway": "station", "name": "Gamma"}),
        ],
        [("10", ["1", "2", "3", "4", "5"], {"railway": "rail"})],
    )

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.25, 47.46),
    )

    pairs = {frozenset((edge.station_a, edge.station_b)) for edge in graph.edges}
    assert len(graph.edges) == 2
    assert frozenset(("name:alpha", "name:beta")) in pairs
    assert frozenset(("name:beta", "name:gamma")) in pairs
    assert frozenset(("name:alpha", "name:gamma")) not in pairs


def test_unreferenced_station_along_rail_path_blocks_longer_edge():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "station", "name": "Alpha"}),
            ("2", 8.210, 47.450, {}),
            ("3", 8.220, 47.450, {"railway": "station", "name": "Beta"}),
            ("4", 8.230, 47.450, {}),
            ("5", 8.240, 47.450, {"railway": "station", "name": "Gamma"}),
        ],
        [("10", ["1", "2", "4", "5"], {"railway": "rail"})],
    )

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.25, 47.46),
    )

    pairs = {frozenset((edge.station_a, edge.station_b)) for edge in graph.edges}
    assert frozenset(("name:alpha", "name:gamma")) not in pairs


def test_multiple_station_stop_nodes_with_same_uic_are_grouped():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "stop", "public_transport": "stop_position", "name": "Alpha", "uic_ref": "100"}),
            ("2", 8.201, 47.450, {"railway": "stop", "public_transport": "stop_position", "name": "Alpha", "uic_ref": "100"}),
            ("3", 8.210, 47.450, {}),
            ("4", 8.220, 47.450, {"railway": "station", "name": "Beta", "uic_ref": "200"}),
        ],
        [
            ("10", ["1", "3", "4"], {"railway": "rail"}),
            ("11", ["2", "3"], {"railway": "rail"}),
        ],
    )

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.23, 47.46),
    )

    assert len(graph.stations) == 2
    assert len(graph.edges) == 1
    assert graph.edges[0].station_a == "uic:100"
    assert graph.edges[0].station_b == "uic:200"


def test_parallel_rail_routes_collapse_to_shortest_single_edge():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "station", "name": "Alpha"}),
            ("2", 8.210, 47.450, {}),
            ("3", 8.220, 47.450, {"railway": "station", "name": "Beta"}),
            ("4", 8.210, 47.451, {}),
        ],
        [
            ("10", ["1", "2", "3"], {"railway": "rail"}),
            ("11", ["1", "4", "3"], {"railway": "rail"}),
        ],
    )

    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.23, 47.46),
    )

    assert len(graph.edges) == 1
    one_segment = (
        math.radians(0.01)
        * 6_371_008.8
        * math.cos(math.radians(47.45))
    )
    assert graph.edges[0].distance_m == pytest.approx(2 * one_segment, rel=0.001)


def test_in_box_isolated_station_remains_a_vertex_without_edges():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, {"railway": "stop", "public_transport": "stop_position", "name": "Rail stop"}),
            ("2", 8.220, 47.450, {"railway": "station", "name": "Isolated station"}),
        ],
        [("10", ["1", "3"], {"railway": "rail"})],
    )
    graph = build_station_graph_from_xml(
        io.StringIO(xml),
        BoundingBox(8.19, 47.44, 8.23, 47.46),
    )

    assert {station.name for station in graph.stations} == {"Isolated station"}
    assert graph.edges == ()


def test_station_graph_distance_is_finite_and_positive():
    graph = build_station_graph_from_xml(
        io.StringIO(basic_station_line()),
        BoundingBox(8.19, 47.44, 8.23, 47.46),
    )

    assert all(math.isfinite(edge.distance_m) and edge.distance_m > 0 for edge in graph.edges)


def test_pbf_builder_filters_rail_ways_and_station_nodes(tmp_path):
    source = tmp_path / "source.osm.pbf"
    source.touch()
    commands = []

    def fake_runner(command, check):
        commands.append(command)
        if command[1] == "cat":
            Path(command[-1]).write_text(basic_station_line(), encoding="utf-8")

    graph = build_station_graph_from_pbf(
        source,
        BoundingBox(8.19, 47.44, 8.23, 47.46),
        osmium="osmium.exe",
        runner=fake_runner,
    )

    assert len(graph.stations) == 2
    assert len(graph.edges) == 1
    assert commands[0][1] == "tags-filter"
    assert "w/railway=rail" in commands[0]
    assert "n/railway=station,halt,stop" in commands[0]
    assert "n/public_transport=station,stop_position" in commands[0]
    assert commands[1][1:6] == ["cat", commands[0][-1], "-f", "osm", "-o"]
