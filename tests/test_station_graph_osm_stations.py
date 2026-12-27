"""Narrow gauge, stop_area-based station identity and tunnel-aware snapping."""

import io
from pathlib import Path

from station_graph import build_station_graph_from_pbf, build_station_graph_from_xml


def osm_xml(nodes, ways, relations=()):
    """nodes: (id, lon, lat, tags); ways: (id, refs, tags); relations: (id, tags, node member ids)."""
    parts = ["<osm>"]
    for node_id, lon, lat, tags in nodes:
        parts.append(f'<node id="{node_id}" lon="{lon}" lat="{lat}">{tag_xml(tags)}</node>')
    for way_id, refs, tags in ways:
        refs_xml = "".join(f'<nd ref="{ref}" />' for ref in refs)
        parts.append(f'<way id="{way_id}">{refs_xml}{tag_xml(tags)}</way>')
    for relation_id, tags, members in relations:
        members_xml = "".join(f'<member type="node" ref="{ref}" role="stop" />' for ref in members)
        parts.append(f'<relation id="{relation_id}">{members_xml}{tag_xml(tags)}</relation>')
    parts.append("</osm>")
    return "".join(parts)


def tag_xml(tags):
    return "".join(f'<tag k="{k}" v="{v}" />' for k, v in tags.items())


def build(xml, **kwargs):
    return build_station_graph_from_xml(io.StringIO(xml), None, **kwargs)


def station(name, uic=None):
    tags = {"railway": "station", "name": name}
    if uic:
        tags["uic_ref"] = uic
    return tags


def stop_position(name, uic=None):
    tags = {"railway": "stop", "public_transport": "stop_position", "name": name}
    if uic:
        tags["uic_ref"] = uic
    return tags


def stop_area(name, uic=None):
    tags = {"type": "public_transport", "public_transport": "stop_area", "name": name}
    if uic:
        tags["uic_ref"] = uic
    return tags


RAIL = {"railway": "rail"}


def pairs(graph):
    return {frozenset((edge.station_a, edge.station_b)) for edge in graph.edges}


def ids(graph):
    return [s.station_id for s in graph.stations]


# --- Step A: narrow gauge -----------------------------------------------------------


def test_narrow_gauge_ways_are_part_of_the_network():
    xml = osm_xml(
        [
            ("1", 9.50, 46.85, station("Chur", "100")),
            ("2", 9.51, 46.85, {}),
            ("3", 9.52, 46.85, station("Chur West", "200")),
        ],
        [("10", ["1", "2", "3"], {"railway": "narrow_gauge"})],
    )

    assert pairs(build(xml)) == {frozenset(("uic:100", "uic:200"))}


def test_tram_ways_are_still_ignored():
    xml = osm_xml(
        [("1", 8.54, 47.37, station("A", "100")), ("2", 8.55, 47.37, station("B", "200"))],
        [("10", ["1", "2"], {"railway": "tram"})],
    )

    assert build(xml).edges == ()


def test_pbf_filter_keeps_narrow_gauge_ways_and_stop_areas(tmp_path):
    source = tmp_path / "source.osm.pbf"
    source.touch()
    commands = []

    def fake_runner(command, check):
        commands.append(command)
        if command[1] == "cat":
            Path(command[-1]).write_text("<osm></osm>", encoding="utf-8")

    build_station_graph_from_pbf(source, None, osmium="osmium", runner=fake_runner)

    assert "w/railway=rail" in commands[0]
    assert "w/railway=narrow_gauge" in commands[0]
    assert "r/public_transport=stop_area" in commands[0]


# --- Step B: station identity from stop_area relations ------------------------------


def hub_network():
    # One stop_area "Hub" (uic 100) whose stop positions carry *different* uic_refs
    # (100 on the upper track, 300 on the lower track), like Zürich HB and its
    # Museumstrasse platforms. Each track leads to a different neighbour.
    return osm_xml(
        [
            ("2", 8.5000, 47.4000, stop_position("Hub", "100")),
            ("3", 8.5000, 47.40036, stop_position("Hub (Lower level)", "300")),
            ("4", 8.4900, 47.4000, station("West", "400")),
            ("5", 8.5100, 47.40036, station("East", "500")),
        ],
        [("10", ["4", "2"], RAIL), ("11", ["3", "5"], RAIL)],
        [("900", stop_area("Hub", "100"), ["2", "3"])],
    )


def test_stop_area_members_with_different_uic_refs_become_one_station():
    graph = build(hub_network())

    assert ids(graph) == ["uic:100", "uic:400", "uic:500"]
    hub = graph.stations[0]
    assert hub.name == "Hub"
    assert hub.osm_node_ids == ("2", "3")


def test_stop_area_station_carries_connections_of_all_member_tracks():
    assert pairs(build(hub_network())) == {
        frozenset(("uic:100", "uic:400")),
        frozenset(("uic:100", "uic:500")),
    }


def test_neighbouring_stop_areas_are_not_merged_by_distance():
    xml = osm_xml(
        [
            ("1", 8.5000, 47.4000, station("Alpha", "100")),
            ("2", 8.5000, 47.40036, station("Beta", "200")),  # ~40 m away
        ],
        [],
        [("901", stop_area("Alpha", "100"), ["1"]), ("902", stop_area("Beta", "200"), ["2"])],
    )

    assert ids(build(xml)) == ["uic:100", "uic:200"]


def test_stop_area_without_uic_ref_uses_relation_id_and_name():
    xml = osm_xml(
        [("1", 8.50, 47.40, station("Platform A")), ("2", 8.5001, 47.40, station("Platform B"))],
        [],
        [("777", stop_area("Bergstation"), ["1", "2"])],
    )

    graph = build(xml)

    assert [(s.station_id, s.name) for s in graph.stations] == [("stoparea:777", "Bergstation")]


def test_node_in_several_stop_areas_prefers_uic_then_lowest_relation_id():
    xml = osm_xml(
        [
            ("1", 8.50, 47.40, station("One")),
            ("2", 8.60, 47.40, station("Two")),
        ],
        [],
        [
            ("5", stop_area("No uic"), ["1"]),
            ("9", stop_area("With uic", "900"), ["1"]),
            ("7", stop_area("Seven", "700"), ["2"]),
            ("3", stop_area("Three", "300"), ["2"]),
        ],
    )

    assert ids(build(xml)) == ["uic:300", "uic:900"]


def test_stop_areas_can_come_from_a_separate_source():
    nodes_only = osm_xml([("1", 8.50, 47.40, station("A", "1")), ("2", 8.5001, 47.40, station("B", "2"))], [])
    relations_only = osm_xml([], [], [("900", stop_area("Hub", "100"), ["1", "2"])])

    graph = build(nodes_only, stop_areas_source=io.StringIO(relations_only))

    assert ids(graph) == ["uic:100"]


def test_name_only_node_joins_uic_station_with_same_name_at_any_distance():
    xml = osm_xml(
        [
            ("1", 7.2400, 47.1300, station("Biel", "100")),
            ("2", 7.3000, 47.1300, station("biel ")),  # ~4.5 km away, no uic_ref
        ],
        [],
    )

    graph = build(xml)

    assert ids(graph) == ["uic:100"]
    assert graph.stations[0].osm_node_ids == ("1", "2")


def test_name_only_node_joins_station_named_by_its_stop_area():
    xml = osm_xml(
        [("1", 7.24, 47.13, station("Gleis 1")), ("2", 7.30, 47.13, station("Biel"))],
        [],
        [("900", stop_area("Biel", "100"), ["1"])],
    )

    assert ids(build(xml)) == ["uic:100"]


def test_ambiguous_name_match_keeps_name_identity():
    xml = osm_xml(
        [
            ("1", 7.24, 47.13, station("Biel", "100")),
            ("2", 7.50, 47.13, station("Biel", "200")),
            ("3", 7.30, 47.13, station("Biel")),
        ],
        [],
    )

    assert ids(build(xml)) == ["name:biel", "uic:100", "uic:200"]


def test_name_only_node_without_uic_match_keeps_name_identity():
    xml = osm_xml([("1", 7.24, 47.13, station("Nowhere"))], [])

    assert ids(build(xml)) == ["name:nowhere"]


# --- Step C: no snapping onto tunnels from above ------------------------------------


def tunnel_network(tunnel_value, above_on_tunnel=False):
    # Surface track West(1) - 2 - East(3) along lat 47.45. A second way leaves West,
    # runs ~50 m north (nodes 4, 5) and rejoins at East. Station "Above" sits ~61 m
    # north of that second way and ~111 m from the surface track.
    nodes = [
        ("1", 8.200, 47.45000, station("West", "100")),
        ("2", 8.210, 47.45000, {}),
        ("3", 8.220, 47.45000, station("East", "300")),
        ("4", 8.205, 47.45045, {}),
        ("5", 8.215, 47.45045, {}),
    ]
    refs = ["1", "4", "5", "3"]
    if above_on_tunnel:
        nodes.append(("6", 8.210, 47.45045, stop_position("Under", "600")))
        refs = ["1", "4", "6", "5", "3"]
    else:
        nodes.append(("6", 8.210, 47.45100, station("Above", "600")))
    tags = {"railway": "rail", "tunnel": tunnel_value}
    return osm_xml(nodes, [("10", ["1", "2", "3"], RAIL), ("20", refs, tags)])


def test_station_above_a_tunnel_does_not_snap_onto_it():
    graph = build(tunnel_network("yes"))

    assert "uic:600" in ids(graph)
    assert pairs(graph) == {frozenset(("uic:100", "uic:300"))}


def test_underground_stop_on_the_tunnel_way_still_connects():
    graph = build(tunnel_network("yes", above_on_tunnel=True))

    assert frozenset(("uic:100", "uic:600")) in pairs(graph)
    assert frozenset(("uic:300", "uic:600")) in pairs(graph)


def test_building_passage_is_treated_as_ordinary_track():
    graph = build(tunnel_network("building_passage"))

    assert frozenset(("uic:100", "uic:600")) in pairs(graph)
    assert frozenset(("uic:300", "uic:600")) in pairs(graph)
