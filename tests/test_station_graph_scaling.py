import io
from pathlib import Path

import networkx
import pytest

from osm_extract import BoundingBox
from station_graph import (
    Station,
    StationConnection,
    StationGraph,
    build_station_graph_from_pbf,
    build_station_graph_from_xml,
)


def osm_xml(nodes, ways):
    parts = ["<osm>"]
    for node_id, lon, lat, tags in nodes:
        tag_xml = "".join(f'<tag k="{k}" v="{v}" />' for k, v in tags.items())
        parts.append(f'<node id="{node_id}" lon="{lon}" lat="{lat}">{tag_xml}</node>')
    for way_id, refs in ways:
        ref_xml = "".join(f'<nd ref="{ref}" />' for ref in refs)
        parts.append(f'<way id="{way_id}">{ref_xml}<tag k="railway" v="rail" /></way>')
    parts.append("</osm>")
    return "".join(parts)


def station(name):
    return {"railway": "station", "name": name}


def pairs(graph):
    return {frozenset((edge.station_a, edge.station_b)) for edge in graph.edges}


# --- Step 2: optional bounding box -------------------------------------------------


def test_no_bbox_keeps_everything_a_box_would_drop():
    xml = osm_xml(
        [
            ("1", 8.200, 47.450, station("Alpha")),
            ("2", 8.900, 47.450, {}),
            ("3", 9.600, 47.450, station("Beta")),
        ],
        [("10", ["1", "2", "3"])],
    )

    boxed = build_station_graph_from_xml(io.StringIO(xml), BoundingBox(8.19, 47.44, 8.25, 47.46))
    unboxed = build_station_graph_from_xml(io.StringIO(xml), None)

    assert boxed.edges == ()
    assert [s.name for s in unboxed.stations] == ["Alpha", "Beta"]
    assert pairs(unboxed) == {frozenset(("name:alpha", "name:beta"))}


def test_pbf_builder_accepts_no_bbox(tmp_path):
    source = tmp_path / "source.osm.pbf"
    source.touch()
    xml = osm_xml(
        [("1", 6.0, 46.0, station("West")), ("2", 10.0, 47.5, station("East"))],
        [("10", ["1", "2"])],
    )

    def fake_runner(command, check):
        if command[1] == "cat":
            Path(command[-1]).write_text(xml, encoding="utf-8")

    graph = build_station_graph_from_pbf(source, None, osmium="osmium", runner=fake_runner)

    assert len(graph.edges) == 1


# --- Step 3: grid-indexed station snapping ----------------------------------------


def snapping_network():
    # Track along latitude 47.44995 (grid row 4744). Station Centre sits ~50 m north at
    # 47.4504 (grid row 4745), mid-way along a segment spanning several grid columns.
    # Station Far sits ~122 m north and must not snap.
    return osm_xml(
        [
            ("1", 8.2000, 47.44995, station("Alpha")),
            ("2", 8.2400, 47.44995, station("Beta")),
            ("3", 8.2205, 47.45040, station("Centre")),
            ("4", 8.2305, 47.45105, station("Far")),
        ],
        [("10", ["1", "2"])],
    )


def test_station_snaps_to_segment_in_neighbouring_grid_cell():
    graph = build_station_graph_from_xml(io.StringIO(snapping_network()), None)

    assert pairs(graph) == {
        frozenset(("name:alpha", "name:centre")),
        frozenset(("name:beta", "name:centre")),
    }


def test_station_beyond_snap_radius_does_not_snap():
    graph = build_station_graph_from_xml(io.StringIO(snapping_network()), None)

    assert "name:far" in {s.station_id for s in graph.stations}
    assert all("name:far" not in pair for pair in pairs(graph))


def test_snapped_distances_follow_the_track():
    graph = build_station_graph_from_xml(io.StringIO(snapping_network()), None)

    by_pair = {frozenset((e.station_a, e.station_b)): e.distance_m for e in graph.edges}
    total = by_pair[frozenset(("name:alpha", "name:centre"))] + by_pair[frozenset(("name:beta", "name:centre"))]
    full_track = 0.04 * 111_320 * 0.6757  # 0.04 deg of longitude at ~47.45 N
    assert total == pytest.approx(full_track, rel=0.01)


# --- Step 3b: readable plots for large graphs --------------------------------------


def grid_graph(count):
    side = int(count**0.5) + 1
    stations = tuple(
        Station(f"s:{i:05d}", f"S{i}", 6.0 + (i % side) * 0.02, 46.0 + (i // side) * 0.02, (str(i),))
        for i in range(count)
    )
    edges = tuple(
        StationConnection(stations[i].station_id, stations[i + 1].station_id, 1000.0)
        for i in range(count - 1)
    )
    return StationGraph(stations=stations, edges=edges)


@pytest.fixture
def label_calls(monkeypatch):
    calls = []
    original = networkx.draw_networkx_labels

    def spy(*args, **kwargs):
        calls.append(kwargs.get("labels"))
        return original(*args, **kwargs)

    monkeypatch.setattr(networkx, "draw_networkx_labels", spy)
    return calls


def test_small_graph_plot_has_labels(tmp_path, label_calls):
    output = grid_graph(5).write_networkx_plot(tmp_path / "small.png")

    assert output.read_bytes().startswith(b"\x89PNG")
    assert len(label_calls) == 1


def test_large_graph_plot_skips_labels_by_default(tmp_path, label_calls):
    output = grid_graph(500).write_networkx_plot(tmp_path / "large.png")

    assert output.read_bytes().startswith(b"\x89PNG")
    assert label_calls == []


def test_labels_can_be_forced_either_way(tmp_path, label_calls):
    grid_graph(5).write_networkx_plot(tmp_path / "a.png", show_labels=False)
    assert label_calls == []

    grid_graph(200).write_networkx_plot(tmp_path / "b.png", show_labels=True)
    assert len(label_calls) == 1
