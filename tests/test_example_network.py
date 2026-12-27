import example_network
from osm_extract import BoundingBox
from station_graph import Station, StationConnection, StationGraph, read_station_graph_csv


def stub_graph():
    stations = tuple(
        Station(f"s:{i}", f"Station {i}", 8.2 + i * 0.01, 47.45, (str(i),)) for i in range(8)
    )
    edges = tuple(
        StationConnection(stations[i].station_id, stations[i + 1].station_id, 1000.0 + i)
        for i in range(7)
    )
    return StationGraph(stations=stations, edges=edges)


class CountingBuilder:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return stub_graph()


# --- load_or_build_graph ----------------------------------------------------------


def test_builds_and_caches_csv_and_png_when_no_cache(tmp_path):
    builder = CountingBuilder()

    graph = example_network.load_or_build_graph("v1_test", tmp_path, builder)

    assert builder.calls == 1
    assert graph == stub_graph()
    assert (tmp_path / "v1_test_stations.csv").is_file()
    assert (tmp_path / "v1_test_connections.csv").is_file()
    assert (tmp_path / "v1_test_graph.png").read_bytes().startswith(b"\x89PNG")


def test_second_call_reads_cache_without_building(tmp_path):
    builder = CountingBuilder()
    example_network.load_or_build_graph("v1_test", tmp_path, builder)

    graph = example_network.load_or_build_graph("v1_test", tmp_path, builder)

    assert builder.calls == 1
    assert graph == stub_graph()


def test_rebuild_forces_builder_and_overwrites_cache(tmp_path):
    builder = CountingBuilder()
    example_network.load_or_build_graph("v1_test", tmp_path, builder)
    (tmp_path / "v1_test_graph.png").unlink()

    example_network.load_or_build_graph("v1_test", tmp_path, builder, rebuild=True)

    assert builder.calls == 2
    assert (tmp_path / "v1_test_graph.png").is_file()


# --- build_swiss_example_graph ----------------------------------------------------


def test_build_swiss_example_graph_passes_none_bbox_through(tmp_path, monkeypatch):
    captured = {}

    def fake_builder(pbf_path, bbox, *, osmium):
        captured["bbox"] = bbox
        return stub_graph()

    monkeypatch.setattr(example_network, "build_station_graph_from_pbf", fake_builder)

    example_network.build_swiss_example_graph(tmp_path / "ch.osm.pbf", tmp_path / "osmium", None)

    assert captured["bbox"] is None


# --- run_example ------------------------------------------------------------------


def patch_graph_builder(monkeypatch, calls):
    def fake_build(source_pbf=None, osmium=None, bbox=example_network.SWISS_EXAMPLE_BBOX):
        calls.append({"pbf": source_pbf, "osmium": osmium, "bbox": bbox})
        return stub_graph()

    monkeypatch.setattr(example_network, "build_swiss_example_graph", fake_build)


def test_run_example_graph_only_writes_graph_files_and_skips_nsga2(tmp_path, monkeypatch):
    calls = []
    patch_graph_builder(monkeypatch, calls)
    bbox = BoundingBox(8.1, 47.2, 8.8, 47.6)

    example_network.run_example(
        "v1_test",
        tmp_path / "area.osm.pbf",
        bbox,
        ["--graph-only", "--graph-cache", str(tmp_path / "graphs"), "--output", str(tmp_path / "nsga2")],
    )

    assert calls == [{"pbf": tmp_path / "area.osm.pbf", "osmium": None, "bbox": bbox}]
    assert (tmp_path / "graphs" / "v1_test_graph.png").is_file()
    assert not (tmp_path / "nsga2").exists()


def test_run_example_runs_nsga2_and_labels_outputs(tmp_path, monkeypatch):
    calls = []
    patch_graph_builder(monkeypatch, calls)

    history_path, pareto_path = example_network.run_example(
        "v1_test",
        tmp_path / "area.osm.pbf",
        None,
        [
            "--graph-cache", str(tmp_path / "graphs"),
            "--output", str(tmp_path / "nsga2"),
            "--population-size", "4",
            "--generations", "1",
        ],
    )

    assert calls[0]["bbox"] is None
    assert history_path == (tmp_path / "nsga2" / "nsga2_history_v1_test.json").resolve()
    assert pareto_path == (tmp_path / "nsga2" / "pareto_front_v1_test.csv").resolve()
    assert history_path.is_file() and pareto_path.is_file()


def run_small_example(tmp_path, monkeypatch):
    patch_graph_builder(monkeypatch, [])
    return example_network.run_example(
        "v1_test",
        tmp_path / "area.osm.pbf",
        None,
        [
            "--graph-cache", str(tmp_path / "graphs"),
            "--output", str(tmp_path / "nsga2"),
            "--population-size", "4",
            "--generations", "1",
        ],
    )


def test_run_example_writes_network_next_to_history_for_viewer(tmp_path, monkeypatch):
    run_small_example(tmp_path, monkeypatch)

    stations_csv = tmp_path / "nsga2" / "stations_v1_test.csv"
    connections_csv = tmp_path / "nsga2" / "connections_v1_test.csv"
    assert stations_csv.is_file() and connections_csv.is_file()
    assert read_station_graph_csv(stations_csv, connections_csv) == stub_graph()


def test_run_example_output_is_importable_by_results_viewer(tmp_path, monkeypatch):
    from src.nsga2_import import build_result_from_nsga2, find_run

    run_small_example(tmp_path, monkeypatch)

    history, stations, connections, suffix = find_run(tmp_path / "nsga2", "v1_test", tmp_path)
    result = build_result_from_nsga2(history, stations, connections)

    assert suffix == "_v1_test"
    assert len(result["network"]["assets"]) == len(stub_graph().edges)
    assert result["solutions"]


def test_run_example_pbf_flag_overrides_module_default(tmp_path, monkeypatch):
    calls = []
    patch_graph_builder(monkeypatch, calls)

    example_network.run_example(
        "v1_test",
        tmp_path / "default.osm.pbf",
        None,
        ["--graph-only", "--graph-cache", str(tmp_path / "graphs"), "--pbf", str(tmp_path / "other.osm.pbf")],
    )

    assert calls[0]["pbf"] == tmp_path / "other.osm.pbf"


def test_version_modules_define_expected_areas():
    import version1_ch
    import version1_medium
    import version1_small

    assert version1_small.LABEL == "v1_small"
    assert version1_small.BBOX == BoundingBox(8.1886, 47.4019, 8.4214, 47.5094)
    assert version1_medium.LABEL == "v1_medium"
    assert version1_medium.BBOX == BoundingBox(8.10, 47.25, 8.80, 47.65)
    assert version1_medium.PBF == example_network.SWITZERLAND_PBF
    assert version1_ch.LABEL == "v1_ch"
    assert version1_ch.BBOX is None
    assert version1_ch.PBF == example_network.SWITZERLAND_PBF


def test_run_example_uses_module_generation_default(tmp_path, monkeypatch):
    calls = []
    patch_graph_builder(monkeypatch, calls)

    history_path, _ = example_network.run_example(
        "v1_test",
        tmp_path / "area.osm.pbf",
        None,
        ["--graph-cache", str(tmp_path / "graphs"), "--output", str(tmp_path / "nsga2"), "--population-size", "4"],
        generations=3,
    )

    import json

    history = json.loads(history_path.read_text(encoding="utf-8"))["history"]
    assert [snapshot["generation"] for snapshot in history] == [0, 1, 2, 3]


def test_module_run_settings():
    import version1_ch
    import version1_medium
    import version1_small

    assert (version1_small.POPULATION_SIZE, version1_small.GENERATIONS) == (20, 10)
    assert (version1_medium.POPULATION_SIZE, version1_medium.GENERATIONS) == (100, 60)
    assert (version1_ch.POPULATION_SIZE, version1_ch.GENERATIONS) == (100, 60)


def test_run_example_uses_module_population_default(tmp_path, monkeypatch):
    import json

    calls = []
    patch_graph_builder(monkeypatch, calls)

    history_path, _ = example_network.run_example(
        "v1_test",
        tmp_path / "area.osm.pbf",
        None,
        ["--graph-cache", str(tmp_path / "graphs"), "--output", str(tmp_path / "nsga2"), "--generations", "1"],
        population_size=3,
    )

    configuration = json.loads(history_path.read_text(encoding="utf-8"))["configuration"]
    assert configuration["population_size"] == 3
