import json
from pathlib import Path

import pytest

from src import result_view as rv
from src.nsga2_import import _actions_from_matrix, build_result_from_nsga2



@pytest.fixture(scope="module")
def run_files(tmp_path_factory):
    """A fresh optimizer run on a small stub graph, so the tests follow the current cost model."""
    import example_network
    from station_graph import Station, StationConnection, StationGraph

    stations = tuple(Station(f"s:{i}", f"Station {i}", 8.2 + i * 0.01, 47.45, (str(i),)) for i in range(8))
    graph = StationGraph(
        stations=stations,
        edges=tuple(
            StationConnection(stations[i].station_id, stations[i + 1].station_id, 1000.0 + 250.0 * i)
            for i in range(7)
        ),
    )
    folder = tmp_path_factory.mktemp("run")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(example_network, "build_swiss_example_graph", lambda *args, **kwargs: graph)
        example_network.run_example(
            "t", folder / "unused.osm.pbf", None,
            ["--graph-cache", str(folder / "graphs"), "--output", str(folder / "nsga2"),
             "--population-size", "4", "--generations", "2"],
        )
    run_dir = folder / "nsga2"
    return run_dir / "nsga2_history_t.json", run_dir / "stations_t.csv", run_dir / "connections_t.csv"


def test_consecutive_windows_merge_into_one_action_with_one_step_per_window():
    matrix = [[0, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]]
    assert _actions_from_matrix(matrix, ["a", "b"], [5, 2]) == [
        {"asset_id": "a", "start_window": 1, "duration_windows": 2, "condition_after": "ZK3"},
        {"asset_id": "a", "start_window": 4, "duration_windows": 1, "condition_after": "ZK2"},
    ]


def test_run_converts_and_matches_the_optimizer_objectives(tmp_path, run_files):
    RUN, STATIONS, CONNECTIONS = run_files
    result = build_result_from_nsga2(RUN, STATIONS, CONNECTIONS)
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    loaded = rv.load_result(path)
    for solution in loaded["solutions"]:
        objectives = solution["objectives"]
        assert rv.condition_score_timeline(loaded, solution)[-1] == pytest.approx(objectives["network_condition_score"], abs=1e-6)
        load = rv.repairs_per_window(loaded, solution)
        assert sum(load) / len(load) == pytest.approx(objectives["expected_concurrency"], abs=1e-6)
        cost = sum(row["cost"] for row in rv.action_rows(loaded, solution))
        assert cost == pytest.approx(objectives["total_cost"])


def test_wrong_row_order_is_detected(tmp_path, run_files):
    RUN, STATIONS, CONNECTIONS = run_files
    rows = CONNECTIONS.read_text(encoding="utf-8").splitlines()
    shuffled = tmp_path / "connections.csv"
    shuffled.write_text("\n".join([rows[0], *reversed(rows[1:])]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not sorted by station pair"):
        build_result_from_nsga2(RUN, STATIONS, shuffled)


def test_different_seed_is_detected(tmp_path, run_files):
    RUN, STATIONS, CONNECTIONS = run_files
    history = json.loads(RUN.read_text(encoding="utf-8"))
    history["configuration"]["seed"] += 1
    altered = tmp_path / "nsga2_history.json"
    altered.write_text(json.dumps(history), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        build_result_from_nsga2(altered, STATIONS, CONNECTIONS)
