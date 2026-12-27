import io
import json
from datetime import datetime
from pathlib import Path

import pytest

from src import result_view as rv

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "sample_result.json"


def _result(actions=None, days=2):
    return {
        "schema_version": rv.SCHEMA_VERSION,
        "network": {
            "name": "tiny",
            "stations": [
                {"station_id": "a", "name": "A", "lon": 8.0, "lat": 47.0},
                {"station_id": "b", "name": "B", "lon": 8.1, "lat": 47.1},
                {"station_id": "c", "name": "C", "lon": 8.2, "lat": 47.2},
            ],
            "assets": [
                {"asset_id": "ab", "station_a": "a", "station_b": "b", "distance_m": 1000.0, "condition": "ZK4"},
                {"asset_id": "bc", "station_a": "b", "station_b": "c", "distance_m": 1000.0, "condition": "ZK3"},
            ],
        },
        "horizon": {"start_date": "2027-02-01", "days": days, "day_cost": 1.0, "night_cost": 1.5},
        "solutions": [
            {
                "id": 0,
                "objectives": {"total_cost": 0, "network_condition_score": 0, "peak_repairs_per_window": 0},
                "actions": actions if actions is not None else [
                    {"asset_id": "ab", "start_window": 1, "duration_windows": 2, "condition_after": "ZK1"},
                    {"asset_id": "bc", "start_window": 2, "duration_windows": 1, "condition_after": "ZK2"},
                ],
            }
        ],
    }


def _load(document):
    return rv.load_result(io.StringIO(json.dumps(document)))


def test_window_timing_alternates_day_and_night():
    result = _result()
    assert rv.window_start(result, 0) == datetime(2027, 2, 1, 6)
    assert rv.window_start(result, 1) == datetime(2027, 2, 1, 18)
    assert rv.window_end(result, 1) == datetime(2027, 2, 2, 6)
    assert rv.is_night(1) and not rv.is_night(2)
    assert "day 2, day shift" in rv.window_label(result, 2)


def test_asset_is_closed_only_during_its_repair_windows():
    result = _load(_result())
    solution = result["solutions"][0]
    closed = [rv.asset_states_at(result, solution, w)["ab"]["closed"] for w in range(4)]
    assert closed == [False, True, True, False]


def test_condition_switches_to_target_after_repair_finishes():
    result = _load(_result())
    solution = result["solutions"][0]
    ab = [rv.asset_states_at(result, solution, w)["ab"] for w in range(4)]
    assert [state["condition"] for state in ab] == ["ZK4", "ZK4", "ZK4", "ZK1"]
    assert [state["status"] for state in ab] == [
        rv.STATUS_PLANNED,
        rv.STATUS_IN_PROGRESS,
        rv.STATUS_IN_PROGRESS,
        rv.STATUS_DONE,
    ]
    bc_after = rv.asset_states_at(result, solution, 3)["bc"]
    assert bc_after["condition"] == "ZK2"


def test_unrepaired_asset_keeps_condition_and_stays_open():
    result = _load(_result(actions=[]))
    state = rv.asset_states_at(result, result["solutions"][0], 3)["ab"]
    assert state == {"closed": False, "condition": "ZK4", "status": rv.STATUS_NO_REPAIR}


def test_repairs_per_window_counts_overlaps():
    result = _load(_result())
    assert rv.repairs_per_window(result, result["solutions"][0]) == [0, 1, 2, 0]


def test_action_rows_cost_crosses_midnight():
    result = _load(_result())
    rows = rv.action_rows(result, result["solutions"][0], window=2)
    ab = next(row for row in rows if row["asset_id"] == "ab")
    assert ab["shifts"] == "night → day"
    assert ab["cost"] == 2.5
    assert ab["connection"] == "A – B"
    assert ab["start"] == datetime(2027, 2, 1, 18)
    assert ab["end"] == datetime(2027, 2, 2, 18)
    assert ab["status"] == rv.STATUS_IN_PROGRESS


def _single_action_cost(start_window, duration_windows, distance_m):
    document = _result(actions=[
        {"asset_id": "ab", "start_window": start_window, "duration_windows": duration_windows, "condition_after": "ZK2"},
    ])
    document["network"]["assets"][0]["distance_m"] = distance_m
    result = _load(document)
    return rv.action_rows(result, result["solutions"][0])[0]["cost"]


def test_action_cost_is_the_connections_repair_cost_per_window():
    # StationConnection.repair_cost: distance in km per condition step, times the day weight.
    assert _single_action_cost(0, 1, 2500.0) == pytest.approx(2.5)


def test_action_cost_applies_the_night_weight_per_window():
    assert _single_action_cost(0, 2, 2500.0) == pytest.approx(2.5 * (1.0 + 1.5))


def test_import_of_station_graph_works_without_src_on_sys_path():
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    completed = subprocess.run(
        [sys.executable, "-c", "import src.result_view, src.nsga2_import"],
        cwd=root, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["network"]["assets"][0].update(distance_m=0), "distance_m"),
        (lambda d: d["network"]["assets"][0].pop("distance_m"), "distance_m"),
        (lambda d: d.update(schema_version=99), "schema_version"),
        (lambda d: d["network"]["assets"][0].update(condition="ZK9"), "invalid condition"),
        (lambda d: d["network"]["assets"][0].update(station_b="zz"), "unknown station"),
        (lambda d: d["solutions"][0]["actions"].append({"asset_id": "nope", "start_window": 0, "duration_windows": 1, "condition_after": "ZK2"}), "unknown asset"),
        (lambda d: d["solutions"][0]["actions"][0].update(start_window=3), "outside the horizon"),
        (lambda d: d["solutions"][0]["actions"][0].pop("condition_after"), "condition_after"),
        (lambda d: d["solutions"][0]["actions"][0].update(duration_windows=0), "positive integer"),
        (lambda d: d["solutions"][0]["actions"].append({"asset_id": "ab", "start_window": 2, "duration_windows": 1, "condition_after": "ZK1"}), "overlapping"),
    ],
)
def test_load_result_rejects_invalid_documents(mutate, message):
    document = _result()
    mutate(document)
    with pytest.raises(ValueError, match=message):
        _load(document)


def test_sample_result_is_valid():
    result = rv.load_result(SAMPLE)
    assert result["solutions"], "sample must contain at least one solution"
    for solution in result["solutions"]:
        peak = max(rv.repairs_per_window(result, solution), default=0)
        assert peak == solution["objectives"]["peak_repairs_per_window"]


def test_condition_timeline_ends_at_the_objective():
    result = rv.load_result(SAMPLE)
    for solution in result["solutions"]:
        timeline = rv.condition_score_timeline(result, solution)
        assert len(timeline) == rv.window_count_of(result) + 1
        assert timeline[-1] == pytest.approx(solution["objectives"]["network_condition_score"], abs=1e-4)


def test_condition_timeline_uses_the_runs_condition_scores():
    document = _result()
    document["horizon"]["condition_scores"] = {"ZK1": 1.0, "ZK2": 2.0, "ZK3": 3.0, "ZK4": 4.0, "ZK5": 5.0}
    result = _load(document)
    assert rv.condition_score_timeline(result, result["solutions"][0]) == [3.5, 3.5, 3.5, 1.5, 1.5]


def test_condition_timeline_improves_only_after_repairs_finish():
    result = _load(_result())
    timeline = rv.condition_score_timeline(result, result["solutions"][0])
    # ZK4 (4.5) + ZK3 (3.5); bc -> ZK2 after window 2; ab -> ZK1 after window 2
    assert timeline == [4.0, 4.0, 4.0, 2.0, 2.0]


def test_change_windows_and_events():
    result = _load(_result())
    solution = result["solutions"][0]
    assert rv.change_windows(result, solution) == [1, 2, 3]
    assert rv.events_at(result, solution, 3) == [
        {"asset_id": "ab", "connection": "A – B", "event": "reopens"},
        {"asset_id": "bc", "connection": "B – C", "event": "reopens"},
    ]
    assert [event["event"] for event in rv.events_at(result, solution, 1)] == ["closes"]


def test_several_actions_on_one_connection_step_the_condition_down():
    result = _load(_result(actions=[
        {"asset_id": "ab", "start_window": 0, "duration_windows": 1, "condition_after": "ZK3"},
        {"asset_id": "ab", "start_window": 2, "duration_windows": 1, "condition_after": "ZK2"},
    ]))
    solution = result["solutions"][0]
    states = [rv.asset_states_at(result, solution, w)["ab"] for w in range(4)]
    assert [state["condition"] for state in states] == ["ZK4", "ZK3", "ZK3", "ZK2"]
    assert [state["closed"] for state in states] == [True, False, True, False]
    assert [state["status"] for state in states] == [
        rv.STATUS_IN_PROGRESS, "between repairs", rv.STATUS_IN_PROGRESS, rv.STATUS_DONE,
    ]
    rows = rv.action_rows(result, solution)
    assert [(row["condition_before"], row["condition_after"], row["repair"]) for row in rows] == [
        ("ZK4", "ZK3", "1 condition step"),
        ("ZK3", "ZK2", "1 condition step"),
    ]


def test_objective_label_falls_back_to_the_key():
    result = _result()
    assert rv.objective_label(result, "peak_repairs_per_window") == "Peak repairs per window"
    result["meta"] = {"objective_labels": {"peak_repairs_per_window": "Peak"}}
    assert rv.objective_label(result, "peak_repairs_per_window") == "Peak"
