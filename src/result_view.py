"""Read an optimizer result file and derive what the UI shows per time window.

The result file (see ``sample_data/sample_result.json``) stores the network,
the horizon and, per Pareto solution, its objectives and repair actions.
Everything the window stepper needs - which connections are closed, the
condition of each connection, the repair load - is derived here, so the
optimizer does not have to export it.

Schema v2 is independent of the repair model: every action states its own
outcome (``condition_after``) and a connection may be repaired by several
non-overlapping actions. ``solutions[].objectives`` may hold any objectives;
``meta.objectives`` optionally gives each a label. ``horizon.condition_scores``
optionally maps ZK1-ZK5 to the scores the run used for its condition objective.

Cost (matches ``ScheduleIndividual.evaluate``): every repair window costs the
connection's own repair cost - ``StationConnection.repair_cost``, computed from the
asset's ``distance_m`` - times the window weight ``horizon.day_cost`` /
``horizon.night_cost``.

Window convention (matches ``src.algorithm_stuff``):
window ``2k`` is the day shift of day ``k`` and window ``2k + 1`` the night
shift that follows.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

from src.algorithm_stuff import AssetCondition
from src.station_graph import StationConnection

SCHEMA_VERSION = 2
CONDITIONS = ("ZK1", "ZK2", "ZK3", "ZK4", "ZK5")
WINDOW_HOURS = 12
DAY_SHIFT_START_HOUR = 6
# Default per-state scores of the optimizer objective (``DEFAULT_CONDITION_WEIGHTS`` in
# ``src.algorithm_stuff``), keyed by state name. A result may override them in
# ``horizon.condition_scores``.
CONDITION_SCORES = {"ZK1": 1.5, "ZK2": 2.5, "ZK3": 3.5, "ZK4": 4.5, "ZK5": 5.0}

STATUS_PLANNED = "planned"
STATUS_IN_PROGRESS = "in progress"
STATUS_DONE = "done"
STATUS_NO_REPAIR = "no repair"


def load_result(source: str | Path | IO[str]) -> dict:
    if hasattr(source, "read"):
        document = json.load(source)
    else:
        document = json.loads(Path(source).read_text(encoding="utf-8"))

    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {document.get('schema_version')!r}, expected {SCHEMA_VERSION}"
        )
    for key in ("network", "horizon", "solutions"):
        if key not in document:
            raise ValueError(f"result file is missing '{key}'")
    if not document["solutions"]:
        raise ValueError("result file contains no solutions")

    station_ids = {station["station_id"] for station in document["network"]["stations"]}
    asset_ids = set()
    for asset in document["network"]["assets"]:
        if asset["condition"] not in CONDITIONS:
            raise ValueError(f"invalid condition {asset['condition']!r} for {asset['asset_id']}")
        for endpoint in (asset["station_a"], asset["station_b"]):
            if endpoint not in station_ids:
                raise ValueError(f"asset {asset['asset_id']} references unknown station {endpoint}")
        distance = asset.get("distance_m")
        if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not distance > 0:
            raise ValueError(f"asset {asset['asset_id']} needs a positive distance_m, got {distance!r}")
        asset_ids.add(asset["asset_id"])

    window_count = window_count_of(document)
    for solution in document["solutions"]:
        occupied: dict[str, set[int]] = {}
        for action in solution["actions"]:
            if action["asset_id"] not in asset_ids:
                raise ValueError(f"solution {solution['id']} repairs unknown asset {action['asset_id']}")
            if action.get("condition_after") not in CONDITIONS:
                raise ValueError(f"solution {solution['id']} has an action with invalid condition_after")
            if not isinstance(action["duration_windows"], int) or action["duration_windows"] < 1:
                raise ValueError("duration_windows must be a positive integer")
            windows = set(_windows(action))
            if action["start_window"] < 0 or max(windows) >= window_count:
                raise ValueError(f"solution {solution['id']} has an action outside the horizon")
            taken = occupied.setdefault(action["asset_id"], set())
            if taken & windows:
                raise ValueError(f"solution {solution['id']} has overlapping actions on {action['asset_id']}")
            taken |= windows
    return document


def window_count_of(result: dict) -> int:
    return result["horizon"]["days"] * 2


def is_night(window: int) -> bool:
    return window % 2 == 1


def window_start(result: dict, window: int) -> datetime:
    start_date = datetime.fromisoformat(result["horizon"]["start_date"])
    first_shift = start_date.replace(hour=DAY_SHIFT_START_HOUR, minute=0, second=0, microsecond=0)
    return first_shift + timedelta(hours=WINDOW_HOURS * window)


def window_end(result: dict, window: int) -> datetime:
    return window_start(result, window) + timedelta(hours=WINDOW_HOURS)


def window_label(result: dict, window: int) -> str:
    start = window_start(result, window)
    end = window_end(result, window)
    shift = "night" if is_night(window) else "day"
    return (
        f"Window {window} · day {window // 2 + 1}, {shift} shift · "
        f"{start:%a %d %b %H:%M} – {end:%a %d %b %H:%M}"
    )


def window_cost(result: dict, window: int) -> float:
    costs = result["horizon"]
    return costs["night_cost"] if is_night(window) else costs["day_cost"]


def solution_by_id(result: dict, solution_id: int) -> dict:
    for solution in result["solutions"]:
        if solution["id"] == solution_id:
            return solution
    raise KeyError(f"unknown solution id {solution_id}")


def objective_label(result: dict, key: str) -> str:
    labels = result.get("meta", {}).get("objective_labels", {})
    return labels.get(key, key.replace("_", " ").capitalize())


def connection_of(asset: dict) -> StationConnection:
    """The station connection an asset stands for; it knows its own repair cost."""
    return StationConnection(asset["station_a"], asset["station_b"], float(asset["distance_m"]))


def action_cost(result: dict, asset: dict, action: dict, condition_before: str) -> float:
    """Cost of one action: per window, the connection's cost of one condition step times the window weight."""
    connection = connection_of(asset)
    state = CONDITIONS.index(condition_before) + 1
    target = CONDITIONS.index(action["condition_after"]) + 1
    cost = 0.0
    for window in _windows(action):
        state = max(target, state - 1)
        cost += AssetCondition(connection, state).repair_cost(1) * window_cost(result, window)
    return cost


def _windows(action: dict) -> range:
    return range(action["start_window"], action["start_window"] + action["duration_windows"])


def _end(action: dict) -> int:
    return action["start_window"] + action["duration_windows"]


def _actions_by_asset(solution: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for action in sorted(solution["actions"], key=lambda item: item["start_window"]):
        grouped.setdefault(action["asset_id"], []).append(action)
    return grouped


def _state(initial_condition: str, actions: list[dict], window: int) -> dict:
    """State during ``window``: closed while under repair, improved once an action has finished."""
    if not actions:
        return {"closed": False, "condition": initial_condition, "status": STATUS_NO_REPAIR}
    condition = initial_condition
    closed = False
    for action in actions:
        if window >= _end(action):
            condition = action["condition_after"]
        elif window >= action["start_window"]:
            closed = True
    if closed:
        status = STATUS_IN_PROGRESS
    elif window >= _end(actions[-1]):
        status = STATUS_DONE
    elif window < actions[0]["start_window"]:
        status = STATUS_PLANNED
    else:
        status = "between repairs"
    return {"closed": closed, "condition": condition, "status": status}


def asset_states_at(result: dict, solution: dict, window: int) -> dict[str, dict]:
    """State of every asset during ``window``.

    A connection is closed while one of its repair actions is running. Its
    condition changes to that action's ``condition_after`` from the window after
    the action's last window onwards.
    """
    grouped = _actions_by_asset(solution)
    return {
        asset["asset_id"]: _state(asset["condition"], grouped.get(asset["asset_id"], []), window)
        for asset in result["network"]["assets"]
    }


def repairs_per_window(result: dict, solution: dict) -> list[int]:
    load = [0] * window_count_of(result)
    for action in solution["actions"]:
        for window in _windows(action):
            load[window] += 1
    return load


def connection_label(result: dict, asset: dict) -> str:
    names = {station["station_id"]: station["name"] for station in result["network"]["stations"]}
    return f"{names[asset['station_a']]} – {names[asset['station_b']]}"


def repair_label(condition_before: str, condition_after: str) -> str:
    steps = CONDITIONS.index(condition_before) - CONDITIONS.index(condition_after)
    return f"{steps} condition step" + ("" if steps == 1 else "s")


def action_rows(result: dict, solution: dict, window: int | None = None) -> list[dict]:
    """One row per repair action, ordered by start, for the Gantt chart and table."""
    assets = {asset["asset_id"]: asset for asset in result["network"]["assets"]}
    condition_before: dict[str, str] = {}
    rows = []
    for action in sorted(solution["actions"], key=lambda item: (item["start_window"], item["asset_id"])):
        asset = assets[action["asset_id"]]
        before = condition_before.get(asset["asset_id"], asset["condition"])
        condition_before[asset["asset_id"]] = action["condition_after"]
        windows = _windows(action)
        if window is None:
            status = None
        elif window < action["start_window"]:
            status = STATUS_PLANNED
        elif window < _end(action):
            status = STATUS_IN_PROGRESS
        else:
            status = STATUS_DONE
        rows.append(
            {
                "asset_id": asset["asset_id"],
                "connection": connection_label(result, asset),
                "repair": repair_label(before, action["condition_after"]),
                "start_window": action["start_window"],
                "duration_windows": action["duration_windows"],
                "shifts": " → ".join("night" if is_night(item) else "day" for item in windows),
                "start": window_start(result, action["start_window"]),
                "end": window_end(result, windows[-1]),
                "condition_before": before,
                "condition_after": action["condition_after"],
                "cost": action_cost(result, asset, action, before),
                "status": status,
            }
        )
    return rows


def condition_scores_of(result: dict) -> dict[str, float]:
    """Per-state condition scores of the run, or the optimizer defaults."""
    return {**CONDITION_SCORES, **result["horizon"].get("condition_scores", {})}


def condition_score_timeline(result: dict, solution: dict) -> list[float]:
    """Mean condition score at each window, plus one value after the horizon.

    The last value equals the solution's network-condition objective.
    """
    scores = condition_scores_of(result)
    return [
        sum(scores[state["condition"]] for state in asset_states_at(result, solution, window).values())
        / len(result["network"]["assets"])
        for window in range(window_count_of(result) + 1)
    ]


def change_windows(result: dict, solution: dict) -> list[int]:
    """Windows in which a repair starts or a repaired connection reopens."""
    windows = set()
    for action in solution["actions"]:
        windows.add(action["start_window"])
        windows.add(_end(action))
    return sorted(window for window in windows if window < window_count_of(result))


def events_at(result: dict, solution: dict, window: int) -> list[dict]:
    """Repairs that start in ``window`` and connections that reopen in it."""
    assets = {asset["asset_id"]: asset for asset in result["network"]["assets"]}
    events = []
    for action in sorted(solution["actions"], key=lambda item: item["asset_id"]):
        asset = assets[action["asset_id"]]
        if action["start_window"] == window:
            events.append({"asset_id": asset["asset_id"], "connection": connection_label(result, asset), "event": "closes"})
        if _end(action) == window:
            events.append({"asset_id": asset["asset_id"], "connection": connection_label(result, asset), "event": "reopens"})
    return events
