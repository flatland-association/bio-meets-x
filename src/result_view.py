"""Read an optimizer result file and derive what the UI shows per time window.

The result file (see ``sample_data/sample_result.json``) only stores the
network, the horizon and, per Pareto solution, its objectives and repair
actions. Everything the window stepper needs - which connections are closed,
the condition of each connection, the repair load - is derived here, so the
optimizer does not have to export it.

Window convention (matches ``src.scheduling``): window ``2k`` is the day shift
of day ``k`` and window ``2k + 1`` is the following night shift.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO

from src.scheduling import _CONDITION_SCORES

SCHEMA_VERSION = 1
CONDITIONS = ("ZK1", "ZK2", "ZK3", "ZK4", "ZK5")
WINDOW_HOURS = 12
DAY_SHIFT_START_HOUR = 6
# Same per-state scores as the optimizer objective, keyed by state name.
CONDITION_SCORES = {state.name: score for state, score in _CONDITION_SCORES.items()}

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

    station_ids = {station["station_id"] for station in document["network"]["stations"]}
    asset_ids = set()
    for asset in document["network"]["assets"]:
        if asset["condition"] not in CONDITIONS:
            raise ValueError(f"invalid condition {asset['condition']!r} for {asset['asset_id']}")
        for endpoint in (asset["station_a"], asset["station_b"]):
            if endpoint not in station_ids:
                raise ValueError(f"asset {asset['asset_id']} references unknown station {endpoint}")
        asset_ids.add(asset["asset_id"])

    window_count = window_count_of(document)
    for solution in document["solutions"]:
        for action in solution["actions"]:
            if action["asset_id"] not in asset_ids:
                raise ValueError(f"solution {solution['id']} repairs unknown asset {action['asset_id']}")
            if action["duration_windows"] not in (1, 2):
                raise ValueError("duration_windows must be 1 or 2")
            end = action["start_window"] + action["duration_windows"]
            if action["start_window"] < 0 or end > window_count:
                raise ValueError(f"solution {solution['id']} has an action outside the horizon")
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


def target_condition(duration_windows: int) -> str:
    return "ZK1" if duration_windows == 2 else "ZK2"


def window_cost(result: dict, window: int) -> float:
    costs = result["horizon"]
    return costs["night_cost"] if is_night(window) else costs["day_cost"]


def solution_by_id(result: dict, solution_id: int) -> dict:
    for solution in result["solutions"]:
        if solution["id"] == solution_id:
            return solution
    raise KeyError(f"unknown solution id {solution_id}")


def _status(action: dict | None, window: int) -> str:
    if action is None:
        return STATUS_NO_REPAIR
    end = action["start_window"] + action["duration_windows"]
    if window < action["start_window"]:
        return STATUS_PLANNED
    if window < end:
        return STATUS_IN_PROGRESS
    return STATUS_DONE


def asset_states_at(result: dict, solution: dict, window: int) -> dict[str, dict]:
    """State of every asset during ``window``.

    A connection is closed while it is under repair. Its condition switches to
    the repair target once the repair has finished, i.e. from the window after
    its last repair window onwards.
    """
    actions = {action["asset_id"]: action for action in solution["actions"]}
    states = {}
    for asset in result["network"]["assets"]:
        action = actions.get(asset["asset_id"])
        status = _status(action, window)
        condition = (
            target_condition(action["duration_windows"])
            if status == STATUS_DONE
            else asset["condition"]
        )
        states[asset["asset_id"]] = {
            "closed": status == STATUS_IN_PROGRESS,
            "condition": condition,
            "status": status,
        }
    return states


def repairs_per_window(result: dict, solution: dict) -> list[int]:
    load = [0] * window_count_of(result)
    for action in solution["actions"]:
        for window in range(action["start_window"], action["start_window"] + action["duration_windows"]):
            load[window] += 1
    return load


def connection_label(result: dict, asset: dict) -> str:
    names = {station["station_id"]: station["name"] for station in result["network"]["stations"]}
    return f"{names[asset['station_a']]} – {names[asset['station_b']]}"


def action_rows(result: dict, solution: dict, window: int | None = None) -> list[dict]:
    """One row per repair action, ordered by start, for the Gantt chart and table."""
    assets = {asset["asset_id"]: asset for asset in result["network"]["assets"]}
    rows = []
    for action in sorted(solution["actions"], key=lambda item: (item["start_window"], item["asset_id"])):
        asset = assets[action["asset_id"]]
        windows = range(action["start_window"], action["start_window"] + action["duration_windows"])
        last_window = windows[-1]
        rows.append(
            {
                "asset_id": asset["asset_id"],
                "connection": connection_label(result, asset),
                "repair": "Full (2 windows → ZK1)" if action["duration_windows"] == 2 else "Light (1 window → ZK2)",
                "start_window": action["start_window"],
                "duration_windows": action["duration_windows"],
                "shifts": " → ".join("night" if is_night(item) else "day" for item in windows),
                "start": window_start(result, action["start_window"]),
                "end": window_end(result, last_window),
                "condition_before": asset["condition"],
                "condition_after": target_condition(action["duration_windows"]),
                "cost": sum(window_cost(result, item) for item in windows),
                "status": _status(action, window) if window is not None else None,
            }
        )
    return rows


def condition_score_timeline(result: dict, solution: dict) -> list[float]:
    """Mean condition score at each window, plus one value after the horizon.

    The last value equals the solution's ``network_condition_score`` objective.
    """
    return [
        sum(CONDITION_SCORES[state["condition"]] for state in asset_states_at(result, solution, window).values())
        / len(result["network"]["assets"])
        for window in range(window_count_of(result) + 1)
    ]


def change_windows(result: dict, solution: dict) -> list[int]:
    """Windows in which a repair starts or a repaired connection reopens."""
    windows = set()
    for action in solution["actions"]:
        windows.add(action["start_window"])
        windows.add(action["start_window"] + action["duration_windows"])
    return sorted(window for window in windows if window < window_count_of(result))


def events_at(result: dict, solution: dict, window: int) -> list[dict]:
    """Repairs that start in ``window`` and connections that reopen in it."""
    assets = {asset["asset_id"]: asset for asset in result["network"]["assets"]}
    events = []
    for action in sorted(solution["actions"], key=lambda item: item["asset_id"]):
        asset = assets[action["asset_id"]]
        if action["start_window"] == window:
            events.append({"asset_id": asset["asset_id"], "connection": connection_label(result, asset), "event": "closes"})
        if action["start_window"] + action["duration_windows"] == window:
            events.append({"asset_id": asset["asset_id"], "connection": connection_label(result, asset), "event": "reopens"})
    return events
