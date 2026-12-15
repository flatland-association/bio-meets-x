"""Write a sample optimizer result so the UI can be built before the optimizer exists.

What is real and what is not:
- Station names are real stations around Brugg/Baden (the Swiss example area),
  but coordinates are approximate and the connections are hand-picked, not
  extracted from OSM. Edge geometry is a straight line.
- Initial conditions come from ``generate_condition_scenario`` (seeded), with
  a deliberately worse distribution than the pilot default so that the sample
  shows every condition state and plenty of repairs.
- Solutions come from a seeded random search filtered to the Pareto front, a
  stand-in for NSGA-II. Objectives are computed with the real
  ``evaluate_schedule``, so the numbers are consistent with the domain code.

The output follows the result-file contract read by ``src.result_view``.

Usage:
    python generate_sample_result.py [--output sample_data/sample_result.json] [--seed 42]
"""

import argparse
import json
import math
import random
from datetime import date
from pathlib import Path

from src.classes import Asset, ConditionState, Network
from src.data_pipeline import generate_condition_scenario
from src.result_view import SCHEMA_VERSION
from src.scheduling import MaintenancePolicy, RepairAction, Schedule, evaluate_schedule


# (station_id, name, lon, lat) - approximate coordinates
STATIONS = (
    ("name:brugg ag", "Brugg AG", 8.2085, 47.4808),
    ("name:turgi", "Turgi", 8.2533, 47.4917),
    ("name:siggenthal-würenlingen", "Siggenthal-Würenlingen", 8.2410, 47.5180),
    ("name:baden", "Baden", 8.3076, 47.4763),
    ("name:wettingen", "Wettingen", 8.3236, 47.4598),
    ("name:würenlos", "Würenlos", 8.3627, 47.4425),
    ("name:neuenhof", "Neuenhof", 8.3270, 47.4500),
    ("name:killwangen-spreitenbach", "Killwangen-Spreitenbach", 8.3509, 47.4335),
    ("name:mellingen heitersberg", "Mellingen Heitersberg", 8.2884, 47.4166),
    ("name:othmarsingen", "Othmarsingen", 8.2183, 47.4044),
    ("name:lupfig", "Lupfig", 8.2048, 47.4434),
    ("name:schinznach-bad", "Schinznach-Bad", 8.1690, 47.4520),
    ("name:wildegg", "Wildegg", 8.1640, 47.4160),
)

CONNECTIONS = (
    ("name:brugg ag", "name:turgi"),
    ("name:turgi", "name:baden"),
    ("name:turgi", "name:siggenthal-würenlingen"),
    ("name:baden", "name:wettingen"),
    ("name:wettingen", "name:würenlos"),
    ("name:wettingen", "name:neuenhof"),
    ("name:neuenhof", "name:killwangen-spreitenbach"),
    ("name:killwangen-spreitenbach", "name:mellingen heitersberg"),
    ("name:mellingen heitersberg", "name:othmarsingen"),
    ("name:othmarsingen", "name:lupfig"),
    ("name:lupfig", "name:brugg ag"),
    ("name:brugg ag", "name:schinznach-bad"),
    ("name:schinznach-bad", "name:wildegg"),
    ("name:wildegg", "name:othmarsingen"),
)

# Rail routes are longer than the straight line between stations.
ROUTE_DETOUR_FACTOR = 1.15
# Worse than DEFAULT_CONDITION_PROBABILITIES on purpose, see module docstring.
SAMPLE_CONDITION_PROBABILITIES = {
    ConditionState.ZK1: 0.10,
    ConditionState.ZK2: 0.20,
    ConditionState.ZK3: 0.25,
    ConditionState.ZK4: 0.30,
    ConditionState.ZK5: 0.15,
}
CANDIDATES = 4000
MAX_SOLUTIONS = 15


def _haversine_m(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, first)
    lon2, lat2 = map(math.radians, second)
    value = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6_371_008.8 * math.asin(math.sqrt(min(1.0, value)))


def _random_schedule(network: Network, policy: MaintenancePolicy, rng: random.Random) -> Schedule:
    repair_probability = rng.random()
    actions = []
    for asset in network.assets:
        durations = []
        if asset.condition > ConditionState.ZK2:
            durations.append(1)
        if asset.condition > ConditionState.ZK1:
            durations.append(2)
        if not durations or rng.random() > repair_probability:
            continue
        duration = rng.choice(durations)
        start = rng.randrange(0, policy.window_count - duration + 1)
        actions.append(RepairAction(asset.asset_id, start, duration))
    return Schedule(tuple(actions))


def _dominates(first: tuple, second: tuple) -> bool:
    return all(a <= b for a, b in zip(first, second)) and any(a < b for a, b in zip(first, second))


def _pareto_front(candidates: list[tuple[tuple, Schedule]]) -> list[tuple[tuple, Schedule]]:
    unique: dict[tuple, Schedule] = {}
    for objectives, schedule in candidates:
        unique.setdefault(objectives, schedule)
    items = list(unique.items())
    return [
        (objectives, schedule)
        for objectives, schedule in items
        if not any(_dominates(other, objectives) for other, _ in items)
    ]


def build_sample_result(seed: int = 42, start_date: date = date(2027, 2, 1)) -> dict:
    coordinates = {station_id: (lon, lat) for station_id, _, lon, lat in STATIONS}
    template = Network(
        name="Brugg–Baden sample",
        nodes=tuple(station_id for station_id, *_ in STATIONS),
        assets=tuple(
            Asset(
                asset_id=f"rail-segment-{index}",
                condition=ConditionState.ZK1,
                from_node=station_a,
                to_node=station_b,
            )
            for index, (station_a, station_b) in enumerate(CONNECTIONS, start=1)
        ),
    )
    network = generate_condition_scenario(template, SAMPLE_CONDITION_PROBABILITIES, seed=seed)
    policy = MaintenancePolicy()

    rng = random.Random(seed)
    candidates = []
    for _ in range(CANDIDATES):
        schedule = _random_schedule(network, policy, rng)
        metrics = evaluate_schedule(network, schedule, policy)
        objectives = (
            metrics.total_cost,
            round(metrics.network_condition_score, 6),
            metrics.peak_repairs_per_window,
        )
        candidates.append((objectives, schedule))

    front = sorted(_pareto_front(candidates), key=lambda item: item[0])
    if len(front) > MAX_SOLUTIONS:
        step = (len(front) - 1) / (MAX_SOLUTIONS - 1)
        front = [front[round(index * step)] for index in range(MAX_SOLUTIONS)]

    solutions = []
    for solution_id, (_, schedule) in enumerate(front):
        metrics = evaluate_schedule(network, schedule, policy)
        solutions.append(
            {
                "id": solution_id,
                "objectives": {
                    "total_cost": metrics.total_cost,
                    "network_condition_score": round(metrics.network_condition_score, 4),
                    "peak_repairs_per_window": metrics.peak_repairs_per_window,
                },
                "actions": [
                    {
                        "asset_id": action.asset_id,
                        "start_window": action.start_window,
                        "duration_windows": action.duration_windows,
                        # Pilot rule from src.scheduling: 1 window -> ZK2, 2 adjacent windows -> ZK1.
                        "condition_after": "ZK1" if action.duration_windows == 2 else "ZK2",
                    }
                    for action in sorted(schedule.actions, key=lambda item: (item.start_window, item.asset_id))
                ],
                "final_conditions": {
                    asset_id: condition.name for asset_id, condition in sorted(metrics.final_conditions.items())
                },
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "source": "sample",
            "seed": seed,
            "condition_probabilities": {state.name: p for state, p in SAMPLE_CONDITION_PROBABILITIES.items()},
            "note": (
                "Sample data: approximate station coordinates, hand-picked connections, "
                "synthetic conditions (skewed worse than the pilot default), random-search Pareto front standing in for NSGA-II."
            ),
            "objective_labels": {
                "total_cost": "Total cost",
                "network_condition_score": "Condition score",
                "peak_repairs_per_window": "Peak repairs / window",
            },
        },
        "network": {
            "name": network.name,
            "stations": [
                {"station_id": station_id, "name": name, "lon": lon, "lat": lat}
                for station_id, name, lon, lat in STATIONS
            ],
            "assets": [
                {
                    "asset_id": asset.asset_id,
                    "station_a": asset.from_node,
                    "station_b": asset.to_node,
                    "distance_m": round(
                        _haversine_m(coordinates[asset.from_node], coordinates[asset.to_node])
                        * ROUTE_DETOUR_FACTOR,
                        1,
                    ),
                    "condition": asset.condition.name,
                    # [lon, lat] pairs; real data would carry the rail route here.
                    "geometry": [list(coordinates[asset.from_node]), list(coordinates[asset.to_node])],
                }
                for asset in network.assets
            ],
        },
        "horizon": {
            "start_date": start_date.isoformat(),
            "days": policy.horizon_days,
            "day_cost": policy.day_cost,
            "night_cost": policy.night_cost,
        },
        "solutions": solutions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_data" / "sample_result.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = build_sample_result(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['solutions'])} solutions for {len(result['network']['assets'])} connections to {args.output}")


if __name__ == "__main__":
    main()
