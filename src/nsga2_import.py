"""Convert an NSGA-II run of ``src.first_attempt`` into a viewer result file.

Inputs (as written by ``first_attempt`` and ``export_example_network``):
- ``nsga2_history.json``: configuration and the Pareto front of every generation;
  each member has ``fitness`` = (cost, network condition, expected concurrency)
  and a binary ``matrix`` of assets x 60 windows.
- ``stations.csv`` / ``connections.csv``: the station graph. Matrix row ``i``
  is the connection in row ``i`` of ``connections.csv``: the optimizer uses
  ``graph.edges`` and ``write_connections_csv`` writes the same edges, both
  sorted by station pair. The run stores no asset ids, so this is checked only
  indirectly (connections.csv must be sorted by station pair).

Repair model of ``first_attempt``: every repair window improves a connection by
one condition step. Consecutive repair windows are merged into one action.

The run does not store the initial conditions. They are recomputed with
``random_conditions_for_assets`` from the run's seed, and every converted
solution is re-evaluated: if any recomputed fitness differs from the stored
one (other seed, other number of connections), conversion fails instead of
showing a wrong picture.

Usage:
    python -m src.nsga2_import [--run-dir output_data/nsga2] [--network-dir output_data]
"""

import argparse
import csv
import json
from pathlib import Path

from src.first_attempt import ScheduleIndividual, random_conditions_for_assets
from src.result_view import CONDITIONS, SCHEMA_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_START_DATE = "2027-02-01"
DAY_COST = 1.0
NIGHT_COST = 1.5


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _actions_from_matrix(matrix: list[list[int]], asset_ids: list[str], conditions: list[int]) -> list[dict]:
    actions = []
    for asset_id, condition, row in zip(asset_ids, conditions, matrix, strict=True):
        window = 0
        while window < len(row):
            if not row[window]:
                window += 1
                continue
            start = window
            while window < len(row) and row[window]:
                window += 1
            condition = max(1, condition - (window - start))
            actions.append(
                {
                    "asset_id": asset_id,
                    "start_window": start,
                    "duration_windows": window - start,
                    "condition_after": CONDITIONS[condition - 1],
                }
            )
    return sorted(actions, key=lambda action: (action["start_window"], action["asset_id"]))


def build_result_from_nsga2(
    history_path: str | Path,
    stations_path: str | Path,
    connections_path: str | Path,
    *,
    generation: int = -1,
    all_members: bool = False,
    start_date: str = DEFAULT_START_DATE,
) -> dict:
    history = json.loads(Path(history_path).read_text(encoding="utf-8"))
    configuration = history["configuration"]
    stations = _read_csv(Path(stations_path))
    connections = _read_csv(Path(connections_path))
    timeslots = configuration["timeslots"]
    if timeslots % 2:
        raise ValueError("timeslots must be an even number of day/night windows")

    pareto = history["pareto_history"][generation]
    members = [member for member in pareto["members"] if member["fitness"]]
    if not members:
        raise ValueError(f"generation {pareto['generation']} has no evaluated Pareto members")

    pairs = [(connection["station_a"], connection["station_b"]) for connection in connections]
    if pairs != sorted(pairs) or any(a > b for a, b in pairs):
        raise ValueError(
            "connections.csv is not sorted by station pair, so its rows cannot be matched to the schedule rows"
        )

    asset_conditions = random_conditions_for_assets(range(len(connections)), configuration["seed"])
    initial = [condition.condition for condition in asset_conditions]
    asset_ids = [connection["asset_id"] for connection in connections]

    for member in members:
        if len(member["matrix"]) != len(connections):
            raise ValueError(
                f"schedule has {len(member['matrix'])} rows but connections.csv has {len(connections)} connections"
            )
        recomputed = ScheduleIndividual(asset_conditions, member["matrix"]).evaluate()
        if any(abs(a - b) > 1e-9 for a, b in zip(recomputed, member["fitness"], strict=True)):
            raise ValueError(
                "recomputed fitness does not match the stored fitness: the seed or the number of "
                "connections differs from the optimizer run"
            )

    # DEAP's Pareto front keeps every distinct schedule; many share the same objectives.
    groups: dict[tuple, list[dict]] = {}
    for member in members:
        groups.setdefault(tuple(member["fitness"]), []).append(member)
    chosen = (
        [(tuple(member["fitness"]), member, 1) for member in members]
        if all_members
        else [(fitness, group[0], len(group)) for fitness, group in groups.items()]
    )
    chosen.sort(key=lambda item: item[0])

    solutions = []
    for solution_id, (fitness, member, equivalent) in enumerate(chosen):
        cost, condition, concurrency = fitness
        solutions.append(
            {
                "id": solution_id,
                "objectives": {
                    "total_cost": cost,
                    "network_condition_score": round(condition, 6),
                    "expected_concurrency": round(concurrency, 6),
                },
                "equivalent_schedules": equivalent,
                "actions": _actions_from_matrix(member["matrix"], asset_ids, initial),
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "source": "nsga2",
            "generation": pareto["generation"],
            "configuration": configuration,
            "objective_labels": {
                "total_cost": "Total cost",
                "network_condition_score": "Condition score",
                "expected_concurrency": "Avg. repairs / window",
            },
            "note": (
                f"NSGA-II run (seed {configuration['seed']}, population {configuration['population_size']}, "
                f"{configuration['generations']} generations), Pareto front of generation {pareto['generation']}: "
                f"{len(members)} schedules with {len(groups)} distinct objective values"
                + (", one schedule shown per objective value." if not all_members else ".")
                + " Initial conditions were recomputed from the seed and checked against the stored fitness. "
                "Each repair window improves a connection by one condition step. "
                f"The run has no calendar; windows start on {start_date}."
            ),
        },
        "network": {
            "name": "Brugg–Baden (OSM)",
            "stations": [
                {
                    "station_id": station["station_id"],
                    "name": station["name"],
                    "lon": float(station["longitude"]),
                    "lat": float(station["latitude"]),
                }
                for station in stations
            ],
            "assets": [
                {
                    "asset_id": connection["asset_id"],
                    "station_a": connection["station_a"],
                    "station_b": connection["station_b"],
                    "distance_m": float(connection["distance_m"]),
                    "condition": CONDITIONS[condition - 1],
                }
                for connection, condition in zip(connections, initial, strict=True)
            ],
        },
        "horizon": {"start_date": start_date, "days": timeslots // 2, "day_cost": DAY_COST, "night_cost": NIGHT_COST},
        "solutions": solutions,
    }


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description="Convert an NSGA-II run into a viewer result file")
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "output_data" / "nsga2",
                        help="folder with nsga2_history.json; result.json is written here")
    parser.add_argument("--network-dir", type=Path, default=REPO_ROOT / "output_data",
                        help="folder with stations.csv and connections.csv")
    parser.add_argument("--generation", type=int, default=-1, help="Pareto front of this generation (default: last)")
    parser.add_argument("--all-members", action="store_true",
                        help="keep every schedule instead of one per distinct objective value")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    args = parser.parse_args(argv)

    result = build_result_from_nsga2(
        args.run_dir / "nsga2_history.json",
        args.network_dir / "stations.csv",
        args.network_dir / "connections.csv",
        generation=args.generation,
        all_members=args.all_members,
        start_date=args.start_date,
    )
    output = args.run_dir / "result.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['solutions'])} solutions for {len(result['network']['assets'])} connections to {output}")
    return output


if __name__ == "__main__":
    main()
