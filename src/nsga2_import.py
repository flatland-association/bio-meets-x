"""Convert an NSGA-II run of ``src/version1_*.py`` into a viewer result file.

Inputs (as written by ``example_network.run_example`` into its output folder; ``<v>`` is
the run's label, e.g. ``v1_small``):
- ``nsga2_history_<v>.json``: configuration and the Pareto front of every
  generation (a crowding-distance sample, complete for the last generation); each member has ``fitness`` = (cost, network condition, expected
  concurrency) and a binary ``matrix`` of assets x ``timeslots`` windows.
- ``stations_<v>.csv`` / ``connections_<v>.csv``: the station graph. Matrix row
  ``i`` is the connection in row ``i`` of the connections file: the optimizer uses
  ``graph.edges`` and ``write_connections_csv`` writes the same edges, both
  sorted by station pair. The run stores no asset ids, so this is checked only
  indirectly (the connections file must be sorted by station pair).

Runs without a suffix (``nsga2_history.json``) are read too; their network files
are looked up in ``--network-dir``.

Repair model of ``src.algorithm_stuff``: every repair window improves a
connection by one condition step. Consecutive repair windows are merged into one
action.

The run does not store the initial conditions. They are recomputed with
``random_conditions_for_assets`` from the run's seed and condition weights, and
every converted solution is re-evaluated: if any recomputed fitness differs from
the stored one (other seed, other weights, other number of connections),
conversion fails instead of showing a wrong picture.

Usage:
    python -m src.nsga2_import [--run-dir output_data/nsga2] [--version V] [--network-dir output_data]
"""

import argparse
import csv
import json
from pathlib import Path

from src.algorithm_stuff import (
    DEFAULT_TIMESLOTS,
    ScheduleIndividual,
    random_conditions_for_assets,
    validate_condition_weights,
)
from src.result_view import CONDITIONS, SCHEMA_VERSION
from src.station_graph import read_station_graph_csv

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
    timeslots = configuration.get("timeslots", DEFAULT_TIMESLOTS)
    # JSON turns the integer state keys into strings.
    weights = validate_condition_weights(
        {int(state): value for state, value in configuration["condition_weights"].items()}
        if "condition_weights" in configuration
        else None
    )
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

    # The optimizer's assets are the graph's connections; each knows its own repair cost.
    graph = read_station_graph_csv(stations_path, connections_path)
    asset_conditions = random_conditions_for_assets(graph.edges, configuration["seed"], weights)
    initial = [condition.condition for condition in asset_conditions]
    asset_ids = [connection["asset_id"] for connection in connections]

    for member in members:
        if len(member["matrix"]) != len(connections):
            raise ValueError(
                f"schedule has {len(member['matrix'])} rows but connections.csv has {len(connections)} connections"
            )
        recomputed = ScheduleIndividual(asset_conditions, member["matrix"], timeslots).evaluate()
        if any(abs(a - b) > 1e-9 for a, b in zip(recomputed, member["fitness"], strict=True)):
            raise ValueError(
                "recomputed fitness does not match the stored fitness: the seed, the condition weights or "
                "the number of connections differs from the optimizer run"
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
                "Each repair window improves a connection by one condition step and costs the connection's "
                "repair cost (StationConnection.repair_cost, distance-based) times the day/night window weight. "
                f"The run has no calendar; windows start on {start_date}."
            ),
        },
        "network": {
            "name": f"OSM station graph ({len(stations)} stations, {len(connections)} connections)",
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
        "horizon": {
            "start_date": start_date,
            "days": timeslots // 2,
            "day_cost": DAY_COST,
            "night_cost": NIGHT_COST,
            "condition_scores": {CONDITIONS[state - 1]: score for state, score in sorted(weights.items())},
        },
        "solutions": solutions,
    }


def find_run(run_dir: Path, version: str | None, network_dir: Path) -> tuple[Path, Path, Path, str]:
    """History, stations and connections files of one run, and its suffix ("" or "_<v>")."""
    if version is None:
        if (run_dir / "nsga2_history.json").exists():
            version = ""
        else:
            found = sorted(path.stem.removeprefix("nsga2_history_") for path in run_dir.glob("nsga2_history_*.json"))
            if len(found) != 1:
                raise SystemExit(
                    f"{run_dir} holds {len(found)} versioned runs ({', '.join(found) or 'none'}): pick one with --version"
                )
            version = found[0]
    suffix = f"_{version}" if version else ""
    history = run_dir / f"nsga2_history{suffix}.json"
    if not history.exists():
        raise SystemExit(f"{history} does not exist")
    network = run_dir if suffix else network_dir
    return history, network / f"stations{suffix}.csv", network / f"connections{suffix}.csv", suffix


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description="Convert an NSGA-II run into a viewer result file")
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "output_data" / "nsga2",
                        help="output folder of the version1_* run; result[_<v>].json is written here")
    parser.add_argument("--version", help="run suffix <v> of nsga2_history_<v>.json (default: the only run in --run-dir)")
    parser.add_argument("--network-dir", type=Path, default=REPO_ROOT / "output_data",
                        help="folder with stations.csv and connections.csv, for runs without a suffix")
    parser.add_argument("--generation", type=int, default=-1, help="Pareto front of this generation (default: last)")
    parser.add_argument("--all-members", action="store_true",
                        help="keep every schedule instead of one per distinct objective value")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    args = parser.parse_args(argv)

    history, stations, connections, suffix = find_run(args.run_dir, args.version, args.network_dir)
    result = build_result_from_nsga2(
        history,
        stations,
        connections,
        generation=args.generation,
        all_members=args.all_members,
        start_date=args.start_date,
    )
    output = args.run_dir / f"result{suffix}.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['solutions'])} solutions for {len(result['network']['assets'])} connections to {output}")
    return output


if __name__ == "__main__":
    main()
