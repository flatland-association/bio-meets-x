import argparse
import time
from pathlib import Path
from typing import Callable

import algorithm_stuff
from osm_extract import BoundingBox
from station_graph import StationGraph, build_station_graph_from_pbf, read_station_graph_csv


DATA_DIR = Path(r"C:\Users\sean\Desktop\flock_labs_data\BioX_data")
SWISS_EXAMPLE_PBF = DATA_DIR / "study_area.osm.pbf"
SWITZERLAND_PBF = DATA_DIR / "switzerland-exact.osm.pbf"
SWISS_EXAMPLE_OSMIUM = Path(
    r"C:\Users\sean\miniforge3\envs\osmium\Library\bin\osmium.exe"
)
SWISS_EXAMPLE_BBOX = BoundingBox(8.1886, 47.4019, 8.4214, 47.5094)

OUTPUT_ROOT = Path(__file__).resolve().parent / "output_data"
DEFAULT_GRAPH_CACHE = OUTPUT_ROOT / "graphs"
DEFAULT_NSGA2_OUTPUT = OUTPUT_ROOT / "nsga2"


def build_swiss_example_graph(
    source_pbf: str | Path | None = None,
    osmium: str | Path | None = None,
    bbox: BoundingBox | None = SWISS_EXAMPLE_BBOX,
) -> StationGraph:
    """Build a station graph from a PBF; bbox=None keeps the whole extract."""
    pbf_path = Path(source_pbf).expanduser().resolve() if source_pbf is not None else SWISS_EXAMPLE_PBF
    osmium_path = Path(osmium).expanduser().resolve() if osmium is not None else SWISS_EXAMPLE_OSMIUM
    return build_station_graph_from_pbf(
        pbf_path,
        bbox,
        osmium=osmium_path,
    )


def graph_cache_paths(label: str, cache_dir: str | Path) -> tuple[Path, Path, Path]:
    directory = Path(cache_dir).expanduser().resolve()
    return (
        directory / f"{label}_stations.csv",
        directory / f"{label}_connections.csv",
        directory / f"{label}_graph.png",
    )


def load_or_build_graph(
    label: str,
    cache_dir: str | Path,
    builder: Callable[[], StationGraph],
    *,
    rebuild: bool = False,
) -> StationGraph:
    """Read the cached graph CSVs for label, or build, cache and plot the graph."""
    stations_csv, connections_csv, plot_png = graph_cache_paths(label, cache_dir)
    if not rebuild and stations_csv.is_file() and connections_csv.is_file():
        return read_station_graph_csv(stations_csv, connections_csv)

    graph = builder()
    graph.write_stations_csv(stations_csv)
    graph.write_connections_csv(connections_csv)
    graph.write_networkx_plot(plot_png)
    return graph


def run_example(
    label: str,
    pbf: str | Path,
    bbox: BoundingBox | None,
    argv: list[str] | None = None,
    *,
    generations: int = 10,
    population_size: int = 20,
):
    """Shared entry point for the versionN_<size> modules.

    Returns (history_path, pareto_path), or None with --graph-only.
    """
    parser = argparse.ArgumentParser(description=f"Run NSGA-II rail maintenance scheduling ({label})")
    parser.add_argument("--pbf", type=Path, help="override the module's source PBF")
    parser.add_argument("--osmium", type=Path)
    parser.add_argument("--timescale", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=population_size)
    parser.add_argument("--generations", type=int, default=generations)
    parser.add_argument("--crossover-probability", type=float, default=0.6)
    parser.add_argument("--mutation-probability", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_NSGA2_OUTPUT)
    parser.add_argument("--graph-cache", type=Path, default=DEFAULT_GRAPH_CACHE)
    parser.add_argument("--rebuild-graph", action="store_true", help="ignore cached graph CSVs")
    parser.add_argument("--graph-only", action="store_true", help="build, cache and plot the graph, then stop")
    args = parser.parse_args(argv)

    source_pbf = args.pbf if args.pbf is not None else pbf
    graph_started = time.perf_counter()
    graph = load_or_build_graph(
        label,
        args.graph_cache,
        lambda: build_swiss_example_graph(source_pbf, args.osmium, bbox),
        rebuild=args.rebuild_graph,
    )
    graph_seconds = time.perf_counter() - graph_started
    stations_csv, connections_csv, plot_png = graph_cache_paths(label, args.graph_cache)

    print(f"Example: {label}")
    print(f"Area: {'whole extract (no bounding box)' if bbox is None else bbox}")
    print(f"Stations: {len(graph.stations)}")
    print(f"Connections (assets): {len(graph.edges)}")
    print(f"Graph seconds: {graph_seconds:.3f}")
    print(f"Graph CSVs: {stations_csv} | {connections_csv}")
    print(f"Graph plot: {plot_png}")
    if args.graph_only:
        return None

    conditions = algorithm_stuff.random_conditions_for_assets(graph.edges, args.seed)
    configuration = algorithm_stuff.AlgorithmConfiguration(
        pop_size=args.population_size,
        generations=args.generations,
        crossover_prob=args.crossover_probability,
        mutation_prob=args.mutation_probability,
        seed=args.seed,
    )
    algorithm = algorithm_stuff.NSGA2Algorithm(conditions, args.timescale, configuration)
    algorithm.run()
    history_path, pareto_path = algorithm.write_output(args.output, label)
    # The results viewer needs the network the matrix rows refer to (see src/nsga2_import.py).
    graph.write_stations_csv(args.output / f"stations_{label}.csv")
    graph.write_connections_csv(args.output / f"connections_{label}.csv")

    print(f"Population: {configuration.N}")
    print(f"Generations: {configuration.generations}")
    print(f"Timescale: {args.timescale}")
    print(f"Runtime seconds: {algorithm.runtime_seconds:.3f}")
    print(f"Final hypervolume: {algorithm.history[-1]['hypervolume']:.6g}")
    print(f"History: {history_path}")
    print(f"Pareto front: {pareto_path}")
    return history_path, pareto_path
