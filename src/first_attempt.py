import algorithm_stuff
import argparse
from pathlib import Path

def main(argv=None):
    parser = argparse.ArgumentParser(description="Run NSGA-II rail maintenance scheduling")
    parser.add_argument("--pbf", type=Path)
    parser.add_argument("--osmium", type=Path)
    parser.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    parser.add_argument("--timescale", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--crossover-probability", type=float, default=0.6)
    parser.add_argument("--mutation-probability", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output_data" / "nsga2",
    )
    args = parser.parse_args(argv)

    from example_network import build_swiss_example_graph
    coords = tuple(args.bbox)
    graph = build_swiss_example_graph(args.pbf, args.osmium, coords)
    conditions = algorithm_stuff.random_conditions_for_assets(graph.edges, args.seed)
    timescale = args.timescale

    configuration = algorithm_stuff.AlgorithmConfiguration(
        pop_size=args.population_size,
        generations=args.generations,
        crossover_prob=args.crossover_probability,
        mutation_prob=args.mutation_probability,
        seed=args.seed,
    )
    algorithm = algorithm_stuff.NSGA2Algorithm(conditions, timescale, configuration)
    algorithm.run()
    area = int((coords[2]-coords[0]) * (coords[3]-coords[1]) * 10000) #a quick versioning control - multiplying to avoid decimals
    history_path, pareto_path = algorithm.write_output(args.output, area)
    # The viewer needs the network the matrix rows refer to (see src/nsga2_import.py).
    graph.write_stations_csv(args.output / f"stations_{area}.csv")
    graph.write_connections_csv(args.output / f"connections_{area}.csv")

    print(f"Population: {configuration.N}")
    print(f"Generations: {configuration.generations}")
    print(f"Assets: {len(conditions)}")
    print(f"Timescale: {timescale}")
    print(f"Runtime seconds: {algorithm.runtime_seconds:.3f}")
    print(f"History: {history_path}")
    print(f"Pareto front: {pareto_path}")
    return history_path, pareto_path



if __name__ == "__main__":
    main()