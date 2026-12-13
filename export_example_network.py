import argparse
from pathlib import Path

from src.example_network import build_swiss_example_graph


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the Swiss rail station example and export its data files."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output_data",
        help="Folder for the generated CSV and SVG files.",
    )
    parser.add_argument("--pbf", type=Path, help="Optional source PBF path.")
    parser.add_argument("--osmium", type=Path, help="Optional Osmium executable path.")
    args = parser.parse_args()

    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = build_swiss_example_graph(
        args.pbf,
        osmium=args.osmium,
    )

    stations_path = graph.write_stations_csv(output_dir / "stations.csv")
    connections_path = graph.write_connections_csv(output_dir / "connections.csv")
    plot_path = graph.write_networkx_plot(output_dir / "station_graph.png")

    print(f"Stations: {len(graph.stations)}")
    print(f"Direct rail connections: {len(graph.edges)}")
    print(f"Stations CSV: {stations_path}")
    print(f"Connections CSV: {connections_path}")
    print(f"Graph PNG: {plot_path}")


if __name__ == "__main__":
    main()
