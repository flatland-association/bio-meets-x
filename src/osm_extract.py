"""Extract smaller, reference-complete OSM PBFs containing railway=rail ways.

Example:
    python osm_extract.py switzerland.osm.pbf \
        --bbox 8.18 47.47 8.25 47.52 --output brugg.osm.pbf

Batch cases can be provided as JSON mapping names to west/south/east/north:
    {"brugg": [8.18, 47.47, 8.25, 47.52]}
"""

import argparse
import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class BoundingBox:
    west: float
    south: float
    east: float
    north: float

    def __post_init__(self):
        coordinates = (self.west, self.south, self.east, self.north)
        if any(isinstance(value, bool) or not isinstance(value, int | float) for value in coordinates):
            raise ValueError("bounding-box coordinates must be numbers")
        if any(not math.isfinite(value) for value in coordinates):
            raise ValueError("bounding-box coordinates must be finite")
        if not -180 <= self.west <= 180 or not -180 <= self.east <= 180:
            raise ValueError("longitude must be between -180 and 180")
        if not -90 <= self.south <= 90 or not -90 <= self.north <= 90:
            raise ValueError("latitude must be between -90 and 90")
        if self.west >= self.east:
            raise ValueError("west must be less than east")
        if self.south >= self.north:
            raise ValueError("south must be less than north")

    @property
    def osmium_argument(self) -> str:
        return ",".join(_format_coordinate(value) for value in (self.west, self.south, self.east, self.north))


def _format_coordinate(value: float) -> str:
    return format(value, ".15g")


def extract_osm_bbox(
    source_pbf: str | Path,
    output_pbf: str | Path,
    bbox: BoundingBox,
    *,
    osmium: str | Path = "osmium",
    runner: Callable[..., object] = subprocess.run,
) -> Path:
    """Extract rail ways within one bounding box into a rail-only PBF."""
    source = Path(source_pbf).expanduser().resolve()
    output = Path(output_pbf).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"source PBF does not exist: {source}")
    if source == output:
        raise ValueError("source and output PBF paths must be different")
    if output.suffix.lower() != ".pbf":
        raise ValueError("output file must use the .pbf extension")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="osm-extract-", dir=output.parent) as temp_dir:
        intermediate = Path(temp_dir) / "bbox.osm.pbf"
        extract_command = [
            str(osmium),
            "extract",
            "-b",
            bbox.osmium_argument,
            "--strategy=complete_ways",
            str(source),
            "-o",
            str(intermediate),
        ]
        runner(extract_command, check=True)

        filter_command = [
            str(osmium),
            "tags-filter",
            str(intermediate),
            "w/railway=rail",
            "-o",
            str(output),
        ]
        runner(filter_command, check=True)
    return output


def extract_osm_cases(
    source_pbf: str | Path,
    output_directory: str | Path,
    cases: Mapping[str, BoundingBox],
    *,
    osmium: str | Path = "osmium",
    runner: Callable[..., object] = subprocess.run,
) -> dict[str, Path]:
    """Create one PBF per named bounding box."""
    if not cases:
        raise ValueError("at least one named case is required")

    output_root = Path(output_directory).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, bbox in cases.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"invalid case name: {name!r}")
        if not isinstance(bbox, BoundingBox):
            raise TypeError(f"case {name!r} must use a BoundingBox")
        output_path = output_root / f"{name}.osm.pbf"
        results[name] = extract_osm_bbox(
            source_pbf,
            output_path,
            bbox,
            osmium=osmium,
            runner=runner,
        )
    return results


def _load_cases(path: str | Path) -> dict[str, BoundingBox]:
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid cases JSON: {error.msg}") from error
    if not isinstance(data, dict):
        raise ValueError("cases JSON must be an object mapping names to bounding boxes")

    cases = {}
    for name, coordinates in data.items():
        if not isinstance(coordinates, list) or len(coordinates) != 4:
            raise ValueError(f"case {name!r} must contain four coordinates")
        cases[name] = BoundingBox(*coordinates)
    return cases


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pbf", help="path to the source OSM PBF")
    parser.add_argument("--osmium", default="osmium", help="Osmium executable or full path")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="one bounding box in longitude/latitude order",
    )
    mode.add_argument("--cases-json", help="JSON file mapping case names to four coordinates")
    parser.add_argument("--output", help="output PBF path for --bbox")
    parser.add_argument("--output-dir", help="directory for --cases-json outputs")
    arguments = parser.parse_args(argv)

    if arguments.bbox:
        if not arguments.output:
            parser.error("--output is required with --bbox")
        result = extract_osm_bbox(
            arguments.source_pbf,
            arguments.output,
            BoundingBox(*arguments.bbox),
            osmium=arguments.osmium,
        )
        print(f"Created {result}")
        return 0

    if not arguments.output_dir:
        parser.error("--output-dir is required with --cases-json")
    results = extract_osm_cases(
        arguments.source_pbf,
        arguments.output_dir,
        _load_cases(arguments.cases_json),
        osmium=arguments.osmium,
    )
    for name, path in results.items():
        print(f"Created {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
