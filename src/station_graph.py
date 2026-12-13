"""Build a station graph from OSM rail infrastructure."""

import csv
import heapq
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Callable

from osm_extract import BoundingBox


EARTH_RADIUS_METERS = 6_371_008.8
STATION_SNAP_RADIUS_METERS = 100.0
STATION_PUBLIC_TRANSPORT_VALUES = {"station", "stop_position"}


@dataclass(frozen=True, slots=True)
class Station:
    station_id: str
    name: str
    longitude: float
    latitude: float
    osm_node_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StationConnection:
    station_a: str
    station_b: str
    distance_m: float

    def __post_init__(self):
        if self.station_a == self.station_b:
            raise ValueError("a station connection cannot be a self-edge")
        if not math.isfinite(self.distance_m) or self.distance_m <= 0:
            raise ValueError("connection distance must be finite and positive")


@dataclass(frozen=True, slots=True)
class StationGraph:
    stations: tuple[Station, ...]
    edges: tuple[StationConnection, ...]

    def __post_init__(self):
        station_ids = {station.station_id for station in self.stations}
        if len(station_ids) != len(self.stations):
            raise ValueError("duplicate station_id")
        pairs = set()
        for edge in self.edges:
            if edge.station_a not in station_ids or edge.station_b not in station_ids:
                raise ValueError("connection references an unknown station")
            pair = frozenset((edge.station_a, edge.station_b))
            if pair in pairs:
                raise ValueError("duplicate connection between stations")
            pairs.add(pair)

    def write_stations_csv(self, destination: str | Path) -> Path:
        output = Path(destination).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ("station_id", "name", "longitude", "latitude", "osm_node_ids")
        with output.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for station in sorted(self.stations, key=lambda item: item.station_id):
                writer.writerow(
                    {
                        "station_id": station.station_id,
                        "name": station.name,
                        "longitude": station.longitude,
                        "latitude": station.latitude,
                        "osm_node_ids": ";".join(station.osm_node_ids),
                    }
                )
        return output

    def write_connections_csv(self, destination: str | Path) -> Path:
        output = Path(destination).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ("asset_id", "station_a", "station_b", "distance_m")
        ordered_edges = sorted(
            self.edges,
            key=lambda edge: tuple(sorted((edge.station_a, edge.station_b))),
        )
        with output.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for index, edge in enumerate(ordered_edges, start=1):
                station_a, station_b = sorted((edge.station_a, edge.station_b))
                writer.writerow(
                    {
                        "asset_id": f"rail-segment-{index}",
                        "station_a": station_a,
                        "station_b": station_b,
                        "distance_m": edge.distance_m,
                    }
                )
        return output

    def to_networkx(self):
        import networkx as nx

        network = nx.Graph()
        for station in sorted(self.stations, key=lambda item: item.station_id):
            network.add_node(
                station.station_id,
                name=station.name,
                longitude=station.longitude,
                latitude=station.latitude,
                osm_node_ids=station.osm_node_ids,
            )
        for edge in sorted(
            self.edges,
            key=lambda item: tuple(sorted((item.station_a, item.station_b))),
        ):
            network.add_edge(
                edge.station_a,
                edge.station_b,
                distance_m=edge.distance_m,
            )
        return network

    def write_networkx_plot(self, destination: str | Path) -> Path:
        import matplotlib.pyplot as plt

        output = Path(destination).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        network = self.to_networkx()
        center_latitude = (
            sum(station.latitude for station in self.stations) / len(self.stations)
            if self.stations
            else 0.0
        )
        center_longitude = (
            sum(station.longitude for station in self.stations) / len(self.stations)
            if self.stations
            else 0.0
        )
        longitude_scale = math.cos(math.radians(center_latitude)) * 111.320
        positions = {
            station.station_id: (
                (station.longitude - center_longitude) * longitude_scale,
                (station.latitude - center_latitude) * 111.320,
            )
            for station in self.stations
        }
        labels = {
            station.station_id: station.name
            for station in self.stations
        }

        figure, axis = plt.subplots(figsize=(13, 8), dpi=150)
        figure.patch.set_facecolor("#fbfcfc")
        axis.set_facecolor("#fbfcfc")

        nx_network = network
        import networkx as nx

        nx.draw_networkx_edges(
            nx_network,
            positions,
            ax=axis,
            edge_color="#657d80",
            width=1.5,
            alpha=0.75,
        )
        nx.draw_networkx_nodes(
            nx_network,
            positions,
            ax=axis,
            node_size=70,
            node_color="#168b87",
            edgecolors="#075b66",
            linewidths=1.0,
        )
        nx.draw_networkx_labels(
            nx_network,
            positions,
            labels=labels,
            ax=axis,
            font_size=8,
            font_color="#19383c",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
        )

        axis.set_aspect("equal", adjustable="datalim")
        axis.set_xlabel("East-West offset from graph center (km)")
        axis.set_ylabel("North-South offset from graph center (km)")
        axis.grid(color="#dce4e5", linewidth=0.7, alpha=0.8)
        figure.tight_layout()
        figure.savefig(output, format="png", bbox_inches="tight", facecolor=figure.get_facecolor())
        plt.close(figure)
        return output


@dataclass(slots=True)
class _StationDraft:
    station_id: str
    name: str
    nodes: list[str] = field(default_factory=list)
    rail_node_ids: set[str] = field(default_factory=set)
    longitudes: list[float] = field(default_factory=list)
    latitudes: list[float] = field(default_factory=list)


def _in_box(longitude: float, latitude: float, bbox: BoundingBox) -> bool:
    return bbox.west < longitude < bbox.east and bbox.south < latitude < bbox.north


def _station_identity(
    node_id: str,
    tags: dict[str, str],
    *,
    is_rail_node: bool,
) -> tuple[str, str] | None:
    railway = tags.get("railway", "").casefold()
    public_transport = tags.get("public_transport", "").casefold()
    is_explicit_station = railway in {"station", "halt"}
    is_rail_stop = is_rail_node and (
        railway == "stop" or public_transport in STATION_PUBLIC_TRANSPORT_VALUES
    )
    if not is_explicit_station and not is_rail_stop:
        return None

    display_name = (tags.get("name") or tags.get("uic_name") or "").strip()
    uic_reference = tags.get("uic_ref", "").strip()
    if uic_reference:
        return f"uic:{uic_reference}", display_name or uic_reference
    if display_name:
        normalized_name = " ".join(display_name.casefold().split())
        return f"name:{normalized_name}", display_name
    return f"osm:{node_id}", f"Unnamed station {node_id}"


def _haversine_m(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, first)
    lon2, lat2 = map(math.radians, second)
    delta_lon = lon2 - lon1
    delta_lat = lat2 - lat1
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_METERS * math.asin(math.sqrt(min(1.0, value)))


def _project_point_to_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, tuple[float, float], float]:
    longitude, latitude = point
    latitude_radians = math.radians(latitude)
    longitude_scale = EARTH_RADIUS_METERS * max(abs(math.cos(latitude_radians)), 1e-12)
    latitude_scale = EARTH_RADIUS_METERS

    def local_xy(coordinate: tuple[float, float]) -> tuple[float, float]:
        return (
            math.radians(coordinate[0] - longitude) * longitude_scale,
            math.radians(coordinate[1] - latitude) * latitude_scale,
        )

    start_x, start_y = local_xy(start)
    end_x, end_y = local_xy(end)
    delta_x = end_x - start_x
    delta_y = end_y - start_y
    length_squared = delta_x * delta_x + delta_y * delta_y
    if length_squared == 0:
        return 0.0, start, math.hypot(start_x, start_y)

    fraction = min(
        1.0,
        max(0.0, -(start_x * delta_x + start_y * delta_y) / length_squared),
    )
    projected_x = start_x + fraction * delta_x
    projected_y = start_y + fraction * delta_y
    projected = (
        longitude + math.degrees(projected_x / longitude_scale),
        latitude + math.degrees(projected_y / latitude_scale),
    )
    return fraction, projected, math.hypot(projected_x, projected_y)


def _read_osm_xml(source: str | Path | IO[str]):
    nodes: dict[str, tuple[float, float, dict[str, str]]] = {}
    ways: list[tuple[str, tuple[str, ...]]] = []
    if hasattr(source, "read"):
        events = ET.iterparse(source, events=("end",))
    else:
        events = ET.iterparse(source, events=("end",))

    try:
        for _, element in events:
            if element.tag == "node":
                node_id = element.get("id")
                longitude = element.get("lon")
                latitude = element.get("lat")
                if node_id and longitude is not None and latitude is not None:
                    tags = {tag.get("k", ""): tag.get("v", "") for tag in element.findall("tag")}
                    nodes[node_id] = (float(longitude), float(latitude), tags)
                element.clear()
            elif element.tag == "way":
                tags = {tag.get("k", ""): tag.get("v", "") for tag in element.findall("tag")}
                if tags.get("railway") == "rail":
                    node_ids = tuple(ref for ref in (nd.get("ref") for nd in element.findall("nd")) if ref)
                    if len(node_ids) >= 2:
                        ways.append((element.get("id", ""), node_ids))
                element.clear()
    except (ET.ParseError, OSError, ValueError) as error:
        raise ValueError(f"could not parse OSM XML: {error}") from error
    return nodes, ways


def build_station_graph_from_xml(
    source: str | Path | IO[str],
    bbox: BoundingBox,
) -> StationGraph:
    """Build a station graph from OSM XML, excluding boundary-touching ways."""
    osm_nodes, ways = _read_osm_xml(source)
    segments: list[tuple[str, str, tuple[float, float], tuple[float, float]]] = []
    rail_node_coordinates: dict[str, tuple[float, float]] = {}
    for _, node_ids in ways:
        coordinates = []
        for node_id in node_ids:
            node = osm_nodes.get(node_id)
            if node is None:
                coordinates = []
                break
            longitude, latitude, _ = node
            coordinates.append((longitude, latitude))

        if len(coordinates) != len(node_ids) or not all(
            _in_box(longitude, latitude, bbox) for longitude, latitude in coordinates
        ):
            continue

        for first_id, second_id, first_coordinate, second_coordinate in zip(
            node_ids[:-1],
            node_ids[1:],
            coordinates[:-1],
            coordinates[1:],
            strict=True,
        ):
            if _haversine_m(first_coordinate, second_coordinate) <= 0:
                continue
            segments.append((first_id, second_id, first_coordinate, second_coordinate))
            rail_node_coordinates[first_id] = first_coordinate
            rail_node_coordinates[second_id] = second_coordinate

    station_drafts: dict[str, _StationDraft] = {}
    nearby_station_nodes: list[tuple[str, str, tuple[float, float]]] = []
    for node_id, (longitude, latitude, tags) in osm_nodes.items():
        if not _in_box(longitude, latitude, bbox):
            continue
        identity = _station_identity(
            node_id,
            tags,
                is_rail_node=node_id in rail_node_coordinates,
        )
        if identity is None:
            continue
        station_id, name = identity
        station = station_drafts.setdefault(station_id, _StationDraft(station_id, name))
        station.nodes.append(node_id)
        station.longitudes.append(longitude)
        station.latitudes.append(latitude)
        if node_id in rail_node_coordinates:
            station.rail_node_ids.add(node_id)
        nearby_station_nodes.append((station_id, node_id, (longitude, latitude)))

    segment_stations: dict[
        int,
        list[tuple[float, str, tuple[float, float]]],
    ] = {}
    for station_id, node_id, point in nearby_station_nodes:
        for segment_index, (_, _, start, end) in enumerate(segments):
            fraction, projected, distance = _project_point_to_segment(point, start, end)
            if distance > STATION_SNAP_RADIUS_METERS:
                continue

            first_id, second_id, _, _ = segments[segment_index]
            if fraction <= 1e-8:
                attachment_id = first_id
            elif fraction >= 1 - 1e-8:
                attachment_id = second_id
            else:
                attachment_id = f"station-snap:{segment_index}:{station_id}:{fraction:.8f}"
                segment_stations.setdefault(segment_index, []).append(
                    (fraction, attachment_id, projected)
                )
                rail_node_coordinates[attachment_id] = projected
            station_drafts[station_id].rail_node_ids.add(attachment_id)

    adjacency: dict[str, list[tuple[str, float]]] = {}
    for segment_index, (first_id, second_id, first_coordinate, second_coordinate) in enumerate(segments):
        ordered_nodes = [
            (0.0, first_id, first_coordinate),
            *sorted(segment_stations.get(segment_index, ())),
            (1.0, second_id, second_coordinate),
        ]
        for (_, left_id, left_coordinate), (_, right_id, right_coordinate) in zip(
            ordered_nodes[:-1],
            ordered_nodes[1:],
            strict=True,
        ):
            distance = _haversine_m(left_coordinate, right_coordinate)
            if distance <= 0:
                continue
            adjacency.setdefault(left_id, []).append((right_id, distance))
            adjacency.setdefault(right_id, []).append((left_id, distance))

    station_by_node: dict[str, set[str]] = {}
    for station in station_drafts.values():
        for node_id in station.rail_node_ids:
            station_by_node.setdefault(node_id, set()).add(station.station_id)

    shortest_connections: dict[frozenset[str], float] = {}

    for origin, station in station_drafts.items():
        origin_nodes = station.rail_node_ids
        if not origin_nodes:
            continue

        distances = {node_id: 0.0 for node_id in origin_nodes}
        queue = [(0.0, node_id) for node_id in origin_nodes]
        heapq.heapify(queue)
        while queue:
            distance, node_id = heapq.heappop(queue)
            if distance != distances.get(node_id):
                continue

            reached_stations = station_by_node.get(node_id, set()) - {origin}
            if reached_stations:
                for reached_station in reached_stations:
                    if distance <= 0:
                        continue
                    pair = frozenset((origin, reached_station))
                    previous = shortest_connections.get(pair)
                    if previous is None or distance < previous:
                        shortest_connections[pair] = distance
                continue

            for next_node, segment_distance in adjacency.get(node_id, ()):
                candidate = distance + segment_distance
                if candidate < distances.get(next_node, math.inf):
                    distances[next_node] = candidate
                    heapq.heappush(queue, (candidate, next_node))

    stations = tuple(
        Station(
            station_id=station.station_id,
            name=station.name,
            longitude=sum(station.longitudes) / len(station.longitudes),
            latitude=sum(station.latitudes) / len(station.latitudes),
            osm_node_ids=tuple(sorted(station.nodes, key=int)),
        )
        for station in sorted(station_drafts.values(), key=lambda value: value.station_id)
    )
    edges = tuple(
        StationConnection(station_a=pair_a, station_b=pair_b, distance_m=distance)
        for (pair_a, pair_b), distance in sorted(
            ((tuple(sorted(pair)), distance) for pair, distance in shortest_connections.items())
        )
    )
    return StationGraph(stations=stations, edges=edges)


def build_station_graph_from_pbf(
    source_pbf: str | Path,
    bbox: BoundingBox,
    *,
    osmium: str | Path = "osmium",
    runner: Callable[..., object] = subprocess.run,
) -> StationGraph:
    """Filter an OSM PBF for rail and station nodes, then build the graph."""
    source = Path(source_pbf).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"source PBF does not exist: {source}")

    with tempfile.TemporaryDirectory(prefix="station-graph-") as temp_dir:
        filtered_pbf = Path(temp_dir) / "rail-and-stations.osm.pbf"
        xml_path = Path(temp_dir) / "rail-and-stations.osm"
        runner(
            [
                str(osmium),
                "tags-filter",
                str(source),
                "w/railway=rail",
                "n/railway=station,halt,stop",
                "n/public_transport=station,stop_position",
                "-o",
                str(filtered_pbf),
            ],
            check=True,
        )
        runner(
            [
                str(osmium),
                "cat",
                str(filtered_pbf),
                "-f",
                "osm",
                "-o",
                str(xml_path),
            ],
            check=True,
        )
        return build_station_graph_from_xml(xml_path, bbox)
