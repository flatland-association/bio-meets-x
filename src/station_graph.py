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

try:
    from osm_extract import BoundingBox
except ModuleNotFoundError:  # imported as src.station_graph (results viewer, nsga2_import) without src/ on sys.path
    from src.osm_extract import BoundingBox


EARTH_RADIUS_METERS = 6_371_008.8
STATION_SNAP_RADIUS_METERS = 100.0
STATION_PUBLIC_TRANSPORT_VALUES = {"station", "stop_position"}
PLOT_LABEL_MAX_STATIONS = 150
RAIL_WAY_TYPES = ("rail", "narrow_gauge")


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

    def repair_cost(self, asset_cond, improvement):
        if improvement != 1: 
            raise ValueError("We haven't defined improvement rules yet!")
        return self.distance_m / 1000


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

    def write_networkx_plot(self, destination: str | Path, *, show_labels: bool | None = None) -> Path:
        """Draw the graph to a PNG; show_labels=None labels stations only for small graphs."""
        import networkx as nx
        from matplotlib.figure import Figure

        output = Path(destination).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        station_count = len(self.stations)
        if show_labels is None:
            show_labels = station_count <= PLOT_LABEL_MAX_STATIONS
        large = station_count > PLOT_LABEL_MAX_STATIONS
        huge = station_count > 1000

        network = self.to_networkx()
        center_latitude = (
            sum(station.latitude for station in self.stations) / station_count
            if self.stations
            else 0.0
        )
        center_longitude = (
            sum(station.longitude for station in self.stations) / station_count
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

        figure = Figure(figsize=(20, 14) if large else (13, 8), dpi=150)
        axis = figure.subplots()
        figure.patch.set_facecolor("#fbfcfc")
        axis.set_facecolor("#fbfcfc")

        nx.draw_networkx_edges(
            network,
            positions,
            ax=axis,
            edge_color="#657d80",
            width=0.6 if huge else 1.0 if large else 1.5,
            alpha=0.75,
        )
        nx.draw_networkx_nodes(
            network,
            positions,
            ax=axis,
            node_size=6 if huge else 20 if large else 70,
            node_color="#168b87",
            edgecolors="#075b66",
            linewidths=0.3 if huge else 1.0,
        )
        if show_labels:
            nx.draw_networkx_labels(
                network,
                positions,
                labels={station.station_id: station.name for station in self.stations},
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

        axis.set_title(f"{station_count} stations, {len(self.edges)} connections")
        axis.set_aspect("equal", adjustable="datalim")
        axis.set_xlabel("East-West offset from graph center (km)")
        axis.set_ylabel("North-South offset from graph center (km)")
        axis.grid(color="#dce4e5", linewidth=0.7, alpha=0.8)
        figure.tight_layout()
        figure.savefig(output, format="png", bbox_inches="tight", facecolor=figure.get_facecolor())
        return output


STATION_CSV_COLUMNS = ("station_id", "name", "longitude", "latitude", "osm_node_ids")
CONNECTION_CSV_COLUMNS = ("station_a", "station_b", "distance_m")


def _read_csv_rows(path: str | Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    source_path = Path(path).expanduser().resolve()
    with source_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = [column for column in required if column not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{source_path.name} is missing column(s): {', '.join(missing)}")
        return list(reader)


def read_station_graph_csv(stations_path: str | Path, connections_path: str | Path) -> StationGraph:
    """Load a graph written by write_stations_csv and write_connections_csv, keeping file order."""
    stations = tuple(
        Station(
            station_id=row["station_id"],
            name=row["name"],
            longitude=float(row["longitude"]),
            latitude=float(row["latitude"]),
            osm_node_ids=tuple(node for node in row["osm_node_ids"].split(";") if node),
        )
        for row in _read_csv_rows(stations_path, STATION_CSV_COLUMNS)
    )
    edges = tuple(
        StationConnection(
            station_a=row["station_a"],
            station_b=row["station_b"],
            distance_m=float(row["distance_m"]),
        )
        for row in _read_csv_rows(connections_path, CONNECTION_CSV_COLUMNS)
    )
    return StationGraph(stations=stations, edges=edges)


@dataclass(slots=True)
class _StationDraft:
    station_id: str
    name: str
    nodes: list[str] = field(default_factory=list)
    rail_node_ids: set[str] = field(default_factory=set)
    longitudes: list[float] = field(default_factory=list)
    latitudes: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _StopArea:
    """A public_transport=stop_area relation: OSM's grouping of one station's platforms."""

    relation_id: str
    uic_ref: str
    name: str
    member_node_ids: tuple[str, ...]

    @property
    def station_id(self) -> str:
        return f"uic:{self.uic_ref}" if self.uic_ref else f"stoparea:{self.relation_id}"


def _normalize_name(name: str) -> str:
    return " ".join(name.casefold().split())


def _stop_area_by_node(stop_areas: list[_StopArea]) -> dict[str, _StopArea]:
    """Assign each member node one stop_area: prefer one with a uic_ref, then the lowest relation id."""
    preference = sorted(stop_areas, key=lambda area: (not area.uic_ref, int(area.relation_id)))
    by_node: dict[str, _StopArea] = {}
    for area in preference:
        for node_id in area.member_node_ids:
            by_node.setdefault(node_id, area)
    return by_node


def _resolve_name_only_stations(
    station_drafts: dict[str, "_StationDraft"],
    station_nodes: list[tuple[str, str, tuple[float, float]]],
) -> list[tuple[str, str, tuple[float, float]]]:
    """Fold each name-only station into the single UIC station with the same name, if exactly one exists."""
    uic_by_name: dict[str, list[str]] = {}
    for draft in station_drafts.values():
        if draft.station_id.startswith("uic:"):
            uic_by_name.setdefault(_normalize_name(draft.name), []).append(draft.station_id)

    renamed: dict[str, str] = {}
    for station_id in [key for key in station_drafts if key.startswith("name:")]:
        matches = uic_by_name.get(station_id.removeprefix("name:"), [])
        if len(matches) != 1:
            continue
        source = station_drafts.pop(station_id)
        target = station_drafts[matches[0]]
        target.nodes.extend(source.nodes)
        target.longitudes.extend(source.longitudes)
        target.latitudes.extend(source.latitudes)
        target.rail_node_ids.update(source.rail_node_ids)
        renamed[station_id] = target.station_id

    return [(renamed.get(station_id, station_id), node_id, point) for station_id, node_id, point in station_nodes]


def _in_box(longitude: float, latitude: float, bbox: BoundingBox | None) -> bool:
    if bbox is None:
        return True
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
        return f"name:{_normalize_name(display_name)}", display_name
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


GRID_CELL_DEGREES = 0.01
METERS_PER_DEGREE_LATITUDE = math.radians(1) * EARTH_RADIUS_METERS


def _grid_cell(point: tuple[float, float], cell_deg: float = GRID_CELL_DEGREES) -> tuple[int, int]:
    return math.floor(point[0] / cell_deg), math.floor(point[1] / cell_deg)


def _segment_grid(
    segments: list[tuple[str, str, tuple[float, float], tuple[float, float]]],
    cell_deg: float = GRID_CELL_DEGREES,
    radius_m: float = STATION_SNAP_RADIUS_METERS,
) -> dict[tuple[int, int], list[int]]:
    """Map grid cells to the segments that could lie within radius_m of a point in that cell.

    Each segment is registered in every cell its lon/lat bounding box covers, after padding
    the box by the snap radius, so a point only needs to look up its own cell.
    """
    grid: dict[tuple[int, int], list[int]] = {}
    pad_lat = radius_m / METERS_PER_DEGREE_LATITUDE
    for index, (_, _, start, end) in enumerate(segments):
        max_abs_lat = min(max(abs(start[1]), abs(end[1])) + pad_lat, 89.0)
        pad_lon = pad_lat / math.cos(math.radians(max_abs_lat))
        min_x, min_y = _grid_cell((min(start[0], end[0]) - pad_lon, min(start[1], end[1]) - pad_lat), cell_deg)
        max_x, max_y = _grid_cell((max(start[0], end[0]) + pad_lon, max(start[1], end[1]) + pad_lat), cell_deg)
        for cell_x in range(min_x, max_x + 1):
            for cell_y in range(min_y, max_y + 1):
                grid.setdefault((cell_x, cell_y), []).append(index)
    return grid


def _read_osm_xml(source: str | Path | IO[str]):
    nodes: dict[str, tuple[float, float, dict[str, str]]] = {}
    ways: list[tuple[str, tuple[str, ...], bool]] = []
    stop_areas: list[_StopArea] = []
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
                if tags.get("railway") in RAIL_WAY_TYPES:
                    node_ids = tuple(ref for ref in (nd.get("ref") for nd in element.findall("nd")) if ref)
                    if len(node_ids) >= 2:
                        ways.append((element.get("id", ""), node_ids, tags.get("tunnel") == "yes"))
                element.clear()
            elif element.tag == "relation":
                tags = {tag.get("k", ""): tag.get("v", "") for tag in element.findall("tag")}
                relation_id = element.get("id", "")
                if tags.get("public_transport") == "stop_area" and relation_id:
                    uic_ref = tags.get("uic_ref", "").strip()
                    name = (tags.get("name") or tags.get("uic_name") or "").strip()
                    stop_areas.append(
                        _StopArea(
                            relation_id=relation_id,
                            uic_ref=uic_ref,
                            name=name or uic_ref or f"Stop area {relation_id}",
                            member_node_ids=tuple(
                                member.get("ref", "")
                                for member in element.findall("member")
                                if member.get("type") == "node" and member.get("ref")
                            ),
                        )
                    )
                element.clear()
    except (ET.ParseError, OSError, ValueError) as error:
        raise ValueError(f"could not parse OSM XML: {error}") from error
    return nodes, ways, stop_areas


def build_station_graph_from_xml(
    source: str | Path | IO[str],
    bbox: BoundingBox | None,
    stop_areas_source: str | Path | IO[str] | None = None,
) -> StationGraph:
    """Build a station graph from OSM XML.

    With a bbox, ways touching or crossing its boundary are excluded; with None, all are kept.
    Station identity comes from public_transport=stop_area relations where a node belongs to
    one (read from source and, if given, stop_areas_source), else from the node's own tags.
    Stations never snap onto a tunnel=yes way they are not part of.
    """
    osm_nodes, ways, stop_areas = _read_osm_xml(source)
    if stop_areas_source is not None:
        stop_areas = stop_areas + _read_osm_xml(stop_areas_source)[2]
    area_by_node = _stop_area_by_node(stop_areas)

    segments: list[tuple[str, str, tuple[float, float], tuple[float, float]]] = []
    segment_way: list[int] = []
    tunnel_way_nodes: dict[int, set[str]] = {}
    rail_node_coordinates: dict[str, tuple[float, float]] = {}
    for way_index, (_, node_ids, is_tunnel) in enumerate(ways):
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
            segment_way.append(way_index)
            rail_node_coordinates[first_id] = first_coordinate
            rail_node_coordinates[second_id] = second_coordinate
        if is_tunnel:
            tunnel_way_nodes[way_index] = set(node_ids)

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
        area = area_by_node.get(node_id)
        if area is not None:
            station_id, name = area.station_id, area.name
        station = station_drafts.setdefault(station_id, _StationDraft(station_id, name))
        if area is not None:
            station.name = area.name
        station.nodes.append(node_id)
        station.longitudes.append(longitude)
        station.latitudes.append(latitude)
        if node_id in rail_node_coordinates:
            station.rail_node_ids.add(node_id)
        nearby_station_nodes.append((station_id, node_id, (longitude, latitude)))

    nearby_station_nodes = _resolve_name_only_stations(station_drafts, nearby_station_nodes)

    segment_stations: dict[
        int,
        list[tuple[float, str, tuple[float, float]]],
    ] = {}
    segment_grid = _segment_grid(segments)
    for station_id, node_id, point in nearby_station_nodes:
        for segment_index in sorted(set(segment_grid.get(_grid_cell(point), ()))):
            tunnel_nodes = tunnel_way_nodes.get(segment_way[segment_index])
            if tunnel_nodes is not None and node_id not in tunnel_nodes:
                continue
            _, _, start, end = segments[segment_index]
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
    bbox: BoundingBox | None,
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
                "w/railway=narrow_gauge",
                "r/public_transport=stop_area",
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
