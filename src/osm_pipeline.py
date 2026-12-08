import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO


@dataclass(frozen=True, slots=True)
class OsmRailFeature:
    geometry_type: str
    coordinates: tuple
    properties: dict


def _read_json(source: str | Path | IO[str]):
    if hasattr(source, "read"):
        return json.load(source)
    with open(source, "r", encoding="utf-8") as file:
        return json.load(file)


def load_rail_geojson(source: str | Path | IO[str]) -> tuple[OsmRailFeature, ...]:
    try:
        document = _read_json(source)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid GeoJSON: {error.msg}") from error

    if not isinstance(document, dict) or document.get("type") != "FeatureCollection":
        raise ValueError("GeoJSON must be a FeatureCollection")

    features = document.get("features")
    if not isinstance(features, list):
        raise ValueError("GeoJSON FeatureCollection must contain a features list")

    rail_features = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry")
        if geometry is None:
            raise ValueError("GeoJSON feature is missing geometry")

        geometry_type = geometry.get("type")
        if geometry_type not in ("LineString", "MultiLineString"):
            continue

        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list):
            raise ValueError("rail line geometry is missing coordinates")

        properties = feature.get("properties")
        if not isinstance(properties, dict):
            properties = {}

        if geometry_type == "LineString":
            normalized_coordinates = tuple(tuple(point) for point in coordinates)
        else:
            normalized_coordinates = tuple(
                tuple(tuple(point) for point in line) for line in coordinates
            )

        rail_features.append(
            OsmRailFeature(
                geometry_type=geometry_type,
                coordinates=normalized_coordinates,
                properties=dict(properties),
            )
        )

    return tuple(rail_features)
