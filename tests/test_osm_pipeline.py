import io
import json

import pytest

from src.osm_pipeline import load_rail_geojson


def test_loader_returns_only_line_features():
    document = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[8.2, 47.4], [8.3, 47.5]],
                },
                "properties": {"railway": "rail", "name": "Test rail"},
            },
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[8.2, 47.4], [8.3, 47.5]],
                },
                "properties": {"highway": "primary", "name": "Not rail"},
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [8.25, 47.45]},
                "properties": {"railway": "station", "name": "Test station"},
            },
        ],
    }

    features = load_rail_geojson(io.StringIO(json.dumps(document)))

    assert len(features) == 2
    assert features[0].geometry_type == "LineString"
    assert features[0].coordinates == ((8.2, 47.4), (8.3, 47.5))
    assert features[0].properties["railway"] == "rail"
    assert features[1].properties["highway"] == "primary"


def test_loader_rejects_non_feature_collection():
    with pytest.raises(ValueError, match="FeatureCollection"):
        load_rail_geojson(io.StringIO(json.dumps({"type": "Feature", "properties": {}})))


def test_loader_rejects_missing_geometry():
    document = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"railway": "rail"}}],
    }

    with pytest.raises(ValueError, match="geometry"):
        load_rail_geojson(io.StringIO(json.dumps(document)))


def test_loader_accepts_multiline_geometry():
    document = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "MultiLineString",
                    "coordinates": [[[8.2, 47.4], [8.3, 47.5]]],
                },
                "properties": {"railway": "rail"},
            }
        ],
    }

    features = load_rail_geojson(io.StringIO(json.dumps(document)))

    assert len(features) == 1
    assert features[0].geometry_type == "MultiLineString"
