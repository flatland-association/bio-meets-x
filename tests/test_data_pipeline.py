import csv
import io
import json

import pytest

from src.classes import ConditionState
from src.data_pipeline import (
    DEFAULT_CONDITION_PROBABILITIES,
    generate_condition_scenario,
    load_network_csv,
    load_network_json,
)


def test_load_network_from_json_preserves_topology_and_geometry():
    geometry = {
        "type": "LineString",
        "coordinates": [[-1.0, 51.0], [-1.1, 51.1]],
    }
    document = {
        "name": "pilot",
        "nodes": ["A", "B"],
        "assets": [
            {
                "asset_id": "track-1",
                "condition": "ZK3",
                "from_node": "A",
                "to_node": "B",
                "geometry": geometry,
            }
        ],
    }

    network = load_network_json(io.StringIO(json.dumps(document)))

    assert network.name == "pilot"
    assert network.nodes == ("A", "B")
    assert network.assets[0].condition is ConditionState.ZK3
    assert network.assets[0].geometry == geometry


def test_load_network_from_csv_infers_nodes_from_asset_endpoints():
    source = io.StringIO(
        "asset_id,condition,from_node,to_node\n"
        "track-1,ZK2,A,B\n"
        "track-2,ZK4,B,C\n"
    )

    network = load_network_csv(source, network_name="pilot")

    assert network.nodes == ("A", "B", "C")
    assert [asset.asset_type for asset in network.assets] == ["rail", "rail"]
    assert [asset.condition for asset in network.assets] == [
        ConditionState.ZK2,
        ConditionState.ZK4,
    ]


def test_load_network_from_csv_parses_optional_geojson_geometry():
    source = io.StringIO()
    writer = csv.writer(source)
    writer.writerow(["asset_id", "condition", "from_node", "to_node", "geometry"])
    writer.writerow(
        [
            "track-1",
            "ZK2",
            "A",
            "B",
            json.dumps({"type": "LineString", "coordinates": [[0, 0], [1, 1]]}),
        ]
    )
    source.seek(0)

    network = load_network_csv(source)

    assert network.assets[0].geometry["type"] == "LineString"


def test_csv_loader_rejects_missing_required_columns():
    source = io.StringIO("asset_id,from_node,to_node\ntrack-1,A,B\n")

    with pytest.raises(ValueError, match="condition"):
        load_network_csv(source)


def test_json_loader_rejects_duplicate_asset_ids():
    document = {
        "name": "pilot",
        "assets": [
            {"asset_id": "track-1", "condition": "ZK2"},
            {"asset_id": "track-1", "condition": "ZK4"},
        ],
    }

    with pytest.raises(ValueError, match="duplicate asset_id"):
        load_network_json(io.StringIO(json.dumps(document)))


def test_json_loader_rejects_unknown_topology_references():
    document = {
        "name": "pilot",
        "nodes": ["A", "B"],
        "assets": [
            {
                "asset_id": "track-1",
                "condition": "ZK2",
                "from_node": "A",
                "to_node": "missing",
            }
        ],
    }

    with pytest.raises(ValueError, match="unknown node"):
        load_network_json(io.StringIO(json.dumps(document)))


def test_condition_scenario_is_reproducible_and_preserves_asset_data():
    network = load_network_json(
        io.StringIO(
            json.dumps(
                {
                    "name": "pilot",
                    "nodes": ["A", "B"],
                    "assets": [
                        {
                            "asset_id": "track-1",
                            "condition": "ZK3",
                            "from_node": "A",
                            "to_node": "B",
                            "geometry": {
                                "type": "LineString",
                                "coordinates": [[0, 0], [1, 1]],
                            },
                        },
                        {"asset_id": "track-2", "condition": "ZK4"},
                    ],
                }
            )
        )
    )
    first = generate_condition_scenario(network, seed=42)
    second = generate_condition_scenario(network, seed=42)

    assert first == second
    assert [asset.asset_id for asset in first.assets] == ["track-1", "track-2"]
    assert first.assets[0].geometry == network.assets[0].geometry
    assert first.assets[0].from_node == "A"
    assert network.assets[0].condition is ConditionState.ZK3


def test_default_condition_probabilities_match_the_pilot_distribution():
    assert DEFAULT_CONDITION_PROBABILITIES == {
        ConditionState.ZK1: 0.25,
        ConditionState.ZK2: 0.4,
        ConditionState.ZK3: 0.17,
        ConditionState.ZK4: 0.14,
        ConditionState.ZK5: 0.04,
    }


def test_condition_scenario_rejects_probabilities_that_do_not_sum_to_one():
    network = load_network_json(
        io.StringIO(
            json.dumps(
                {"name": "pilot", "assets": [{"asset_id": "track-1", "condition": "ZK2"}]}
            )
        )
    )
    probabilities = {state: 0.1 for state in ConditionState}

    with pytest.raises(ValueError, match="sum to 1"):
        generate_condition_scenario(network, probabilities, seed=7)