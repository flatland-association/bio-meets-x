import pytest

from src.classes import Asset, ConditionState, Network


def test_condition_states_are_ordered_from_best_to_worst():
    assert [state.value for state in ConditionState] == [1, 2, 3, 4, 5]
    assert ConditionState.ZK1 < ConditionState.ZK2 < ConditionState.ZK3
    assert ConditionState.ZK3 < ConditionState.ZK4 < ConditionState.ZK5


def test_asset_defaults_to_rail_and_allows_future_asset_types():
    rail = Asset("track-1", ConditionState.ZK3)
    switch = Asset("switch-1", ConditionState.ZK4, asset_type="switch")

    assert rail.asset_type == "rail"
    assert rail.condition is ConditionState.ZK3
    assert switch.asset_type == "switch"


@pytest.mark.parametrize("asset_id", ["", "   "])
def test_asset_requires_a_non_empty_identifier(asset_id):
    with pytest.raises(ValueError, match="asset_id"):
        Asset(asset_id, ConditionState.ZK2)


def test_asset_requires_a_condition_state():
    with pytest.raises(TypeError, match="ConditionState"):
        Asset("track-1", "ZK2")


def test_network_rejects_duplicate_asset_ids():
    assets = (
        Asset("track-1", ConditionState.ZK3),
        Asset("track-1", ConditionState.ZK4),
    )

    with pytest.raises(ValueError, match="duplicate asset_id"):
        Network("pilot", assets=assets)


def test_network_validates_asset_endpoints_against_nodes():
    asset = Asset(
        "track-1",
        ConditionState.ZK3,
        from_node="A",
        to_node="missing",
    )

    with pytest.raises(ValueError, match="unknown node"):
        Network("pilot", nodes=("A", "B"), assets=(asset,))


def test_network_accepts_a_topologically_connected_rail_asset():
    asset = Asset(
        "track-1",
        ConditionState.ZK3,
        from_node="A",
        to_node="B",
    )
    network = Network("pilot", nodes=("A", "B"), assets=(asset,))

    assert network.assets == (asset,)