import pytest

from src.classes import Asset, ConditionState, Network
from src.scheduling import MaintenancePolicy, RepairAction, Schedule, evaluate_schedule


def make_network(*conditions):
    assets = tuple(
        Asset(f"track-{index}", condition)
        for index, condition in enumerate(conditions)
    )
    return Network("pilot", assets=assets)


def test_day_and_night_repairs_have_different_costs():
    network = make_network(ConditionState.ZK4)

    day = evaluate_schedule(
        network,
        Schedule((RepairAction("track-0", start_window=0, duration_windows=1),)),
    )
    night = evaluate_schedule(
        network,
        Schedule((RepairAction("track-0", start_window=1, duration_windows=1),)),
    )

    assert day.total_cost == 1
    assert night.total_cost == 1.5


def test_one_window_repair_targets_zk2():
    network = make_network(ConditionState.ZK5)
    schedule = Schedule((RepairAction("track-0", 0, 1),))

    metrics = evaluate_schedule(network, schedule)

    assert metrics.final_conditions["track-0"] is ConditionState.ZK2


def test_two_adjacent_windows_can_cross_midnight_and_target_zk1():
    network = make_network(ConditionState.ZK5)
    schedule = Schedule((RepairAction("track-0", 1, 2),))

    metrics = evaluate_schedule(network, schedule)

    assert metrics.total_cost == 2.5
    assert metrics.final_conditions["track-0"] is ConditionState.ZK1
    assert metrics.peak_repairs_per_window == 1


def test_network_condition_score_uses_fixed_zk_scores_and_asset_proportions():
    network = make_network(
        ConditionState.ZK1,
        ConditionState.ZK2,
        ConditionState.ZK3,
        ConditionState.ZK4,
        ConditionState.ZK5,
    )
    schedule = Schedule(())

    metrics = evaluate_schedule(network, schedule)

    assert metrics.network_condition_score == pytest.approx((1.5 + 2.5 + 3.5 + 4.5 + 5) / 5)


def test_disruption_objective_is_peak_number_of_active_repairs():
    network = make_network(
        ConditionState.ZK5,
        ConditionState.ZK4,
        ConditionState.ZK3,
    )
    schedule = Schedule(
        (
            RepairAction("track-0", 0, 2),
            RepairAction("track-1", 1, 1),
            RepairAction("track-2", 2, 1),
        )
    )

    metrics = evaluate_schedule(network, schedule)

    assert metrics.peak_repairs_per_window == 2


def test_schedule_rejects_repair_outside_horizon():
    network = make_network(ConditionState.ZK5)
    schedule = Schedule((RepairAction("track-0", 59, 2),))

    with pytest.raises(ValueError, match="horizon"):
        evaluate_schedule(network, schedule)


def test_schedule_rejects_an_action_that_does_not_improve_condition():
    network = make_network(ConditionState.ZK1)
    schedule = Schedule((RepairAction("track-0", 0, 1),))

    with pytest.raises(ValueError, match="improve"):
        evaluate_schedule(network, schedule)


def test_schedule_rejects_unknown_assets():
    network = make_network(ConditionState.ZK4)
    schedule = Schedule((RepairAction("missing", 0, 1),))

    with pytest.raises(ValueError, match="unknown asset"):
        evaluate_schedule(network, schedule)


def test_schedule_rejects_multiple_actions_for_one_asset():
    network = make_network(ConditionState.ZK5)
    schedule = Schedule(
        (
            RepairAction("track-0", 0, 1),
            RepairAction("track-0", 2, 1),
        )
    )

    with pytest.raises(ValueError, match="one repair action per asset"):
        evaluate_schedule(network, schedule)


def test_policy_can_configure_costs_and_horizon():
    network = make_network(ConditionState.ZK5)
    policy = MaintenancePolicy(horizon_days=1, day_cost=2, night_cost=3)
    schedule = Schedule((RepairAction("track-0", 0, 1),))

    metrics = evaluate_schedule(network, schedule, policy)

    assert metrics.total_cost == 2
    assert policy.window_count == 2