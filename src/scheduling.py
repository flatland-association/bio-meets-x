from dataclasses import dataclass

from src.classes import ConditionState, Network


@dataclass(frozen=True, slots=True)
class MaintenancePolicy:
    horizon_days: int = 30
    day_cost: float = 1.0
    night_cost: float = 1.5

    def __post_init__(self):
        if not isinstance(self.horizon_days, int) or self.horizon_days <= 0:
            raise ValueError("horizon_days must be a positive integer")
        if self.day_cost < 0 or self.night_cost < 0:
            raise ValueError("repair costs cannot be negative")

    @property
    def window_count(self) -> int:
        return self.horizon_days * 2


@dataclass(frozen=True, slots=True)
class RepairAction:
    asset_id: str
    start_window: int
    duration_windows: int

    def __post_init__(self):
        if not isinstance(self.asset_id, str) or not self.asset_id.strip():
            raise ValueError("asset_id must be a non-empty string")
        if not isinstance(self.start_window, int) or self.start_window < 0:
            raise ValueError("start_window must be a non-negative integer")
        if self.duration_windows not in (1, 2):
            raise ValueError("duration_windows must be 1 or 2")


@dataclass(frozen=True, slots=True)
class Schedule:
    actions: tuple[RepairAction, ...] = ()

    def __post_init__(self):
        actions = tuple(self.actions)
        if any(not isinstance(action, RepairAction) for action in actions):
            raise TypeError("actions must contain only RepairAction instances")
        object.__setattr__(self, "actions", actions)


@dataclass(frozen=True, slots=True)
class ScheduleMetrics:
    total_cost: float
    network_condition_score: float
    peak_repairs_per_window: int
    final_conditions: dict[str, ConditionState]


_CONDITION_SCORES = {
    ConditionState.ZK1: 1.5,
    ConditionState.ZK2: 2.5,
    ConditionState.ZK3: 3.5,
    ConditionState.ZK4: 4.5,
    ConditionState.ZK5: 5.0,
}


def evaluate_schedule(
    network: Network,
    schedule: Schedule,
    policy: MaintenancePolicy | None = None,
) -> ScheduleMetrics:
    policy = policy or MaintenancePolicy()
    assets_by_id = {asset.asset_id: asset for asset in network.assets}
    if not assets_by_id:
        raise ValueError("network must contain at least one asset")

    action_asset_ids = [action.asset_id for action in schedule.actions]
    if len(set(action_asset_ids)) != len(action_asset_ids):
        raise ValueError("schedule allows one repair action per asset")

    final_conditions = {asset.asset_id: asset.condition for asset in network.assets}
    active_repairs = [0] * policy.window_count
    total_cost = 0.0

    for action in schedule.actions:
        asset = assets_by_id.get(action.asset_id)
        if asset is None:
            raise ValueError(f"unknown asset: {action.asset_id}")

        end_window = action.start_window + action.duration_windows
        if end_window > policy.window_count:
            raise ValueError("repair action exceeds planning horizon")

        target_condition = (
            ConditionState.ZK2
            if action.duration_windows == 1
            else ConditionState.ZK1
        )
        if target_condition >= asset.condition:
            raise ValueError("repair action must improve the asset condition")
        final_conditions[asset.asset_id] = target_condition

        for window in range(action.start_window, end_window):
            active_repairs[window] += 1
            total_cost += policy.day_cost if window % 2 == 0 else policy.night_cost

    total_score = sum(
        _CONDITION_SCORES[condition]
        for condition in final_conditions.values()
    )
    network_condition_score = total_score / len(final_conditions)

    return ScheduleMetrics(
        total_cost=total_cost,
        network_condition_score=network_condition_score,
        peak_repairs_per_window=max(active_repairs, default=0),
        final_conditions=final_conditions,
    )