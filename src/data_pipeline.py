import csv
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import IO, Mapping

from src.classes import Asset, ConditionState, Network


DEFAULT_CONDITION_PROBABILITIES = MappingProxyType(
    {
        ConditionState.ZK1: 0.25,
        ConditionState.ZK2: 0.4,
        ConditionState.ZK3: 0.17,
        ConditionState.ZK4: 0.14,
        ConditionState.ZK5: 0.04,
    }
)


def _read_text(source: str | Path | IO[str]) -> str:
    if hasattr(source, "read"):
        return source.read()
    return Path(source).read_text(encoding="utf-8")


def _condition_state(value: str | int | ConditionState) -> ConditionState:
    if isinstance(value, ConditionState):
        return value
    if isinstance(value, str):
        label = value.strip().upper()
        if label in ConditionState.__members__:
            return ConditionState[label]
        if label.isdigit():
            value = int(label)
    try:
        return ConditionState(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid condition state: {value!r}") from error


def load_network_json(source: str | Path | IO[str]) -> Network:
    try:
        document = json.loads(_read_text(source))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid network JSON: {error.msg}") from error

    if not isinstance(document, dict):
        raise ValueError("network JSON must contain an object")
    name = document.get("name", "network")
    node_values = document.get("nodes", ())
    asset_values = document.get("assets")
    if not isinstance(node_values, list | tuple):
        raise ValueError("nodes must be a list")
    if not isinstance(asset_values, list):
        raise ValueError("assets must be a list")

    assets = []
    for index, value in enumerate(asset_values):
        if not isinstance(value, dict):
            raise ValueError(f"asset at index {index} must be an object")
        try:
            assets.append(
                Asset(
                    asset_id=value["asset_id"],
                    condition=_condition_state(value["condition"]),
                    asset_type=value.get("asset_type", "rail"),
                    from_node=value.get("from_node") or None,
                    to_node=value.get("to_node") or None,
                    geometry=value.get("geometry"),
                )
            )
        except KeyError as error:
            raise ValueError(f"asset at index {index} is missing {error.args[0]}") from error

    if not node_values:
        node_values = tuple(
            dict.fromkeys(
                endpoint
                for asset in assets
                for endpoint in (asset.from_node, asset.to_node)
                if endpoint is not None
            )
        )
    return Network(name=name, nodes=tuple(node_values), assets=tuple(assets))


def load_network_csv(source: str | Path | IO[str], network_name: str = "network") -> Network:
    reader = csv.DictReader(_read_text(source).splitlines())
    required_columns = {"asset_id", "condition"}
    fieldnames = set(reader.fieldnames or ())
    missing_columns = required_columns - fieldnames
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV is missing required columns: {missing}")

    assets = []
    for row_number, row in enumerate(reader, start=2):
        try:
            geometry_text = (row.get("geometry") or "").strip()
            geometry = json.loads(geometry_text) if geometry_text else None
            if geometry is not None and not isinstance(geometry, dict):
                raise ValueError("geometry must be a JSON object")
            assets.append(
                Asset(
                    asset_id=row["asset_id"],
                    condition=_condition_state(row["condition"]),
                    asset_type=(row.get("asset_type") or "rail").strip(),
                    from_node=(row.get("from_node") or "").strip() or None,
                    to_node=(row.get("to_node") or "").strip() or None,
                    geometry=geometry,
                )
            )
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid geometry JSON on CSV row {row_number}") from error
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid asset on CSV row {row_number}: {error}") from error

    nodes = tuple(
        dict.fromkeys(
            endpoint
            for asset in assets
            for endpoint in (asset.from_node, asset.to_node)
            if endpoint is not None
        )
    )
    return Network(name=network_name, nodes=nodes, assets=tuple(assets))


def _validated_probabilities(
    probabilities: Mapping[ConditionState, float] | None,
) -> tuple[tuple[ConditionState, ...], tuple[float, ...]]:
    supplied = DEFAULT_CONDITION_PROBABILITIES if probabilities is None else probabilities
    normalized = {}
    for state in ConditionState:
        if state in supplied:
            probability = supplied[state]
        elif state.name in supplied:
            probability = supplied[state.name]
        else:
            raise ValueError(f"missing probability for {state.name}")
        if isinstance(probability, bool) or not isinstance(probability, int | float):
            raise ValueError(f"probability for {state.name} must be numeric")
        if not math.isfinite(probability) or probability < 0:
            raise ValueError(f"probability for {state.name} must be finite and non-negative")
        normalized[state] = float(probability)

    if len(supplied) != len(ConditionState):
        raise ValueError("probabilities must contain exactly one entry for each condition state")
    if not math.isclose(sum(normalized.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("condition probabilities must sum to 1")
    states = tuple(ConditionState)
    return states, tuple(normalized[state] for state in states)


def generate_condition_scenario(
    network: Network,
    probabilities: Mapping[ConditionState, float] | None = None,
    *,
    seed: int | None = None,
) -> Network:
    states, weights = _validated_probabilities(probabilities)
    generator = random.Random(seed)
    generated_assets = tuple(
        replace(asset, condition=generator.choices(states, weights=weights, k=1)[0])
        for asset in network.assets
    )
    return Network(name=network.name, nodes=network.nodes, assets=generated_assets)
