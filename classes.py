from dataclasses import dataclass
from enum import IntEnum


class ConditionState(IntEnum):
    ZK1 = 1
    ZK2 = 2
    ZK3 = 3
    ZK4 = 4
    ZK5 = 5


@dataclass(frozen=True, slots=True)
class Asset:
    asset_id: str
    condition: ConditionState
    asset_type: str = "rail"
    from_node: str | None = None
    to_node: str | None = None
    geometry: dict | None = None

    def __post_init__(self):
        if not isinstance(self.asset_id, str) or not self.asset_id.strip():
            raise ValueError("asset_id must be a non-empty string")
        if not isinstance(self.condition, ConditionState):
            raise TypeError("condition must be a ConditionState")
        if not isinstance(self.asset_type, str) or not self.asset_type.strip():
            raise ValueError("asset_type must be a non-empty string")
        if (self.from_node is None) != (self.to_node is None):
            raise ValueError("from_node and to_node must be provided together")
        for endpoint in (self.from_node, self.to_node):
            if endpoint is not None and (not isinstance(endpoint, str) or not endpoint.strip()):
                raise ValueError("node identifiers must be non-empty strings")


@dataclass(frozen=True, slots=True)
class Network:
    name: str
    nodes: tuple[str, ...] = ()
    assets: tuple[Asset, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")

        nodes = tuple(self.nodes)
        assets = tuple(self.assets)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "assets", assets)

        if any(not isinstance(node, str) or not node.strip() for node in nodes):
            raise ValueError("node identifiers must be non-empty strings")
        if len(set(nodes)) != len(nodes):
            raise ValueError("duplicate node identifier")
        if any(not isinstance(asset, Asset) for asset in assets):
            raise TypeError("assets must contain only Asset instances")

        asset_ids = [asset.asset_id for asset in assets]
        if len(set(asset_ids)) != len(asset_ids):
            raise ValueError("duplicate asset_id")

        node_ids = set(nodes)
        for asset in assets:
            for endpoint in (asset.from_node, asset.to_node):
                if endpoint is not None and endpoint not in node_ids:
                    raise ValueError(f"unknown node: {endpoint}")





        