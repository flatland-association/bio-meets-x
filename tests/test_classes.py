import src.classes as classes


def test_domain_types_are_available_from_classes_module():
    assert classes.ConditionState.ZK1.value == 1
    assert classes.Asset("track-1", classes.ConditionState.ZK3).asset_type == "rail"
    assert classes.Network("pilot").assets == ()

