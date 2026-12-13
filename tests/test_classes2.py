from src.classes import Network


def test_network_is_available():
    network = Network("rails")
    assert network.name == "rails"
    assert network.assets == ()

