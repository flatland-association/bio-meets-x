import numpy as np
import pytest

from src.algorithm_stuff import (
    AlgorithmConfiguration,
    AssetCondition,
    NSGA2Algorithm,
    ScheduleIndividual,
    per_row_mutation,
    hypervolume,
    random_conditions_for_assets,
    uniform_row_crossover,
)

from src.station_graph import (StationGraph, StationConnection, Station)

def simple_graph_setup():
    #Sets up a traingular StationGraph to be used during tests
     station_a = Station('001', 'a', 0, 0, [])
     station_b = Station('002', 'b', 0, 1, [])
     station_c = Station('003', 'c', 1, 1, [])

     ab = StationConnection('001', '002', 2500.0)
     bc = StationConnection('002', '003', 3000.5)
     ac = StationConnection('001', '003', 1250.0)

     graph = StationGraph([station_a, station_b, station_c], [ab, bc, ac])

     return graph

def setup_simple_conditions():
    graph = simple_graph_setup()
    conditions = (
        AssetCondition(graph.edges[0], 5),
        AssetCondition(graph.edges[1], 3),
        AssetCondition(graph.edges[2], 1),
    )
    return conditions


def conditions_on_connections(*states):
    # One 1 km connection per state, so every repair step costs 1.0 before the window weight.
    return tuple(
        AssetCondition(StationConnection(f"s{index}", f"s{index + 1}", 1000.0), state)
        for index, state in enumerate(states)
    )


def test_station_connection_repair_cost_is_distance_in_km():
    assert StationConnection("a", "b", 2500.0).repair_cost(None, 1) == pytest.approx(2.5)


def test_station_connection_repair_cost_rejects_undefined_improvement():
    with pytest.raises(ValueError):
        StationConnection("a", "b", 2500.0).repair_cost(None, 2)


def test_asset_condition_rejects_invalid_state():
    with pytest.raises(ValueError, match="1.*5"):
        AssetCondition("asset-1", 6)


def test_asset_condition_improves_by_one_level_and_clamps_at_zk1():
    condition = AssetCondition("asset-1", 5)

    result = condition.improved(1)

    assert result.condition == 4
    assert condition.condition == 5


def test_asset_condition_full_improvement_can_reach_zk1():
    condition = AssetCondition("asset-1", 3)

    assert condition.improved(2).condition == 1


def test_asset_condition_allowed_repairs_follow_initial_state():
    assert AssetCondition("a", 1).allowed_repairs() == 0
    assert AssetCondition("a", 2).allowed_repairs() == 0
    assert AssetCondition("a", 3).allowed_repairs() == 1
    assert AssetCondition("a", 4).allowed_repairs() == 2
    assert AssetCondition("a", 5).allowed_repairs() == 3


def test_asset_condition_weight_uses_fixed_zk_scores():
    assert [AssetCondition("a", state).weight() for state in range(1, 6)] == [
        1.5,
        2.5,
        3.5,
        4.5,
        5.0,
    ]


def test_algorithm_configuration_validates_inputs():
    configuration = AlgorithmConfiguration(100, 1000, 0.6, 0.9, 42)

    assert configuration.N == 100
    assert configuration.generations == 1000
    assert configuration.crossover_prob == 0.6
    assert configuration.mutation_prob == 0.9
    assert configuration.seed == 42


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("pop_size", 0),
        ("generations", 0),
        ("crossover_prob", 1.1),
        ("mutation_prob", -0.1),
    ],
)
def test_algorithm_configuration_rejects_invalid_values(name, value):
    values = {
        "pop_size": 100,
        "generations": 100,
        "crossover_prob": 0.6,
        "mutation_prob": 0.9,
        "seed": 42,
    }
    values[name] = value

    with pytest.raises(ValueError):
        AlgorithmConfiguration(**values)


def test_random_conditions_are_seeded_and_use_the_pilot_distribution():
    assets = tuple(f"asset-{index}" for index in range(200))

    first = random_conditions_for_assets(assets, seed=41)
    second = random_conditions_for_assets(assets, seed=41)

    assert tuple(item.asset for item in first) == assets
    assert tuple(item.condition for item in first) == tuple(
        item.condition for item in second
    )


def test_schedule_individual_evaluates_cost_condition_and_concurrency():
    conditions = setup_simple_conditions()
    matrix = np.zeros((3, 60), dtype=np.uint8)
    matrix[0, [0, 1, 2]] = 1
    matrix[1, 1] = 1

    individual = ScheduleIndividual(conditions=conditions, matrix=matrix)

    cost, network_condition, expected_concurrency = individual.evaluate()

    # 2.5 km x (day + night + day) + 3.0005 km x night
    assert cost == pytest.approx(2.5 * 3.5 + 3.0005 * 1.5)
    assert network_condition == pytest.approx(2.1666666666666665)
    assert expected_concurrency == pytest.approx(4.0 / 60.0)


def test_schedule_individual_rejects_wrong_shape():
    conditions = (AssetCondition("asset-a", 5),)

    with pytest.raises(ValueError, match="shape"):
        ScheduleIndividual(conditions, np.zeros((1, 59), dtype=np.uint8))


def test_schedule_individual_rejects_non_binary_values():
    conditions = (AssetCondition("asset-a", 5),)

    with pytest.raises(ValueError, match="binary"):
        ScheduleIndividual(conditions, np.full((1, 60), 2, dtype=np.uint8))


def test_schedule_individual_rejects_repair_allowance_exceeded():
    conditions = (AssetCondition("asset-a", 3),)

    with pytest.raises(ValueError, match="allowed repairs"):
        ScheduleIndividual(
            conditions,
            np.array([[1] * 60], dtype=np.uint8),
        )


def test_schedule_individual_rejects_marks_for_zk1_or_zk2():
    conditions = (AssetCondition("asset-a", 2),)

    with pytest.raises(ValueError, match="allowed repairs"):
        ScheduleIndividual(
            conditions,
            np.array([[1] + [0] * 59], dtype=np.uint8),
        )


def test_nsga2_initializes_only_valid_schedules():
    conditions = setup_simple_conditions()
    configuration = AlgorithmConfiguration(8, 2, 0.6, 0.9, 42)
    algorithm = NSGA2Algorithm(conditions, 30, configuration)

    population = algorithm.initialise_population()

    assert len(population) == 8
    for individual in population:
        assert individual.matrix.shape == (3, 60)
        assert set(np.unique(individual.matrix)) <= {0, 1}
        assert individual.evaluate()[0] >= 0


def test_uniform_row_crossover_swaps_whole_asset_rows():
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 3),
    )
    first = ScheduleIndividual(
        conditions,
        np.vstack((np.array([1] + [0] * 59), np.array([1] + [0] * 59))),
    )
    second = ScheduleIndividual(
        conditions,
        np.vstack((np.array([0] * 59 + [1]), np.zeros(60, dtype=np.uint8))),
    )

    offspring_a, offspring_b = uniform_row_crossover(first, second, 1.0)

    assert not np.array_equal(offspring_a.matrix, first.matrix)
    assert not np.array_equal(offspring_b.matrix, second.matrix)
    assert offspring_a.matrix.shape == (2, 60)


def test_per_row_mutation_keeps_valid_repair_counts():
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 3),
    )
    individual = ScheduleIndividual(
        conditions,
        np.zeros((2, 60), dtype=np.uint8),
    )

    per_row_mutation(individual, mutation_probability=1.0, seed=7)

    for condition, row in zip(conditions, individual.matrix, strict=True):
        assert int(row.sum()) <= condition.allowed_repairs()


def test_nsga2_run_records_every_generation_and_pareto_history():
    conditions = conditions_on_connections(5, 4, 3)
    configuration = AlgorithmConfiguration(12, 3, 0.6, 0.3, 42)
    algorithm = NSGA2Algorithm(conditions, 30, configuration)

    history, pareto_history = algorithm.run()

    assert len(history) == 4
    assert [snapshot["generation"] for snapshot in history] == [0, 1, 2, 3]
    assert len(pareto_history) == 4
    assert all(snapshot["fitness"] for snapshot in history)
    assert all("hypervolume" in snapshot for snapshot in history)
    assert all("elapsed_seconds" in snapshot for snapshot in history)


def test_hypervolume_is_positive_and_respects_reference_point():
    assert hypervolume(
        [(1.0, 1.0), (2.0, 2.0)],
        (6.0, 6.0),
    ) == pytest.approx(25.0)


def test_nsga2_writes_hypervolume_plot(tmp_path):
    conditions = conditions_on_connections(5, 4, 3)
    configuration = AlgorithmConfiguration(8, 2, 0.6, 0.3, 42)
    algorithm = NSGA2Algorithm(conditions, 30, configuration)
    algorithm.run()

    plot_path = algorithm.write_hypervolume_plot(tmp_path / "hypervolume.png")

    assert plot_path.is_file()
    assert plot_path.stat().st_size > 100


def test_nsga2_writes_generation_history_and_pareto_csv(tmp_path):
    conditions = conditions_on_connections(5, 4, 3)
    configuration = AlgorithmConfiguration(8, 1, 0.6, 0.3, 42)
    algorithm = NSGA2Algorithm(conditions, 30, configuration)
    algorithm.run()

    history_path, pareto_path = algorithm.write_output(tmp_path)

    assert history_path.is_file()
    assert pareto_path.is_file()

    import csv
    import json

    with history_path.open("r", encoding="utf-8") as source:
        history_document = json.load(source)
    assert [snapshot["generation"] for snapshot in history_document["history"]] == [0, 1]

    with pareto_path.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert rows
    assert set(rows[0]) >= {
        "generation",
        "cost",
        "network_condition",
        "expected_concurrency",
        "matrix_json",
    }


# --- trimmed Pareto output: top crowding distance per generation, full final front ---


class _Member:
    def __init__(self, values):
        from deap import creator

        self.fitness = creator.FitnessMin()
        self.fitness.values = values


def _front(count):
    # A trade-off curve: cost rises while condition and concurrency fall.
    return [_Member((float(i), float(count - i), float((i * 7) % count))) for i in range(count)]


def test_select_pareto_members_returns_top_k_by_crowding_distance():
    from src.algorithm_stuff import select_pareto_members

    members = _front(15)
    selected, distances = select_pareto_members(members, k=10)

    assert len(selected) == 10 == len(distances)
    assert distances == sorted(distances, reverse=True)
    selected_costs = {member.fitness.values[0] for member in selected}
    assert {0.0, 14.0} <= selected_costs  # boundary points have infinite distance


def test_select_pareto_members_is_deterministic():
    from src.algorithm_stuff import select_pareto_members

    first, _ = select_pareto_members(_front(15), k=10)
    second, _ = select_pareto_members(_front(15), k=10)

    assert [m.fitness.values for m in first] == [m.fitness.values for m in second]


def test_select_pareto_members_returns_small_front_whole():
    from src.algorithm_stuff import select_pareto_members

    members = _front(4)
    selected, distances = select_pareto_members(members, k=10)

    assert sorted(m.fitness.values for m in selected) == sorted(m.fitness.values for m in members)
    assert len(distances) == 4


def _run_for_output(monkeypatch, k):
    from src import algorithm_stuff

    monkeypatch.setattr(algorithm_stuff, "PARETO_SAMPLE_SIZE", k)
    conditions = random_conditions_for_assets(
        tuple(StationConnection(f"s{i}", f"s{i + 1}", 1000.0) for i in range(12)), seed=3
    )
    algorithm = NSGA2Algorithm(conditions, 30, AlgorithmConfiguration(12, 3, 0.6, 0.3, 42))
    algorithm.run()
    return algorithm


def test_history_keeps_top_k_per_generation_and_full_final_front(tmp_path, monkeypatch):
    import json

    algorithm = _run_for_output(monkeypatch, k=2)
    history_path, _ = algorithm.write_output(tmp_path)
    document = json.loads(history_path.read_text(encoding="utf-8"))
    pareto = document["pareto_history"]

    assert max(snapshot.front_size for snapshot in algorithm.pareto_history) > 2
    for entry, snapshot in zip(pareto[:-1], algorithm.pareto_history[:-1], strict=True):
        assert entry["selection"] == "top_crowding_distance"
        assert entry["front_size"] == snapshot.front_size
        assert len(entry["members"]) == min(2, snapshot.front_size)
        assert all("crowding_distance" in member for member in entry["members"])
    assert pareto[-1]["selection"] == "all"
    assert len(pareto[-1]["members"]) == pareto[-1]["front_size"] == algorithm.pareto_history[-1].front_size
    assert document["configuration"]["pareto_sample_size"] == 2


def test_history_json_is_compact(tmp_path, monkeypatch):
    algorithm = _run_for_output(monkeypatch, k=2)
    history_path, _ = algorithm.write_output(tmp_path)

    assert "\n " not in history_path.read_text(encoding="utf-8")


def test_pareto_csv_matches_history_selection(tmp_path, monkeypatch):
    import csv
    import json
    from collections import Counter

    algorithm = _run_for_output(monkeypatch, k=2)
    history_path, pareto_path = algorithm.write_output(tmp_path)
    document = json.loads(history_path.read_text(encoding="utf-8"))
    with pareto_path.open("r", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    csv_counts = Counter(int(row["generation"]) for row in rows)
    json_counts = {entry["generation"]: len(entry["members"]) for entry in document["pareto_history"]}
    assert dict(csv_counts) == json_counts
    assert "crowding_distance" in rows[0]


# --- memory: per generation only the sample is kept, as plain matrices ---


def test_pareto_history_keeps_only_the_sample_of_earlier_generations(monkeypatch):
    algorithm = _run_for_output(monkeypatch, k=2)

    for snapshot in algorithm.pareto_history[:-1]:
        assert len(snapshot.members) == min(2, snapshot.front_size)
        assert len(snapshot.points) == snapshot.front_size  # the whole front's fitness, for hypervolume
    final = algorithm.pareto_history[-1]
    assert len(final.members) == final.front_size


def test_pareto_history_stores_matrices_not_individuals(monkeypatch):
    algorithm = _run_for_output(monkeypatch, k=2)

    for snapshot in algorithm.pareto_history:
        for member in snapshot.members:
            assert isinstance(member.matrix, np.ndarray)
            assert not isinstance(member, ScheduleIndividual)
            assert isinstance(member.fitness, tuple)


def test_stored_sample_matrix_is_a_copy_not_a_view_of_the_archive(monkeypatch):
    algorithm = _run_for_output(monkeypatch, k=2)
    matrices = [member.matrix for snapshot in algorithm.pareto_history for member in snapshot.members]

    assert all(matrix.base is None for matrix in matrices)


def test_streamed_history_json_has_the_standard_compact_format(tmp_path, monkeypatch):
    import json

    algorithm = _run_for_output(monkeypatch, k=2)
    history_path, _ = algorithm.write_output(tmp_path)
    text = history_path.read_text(encoding="utf-8")

    assert text == json.dumps(json.loads(text))
