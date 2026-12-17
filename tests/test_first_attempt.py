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
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 3),
        AssetCondition("asset-c", 1),
    )
    matrix = np.zeros((3, 60), dtype=np.uint8)
    matrix[0, [0, 1, 2]] = 1
    matrix[1, 1] = 1

    individual = ScheduleIndividual(conditions=conditions, matrix=matrix)

    cost, network_condition, expected_concurrency = individual.evaluate()

    assert cost == pytest.approx(5.0)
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
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 3),
        AssetCondition("asset-c", 1),
    )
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
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 4),
        AssetCondition("asset-c", 3),
    )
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
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 4),
        AssetCondition("asset-c", 3),
    )
    configuration = AlgorithmConfiguration(8, 2, 0.6, 0.3, 42)
    algorithm = NSGA2Algorithm(conditions, 30, configuration)
    algorithm.run()

    plot_path = algorithm.write_hypervolume_plot(tmp_path / "hypervolume.png")

    assert plot_path.is_file()
    assert plot_path.stat().st_size > 100


def test_nsga2_writes_generation_history_and_pareto_csv(tmp_path):
    conditions = (
        AssetCondition("asset-a", 5),
        AssetCondition("asset-b", 4),
        AssetCondition("asset-c", 3),
    )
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
