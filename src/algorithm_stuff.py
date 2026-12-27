
import csv
import itertools
import json
import math
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import NamedTuple


import numpy as np
from deap import base, creator, tools
from pymoo.indicators.hv import HV
from pathlib import Path


if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0, -1.0))


DEFAULT_CONDITION_WEIGHTS = {1: 1.5, 2: 2.5, 3: 3.5, 4: 4.5, 5: 5.0}
DEFAULT_TIMESLOTS = 60
PARETO_SAMPLE_SIZE = 10


def select_pareto_members(members, k=None):
    """Return the k members with the largest crowding distance, with their distances.

    Sorted by descending distance; ties (including the infinite distance of boundary
    points) are broken by ascending fitness so the selection is deterministic. A front
    of k members or fewer is returned whole.
    """
    k = PARETO_SAMPLE_SIZE if k is None else k
    evaluated = [member for member in members if member.fitness.values]
    tools.emo.assignCrowdingDist(evaluated)
    ranked = sorted(evaluated, key=lambda member: (-member.fitness.crowding_dist, member.fitness.values))
    selected = ranked[:k]
    return selected, [member.fitness.crowding_dist for member in selected]


def _json_distance(distance):
    return None if math.isinf(distance) else distance


class ParetoSample(NamedTuple):
    """One Pareto member as written to the output: fitness, crowding distance, schedule."""

    fitness: tuple
    crowding_distance: float
    matrix: np.ndarray


@dataclass
class ParetoSnapshot:
    """The Pareto archive of one generation, reduced to what the output and metrics need.

    ``points`` holds the fitness of every front member (for the hypervolume);
    ``members`` only the written sample, so memory does not grow with front size
    times generations.
    """

    generation: int
    front_size: int
    points: list
    members: list
    selection: str


def _pareto_snapshot(generation, front, k=None, selection="top_crowding_distance"):
    members, distances = select_pareto_members(front, k=k)
    return ParetoSnapshot(
        generation=generation,
        front_size=len(front),
        points=[tuple(member.fitness.values) for member in front if member.fitness.values],
        members=[
            ParetoSample(tuple(member.fitness.values), distance, member.matrix.copy())
            for member, distance in zip(members, distances, strict=True)
        ],
        selection=selection,
    )


def validate_condition_weights(weights):
    if weights is None:
        return dict(DEFAULT_CONDITION_WEIGHTS)
    weights = dict(weights)
    if set(weights) != set(range(1, 6)):
        raise ValueError("condition weights must define exactly the states 1 to 5")
    for state, value in weights.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"weight for condition state {state} must be a number")
    return {state: float(value) for state, value in weights.items()}


def validate_timeslots(timeslots):
    if isinstance(timeslots, bool) or not isinstance(timeslots, int) or timeslots < 1:
        raise ValueError("timeslots must be a positive integer")
    return timeslots


def hypervolume(points, reference_point):
    """Hypervolume dominated by `points` (minimisation) up to `reference_point`."""
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return 0.0
    return float(HV(ref_point=np.asarray(reference_point, dtype=float))(points))


class AssetCondition:
    def __init__(self, asset, cond_num: int, weights=None):
        if isinstance(cond_num, bool) or not isinstance(cond_num, int) or cond_num not in range(1, 6):
            raise ValueError("condition state must be an integer from 1 to 5")
        self.asset = asset
        self.condition = cond_num
        self.weights = validate_condition_weights(weights)

    def __copy__(self):
        return AssetCondition(self.asset, self.condition, self.weights)

    def __deepcopy__(self, memo):
        return AssetCondition(deepcopy(self.asset, memo), self.condition, self.weights)

    def improve_condition(self, repairs: int = 1):
        if isinstance(repairs, bool) or not isinstance(repairs, int) or repairs < 0:
            raise ValueError("repairs must be a non-negative integer")
        self.condition = max(1, self.condition - repairs)

    def improved(self, repairs: int = 1):
        copied = deepcopy(self)
        copied.improve_condition(repairs)
        return copied

    def deteriorate_condition(self):
        return None

    def allowed_repairs(self):
        if self.condition in range(3, 6):
            return self.condition - 2
        return 0

    def repair_cost(self, improvement: int):
        return self.asset.repair_cost(self, improvement)

    def weight(self):
        return self.weights[self.condition]

class AlgorithmConfiguration:
    def __init__(self, pop_size, generations, crossover_prob, mutation_prob, seed):
        if isinstance(pop_size, bool) or not isinstance(pop_size, int) or pop_size < 1:
            raise ValueError("pop_size must be a positive integer")
        if isinstance(generations, bool) or not isinstance(generations, int) or generations < 1:
            raise ValueError("generations must be a positive integer")
        if not isinstance(crossover_prob, int | float) or not 0 <= crossover_prob <= 1:
            raise ValueError("crossover_prob must be between 0 and 1")
        if not isinstance(mutation_prob, int | float) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation_prob must be between 0 and 1")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")

        self.N = pop_size
        self.generations = generations
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = float(mutation_prob)
        self.seed = seed


def random_conditions_for_assets(assets, seed, condition_weights=None):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    condition_weights = validate_condition_weights(condition_weights)

    generator = random.Random(seed)
    conditions = []
    for asset in assets:
        value = generator.random()
        if value < 0.25:
            state = 1
        elif value < 0.65:
            state = 2
        elif value < 0.82:
            state = 3
        elif value < 0.96:
            state = 4
        else:
            state = 5
        conditions.append(AssetCondition(asset, state, condition_weights))
    return tuple(conditions)

class ScheduleIndividual:
    def __init__(self, conditions, matrix, timeslots=DEFAULT_TIMESLOTS):
        self.conditions = tuple(conditions)
        self.timeslots = validate_timeslots(timeslots)
        matrix = np.asarray(matrix)

        expected_shape = (len(self.conditions), self.timeslots)
        if matrix.shape != expected_shape:
            raise ValueError(f"schedule shape must be {expected_shape}; received {matrix.shape}")
        if not np.isin(matrix, (0, 1)).all():
            raise ValueError("schedule matrix must contain only binary values")

        for condition, row in zip(self.conditions, matrix, strict=True):
            allowed = condition.allowed_repairs()
            if int(row.sum()) > allowed:
                raise ValueError(f"asset {condition.asset!r} exceeds allowed repairs ({allowed})")

        self.matrix = np.array(matrix, dtype=np.uint8, copy=True)
        self.fitness = creator.FitnessMin()

    def __deepcopy__(self, memo):
        copied = ScheduleIndividual(self.conditions, self.matrix, self.timeslots)
        if self.fitness.values:
            copied.fitness.values = tuple(self.fitness.values)
        else:
            copied.fitness._values = None
        memo[id(self)] = copied
        return copied

    def evaluate(self):
        cost = 0.0
        final_conditions = tuple(deepcopy(condition) for condition in self.conditions)
        concurrency_distribution = np.zeros(max(1, len(self.conditions) + 1), dtype=np.int64)

        for column in range(self.timeslots):
            simultaneous_repairs = int(self.matrix[:, column].sum())
            concurrency_distribution[simultaneous_repairs] += 1

            for row, condition in enumerate(final_conditions):
                if self.matrix[row, column] == 1:
                    condition.improve_condition(1)
                    repair_window_weight = 1.0 if column % 2 == 0 else 1.5
                    cost = cost + condition.repair_cost(1) * repair_window_weight 

        expected_concurrency = sum(
            repair_count * frequency
            for repair_count, frequency in enumerate(concurrency_distribution)
        ) / self.timeslots

        network_condition = sum(condition.weight() for condition in final_conditions)
        network_condition /= len(final_conditions) if final_conditions else 1
        return cost, float(network_condition), float(expected_concurrency)


def repair_schedule_individual(individual, rng=None):
    rng = rng or random.Random()
    repaired = np.zeros(individual.matrix.shape, dtype=np.uint8)
    for row, condition in enumerate(individual.conditions):
        allowed = condition.allowed_repairs()
        count = min(int(individual.matrix[row].sum()), allowed)
        if count:
            for column in rng.sample(range(individual.timeslots), count):
                repaired[row, column] = 1
    individual.matrix = repaired
    individual.fitness._values = None
    return individual


def uniform_row_crossover(first, second, crossover_probability=0.6, seed=None):
    rng = random.Random(seed)
    if rng.random() > crossover_probability:
        return deepcopy(first), deepcopy(second)

    offspring_a = deepcopy(first)
    offspring_b = deepcopy(second)
    for row in range(first.matrix.shape[0]):
        if rng.random() < 0.5:
            offspring_a.matrix[row] = second.matrix[row].copy()
            offspring_b.matrix[row] = first.matrix[row].copy()

    repair_schedule_individual(offspring_a, rng)
    repair_schedule_individual(offspring_b, rng)
    return offspring_a, offspring_b


def per_row_mutation(individual, mutation_probability=0.9, seed=None):
    rng = random.Random(seed)
    if rng.random() > mutation_probability:
        return individual,

    for row, condition in enumerate(individual.conditions):
        if rng.random() >= mutation_probability:
            continue
        allowed = condition.allowed_repairs()
        count = rng.randint(0, allowed)
        individual.matrix[row].fill(0)
        if count:
            for column in rng.sample(range(individual.timeslots), count):
                individual.matrix[row, column] = 1
    individual.fitness._values = None
    return individual,


class NSGA2Algorithm:
    def __init__(self, conditions, timescale, configuration, timeslots=None, condition_weights=None):
        """timescale is in days; timeslots defaults to two shifts per day (timescale * 2).

        If condition_weights is given, it replaces the weights on every condition passed in.
        """
        if isinstance(timescale, bool) or not isinstance(timescale, int) or timescale < 1:
            raise ValueError("timescale must be a positive integer number of days")
        if condition_weights is not None:
            weights = validate_condition_weights(condition_weights)
            conditions = [AssetCondition(c.asset, c.condition, weights) for c in conditions]
        self.conditions = tuple(conditions)
        self.timescale = timescale
        self.timeslots = validate_timeslots(timescale * 2 if timeslots is None else timeslots)
        self.configuration = configuration
        self.rng = random.Random(configuration.seed)
        random.seed(configuration.seed)
        self.population = []
        self.history = []
        self.pareto_history = []
        self.evaluated_fitness = []
        self.reference_point = None
        self.runtime_seconds = 0.0

    def initialise_population(self):
        population = []
        for _ in range(self.configuration.N):
            matrix = np.zeros((len(self.conditions), self.timeslots), dtype=np.uint8)
            for row, condition in enumerate(self.conditions):
                count = self.rng.randint(0, condition.allowed_repairs())
                if count:
                    for column in self.rng.sample(range(self.timeslots), count):
                        matrix[row, column] = 1
            population.append(ScheduleIndividual(self.conditions, matrix, self.timeslots))
        self.population = population
        return population

    def evaluate_individual(self, matrix):
        return ScheduleIndividual(self.conditions, matrix, self.timeslots).evaluate()

    def _evaluate_population(self, population):
        for individual in population:
            individual.fitness.values = individual.evaluate()
            self.evaluated_fitness.append(tuple(individual.fitness.values))

    def _snapshot(self, generation, elapsed_seconds=0.0, generation_elapsed_seconds=0.0):
        snapshot_population = sorted(
            (individual for individual in self.population if individual.fitness.values),
            key=lambda item: item.fitness.values,
        )
        return {
            "generation": generation,
            "fitness": [tuple(individual.fitness.values) for individual in snapshot_population],
            "hypervolume": 0.0,
            "elapsed_seconds": elapsed_seconds,
            "generation_elapsed_seconds": generation_elapsed_seconds,
        }

    def _finalize_metrics(self):
        if not self.evaluated_fitness:
            self.reference_point = np.ones(3)
        else:
            worst = np.max(np.asarray(self.evaluated_fitness, dtype=float), axis=0)
            self.reference_point = worst + 0.05 * (np.abs(worst) + 1.0)
        for snapshot in self.pareto_history:
            self.history[snapshot.generation]["hypervolume"] = hypervolume(snapshot.points, self.reference_point)

    def run(self):
        run_started = time.perf_counter()
        if not self.population:
            self.initialise_population()

        self._evaluate_population(self.population)
        pareto = tools.ParetoFront()
        pareto.update(self.population)
        self.history = [self._snapshot(0, elapsed_seconds=time.perf_counter() - run_started)]
        self.pareto_history = [_pareto_snapshot(0, pareto)]

        for generation in range(1, self.configuration.generations + 1):
            generation_started = time.perf_counter()
            offspring = []
            while len(offspring) < self.configuration.N:
                parent_a, parent_b = tools.selTournament(
                    self.population,
                    k=2,
                    tournsize=3,
                )
                child_a, child_b = uniform_row_crossover(
                    parent_a,
                    parent_b,
                    crossover_probability=self.configuration.crossover_prob,
                    seed=self.rng.randint(0, 2**31 - 1),
                )
                per_row_mutation(
                    child_a,
                    mutation_probability=self.configuration.mutation_prob,
                    seed=self.rng.randint(0, 2**31 - 1),
                )
                per_row_mutation(
                    child_b,
                    mutation_probability=self.configuration.mutation_prob,
                    seed=self.rng.randint(0, 2**31 - 1),
                )
                offspring.extend((child_a, child_b))

            offspring = offspring[: self.configuration.N]
            self._evaluate_population(offspring)
            combined = self.population + offspring
            self.population = tools.selNSGA2(combined, k=self.configuration.N)

            pareto.update(self.population)
            elapsed = time.perf_counter() - run_started
            generation_elapsed = time.perf_counter() - generation_started
            self.pareto_history.append(_pareto_snapshot(generation, pareto))
            self.history.append(self._snapshot(generation, elapsed, generation_elapsed))

        # The final front is written whole.
        self.pareto_history[-1] = _pareto_snapshot(
            self.pareto_history[-1].generation, pareto, k=len(pareto), selection="all"
        )
        self.runtime_seconds = time.perf_counter() - run_started
        self._finalize_metrics()
        return self.history, self.pareto_history

    def write_hypervolume_plot(self, destination):
        from matplotlib.figure import Figure

        output = Path(destination).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        generations = [snapshot["generation"] for snapshot in self.history]
        values = [snapshot["hypervolume"] for snapshot in self.history]

        figure = Figure(figsize=(10, 5), dpi=150)
        axis = figure.subplots()
        axis.plot(generations, values, marker="o", linewidth=2, color="#168b87")
        axis.set_xlabel("Generation")
        axis.set_ylabel("Hypervolume")
        axis.set_title("Pareto Front Hypervolume")
        axis.grid(color="#dce4e5", linewidth=0.7, alpha=0.8)
        figure.tight_layout()
        figure.savefig(output, format="png", bbox_inches="tight")
        return output

    def write_output(self, output_directory, version=None):
        output_directory = Path(output_directory).expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        suffix = "" if version is None else f"_{version}"

        history_path = output_directory / f"nsga2_history{suffix}.json"
        pareto_path = output_directory / f"pareto_front{suffix}.csv"

        configuration = {
                "population_size": self.configuration.N,
                "generations": self.configuration.generations,
                "crossover_probability": self.configuration.crossover_prob,
                "mutation_probability": self.configuration.mutation_prob,
                "seed": self.configuration.seed,
                "timescale_days": self.timescale,
                "timeslots": self.timeslots,
                "condition_weights": self.conditions[0].weights if self.conditions else validate_condition_weights(None),
                "hypervolume_reference_point": [float(value) for value in self.reference_point],
                "runtime_seconds": self.runtime_seconds,
                "pareto_sample_size": PARETO_SAMPLE_SIZE,
        }
        # Streamed piece by piece (one member's matrix at a time) instead of building the
        # whole document in memory; the bytes equal json.dumps of the full document.
        with history_path.open("w", encoding="utf-8") as history_file:
            history_file.write('{"configuration": ' + json.dumps(configuration))
            history_file.write(', "history": ' + json.dumps(self.history))
            history_file.write(', "pareto_history": [')
            for index, snapshot in enumerate(self.pareto_history):
                if index:
                    history_file.write(", ")
                history_file.write(
                    json.dumps({"generation": snapshot.generation, "front_size": snapshot.front_size,
                                "selection": snapshot.selection})[:-1]
                    + ', "members": ['
                )
                for member_index, member in enumerate(snapshot.members):
                    if member_index:
                        history_file.write(", ")
                    history_file.write(json.dumps({
                        "fitness": list(member.fitness),
                        "crowding_distance": _json_distance(member.crowding_distance),
                        "matrix": member.matrix.tolist(),
                    }))
                history_file.write("]}")
            history_file.write("]}")

        hypervolume_path = output_directory / f"hypervolume{suffix}.csv"
        with hypervolume_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=("generation", "fitness", "hypervolume", "elapsed_seconds", "generation_elapsed_seconds"),
            )
            writer.writeheader()
            for snapshot in self.history:
                writer.writerow(snapshot)
        self.write_hypervolume_plot(output_directory / f"hypervolume{suffix}.png")
        fieldnames = (
            "generation",
            "member",
            "cost",
            "network_condition",
            "expected_concurrency",
            "crowding_distance",
            "matrix_json",
        )
        with pareto_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for snapshot in self.pareto_history:
                for member_number, member in enumerate(snapshot.members, start=1):
                    cost, network_condition, expected_concurrency = member.fitness
                    writer.writerow(
                        {
                            "generation": snapshot.generation,
                            "member": member_number,
                            "cost": cost,
                            "network_condition": network_condition,
                            "expected_concurrency": expected_concurrency,
                            "crowding_distance": member.crowding_distance,
                            "matrix_json": json.dumps(member.matrix.tolist()),
                        }
                    )

        return history_path, pareto_path
