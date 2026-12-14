import argparse
import csv
import itertools
import json
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from deap import base, creator, tools
from pymoo.indicators.hv import HV


if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0, -1.0))


CONDITION_WEIGHTS = {1: 1.5, 2: 2.5, 3: 3.5, 4: 4.5, 5: 5.0}

class AssetCondition:
    def __init__(self, asset, cond_num: int):
        if isinstance(cond_num, bool) or not isinstance(cond_num, int) or cond_num not in range(1, 6):
            raise ValueError("condition state must be an integer from 1 to 5")
        self.asset = asset
        self.condition = cond_num

    def __copy__(self):
        return AssetCondition(self.asset, self.condition)

    def __deepcopy__(self, memo):
        return AssetCondition(deepcopy(self.asset, memo), self.condition)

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

    def weight(self):
        return CONDITION_WEIGHTS[self.condition]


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


def random_conditions_for_assets(assets, seed):
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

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
        conditions.append(AssetCondition(asset, state))
    return tuple(conditions)

class ScheduleIndividual:
    TIMESLOTS = 60

    def __init__(self, conditions, matrix):
        self.conditions = tuple(conditions)
        matrix = np.asarray(matrix)

        expected_shape = (len(self.conditions), self.TIMESLOTS)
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
        copied = ScheduleIndividual(self.conditions, self.matrix)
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

        for column in range(self.TIMESLOTS):
            simultaneous_repairs = int(self.matrix[:, column].sum())
            concurrency_distribution[simultaneous_repairs] += 1

            for row, condition in enumerate(final_conditions):
                if self.matrix[row, column] == 1:
                    condition.improve_condition(1)
                    cost += 1.0 if column % 2 == 0 else 1.5

        expected_concurrency = sum(
            repair_count * frequency
            for repair_count, frequency in enumerate(concurrency_distribution)
        ) / self.TIMESLOTS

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
            for column in rng.sample(range(individual.TIMESLOTS), count):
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
            for column in rng.sample(range(individual.TIMESLOTS), count):
                individual.matrix[row, column] = 1
    individual.fitness._values = None
    return individual,


class NSGA2Algorithm:
    def __init__(self, conditions, timescale, configuration):
        if timescale * 2 != ScheduleIndividual.TIMESLOTS:
            raise ValueError("the first implementation requires a 30-day, 60-timeslot horizon")
        self.conditions = tuple(conditions)
        self.timeslots = ScheduleIndividual.TIMESLOTS
        self.TIMESLOTS = ScheduleIndividual.TIMESLOTS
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
            matrix = np.zeros((len(self.conditions), self.TIMESLOTS), dtype=np.uint8)
            for row, condition in enumerate(self.conditions):
                count = self.rng.randint(0, condition.allowed_repairs())
                if count:
                    for column in self.rng.sample(range(self.TIMESLOTS), count):
                        matrix[row, column] = 1
            population.append(ScheduleIndividual(self.conditions, matrix))
        self.population = population
        return population

    def evaluate_individual(self, matrix):
        return ScheduleIndividual(self.conditions, matrix).evaluate()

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
            self.reference_point = (1.0 for _ in range(3))
        else:
            dimensions = len(self.evaluated_fitness[0])
            worst = np.array(tuple(max(point[axis] for point in self.evaluated_fitness) for axis in range(dimensions)))
            self.reference_point = np.array(tuple(
                value + 0.05 * (abs(value) + 1.0)
                for value in worst)
            )
        for generation, pareto_members in enumerate(self.pareto_history):
            points = np.array([individual.fitness.values for individual in pareto_members if individual.fitness.values])
            
            ind = HV(ref_point = self.reference_point)
            self.history[generation]["hypervolume"] = ind(points)

    def run(self):
        run_started = time.perf_counter()
        if not self.population:
            self.initialise_population()

        self._evaluate_population(self.population)
        pareto = tools.ParetoFront()
        pareto.update(self.population)
        self.history = [self._snapshot(0, elapsed_seconds=time.perf_counter() - run_started)]
        self.pareto_history = [[deepcopy(individual) for individual in pareto]]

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
            self.pareto_history.append([deepcopy(individual) for individual in pareto])
            self.history.append(self._snapshot(generation, elapsed, generation_elapsed))

        self.runtime_seconds = time.perf_counter() - run_started
        self._finalize_metrics()
        return self.history, self.pareto_history

    def write_hypervolume_plot(self, destination):
        import matplotlib.pyplot as plt

        output = Path(destination).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        generations = [snapshot["generation"] for snapshot in self.history]
        values = [snapshot["hypervolume"] for snapshot in self.history]

        figure, axis = plt.subplots(figsize=(10, 5), dpi=150)
        axis.plot(generations, values, marker="o", linewidth=2, color="#168b87")
        axis.set_xlabel("Generation")
        axis.set_ylabel("Hypervolume")
        axis.set_title("Pareto Front Hypervolume")
        axis.grid(color="#dce4e5", linewidth=0.7, alpha=0.8)
        figure.tight_layout()
        figure.savefig(output, format="png", bbox_inches="tight")
        plt.close(figure)
        return output

    def write_output(self, output_directory):
        output_directory = Path(output_directory).expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)

        history_path = output_directory / "nsga2_history.json"
        pareto_path = output_directory / "pareto_front.csv"

        pareto_document = []
        for generation, pareto_members in enumerate(self.pareto_history):
            pareto_document.append(
                {
                    "generation": generation,
                    "members": [
                        {
                            "fitness": list(individual.fitness.values) if individual.fitness.values else [],
                            "matrix": individual.matrix.astype(int).tolist(),
                        }
                        for individual in pareto_members
                    ],
                }
            )

        history_document = {
            "configuration": {
                "population_size": self.configuration.N,
                "generations": self.configuration.generations,
                "crossover_probability": self.configuration.crossover_prob,
                "mutation_probability": self.configuration.mutation_prob,
                "seed": self.configuration.seed,
                "timeslots": self.TIMESLOTS,
                "hypervolume_reference_point": list(self.reference_point),
                "runtime_seconds": self.runtime_seconds,
            },
            "history": self.history,
            "pareto_history": pareto_document,
        }
        history_path.write_text(json.dumps(history_document, indent=2), encoding="utf-8")

        hypervolume_path = output_directory / "hypervolume.csv"
        with hypervolume_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=("generation", "fitness", "hypervolume", "elapsed_seconds", "generation_elapsed_seconds"),
            )
            writer.writeheader()
            for snapshot in self.history:
                writer.writerow(snapshot)

        self.write_hypervolume_plot(output_directory / "hypervolume.png")

        fieldnames = (
            "generation",
            "member",
            "cost",
            "network_condition",
            "expected_concurrency",
            "matrix_json",
        )
        with pareto_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for generation, pareto_members in enumerate(self.pareto_history):
                for member_number, individual in enumerate(pareto_members, start=1):
                    if not individual.fitness.values:
                        continue
                    cost, network_condition, expected_concurrency = individual.fitness.values
                    writer.writerow(
                        {
                            "generation": generation,
                            "member": member_number,
                            "cost": cost,
                            "network_condition": network_condition,
                            "expected_concurrency": expected_concurrency,
                            "matrix_json": json.dumps(individual.matrix.astype(int).tolist()),
                        }
                    )

        return history_path, pareto_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run NSGA-II rail maintenance scheduling")
    parser.add_argument("--pbf", type=Path)
    parser.add_argument("--osmium", type=Path)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--crossover-probability", type=float, default=0.6)
    parser.add_argument("--mutation-probability", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "output_data" / "nsga2",
    )
    args = parser.parse_args(argv)

    from src.example_network import build_swiss_example_graph

    graph = build_swiss_example_graph(args.pbf, osmium=args.osmium)
    conditions = random_conditions_for_assets(graph.edges, args.seed)
    timescale = 30

    configuration = AlgorithmConfiguration(
        pop_size=args.population_size,
        generations=args.generations,
        crossover_prob=args.crossover_probability,
        mutation_prob=args.mutation_probability,
        seed=args.seed,
    )
    algorithm = NSGA2Algorithm(conditions, timescale, configuration)
    algorithm.run()
    history_path, pareto_path = algorithm.write_output(args.output)

    print(f"Population: {configuration.N}")
    print(f"Generations: {configuration.generations}")
    print(f"Assets: {len(conditions)}")
    print(f"Timescale: {timescale}")
    print(f"Runtime seconds: {algorithm.runtime_seconds:.3f}")
    print(f"History: {history_path}")
    print(f"Pareto front: {pareto_path}")
    return history_path, pareto_path



if __name__ == "__main__":
    main()