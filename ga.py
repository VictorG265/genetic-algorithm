"""Генетический алгоритм для задачи TSPTW:
- порядковое кодирование (перестановка индексов клиентов);
- кроссовер OX (Order Crossover);
- мутация инверсией сегмента;
- турнирная селекция, элитизм и опциональная эвристическая инициализация.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Sequence

from tsptw import RouteEvaluation, TSPTWProblem


@dataclass(frozen=True)
class GAConfig:
    """Параметры запуска генетического алгоритма."""

    population_size: int = 80
    generations: int = 250
    crossover_rate: float = 0.85
    mutation_rate: float = 0.25
    tournament_size: int = 3
    elite_count: int = 2
    tardiness_weight: float = 100.0
    infeasible_penalty: float = 1000.0
    heuristic_init_ratio: float = 0.0
    seed: int | None = 42

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("Размер популяции должен быть не менее 4.")
        if self.generations < 1:
            raise ValueError("Число поколений должно быть >= 1.")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("Вероятность кроссовера должна быть в [0, 1].")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("Вероятность мутации должна быть в [0, 1].")
        if self.tournament_size < 1:
            raise ValueError("Размер турнира должен быть >= 1.")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("Элитизм должен быть меньше размера популяции.")
        if not 0.0 <= self.heuristic_init_ratio <= 1.0:
            raise ValueError("Доля эвристической инициализации должна быть в [0, 1].")


@dataclass(frozen=True)
class GAResult:
    """Итоги работы генетического алгоритма и статистика по поколениям."""

    best_route: tuple[int, ...]
    best_evaluation: RouteEvaluation
    best_fitness_history: tuple[float, ...]
    avg_fitness_history: tuple[float, ...]
    best_distance_history: tuple[float, ...]
    first_feasible_generation: int | None
    elapsed_sec: float


def order_crossover(
    parent1: Sequence[int],
    parent2: Sequence[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Кроссовер OX (Order Crossover, Davis 1985) для перестановок."""
    n = len(parent1)
    if n != len(parent2):
        raise ValueError("Родители должны иметь одинаковую длину.")
    if n < 2:
        return list(parent1), list(parent2)

    a, b = sorted(rng.sample(range(n), 2))
    return _ox_child(parent1, parent2, a, b), _ox_child(parent2, parent1, a, b)


def _ox_child(donor: Sequence[int], filler: Sequence[int], a: int, b: int) -> list[int]:
    n = len(donor)
    child = [-1] * n
    segment = donor[a : b + 1]
    child[a : b + 1] = segment
    used = set(segment)

    rotated_filler = list(filler[b + 1 :]) + list(filler[: b + 1])
    remaining = [gene for gene in rotated_filler if gene not in used]
    fill_positions = list(range(b + 1, n)) + list(range(0, a))

    for pos, gene in zip(fill_positions, remaining):
        child[pos] = gene
    return child


def inversion_mutation(chromosome: Sequence[int], rng: random.Random) -> list[int]:
    """Мутация инверсией случайного сегмента [a, b]."""
    n = len(chromosome)
    mutated = list(chromosome)
    if n < 2:
        return mutated

    a, b = sorted(rng.sample(range(n), 2))
    mutated[a : b + 1] = reversed(mutated[a : b + 1])
    return mutated


def tournament_selection(
    population: Sequence[list[int]],
    fitnesses: Sequence[float],
    tournament_size: int,
    rng: random.Random,
) -> list[int]:
    """Турнирная селекция (минимизация приспособленности)."""
    k = min(tournament_size, len(population))
    contenders = rng.sample(range(len(population)), k)
    winner_idx = min(contenders, key=lambda idx: fitnesses[idx])
    return list(population[winner_idx])


def heuristic_time_window_route(
    problem: TSPTWProblem,
    rng: random.Random,
    top_k: int = 2,
) -> list[int]:
    """Жадно-рандомизированный маршрут с учётом расстояния и срочности временных окон."""
    unvisited = set(problem.customer_ids)
    route: list[int] = []
    current_id = 0
    depot = problem.points[0]
    current_time = depot.ready_time + depot.service_time

    while unvisited:
        scored: list[tuple[float, int]] = []
        for cand_id in unvisited:
            pt = problem.points[cand_id]
            dist = problem.distance_matrix[current_id][cand_id]
            arrival = current_time + dist
            wait = max(0.0, pt.ready_time - arrival)
            tardiness = max(0.0, arrival - pt.due_time)
            # Комбинация расстояния, ожидания, срочности окна и штрафа за опоздание.
            score = dist + 0.5 * wait + 0.25 * pt.due_time + 100.0 * tardiness
            scored.append((score, cand_id))

        scored.sort(key=lambda item: item[0])
        pool = scored[: min(top_k, len(scored))]
        _, chosen_id = rng.choice(pool)

        route.append(chosen_id)
        unvisited.remove(chosen_id)

        pt = problem.points[chosen_id]
        arrival = current_time + problem.distance_matrix[current_id][chosen_id]
        current_time = max(arrival, pt.ready_time) + pt.service_time
        current_id = chosen_id

    return route


def _build_initial_population(
    problem: TSPTWProblem,
    config: GAConfig,
    rng: random.Random,
) -> list[list[int]]:
    base_genes = list(problem.customer_ids)
    heuristic_count = round(config.population_size * config.heuristic_init_ratio)
    population: list[list[int]] = []

    for i in range(heuristic_count):
        # Первый индивид максимально жадный (top_k=1), остальные — с вариативностью.
        top_k = 1 if i == 0 else 3
        population.append(heuristic_time_window_route(problem, rng, top_k=top_k))

    while len(population) < config.population_size:
        chrom = list(base_genes)
        rng.shuffle(chrom)
        population.append(chrom)

    return population


def run_ga(problem: TSPTWProblem, config: GAConfig) -> GAResult:
    """Запустить генетический алгоритм для заданной постановки TSPTW."""
    start_ts = time.perf_counter()
    rng = random.Random(config.seed)

    population = _build_initial_population(problem, config, rng)
    costs = [
        problem.evaluate_cost(
            chrom,
            tardiness_weight=config.tardiness_weight,
            infeasible_penalty=config.infeasible_penalty,
        )
        for chrom in population
    ]

    best_idx = min(range(len(population)), key=lambda idx: costs[idx][0])
    global_best_chrom = list(population[best_idx])
    global_best_cost = costs[best_idx]

    first_feasible_gen: int | None = 0 if global_best_cost[3] else None
    best_fitness_history = [global_best_cost[0]]
    avg_fitness_history = [sum(c[0] for c in costs) / len(costs)]
    best_distance_history = [global_best_cost[1]]

    for gen in range(1, config.generations + 1):
        fitnesses = [c[0] for c in costs]
        ranked_indices = sorted(range(len(population)), key=lambda idx: fitnesses[idx])

        next_population: list[list[int]] = [
            list(population[idx]) for idx in ranked_indices[: config.elite_count]
        ]

        while len(next_population) < config.population_size:
            p1 = tournament_selection(population, fitnesses, config.tournament_size, rng)
            p2 = tournament_selection(population, fitnesses, config.tournament_size, rng)

            if rng.random() < config.crossover_rate:
                c1, c2 = order_crossover(p1, p2, rng)
            else:
                c1, c2 = list(p1), list(p2)

            for child in (c1, c2):
                if len(next_population) >= config.population_size:
                    break
                if rng.random() < config.mutation_rate:
                    child = inversion_mutation(child, rng)
                next_population.append(child)

        population = next_population
        costs = [
            problem.evaluate_cost(
                chrom,
                tardiness_weight=config.tardiness_weight,
                infeasible_penalty=config.infeasible_penalty,
            )
            for chrom in population
        ]

        gen_best_idx = min(range(len(population)), key=lambda idx: costs[idx][0])
        gen_best_cost = costs[gen_best_idx]
        if gen_best_cost[0] < global_best_cost[0]:
            global_best_chrom = list(population[gen_best_idx])
            global_best_cost = gen_best_cost

        if first_feasible_gen is None and global_best_cost[3]:
            first_feasible_gen = gen

        best_fitness_history.append(global_best_cost[0])
        avg_fitness_history.append(sum(c[0] for c in costs) / len(costs))
        best_distance_history.append(global_best_cost[1])

    best_evaluation = problem.evaluate(
        global_best_chrom,
        tardiness_weight=config.tardiness_weight,
        infeasible_penalty=config.infeasible_penalty,
    )

    return GAResult(
        best_route=tuple(global_best_chrom),
        best_evaluation=best_evaluation,
        best_fitness_history=tuple(best_fitness_history),
        avg_fitness_history=tuple(avg_fitness_history),
        best_distance_history=tuple(best_distance_history),
        first_feasible_generation=first_feasible_gen,
        elapsed_sec=time.perf_counter() - start_ts,
    )
