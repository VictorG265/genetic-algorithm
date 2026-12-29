"""Модульные и интеграционные тесты для модели TSPTW, операторов ГА и сценариев."""

from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

from ga import (
    GAConfig,
    inversion_mutation,
    order_crossover,
    run_ga,
    tournament_selection,
)
from scenarios import (
    generate_random_scenario,
    get_builtin_scenarios,
    load_scenario_json,
    save_scenario_json,
)
from tsptw import DeliveryPoint, TSPTWProblem


class _FixedSampleRng(random.Random):
    """Вспомогательный RNG с фиксированным sample() для детерминированных тестов операторов."""

    def __init__(self, fixed_pair: tuple[int, int]) -> None:
        super().__init__(0)
        self._fixed_pair = fixed_pair

    def sample(self, population, k):  # type: ignore[override]
        if k == 2:
            return list(self._fixed_pair)
        return super().sample(population, k)


class TSPTWModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.problem = TSPTWProblem(
            name="Треугольник",
            points=(
                DeliveryPoint(0, "Депо", 0.0, 0.0, 0.0, 100.0, 0.0),
                DeliveryPoint(1, "К1", 3.0, 4.0, 10.0, 20.0, 2.0),  # dist(0,1)=5
                DeliveryPoint(2, "К2", 3.0, 0.0, 0.0, 14.0, 0.0),   # dist(1,2)=4, dist(2,0)=3
            ),
        )

    def test_validation_rejects_invalid_points(self) -> None:
        with self.assertRaises(ValueError):
            TSPTWProblem("Мало точек", self.problem.points[:2])

        with self.assertRaises(ValueError):
            TSPTWProblem(
                "Плохое окно",
                (
                    DeliveryPoint(0, "Депо", 0.0, 0.0, 0.0, 10.0),
                    DeliveryPoint(1, "К1", 1.0, 1.0, 20.0, 10.0),
                    DeliveryPoint(2, "К2", 2.0, 2.0, 0.0, 10.0),
                ),
            )

    def test_wait_time_and_feasible_evaluation(self) -> None:
        # 0 -> 1 (прибытие 5, ожидание 5 до ready=10, отпр 12) -> 2 (прибытие 16 > due=14 -> опозд 2)
        ev_late = self.problem.evaluate([1, 2])
        self.assertFalse(ev_late.feasible)
        self.assertAlmostEqual(ev_late.total_distance, 12.0)
        self.assertAlmostEqual(ev_late.total_wait, 5.0)
        self.assertAlmostEqual(ev_late.total_tardiness, 2.0)
        self.assertAlmostEqual(ev_late.fitness, 12.0 + 1000.0 + 100.0 * 2.0)

        # 0 -> 2 (приб 3, отпр 3) -> 1 (приб 7, ожид 3 до 10, отпр 12) -> 0 (приб 17)
        ev_ok = self.problem.evaluate([2, 1])
        self.assertTrue(ev_ok.feasible)
        self.assertAlmostEqual(ev_ok.total_distance, 12.0)
        self.assertAlmostEqual(ev_ok.total_wait, 3.0)
        self.assertAlmostEqual(ev_ok.total_tardiness, 0.0)
        self.assertAlmostEqual(ev_ok.fitness, 12.0)

    def test_evaluate_cost_matches_evaluate(self) -> None:
        for order in ([1, 2], [2, 1]):
            ev = self.problem.evaluate(order)
            fitness, dist, tardiness, feasible = self.problem.evaluate_cost(order)
            self.assertAlmostEqual(fitness, ev.fitness)
            self.assertAlmostEqual(dist, ev.total_distance)
            self.assertAlmostEqual(tardiness, ev.total_tardiness)
            self.assertEqual(feasible, ev.feasible)


class GAOperatorsTests(unittest.TestCase):
    def test_order_crossover_exact_example(self) -> None:
        p1 = [1, 2, 3, 4, 5, 6, 7, 8]
        p2 = [2, 4, 6, 8, 7, 5, 3, 1]
        rng = _FixedSampleRng((2, 4))

        c1, c2 = order_crossover(p1, p2, rng)
        self.assertEqual(c1, [8, 7, 3, 4, 5, 1, 2, 6])
        self.assertEqual(sorted(c1), list(range(1, 9)))
        self.assertEqual(sorted(c2), list(range(1, 9)))
        # Родители не мутированы.
        self.assertEqual(p1, [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(p2, [2, 4, 6, 8, 7, 5, 3, 1])

    def test_order_crossover_invariants_randomized(self) -> None:
        rng = random.Random(123)
        base = list(range(1, 15))
        for _ in range(100):
            p1 = list(base)
            p2 = list(base)
            rng.shuffle(p1)
            rng.shuffle(p2)
            c1, c2 = order_crossover(p1, p2, rng)
            self.assertEqual(sorted(c1), base)
            self.assertEqual(sorted(c2), base)

    def test_inversion_mutation_reverses_segment_and_keeps_permutation(self) -> None:
        chrom = [1, 2, 3, 4, 5, 6]
        rng = _FixedSampleRng((1, 4))
        mutated = inversion_mutation(chrom, rng)
        self.assertEqual(mutated, [1, 5, 4, 3, 2, 6])
        self.assertEqual(chrom, [1, 2, 3, 4, 5, 6])

    def test_tournament_selection_picks_best_from_sample(self) -> None:
        pop = [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
        fitnesses = [50.0, 10.0, 30.0]
        rng = random.Random(7)
        winner = tournament_selection(pop, fitnesses, tournament_size=3, rng=rng)
        self.assertEqual(winner, [2, 3, 1])


class GAIntegrationTests(unittest.TestCase):
    def test_builtin_scenarios_reach_feasible_solutions(self) -> None:
        scenarios = get_builtin_scenarios()
        self.assertEqual([p.num_points for p in scenarios.values()], [10, 12, 15])

        for problem in scenarios.values():
            for heuristic_ratio in (0.0, 0.25):
                res = run_ga(
                    problem,
                    GAConfig(
                        population_size=80,
                        generations=200,
                        heuristic_init_ratio=heuristic_ratio,
                        seed=42,
                    ),
                )
                self.assertTrue(
                    res.best_evaluation.feasible,
                    f"Не найден допустимый маршрут для {problem.name} (h={heuristic_ratio})",
                )
                self.assertEqual(
                    sorted(res.best_route),
                    list(problem.customer_ids),
                )
                # История лучшего фитнеса не возрастает (элитизм и фиксация оптимума).
                for a, b in zip(res.best_fitness_history, res.best_fitness_history[1:]):
                    self.assertGreaterEqual(a + 1e-9, b)

    def test_reproducibility_with_same_seed(self) -> None:
        problem = next(iter(get_builtin_scenarios().values()))
        cfg = GAConfig(seed=99, generations=100)
        res1 = run_ga(problem, cfg)
        res2 = run_ga(problem, cfg)
        self.assertEqual(res1.best_route, res2.best_route)
        self.assertEqual(res1.best_fitness_history, res2.best_fitness_history)

    def test_random_scenario_and_json_roundtrip(self) -> None:
        problem = generate_random_scenario(num_points=13, seed=7)
        self.assertEqual(problem.num_points, 13)

        res = run_ga(problem, GAConfig(population_size=80, generations=200, seed=7))
        self.assertTrue(res.best_evaluation.feasible)

        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "scenario.json"
            save_scenario_json(problem, json_path)
            loaded = load_scenario_json(json_path)
            self.assertEqual(loaded.name, problem.name)
            self.assertEqual(loaded.points, problem.points)


if __name__ == "__main__":
    unittest.main()
