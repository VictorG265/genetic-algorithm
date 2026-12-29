"""Точка входа оптимизатора маршрута доставки (GUI и CLI режимы)."""

from __future__ import annotations

import argparse

from ga import GAConfig, run_ga
from scenarios import generate_random_scenario, get_builtin_scenarios


def run_cli(args: argparse.Namespace) -> None:
    scenarios = get_builtin_scenarios()
    by_points = {p.num_points: p for p in scenarios.values()}

    if args.random:
        problem = generate_random_scenario(num_points=args.scenario, seed=args.seed)
    elif args.scenario in by_points:
        problem = by_points[args.scenario]
    else:
        raise ValueError(f"Нет встроенного сценария на {args.scenario} точек (доступны 10, 12, 15 или --random).")

    config = GAConfig(
        population_size=args.pop,
        generations=args.gen,
        crossover_rate=args.cx,
        mutation_rate=args.mut,
        heuristic_init_ratio=args.heuristic,
        seed=args.seed,
    )
    result = run_ga(problem, config)
    ev = result.best_evaluation

    print(f"Сценарий: {problem.name}")
    print(f"Маршрут: {' -> '.join(map(str, ev.route))}")
    print(
        f"Длина: {ev.total_distance:.2f} | Время: {ev.total_time:.2f} | "
        f"Ожидание: {ev.total_wait:.2f} | Опоздание: {ev.total_tardiness:.2f} | "
        f"Допустим: {'Да' if ev.feasible else 'Нет'} | Затрачено: {result.elapsed_sec*1000:.1f} мс"
    )
    print("\nРасписание по точкам:")
    for s in ev.schedule:
        print(
            f"  #{s.step:2d} {s.name:<10s} | окно [{s.ready_time:5.1f}, {s.due_time:5.1f}] | "
            f"приб: {s.arrival_time:6.1f} | ожид: {s.wait_time:5.1f} | "
            f"отпр: {s.departure_time:6.1f} | опозд: {s.tardiness:5.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Оптимизатор маршрута доставки (ГА TSPTW)")
    parser.add_argument("--cli", action="store_true", help="Запуск в консольном режиме без GUI")
    parser.add_argument("--scenario", type=int, default=12, help="Число точек (10, 12, 15)")
    parser.add_argument("--random", action="store_true", help="Сгенерировать случайный сценарий")
    parser.add_argument("--pop", type=int, default=80, help="Размер популяции")
    parser.add_argument("--gen", type=int, default=250, help="Число поколений")
    parser.add_argument("--cx", type=float, default=0.85, help="Вероятность кроссовера OX")
    parser.add_argument("--mut", type=float, default=0.25, help="Вероятность мутации инверсией")
    parser.add_argument("--heuristic", type=float, default=0.0, help="Доля эвристической инициализации")
    parser.add_argument("--seed", type=int, default=42, help="Seed генератора")

    args = parser.parse_args()
    if args.cli:
        run_cli(args)
    else:
        from gui import launch_gui

        launch_gui()


if __name__ == "__main__":
    main()
