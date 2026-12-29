"""Скрипт воспроизводимых экспериментов для курсовой работы по ГА (TSPTW).

Запуск: python experiments.py
Формирует сводные таблицы и графики в папке results/.
"""

from __future__ import annotations

from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ga import GAConfig, run_ga
from scenarios import get_builtin_scenarios


def run_benchmark() -> None:
    scenarios = get_builtin_scenarios()
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    seeds = list(range(10))

    print("=== 1. Сравнение чистого ГА (0% эвристики) и ГА с эвристической инициализацией (25%) ===")
    print("| Сценарий | Режим | Допустимых прогонов | Средняя длина | Мин. длина | 1-е допустимое пок. | Среднее время, мс |")
    print("|---|---|---:|---:|---:|---:|---:|")

    fig, axes = plt.subplots(1, len(scenarios), figsize=(14, 4.2), dpi=130)

    for ax, (name, problem) in zip(axes, scenarios.items()):
        curves: dict[str, list[tuple[float, ...]]] = {}
        for label, ratio in (("Чистый ГА (0%)", 0.0), ("ГА + эвристика (25%)", 0.25)):
            runs = [
                run_ga(
                    problem,
                    GAConfig(
                        population_size=80,
                        generations=200,
                        crossover_rate=0.85,
                        mutation_rate=0.25,
                        tournament_size=3,
                        elite_count=2,
                        heuristic_init_ratio=ratio,
                        seed=s,
                    ),
                )
                for s in seeds
            ]
            curves[label] = [r.best_fitness_history for r in runs]
            feasible_runs = [r for r in runs if r.best_evaluation.feasible]
            feas_count = len(feasible_runs)
            avg_dist = (
                statistics.mean(r.best_evaluation.total_distance for r in feasible_runs)
                if feasible_runs
                else float("nan")
            )
            min_dist = (
                min(r.best_evaluation.total_distance for r in feasible_runs)
                if feasible_runs
                else float("nan")
            )
            first_gens = [
                r.first_feasible_generation
                for r in runs
                if r.first_feasible_generation is not None
            ]
            avg_first_gen = statistics.mean(first_gens) if first_gens else float("nan")
            avg_ms = statistics.mean(r.elapsed_sec * 1000 for r in runs)

            print(
                f"| {name} | {label} | {feas_count}/{len(seeds)} | "
                f"{avg_dist:.2f} | {min_dist:.2f} | {avg_first_gen:.1f} | {avg_ms:.1f} |"
            )

        for label, color in (("Чистый ГА (0%)", "#1f77b4"), ("ГА + эвристика (25%)", "#d95f02")):
            hist_list = curves[label]
            gens = range(len(hist_list[0]))
            mean_curve = [
                statistics.mean(hist[g] for hist in hist_list) for g in gens
            ]
            ax.plot(gens, mean_curve, label=label, linewidth=2.0, color=color)

        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Поколение")
        ax.set_ylabel("Средний лучший фитнес (log)")
        ax.set_yscale("log")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.tight_layout()
    conv_path = results_dir / "convergence_comparison.png"
    fig.savefig(conv_path)
    plt.close(fig)

    print("\n=== 2. Влияние вероятности мутации инверсией (сценарий 15 точек, чистый ГА, 10 прогонов) ===")
    print("| Вероятность мутации | Допустимых прогонов | Средняя длина | Мин. длина |")
    print("|---:|---:|---:|---:|")
    hard_problem = scenarios["15 точек (плотный график)"]
    for mut_rate in (0.05, 0.15, 0.25, 0.40):
        runs = [
            run_ga(
                hard_problem,
                GAConfig(
                    population_size=80,
                    generations=200,
                    crossover_rate=0.85,
                    mutation_rate=mut_rate,
                    heuristic_init_ratio=0.0,
                    seed=s,
                ),
            )
            for s in seeds
        ]
        feas = [r for r in runs if r.best_evaluation.feasible]
        avg_d = statistics.mean(r.best_evaluation.total_distance for r in feas) if feas else float("nan")
        min_d = min(r.best_evaluation.total_distance for r in feas) if feas else float("nan")
        print(f"| {mut_rate:.2f} | {len(feas)}/{len(seeds)} | {avg_d:.2f} | {min_d:.2f} |")

    print(f"\nГрафик сходимости сохранён: {conv_path}")


if __name__ == "__main__":
    run_benchmark()
