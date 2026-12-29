"""Встроенные сценарии доставки (10, 12, 15 точек), генератор и JSON-сериализация."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

from tsptw import DeliveryPoint, TSPTWProblem


def _build_problem(name: str, raw_points: list[tuple[str, float, float, float, float, float]]) -> TSPTWProblem:
    points = tuple(
        DeliveryPoint(
            id=idx,
            name=pt_name,
            x=x,
            y=y,
            ready_time=ready,
            due_time=due,
            service_time=service,
        )
        for idx, (pt_name, x, y, ready, due, service) in enumerate(raw_points)
    )
    return TSPTWProblem(name=name, points=points)


def get_builtin_scenarios() -> dict[str, TSPTWProblem]:
    """Вернуть три типовых сценария на 10, 12 и 15 точек с нетривиальными временными окнами."""
    scenario_10 = _build_problem(
        "10 точек (городской цикл)",
        [
            ("Депо", 50.0, 50.0, 0.0, 650.0, 0.0),
            ("Точка 1", 28.0, 82.0, 220.0, 340.0, 5.0),
            ("Точка 2", 82.0, 68.0, 30.0, 110.0, 5.0),
            ("Точка 3", 45.0, 15.0, 130.0, 240.0, 5.0),
            ("Точка 4", 65.0, 72.0, 10.0, 85.0, 5.0),
            ("Точка 5", 15.0, 55.0, 185.0, 295.0, 5.0),
            ("Точка 6", 70.0, 20.0, 95.0, 190.0, 5.0),
            ("Точка 7", 52.0, 88.0, 245.0, 380.0, 5.0),
            ("Точка 8", 88.0, 42.0, 60.0, 145.0, 5.0),
            ("Точка 9", 20.0, 28.0, 155.0, 260.0, 5.0),
        ],
    )

    scenario_12 = _build_problem(
        "12 точек (районы доставки)",
        [
            ("Депо", 50.0, 50.0, 0.0, 780.0, 0.0),
            ("Точка 1", 78.0, 76.0, 260.0, 390.0, 5.0),
            ("Точка 2", 12.0, 52.0, 60.0, 145.0, 5.0),
            ("Точка 3", 62.0, 12.0, 160.0, 265.0, 5.0),
            ("Точка 4", 38.0, 62.0, 0.0, 65.0, 5.0),
            ("Точка 5", 92.0, 52.0, 225.0, 345.0, 5.0),
            ("Точка 6", 18.0, 24.0, 95.0, 190.0, 5.0),
            ("Точка 7", 55.0, 68.0, 315.0, 470.0, 5.0),
            ("Точка 8", 22.0, 78.0, 25.0, 105.0, 5.0),
            ("Точка 9", 85.0, 25.0, 190.0, 310.0, 5.0),
            ("Точка 10", 42.0, 16.0, 125.0, 230.0, 5.0),
            ("Точка 11", 60.0, 88.0, 290.0, 430.0, 5.0),
        ],
    )

    scenario_15 = _build_problem(
        "15 точек (плотный график)",
        [
            ("Депо", 50.0, 50.0, 0.0, 950.0, 0.0),
            ("Точка 1", 12.0, 36.0, 220.0, 370.0, 5.0),
            ("Точка 2", 75.0, 78.0, 25.0, 100.0, 5.0),
            ("Точка 3", 48.0, 10.0, 170.0, 290.0, 5.0),
            ("Точка 4", 92.0, 55.0, 80.0, 170.0, 5.0),
            ("Точка 5", 18.0, 84.0, 285.0, 450.0, 5.0),
            ("Точка 6", 60.0, 64.0, 0.0, 65.0, 5.0),
            ("Точка 7", 28.0, 18.0, 195.0, 330.0, 5.0),
            ("Точка 8", 84.0, 32.0, 110.0, 210.0, 5.0),
            ("Точка 9", 46.0, 74.0, 345.0, 530.0, 5.0),
            ("Точка 10", 90.0, 82.0, 45.0, 130.0, 5.0),
            ("Точка 11", 10.0, 60.0, 255.0, 410.0, 5.0),
            ("Точка 12", 68.0, 15.0, 140.0, 250.0, 5.0),
            ("Точка 13", 35.0, 46.0, 375.0, 575.0, 5.0),
            ("Точка 14", 38.0, 90.0, 315.0, 490.0, 5.0),
        ],
    )

    return {
        scenario_10.name: scenario_10,
        scenario_12.name: scenario_12,
        scenario_15.name: scenario_15,
    }


def generate_random_scenario(
    num_points: int = 12,
    seed: int | None = None,
    service_time: float = 5.0,
) -> TSPTWProblem:
    """Сгенерировать случайную задачу на 10-15 точек с гарантированной допустимостью.

    Для гарантии существования допустимого маршрута строится опорный обход,
    относительно которого назначаются временные окна с запасом.
    """
    if not 3 <= num_points <= 30:
        raise ValueError("Число точек должно быть в диапазоне от 3 до 30.")

    rng = random.Random(seed)
    coords: list[tuple[float, float]] = [(50.0, 50.0)]
    for _ in range(1, num_points):
        coords.append((round(rng.uniform(5.0, 95.0), 1), round(rng.uniform(5.0, 95.0), 1)))

    # Опорный случайный маршрут гарантирует существование хотя бы одного допустимого решения.
    reference_order = list(range(1, num_points))
    rng.shuffle(reference_order)

    arrivals: dict[int, float] = {}
    t = 0.0
    prev = 0
    for pt_id in reference_order:
        dist = math.hypot(coords[prev][0] - coords[pt_id][0], coords[prev][1] - coords[pt_id][1])
        t += dist
        arrivals[pt_id] = t
        t += service_time
        prev = pt_id

    return_dist = math.hypot(coords[prev][0] - coords[0][0], coords[prev][1] - coords[0][1])
    depot_due = math.ceil(t + return_dist + 120.0)

    points: list[DeliveryPoint] = [
        DeliveryPoint(0, "Депо", coords[0][0], coords[0][1], 0.0, float(depot_due), 0.0)
    ]
    for pt_id in range(1, num_points):
        arr = arrivals[pt_id]
        ready = max(0.0, round(arr - rng.uniform(25.0, 65.0)))
        due = round(arr + rng.uniform(35.0, 90.0))
        points.append(
            DeliveryPoint(
                id=pt_id,
                name=f"Точка {pt_id}",
                x=coords[pt_id][0],
                y=coords[pt_id][1],
                ready_time=ready,
                due_time=due,
                service_time=service_time,
            )
        )

    title = f"Случайный ({num_points} точек, seed={seed})" if seed is not None else f"Случайный ({num_points} точек)"
    return TSPTWProblem(name=title, points=tuple(points))


def save_scenario_json(problem: TSPTWProblem, path: str | Path) -> None:
    """Сохранить сценарий в JSON."""
    payload = {
        "name": problem.name,
        "points": [
            {
                "id": pt.id,
                "name": pt.name,
                "x": pt.x,
                "y": pt.y,
                "ready_time": pt.ready_time,
                "due_time": pt.due_time,
                "service_time": pt.service_time,
            }
            for pt in problem.points
        ],
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_scenario_json(path: str | Path) -> TSPTWProblem:
    """Загрузить сценарий из JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    points = tuple(
        DeliveryPoint(
            id=int(item["id"]),
            name=str(item["name"]),
            x=float(item["x"]),
            y=float(item["y"]),
            ready_time=float(item["ready_time"]),
            due_time=float(item["due_time"]),
            service_time=float(item.get("service_time", 0.0)),
        )
        for item in payload["points"]
    )
    return TSPTWProblem(name=str(payload.get("name", Path(path).stem)), points=points)
