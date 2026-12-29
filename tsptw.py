"""Модель упрощённой задачи коммивояжёра с временными окнами (TSPTW)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence


@dataclass(frozen=True)
class DeliveryPoint:
    """Точка маршрута: депо (id=0) или клиент (id>=1)."""

    id: int
    name: str
    x: float
    y: float
    ready_time: float
    due_time: float
    service_time: float = 0.0


@dataclass(frozen=True)
class StopSchedule:
    """Расписание посещения одной точки в маршруте."""

    step: int
    point_id: int
    name: str
    x: float
    y: float
    ready_time: float
    due_time: float
    arrival_time: float
    wait_time: float
    departure_time: float
    tardiness: float


@dataclass(frozen=True)
class RouteEvaluation:
    """Результат оценки маршрута."""

    route: tuple[int, ...]
    total_distance: float
    total_time: float
    total_wait: float
    total_tardiness: float
    feasible: bool
    fitness: float
    schedule: tuple[StopSchedule, ...]


@dataclass
class TSPTWProblem:
    """Постановка задачи TSPTW с матрицей расстояний и функцией оценки маршрута."""

    name: str
    points: tuple[DeliveryPoint, ...]
    distance_matrix: tuple[tuple[float, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.points = tuple(self.points)
        n = len(self.points)
        if n < 3:
            raise ValueError("Задача должна содержать минимум 3 точки (депо и 2 клиента).")

        for expected_id, pt in enumerate(self.points):
            if pt.id != expected_id:
                raise ValueError(f"Ожидался id={expected_id}, получено id={pt.id}.")
            if pt.ready_time > pt.due_time:
                raise ValueError(
                    f"Некорректное окно у точки {pt.name}: {pt.ready_time} > {pt.due_time}."
                )
            if pt.service_time < 0:
                raise ValueError(f"Отрицательное время обслуживания у точки {pt.name}.")

        self.distance_matrix = tuple(
            tuple(math.hypot(a.x - b.x, a.y - b.y) for b in self.points)
            for a in self.points
        )

    @property
    def num_points(self) -> int:
        return len(self.points)

    @property
    def customer_ids(self) -> tuple[int, ...]:
        return tuple(range(1, len(self.points)))

    def evaluate_cost(
        self,
        customer_order: Sequence[int],
        tardiness_weight: float = 100.0,
        infeasible_penalty: float = 1000.0,
    ) -> tuple[float, float, float, bool]:
        """Быстрая оценка (fitness, total_distance, total_tardiness, feasible) для цикла ГА."""
        depot = self.points[0]
        points = self.points
        matrix = self.distance_matrix

        current_time = depot.ready_time + depot.service_time
        total_distance = 0.0
        total_tardiness = 0.0
        prev_id = 0

        for pt_id in customer_order:
            pt = points[pt_id]
            dist = matrix[prev_id][pt_id]
            total_distance += dist
            arrival = current_time + dist
            if arrival < pt.ready_time:
                current_time = pt.ready_time + pt.service_time
            else:
                if arrival > pt.due_time:
                    total_tardiness += arrival - pt.due_time
                current_time = arrival + pt.service_time
            prev_id = pt_id

        dist = matrix[prev_id][0]
        total_distance += dist
        arrival = current_time + dist
        if arrival > depot.due_time:
            total_tardiness += arrival - depot.due_time

        feasible = total_tardiness <= 1e-9
        penalty = 0.0 if feasible else infeasible_penalty + tardiness_weight * total_tardiness
        return total_distance + penalty, total_distance, total_tardiness, feasible

    def evaluate(
        self,
        customer_order: Sequence[int],
        tardiness_weight: float = 100.0,
        infeasible_penalty: float = 1000.0,
    ) -> RouteEvaluation:
        """Оценить маршрут (замкнутый цикл 0 -> ... -> 0) с полным расписанием по точкам."""
        depot = self.points[0]
        full_route = (0, *customer_order, 0)

        current_time = depot.ready_time
        total_wait = 0.0

        schedule: list[StopSchedule] = [
            StopSchedule(
                step=0,
                point_id=depot.id,
                name=depot.name,
                x=depot.x,
                y=depot.y,
                ready_time=depot.ready_time,
                due_time=depot.due_time,
                arrival_time=current_time,
                wait_time=0.0,
                departure_time=current_time + depot.service_time,
                tardiness=0.0,
            )
        ]
        current_time += depot.service_time
        prev_id = 0

        for step, pt_id in enumerate(full_route[1:], start=1):
            pt = self.points[pt_id]
            dist = self.distance_matrix[prev_id][pt_id]
            arrival = current_time + dist
            wait = max(0.0, pt.ready_time - arrival)
            service_start = arrival + wait
            tardiness = max(0.0, arrival - pt.due_time)
            departure = service_start + pt.service_time

            total_wait += wait
            schedule.append(
                StopSchedule(
                    step=step,
                    point_id=pt.id,
                    name=pt.name,
                    x=pt.x,
                    y=pt.y,
                    ready_time=pt.ready_time,
                    due_time=pt.due_time,
                    arrival_time=arrival,
                    wait_time=wait,
                    departure_time=departure,
                    tardiness=tardiness,
                )
            )
            current_time = departure
            prev_id = pt_id

        fitness, total_distance, total_tardiness, feasible = self.evaluate_cost(
            customer_order,
            tardiness_weight=tardiness_weight,
            infeasible_penalty=infeasible_penalty,
        )

        return RouteEvaluation(
            route=full_route,
            total_distance=total_distance,
            total_time=current_time - depot.ready_time,
            total_wait=total_wait,
            total_tardiness=total_tardiness,
            feasible=feasible,
            fitness=fitness,
            schedule=tuple(schedule),
        )
