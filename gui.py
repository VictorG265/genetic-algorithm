"""Графический интерфейс (Tkinter + Matplotlib) для оптимизатора маршрута TSPTW."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ga import GAConfig, GAResult, run_ga
from scenarios import (
    generate_random_scenario,
    get_builtin_scenarios,
    load_scenario_json,
    save_scenario_json,
)
from tsptw import TSPTWProblem


class DeliveryOptimizerApp:
    """Главное окно приложения оптимизации маршрута доставки."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Оптимизатор маршрута доставки — ГА (TSPTW)")
        self.root.geometry("1360x850")
        self.root.minsize(1120, 720)

        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")

        self.scenarios = get_builtin_scenarios()
        first_name = next(iter(self.scenarios))
        self.current_problem: TSPTWProblem = self.scenarios[first_name]

        self._build_vars(first_name)
        self._build_layout()
        self._show_problem_preview()

    def _build_vars(self, initial_scenario: str) -> None:
        self.scenario_var = tk.StringVar(value=initial_scenario)
        self.random_points_var = tk.StringVar(value="12")

        self.pop_size_var = tk.StringVar(value="80")
        self.generations_var = tk.StringVar(value="250")
        self.crossover_var = tk.StringVar(value="0.85")
        self.mutation_var = tk.StringVar(value="0.25")
        self.tournament_var = tk.StringVar(value="3")
        self.elite_var = tk.StringVar(value="2")
        self.heuristic_var = tk.StringVar(value="0.00")
        self.seed_var = tk.StringVar(value="42")

        self.summary_var = tk.StringVar(value="Выберите сценарий и нажмите «Запустить ГА».")

    def _build_layout(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(self.root, padding=10)
        sidebar.grid(row=0, column=0, sticky="ns")

        self._build_sidebar(sidebar)

        main_pane = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        main_pane.grid(row=0, column=1, sticky="nsew", padx=(0, 10), pady=10)

        plot_frame = ttk.Frame(main_pane)
        table_frame = ttk.Frame(main_pane)
        main_pane.add(plot_frame, weight=3)
        main_pane.add(table_frame, weight=2)

        self._build_plots(plot_frame)
        self._build_table(table_frame)

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        # Блок 1: Выбор и загрузка данных
        data_box = ttk.LabelFrame(parent, text="Сценарий доставки", padding=8)
        data_box.pack(fill="x", pady=(0, 8))

        ttk.Label(data_box, text="Встроенный набор:").pack(anchor="w")
        combo = ttk.Combobox(
            data_box,
            textvariable=self.scenario_var,
            values=list(self.scenarios.keys()),
            state="readonly",
            width=30,
        )
        combo.pack(fill="x", pady=(2, 6))
        combo.bind("<<ComboboxSelected>>", self._on_select_scenario)

        rand_row = ttk.Frame(data_box)
        rand_row.pack(fill="x", pady=2)
        ttk.Label(rand_row, text="Точек (10–15):").pack(side="left")
        ttk.Spinbox(
            rand_row,
            from_=10,
            to=15,
            textvariable=self.random_points_var,
            width=5,
        ).pack(side="left", padx=6)
        ttk.Button(rand_row, text="Случайный", command=self._on_generate_random).pack(
            side="right", fill="x", expand=True
        )

        io_row = ttk.Frame(data_box)
        io_row.pack(fill="x", pady=(6, 0))
        ttk.Button(io_row, text="Открыть JSON", command=self._on_load_json).pack(
            side="left", fill="x", expand=True, padx=(0, 3)
        )
        ttk.Button(io_row, text="Сохранить JSON", command=self._on_save_json).pack(
            side="left", fill="x", expand=True, padx=(3, 0)
        )

        # Блок 2: Параметры генетического алгоритма
        param_box = ttk.LabelFrame(parent, text="Параметры ГА", padding=8)
        param_box.pack(fill="x", pady=(0, 8))
        param_box.columnconfigure(1, weight=1)

        fields = [
            ("Размер популяции:", self.pop_size_var),
            ("Число поколений:", self.generations_var),
            ("Кроссовер OX (0..1):", self.crossover_var),
            ("Мутация инверсией (0..1):", self.mutation_var),
            ("Размер турнира:", self.tournament_var),
            ("Элитизм (особей):", self.elite_var),
            ("Эвристич. иниц. (0..1):", self.heuristic_var),
            ("Seed (пусто = случ.):", self.seed_var),
        ]
        for row_idx, (label_text, var) in enumerate(fields):
            ttk.Label(param_box, text=label_text).grid(
                row=row_idx, column=0, sticky="w", pady=2, padx=(0, 8)
            )
            ttk.Entry(param_box, textvariable=var, width=10).grid(
                row=row_idx, column=1, sticky="ew", pady=2
            )

        # Блок 3: Действия
        btn_box = ttk.Frame(parent)
        btn_box.pack(fill="x", pady=(0, 8))
        ttk.Button(btn_box, text="Запустить ГА", command=self._on_run_ga).pack(
            fill="x", pady=(0, 4)
        )
        ttk.Button(
            btn_box,
            text="Сравнить: чистый ГА vs с эвристикой",
            command=self._on_compare_ga,
        ).pack(fill="x")

        # Блок 4: Сводка результатов
        res_box = ttk.LabelFrame(parent, text="Итог оптимизации", padding=8)
        res_box.pack(fill="both", expand=True)
        ttk.Label(
            res_box,
            textvariable=self.summary_var,
            justify="left",
            wraplength=260,
        ).pack(anchor="nw", fill="both", expand=True)

    def _build_plots(self, parent: ttk.Frame) -> None:
        self.figure = Figure(figsize=(7.2, 3.4), dpi=96)
        self.ax_route = self.figure.add_subplot(1, 2, 1)
        self.ax_conv = self.figure.add_subplot(1, 2, 2)
        self.figure.tight_layout(pad=1.8)

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        widget = self.canvas.get_tk_widget()
        widget.configure(width=400, height=260)
        widget.pack(fill="both", expand=True)

    def _build_table(self, parent: ttk.Frame) -> None:
        columns = (
            "step",
            "point",
            "coords",
            "window",
            "arrival",
            "wait",
            "departure",
            "tardiness",
            "status",
        )
        headers = {
            "step": "Шаг",
            "point": "Точка",
            "coords": "Координаты",
            "window": "Окно [e, l]",
            "arrival": "Прибытие",
            "wait": "Ожидание",
            "departure": "Отправление",
            "tardiness": "Опоздание",
            "status": "Статус",
        }
        widths = {
            "step": 45,
            "point": 95,
            "coords": 95,
            "window": 95,
            "arrival": 80,
            "wait": 80,
            "departure": 90,
            "tardiness": 85,
            "status": 90,
        }

        self.tree = ttk.Treeview(parent, columns=columns, show="headings", height=10)
        for col in columns:
            self.tree.heading(col, text=headers[col])
            self.tree.column(col, width=widths[col], anchor="center")

        self.tree.tag_configure("late", background="#fde2e2")
        self.tree.tag_configure("ok", background="#eaf7ea")
        self.tree.tag_configure("depot", background="#eaf1fb")

        vsb = ttk.Scrollbar(parent, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    def _parse_config(self, heuristic_override: float | None = None) -> GAConfig | None:
        try:
            seed_raw = self.seed_var.get().strip()
            seed = int(seed_raw) if seed_raw else None
            heuristic_ratio = (
                heuristic_override
                if heuristic_override is not None
                else float(self.heuristic_var.get().replace(",", "."))
            )
            return GAConfig(
                population_size=int(self.pop_size_var.get()),
                generations=int(self.generations_var.get()),
                crossover_rate=float(self.crossover_var.get().replace(",", ".")),
                mutation_rate=float(self.mutation_var.get().replace(",", ".")),
                tournament_size=int(self.tournament_var.get()),
                elite_count=int(self.elite_var.get()),
                heuristic_init_ratio=heuristic_ratio,
                seed=seed,
            )
        except ValueError as exc:
            messagebox.showerror("Ошибка параметров", str(exc))
            return None

    def _on_select_scenario(self, _event: tk.Event) -> None:
        name = self.scenario_var.get()
        if name in self.scenarios:
            self.current_problem = self.scenarios[name]
            self._show_problem_preview()

    def _on_generate_random(self) -> None:
        try:
            n = int(self.random_points_var.get())
            seed_raw = self.seed_var.get().strip()
            seed = int(seed_raw) if seed_raw else None
            self.current_problem = generate_random_scenario(num_points=n, seed=seed)
            self._show_problem_preview()
        except ValueError as exc:
            messagebox.showerror("Ошибка генерации", str(exc))

    def _on_load_json(self) -> None:
        path = filedialog.askopenfilename(
            title="Загрузить сценарий JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.current_problem = load_scenario_json(path)
            self._show_problem_preview()
        except Exception as exc:
            messagebox.showerror("Ошибка загрузки", str(exc))

    def _on_save_json(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Сохранить сценарий JSON",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            save_scenario_json(self.current_problem, path)
        except Exception as exc:
            messagebox.showerror("Ошибка сохранения", str(exc))

    def _on_run_ga(self) -> None:
        config = self._parse_config()
        if config is None:
            return
        result = run_ga(self.current_problem, config)
        self._render_single_result(result)

    def _on_compare_ga(self) -> None:
        pure_cfg = self._parse_config(heuristic_override=0.0)
        if pure_cfg is None:
            return
        heur_cfg = self._parse_config(heuristic_override=0.25)
        if heur_cfg is None:
            return

        pure_res = run_ga(self.current_problem, pure_cfg)
        heur_res = run_ga(self.current_problem, heur_cfg)

        best_res = (
            heur_res
            if heur_res.best_evaluation.fitness <= pure_res.best_evaluation.fitness
            else pure_res
        )
        self._plot_route(best_res)
        self._populate_schedule_table(best_res)

        self.ax_conv.clear()
        gens = range(len(pure_res.best_fitness_history))
        self.ax_conv.plot(
            gens,
            pure_res.best_fitness_history,
            label=f"Чистый ГА (0%): {pure_res.best_evaluation.total_distance:.1f}",
            linewidth=2.0,
            color="#1f77b4",
        )
        self.ax_conv.plot(
            gens,
            heur_res.best_fitness_history,
            label=f"ГА + эвристика (25%): {heur_res.best_evaluation.total_distance:.1f}",
            linewidth=2.0,
            color="#d95f02",
        )
        self.ax_conv.set_title("Сравнение сходимости")
        self.ax_conv.set_xlabel("Поколение")
        self.ax_conv.set_ylabel("Лучший фитнес")
        max_fit = max(pure_res.best_fitness_history[0], heur_res.best_fitness_history[0])
        min_fit = min(pure_res.best_fitness_history[-1], heur_res.best_fitness_history[-1])
        if min_fit > 0 and max_fit > 5 * min_fit:
            self.ax_conv.set_yscale("log")
        self.ax_conv.grid(True, which="both", linestyle="--", alpha=0.35)
        self.ax_conv.legend(loc="best", fontsize=8)
        self.figure.tight_layout(pad=1.8)
        self.canvas.draw()

        p_ev = pure_res.best_evaluation
        h_ev = heur_res.best_evaluation
        route_str = " → ".join(map(str, best_res.best_evaluation.route))
        self.summary_var.set(
            f"Сценарий: {self.current_problem.name}\n\n"
            f"Чистый ГА (OX + инверсия):\n"
            f"  Длина: {p_ev.total_distance:.2f} | Опоздание: {p_ev.total_tardiness:.2f}\n"
            f"  Допустим: {'Да' if p_ev.feasible else 'Нет'} | Время: {pure_res.elapsed_sec*1000:.1f} мс\n\n"
            f"ГА + эвристич. иниц. (25%):\n"
            f"  Длина: {h_ev.total_distance:.2f} | Опоздание: {h_ev.total_tardiness:.2f}\n"
            f"  Допустим: {'Да' if h_ev.feasible else 'Нет'} | Время: {heur_res.elapsed_sec*1000:.1f} мс\n\n"
            f"Лучший маршрут:\n{route_str}"
        )

    def _show_problem_preview(self) -> None:
        self.ax_route.clear()
        for pt in self.current_problem.points:
            is_depot = pt.id == 0
            marker = "s" if is_depot else "o"
            color = "#1f77b4" if is_depot else "#555555"
            size = 90 if is_depot else 55
            self.ax_route.scatter(pt.x, pt.y, c=color, marker=marker, s=size, zorder=4)
            label = f"0 (Депо)" if is_depot else f"{pt.id} [{pt.ready_time:.0f},{pt.due_time:.0f}]"
            self.ax_route.annotate(
                label,
                (pt.x, pt.y),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
        self.ax_route.set_title(f"{self.current_problem.name} ({self.current_problem.num_points} точек)")
        self.ax_route.set_xlabel("X")
        self.ax_route.set_ylabel("Y")
        self.ax_route.set_xlim(0, 102)
        self.ax_route.set_ylim(0, 102)
        self.ax_route.grid(True, linestyle="--", alpha=0.35)

        self.ax_conv.clear()
        self.ax_conv.set_title("График сходимости ГА")
        self.ax_conv.set_xlabel("Поколение")
        self.ax_conv.set_ylabel("Фитнес")
        self.ax_conv.grid(True, linestyle="--", alpha=0.35)
        self.figure.tight_layout(pad=1.8)
        self.canvas.draw()

        for row in self.tree.get_children():
            self.tree.delete(row)
        for pt in self.current_problem.points:
            tag = "depot" if pt.id == 0 else ""
            self.tree.insert(
                "",
                "end",
                values=(
                    "—",
                    pt.name,
                    f"({pt.x:.1f}, {pt.y:.1f})",
                    f"[{pt.ready_time:.0f}, {pt.due_time:.0f}]",
                    "—",
                    "—",
                    "—",
                    "—",
                    "Депо" if pt.id == 0 else "Ожидание расчёта",
                ),
                tags=(tag,) if tag else (),
            )

        self.summary_var.set(
            f"Загружен сценарий:\n{self.current_problem.name}\n"
            f"Точек: {self.current_problem.num_points} (депо + {self.current_problem.num_points - 1} клиентов).\n\n"
            "Нажмите «Запустить ГА» для расчёта маршрута."
        )

    def _render_single_result(self, result: GAResult) -> None:
        self._plot_route(result)
        self._populate_schedule_table(result)

        self.ax_conv.clear()
        gens = range(len(result.best_fitness_history))
        self.ax_conv.plot(gens, result.best_fitness_history, label="Лучший фитнес", linewidth=2.0, color="#1f77b4")
        self.ax_conv.plot(gens, result.avg_fitness_history, label="Средний фитнес", linewidth=1.4, color="#888888", alpha=0.8)
        self.ax_conv.set_title("Сходимость генетического алгоритма")
        self.ax_conv.set_xlabel("Поколение")
        self.ax_conv.set_ylabel("Фитнес")
        if result.best_fitness_history[-1] > 0 and result.avg_fitness_history[0] > 5 * result.best_fitness_history[-1]:
            self.ax_conv.set_yscale("log")
        self.ax_conv.grid(True, which="both", linestyle="--", alpha=0.35)
        self.ax_conv.legend(loc="best", fontsize=8)
        self.figure.tight_layout(pad=1.8)
        self.canvas.draw()

        ev = result.best_evaluation
        status_text = "Допустимый (в рамках окон)" if ev.feasible else "Нарушены окна"
        first_gen = (
            str(result.first_feasible_generation)
            if result.first_feasible_generation is not None
            else "не найден"
        )
        route_str = " → ".join(map(str, ev.route))
        self.summary_var.set(
            f"Сценарий: {self.current_problem.name}\n"
            f"Статус: {status_text}\n"
            f"Длина маршрута: {ev.total_distance:.2f}\n"
            f"Общее время: {ev.total_time:.2f}\n"
            f"Суммарное ожидание: {ev.total_wait:.2f}\n"
            f"Суммарное опоздание: {ev.total_tardiness:.2f}\n"
            f"Фитнес: {ev.fitness:.2f}\n"
            f"1-е допустимое поколение: {first_gen}\n"
            f"Время расчёта: {result.elapsed_sec * 1000:.1f} мс\n\n"
            f"Маршрут:\n{route_str}"
        )

    def _plot_route(self, result: GAResult) -> None:
        self.ax_route.clear()
        ev = result.best_evaluation
        points = self.current_problem.points

        # Стрелки направленного маршрута
        for a_id, b_id in zip(ev.route[:-1], ev.route[1:]):
            a, b = points[a_id], points[b_id]
            self.ax_route.annotate(
                "",
                xy=(b.x, b.y),
                xytext=(a.x, a.y),
                arrowprops=dict(arrowstyle="-|>", color="#2b6cb0", lw=1.4, shrinkA=6, shrinkB=6),
                zorder=2,
            )

        late_ids = {s.point_id for s in ev.schedule if s.tardiness > 1e-9}
        for pt in points:
            if pt.id == 0:
                color, marker, size = "#1f77b4", "s", 95
                label = "0 (Депо)"
            elif pt.id in late_ids:
                color, marker, size = "#d62728", "o", 70
                label = f"{pt.id} [{pt.ready_time:.0f},{pt.due_time:.0f}]"
            else:
                color, marker, size = "#2ca02c", "o", 65
                label = f"{pt.id} [{pt.ready_time:.0f},{pt.due_time:.0f}]"

            self.ax_route.scatter(pt.x, pt.y, c=color, marker=marker, s=size, zorder=4, edgecolors="white", linewidths=0.8)
            self.ax_route.annotate(
                label,
                (pt.x, pt.y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.2,
            )

        status_badge = "OK" if ev.feasible else "ШТРАФ"
        self.ax_route.set_title(f"Маршрут: длина {ev.total_distance:.2f} ({status_badge})", fontsize=10)
        self.ax_route.set_xlabel("X", fontsize=9)
        self.ax_route.set_ylabel("Y", fontsize=9)
        self.ax_route.set_xlim(-2, 106)
        self.ax_route.set_ylim(-2, 104)
        self.ax_route.grid(True, linestyle="--", alpha=0.35)

    def _populate_schedule_table(self, result: GAResult) -> None:
        for row in self.tree.get_children():
            self.tree.delete(row)

        for stop in result.best_evaluation.schedule:
            if stop.point_id == 0:
                status, tag = "Депо", "depot"
            elif stop.tardiness > 1e-9:
                status, tag = "Опоздание", "late"
            else:
                status, tag = "Вовремя", "ok"

            self.tree.insert(
                "",
                "end",
                values=(
                    stop.step,
                    f"{stop.name} ({stop.point_id})",
                    f"({stop.x:.1f}, {stop.y:.1f})",
                    f"[{stop.ready_time:.0f}, {stop.due_time:.0f}]",
                    f"{stop.arrival_time:.1f}",
                    f"{stop.wait_time:.1f}",
                    f"{stop.departure_time:.1f}",
                    f"{stop.tardiness:.1f}",
                    status,
                ),
                tags=(tag,),
            )


def launch_gui() -> None:
    """Запустить оконное приложение."""
    root = tk.Tk()
    DeliveryOptimizerApp(root)
    root.mainloop()
