"""
Дискретный планировщик координатной сетки 4x4 и геометрии центрированных фигур роя «Змейка».

Соответствует обновлённому Регламенту ТУСУР:
- Поле 4x4 клетки, центр каждой клетки совпадает с центром ArUco-метки (`0..15`, углы: `0, 3, 12, 15`).
- Перемещение строго между соседними узлами сетки (ортогонально и по диагонали, повороты кратно 45°).
- Все 4 замкнутые фигуры (`0` — Квадрат, `3` — Прямоугольник, `12` — Трапеция, `15` — Ромб)
  строятся ОТНОСИТЕЛЬНО ЦЕНТРА ПОЛЯ: их координаты на сетке фиксированы и НЕ зависят от стартового угла лидера.
- Поддерживается A*-планирование подлёта ведомого строго в хвост по следу в обход занятых узлов
  и проверка безопасных интервалов перед синхронной посадкой в текущих узлах сетки.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable

import config

Point2D = tuple[float, float]
GridIdx = tuple[int, int]

# 8 допустимых направлений шага «змейки» (кратно 45°)
DIRECTIONS_8: tuple[GridIdx, ...] = (
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
)


@dataclass(frozen=True)
class FigurePlan:
    marker_id: int
    name: str
    center_xy: Point2D
    entry_node: Point2D
    key_vertices: list[Point2D]
    step_nodes: list[Point2D]  # Поузловая развёртка замкнутого контура (включая возврат в entry_node)


class GridPlanner:
    """Координатная сетка 4x4 полётной зоны и алгоритмы дискретного движения роя."""

    def __init__(
        self,
        step: float | None = None,
        min_x: float | None = None,
        max_x: float | None = None,
        min_y: float | None = None,
        max_y: float | None = None,
        origin_x: float | None = None,
        origin_y: float | None = None,
    ) -> None:
        self.step = float(config.GRID_STEP if step is None else step)
        if self.step <= 0:
            raise ValueError(f"GRID_STEP должен быть > 0, получено: {self.step}")

        self.min_x = float(config.FIELD_MIN_X if min_x is None else min_x)
        self.max_x = float(config.FIELD_MAX_X if max_x is None else max_x)
        self.min_y = float(config.FIELD_MIN_Y if min_y is None else min_y)
        self.max_y = float(config.FIELD_MAX_Y if max_y is None else max_y)

        # Начало отсчёта целочисленных индексов узлов (ix = 0..cols-1, iy = 0..rows-1)
        self.origin_x = float(self.min_x if origin_x is None else origin_x)
        self.origin_y = float(self.min_y if origin_y is None else origin_y)

        self.min_ix = int(round((self.min_x - self.origin_x) / self.step))
        self.max_ix = int(round((self.max_x - self.origin_x) / self.step))
        self.min_iy = int(round((self.min_y - self.origin_y) / self.step))
        self.max_iy = int(round((self.max_y - self.origin_y) / self.step))

        self.xs: list[float] = [
            round(self.origin_x + ix * self.step, 4)
            for ix in range(self.min_ix, self.max_ix + 1)
        ]
        self.ys: list[float] = [
            round(self.origin_y + iy * self.step, 4)
            for iy in range(self.min_iy, self.max_iy + 1)
        ]

    @property
    def center_xy(self) -> Point2D:
        return (
            round(0.5 * (self.min_x + self.max_x), 4),
            round(0.5 * (self.min_y + self.max_y), 4),
        )

    @property
    def cols_count(self) -> int:
        return len(self.xs)

    @property
    def rows_count(self) -> int:
        return len(self.ys)

    def xy_to_idx(self, xy: Point2D, clamp: bool = True) -> GridIdx:
        ix = int(round((xy[0] - self.origin_x) / self.step))
        iy = int(round((xy[1] - self.origin_y) / self.step))
        if clamp:
            ix = max(self.min_ix, min(self.max_ix, ix))
            iy = max(self.min_iy, min(self.max_iy, iy))
        return (ix, iy)

    def idx_to_xy(self, idx: GridIdx) -> Point2D:
        return (
            round(self.origin_x + idx[0] * self.step, 3),
            round(self.origin_y + idx[1] * self.step, 3),
        )

    def snap_node(self, xy: Point2D, clamp: bool = True) -> Point2D:
        """Привязывает произвольные мировые координаты (X, Y) к ближайшему узлу сетки."""
        return self.idx_to_xy(self.xy_to_idx(xy, clamp=clamp))

    def idx_to_cell_marker_id(self, idx: GridIdx) -> int | None:
        """Возвращает расчётный номер клетки/метки `0..15` на поле 4x4 для индекса узла `(ix, iy)`."""
        col = idx[0] - self.min_ix
        row = idx[1] - self.min_iy
        if 0 <= row < len(config.ARUCO_GRID_LAYOUT_4X4) and 0 <= col < len(config.ARUCO_GRID_LAYOUT_4X4[row]):
            return int(config.ARUCO_GRID_LAYOUT_4X4[row][col])
        return None

    def in_bounds_idx(self, idx: GridIdx) -> bool:
        return self.min_ix <= idx[0] <= self.max_ix and self.min_iy <= idx[1] <= self.max_iy

    def is_adjacent(self, a: Point2D, b: Point2D) -> bool:
        """Проверяет, что переход a -> b осуществляется ровно в соседний узел (вкл. диагональ 45°)."""
        ia = self.xy_to_idx(a, clamp=False)
        ib = self.xy_to_idx(b, clamp=False)
        dx = abs(ib[0] - ia[0])
        dy = abs(ib[1] - ia[1])
        return (dx <= 1 and dy <= 1) and not (dx == 0 and dy == 0)

    def expand_segment_steps(self, start_xy: Point2D, target_xy: Point2D) -> list[Point2D]:
        """
        Разворачивает переход от start_xy к target_xy в последовательность соседних узлов сетки
        (шаги кратно 45°, без пропуска промежуточных вершин).
        """
        cur = self.xy_to_idx(start_xy, clamp=True)
        goal = self.xy_to_idx(target_xy, clamp=True)
        steps: list[Point2D] = []
        while cur != goal:
            dx = goal[0] - cur[0]
            dy = goal[1] - cur[1]
            sx = 0 if dx == 0 else (1 if dx > 0 else -1)
            sy = 0 if dy == 0 else (1 if dy > 0 else -1)
            cur = (cur[0] + sx, cur[1] + sy)
            steps.append(self.idx_to_xy(cur))
        return steps

    def plan_safe_path(
        self,
        start_xy: Point2D,
        goal_xy: Point2D,
        blocked_xy: Iterable[Point2D] = (),
        tail_xy_for_rear_entry: Point2D | None = None,
    ) -> list[Point2D]:
        """
        Планировщик A* по 8-связной сетке для безопасного подлёта ведомого в хвост:
        - обходит все занятые узлы `blocked_xy` (зависшую цепочку и наземные дроны);
        - если задан `tail_xy_for_rear_entry`, поощряет заход в узел хвоста строго сзади по линии следа.
        """
        start = self.xy_to_idx(start_xy, clamp=True)
        goal = self.xy_to_idx(goal_xy, clamp=True)
        if start == goal:
            return []

        blocked: set[GridIdx] = {self.xy_to_idx(p, clamp=True) for p in blocked_xy}
        blocked.discard(start)
        blocked.discard(goal)

        rear_dir: tuple[float, float] | None = None
        if tail_xy_for_rear_entry is not None:
            tail_idx = self.xy_to_idx(tail_xy_for_rear_entry, clamp=True)
            vx = float(goal[0] - tail_idx[0])
            vy = float(goal[1] - tail_idx[1])
            norm = math.hypot(vx, vy)
            if norm > 1e-6:
                rear_dir = (vx / norm, vy / norm)

        def heuristic(a: GridIdx, b: GridIdx) -> float:
            dx = abs(a[0] - b[0])
            dy = abs(a[1] - b[1])
            return (max(dx, dy) - min(dx, dy)) + math.sqrt(2.0) * min(dx, dy)

        open_heap: list[tuple[float, int, GridIdx]] = [(heuristic(start, goal), 0, start)]
        g_score: dict[GridIdx, float] = {start: 0.0}
        came_from: dict[GridIdx, GridIdx] = {}
        tie_counter = 0

        while open_heap:
            _, _, current = heapq.heappop(open_heap)
            if current == goal:
                rev_path: list[Point2D] = []
                node = current
                while node != start:
                    rev_path.append(self.idx_to_xy(node))
                    node = came_from[node]
                rev_path.reverse()
                return rev_path

            for dx, dy in DIRECTIONS_8:
                nxt = (current[0] + dx, current[1] + dy)
                if not self.in_bounds_idx(nxt) or nxt in blocked:
                    continue

                # Запрещаем диагональное проскальзывание вплотную между занятыми узлами
                if dx != 0 and dy != 0:
                    if (current[0] + dx, current[1]) in blocked or (current[0], current[1] + dy) in blocked:
                        continue

                move_cost = math.sqrt(2.0) if (dx != 0 and dy != 0) else 1.0
                if nxt != goal:
                    for bx, by in blocked:
                        if max(abs(nxt[0] - bx), abs(nxt[1] - by)) <= 1:
                            move_cost += 0.65

                if nxt == goal and rear_dir is not None:
                    step_norm = math.hypot(dx, dy)
                    ux, uy = dx / step_norm, dy / step_norm
                    forward_x, forward_y = -rear_dir[0], -rear_dir[1]
                    alignment = ux * forward_x + uy * forward_y
                    move_cost += (1.0 - alignment) * 2.5

                tentative = g_score[current] + move_cost
                if tentative < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = tentative
                    tie_counter += 1
                    heapq.heappush(open_heap, (tentative + heuristic(nxt, goal), tie_counter, nxt))

        return self.expand_segment_steps(start_xy, goal_xy)

    def build_search_route(self, start_xy: Point2D) -> list[Point2D]:
        """
        Строит полный маршрут обхода всех 16 узлов сетки 4x4 «змейкой» (boustrophedon),
        начиная от стартового узла лидера. Все переходы — строго по соседним узлам.
        """
        start_node = self.snap_node(start_xy, clamp=True)
        cx, cy = self.center_xy

        ys = list(self.ys) if start_node[1] <= cy else list(reversed(self.ys))
        base_xs = list(self.xs) if start_node[0] <= cx else list(reversed(self.xs))

        waypoints: list[Point2D] = []
        cur = start_node
        for row_i, y in enumerate(ys):
            row_xs = base_xs if (row_i % 2 == 0) else list(reversed(base_xs))
            for x in row_xs:
                target = (round(x, 3), round(y, 3))
                for step_pt in self.expand_segment_steps(cur, target):
                    waypoints.append(step_pt)
                    cur = step_pt
        return waypoints

    def build_figure_plan(
        self, marker_id: int, _unused_start_xy: Point2D | None = None
    ) -> FigurePlan:
        """
        Строит замкнутую фигуру ОТНОСИТЕЛЬНО ЦЕНТРА ПОЛЯ (п. 2.1.4 и Приложение 3 регламента):
        - Узлы фигуры фиксированы относительно координатной сетки и центра поля `(cx, cy)`
          и НЕ зависят от того, из какого угла (`0, 3, 12, 15`) стартовал лидер!
        - Первая вершина `entry_node` является точкой входа в фигуру и точкой замыкания контура.
        """
        if marker_id not in config.FIGURES:
            marker_id = config.DEFAULT_FIGURE_ID
        fig_name = config.FIGURES[marker_id]
        cx, cy = self.center_xy

        if (
            marker_id in config.CUSTOM_CENTER_FIGURES_METERS
            and len(config.CUSTOM_CENTER_FIGURES_METERS[marker_id]) >= 4
        ):
            raw_pts = [
                (cx + dx_m, cy + dy_m)
                for (dx_m, dy_m) in config.CUSTOM_CENTER_FIGURES_METERS[marker_id]
            ]
        else:
            step_offsets = config.CENTER_FIGURES_OFFSET_STEPS.get(
                marker_id, config.CENTER_FIGURES_OFFSET_STEPS[config.DEFAULT_FIGURE_ID]
            )
            raw_pts = [
                (cx + du * self.step, cy + dv * self.step)
                for (du, dv) in step_offsets
            ]

        key_vertices: list[Point2D] = [self.snap_node(pt, clamp=True) for pt in raw_pts]
        if key_vertices[-1] != key_vertices[0]:
            key_vertices.append(key_vertices[0])

        entry_node = key_vertices[0]
        step_nodes: list[Point2D] = []
        cur = entry_node
        for vertex in key_vertices[1:]:
            seg_steps = self.expand_segment_steps(cur, vertex)
            step_nodes.extend(seg_steps)
            if seg_steps:
                cur = seg_steps[-1]

        return FigurePlan(
            marker_id=marker_id,
            name=fig_name,
            center_xy=(round(cx, 3), round(cy, 3)),
            entry_node=entry_node,
            key_vertices=key_vertices,
            step_nodes=step_nodes,
        )

    def find_nearest_free_adjacent_node(
        self, cur_xy: Point2D, occupied_xy: Iterable[Point2D]
    ) -> Point2D | None:
        """Находит ближайший свободный соседний узел сетки (для безопасного разведения перед посадкой)."""
        cur_idx = self.xy_to_idx(cur_xy, clamp=True)
        occ_idx = {self.xy_to_idx(p, clamp=True) for p in occupied_xy}
        for dx, dy in DIRECTIONS_8:
            cand = (cur_idx[0] + dx, cur_idx[1] + dy)
            if self.in_bounds_idx(cand) and cand not in occ_idx:
                return self.idx_to_xy(cand)
        return None


def quantize_yaw_45_rad(from_xy: Point2D, to_xy: Point2D, fallback_yaw: float = 0.0) -> float:
    """Округляет целевой курс перехода `from_xy -> to_xy` строго до шага 45° (pi/4 рад)."""
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    if math.hypot(dx, dy) < 1e-4:
        return fallback_yaw
    raw_angle = math.atan2(dy, dx)
    step_rad = math.pi / 4.0
    return round(raw_angle / step_rad) * step_rad


def select_follower_for_dispatch(
    ground_candidates: dict[int, Point2D],
    entry_xy: Point2D,
    fallback_ids: Iterable[int] = (),
    excluded_ids: Iterable[int] = (),
) -> int | None:
    """
    Детерминированный выбор лидером одного конкретного `target_drone_id` для взлёта по ESP-NOW (п. 2.1.3):
    1) Если в эфире есть свежие координаты ожидающих на земле ведомых (`ground_candidates`),
       выбирает ближайшего к узлу хвоста `entry_xy` (при близких дистанциях — меньший `drone_id`).
    2) Если координаты части ведомых ещё не получены, использует детерминированный порядок `fallback_ids`
       (исключая уже встроенных и неответивших `excluded_ids`), чтобы исключить зависание или двойной взлёт.
    """
    excl = {int(x) for x in excluded_ids}
    valid_live = {int(did): pos for did, pos in ground_candidates.items() if int(did) not in excl}
    if valid_live:
        scored = sorted(
            valid_live.items(),
            key=lambda item: (round(math.hypot(item[1][0] - entry_xy[0], item[1][1] - entry_xy[1]), 2), item[0]),
        )
        return scored[0][0]

    for fid in sorted(int(x) for x in fallback_ids):
        if fid not in excl:
            return fid
    return None
