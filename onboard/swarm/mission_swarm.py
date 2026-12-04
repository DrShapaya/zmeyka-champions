"""
ЗАЧЁТНАЯ ПОПЫТКА РОЕМ ИЗ 3 ДРОНОВ (обновлённый Регламент ТУСУР, ноябрь).

ЕДИНЫЙ ПРОГРАММНЫЙ КОД ДЛЯ ВСЕХ 3 ДРОНОВ КОМАНДЫ «ЧЕМПИОНЫ» (`team_id = 44`):
- Роль определяется автоматически по `DRONE_ID` в `config.py` (`31` — Лидер; `32, 33` — Ведомые).
- Поле 4x4 ArUco-метки (`0..15`); угловые метки фигур Приложения 3:
  `0` — Квадрат, `3` — Прямоугольник, `12` — Трапеция, `15` — Ромб.
- Тайминги (п. 2.1 и п. 2.2): слот попытки = 900 с (15 мин), лимит запуска = 600 с (10 мин,
  безопасная автопосадка на 585 с), лимит сборки цепочки = 180 с (3 мин).
- Двухэтапное распознавание квадратных коробок (`синий` / `голубой`, голосование >= 2 из 3 кадров,
  строго однократный учёт каждой коробки).
- Централизованная диспетчеризация ведомых лидером по ESP-NOW (п. 2.1.3): лидер явно назначает
  конкретный `target_drone_id` (по приоритету ближайшего к хвосту с детерминированным fallback по ID),
  полностью исключая одновременный взлёт двух ведомых или зависание ожидания.
- Построение замкнутой фигуры ОТНОСИТЕЛЬНО ЦЕНТРА ПОЛЯ (п. 2.1.4 и Приложение 3): без возврата в
  стартовый угол лидер выводит цепочку сразу в точку входа (первый узел фигуры) и замыкает контур.
- Безопасная СИНХРОННАЯ ПОСАДКА прямо в текущих узлах сетки без возврата на старт (п. 2.1.6)
  с проверкой безопасных интервалов между всеми дронами роя.

Запуск на каждом из 3 дронов:
    python3 mission_swarm.py

Полная стендовая проверка роя из 3 дронов (Лидер #31 + Ведомые #32 и #33):
    python3 mission_swarm.py --selftest-3drones
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import signal
import threading
import time
from uuid import uuid4

import cv2
import numpy as np

import config
from comms.espnow_bridge import EspNowBridge
from core.drone_adapter import DroneAdapter, FailsafeError
from field_profile import load_field
from core.grid_planner import (
    GridPlanner,
    Point2D,
    quantize_yaw_45_rad,
    select_follower_for_dispatch,
)
from vision.box_detector import (
    BoxDetector,
    TemporalBoxTracker,
    detect_all_aruco_markers,
    detect_corner_aruco,
)


class SwarmSnakeMission:
    """Единый контроллер миссии роя «Змейка» (Лидер или Ведомый по `drone_id`)."""

    def __init__(
        self,
        drone_id: int | None = None,
        mock: bool = False,
        mock_initial_xyz: tuple[float, float, float] | None = None,
        mock_frame_provider=None,
        speed_scale: float = 1.0,
        install_signals: bool = True,
    ) -> None:
        self.drone_id = int(config.DRONE_ID if drone_id is None else drone_id)
        self.is_leader = (self.drone_id == config.LEADER_ID)
        self.mock = mock
        self.run_id = uuid4().hex
        self.speed = config.FLIGHT_SPEED * max(0.5, float(speed_scale))
        self.flight_z = config.get_safe_flight_height()

        self.grid = GridPlanner()
        self.detector = BoxDetector() if self.is_leader else None
        self.box_tracker = TemporalBoxTracker() if self.is_leader else None

        if mock_initial_xyz is None:
            mock_initial_xyz = (
                (self.grid.min_x, self.grid.min_y, 0.0)
                if self.is_leader
                else (self.grid.max_x, self.grid.max_y, 0.0)
            )

        self.adapter = DroneAdapter(
            node_name=f"swarm_snake_{self.drone_id}",
            force_mock=mock,
            mock_initial_xyz=mock_initial_xyz,
            mock_frame_provider=mock_frame_provider,
        )
        self.bridge = EspNowBridge(
            drone_id=self.drone_id,
            is_leader=self.is_leader,
            log_tag="swarm",
            force_sim=mock,
        )
        if not mock and (self.adapter.mock_mode or self.bridge.sim_mode):
            self.bridge.close()
            self.adapter.close()
            raise FailsafeError("Нужны рабочий SDK Обрика и ESP32 в режиме UART.")

        self._abort_requested = False
        if install_signals and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self.request_abort)
            signal.signal(signal.SIGTERM, self.request_abort)

        # Общие переменные состояния борта
        self.home_xy: Point2D = (0.0, 0.0)
        self.home_yaw: float = 0.0
        self.current_yaw: float = 0.0
        self.home_node: Point2D = (0.0, 0.0)
        self.my_slot: int = 0 if self.is_leader else -1
        self.stage: str = "INIT" if self.is_leader else "GROUND"
        self.cmd: str = "NONE"
        self.step_seq: int = 0
        self.started_mono: float = time.monotonic()
        self.takeoff_mono: float | None = None

        # Состояние лидера
        self.trace: list[Point2D] = []
        self.slot_drones: dict[int, int] = {0: self.drone_id} if self.is_leader else {}
        self.active_count: int = 1
        self.join_slot: int = 0
        self.join_target: Point2D = (0.0, 0.0)
        self.target_follower_id: int = 0
        self.f1_target: Point2D = (0.0, 0.0)
        self.f2_target: Point2D = (0.0, 0.0)
        self.marker_id: int = config.DEFAULT_FIGURE_ID
        self.marker_decoded: bool = False
        self.figure_name: str = config.FIGURES[self.marker_id]
        self.figure_vertices: list[Point2D] = []

    @property
    def found_boxes(self):
        return self.box_tracker.confirmed_boxes if self.box_tracker is not None else []

    def request_abort(self, *_args) -> None:
        self._abort_requested = True

    def _leader_elapsed(self) -> float:
        if self.takeoff_mono is None:
            return 0.0
        return time.monotonic() - self.takeoff_mono

    def _sync_state(self, force_tx: bool = False) -> None:
        t = self.adapter.get_telemetry()
        web_extra = {"run_id": self.run_id, "frame_id": self.adapter.resolve_navigation_frame()}
        if self.is_leader:
            elapsed = self._leader_elapsed()
            web_extra.update({
                "trace": [list(p) for p in self.trace[-120:]],
                "figure_vertices": [list(p) for p in self.figure_vertices],
                "boxes": self.found_boxes,
                "apples": self.found_boxes,
                "marker_decoded": self.marker_decoded,
                "marker_id": self.marker_id if self.marker_decoded else None,
                "figure_name": self.figure_name if self.marker_decoded else "Сканирование...",
                "chain": [self.slot_drones[s] for s in sorted(self.slot_drones)],
                "elapsed_sec": round(elapsed, 1),
                "assembly_remaining_sec": round(max(0.0, config.ASSEMBLY_TIMEOUT_SEC - elapsed), 1),
                "run_remaining_sec": round(max(0.0, config.RUN_MAX_DURATION_SEC - elapsed), 1),
                "slot_duration_sec": config.SLOT_DURATION_SEC,
            })

        self.bridge.update_state(
            x=t.x,
            y=t.y,
            z=t.z,
            stage=self.stage,
            cmd=self.cmd,
            slot=self.my_slot,
            seq=self.step_seq,
            join_slot=self.join_slot,
            join_target=self.join_target,
            target_id=self.target_follower_id,
            f1=self.f1_target if self.is_leader else None,
            f2=self.f2_target if self.is_leader else None,
            marker_id=self.marker_id,
            web_extra=web_extra,
        )
        if force_tx:
            self.bridge.transmit_once(force_web=True)

    def _check_safety_and_timeouts(self) -> None:
        if self._abort_requested:
            raise FailsafeError(f"Борт #{self.drone_id}: получен запрос экстренной остановки.")
        self.adapter.check_inflight_safety()
        ref_elapsed = self._leader_elapsed() if self.is_leader else (time.monotonic() - self.started_mono)
        if ref_elapsed >= config.ATTEMPT_HARD_TIMEOUT_SEC:
            raise FailsafeError(
                f"Борт #{self.drone_id}: достигнут рубеж {config.ATTEMPT_HARD_TIMEOUT_SEC:.0f} с (лимит запуска 600 с)."
            )

    def sleep_sync(self, duration: float) -> None:
        end = time.monotonic() + max(0.0, duration)
        while time.monotonic() < end:
            self._check_safety_and_timeouts()
            self._sync_state()
            time.sleep(0.025)

    def fly_to_xyz(
        self,
        tx: float,
        ty: float,
        tz: float | None = None,
        yaw: float | None = None,
        auto_arm: bool = False,
        speed: float | None = None,
        tol: float = config.NODE_ARRIVAL_TOL,
        timeout: float = 25.0,
    ) -> None:
        z_goal = self.flight_z if tz is None else config.get_safe_flight_height(tz)
        spd = self.speed if speed is None else speed
        target_yaw = self.current_yaw if yaw is None else float(yaw)
        self.current_yaw = target_yaw
        self.adapter.navigate(x=tx, y=ty, z=z_goal, yaw=target_yaw, speed=spd, auto_arm=auto_arm)

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_safety_and_timeouts()
            self._sync_state()

            if not self.is_leader:
                leader = self.bridge.get_leader_state(max_age_sec=config.LEADER_LINK_TIMEOUT_SEC)
                if leader is not None and leader.cmd == "EMERGENCY_LAND":
                    raise FailsafeError("Получена команда EMERGENCY_LAND от лидера по ESP-NOW.")

            x, y, z = self.adapter.get_position()
            if math.dist((x, y, z), (tx, ty, z_goal)) <= tol:
                return
            time.sleep(0.025)

        raise FailsafeError(f"Борт #{self.drone_id} не достиг точки ({tx:.2f}, {ty:.2f}, {z_goal:.2f}) за {timeout:.1f} с.")

    # =========================================================================
    # ЛОГИКА ЛИДЕРА РОЯ (DRONE_ID = 31)
    # =========================================================================

    def _current_chain_nodes(self) -> list[Point2D]:
        nodes: list[Point2D] = []
        for idx in range(1, self.active_count + 1):
            if len(self.trace) >= idx:
                nodes.append(self.trace[-idx])
        return nodes

    def _ground_followers_map(self) -> dict[int, Point2D]:
        res: dict[int, Point2D] = {}
        for pid, p in self.bridge.get_peers_snapshot(max_age_sec=4.5).items():
            if pid != self.drone_id and pid not in self.slot_drones.values() and p.stage == "GROUND" and p.slot < 0:
                res[pid] = (p.x, p.y)
        return res

    def leader_step_snake(self, next_node: Point2D) -> None:
        """
        Перемещает всю цепочку ровно на 1 соседний узел сетки 4x4 (ортогонально или под 45°):
        - Лидер -> trace[-1]
        - Ведомый №1 -> trace[-2]
        - Ведомый №2 -> trace[-3]
        Ждёт выравнивания всех активных звеньев перед выдачей следующего шага (исключая срезание углов!).
        """
        next_node = self.grid.snap_node(next_node, clamp=True)
        if next_node == self.trace[-1]:
            return

        if not self.grid.is_adjacent(self.trace[-1], next_node):
            for sub in self.grid.expand_segment_steps(self.trace[-1], next_node):
                self.leader_step_snake(sub)
            return

        prev_head = self.trace[-1]
        self.trace.append(next_node)
        self.f1_target = self.trace[-2] if len(self.trace) >= 2 else self.trace[-1]
        self.f2_target = self.trace[-3] if len(self.trace) >= 3 else self.f1_target
        self.step_seq += 1
        self.cmd = "STEP"
        self._sync_state(force_tx=True)

        step_yaw = (
            quantize_yaw_45_rad(prev_head, next_node, self.current_yaw)
            if config.ALIGN_YAW_STEP_45
            else self.home_yaw
        )
        self.fly_to_xyz(next_node[0], next_node[1], self.flight_z, yaw=step_yaw)

        if self.active_count <= 1:
            return

        sync_deadline = time.monotonic() + config.STEP_WAIT_TIMEOUT_SEC
        while time.monotonic() < sync_deadline:
            self._check_safety_and_timeouts()
            self._sync_state()
            peers = self.bridge.get_peers_snapshot(max_age_sec=4.5)
            all_ready = True
            for slot in range(1, self.active_count):
                fid = self.slot_drones.get(slot)
                peer = peers.get(fid) if fid is not None else None
                goal = self.f1_target if slot == 1 else self.f2_target
                if (
                    peer is None
                    or math.hypot(peer.x - goal[0], peer.y - goal[1]) > config.STEP_SYNC_TOL
                    or abs(peer.z - self.flight_z) > 0.25
                ):
                    all_ready = False
                    break
            if all_ready:
                return
            time.sleep(0.025)

    def leader_walk_snake_to(self, goal_xy: Point2D) -> None:
        goal_node = self.grid.snap_node(goal_xy, clamp=True)
        for step_pt in self.grid.expand_segment_steps(self.trace[-1], goal_node):
            if self._leader_elapsed() >= config.ATTEMPT_SOFT_TIMEOUT_SEC:
                return
            self.leader_step_snake(step_pt)

    def leader_scan_corner_marker(self) -> None:
        self.stage = "SCAN_MARKER"
        self.adapter.set_led(255, 180, 0, effect="blink")
        votes: dict[int, int] = {}
        max_frames = 12 if not self.mock else 4

        for _ in range(max_frames):
            self._check_safety_and_timeouts()
            self._sync_state()
            frame = self.adapter.read_camera_bgr(timeout=0.45)
            if frame is not None and self.detector is not None:
                all_m = detect_all_aruco_markers(frame)
                det = detect_corner_aruco(frame)
                self.adapter.publish_debug_image(self.detector.annotate_frame(frame, [], all_m))
                if det is not None and det.figure_name:
                    votes[det.marker_id] = votes.get(det.marker_id, 0) + 1
                    if votes[det.marker_id] >= 2:
                        break
            time.sleep(0.08)

        confirmed = [marker_id for marker_id, count in votes.items() if count >= 2]
        if len(confirmed) != 1:
            raise FailsafeError("Стартовая метка не подтверждена камерой.")
        expected = self.grid.idx_to_cell_marker_id(self.grid.xy_to_idx(self.home_node))
        if not self.mock and confirmed[0] != expected:
            raise FailsafeError(f"Метка камеры {confirmed[0]} не совпадает с узлом карты {expected}.")
        self.marker_id = confirmed[0]
        self.marker_decoded = True
        self.figure_name = config.FIGURES[self.marker_id]
        plan = self.grid.build_figure_plan(self.marker_id)
        self.figure_vertices = plan.key_vertices

        print("\n" + "=" * 70, flush=True)
        print(" [ЛИДЕР РОЯ — СТАРТОВЫЙ МАРКЕР ЗАДАНИЯ ДЕКОДИРОВАН]", flush=True)
        print(f" ID ArUco-маркера  : {self.marker_id}", flush=True)
        print(f" Назначенная фигура: {self.figure_name}", flush=True)
        print("=" * 70 + "\n", flush=True)
        self._sync_state(force_tx=True)

    def _prepare_clean_tail_entry_node(self, slot: int) -> Point2D:
        """Гарантирует наличие свободного узла следа позади текущего хвоста цепочки."""
        cx, cy = self.grid.center_xy
        while len(self.trace) < (slot + 1) or self.trace[-(slot + 1)] in self._current_chain_nodes():
            cur = self.trace[-1]
            step_dx = self.grid.step if cur[0] <= cx else -self.grid.step
            step_dy = self.grid.step if cur[1] <= cy else -self.grid.step
            candidates = [
                self.grid.snap_node((cur[0] + step_dx, cur[1]), clamp=True),
                self.grid.snap_node((cur[0], cur[1] + step_dy), clamp=True),
                self.grid.snap_node((cur[0] + step_dx, cur[1] + step_dy), clamp=True),
            ]
            moved = False
            for cand in candidates:
                if cand != cur and cand not in self._current_chain_nodes():
                    self.leader_step_snake(cand)
                    moved = True
                    break
            if not moved:
                break
        return self.trace[-(slot + 1)]

    def leader_dispatch_follower_to_tail(self, box_color: str) -> bool:
        """
        Централизованная диспетчеризация ведомого лидером по ESP-NOW (п. 2.1.3 обновлённого регламента):
        - Лидер сам назначает конкретный `target_drone_id` (приоритет — ближайший к хвосту по координатам
          ESP-NOW, при отсутствии/равенстве — детерминированный fallback по `config.FOLLOWER_IDS`).
        - Взлетает СТРОГО один назначенный `target_drone_id` (двойной взлёт исключён!).
        - Если назначенный борт не взлетел за `JOIN_DISPATCH_RETRY_SEC`, лидер автоматически вызывает другой.
        """
        if self.active_count >= 3 or self._leader_elapsed() >= config.ASSEMBLY_TIMEOUT_SEC:
            return False

        slot = self.active_count
        entry_node = self._prepare_clean_tail_entry_node(slot)

        excluded_for_call: set[int] = set(self.slot_drones.values())
        chosen_id = select_follower_for_dispatch(
            ground_candidates=self._ground_followers_map(),
            entry_xy=entry_node,
            fallback_ids=config.FOLLOWER_IDS,
            excluded_ids=excluded_for_call,
        )
        if chosen_id is None:
            return False

        self.stage = "WAITING_JOIN"
        self.join_slot = slot
        self.join_target = entry_node
        self.target_follower_id = chosen_id
        self.cmd = f"JOIN:{chosen_id}:{slot}"
        self.step_seq += 1
        self._sync_state(force_tx=True)

        print(
            f"[ЛИДЕР #{self.drone_id}] Цепочка зависла (коробка «{box_color}»). "
            f"Назначен ведомый #{chosen_id} -> слот #{slot}, узел хвоста {entry_node}...",
            flush=True,
        )

        call_started = time.monotonic()
        dispatch_started = call_started
        follower_airborne_id: int | None = None

        while True:
            self._check_safety_and_timeouts()
            self._sync_state()

            elapsed_total = self._leader_elapsed()
            peers = self.bridge.get_peers_snapshot(max_age_sec=4.5)

            for pid, p in peers.items():
                if pid == self.target_follower_id and p.slot == slot and p.stage == "JOINING":
                    follower_airborne_id = pid
                if (
                    p.slot == slot
                    and p.stage == "FOLLOWING"
                    and math.hypot(p.x - entry_node[0], p.y - entry_node[1]) <= config.JOIN_CONFIRM_TOL
                ):
                    self.slot_drones[slot] = pid
                    self.active_count += 1
                    self.join_slot = 0
                    self.target_follower_id = 0
                    self.cmd = "STEP"
                    self.stage = "SEARCH"
                    self.f1_target = self.trace[-2] if len(self.trace) >= 2 else self.trace[-1]
                    self.f2_target = self.trace[-3] if len(self.trace) >= 3 else self.f1_target
                    self._sync_state(force_tx=True)
                    print(
                        f"[ЛИДЕР #{self.drone_id}] Ведомый #{pid} занял хвост {entry_node} и подтвердил по ESP-NOW! "
                        f"В строю: {[self.slot_drones[s] for s in sorted(self.slot_drones)]}",
                        flush=True,
                    )
                    return True

            # Автопереназначение второго ведомого, если первый не стартовал с земли
            if (
                follower_airborne_id is None
                and (time.monotonic() - dispatch_started) >= config.JOIN_DISPATCH_RETRY_SEC
            ):
                excluded_for_call.add(self.target_follower_id)
                alt_id = select_follower_for_dispatch(
                    ground_candidates=self._ground_followers_map(),
                    entry_xy=entry_node,
                    fallback_ids=config.FOLLOWER_IDS,
                    excluded_ids=excluded_for_call,
                )
                if alt_id is not None:
                    self.target_follower_id = alt_id
                    self.cmd = f"JOIN:{alt_id}:{slot}"
                    dispatch_started = time.monotonic()
                    self._sync_state(force_tx=True)
                    print(
                        f"[ЛИДЕР #{self.drone_id}] Переназначение взлёта на резервный ведомый #{alt_id} (слот #{slot})...",
                        flush=True,
                    )

            if elapsed_total >= config.ASSEMBLY_TIMEOUT_SEC:
                if follower_airborne_id is not None and elapsed_total < (config.ASSEMBLY_TIMEOUT_SEC + 10.0):
                    time.sleep(0.04)
                    continue
                print(
                    f"[ЛИДЕР #{self.drone_id}] Истекли 180 с на сборку цепочки. "
                    f"Выполняем фигуру текущим составом ({self.active_count} дрона).",
                    flush=True,
                )
                self.join_slot = 0
                self.target_follower_id = 0
                self.cmd = "ASSEMBLY_CLOSED"
                self.stage = "SEARCH"
                self._sync_state(force_tx=True)
                return False

            if (time.monotonic() - call_started) >= config.JOIN_SINGLE_TIMEOUT_SEC and follower_airborne_id is None:
                self.join_slot = 0
                self.target_follower_id = 0
                self.cmd = "NONE"
                self.stage = "SEARCH"
                self._sync_state(force_tx=True)
                return False

            time.sleep(0.03)

    def leader_observe_and_handle_boxes(self) -> None:
        """Голосование минимум 2 из 3 кадров (`TemporalBoxTracker`) и однократный вызов ведомых."""
        if self.detector is None or self.box_tracker is None or len(self.found_boxes) >= config.EXPECTED_BOXES:
            return

        newly_confirmed_colors: list[str] = []
        for _ in range(config.BOX_VOTE_WINDOW):
            self._check_safety_and_timeouts()
            frame = self.adapter.read_camera_bgr(timeout=0.35)
            if frame is None:
                continue
            telem = self.adapter.get_telemetry()
            aruco = detect_all_aruco_markers(frame)
            boxes = self.detector.detect(frame, predetected_aruco=aruco)
            self.adapter.publish_debug_image(self.detector.annotate_frame(frame, boxes, aruco))

            world_map = {
                b.color: self.detector.estimate_box_world_xy(telem.x, telem.y, telem.z, telem.yaw, b)
                for b in boxes
            }
            margin = self.grid.step / 2
            world_map = {color: point for color, point in world_map.items() if point is not None and
                         self.grid.min_x - margin <= point[0] <= self.grid.max_x + margin and
                         self.grid.min_y - margin <= point[1] <= self.grid.max_y + margin}
            new_recs = self.box_tracker.update(
                frame_detections=[box for box in boxes if box.color in world_map],
                world_xy_by_color=world_map,
                snap_fn=lambda xy: self.grid.snap_node(xy, clamp=True),
                elapsed_sec=self._leader_elapsed(),
            )
            for rec in new_recs:
                newly_confirmed_colors.append(rec["color"])
                print(
                    f"\n[КВАДРАТНАЯ КОРОБКА #{len(self.found_boxes)}/{config.EXPECTED_BOXES}] "
                    f"Цвет: «{rec['color']}» на узле ({rec['x']:+.2f}, {rec['y']:+.2f}) м (t={rec['time']:.1f} с)\n",
                    flush=True,
                )
                self._sync_state(force_tx=True)
            if len(self.found_boxes) >= config.EXPECTED_BOXES:
                break
            time.sleep(0.04)

        for cname in newly_confirmed_colors:
            if self.active_count < 3 and self._leader_elapsed() < config.ASSEMBLY_TIMEOUT_SEC:
                self.leader_dispatch_follower_to_tail(cname)

    def _ensure_safe_landing_intervals(self) -> None:
        """
        Перед синхронной посадкой в текущих узлах (п. 2.1.6 регламента) проверяет, что:
        1) ни один летящий дрон не висит над оставшимся на земле неиспользованным дроном;
        2) все летящие звенья стабилизировались в своих соседних узлах сетки (интервал >= GRID_STEP > 0.55 м).
        """
        ground_positions = list(self._ground_followers_map().values())
        for _ in range(4):
            chain_nodes = self._current_chain_nodes()
            conflict_with_ground = any(
                math.hypot(cn[0] - gp[0], cn[1] - gp[1]) < config.MIN_SAFE_LANDING_DIST
                for cn in chain_nodes
                for gp in ground_positions
            )
            if not conflict_with_ground:
                break
            free_step = self.grid.find_nearest_free_adjacent_node(
                self.trace[-1], list(chain_nodes) + ground_positions
            )
            if free_step is None or self._leader_elapsed() >= config.ATTEMPT_HARD_TIMEOUT_SEC - 3.0:
                break
            print(
                f"[ЛИДЕР #{self.drone_id}] Сдвиг цепочки на узел {free_step} для безопасного интервала с наземным дроном...",
                flush=True,
            )
            self.leader_step_snake(free_step)

        # Короткая стабилизация всех звеньев в их посадочных узлах сетки
        stabilize_deadline = time.monotonic() + 5.0
        while time.monotonic() < stabilize_deadline:
            self._check_safety_and_timeouts()
            self._sync_state()
            peers = self.bridge.get_peers_snapshot(max_age_sec=4.0)
            ok = True
            for slot in range(1, self.active_count):
                fid = self.slot_drones.get(slot)
                p = peers.get(fid) if fid is not None else None
                goal = self.f1_target if slot == 1 else self.f2_target
                if p is None or math.hypot(p.x - goal[0], p.y - goal[1]) > config.STEP_SYNC_TOL:
                    ok = False
                    break
            if ok:
                return
            time.sleep(0.03)

    def run_leader(self) -> None:
        nav_frame = self.adapter.resolve_navigation_frame()
        bat_ok, bat_msg = self.adapter.check_preflight_battery()
        print("=" * 80, flush=True)
        print(
            f" ЗАЧЁТНАЯ МИССИЯ РОЯ «ЗМЕЙКА» | Команда «{config.TEAM_NAME}» (#{config.TEAM_ID}) | "
            f"ЛИДЕР #{self.drone_id}",
            flush=True,
        )
        print(
            f" Сетка {config.GRID_COLS}x{config.GRID_ROWS} (центр {self.grid.center_xy}) | "
            f"СК: {nav_frame} | Z={self.flight_z:.2f} м | {bat_msg}",
            flush=True,
        )
        print("=" * 80, flush=True)
        if not bat_ok:
            raise FailsafeError("Заряд ниже порога предстартовой проверки.")

        t0 = self.adapter.get_telemetry()
        if not self.mock and (not t0.connected or t0.armed or not t0.aruco_pose_valid):
            raise FailsafeError("На старте нужны свежая локализация ArUco и разоружённый PX4.")
        self.home_xy = (round(t0.x, 3), round(t0.y, 3))
        self.home_yaw = float(t0.yaw) if math.isfinite(t0.yaw) else 0.0
        self.current_yaw = self.home_yaw
        self.home_node = self.grid.snap_node(self.home_xy, clamp=True)
        if not self.mock and (math.dist(self.home_xy, self.home_node) > config.NODE_ARRIVAL_TOL
                              or self.grid.idx_to_cell_marker_id(self.grid.xy_to_idx(self.home_node)) not in config.FIGURES):
            raise FailsafeError("Лидер должен находиться на угловом узле карты.")
        self.trace = [self.home_node]
        self.f1_target = self.home_node
        self.f2_target = self.home_node
        self._sync_state(force_tx=True)

        self.sleep_sync(0.5 if not self.mock else 0.25)

        # 1. Взлёт лидера (старт 180-секундного таймера сборки и 600-секундного таймера запуска)
        self.stage = "TAKEOFF"
        self.cmd = "LEADER_TAKEOFF"
        self.adapter.set_led(255, 160, 0, effect="fill")
        self.takeoff_mono = time.monotonic()
        print(f"[ЛИДЕР #{self.drone_id}] Автономный взлёт с {self.home_xy} на Z={self.flight_z:.2f} м...", flush=True)
        self.fly_to_xyz(
            self.home_xy[0],
            self.home_xy[1],
            self.flight_z,
            auto_arm=True,
            speed=config.TAKEOFF_SPEED,
        )
        if math.hypot(self.home_xy[0] - self.home_node[0], self.home_xy[1] - self.home_node[1]) > 0.05:
            self.fly_to_xyz(self.home_node[0], self.home_node[1], self.flight_z)

        # 2. Считывание углового ArUco-маркера (0, 3, 12, 15)
        self.leader_scan_corner_marker()

        # 3. Поиск 2 квадратных коробок и динамическая сборка цепочки «Змейка» (до 180 с)
        self.stage = "SEARCH"
        self.cmd = "SEARCHING"
        self.adapter.set_led(0, 200, 255, effect="fill")
        self.leader_observe_and_handle_boxes()

        for wp in self.grid.build_search_route(self.home_node):
            if (
                (len(self.found_boxes) >= config.EXPECTED_BOXES and self.active_count >= 3)
                or self._leader_elapsed() >= config.ASSEMBLY_TIMEOUT_SEC
                or self._leader_elapsed() >= config.ATTEMPT_SOFT_TIMEOUT_SEC
            ):
                break
            self.leader_step_snake(wp)
            self.leader_observe_and_handle_boxes()

        self.join_slot = 0
        self.target_follower_id = 0
        self.cmd = "ASSEMBLY_CLOSED"
        self._sync_state(force_tx=True)

        # 4. Прямой вывод цепочки в точку входа (БЕЗ возврата в стартовый угол!)
        #    и прохождение замкнутой фигуры ОТНОСИТЕЛЬНО ЦЕНТРА ПОЛЯ (п. 2.1.4 и Приложение 3)
        if self._leader_elapsed() < config.ATTEMPT_SOFT_TIMEOUT_SEC:
            plan = self.grid.build_figure_plan(self.marker_id)
            self.figure_vertices = plan.key_vertices

            self.stage = "TO_FIGURE_ENTRY"
            print(
                f"[ЛИДЕР #{self.drone_id}] Сборка завершена (в строю {self.active_count} БПЛА). "
                f"Вывод цепочки напрямую в точку входа фигуры {plan.entry_node} (центр поля {plan.center_xy})...",
                flush=True,
            )
            self.leader_walk_snake_to(plan.entry_node)

            self.stage = "FIGURE"
            self.cmd = "EXECUTE_FIGURE"
            self.adapter.set_led(180, 80, 255, effect="fill")
            print(
                f"[ЛИДЕР #{self.drone_id}] Прохождение замкнутой фигуры «{plan.name}» "
                f"относительно центра поля составом {self.active_count} дронов «след в след»...",
                flush=True,
            )
            for fig_pt in plan.step_nodes:
                if self._leader_elapsed() >= config.ATTEMPT_SOFT_TIMEOUT_SEC:
                    break
                self.leader_step_snake(fig_pt)

            if config.CLOSE_FIGURE_FOR_FULL_TAIL and self.active_count > 1:
                extra_steps = self.active_count - 1
                for extra_pt in plan.step_nodes[:extra_steps]:
                    if self._leader_elapsed() >= config.ATTEMPT_SOFT_TIMEOUT_SEC:
                        break
                    self.leader_step_snake(extra_pt)

        # 5. Безопасная СИНХРОННАЯ ПОСАДКА прямо в текущих узлах сетки (БЕЗ возврата на старт — п. 2.1.6!)
        self._ensure_safe_landing_intervals()

        self.stage = "LANDING"
        self.cmd = "LAND_SYNC_NOW"
        self.step_seq += 1
        self.adapter.set_led(0, 255, 0, effect="blink")
        self._sync_state(force_tx=True)
        print(
            f"[ЛИДЕР #{self.drone_id}] Фигура завершена! СИНХРОННАЯ ПОСАДКА РОЯ в текущих узлах сетки "
            f"(голова: {self.trace[-1]})!",
            flush=True,
        )
        self.sleep_sync(0.35)
        self.adapter.land()

    # =========================================================================
    # ЛОГИКА ВЕДОМОГО ДРОНА (ЛЮБОЙ DRONE_ID != LEADER_ID)
    # =========================================================================

    def _follower_join_tail(self, req_slot: int, entry_xy: Point2D, leader_pkt) -> None:
        """
        Выполняет вертикальный взлёт назначенного лидером ведомого на `FLIGHT_HEIGHT`
        и бесконфликтный заход строго в хвост по следу.
        """
        # П. 17 регламента: сбрасываем очередь CSV на диск ДО запуска моторов,
        # чтобы приём команды лидера был гарантированно зафиксирован до взлёта!
        self.bridge.flush_logs(timeout=0.5)
        print(
            f"[ВЕДОМЫЙ #{self.drone_id}] Принята персональная команда лидера ({leader_pkt.cmd}) по ESP-NOW! "
            f"Взлёт в слот #{req_slot} -> узел хвоста {entry_xy}!",
            flush=True,
        )
        self.my_slot = req_slot
        self.stage = "JOINING"
        self.cmd = f"TAKING_OFF_SLOT_{req_slot}"
        self.adapter.set_led(0, 180, 255, effect="fill")
        self._sync_state(force_tx=True)

        # 1. Вертикальный взлёт до единой горизонтальной плоскости FLIGHT_HEIGHT
        self.fly_to_xyz(
            self.home_xy[0],
            self.home_xy[1],
            self.flight_z,
            auto_arm=True,
            speed=config.TAKEOFF_SPEED,
        )

        # 2. Подлёт по сетке строго сзади к освобождённому узлу хвоста в обход зависшей цепочки
        blocked_nodes: list[Point2D] = [(leader_pkt.x, leader_pkt.y)]
        tail_xy: Point2D = (leader_pkt.x, leader_pkt.y)
        for pid, p in self.bridge.get_peers_snapshot(max_age_sec=4.0).items():
            if pid != self.drone_id and p.stage in ("FOLLOWING", "WAITING_JOIN"):
                blocked_nodes.append((p.x, p.y))
                if req_slot == 2 and p.slot == 1:
                    tail_xy = (p.x, p.y)

        approach_steps = self.grid.plan_safe_path(
            start_xy=self.home_node,
            goal_xy=entry_xy,
            blocked_xy=blocked_nodes,
            tail_xy_for_rear_entry=tail_xy,
        )
        for step_pt in approach_steps:
            self.fly_to_xyz(step_pt[0], step_pt[1], self.flight_z)

        self.fly_to_xyz(entry_xy[0], entry_xy[1], self.flight_z, tol=config.NODE_ARRIVAL_TOL)

        # 3. Подтверждение занятия узла хвоста по ESP-NOW
        self.stage = "FOLLOWING"
        self.cmd = f"JOIN_ACK_{req_slot}"
        self.adapter.set_led(0, 255, 120, effect="fill")
        self._sync_state(force_tx=True)
        print(
            f"[ВЕДОМЫЙ #{self.drone_id}] Узел хвоста {entry_xy} занят (Z={self.flight_z:.2f} м). "
            f"Подтверждение отправлено по ESP-NOW!",
            flush=True,
        )

    def run_follower(self) -> None:
        nav_frame = self.adapter.resolve_navigation_frame()
        bat_ok, bat_msg = self.adapter.check_preflight_battery()
        t0 = self.adapter.get_telemetry()
        if not self.mock and (not t0.connected or t0.armed or not t0.aruco_pose_valid):
            raise FailsafeError("На стоянке нужны свежая локализация ArUco и разоружённый PX4.")
        self.home_xy = (round(t0.x, 3), round(t0.y, 3))
        self.home_yaw = float(t0.yaw) if math.isfinite(t0.yaw) else 0.0
        self.current_yaw = self.home_yaw
        self.home_node = self.grid.snap_node(self.home_xy, clamp=True)
        self._sync_state(force_tx=True)

        print("=" * 80, flush=True)
        print(
            f" ЗАЧЁТНАЯ МИССИЯ РОЯ «ЗМЕЙКА» | Команда «{config.TEAM_NAME}» (#{config.TEAM_ID}) | "
            f"ВЕДОМЫЙ #{self.drone_id}",
            flush=True,
        )
        print(
            f" Стоянка: {self.home_xy} (узел {self.home_node}) | СК: {nav_frame} | {bat_msg}",
            flush=True,
        )
        print("=" * 80, flush=True)
        if not bat_ok:
            raise FailsafeError("Заряд ниже порога предстартовой проверки.")

        last_followed_seq = -1
        last_leader_seen = time.monotonic()

        while True:
            self._check_safety_and_timeouts()
            self._sync_state()

            leader = self.bridge.get_leader_state(max_age_sec=config.LEADER_LINK_TIMEOUT_SEC)
            if leader is not None:
                last_leader_seen = time.monotonic()
            else:
                if self.stage in ("JOINING", "FOLLOWING") and (
                    time.monotonic() - last_leader_seen
                ) > config.LEADER_LINK_TIMEOUT_SEC:
                    raise FailsafeError(
                        f"Потеря связи ESP-NOW с лидером более {config.LEADER_LINK_TIMEOUT_SEC:.1f} с в воздухе!"
                    )
                time.sleep(0.03)
                continue

            if leader.cmd == "EMERGENCY_LAND" or leader.stage == "FAILSAFE_LAND":
                if self.stage != "GROUND":
                    raise FailsafeError("Лидер передал сигнал аварийной посадки по ESP-NOW.")
                break

            # Синхронная безопасная посадка прямо в текущем узле сетки (п. 2.1.6 — без возврата на старт!)
            if leader.stage in ("LANDING", "DONE") or leader.cmd == "LAND_SYNC_NOW":
                if self.stage in ("FOLLOWING", "JOINING"):
                    cur_pos = self.adapter.get_position()
                    self.stage = "LANDING"
                    self.cmd = "LANDING"
                    self.adapter.set_led(0, 255, 0, effect="blink")
                    self._sync_state(force_tx=True)
                    print(
                        f"[ВЕДОМЫЙ #{self.drone_id}] СИНХРОННАЯ ПОСАДКА в текущем узле "
                        f"({cur_pos[0]:+.2f}, {cur_pos[1]:+.2f}) м!",
                        flush=True,
                    )
                    self.adapter.land()
                elif self.stage == "GROUND":
                    print(
                        f"[ВЕДОМЫЙ #{self.drone_id}] Миссия завершена (борт оставался в резерве на земле).",
                        flush=True,
                    )
                break

            # Режим ожидания персональной команды лидера на земле
            if self.stage == "GROUND":
                if (
                    leader.stage == "WAITING_JOIN"
                    and leader.join_slot > 0
                    and leader.target_id == self.drone_id
                ):
                    entry_xy = (leader.join_x, leader.join_y)
                    self._follower_join_tail(leader.join_slot, entry_xy, leader)

            # Режим движения в строю «след в след» на единой высоте
            elif self.stage == "FOLLOWING":
                target_xy = leader.f1 if self.my_slot == 1 else leader.f2
                if target_xy is not None:
                    tx, ty = target_xy
                    cx, cy, _ = self.adapter.get_position()
                    if leader.seq != last_followed_seq or math.hypot(cx - tx, cy - ty) > 0.08:
                        last_followed_seq = leader.seq
                        for sub_pt in self.grid.expand_segment_steps((cx, cy), (tx, ty)):
                            f_yaw = (
                                quantize_yaw_45_rad((cx, cy), sub_pt, self.current_yaw)
                                if config.ALIGN_YAW_STEP_45
                                else self.home_yaw
                            )
                            self.fly_to_xyz(sub_pt[0], sub_pt[1], self.flight_z, yaw=f_yaw)
                            cx, cy = sub_pt
                        if math.hypot(self.adapter.get_position()[0] - tx, self.adapter.get_position()[1] - ty) > 0.07:
                            self.adapter.navigate(
                                x=tx, y=ty, z=self.flight_z, yaw=self.current_yaw, speed=self.speed
                            )

            time.sleep(0.025)

    # =========================================================================
    # ЗАПУСК С ГАРАНТИЕЙ БЕЗОПАСНОЙ ПОСАДКИ И СОХРАНЕНИЯ ЛОГОВ
    # =========================================================================

    def run(self) -> int:
        exit_code = 0
        try:
            if self.is_leader:
                self.run_leader()
            else:
                self.run_follower()
        except Exception as exc:
            exit_code = 1
            self.stage = "FAILSAFE_LAND"
            self.cmd = "EMERGENCY_LAND" if self.is_leader else "FAILSAFE"
            print(f"\n[ОШИБКА БОРТ #{self.drone_id}] {exc} -> Безопасная посадка!", flush=True)
            try:
                self._sync_state(force_tx=True)
                armed = self.adapter.get_telemetry().armed
            except Exception:
                armed = True
            if armed:
                self.adapter.emergency_stop_and_land()
        finally:
            try:
                if self.adapter.get_telemetry().armed:
                    self.adapter.land()
                    land_deadline = time.monotonic() + 18.0
                    while self.adapter.get_telemetry().armed and time.monotonic() < land_deadline:
                        self._sync_state()
                        time.sleep(0.08)
                if self.stage == "LANDING" and not self.adapter.get_telemetry().armed:
                    self.stage = "DONE"
                elif self.stage == "LANDING":
                    exit_code = 1
                    print("Посадка не подтверждена разоружением.", flush=True)
                self._sync_state(force_tx=True)
            except Exception as error:
                exit_code = 1
                print(f"Не удалось подтвердить состояние борта: {error}", flush=True)
            finally:
                print(
                    f"[БОРТ #{self.drone_id} ЗАВЕРШИЛ РАБОТУ] TX={self.bridge.tx_count} RX={self.bridge.rx_count} | "
                    f"CSV-лог ESP-NOW: {self.bridge.log_path}",
                    flush=True,
                )
                self.bridge.close()
                self.adapter.close()
        return exit_code


def run_three_drones_swarm_selftest(marker_id: int = 15) -> int:
    """
    Полный интеграционный прогон миссии роя из 3 дронов (Лидер #31 + Ведомые #32 и #33)
    по обновлённому Регламенту ТУСУР:
    - Сетка 4x4 (0..15), угловой ArUco ID=15 (Ромб) или любой из (0, 3, 12, 15).
    - 2 квадратные коробки (`синий` и `голубой`), голосование >= 2 из 3 кадров.
    - Централизованный вызов ведомых по `target_drone_id`, фигура относительно центра поля,
      и синхронная посадка всех 3 дронов прямо в текущих узлах сетки без возврата на старт!
    """
    from mock_camera import build_mock_world_camera

    grid = GridPlanner()
    leader_start = (grid.min_x, grid.min_y, 0.0)
    f32_start = (grid.max_x, grid.max_y, 0.0)
    f33_start = (grid.min_x, grid.min_y + grid.step * 2, 0.0)

    box1_xy = grid.idx_to_xy((grid.min_ix + 1, grid.min_iy))
    box2_xy = grid.idx_to_xy((grid.min_ix + 3, grid.min_iy))

    cam_fn = build_mock_world_camera(
        corner_xy=(grid.min_x, grid.min_y),
        marker_id=marker_id,
        virtual_boxes=[
            ("синий", box1_xy, (220, 55, 20), 18.0),
            ("голубой", box2_xy, (230, 205, 25), 31.0),
        ],
    )

    leader = SwarmSnakeMission(
        drone_id=config.LEADER_ID,
        mock=True,
        mock_initial_xyz=leader_start,
        mock_frame_provider=cam_fn,
        speed_scale=4.5,
        install_signals=False,
    )
    f32 = SwarmSnakeMission(
        drone_id=config.FOLLOWER_IDS[0],
        mock=True,
        mock_initial_xyz=f32_start,
        speed_scale=4.5,
        install_signals=False,
    )
    f33 = SwarmSnakeMission(
        drone_id=config.FOLLOWER_IDS[1],
        mock=True,
        mock_initial_xyz=f33_start,
        speed_scale=4.5,
        install_signals=False,
    )

    results: dict[int, int] = {}

    def _run_node(node: SwarmSnakeMission) -> None:
        results[node.drone_id] = node.run()

    threads = [
        threading.Thread(target=_run_node, args=(f32,), name="sim-f32"),
        threading.Thread(target=_run_node, args=(f33,), name="sim-f33"),
        threading.Thread(target=_run_node, args=(leader,), name="sim-leader"),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=120.0)

    # Проверяем взаимные расстояния после синхропосадки (отсутствие наложения в одном узле)
    p_l = leader.adapter.get_position()
    p_32 = f32.adapter.get_position()
    p_33 = f33.adapter.get_position()
    safe_sep = (
        math.hypot(p_l[0] - p_32[0], p_l[1] - p_32[1]) >= config.MIN_SAFE_LANDING_DIST
        and math.hypot(p_l[0] - p_33[0], p_l[1] - p_33[1]) >= config.MIN_SAFE_LANDING_DIST
        and math.hypot(p_32[0] - p_33[0], p_32[1] - p_33[1]) >= config.MIN_SAFE_LANDING_DIST
    )

    ok = (
        len(results) == 3 and all(code == 0 for code in results.values())
        and leader.active_count == 3
        and set(leader.slot_drones.values()) == {config.LEADER_ID, config.FOLLOWER_IDS[0], config.FOLLOWER_IDS[1]}
        and len(leader.found_boxes) == 2
        and {b["color"] for b in leader.found_boxes} == {"синий", "голубой"}
        and leader.marker_id == marker_id
        and safe_sep
    )
    print(
        f"\n[ИТОГ SELFTEST РОЯ 3 ДРОНОВ] Статус={'SUCCESS' if ok else 'FAILED'} | "
        f"Цепочка={leader.slot_drones} | Фигура={leader.figure_name} (ID={leader.marker_id}) | "
        f"Коробки={[b['color'] for b in leader.found_boxes]} | Безопасный интервал посадки={safe_sep}",
        flush=True,
    )
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Единая автономная миссия роя «Змейка» (запускается на каждом из 3 дронов)."
    )
    parser.add_argument(
        "--drone-id",
        type=int,
        default=config.DRONE_ID,
        help="Бортовой номер дрона (по умолчанию DRONE_ID из config.py)",
    )
    parser.add_argument("--mock", action="store_true", help="Стендовый режим без ROS 2 и ESP32")
    parser.add_argument("--flight", action="store_true", help="Разрешить реальный запуск после допуска эксперта")
    parser.add_argument("--field", type=Path, help="Проверенный JSON-профиль полигона")
    parser.add_argument("--check-field", type=Path, help="Проверить профиль без подключения к бортам")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="Множитель скорости (для стенда)")
    parser.add_argument(
        "--selftest-3drones",
        action="store_true",
        help="Запустить полную симуляцию миссии 3 дронов (Лидер #31 + Ведомые #32, #33)",
    )
    parser.add_argument(
        "--selftest-marker",
        type=int,
        default=15,
        help="ID углового маркера для --selftest-3drones (0, 3, 12, 15)",
    )
    args = parser.parse_args()

    if args.check_field is not None:
        if args.flight or args.mock or args.selftest_3drones or args.field is not None:
            parser.error("--check-field запускается отдельно.")
        try:
            load_field(args.check_field, require_network=False)
            grid = GridPlanner()
            for marker in config.FIGURES:
                plan = grid.build_figure_plan(marker)
                print(f"Метка {marker}: {plan.name}; вход {plan.entry_node}; шагов {len(plan.step_nodes)}")
        except (ValueError, KeyError, TypeError, OSError) as error:
            parser.error(str(error))
        return 0
    if args.selftest_3drones:
        return run_three_drones_swarm_selftest(marker_id=args.selftest_marker)
    if not args.mock:
        if not args.flight or args.field is None or args.drone_id not in (config.LEADER_ID, *config.FOLLOWER_IDS):
            parser.error("Нужны --flight, --field и номер одного из трёх бортов команды.")
        try:
            load_field(args.field)
        except (ValueError, KeyError, TypeError, OSError) as error:
            parser.error(str(error))

    return SwarmSnakeMission(
        drone_id=args.drone_id,
        mock=args.mock,
        speed_scale=args.speed_scale,
    ).run()


if __name__ == "__main__":
    raise SystemExit(main())
