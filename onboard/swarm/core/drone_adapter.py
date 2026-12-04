"""
Аппаратно-программный адаптер квадрокоптера «Обрик» / «Сверх.Рой» (ROS 2 Humble).

Объединяет реальное API из документации `obrik_docs`:
- `sverk_interfaces.init(Nodename=...)`
- `drone.control.get_telemetry(frame_id="aruco_map" | "map")`
- `drone.control.navigate(...)` / `land()` / `emergency_stop()`
- `drone.image.take_picture()` (BGR uint8) и `drone.image.publish()` (`/out_detection`)
- `drone.topic.subscribe(PoseWithCovarianceStamped, "/aruco/loc/pose_cov", ...)`
- `drone.led.set_effect(...)` (индикация статуса роя)
а также совместимость с веб-симулятором (`drone.camera.read_numpy`) и стендовым
режимом `--mock` (без ROS 2, для отладки и автотестов на ноутбуке).
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

import config

try:
    import sverk_interfaces  # type: ignore
    HAS_SVERK = True
except ImportError:
    sverk_interfaces = None
    HAS_SVERK = False

try:
    from geometry_msgs.msg import PoseWithCovarianceStamped  # type: ignore
    HAS_GEOM_MSGS = True
except ImportError:
    PoseWithCovarianceStamped = None
    HAS_GEOM_MSGS = False


@dataclass
class TelemetrySnapshot:
    connected: bool = True
    armed: bool = False
    mode: str = "MANUAL"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    voltage: float = 0.0
    frame_id: str = "map"
    aruco_pose_valid: bool = False
    aruco_x: float = 0.0
    aruco_y: float = 0.0
    aruco_z: float = 0.0
    timestamp: float = field(default_factory=time.time)


class FailsafeError(RuntimeError):
    """Исключение при срабатывании защиты (перехват с пульта, потеря связи, батарея, таймаут)."""


class MockKinematicsBackend:
    """
    Встроенная кинематическая модель дрона для локальной проверки всех чекпоинтов
    на ноутбуке без запущенного ROS 2 (`--mock` или отсутствие `sverk_interfaces`).
    """

    def __init__(
        self,
        initial_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        frame_provider: Callable[[float, float, float], np.ndarray] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.x, self.y, self.z = map(float, initial_xyz)
        self.tx, self.ty, self.tz = self.x, self.y, self.z
        self.speed = config.FLIGHT_SPEED
        self.yaw = 0.0
        self.armed = False
        self.mode = "AUTO.LOITER"
        self.voltage = 16.2
        self._landing = False
        self._last_step = time.monotonic()
        self._frame_provider = frame_provider

    def _step(self) -> None:
        with self._lock:
            now = time.monotonic()
            dt = max(0.0, min(0.25, now - self._last_step))
            self._last_step = now
            if not self.armed:
                return
            if self._landing:
                self.z = max(0.0, self.z - 0.65 * dt)
                if self.z <= 0.02:
                    self.z = 0.0
                    self.armed = False
                    self._landing = False
                    self.mode = "AUTO.LAND"
                return

            dx = self.tx - self.x
            dy = self.ty - self.y
            dz = self.tz - self.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            max_move = max(0.15, self.speed) * dt
            if dist <= max_move or dist < 1e-5:
                self.x, self.y, self.z = self.tx, self.ty, self.tz
            else:
                k = max_move / dist
                self.x += dx * k
                self.y += dy * k
                self.z += dz * k

    def get_telemetry(self, frame_id: str = "map") -> TelemetrySnapshot:
        self._step()
        with self._lock:
            return TelemetrySnapshot(
                connected=True,
                armed=self.armed,
                mode=self.mode,
                x=self.x,
                y=self.y,
                z=self.z,
                yaw=self.yaw,
                voltage=self.voltage,
                frame_id=frame_id,
                aruco_pose_valid=True,
                aruco_x=self.x,
                aruco_y=self.y,
                aruco_z=self.z,
            )

    def navigate(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float = 0.0,
        speed: float = 0.5,
        frame_id: str = "map",
        auto_arm: bool = False,
    ) -> bool:
        self._step()
        with self._lock:
            if auto_arm and not self.armed:
                self.armed = True
            if not self.armed:
                return False
            self._landing = False
            self.mode = "OFFBOARD"
            self.speed = max(0.1, float(speed))
            if frame_id == "body":
                self.tx = self.x + float(x)
                self.ty = self.y + float(y)
                self.tz = self.z + float(z)
            else:
                self.tx = float(x)
                self.ty = float(y)
                self.tz = float(z)
            self.yaw = float(yaw)
            return True

    def land(self) -> bool:
        self._step()
        with self._lock:
            if self.armed:
                self._landing = True
                self.mode = "AUTO.LAND"
            return True

    def emergency_stop(self, land: bool = True) -> bool:
        self._step()
        with self._lock:
            self.tx, self.ty, self.tz = self.x, self.y, self.z
            if land and self.armed:
                self._landing = True
                self.mode = "AUTO.LAND"
            return True

    def read_frame_bgr(self) -> np.ndarray:
        t = self.get_telemetry()
        if self._frame_provider is not None:
            return self._frame_provider(t.x, t.y, t.z)
        # Синтетический тестовый кадр пола с разметкой
        canvas = np.full((480, 640, 3), 210, dtype=np.uint8)
        cv2.putText(
            canvas,
            f"MOCK CAM pos=({t.x:.2f}, {t.y:.2f}, {t.z:.2f})",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 40, 40),
            2,
        )
        return canvas


class DroneAdapter:
    """
    Унифицированный интерфейс управления дроном «Обрик» (реальный борт ROS 2 / SITL / Sandbox / Mock).
    Гарантирует:
    - единый формат кадров камеры BGR (`uint8`, OpenCV);
    - автовыбор общей системы координат `aruco_map` (для роя на реальном поле) с fallback на `map`;
    - жёсткое ограничение высоты <= 4.0 м;
    - контроль перехвата управления с пульта (RC Override / Kill Switch) и просадки АКБ.
    """

    def __init__(
        self,
        node_name: str = "champions_snake_node",
        force_mock: bool = False,
        mock_initial_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mock_frame_provider: Callable[[float, float, float], np.ndarray] | None = None,
        subscribe_aruco_topic: bool = True,
    ) -> None:
        self.node_name = node_name
        self.mock_mode = force_mock or (not HAS_SVERK)
        self.drone = None
        self.mock_backend: MockKinematicsBackend | None = None

        self._aruco_lock = threading.RLock()
        self._latest_aruco_xyz: tuple[float, float, float] | None = None
        self._latest_aruco_ts: float = 0.0
        self._active_frame_id: str | None = None
        self._was_offboard_armed: bool = False

        if self.mock_mode:
            self.mock_backend = MockKinematicsBackend(
                initial_xyz=mock_initial_xyz,
                frame_provider=mock_frame_provider,
            )
            self._active_frame_id = "aruco_map"
        else:
            self.drone = self._init_sverk(node_name)
            # Настраиваем камеру, если это веб-песочница с drone.camera
            if hasattr(self.drone, "camera") and hasattr(self.drone.camera, "configure"):
                try:
                    self.drone.camera.configure(width=640, height=480, fov=70, frame_rate=15)
                except Exception:
                    pass
            # Подписываемся на прямой топик локализации ArUco /aruco/loc/pose_cov (из opencv.md)
            if subscribe_aruco_topic and HAS_GEOM_MSGS and hasattr(self.drone, "topic"):
                try:
                    self.drone.topic.subscribe(
                        PoseWithCovarianceStamped,
                        "/aruco/loc/pose_cov",
                        self._on_aruco_pose_cov,
                    )
                except Exception:
                    pass

    @staticmethod
    def _init_sverk(node_name: str):
        """Совместимая инициализация для реального ROS 2 (`Nodename`) и веб-симулятора (`drone_id`)."""
        try:
            return sverk_interfaces.init(Nodename=node_name)
        except TypeError:
            pass
        try:
            return sverk_interfaces.init(drone_id="drone_1")
        except TypeError:
            return sverk_interfaces.init()

    def _on_aruco_pose_cov(self, msg) -> None:
        try:
            p = msg.pose.pose.position
            with self._aruco_lock:
                self._latest_aruco_xyz = (float(p.x), float(p.y), float(p.z))
                self._latest_aruco_ts = time.monotonic()
        except Exception:
            pass

    def spin_once(self) -> None:
        """Прокручивает одно событие ROS 2 для обновления подписок топиков, если доступно."""
        if not self.mock_mode and self.drone is not None and hasattr(self.drone, "topic"):
            if hasattr(self.drone.topic, "spin_once"):
                try:
                    self.drone.topic.spin_once()
                except Exception:
                    pass

    def resolve_navigation_frame(self) -> str:
        """
        Определяет рабочую систему координат:
        - На реальном полигоне все 3 дрона имеют общую систему `aruco_map` (карта меток пола).
        - В симуляторе без TF `aruco_map` автоматически выбирается `map`.
        """
        if self._active_frame_id is not None:
            return self._active_frame_id

        pref = config.NAVIGATION_FRAME.strip().lower()
        if pref in ("map", "aruco_map"):
            self._active_frame_id = pref
            return pref

        if self.mock_mode:
            self._active_frame_id = "aruco_map"
            return self._active_frame_id

        # Пробуем получить валидную телеметрию в общей системе координат маркеров `aruco_map`
        for _ in range(3):
            try:
                t = self.drone.control.get_telemetry(frame_id="aruco_map")
                if (
                    getattr(t, "connected", True)
                    and math.isfinite(float(t.x))
                    and math.isfinite(float(t.y))
                ):
                    self._active_frame_id = "aruco_map"
                    return "aruco_map"
            except Exception:
                pass
            time.sleep(0.08)

        self._active_frame_id = "map"
        return "map"

    def get_telemetry(self, frame_id: str | None = None) -> TelemetrySnapshot:
        """Возвращает полный снимок телеметрии дрона и данных ArUco-позиционирования."""
        self.spin_once()
        target_frame = frame_id or self.resolve_navigation_frame()

        if self.mock_mode and self.mock_backend is not None:
            return self.mock_backend.get_telemetry(frame_id=target_frame)

        raw = None
        used_frame = target_frame
        try:
            raw = self.drone.control.get_telemetry(frame_id=target_frame)
            if not (math.isfinite(float(raw.x)) and math.isfinite(float(raw.y))):
                raw = None
        except Exception:
            raw = None

        if raw is None and target_frame != "map" and config.NAVIGATION_FRAME != "aruco_map":
            used_frame = "map"
            raw = self.drone.control.get_telemetry(frame_id="map")
        if raw is None:
            raise FailsafeError(f"Нет координат в {target_frame}.")

        with self._aruco_lock:
            aruco_fresh = (time.monotonic() - self._latest_aruco_ts) < 2.0
            ax, ay, az = self._latest_aruco_xyz if self._latest_aruco_xyz else (0.0, 0.0, 0.0)

        return TelemetrySnapshot(
            connected=bool(getattr(raw, "connected", True)),
            armed=bool(getattr(raw, "armed", False)),
            mode=str(getattr(raw, "mode", "UNKNOWN")),
            x=float(getattr(raw, "x", 0.0)),
            y=float(getattr(raw, "y", 0.0)),
            z=float(getattr(raw, "z", 0.0)),
            yaw=float(getattr(raw, "yaw", 0.0)),
            vx=float(getattr(raw, "vx", 0.0)),
            vy=float(getattr(raw, "vy", 0.0)),
            vz=float(getattr(raw, "vz", 0.0)),
            voltage=float(getattr(raw, "voltage", 0.0)),
            frame_id=used_frame,
            aruco_pose_valid=aruco_fresh,
            aruco_x=ax,
            aruco_y=ay,
            aruco_z=az,
            timestamp=time.time(),
        )

    def get_position(self) -> tuple[float, float, float]:
        t = self.get_telemetry()
        return (t.x, t.y, t.z)

    def check_preflight_battery(self) -> tuple[bool, str]:
        """Проверяет уровень заряда АКБ перед вылетом (>= 40% по п. 2.6.9 регламента)."""
        t = self.get_telemetry()
        if t.voltage <= 1.0:
            return self.mock_mode, "Нет показаний напряжения АКБ"
        cells = config.BATTERY_CELLS
        if cells <= 0:
            if t.voltage >= 13.0:
                cells = 4
            elif t.voltage >= 9.5:
                cells = 3
            elif t.voltage >= 6.2:
                cells = 2
            else:
                cells = 1
        cell_v = t.voltage / cells
        ok = cell_v >= config.MIN_PREFLIGHT_CELL_V
        status = f"АКБ: {t.voltage:.2f} В ({cells}S, {cell_v:.2f} В/банку)"
        return ok, status

    def check_inflight_safety(self) -> None:
        """
        Контролирует в каждом цикле полёта:
        1) перехват управления пилотом с пульта или срабатывание KILL SWITCH;
        2) критическую просадку напряжения АКБ.
        """
        t = self.get_telemetry()
        if not t.connected:
            raise FailsafeError("Потеря связи с полётным контроллером PX4 (connected=False)!")
        if not self.mock_mode and t.armed and not t.aruco_pose_valid:
            raise FailsafeError("В полёте потеряна свежая локализация ArUco.")

        if self._was_offboard_armed:
            mode_up = t.mode.upper()
            if not t.armed:
                raise FailsafeError("Дрон дизармирован в полёте (KILL SWITCH / посадка) — остановка миссии.")
            if any(m in mode_up for m in ("POSCTL", "POSITION", "STABILIZED", "ALTCTL", "ACRO", "MANUAL")):
                raise FailsafeError(f"Обнаружен перехват управления пилотом с пульта (режим {t.mode})!")

        if t.voltage > 5.0:
            cells = config.BATTERY_CELLS or (4 if t.voltage >= 13.0 else (3 if t.voltage >= 9.2 else 2))
            if (t.voltage / cells) < config.CRITICAL_FLIGHT_CELL_V:
                raise FailsafeError(
                    f"Критически низкий заряд АКБ в полёте: {t.voltage:.2f} В ({t.voltage / cells:.2f} В/банку)!"
                )

    def navigate(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float = 0.0,
        speed: float | None = None,
        frame_id: str | None = None,
        auto_arm: bool = False,
    ) -> None:
        """Безопасная отправка целевой точки с жёстким ограничением высоты <= 4.0 м."""
        safe_z = config.get_safe_flight_height(z)
        spd = float(config.FLIGHT_SPEED if speed is None else speed)
        fid = frame_id or self.resolve_navigation_frame()

        if self.mock_mode and self.mock_backend is not None:
            self.mock_backend.navigate(x=x, y=y, z=safe_z, yaw=yaw, speed=spd, frame_id=fid, auto_arm=auto_arm)
            if auto_arm:
                self._was_offboard_armed = True
            return

        resp = self.drone.control.navigate(
            x=float(x),
            y=float(y),
            z=float(safe_z),
            yaw=float(yaw),
            speed=spd,
            frame_id=fid,
            auto_arm=bool(auto_arm),
        )
        if auto_arm and getattr(resp, "success", True):
            self._was_offboard_armed = True

    def land(self) -> None:
        """Переводит дрон в штатную автоматическую посадку (AUTO.LAND)."""
        self._was_offboard_armed = False
        if self.mock_mode and self.mock_backend is not None:
            self.mock_backend.land()
            return
        try:
            self.drone.control.land()
        except Exception:
            if hasattr(self.drone.control, "emergency_stop"):
                self.drone.control.emergency_stop(land=True)

    def emergency_stop_and_land(self) -> None:
        """Немедленно останавливает активный манёвр и инициирует безопасную посадку."""
        self._was_offboard_armed = False
        if self.mock_mode and self.mock_backend is not None:
            self.mock_backend.emergency_stop(land=True)
            return
        try:
            if hasattr(self.drone.control, "emergency_stop"):
                self.drone.control.emergency_stop(land=True)
                return
        except Exception:
            pass
        self.land()

    def read_camera_bgr(self, timeout: float = 0.6) -> np.ndarray | None:
        """
        Считывает кадр с бортовой камеры и ВСЕГДА приводит его к формату OpenCV BGR (`uint8`):
        - На реальном «Обрике» (ROS 2): `drone.image.take_picture(timeout=...)` -> уже BGR!
        - В веб-песочнице: `drone.camera.read_numpy(encoding="rgb8")` -> конвертируется RGB -> BGR!
        """
        if self.mock_mode and self.mock_backend is not None:
            return self.mock_backend.read_frame_bgr()

        # 1. Основной интерфейс реального дрона Обрик (см. obrik_docs/opencv.md)
        if hasattr(self.drone, "image") and hasattr(self.drone.image, "take_picture"):
            try:
                img = self.drone.image.take_picture(timeout=timeout)
                if img is not None and img.size > 0:
                    return img[:, :, :3].copy()
            except Exception:
                pass

        # 2. Совместимость с веб-симулятором Сверх (drone.camera.read_numpy)
        if hasattr(self.drone, "camera") and hasattr(self.drone.camera, "read_numpy"):
            try:
                rgb = self.drone.camera.read_numpy(encoding="rgb8", timeout=timeout)
                if rgb is not None and rgb.size > 0:
                    return cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
            except Exception:
                pass

        return None

    def publish_debug_image(self, bgr_frame: np.ndarray) -> None:
        """Публикует размеченный кадр детектора в ROS 2 топик `/out_detection` (для СВЕРХ WEB)."""
        if self.mock_mode or self.drone is None:
            return
        if hasattr(self.drone, "image") and hasattr(self.drone.image, "publish"):
            try:
                self.drone.image.publish(bgr_frame)
            except Exception:
                pass

    def set_led(self, r: int, g: int, b: int, effect: str = "fill") -> None:
        """Неблокирующая световая индикация этапа миссии на светодиодной ленте Обрика."""
        if self.mock_mode or self.drone is None:
            return
        led = getattr(self.drone, "led", None)
        if led is not None and hasattr(led, "set_effect"):
            try:
                led.set_effect(effect, r=int(r), g=int(g), b=int(b))
            except Exception:
                pass

    def close(self) -> None:
        if not self.mock_mode and self.drone is not None:
            try:
                self.drone.close()
            except Exception:
                pass
