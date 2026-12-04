"""
Модуль междронового обмена по протоколу ESP-NOW через плату ESP32 (UART)
с автоматическим fallback в режим локальной UDP-симуляции при отсутствии ESP32.

Строго соответствует п. 2.1 («Обмен данными по ESP-NOW», пп. 14–17) регламента:
- Частота широковещательной рассылки: >= 10 Гц (>= 5 Гц по регламенту).
- Обязательные поля пакета: `team_id` (44), `drone_id`, `role`, `timestamp`,
  `x`, `y`, `stage`, `dist_to_prev`, `cmd` (размер пакета <= 240 байт).
- Неблокирующее асинхронное журналирование всех TX и RX пакетов в `logs/espnow_*.csv`
  через выделенную очередь записи (без задержек контура управления и радиообмена),
  с методом `flush_logs()` для гарантированной фиксации команды взлёта на диске до арминга.
- Автоопределение порта ESP32 роя на платах «Обрик» (`$SWARM_UART_PORT`, USB,
  Radxa CM5 `/dev/ttyS4`, Orange Pi Zero 3W `/dev/ttyS2`) с защитой порта PX4 (`MicroXRCEAgent`).
- Строго односторонняя отправка телеметрии на ноутбук (`web_monitor/server.py`) по UDP.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import queue
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config

try:
    import serial  # type: ignore
    HAS_PYSERIAL = hasattr(serial, "Serial")
except ImportError:
    serial = None
    HAS_PYSERIAL = False


@dataclass
class PeerState:
    team_id: int
    drone_id: int
    role: int
    timestamp: int
    x: float
    y: float
    z: float
    stage: str
    dist_to_prev: float
    cmd: str
    slot: int = -1
    seq: int = 0
    join_slot: int = 0
    join_x: float = 0.0
    join_y: float = 0.0
    target_id: int = 0
    f1: tuple[float, float] | None = None
    f2: tuple[float, float] | None = None
    marker_id: int = 0
    rx_monotonic: float = field(default_factory=time.monotonic)
    rx_unix: float = field(default_factory=time.time)
    rx_count: int = 1


def _find_ports_used_by_px4_agent() -> set[str]:
    """Определяет UART-порты, открытые процессом `MicroXRCEAgent` (связь с PX4), чтобы никогда их не трогать."""
    protected: set[str] = set()
    proc_root = Path("/proc")
    if not proc_root.exists():
        return protected
    for cmd_file in proc_root.glob("[0-9]*/cmdline"):
        try:
            raw = cmd_file.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
            if "MicroXRCEAgent" in raw:
                parts = raw.split()
                for idx, tok in enumerate(parts):
                    if tok in ("-d", "--dev") and idx + 1 < len(parts):
                        protected.add(os.path.realpath(parts[idx + 1]))
                    elif tok.startswith("/dev/tty"):
                        protected.add(os.path.realpath(tok))
        except Exception:
            continue
    return protected


def detect_esp32_serial_port(override: str | None = None) -> str | None:
    """
    Находит последовательный порт подключённого модуля ESP32 роя:
    1. Явный `SERIAL_PORT_OVERRIDE` из `config.py`.
    2. Системная переменная `SWARM_UART_PORT` контейнера `sverk_ros2` (см. `obrik_docs/swarm-ros2.md`).
    3. USB-порты `/dev/ttyUSB*`, `/dev/ttyACM*`.
    4. Штатные аппаратные порты роя на платах Radxa CM5 (`/dev/ttyS4`) и Orange Pi Zero 3W (`/dev/ttyS2`),
       если они существуют и не заняты `MicroXRCEAgent`.
    """
    if not HAS_PYSERIAL:
        return None

    protected = _find_ports_used_by_px4_agent()

    explicit = override or config.SERIAL_PORT_OVERRIDE or os.environ.get("SWARM_UART_PORT")
    if explicit:
        if os.path.exists(explicit) and os.path.realpath(explicit) not in protected:
            return explicit
        if os.name == "nt" and explicit.upper().startswith("COM"):
            return explicit

    usb_ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    for p in usb_ports:
        if os.path.realpath(p) not in protected:
            return p

    dt_model = ""
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        try:
            dt_model = model_path.read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            dt_model = ""

    board_candidates: list[str] = []
    if "radxa" in dt_model or "rk3588" in dt_model:
        board_candidates.append("/dev/ttyS4")
    elif "orange pi zero" in dt_model or ("sun" in dt_model and os.path.exists("/dev/ttyS7")):
        board_candidates.append("/dev/ttyS2")

    for cand in board_candidates:
        if os.path.exists(cand) and os.path.realpath(cand) not in protected:
            return cand

    return None


class EspNowBridge:
    """
    Двунаправленный транспорт ESP-NOW (>= 10 Гц) с потокобезопасным состоянием,
    неблокирующим фоновым CSV-логгером и односторонней отправкой телеметрии в веб-монитор.
    """

    def __init__(
        self,
        drone_id: int | None = None,
        team_id: int | None = None,
        is_leader: bool | None = None,
        log_tag: str = "mission",
        force_sim: bool = False,
        auto_start_background: bool = True,
    ) -> None:
        self.drone_id = int(config.DRONE_ID if drone_id is None else drone_id)
        self.team_id = int(config.TEAM_ID if team_id is None else team_id)
        self.is_leader = (
            (self.drone_id == config.LEADER_ID) if is_leader is None else bool(is_leader)
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        port = None if force_sim else detect_esp32_serial_port()
        self.serial_port_name: str | None = None
        self.ser = None
        self.sim_sock: socket.socket | None = None
        self.sim_mode = True

        if port is not None:
            try:
                self.ser = serial.Serial(
                    port,
                    baudrate=config.UART_BAUDRATE,
                    timeout=0.005,
                    write_timeout=0.05,
                )
                time.sleep(0.15)
                self.ser.reset_input_buffer()
                self.serial_port_name = port
                self.sim_mode = False
                print(
                    f"[ESP-NOW UART] Модуль ESP32 подключён: {port} ({config.UART_BAUDRATE} бод)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[ESP-NOW ПРЕДУПРЕЖДЕНИЕ] Не удалось открыть {port} ({exc}) -> переход в режим симуляции.",
                    flush=True,
                )
                self.ser = None
                self.sim_mode = True

        if self.sim_mode:
            try:
                self.sim_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.sim_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.sim_sock.bind(("0.0.0.0", config.SIM_ESPNOW_BASE_PORT + self.drone_id))
                self.sim_sock.setblocking(False)
                print(
                    f"[ESP-NOW SIM] Плата ESP32 не обнаружена — активен стендовый режим эмуляции "
                    f"(UDP порт {config.SIM_ESPNOW_BASE_PORT + self.drone_id})",
                    flush=True,
                )
            except OSError as exc:
                self.sim_sock = None
                print(f"[ESP-NOW SIM] Ошибка сокета симуляции ({exc}) — локальный режим.", flush=True)

        try:
            self.web_sock: socket.socket | None = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.web_sock.setblocking(False)
        except OSError:
            self.web_sock = None

        self.peers: dict[int, PeerState] = {}
        self.tx_count: int = 0
        self.rx_count: int = 0
        self._last_tx_mono: float = 0.0
        self._last_web_mono: float = 0.0
        self._uart_rx_buf: str = ""

        self._my_state: dict[str, Any] = {
            "role": 0 if self.is_leader else 1,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "stage": "INIT",
            "cmd": "NONE",
            "slot": 0 if self.is_leader else -1,
            "seq": 0,
            "join_slot": 0,
            "join_x": 0.0,
            "join_y": 0.0,
            "target_id": 0,
            "f1": None,
            "f2": None,
            "marker_id": config.DEFAULT_FIGURE_ID,
        }
        self._web_extra: dict[str, Any] = {}

        # Неблокирующий асинхронный CSV-журнал (п. 17 регламента)
        os.makedirs(config.LOG_DIR, exist_ok=True)
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        role_slug = "leader" if self.is_leader else "follower"
        self.log_path = os.path.join(
            config.LOG_DIR, f"espnow_{log_tag}_{role_slug}_{self.drone_id}_{ts_str}.csv"
        )
        self._log_file = open(self.log_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._log_file)
        self._csv_writer.writerow([
            "iso_time",
            "unix_ts",
            "direction",
            "team_id",
            "drone_id",
            "role",
            "timestamp",
            "x",
            "y",
            "z",
            "stage",
            "dist_to_prev",
            "cmd",
            "slot",
            "seq",
            "raw_payload",
        ])
        self._log_file.flush()

        self._log_queue: queue.Queue[list[Any] | threading.Event | None] = queue.Queue()
        self._log_thread = threading.Thread(
            target=self._csv_writer_loop,
            name=f"espnow-csv-{self.drone_id}",
            daemon=True,
        )
        self._log_thread.start()

        if auto_start_background:
            self.start_background()

    def _csv_writer_loop(self) -> None:
        """Выделенный поток записи CSV-журнала: никогда не блокирует радиообмен и управление полётом."""
        while True:
            item = self._log_queue.get()
            if item is None:
                self._log_file.flush()
                break
            if isinstance(item, threading.Event):
                self._log_file.flush()
                item.set()
                continue

            batch = [item]
            while len(batch) < 64:
                try:
                    nxt = self._log_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._csv_writer.writerows(batch)
                    self._log_file.flush()
                    return
                if isinstance(nxt, threading.Event):
                    self._csv_writer.writerows(batch)
                    batch.clear()
                    self._log_file.flush()
                    nxt.set()
                else:
                    batch.append(nxt)

            if batch:
                self._csv_writer.writerows(batch)
                self._log_file.flush()

    def flush_logs(self, timeout: float = 1.0) -> None:
        """Синхронный барьер сброса очереди логов на диск (вызывается ведомым перед самым взлётом)."""
        if not self._log_thread.is_alive():
            return
        done = threading.Event()
        self._log_queue.put(done)
        done.wait(timeout=timeout)

    def start_background(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._background_loop,
            name=f"espnow-bridge-{self.drone_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def _background_loop(self) -> None:
        tx_period = 1.0 / max(5.0, float(config.ESPNOW_HZ))
        while not self._stop_event.is_set():
            self.poll_rx()
            now = time.monotonic()
            if (now - self._last_tx_mono) >= tx_period:
                self.transmit_once()
            time.sleep(0.005)

    def update_state(
        self,
        *,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        stage: str | None = None,
        cmd: str | None = None,
        slot: int | None = None,
        role: int | None = None,
        seq: int | None = None,
        join_slot: int | None = None,
        join_target: tuple[float, float] | None = None,
        target_id: int | None = None,
        f1: tuple[float, float] | None = None,
        f2: tuple[float, float] | None = None,
        marker_id: int | None = None,
        web_extra: dict[str, Any] | None = None,
    ) -> None:
        """Потокобезопасно обновляет текущие координаты и команды дрона для рассылки >= 10 Гц."""
        with self._lock:
            if x is not None:
                self._my_state["x"] = round(float(x), 3)
            if y is not None:
                self._my_state["y"] = round(float(y), 3)
            if z is not None:
                self._my_state["z"] = round(float(z), 3)
            if stage is not None:
                self._my_state["stage"] = str(stage)
            if cmd is not None:
                self._my_state["cmd"] = str(cmd)
            if slot is not None:
                self._my_state["slot"] = int(slot)
                if not self.is_leader and int(slot) > 0:
                    self._my_state["role"] = int(slot)
            if role is not None:
                self._my_state["role"] = int(role)
            if seq is not None:
                self._my_state["seq"] = int(seq)
            if join_slot is not None:
                self._my_state["join_slot"] = int(join_slot)
            if join_target is not None:
                self._my_state["join_x"] = round(float(join_target[0]), 3)
                self._my_state["join_y"] = round(float(join_target[1]), 3)
            if target_id is not None:
                self._my_state["target_id"] = int(target_id)
            if f1 is not None:
                self._my_state["f1"] = (round(float(f1[0]), 3), round(float(f1[1]), 3))
            if f2 is not None:
                self._my_state["f2"] = (round(float(f2[0]), 3), round(float(f2[1]), 3))
            if marker_id is not None:
                self._my_state["marker_id"] = int(marker_id)
            if web_extra is not None:
                self._web_extra = dict(web_extra)

    def compute_dist_to_prev(self) -> float:
        """
        Вычисляет дистанцию (м) до впереди идущего дрона цепочки строго по координатам,
        полученным по ESP-NOW (п. 5 и п. 14 регламента).
        """
        with self._lock:
            my_slot = int(self._my_state["slot"])
            if self.is_leader or my_slot == 0:
                return 0.0
            if my_slot < 0:
                return -1.0
            prev_slot = my_slot - 1
            mx, my = float(self._my_state["x"]), float(self._my_state["y"])
            now = time.monotonic()
            for peer in self.peers.values():
                if now - peer.rx_monotonic <= 1 and (peer.slot == prev_slot or (prev_slot == 0 and peer.role == 0)):
                    return round(math.hypot(mx - peer.x, my - peer.y), 3)
            return -1.0

    def _build_wire_packet(self) -> tuple[dict[str, Any], str]:
        """Формирует пакет ESP-NOW (< 240 байт) со всеми обязательными полями регламента."""
        now_ms = int(time.time() * 1000)
        dist_prev = self.compute_dist_to_prev()
        st = self._my_state

        if config.PACKET_WIRE_FORMAT == "json_compact":
            wire: dict[str, Any] = {
                "t": self.team_id,
                "id": self.drone_id,
                "r": st["role"],
                "ts": now_ms,
                "x": st["x"],
                "y": st["y"],
                "z": st["z"],
                "st": st["stage"],
                "d": dist_prev,
                "cmd": st["cmd"],
                "sl": st["slot"],
                "sq": st["seq"],
            }
            if self.is_leader:
                wire["js"] = st["join_slot"]
                wire["jx"] = st["join_x"]
                wire["jy"] = st["join_y"]
                wire["tid"] = st["target_id"]
                if st["f1"] is not None:
                    wire["f1"] = list(st["f1"])
                if st["f2"] is not None:
                    wire["f2"] = list(st["f2"])
                wire["mk"] = st["marker_id"]
        else:
            wire = {
                "team_id": self.team_id,
                "drone_id": self.drone_id,
                "role": st["role"],
                "timestamp": now_ms,
                "x": round(st["x"], 2),
                "y": round(st["y"], 2),
                "z": round(st["z"], 2),
                "stage": st["stage"],
                "dist_to_prev": round(dist_prev, 2),
                "cmd": st["cmd"],
                "sl": st["slot"],
                "sq": st["seq"],
            }
            if self.is_leader:
                if st["join_slot"] > 0:
                    # Во время вызова ведомого цепочка зависает: шаговые цели f1/f2 не нужны,
                    # вместо них передаются параметры назначения (экономия эфира, пакет < 240 байт)
                    wire["js"] = st["join_slot"]
                    wire["jx"] = round(st["join_x"], 2)
                    wire["jy"] = round(st["join_y"], 2)
                    wire["tid"] = st["target_id"]
                else:
                    if st["f1"] is not None:
                        wire["f1"] = [round(st["f1"][0], 2), round(st["f1"][1], 2)]
                    if st["f2"] is not None:
                        wire["f2"] = [round(st["f2"][0], 2), round(st["f2"][1], 2)]
                wire["mk"] = st["marker_id"]

        raw = json.dumps(wire, separators=(",", ":"), ensure_ascii=False)
        # Страховка лимита кадра ESP-NOW (250 байт): убираем необязательные поля, обязательные не трогаем
        for optional_key in ("mk",):
            if len(raw.encode("utf-8")) <= 240:
                break
            wire.pop(optional_key, None)
            raw = json.dumps(wire, separators=(",", ":"), ensure_ascii=False)
        return wire, raw

    def _enqueue_csv(
        self,
        direction: str,
        team_id: int,
        drone_id: int,
        role: int,
        pkt_ts: int,
        x: float,
        y: float,
        z: float,
        stage: str,
        dist_to_prev: float,
        cmd: str,
        slot: int,
        seq: int,
        raw: str,
    ) -> None:
        now = time.time()
        iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat()
        self._log_queue.put_nowait([
            iso,
            f"{now:.6f}",
            direction,
            team_id,
            drone_id,
            role,
            pkt_ts,
            x,
            y,
            z,
            stage,
            dist_to_prev,
            cmd,
            slot,
            seq,
            raw,
        ])

    def transmit_once(self, force_web: bool = False) -> dict[str, Any]:
        """Немедленно отправляет один широковещательный пакет ESP-NOW и ставит запись в очередь CSV."""
        with self._lock:
            wire, raw = self._build_wire_packet()
            payload_bytes = (raw + "\n").encode("utf-8")

            if not self.sim_mode and self.ser is not None:
                try:
                    self.ser.write(payload_bytes)
                except Exception:
                    pass
            elif self.sim_sock is not None:
                target_ids = set(config.SIM_SWARM_IDS) | {config.LEADER_ID} | set(config.FOLLOWER_IDS)
                for tid in target_ids:
                    if tid != self.drone_id:
                        try:
                            self.sim_sock.sendto(
                                payload_bytes,
                                (config.SIM_ESPNOW_HOST, config.SIM_ESPNOW_BASE_PORT + int(tid)),
                            )
                        except OSError:
                            pass

            self.tx_count += 1
            self._last_tx_mono = time.monotonic()

            st = self._my_state
            dist_val = wire.get("dist_to_prev", wire.get("d", 0.0))
            ts_val = wire.get("timestamp", wire.get("ts", 0))
            st_snap = (
                st["role"],
                ts_val,
                st["x"],
                st["y"],
                st["z"],
                st["stage"],
                dist_val,
                st["cmd"],
                st["slot"],
                st["seq"],
            )

            web_period = 1.0 / max(2.0, float(config.WEB_TELEMETRY_HZ))
            if self.web_sock is not None and (
                force_web or (self._last_tx_mono - self._last_web_mono) >= web_period
            ):
                self._send_web_telemetry_locked(dist_val, ts_val)
                self._last_web_mono = self._last_tx_mono

        self._enqueue_csv(
            "TX",
            self.team_id,
            self.drone_id,
            st_snap[0],
            st_snap[1],
            st_snap[2],
            st_snap[3],
            st_snap[4],
            st_snap[5],
            st_snap[6],
            st_snap[7],
            st_snap[8],
            st_snap[9],
            raw,
        )
        return wire

    def _send_web_telemetry_locked(self, dist_to_prev: float, ts_ms: int) -> None:
        if self.web_sock is None:
            return
        st = self._my_state
        peers_snapshot = {
            str(pid): {
                "drone_id": p.drone_id,
                "role": p.role,
                "role_label": config.role_label(p.drone_id, p.slot),
                "x": p.x,
                "y": p.y,
                "z": p.z,
                "stage": p.stage,
                "dist_to_prev": p.dist_to_prev,
                "cmd": p.cmd,
                "slot": p.slot,
                "age_sec": round(max(0.0, time.monotonic() - p.rx_monotonic), 2),
            }
            for pid, p in self.peers.items()
        }
        web_pkt: dict[str, Any] = {
            "source": "drone_telemetry",
            "team_id": self.team_id,
            "team_name": config.TEAM_NAME,
            "drone_id": self.drone_id,
            "is_leader": self.is_leader,
            "role": st["role"],
            "role_label": config.role_label(self.drone_id, st["slot"]),
            "timestamp": ts_ms,
            "x": st["x"],
            "y": st["y"],
            "z": st["z"],
            "stage": st["stage"],
            "dist_to_prev": dist_to_prev,
            "cmd": st["cmd"],
            "slot": st["slot"],
            "seq": st["seq"],
            "marker_id": st["marker_id"],
            "figure_name": config.FIGURES.get(st["marker_id"], "Не определена"),
            "espnow_mode": "SIM_UDP" if self.sim_mode else f"UART:{self.serial_port_name}",
            "tx_count": self.tx_count,
            "rx_count": self.rx_count,
            "peers": peers_snapshot,
            "grid": {
                "cols": config.GRID_COLS,
                "rows": config.GRID_ROWS,
                "min_x": config.FIELD_MIN_X,
                "max_x": config.FIELD_MAX_X,
                "min_y": config.FIELD_MIN_Y,
                "max_y": config.FIELD_MAX_Y,
                "center_x": config.FIELD_CENTER_X,
                "center_y": config.FIELD_CENTER_Y,
                "step": config.GRID_STEP,
                "origin_x": config.GRID_ORIGIN_X,
                "origin_y": config.GRID_ORIGIN_Y,
                "aruco_layout": [list(row) for row in config.ARUCO_GRID_LAYOUT_4X4],
            },
        }
        if self._web_extra:
            web_pkt.update(self._web_extra)

        try:
            encoded = json.dumps(web_pkt, ensure_ascii=False).encode("utf-8")
            self.web_sock.sendto(encoded, (config.LAPTOP_IP, config.LAPTOP_UDP_PORT))
        except OSError:
            pass

    def _parse_and_record_line(self, line: str) -> None:
        line = line.strip()
        if not line or not line.startswith("{"):
            return
        try:
            pkt = json.loads(line)
        except json.JSONDecodeError:
            return

        t_id = pkt.get("team_id", pkt.get("t"))
        d_id = pkt.get("drone_id", pkt.get("id"))
        if t_id is None or d_id is None:
            return
        t_id = int(t_id)
        d_id = int(d_id)
        if t_id != self.team_id or d_id == self.drone_id:
            return

        role = int(pkt.get("role", pkt.get("r", 1)))
        pkt_ts = int(pkt.get("timestamp", pkt.get("ts", 0)))
        x = float(pkt.get("x", 0.0))
        y = float(pkt.get("y", 0.0))
        z = float(pkt.get("z", 0.0))
        stage = str(pkt.get("stage", pkt.get("st", "UNKNOWN")))
        dist_prev = float(pkt.get("dist_to_prev", pkt.get("d", -1.0)))
        cmd = str(pkt.get("cmd", "NONE"))
        slot = int(pkt.get("slot", pkt.get("sl", 0 if role == 0 else -1)))
        seq = int(pkt.get("seq", pkt.get("sq", 0)))

        f1_raw = pkt.get("f1")
        f2_raw = pkt.get("f2")
        f1 = (float(f1_raw[0]), float(f1_raw[1])) if isinstance(f1_raw, list) and len(f1_raw) == 2 else None
        f2 = (float(f2_raw[0]), float(f2_raw[1])) if isinstance(f2_raw, list) and len(f2_raw) == 2 else None

        with self._lock:
            prev_cnt = self.peers[d_id].rx_count if d_id in self.peers else 0
            self.peers[d_id] = PeerState(
                team_id=t_id,
                drone_id=d_id,
                role=role,
                timestamp=pkt_ts,
                x=x,
                y=y,
                z=z,
                stage=stage,
                dist_to_prev=dist_prev,
                cmd=cmd,
                slot=slot,
                seq=seq,
                join_slot=int(pkt.get("js", 0)),
                join_x=float(pkt.get("jx", 0.0)),
                join_y=float(pkt.get("jy", 0.0)),
                target_id=int(pkt.get("tid", 0)),
                f1=f1,
                f2=f2,
                marker_id=int(pkt.get("mk", 0)),
                rx_monotonic=time.monotonic(),
                rx_unix=time.time(),
                rx_count=prev_cnt + 1,
            )
            self.rx_count += 1

        self._enqueue_csv(
            "RX",
            t_id,
            d_id,
            role,
            pkt_ts,
            x,
            y,
            z,
            stage,
            dist_prev,
            cmd,
            slot,
            seq,
            line,
        )

    def poll_rx(self) -> None:
        """Вычитывает все пришедшие кадры из буфера UART ESP32 или UDP-сокета симуляции."""
        if not self.sim_mode and self.ser is not None:
            try:
                waiting = self.ser.in_waiting
                if waiting > 0:
                    chunk = self.ser.read(waiting).decode("utf-8", errors="ignore")
                    self._uart_rx_buf += chunk
                    while "\n" in self._uart_rx_buf:
                        line, self._uart_rx_buf = self._uart_rx_buf.split("\n", 1)
                        self._parse_and_record_line(line)
            except Exception:
                pass
        elif self.sim_sock is not None:
            while True:
                try:
                    data, _ = self.sim_sock.recvfrom(4096)
                except (BlockingIOError, OSError):
                    break
                for line in data.decode("utf-8", errors="ignore").splitlines():
                    self._parse_and_record_line(line)

    def get_peers_snapshot(self, max_age_sec: float = 5.0) -> dict[int, PeerState]:
        now = time.monotonic()
        with self._lock:
            return {
                pid: p
                for pid, p in self.peers.items()
                if (now - p.rx_monotonic) <= max_age_sec
            }

    def get_leader_state(self, max_age_sec: float = 5.0) -> PeerState | None:
        now = time.monotonic()
        with self._lock:
            for p in self.peers.values():
                if (p.drone_id == config.LEADER_ID or p.role == 0) and (now - p.rx_monotonic) <= max_age_sec:
                    return p
        return None

    def close(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        if self._log_thread.is_alive():
            self._log_queue.put(None)
            self._log_thread.join(timeout=1.5)
        with self._lock:
            try:
                self._log_file.flush()
                self._log_file.close()
            except Exception:
                pass
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
            if self.sim_sock is not None:
                try:
                    self.sim_sock.close()
                except Exception:
                    pass
            if self.web_sock is not None:
                try:
                    self.web_sock.close()
                except Exception:
                    pass
