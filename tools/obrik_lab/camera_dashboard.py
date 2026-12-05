"""Local video and detection dashboard for a single drone."""

import argparse
import base64
from dataclasses import dataclass
from getpass import getpass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import dist
import os
from pathlib import Path
import shlex
import socket
import struct
from threading import Event, Lock, Thread
from urllib.parse import urlsplit

import cv2
import numpy as np

from single_drone_flight import FIGURES, build_route
from vision import FloorBoxObservation, box_locations_on_floor, draw_blue_boxes, find_blue_boxes


TELEMETRY_PACKET_FLAG = 1 << 31


REMOTE_FRAME_PROTOCOL = """
import shutil
import struct
import subprocess
import sys
from threading import Lock

output_lock = Lock()

def send(payload, telemetry=False):
    with output_lock:
        size = len(payload) | ((1 << 31) if telemetry else 0)
        sys.stdout.buffer.write(struct.pack("!I", size))
        sys.stdout.buffer.write(payload)
        sys.stdout.buffer.flush()

def forward_mjpeg(stream):
    size = None
    while line := stream.readline(1024):
        header = line.strip()
        if header.lower().startswith(b"content-length:"):
            size = int(header.partition(b":")[2])
            if not 0 < size <= 4_000_000:
                raise RuntimeError("Invalid MJPEG frame size")
        elif not header and size is not None:
            jpeg = stream.read(size)
            if len(jpeg) != size:
                raise RuntimeError("Truncated MJPEG frame")
            send(jpeg)
            size = None
"""

REMOTE_ROS_CAPTURE = REMOTE_FRAME_PROTOCOL + """
import json
from math import isfinite
from threading import Event, Thread
from time import monotonic

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from aruco_det_loc.msg import MarkerArray
from tf2_ros import Buffer, TransformException, TransformListener

latest = None
tags = []
tags_received = float("-inf")
last_telemetry = None
encoder = worker = source_format = None
encoder_stopped = Event()

def receive(message):
    global latest
    latest = message

def receive_tags(message):
    global tags, tags_received
    tags = sorted({marker.id for marker in message.markers})
    tags_received = monotonic()

def report_telemetry():
    global last_telemetry
    now = monotonic()
    position = None
    try:
        pose = transforms.lookup_transform("aruco_map", "body", Time())
        stamp = pose.header.stamp
        age = node.get_clock().now().nanoseconds - (stamp.sec * 1_000_000_000 + stamp.nanosec)
        p = pose.transform.translation
        if age <= 1_500_000_000 and all(map(isfinite, (p.x, p.y, p.z))):
            position = dict(x=p.x, y=p.y, z=p.z, frame=pose.header.frame_id)
    except TransformException:
        pass
    state = {"tags": tags if now - tags_received <= 1.0 else [], "position": position,
             "localization": position is not None}
    if state != last_telemetry:
        send(json.dumps(state, allow_nan=False).encode("utf-8"), telemetry=True)
        last_telemetry = state

def encode_output():
    try:
        forward_mjpeg(encoder.stdout)
    except BrokenPipeError:
        pass
    finally:
        encoder_stopped.set()

rclpy.init(args=[])
node = rclpy.create_node("camera_dashboard")
qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
subscription = node.create_subscription(Image, "/camera_1/image_raw", receive, qos)
marker_subscription = node.create_subscription(MarkerArray, "/aruco/det/markers", receive_tags, qos)
transforms = Buffer()
transform_listener = TransformListener(transforms, node)
telemetry_timer = node.create_timer(0.25, report_telemetry)
formats = {"bgr8": ("bgr24", 3), "rgb8": ("rgb24", 3), "mono8": ("gray", 1)}
last_frame = last_signal = monotonic()
try:
    while rclpy.ok() and not encoder_stopped.is_set():
        rclpy.spin_once(node, timeout_sec=0.25)
        now = monotonic()
        if latest is not None and now - last_frame >= 0.2:
            frame, latest = latest, None
            pixel_format, channels = formats[frame.encoding]
            config = (frame.width, frame.height, pixel_format)
            if encoder is None:
                source_format = config
                encoder = subprocess.Popen(
                    ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                     "-f", "rawvideo", "-pixel_format", pixel_format, "-video_size", f"{frame.width}x{frame.height}",
                     "-framerate", "5", "-i", "pipe:0", "-an", "-filter_threads", "1",
                     "-vf", "scale=w='min(960,iw)':h=-2", "-threads", "1", "-c:v", "mjpeg",
                     "-q:v", "6", "-flush_packets", "1", "-f", "mpjpeg", "pipe:1"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                )
                worker = Thread(target=encode_output, daemon=True)
                worker.start()
            if config != source_format:
                raise RuntimeError("ROS camera changed format")
            row_bytes = frame.width * channels
            raw = memoryview(frame.data)
            if frame.step != row_bytes:
                raw = b"".join(raw[start:start + row_bytes]
                               for start in range(0, frame.step * frame.height, frame.step))
            encoder.stdin.write(raw)
            encoder.stdin.flush()
            last_frame = now
        elif now - last_frame >= 3 and now - last_signal >= 3:
            send(b"")
            last_signal = now
finally:
    if encoder is not None:
        if encoder.poll() is None:
            encoder.terminate()
        encoder.wait(timeout=3)
        worker.join(timeout=1)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
"""

REMOTE_CAPTURE = REMOTE_FRAME_PROTOCOL + """
import time

index = int(sys.argv[1])
if shutil.which("ffmpeg"):
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "v4l2", "-i", f"/dev/video{index}",
        "-an", "-vf", "fps=10,scale=w='min(960,iw)':h=-2",
        "-threads", "1", "-c:v", "mjpeg", "-q:v", "6",
        "-f", "mpjpeg", "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as capture:
        try:
            forward_mjpeg(capture.stdout)
        finally:
            if capture.poll() is None:
                capture.terminate()
        sys.exit(capture.returncode or 0)

import cv2
camera = cv2.VideoCapture(index)
try:
    if not camera.isOpened():
        raise RuntimeError("Cannot open the selected remote camera")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("The remote camera did not return a frame")
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, round(h * 960 / w)))
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            send(jpg.tobytes())
        time.sleep(0.06)
finally:
    camera.release()
"""

ROSTER_PATH = Path(__file__).resolve().parents[2] / "drones.json"
with ROSTER_PATH.open(encoding="utf-8") as roster_file:
    leader = next(drone for drone in json.load(roster_file) if drone["role"] == "Лидер")
SSH_DEFAULTS = {"host": leader["host"], "port": 22, "username": "sverk", "camera": 8}
CREDENTIAL_SERVICE = "Drone Camera Dashboard"
ROS_SETUP = ("source /opt/ros/humble/setup.bash >/dev/null && "
             "source /home/sverk/sverk_ws/install/local_setup.bash >/dev/null")


def credential_account(settings):
    return f"{settings['username']}@{settings['host']}:{settings['port']}"


def saved_password(settings):
    import keyring

    try:
        return keyring.get_password(CREDENTIAL_SERVICE, credential_account(settings))
    except keyring.errors.KeyringError:
        return None


def demo_frames(stop):
    image = np.full((480, 640, 3), (112, 115, 121), np.uint8)
    for x in range(0, 640, 80):
        cv2.line(image, (x, 0), (x, 480), (95, 98, 102), 1)
    for y in range(0, 480, 80):
        cv2.line(image, (0, y), (640, y), (95, 98, 102), 1)
    markers = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for tag, x, y in ((0, 72, 64), (7, 450, 64), (12, 72, 300), (15, 450, 300)):
        cv2.rectangle(image, (x-12, y-12), (x+101, y+101), (242, 242, 242), -1)
        image[y:y+90, x:x+90] = cv2.aruco.generateImageMarker(markers, tag, 90)[..., None]
    while not stop.is_set():
        frame = image.copy()
        cv2.rectangle(frame, (251, 100), (369, 177), (210, 78, 20), -1)
        cv2.rectangle(frame, (270, 286), (369, 361), (235, 96, 27), -1)
        cv2.rectangle(frame, (180, 218), (235, 264), (28, 135, 222), -1)
        yield frame
        stop.wait(0.1)


def local_frames(index, stop):
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Локальная камера {index} недоступна")
        while not stop.is_set():
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Локальная камера перестала отдавать кадры")
            yield frame
            stop.wait(0.04)
    finally:
        camera.release()


def connect_ssh(settings, stop):
    import paramiko

    class PinnedHostKey(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            fingerprint = base64.b64encode(sha256(key.asbytes()).digest()).decode("ascii").rstrip("=")
            if expected != f"SHA256:{fingerprint}":
                raise paramiko.SSHException(f"Ключ {hostname} не подтверждён в known_hosts или OBRIK_SSH_HOST_KEY.")

    host, port = settings["host"], settings["port"]
    expected = os.environ.get("OBRIK_SSH_HOST_KEY") if host == SSH_DEFAULTS["host"] and port == SSH_DEFAULTS["port"] else None
    address = f"{host}:{port}"
    password = settings.get("password") or saved_password(settings)
    for attempt in range(3):
        if stop.is_set():
            return None
        client = paramiko.SSHClient()
        try:
            connection = socket.create_connection((host, port), timeout=6)
            try:
                client.load_system_host_keys()
                client.set_missing_host_key_policy(PinnedHostKey())
                client.connect(host, port=port, username=settings["username"], sock=connection,
                               password=password, timeout=12, banner_timeout=7, auth_timeout=7,
                               channel_timeout=6, allow_agent=not password, look_for_keys=not password)
            except BaseException:
                client.close()
                connection.close()
                raise
            return client
        except TimeoutError as error:
            if attempt == 2:
                raise RuntimeError(f"TCP {address}: дрон не ответил за 3 попытки.") from error
        except ConnectionRefusedError as error:
            raise RuntimeError(f"TCP {address}: в подключении отказано. Проверьте службу SSH и её порт.") from error
        except paramiko.BadHostKeyException as error:
            raise RuntimeError(f"SSH {address}: ключ сервера отличается от записи в known_hosts.") from error
        except paramiko.AuthenticationException as error:
            raise RuntimeError(f"SSH {address}: сервер не подтвердил вход. Проверьте пользователя и пароль или ключ.") from error
        except paramiko.SSHException as error:
            message = str(error).lower()
            if "no authentication methods" in message:
                raise RuntimeError(f"SSH {address}: введите пароль или настройте SSH-ключ.") from error
            if "banner" not in message and "no existing session" not in message:
                raise RuntimeError(f"SSH {address}: не удалось завершить установку сеанса ({error}).") from error
            if attempt == 2:
                raise RuntimeError(f"SSH {address}: сервер не завершил обмен приветствием за 3 попытки.") from error
        except OSError as error:
            raise RuntimeError(f"TCP {address}: подключение не удалось ({error}).") from error
        if stop.wait(1):
            return None


class StreamInterrupted(RuntimeError):
    pass


def read_ssh_frames(settings, stop, onboard_ros):
    client = connect_ssh(settings, stop)
    if client is None:
        return
    with client:
        if stop.is_set():
            return
        capture = REMOTE_ROS_CAPTURE if onboard_ros else REMOTE_CAPTURE
        command = f"python3 -u -c {shlex.quote(capture)} {settings['camera']}"
        if onboard_ros:
            command = "bash -c " + shlex.quote(ROS_SETUP + " && exec " + command)
        try:
            stdin, stdout, stderr = client.exec_command(command, timeout=12)
        except (OSError, EOFError) as error:
            raise StreamInterrupted(f"Не удалось открыть канал камеры по SSH: {error}") from error
        stdin.close()
        if onboard_ros:
            yield {"tags": [], "position": None, "localization": None}
        while not stop.is_set():
            try:
                prefix = stdout.read(4)
                if len(prefix) != 4:
                    channel = stderr.channel
                    detail = (channel.recv_stderr(4096).decode("utf-8", errors="replace").strip()
                              if channel.recv_stderr_ready() else "")
                    cause = detail.splitlines()[-1] if detail else "поток закрыт"
                    raise StreamInterrupted(f"Камера дрона недоступна: {cause}")
                size = struct.unpack("!I", prefix)[0]
                telemetry = bool(size & TELEMETRY_PACKET_FLAG)
                size &= ~TELEMETRY_PACKET_FLAG
                if size == 0 and onboard_ros:
                    yield None
                    continue
                if not 0 < size <= 4_000_000:
                    raise StreamInterrupted("Получен некорректный кадр по SSH")
                data = stdout.read(size)
                if len(data) != size:
                    raise StreamInterrupted("SSH-поток оборвался в середине кадра")
            except (OSError, EOFError) as error:
                raise StreamInterrupted("Камера не отправила кадр или сигнал ожидания по SSH") from error
            if telemetry:
                yield json.loads(data)
                continue
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError("Не удалось декодировать SSH-кадр")
            yield frame


def ssh_frames(settings, stop):
    onboard_ros = (settings["host"], settings["camera"]) == (SSH_DEFAULTS["host"], SSH_DEFAULTS["camera"])
    interrupted = 0
    while not stop.is_set():
        try:
            for frame in read_ssh_frames(settings, stop, onboard_ros):
                if isinstance(frame, np.ndarray):
                    interrupted = 0
                yield frame
            return
        except StreamInterrupted:
            interrupted += 1
            if not onboard_ros or interrupted >= 3:
                raise
            yield {"tags": [], "position": None, "localization": None}
            yield None
            if stop.wait(interrupted):
                return


@dataclass
class BoxTrack:
    observation: FloorBoxObservation
    weight: float

    @classmethod
    def initialize(cls, observation):
        return cls(observation, 1 / observation.uncertainty ** 2)

    def update(self, observation):
        weight = 1 / observation.uncertainty ** 2
        total = self.weight + weight
        center = tuple((self.weight * a + weight * b) / total
                       for a, b in zip(self.observation.center, observation.center))
        self.observation = FloorBoxObservation(center, min(self.observation.uncertainty, observation.uncertainty))
        self.weight = total


def match_boxes(observations, reference, minimum_radius):
    """Maximize one-to-one matches, preferring nearby candidates."""
    candidates = []
    for sighting in observations:
        nearby = []
        for index, known in enumerate(reference):
            gap = dist(sighting.center, known.center)
            radius = max(minimum_radius, sighting.uncertainty + known.uncertainty)
            if gap <= radius:
                nearby.append((gap, index))
        candidates.append([index for _, index in sorted(nearby)])

    owners = {}

    def assign(index, visited):
        for candidate in candidates[index]:
            if candidate in visited:
                continue
            visited.add(candidate)
            if candidate not in owners or assign(owners[candidate], visited):
                owners[candidate] = index
                return True
        return False

    for index in sorted(range(len(observations)), key=lambda index: len(candidates[index])):
        assign(index, set())
    return {index: candidate for candidate, index in owners.items()}


class BoxSurvey:
    def __init__(self):
        self.boxes = []

    def confirm(self, snapshots):
        first, second = [self.locate(shot) for shot in snapshots]
        confirmed = [
            FloorBoxObservation(
                tuple((a + b) / 2 for a, b in zip(first[i].center, second[j].center)),
                max(first[i].uncertainty, second[j].uncertainty),
            )
            for i, j in match_boxes(first, second, minimum_radius=0.25).items()
        ]
        matches = match_boxes(confirmed, [box.observation for box in self.boxes], minimum_radius=0.35)
        for index, observation in enumerate(confirmed):
            if index in matches:
                self.boxes[matches[index]].update(observation)
            else:
                self.boxes.append(BoxTrack.initialize(observation))
        return len(self.boxes)

    @staticmethod
    def locate(shot):
        jpeg = base64.b64decode(shot["jpeg"], validate=True)
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Кадр поиска не декодируется")
        return box_locations_on_floor(frame, shot)


class Flight:
    def __init__(self):
        self.lock = Lock()
        self.worker = self.input = None
        self.cancel = Event()
        self.status = {"stage": "idle", "message": "Полёт не запущен", "active": False}

    def start(self, inputs):
        figure = inputs.get("figure", "square")
        if figure not in (*FIGURES, "custom"):
            raise ValueError("Выберите фигуру")
        height = float(inputs.get("height", 0.7))
        if not 0.3 <= height <= 4.0:
            raise ValueError("Высота над стартом должна быть от 0,3 до 4 м")
        raw_count = inputs.get("expected_boxes")
        expected = "" if raw_count is None else str(raw_count).strip()
        if expected and not expected.isdecimal():
            raise ValueError("Введите целое число коробок от нуля или оставьте поле пустым")
        expected_boxes = int(expected) if expected else None
        after_sweep = expected_boxes is None and inputs.get("after_sweep") is True
        route = None
        if figure == "custom" and (expected_boxes is not None or after_sweep):
            route = build_route(figure, inputs.get("route"))
        with self.lock:
            if self.status["active"]:
                raise ValueError("Полёт уже запущен")
            self.cancel.clear()
            self.status.update(stage="connecting", message="Подключение к дрону", active=True,
                               boxes_found=0, expected_boxes=expected_boxes)
            self.worker = Thread(target=self._run, args=(figure, height, expected_boxes, route, after_sweep), daemon=True)
            self.worker.start()

    def _run(self, figure, height, expected_boxes, route, after_sweep):
        try:
            client = connect_ssh(SSH_DEFAULTS, self.cancel)
            if client is None:
                self._update("done", "Полёт отменён до взлёта")
                return
            with client:
                if self.cancel.is_set():
                    self._update("done", "Полёт отменён до взлёта")
                    return
                program = Path(__file__).with_name("single_drone_flight.py").read_text(encoding="utf-8")
                count = "all" if expected_boxes is None else str(expected_boxes)
                command = f"python3 -u -c {shlex.quote(program)} {figure} {height} {count}"
                if route is not None:
                    command += " --route " + shlex.quote(json.dumps(route))
                if after_sweep:
                    command += " --after-sweep"
                command = "bash -c " + shlex.quote(ROS_SETUP + " && exec " + command)
                stdin, stdout, stderr = client.exec_command(command, timeout=70)
                with self.lock:
                    self.input = stdin
                    if self.cancel.is_set():
                        self._send_land(stdin)
                survey = BoxSurvey()
                for line in stdout:
                    event = json.loads(line)
                    if "scan_id" in event:
                        self._reply_to_scan(event, survey, stdin)
                    else:
                        self._update(event["stage"], event["message"])
                with self.lock:
                    final_stage = self.status["stage"]
                if final_stage not in ("done", "error"):
                    channel = stderr.channel
                    detail = (channel.recv_stderr(2048).decode("utf-8", errors="replace").strip()
                              if channel.recv_stderr_ready() else "")
                    raise RuntimeError(detail.splitlines()[-1] if detail else "Канал полёта закрыт. Посадка не подтверждена.")
        except Exception as error:
            self._update("error", str(error))
        finally:
            with self.lock:
                self.input = None
                self.status["active"] = False

    def _update(self, stage, message):
        with self.lock:
            if not self.cancel.is_set() or stage in ("landing", "error", "done"):
                self.status.update(stage=stage, message=message)

    def _reply_to_scan(self, event, survey, stdin):
        if self.cancel.is_set():
            return
        reply = {"scan_id": event["scan_id"]}
        try:
            count = survey.confirm(event["snapshots"])
            reply["confirmed"] = count
        except (ValueError, TypeError, KeyError, cv2.error) as error:
            reply["error"] = f"Распознавание коробок остановлено: {error}"
        with self.lock:
            if not self.cancel.is_set():
                if "confirmed" in reply:
                    self.status["boxes_found"] = count
                stdin.write(json.dumps(reply) + "\n")
                stdin.flush()

    @staticmethod
    def _send_land(stdin):
        stdin.write("land\n")
        stdin.flush()

    def land(self):
        with self.lock:
            if not self.status["active"] or self.cancel.is_set():
                return
            self.cancel.set()
            if self.input is not None:
                try:
                    self._send_land(self.input)
                except OSError as error:
                    self.status.update(stage="error", message=f"Команда посадки не доставлена: {error}")
                    return
            self.status.update(stage="stopping", message="Запрошена посадка")


class Dashboard:
    def __init__(self):
        self.lock = Lock()
        self.worker = None
        self.stop_event = Event()
        self.status = {"stage": "idle", "message": "Готово к запуску", "source": None,
                       "tags": [], "boxes": [], "position": None, "localization": None, "frame": 0}
        self.jpg = None
        self.flight = Flight()

    def start(self, inputs):
        mode = inputs.get("source")
        if mode not in ("demo", "local", "ssh"):
            raise ValueError("Выберите источник видео")
        camera = int(inputs.get("camera", SSH_DEFAULTS["camera"] if mode == "ssh" else 0))
        if not 0 <= camera <= 64:
            raise ValueError("Индекс камеры должен быть от 0 до 64")
        settings = {"camera": camera}
        if mode == "ssh":
            settings.update(host=str(inputs.get("host") or SSH_DEFAULTS["host"]).strip(),
                            username=str(inputs.get("username") or SSH_DEFAULTS["username"]).strip(),
                            password=str(inputs.get("password", "")),
                            port=int(inputs.get("port") or SSH_DEFAULTS["port"]))
            if not settings["host"] or not settings["username"] or not 1 <= settings["port"] <= 65535:
                raise ValueError("Укажите SSH-хост, пользователя и правильный порт")
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("Остановите текущий видеопоток перед запуском")
            self.stop_event.clear()
            self.jpg = None
            self.status.update(stage="connecting", message="Подключение к источнику", source=mode,
                               tags=[], boxes=[], position=None, localization=None, resolution=None)
            self.worker = Thread(target=self._run, args=(mode, settings), daemon=True)
            self.worker.start()

    def stop(self):
        with self.lock:
            if self.worker and self.worker.is_alive():
                self.stop_event.set()
                self.status.update(stage="stopping", message="Остановка видео", position=None)

    def _run(self, mode, settings):
        if mode == "demo":
            frames = demo_frames(self.stop_event)
        elif mode == "local":
            frames = local_frames(settings["camera"], self.stop_event)
        else:
            frames = ssh_frames(settings, self.stop_event)
        try:
            for frame in frames:
                if self.stop_event.is_set():
                    break
                if isinstance(frame, dict):
                    with self.lock:
                        if not self.stop_event.is_set():
                            self.status.update(tags=frame["tags"], position=frame["position"],
                                               localization=frame["localization"])
                    continue
                if frame is None:
                    with self.lock:
                        if not self.stop_event.is_set():
                            self.status.update(stage="connecting", message="Ожидаю новые кадры с дрона",
                                               boxes=[], resolution=None)
                            self.jpg = None
                    continue
                h, w = frame.shape[:2]
                annotated = frame.copy()
                boxes = find_blue_boxes(frame)
                draw_blue_boxes(annotated, boxes)
                encoded, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 83])
                if encoded:
                    with self.lock:
                        if self.stop_event.is_set():
                            break
                        self.jpg = jpg.tobytes()
                        self.status.update(stage="running", message="Детекция активна",
                                           boxes=[[round(x), round(y)] for x, y in (box.center for box in boxes)],
                                           resolution=[w, h], frame=self.status["frame"] + 1)
        except Exception as error:
            with self.lock:
                self.status.update(stage="error", message=str(error), tags=[], boxes=[], position=None,
                                   localization=None, resolution=None)
                self.jpg = None
        finally:
            frames.close()
            with self.lock:
                if self.status["stage"] != "error" or self.stop_event.is_set():
                    self.status.update(stage="idle", message="Поток остановлен", tags=[], boxes=[], position=None,
                                       localization=None, resolution=None)
                    self.jpg = None


def serve(port, app, *, enable_flight=False):
    class Handler(BaseHTTPRequestHandler):
        def send_body(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, status=200):
            self.send_body(json.dumps(data, ensure_ascii=False).encode(), "application/json", status)

        def local_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self.local_host():
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path == "/":
                self.send_body(Path(__file__).with_name("camera_dashboard.html").read_bytes(),
                               "text/html; charset=utf-8")
            elif path == "/defaults":
                self.send_json({**SSH_DEFAULTS, "password_saved": bool(saved_password(SSH_DEFAULTS)),
                                "flight_enabled": enable_flight,
                                "figures": {name: build_route(name) for name in FIGURES}})
            elif path == "/state":
                with app.lock:
                    state = app.status.copy()
                with app.flight.lock:
                    state["flight"] = app.flight.status.copy()
                self.send_json(state)
            elif path == "/frame.jpg":
                with app.lock:
                    jpg = app.jpg
                if jpg:
                    self.send_body(jpg, "image/jpeg")
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            origin = self.headers.get("Origin")
            allowed = {f"http://{name}:{self.server.server_port}" for name in ("127.0.0.1", "localhost")}
            if not self.local_host() or origin not in allowed:
                self.send_json({"error": "Откройте интерфейс по локальному адресу"}, 403)
                return
            if self.path.startswith("/flight/") and not enable_flight:
                self.send_json({"error": "Управление полётом выключено."}, 403)
                return
            try:
                if self.path == "/stop":
                    app.stop()
                elif self.path == "/flight/land":
                    app.flight.land()
                elif self.path in ("/start", "/flight/start"):
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8192:
                        raise ValueError("Некорректные данные подключения")
                    inputs = json.loads(self.rfile.read(size))
                    if not isinstance(inputs, dict):
                        raise ValueError("Некорректные данные подключения")
                    if self.path == "/flight/start":
                        app.flight.start(inputs)
                    else:
                        app.start(inputs)
                else:
                    self.send_error(404)
                    return
                self.send_json({"ok": True})
            except (TypeError, ValueError) as error:
                self.send_json({"error": str(error)}, 400)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--enable-flight", action="store_true", help="Enable the separate lab flight controls")
    parser.add_argument("--save-ssh-password", action="store_true", help="Save the default drone password")
    args = parser.parse_args()
    if args.save_ssh_password:
        import keyring

        password = getpass(f"SSH password for {credential_account(SSH_DEFAULTS)}: ")
        if not password:
            parser.error("Password must not be empty")
        keyring.set_password(CREDENTIAL_SERVICE, credential_account(SSH_DEFAULTS), password)
        print("SSH password saved.")
        raise SystemExit(0)
    app = Dashboard()
    with serve(args.port, app, enable_flight=args.enable_flight) as server:
        print(f"Монитор камеры: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            app.stop()
            app.flight.land()
