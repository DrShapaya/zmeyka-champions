"""Plan a closed figure and execute it through the onboard Сверх services."""

import argparse
import base64
import io
import json
import math
import signal
import subprocess
import sys
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace


FIGURES = {
    "square": ("Квадрат", (5, 6, 10, 9, 5)),
    "rectangle": ("Прямоугольник", (4, 7, 11, 8, 4)),
    "trapezoid": ("Трапеция", (4, 7, 10, 9, 4)),
    "diamond": ("Ромб", (1, 6, 9, 4, 1)),
}
GRID_SIZE = 4
GRID_MARKERS = range(GRID_SIZE * GRID_SIZE)
FRAME = "aruco_map"
TAKEOFF_FRAME = "map"
TRANSIT_FRAMES = 2


def field_bounds(markers):
    if not all(marker in markers for marker in GRID_MARKERS):
        raise ValueError("Для маршрута нужны метки 0–15 активной карты")
    if any(not all(map(math.isfinite, markers[marker])) for marker in GRID_MARKERS):
        raise ValueError("Активная карта содержит некорректные координаты меток")
    corners = [markers[marker] for marker in (0, 3, 12, 15)]
    xs, ys = zip(*corners)
    xlo, xhi, ylo, yhi = min(xs), max(xs), min(ys), max(ys)
    if len(set(corners)) != 4 or set(corners) != {(x, y) for x in (xlo, xhi) for y in (ylo, yhi)}:
        raise ValueError("Углы активной карты не образуют прямоугольник вдоль её осей")
    return xlo, xhi, ylo, yhi


def choose_entry_marker(markers, bounds, hover, visible, sizes):
    """Allow a fresh edge marker to account for pose error just beyond the field."""
    xlo, xhi, ylo, yhi = bounds
    distances = {marker: math.dist(hover[:2], markers[marker]) for marker in GRID_MARKERS}
    if xlo <= hover[0] <= xhi and ylo <= hover[1] <= yhi:
        return min(distances, key=distances.get)

    permitted = []
    for marker in visible:
        if marker not in distances:
            continue
        row, col = divmod(marker, GRID_SIZE)
        if not ({row, col} & {0, GRID_SIZE - 1}):
            continue
        size = sizes.get(marker, 0)
        if not math.isfinite(size) or size <= 0:
            continue
        spacing = min(math.dist(markers[marker], markers[other]) for other in GRID_MARKERS if other != marker)
        tolerance = min(spacing / 2, size / math.sqrt(2) + 0.15)
        if distances[marker] <= tolerance:
            permitted.append(marker)
    return min(permitted, key=distances.get, default=None)


def marker_steps(start, target):
    """Walk to the target using only horizontal, vertical or diagonal neighbors."""
    row, col = divmod(start, GRID_SIZE)
    dest_row, dest_col = divmod(target, GRID_SIZE)
    while (row, col) != (dest_row, dest_col):
        row += (dest_row > row) - (dest_row < row)
        col += (dest_col > col) - (dest_col < col)
        yield row * GRID_SIZE + col


def build_route(figure, custom_route=None):
    corners = custom_route if figure == "custom" else FIGURES[figure][1]
    if not isinstance(corners, (list, tuple)) or any(
        type(marker) is not int or marker not in GRID_MARKERS for marker in corners
    ):
        raise ValueError("Маршрут должен состоять из меток 0–15")
    if len(corners) < 4 or corners[0] != corners[-1] or len(set(corners)) < 3:
        raise ValueError("Замкните фигуру через три или больше меток")
    route = [corners[0]]
    for start, target in zip(corners, corners[1:]):
        dr = abs(start // GRID_SIZE - target // GRID_SIZE)
        dc = abs(start % GRID_SIZE - target % GRID_SIZE)
        if start == target or (dr and dc and dr != dc):
            raise ValueError(f"Метки {start} и {target} должны лежать на одной прямой или диагонали сетки")
        route.extend(marker_steps(start, target))
    return route


def build_sweep(start):
    row, col = divmod(start, GRID_SIZE)
    rows = list(range(GRID_SIZE))
    cols = list(range(GRID_SIZE))
    if row >= GRID_SIZE / 2:
        rows.reverse()
    if col >= GRID_SIZE / 2:
        cols.reverse()
    return [r * GRID_SIZE + c for i, r in enumerate(rows)
            for c in (cols if i % 2 == 0 else cols[::-1])]


def diagonals():
    """Cross the center of each cell bordered by four markers."""
    for offset in range(2 - GRID_SIZE, GRID_SIZE - 1):
        line = [row * GRID_SIZE + row + offset for row in range(GRID_SIZE)
                if 0 <= row + offset < GRID_SIZE]
        yield line


class LandRequested(Exception):
    pass


class ControlTakenOver(RuntimeError):
    pass


class ServiceTimeout(RuntimeError):
    pass


def fly(figure, height, api, cancelled, report, *,
        expected_boxes=0, confirm_boxes=None, custom_route=None, after_sweep=False):
    """Orchestrate the real service calls through the provided adapter."""
    attempted_arm = False
    in_offboard = False
    took_over = False
    error = None
    stopping = False
    full_sweep = expected_boxes is None
    run_figure = not full_sweep or after_sweep
    found = 0

    def check_cancel():
        if cancelled.is_set():
            raise LandRequested

    def check_offboard(state):
        if in_offboard and (not state.armed or state.mode != "OFFBOARD"):
            raise ControlTakenOver(f"Автопилот вышел из OFFBOARD, режим {state.mode}")

    def goto(target, *, frame=FRAME, first=False, scan_from=None):
        nonlocal in_offboard, attempted_arm
        check_cancel()
        samples = []
        if scan_from is not None:
            leg_length = math.dist(scan_from, target[:2])
        if first:
            attempted_arm = True
        else:
            check_offboard(api.flight_status())
        if first:
            api.navigate((0.0, 0.0, height), 0.0, frame="body", auto_arm=True)
        else:
            api.navigate(target, yaw, frame=frame, auto_arm=False)
        deadline = monotonic() + 20
        arrived = 0
        while monotonic() < deadline:
            check_cancel()
            state = api.telemetry(frame)
            check_offboard(state)
            if state.armed and state.mode == "OFFBOARD":
                in_offboard = True
            x, y, z = api.xyz(state, frame)
            if scan_from is not None and leg_length > 0 and len(samples) < TRANSIT_FRAMES:
                # Sample the middle of the leg while position and frame callbacks are serviced.
                distance_left = math.hypot(x - target[0], y - target[1])
                if 0.20 * leg_length <= distance_left <= 0.55 * leg_length:
                    sample = api.capture_box_frame(samples[-1][0] if samples else None)
                    if sample is not None:
                        samples.append(sample)
            if in_offboard and math.hypot(x - target[0], y - target[1]) <= 0.10 and abs(z - target[2]) <= 0.12:
                arrived += 1
                if arrived >= 3:
                    return samples
            else:
                arrived = 0
            cancelled.wait(0.16)
        raise RuntimeError("Дрон не достиг заданной точки за 20 секунд")

    try:
        route = build_route(figure, custom_route) if run_figure else []
        figure_name = "Своя фигура" if figure == "custom" else FIGURES[figure][0]
        report("preparing", "Читаю карту и локальную позицию PX4")
        markers = api.markers()
        bounds = field_bounds(markers)
        api.wait_for_local_position(cancelled)
        state = api.telemetry(TAKEOFF_FRAME)
        if state.armed:
            raise RuntimeError("Моторы уже включены")
        launch = api.xyz(state, TAKEOFF_FRAME)
        yaw = state.yaw
        report("takeoff", "Вертикальный взлёт в body с проверкой позиции PX4")
        goto((launch[0], launch[1], launch[2] + height), frame=TAKEOFF_FRAME, first=True)
        report("localizing", "Зависаю и жду привязку к карте ArUco")
        api.wait_for_localization(cancelled, check_offboard)
        entry_deadline = monotonic() + 2.5
        marker_id = None
        while marker_id is None:
            check_cancel()
            state = api.telemetry()
            check_offboard(state)
            hover = api.xyz(state)
            visible = api.visible_markers()
            marker_id = choose_entry_marker(markers, bounds, hover, visible, api.marker_sizes)
            if marker_id is None and monotonic() >= entry_deadline:
                raise RuntimeError(f"Позиция после взлёта вне карты: X {hover[0]:.2f}, Y {hover[1]:.2f}. "
                                   f"Видимые метки: {', '.join(map(str, sorted(visible))) or 'нет'}")
            if marker_id is None:
                cancelled.wait(0.15)
        yaw = state.yaw
        report("approach", f"Подход к центру метки {marker_id}")
        goto((*markers[marker_id], hover[2]))

        def go_to_marker(target, stage, message):
            nonlocal marker_id
            for next_marker in marker_steps(marker_id, target):
                report(stage, f"{message} · метка {next_marker}")
                goto((*markers[next_marker], hover[2]))
                marker_id = next_marker

        if full_sweep or expected_boxes:
            api.prepare_box_search(hover[2], cancelled)
            survey = build_sweep(marker_id)
            scan_id = 0
            checked_markers = 0
            checked_diagonals = 0

            def needs_search():
                return full_sweep or found < expected_boxes

            def confirm(snapshots):
                nonlocal found, scan_id
                scan_id += 1
                found = confirm_boxes(scan_id, snapshots)
                check_offboard(api.telemetry())

            def scan_to(target, message):
                nonlocal marker_id
                scanned = 0
                for next_marker in marker_steps(marker_id, target):
                    if not needs_search():
                        break
                    report("search", f"{message} · между метками {marker_id} и {next_marker}")
                    samples = goto((*markers[next_marker], hover[2]), scan_from=markers[marker_id])
                    marker_id = next_marker
                    if len(samples) == TRANSIT_FRAMES:
                        confirm([api.encode_box_frame(sample, bounds) for sample in samples])
                        scanned += 1
                return scanned

            for index, target_marker in enumerate(survey, 1):
                if not needs_search():
                    break
                message = f"Облёт · точка {index}/{len(survey)}"
                scan_to(target_marker, message)
                if not needs_search():
                    break
                report("search", f"{message} · метка {target_marker}")
                confirm(api.box_scan(bounds, cancelled))
                checked_markers += 1

            for line in diagonals():
                if not needs_search():
                    break
                if math.dist(markers[marker_id], markers[line[-1]]) < math.dist(markers[marker_id], markers[line[0]]):
                    line.reverse()
                message = "Дополнительный облёт по диагоналям"
                scan_to(line[0], message)
                for target_marker in line[1:]:
                    if not needs_search():
                        break
                    checked_diagonals += scan_to(target_marker, message)

            coverage = f"метки {checked_markers}/{len(survey)} · диагональные участки {checked_diagonals}/9"
            if not full_sweep:
                if found < expected_boxes:
                    raise RuntimeError(f"Поиск завершён · {coverage} · уникальные коробки {found}/{expected_boxes}")
                report("found", f"Подтверждены коробки {found}/{expected_boxes}")
            if full_sweep:
                report("found", f"Полный облёт завершён · {coverage} · уникальные коробки {found}")
        if run_figure:
            go_to_marker(route[0], "approach", "Подход к началу фигуры")
            for index, target_marker in enumerate(route[1:], 2):
                go_to_marker(target_marker, "figure", f"{figure_name} · точка {index}/{len(route)}")
    except LandRequested:
        stopping = True
    except ControlTakenOver as problem:
        took_over = True
        error = str(problem)
    except Exception as problem:
        error = str(problem)
    finally:
        if attempted_arm and not took_over:
            report("landing", "Посадка")
            try:
                api.land()
            except Exception as problem:
                error = f"{error + '. ' if error else ''}Посадка не подтверждена: {problem}"
        if error:
            if not attempted_arm:
                error = f"{error} · взлёт не запускался"
            report("error", error)
        elif stopping:
            report("done", "Посадка завершена" if attempted_arm else "Полёт отменён до взлёта")
        elif not run_figure:
            report("done", f"Полный облёт завершён, посадка подтверждена · {coverage} · уникальные коробки {found}")
        else:
            report("done", "Фигура выполнена, посадка подтверждена")


class OnboardServices:
    def __init__(self, ros, node):
        from aruco_det_loc.msg import MarkerArray
        from offboard_interfaces.srv import Navigate
        from px4_msgs.msg import VehicleLocalPosition, VehicleStatus
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rclpy.time import Time
        from std_srvs.srv import Trigger
        from tf2_ros import Buffer, TransformException, TransformListener

        self.ros, self.node = ros, node
        self.executor = SingleThreadedExecutor(context=node.context)
        self.executor.add_node(node)
        self.Time = Time
        self.transforms = Buffer()
        self.transform_listener = TransformListener(self.transforms, self.node)
        self.Navigate, self.Trigger = Navigate, Trigger
        self.VehicleStatus = VehicleStatus
        self.TransformException = TransformException
        self.navigate_client = node.create_client(Navigate, "/navigate")
        self.land_client = node.create_client(Trigger, "/land")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.floor = {}
        self.marker_sizes = {}
        self.detected_markers = set()
        self.markers_received = 0.0
        self.floor_z = None
        self.latest_image = self.calibration = None
        self.image_received = 0.0
        self.map_subscription = node.create_subscription(MarkerArray, "/aruco/map/markers", self.receive_map, qos)
        self.local_position = self.status = None
        self.local_received = self.status_received = 0.0
        px4_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.marker_subscription = node.create_subscription(
            MarkerArray, "/aruco/det/markers", self.receive_markers, px4_qos,
        )
        self.local_subscription = node.create_subscription(
            VehicleLocalPosition, "/fmu/out/vehicle_local_position", self.receive_local_position, px4_qos,
        )
        self.status_subscription = node.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status", self.receive_status, px4_qos,
        )

    def receive_local_position(self, message):
        self.local_position, self.local_received = message, monotonic()

    def receive_markers(self, message):
        self.detected_markers = {marker.id for marker in message.markers}
        self.markers_received = monotonic()

    def visible_markers(self):
        return self.detected_markers if monotonic() - self.markers_received <= 1.0 else set()

    def receive_status(self, message):
        self.status, self.status_received = message, monotonic()

    def enable_camera(self):
        from sensor_msgs.msg import CameraInfo, Image
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.image_subscription = self.node.create_subscription(Image, "/camera_1/image_raw", self.receive_image, qos)
        self.info_subscription = self.node.create_subscription(
            CameraInfo, "/camera_1/camera_info", self.receive_calibration, qos,
        )

    def receive_image(self, image):
        self.latest_image = image
        self.image_received = monotonic()

    def receive_calibration(self, calibration):
        self.calibration = calibration

    def receive_map(self, msg):
        self.floor = {m.id: (m.pose.position.x, m.pose.position.y) for m in msg.markers}
        self.marker_sizes = {m.id: float(m.size) for m in msg.markers}
        heights = [m.pose.position.z for m in msg.markers if m.id in (0, 3, 12, 15)]
        if len(heights) == 4 and max(heights) - min(heights) < 0.05:
            self.floor_z = sum(heights) / 4
        else:
            self.floor_z = None

    def wait_camera(self, ready, cancelled):
        deadline = monotonic() + 4
        while not ready() and monotonic() < deadline:
            if cancelled.is_set():
                raise LandRequested
            self.executor.spin_once(timeout_sec=0.1)
        if not ready():
            raise RuntimeError("ROS не передал данные нижней камеры")

    def prepare_box_search(self, z, cancelled):
        self.wait_camera(lambda: self.calibration is not None, cancelled)
        k = self.calibration.k
        if (self.floor_z is None or k[0] <= 0 or k[4] <= 0 or self.calibration.width < 1
                or self.calibration.height < 1 or z <= self.floor_z):
            raise RuntimeError("Карта пола или калибровка камеры недоступна")
        if not all(map(math.isfinite, k)) or not (0 < k[2] < self.calibration.width
                                                 and 0 < k[5] < self.calibration.height):
            raise RuntimeError("Калибровка не задаёт видимую область камеры")

    def capture_box_frame(self, previous_stamp):
        image = self.latest_image
        if image is None or monotonic() - self.image_received > 0.35:
            return None
        stamp = self.Time.from_msg(image.header.stamp)
        if stamp.nanoseconds == 0 or stamp.nanoseconds == previous_stamp:
            return None
        try:
            stamped = self.transforms.lookup_transform(FRAME, image.header.frame_id, stamp)
        except self.TransformException:
            try:
                stamped = self.transforms.lookup_transform(FRAME, image.header.frame_id, self.Time())
            except self.TransformException:
                return None
            pose_stamp = self.Time.from_msg(stamped.header.stamp)
            if abs(pose_stamp.nanoseconds - stamp.nanoseconds) > 200_000_000:
                return None
        return stamp.nanoseconds, image, stamped.transform

    def box_scan(self, bounds, cancelled):
        snapshots = []
        for _ in range(2):
            self.latest_image = None
            self.wait_camera(lambda: self.latest_image is not None, cancelled)
            image = self.latest_image
            try:
                pose = self.transforms.lookup_transform(FRAME, image.header.frame_id, self.Time()).transform
            except self.TransformException as problem:
                raise RuntimeError("ROS не передал позу камеры относительно карты") from problem
            snapshots.append(self.encode_box_frame((None, image, pose), bounds))
        return snapshots

    def encode_box_frame(self, sample, bounds):
        _, image, pose = sample
        if (image.width, image.height) != (self.calibration.width, self.calibration.height):
            raise RuntimeError("Разрешение кадров не совпадает с калибровкой камеры")
        raw_format = {"bgr8": ("bgr24", 3), "rgb8": ("rgb24", 3)}.get(image.encoding)
        if raw_format is None:
            raise RuntimeError(f"Неподдерживаемый формат камеры: {image.encoding}")
        pixel_format, channels = raw_format
        row_bytes = image.width * channels
        raw = memoryview(image.data)
        if image.step != row_bytes:
            raw = b"".join(raw[start:start + row_bytes]
                           for start in range(0, image.step * image.height, image.step))
        encoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
             "-pixel_format", pixel_format, "-video_size", f"{image.width}x{image.height}",
             "-i", "pipe:0", "-frames:v", "1", "-threads", "1", "-c:v", "mjpeg",
             "-q:v", "5", "-f", "image2pipe", "pipe:1"],
            input=bytes(raw), capture_output=True, timeout=4,
        )
        if encoded.returncode or not encoded.stdout:
            raise RuntimeError("Борт не смог закодировать кадр поиска")
        return {
            "jpeg": base64.b64encode(encoded.stdout).decode("ascii"),
            "camera_matrix": list(self.calibration.k), "distortion": list(self.calibration.d),
            "distortion_model": self.calibration.distortion_model, "floor_z": self.floor_z,
            "origin": [pose.translation.x, pose.translation.y, pose.translation.z],
            "rotation": [pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w],
            "bounds": bounds,
        }

    def markers(self):
        deadline = monotonic() + 5
        while not self.floor and monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.2)
        return self.floor

    def local_position_valid(self):
        position = self.local_position
        return (position is not None and monotonic() - self.local_received <= 1.5
                and position.xy_valid and position.z_valid)

    def transform(self, frame):
        try:
            stamped = self.transforms.lookup_transform(frame, "body", self.Time())
        except self.TransformException:
            return None
        stamp = stamped.header.stamp
        native_time = stamp.sec * 1_000_000_000 + stamp.nanosec
        if self.node.get_clock().now().nanoseconds - native_time > 1_500_000_000:
            return None
        return stamped.transform

    def wait_for_local_position(self, cancelled):
        deadline = monotonic() + 5
        while monotonic() < deadline and not cancelled.is_set():
            if self.local_position_valid() and self.transform(TAKEOFF_FRAME) is not None and self.status is not None:
                return
            self.executor.spin_once(timeout_sec=0.15)
        if cancelled.is_set():
            raise LandRequested
        raise RuntimeError("PX4 не выдал валидную локальную позицию для вертикального взлёта")

    def wait_for_localization(self, cancelled, check_offboard):
        deadline = monotonic() + 12
        while monotonic() < deadline and not cancelled.is_set():
            check_offboard(self.flight_status())
            if self.transform(FRAME) is not None:
                return
            self.executor.spin_once(timeout_sec=0.2)
        if cancelled.is_set():
            raise LandRequested
        raise RuntimeError("После взлёта ArUco не привязалась к карте за 12 секунд")

    def call(self, client, request, name, *, timeout=4):
        if not client.wait_for_service(timeout_sec=2):
            raise ServiceTimeout(f"Недоступен сервис {name}")
        future = client.call_async(request)
        self.executor.spin_until_future_complete(future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise ServiceTimeout(f"Сервис {name} не ответил")
        return future.result()

    def flight_status(self):
        if self.status is None or monotonic() - self.status_received > 2.5:
            raise RuntimeError("Нет свежего состояния автопилота PX4")
        native = self.status
        return SimpleNamespace(
            armed=native.arming_state == self.VehicleStatus.ARMING_STATE_ARMED,
            mode=("OFFBOARD" if native.nav_state == self.VehicleStatus.NAVIGATION_STATE_OFFBOARD
                  else str(native.nav_state)),
        )

    def telemetry(self, frame=FRAME):
        deadline = monotonic() + 0.6
        pose = None
        while monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.05)
            pose = self.transform(frame)
            if pose is not None and self.local_position_valid():
                break
        if pose is None or not self.local_position_valid():
            raise RuntimeError(f"Нет свежей бортовой позиции в {frame}")
        state = self.flight_status()
        state.frame_id = frame
        state.x, state.y, state.z = pose.translation.x, pose.translation.y, pose.translation.z
        q = pose.rotation
        state.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return state

    @staticmethod
    def xyz(state, frame=FRAME):
        xyz = state.x, state.y, state.z
        if state.frame_id != frame or not all(map(math.isfinite, xyz)):
            raise RuntimeError(f"Борт не вернул валидную позицию в {frame}")
        return xyz

    def navigate(self, point, yaw, *, frame, auto_arm):
        x, y, z = point
        request = self.Navigate.Request(x=x, y=y, z=z, yaw=yaw, speed=0.3, frame_id=frame, auto_arm=auto_arm)
        result = self.call(self.navigate_client, request, "/navigate")
        if not result.success:
            raise RuntimeError(result.message or "Автопилот отклонил точку маршрута")

    def land(self):
        result = self.call(self.land_client, self.Trigger.Request(), "/land")
        if not result.success and self.flight_status().armed:
            raise RuntimeError(result.message or "Автопилот отклонил посадку")
        deadline = monotonic() + 45
        while monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.3)
            if not self.flight_status().armed:
                return
        raise RuntimeError("Тайм-аут ожидания разоружения")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", choices=(*FIGURES, "custom"))
    parser.add_argument("height", type=float)
    parser.add_argument("expected_boxes", help="Number of boxes or all for a full survey")
    parser.add_argument("--route", type=json.loads)
    parser.add_argument("--after-sweep", action="store_true")
    args = parser.parse_args()
    if not 0.3 <= args.height <= 4.0:
        parser.error("Высота над стартом должна быть от 0,3 до 4 м")
    if args.expected_boxes != "all" and not args.expected_boxes.isdecimal():
        parser.error("Число коробок должно быть неотрицательным")
    expected_boxes = None if args.expected_boxes == "all" else int(args.expected_boxes)
    cancelled = Event()
    closed = Event()
    decisions = Queue()
    def request_land(*_):
        cancelled.set()

    def read_commands():
        with io.FileIO(sys.stdin.fileno(), "rb", closefd=False) as commands:
            for line in commands:
                if line.strip() == b"land":
                    cancelled.set()
                    return
                try:
                    decisions.put(json.loads(line))
                except ValueError:
                    continue
        closed.set()
        cancelled.set()

    def send(event):
        if closed.is_set():
            return
        try:
            print(json.dumps(event), flush=True)
        except (BrokenPipeError, OSError):
            closed.set()
            cancelled.set()

    def report(stage, message):
        send({"stage": stage, "message": message})

    def confirm_boxes(scan_id, snapshots):
        send({"scan_id": scan_id, "snapshots": snapshots})
        deadline = monotonic() + 7
        while monotonic() < deadline:
            if cancelled.is_set():
                raise LandRequested
            try:
                result = decisions.get(timeout=0.15)
            except Empty:
                continue
            if result.get("scan_id") == scan_id:
                if "error" in result:
                    raise RuntimeError(result["error"])
                return int(result["confirmed"])
        raise RuntimeError("Веб-панель не ответила на запрос распознавания")

    import fcntl
    import rclpy

    with open("/tmp/sverk_dashboard_figure.lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            report("error", "На дроне уже выполняется полёт с веб-панели")
            return
        rclpy.init(args=[])
        node = rclpy.create_node("dashboard_figure_flight")
        previous_hup = signal.signal(signal.SIGHUP, request_land)
        previous_term = signal.signal(signal.SIGTERM, request_land)
        Thread(target=read_commands, daemon=True).start()
        try:
            api = OnboardServices(rclpy, node)
            if expected_boxes is None or expected_boxes > 0:
                api.enable_camera()
            fly(args.figure, args.height, api, cancelled, report,
                expected_boxes=expected_boxes, confirm_boxes=confirm_boxes,
                custom_route=args.route, after_sweep=args.after_sweep)
        finally:
            if "api" in locals():
                api.executor.shutdown()
            signal.signal(signal.SIGHUP, previous_hup)
            signal.signal(signal.SIGTERM, previous_term)
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
