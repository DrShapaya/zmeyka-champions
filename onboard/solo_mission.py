"""Single-leader checkpoint for the indoor SVERK field."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import signal
import time
import uuid

from ground_vision import FIGURES, build_detector, color_sample


def adjacent(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


def validate(raw):
    def number(name, lo, hi):
        value = raw[name]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"{name}: ожидается число от {lo} до {hi}")
        return value

    def pair(values, integer=False):
        if not isinstance(values, list) or len(values) != 2 or any(
            type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value) for value in values
        ):
            raise ValueError(f"Некорректная пара координат: {values}")
        return tuple(values)

    origin = pair(raw["origin"])
    size = pair(raw["size"], integer=True)
    frame_width, frame_height = pair(raw["frameSize"], integer=True)
    if not all(2 <= n <= 20 for n in size):
        raise ValueError("Размер сетки должен быть от 2 до 20 узлов по каждой оси")
    if not 64 <= frame_width <= 1920 or not 64 <= frame_height <= 1080:
        raise ValueError("Некорректный размер кадра")

    def route(nodes):
        points = [pair(node, integer=True) for node in nodes]
        if not points or any(not (0 <= x < size[0] and 0 <= y < size[1]) for x, y in points):
            raise ValueError("Маршрут пуст или выходит за сетку")
        if any(not adjacent(a, b) for a, b in zip(points, points[1:])):
            raise ValueError("Маршрут должен проходить только через соседние узлы")
        return points

    marker_figures = FIGURES
    expected_marker = raw.get("expectedStartMarker")
    if expected_marker is not None:
        if type(expected_marker) is not int or expected_marker not in marker_figures:
            raise ValueError("Ожидается стартовая угловая метка 0, 3, 12 или 15")
    navigation_frame = raw.get("navigationFrame", "map")
    if navigation_frame not in ("map", "aruco_map"):
        raise ValueError("Система координат должна быть map или aruco_map")
    acquire_after_takeoff = raw.get("acquireAfterTakeoff", expected_marker is not None)
    if type(acquire_after_takeoff) is not bool:
        raise ValueError("acquireAfterTakeoff должен быть логическим значением")
    start_markers = {int(key): pair(value, integer=True) for key, value in raw.get("startMarkers", {}).items()}
    plans = []
    for spec in raw["starts"]:
        search = route(spec["search"])
        if len(search) < 2:
            raise ValueError("Нужен хотя бы один поисковый перелёт")
        complete_loop = spec.get("completeLoop", False)
        if type(complete_loop) is not bool or complete_loop and (
            len(search) < 4 or search[0] != search[-1] or len(set(search[:-1])) != len(search) - 1
        ):
            raise ValueError("Один круг должен замыкаться в стартовом узле без повторного обхода точек")
        figures = {}
        for marker, nodes in spec.get("figures", {}).items():
            path = route(nodes)
            if int(marker) not in marker_figures or len(path) < 4 or path[0] != search[0] or path[-1] != search[0]:
                raise ValueError("Фигура должна замыкаться в стартовом узле")
            figures[int(marker)] = path
        plans.append({"search": search, "figures": figures, "completeLoop": complete_loop})
    if not plans or len({plan["search"][0] for plan in plans}) != len(plans):
        raise ValueError("Нужны уникальные стартовые точки")
    if acquire_after_takeoff and expected_marker is not None and not start_markers and len(plans) == 1:
        start_markers[expected_marker] = plans[0]["search"][0]
    if acquire_after_takeoff and (not start_markers
        or (expected_marker is not None and set(start_markers) != {expected_marker})
        or set(start_markers.values()) != {plan["search"][0] for plan in plans}
        or len(set(start_markers.values())) != len(start_markers)
        or any(marker < 0 for marker in start_markers)):
        raise ValueError("Для чтения после взлёта нужны соответствия меток всем стартовым узлам")
    square_boxes = raw.get("squareBoxes", False)
    if type(square_boxes) is not bool:
        raise ValueError("squareBoxes должен быть логическим значением")
    samples = [] if square_boxes else [color_sample(value) for value in raw["colors"]]
    if not square_boxes and (len(samples) != 2 or samples[0][0] == samples[1][0]):
        raise ValueError("Нужны два цветовых образца с разными именами")
    hold_yaw = raw.get("holdYaw", False)
    if type(hold_yaw) is not bool:
        raise ValueError("holdYaw должен быть логическим значением")
    grid_step = number("step", 0.2, 2.0)
    speed = number("speed", 0.15, 0.8)
    seconds = number("seconds", 30, 180)
    move_timeout = max(4.0, math.sqrt(2) * grid_step / speed + 3.0)
    for plan in plans:
        if plan["completeLoop"] and seconds < len(plan["search"]) * (move_timeout + 2.2) + 25.0:
            raise ValueError("Бюджет времени не позволяет пройти полный круг и сесть")
    drone_id = raw["droneId"]
    if not isinstance(drone_id, str) or not drone_id:
        raise ValueError("Нужен идентификатор аппарата для SDK")
    projection = raw.get("pixelToGround")
    if projection is not None and (
        not isinstance(projection, list) or len(projection) != 3 or
        any(not isinstance(row, list) or len(row) != 3 or any(
            type(term) not in (int, float) or not math.isfinite(term) for term in row
        ) for row in projection)
    ):
        raise ValueError("pixelToGround должна быть матрицей 3×3")
    return {
        "origin": origin, "size": size, "plans": plans, "step": grid_step,
        "imageShape": (frame_height, frame_width, 3),
        "height": number("height", 0.3, 2.0),
        "speed": speed,
        "yaw": number("yaw", -math.pi, math.pi),
        "seconds": seconds,
        "droneId": drone_id, "dictionary": raw["dictionary"], "samples": samples,
        "pixelToGround": projection,
        "navigationFrame": navigation_frame, "expectedStartMarker": expected_marker,
        "markerFigures": marker_figures,
        "squareBoxes": square_boxes, "holdYaw": hold_yaw,
        "acquireAfterTakeoff": acquire_after_takeoff, "startMarkers": start_markers,
    }


def world(config, point):
    return tuple(origin + index * config["step"] for origin, index in zip(config["origin"], point))


def mission_detector(config):
    if not config["squareBoxes"]:
        return build_detector(config["dictionary"], config["samples"])
    import cv2
    from vision.box_detector import BoxDetector, detect_all_aruco_markers

    dictionary = config["dictionary"]
    if not isinstance(dictionary, str) or not dictionary.startswith("DICT_") or not isinstance(getattr(cv2.aruco, dictionary, None), int):
        raise ValueError(f"Неизвестный словарь ArUco: {dictionary}")
    detector = BoxDetector()

    def detect(image):
        markers = detect_all_aruco_markers(image, [dictionary])
        boxes = detector.detect(image, predetected_aruco=markers)
        return {
            "observedAt": datetime.now(timezone.utc).isoformat(),
            "markers": [{"id": marker.marker_id} for marker in markers],
            "boxes": [{"color": box.color, "pixelX": box.center_px[0], "pixelY": box.center_px[1]} for box in boxes],
        }

    return detect


def run_mission(dronesdk, config, detect, publish, clock=time.monotonic, sleep=time.sleep,
                route_pose_fresh=lambda since=None: True):
    control = dronesdk.control
    phase = {"runId": uuid.uuid4().hex, "phase": "Проверка", "markerId": None,
             "chain": [31], "boxes": [], "boxObservations": [], "distances": []}
    publish(phase)
    tolerance = min(0.15, config["step"] / 4)
    navigation_frame = config["navigationFrame"]
    marker_figures = config["markerFigures"]
    expected_marker = config["expectedStartMarker"]
    airborne_acquisition = config["acquireAfterTakeoff"]
    takeoff_frame = "map" if airborne_acquisition else navigation_frame
    start = control.get_telemetry(frame_id=takeoff_frame)
    if getattr(start, "armed", None) is not False or not all(
        math.isfinite(getattr(start, axis, math.nan)) for axis in ("x", "y", "z")
    ):
        raise RuntimeError(f"Нужна корректная поза в {takeoff_frame} и разоружённый аппарат")
    plan = min(config["plans"], key=lambda item: math.dist((start.x, start.y), world(config, item["search"][0])))
    takeoff_xy = world(config, plan["search"][0])
    if not airborne_acquisition and math.dist((start.x, start.y), takeoff_xy) > tolerance:
        raise RuntimeError("Аппарат не находится на настроенном стартовом узле")
    start_z = start.z
    z = start_z + config["height"]
    mission_yaw = getattr(start, "yaw", math.nan) if config["holdYaw"] else config["yaw"]
    if not math.isfinite(mission_yaw):
        raise RuntimeError("Начальный курс не подтверждён")
    def read_image(timeout):
        if hasattr(dronesdk, "image"):
            return dronesdk.image.take_picture(timeout=timeout)
        return dronesdk.camera.read_numpy(encoding="bgr8", timeout=timeout)

    if not airborne_acquisition:
        frame = read_image(timeout=1.0)
        if frame is None or frame.shape != config["imageShape"]:
            raise RuntimeError("Камера должна вернуть BGR-кадр размера, указанного в frameSize")

    end = clock() + config["seconds"]
    move_timeout = max(4.0, math.sqrt(2) * config["step"] / config["speed"] + 3.0)
    # Allow for the command timeout, physical descent and telemetry confirmation.
    return_reserve = 25.0
    visited = [plan["search"][0]]
    landed = False

    def land():
        result = control.land()
        if result is False or getattr(result, "success", True) is False:
            raise RuntimeError("Контроллер отклонил посадку")
        deadline = clock() + 12.0
        pose = control.get_telemetry(frame_id=takeoff_frame)
        while getattr(pose, "armed", None) is True and clock() < deadline:
            sleep(0.2)
            pose = control.get_telemetry(frame_id=takeoff_frame)
        if getattr(pose, "armed", None) is not False or not math.isfinite(
            getattr(pose, "z", math.nan)
        ) or abs(pose.z - start_z) > 0.15:
            raise RuntimeError("Посадка не подтверждена высотой и разоружением")
        phase["landed"] = True

    def update(name):
        phase["phase"] = name
        publish(phase)

    def move(point, arm=False):
        if airborne_acquisition and not route_pose_fresh():
            raise RuntimeError("Потеряна свежая позиция ArUco перед перелётом")
        remaining = end - clock()
        if remaining <= 0.5:
            raise TimeoutError("Исчерпан бюджет времени миссии")
        x, y = world(config, point)
        result = control.navigate_wait(
            x=x, y=y, z=z, yaw=mission_yaw, speed=config["speed"],
            frame_id=navigation_frame, auto_arm=arm, tolerance=tolerance, timeout=min(move_timeout, remaining),
        )
        if result is False or getattr(result, "success", True) is False:
            raise RuntimeError(f"Контроллер отклонил узел {point}")
        pose = control.get_telemetry(frame_id=navigation_frame)
        if not all(math.isfinite(getattr(pose, axis, math.nan)) for axis in ("x", "y", "z")) or (
            math.dist((pose.x, pose.y, pose.z), (x, y, z)) > tolerance * 1.5
        ):
            raise RuntimeError(f"Достижение узла {point} не подтверждено")
        return pose

    def observe(deadline, strict=True):
        markers, colors = Counter(), Counter()
        samples = {}
        valid = 0
        for _ in range(3):
            remaining = deadline - clock()
            if remaining <= 0.05:
                break
            image = read_image(timeout=min(0.65, remaining))
            if image is None or image.shape != config["imageShape"]:
                continue
            valid += 1
            result = detect(image)
            allowed = config["startMarkers"] if airborne_acquisition else marker_figures
            markers.update({item["id"] for item in result["markers"] if item["id"] in allowed})
            by_color = {item["color"]: item for item in result["boxes"]}
            colors.update(by_color.keys())
            for name, item in by_color.items():
                samples.setdefault(name, []).append({**item, "detectedAt": result["observedAt"]})
        if valid < 2 and strict:
            raise RuntimeError("Камера не вернула два кадра для подтверждения")
        return [marker for marker, votes in markers.items() if votes >= 2], {
            color: samples[color][-1] for color, votes in colors.items() if votes >= 2
        }

    def log_boxes(detections, pose):
        known = {item["color"] for item in phase["boxObservations"]}
        for color, item in detections.items():
            if color in known:
                continue
            phase["boxObservations"].append(item)
            projection = config["pixelToGround"]
            yaw = getattr(pose, "yaw", math.nan)
            if projection and math.isfinite(yaw) and abs(math.remainder(yaw - mission_yaw, math.tau)) < 0.10:
                pixel = (item["pixelX"], item["pixelY"], 1.0)
                u, v, w = [sum(a * b for a, b in zip(row, pixel)) for row in projection]
                if abs(w) > 1e-8:
                    x = pose.x + u / w
                    y = pose.y + v / w
                    limits = world(config, (config["size"][0] - 1, config["size"][1] - 1))
                    margin = config["step"] / 2
                    if all(low - margin <= value <= high + margin
                           for low, value, high in zip(config["origin"], (x, y), limits)):
                        phase["boxes"].append({"color": color, "x": x, "y": y, "detectedAt": item["detectedAt"]})
            print(f"Объект: {color} · кадр ({item['pixelX']}, {item['pixelY']})", flush=True)
        publish(phase)

    attempted_arm = False
    try:
        if expected_marker is not None and not airborne_acquisition:
            markers, _ = observe(clock() + 2.2)
            if markers != [expected_marker]:
                raise RuntimeError(f"До взлёта не подтверждена стартовая метка {expected_marker}: {markers}")
        update("Взлёт")
        attempted_arm = True
        if airborne_acquisition:
            result = control.navigate_wait(
                x=0.0, y=0.0, z=config["height"], speed=config["speed"],
                frame_id="body", auto_arm=True, tolerance=tolerance,
                timeout=max(move_timeout, config["height"] / config["speed"] + 3.0),
            )
            if result is False or getattr(result, "success", True) is False:
                raise RuntimeError("Контроллер отклонил вертикальный взлёт")
            lifted = control.get_telemetry(frame_id=takeoff_frame)
            if not all(math.isfinite(getattr(lifted, axis, math.nan)) for axis in ("x", "y", "z")) or math.dist(
                (lifted.x, lifted.y, lifted.z), (start.x, start.y, z)
            ) > tolerance * 1.5:
                raise RuntimeError("Вертикальный взлёт не подтверждён локальной позицией")
        else:
            pose = move(visited[0], arm=True)
        lifted_at = clock()
        update("Считывание ArUco")
        markers, hits = observe(min(end - return_reserve, clock() + 2.2), strict=not airborne_acquisition)
        if airborne_acquisition:
            acquisition_deadline = min(end - return_reserve, clock() + 6.0)
            while (len(markers) != 1 or not route_pose_fresh(lifted_at)) and clock() < acquisition_deadline:
                sleep(0.1)
                markers, hits = observe(acquisition_deadline, strict=False)
            if not route_pose_fresh(lifted_at):
                raise RuntimeError("После подъёма нет свежей позиции ArUco")
        if len(markers) != 1 or (expected_marker is not None and markers != [expected_marker]):
            raise RuntimeError(f"Стартовая метка неоднозначна: {markers}")
        marker = markers[0]
        if airborne_acquisition:
            start_node = config["startMarkers"][marker]
            plan = next(item for item in config["plans"] if item["search"][0] == start_node)
            pose = control.get_telemetry(frame_id=navigation_frame)
            if not all(math.isfinite(getattr(pose, axis, math.nan)) for axis in ("x", "y", "z")):
                raise RuntimeError("После взлёта SDK не вернул координаты в системе маршрута")
            z = pose.z
            if config["holdYaw"]:
                mission_yaw = getattr(pose, "yaw", math.nan)
                if not math.isfinite(mission_yaw):
                    raise RuntimeError("Курс в системе координат маршрута не подтверждён")
            visited = [start_node]
        phase["markerId"] = marker
        print(f"Стартовый ArUco: ID {marker} · {marker_figures.get(marker, 'узел карты')}", flush=True)
        update("Поиск ящиков")
        log_boxes(hits, pose)
        for index, point in enumerate(plan["search"][1:], 1):
            if plan["completeLoop"]:
                remaining_nodes = len(plan["search"]) - index
                if end - clock() < remaining_nodes * (move_timeout + 2.2) + return_reserve:
                    raise TimeoutError("Не осталось времени на полный круг")
            # Keep enough time to retrace the verified nodes and start landing.
            elif end - clock() < (len(visited) + 1) * move_timeout + return_reserve + 2.2:
                break
            pose = move(point)
            visited.append(point)
            _, hits = observe(min(end - return_reserve, clock() + 2.2))
            log_boxes(hits, pose)
            if not plan["completeLoop"] and len(phase["boxObservations"]) == 2:
                break
        if len(visited) == 1:
            raise RuntimeError("Бюджет времени не позволяет выполнить поисковый перелёт")
        if not plan["completeLoop"]:
            update("Возврат к старту")
            for point in reversed(visited[:-1]):
                move(point)
        figure = plan["figures"].get(marker, [])
        if figure and end - clock() >= (len(figure) - 1) * move_timeout + return_reserve:
            update("Выполнение фигуры")
            for point in figure[1:]:
                move(point)
        update("Посадка")
        land()
        landed = True
        observed = len(phase["boxObservations"])
        update("Посадка подтверждена" if observed == 2 else f"Посадка подтверждена · объекты {observed}/2")
        return phase
    except BaseException:
        if attempted_arm and not landed:
            try:
                land()
            except Exception as error:
                print(f"Команда посадки завершилась ошибкой: {error}", flush=True)
        update("Миссия прервана")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--flight", action="store_true", help="Разрешить полёт после допуска эксперта")
    parser.add_argument("--profile-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--pose-topic", default="/aruco/loc/pose_cov")
    parser.add_argument("--log", type=Path, help="Сохранить состояния миссии в отдельный JSONL")
    args = parser.parse_args()
    try:
        data = args.config.read_bytes()
        if args.profile_sha256 is not None and sha256(data).hexdigest() != args.profile_sha256:
            raise ValueError("Профиль изменился после проверки. Перезапустите бортовой мост.")
        raw = json.loads(data.decode("utf-8"))
        if args.flight and raw.get("example", False):
            raise ValueError("Учебный пример предназначен для проверки конфигурации")
        config = validate(raw)
        detect = mission_detector(config)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    for plan in config["plans"]:
        print(f"Старт {plan['search'][0]} → {world(config, plan['search'][0])} м, узлов поиска: {len(plan['search'])}")
    if not args.flight:
        print("Конфигурация проверена. Полёт не запускался.")
        return

    from contextlib import ExitStack
    from inspect import signature
    import threading
    import rclpy
    from rclpy.context import Context
    from rclpy.qos import qos_profile_sensor_data
    import sverk_interfaces
    from std_msgs.msg import String
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.executors import SingleThreadedExecutor

    with ExitStack() as stack:
        log = stack.enter_context(args.log.open("x", encoding="utf-8")) if args.log else None
        context = Context()
        rclpy.init(args=[], context=context)
        stack.callback(context.try_shutdown)
        node = rclpy.create_node("snake_solo_monitor", context=context)
        stack.callback(node.destroy_node)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        stack.callback(executor.shutdown)
        publisher = node.create_publisher(String, "/mission/monitor", qos_profile_sensor_data)
        latest = "{}"
        last_pose = None

        def observe_pose(message):
            nonlocal last_pose
            point = message.pose.pose.position
            if message.header.frame_id == config["navigationFrame"] and all(
                math.isfinite(value) for value in (point.x, point.y, point.z)
            ):
                last_pose = time.monotonic()

        node.create_subscription(PoseWithCovarianceStamped, args.pose_topic,
                                 observe_pose, qos_profile_sensor_data)

        def route_pose_fresh(since=None):
            stamp = last_pose
            return (stamp is not None and time.monotonic() - stamp <= 2.0
                    and (since is None or stamp >= since))
        stop = threading.Event()

        def telemetry_loop():
            while not stop.wait(0.25):
                executor.spin_once(timeout_sec=0.01)
                publisher.publish(String(data=latest))

        worker = threading.Thread(target=telemetry_loop, daemon=True)
        worker.start()
        stack.callback(worker.join)
        stack.callback(stop.set)

        def publish(state):
            nonlocal latest
            latest = json.dumps(state, ensure_ascii=False, allow_nan=False)
            if log:
                stamp = datetime.now(timezone.utc).isoformat()
                log.write(json.dumps({"at": stamp, **state}, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()

        if "Nodename" in signature(sverk_interfaces.init).parameters:
            drone = sverk_interfaces.init(Nodename="team_solo_leader")
        else:
            drone = sverk_interfaces.init(drone_id=config["droneId"])
        stack.callback(drone.close)

        def abort(_signum, _frame):
            raise KeyboardInterrupt("Запрошено прерывание полёта")

        previous_handler = signal.signal(signal.SIGINT, abort)
        stack.callback(signal.signal, signal.SIGINT, previous_handler)
        try:
            run_mission(drone, config, detect, publish, route_pose_fresh=route_pose_fresh)
        finally:
            time.sleep(1.0)


if __name__ == "__main__":
    main()
