"""Single-leader checkpoint for the indoor SVERK field."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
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

    plans = []
    for spec in raw["starts"]:
        search = route(spec["search"])
        if len(search) < 2:
            raise ValueError("Нужен хотя бы один поисковый перелёт")
        figures = {}
        for marker, nodes in spec.get("figures", {}).items():
            path = route(nodes)
            if int(marker) not in FIGURES or len(path) < 4 or path[0] != search[0] or path[-1] != search[0]:
                raise ValueError("Фигура должна замыкаться в стартовом узле")
            figures[int(marker)] = path
        plans.append({"search": search, "figures": figures})
    if not plans or len({plan["search"][0] for plan in plans}) != len(plans):
        raise ValueError("Нужны уникальные стартовые точки")
    samples = [color_sample(value) for value in raw["colors"]]
    if len(samples) != 2 or samples[0][0] == samples[1][0]:
        raise ValueError("Нужны два цветовых образца с разными именами")
    grid_step = number("step", 0.2, 2.0)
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
        "speed": number("speed", 0.15, 0.8),
        "yaw": number("yaw", -math.pi, math.pi),
        "seconds": number("seconds", 30, 180),
        "droneId": drone_id, "dictionary": raw["dictionary"], "samples": samples,
        "pixelToGround": projection,
    }


def world(config, point):
    return tuple(origin + index * config["step"] for origin, index in zip(config["origin"], point))


def run_mission(dronesdk, config, detect, publish, clock=time.monotonic, sleep=time.sleep):
    control = dronesdk.control
    phase = {"runId": uuid.uuid4().hex, "phase": "Проверка", "markerId": None,
             "chain": [31], "boxes": [], "boxObservations": [], "distances": []}
    publish(phase)
    tolerance = min(0.15, config["step"] / 4)
    start = control.get_telemetry(frame_id="map")
    if getattr(start, "armed", None) is not False or not all(
        math.isfinite(getattr(start, axis, math.nan)) for axis in ("x", "y", "z")
    ):
        raise RuntimeError("Нужна конечная поза в map и разоружённый аппарат")
    plan = min(config["plans"], key=lambda item: math.dist((start.x, start.y), world(config, item["search"][0])))
    takeoff_xy = world(config, plan["search"][0])
    if math.dist((start.x, start.y), takeoff_xy) > tolerance:
        raise RuntimeError("Аппарат не находится на настроенном стартовом узле")
    start_z = start.z
    z = start_z + config["height"]
    drone_camera = dronesdk.camera
    # Validate that the camera is readable before issuing any flight command.
    frame = drone_camera.read_numpy(encoding="bgr8", timeout=1.0)
    if frame is None or frame.shape != config["imageShape"]:
        raise RuntimeError("Камера должна вернуть BGR-кадр размера, указанного в frameSize")

    end = clock() + config["seconds"]
    move_timeout = max(4.0, math.sqrt(2) * config["step"] / config["speed"] + 3.0)
    # Allow for the command timeout, physical descent and telemetry confirmation.
    return_reserve = 25.0
    visited = [plan["search"][0]]
    landed = False

    def land():
        result = control.land(timeout=10.0)
        if result is False or getattr(result, "success", True) is False:
            raise RuntimeError("Контроллер отклонил посадку")
        deadline = clock() + 12.0
        pose = control.get_telemetry(frame_id="map")
        while getattr(pose, "armed", None) is True and clock() < deadline:
            sleep(0.2)
            pose = control.get_telemetry(frame_id="map")
        if getattr(pose, "armed", None) is not False or not math.isfinite(
            getattr(pose, "z", math.nan)
        ) or abs(pose.z - start_z) > 0.15:
            raise RuntimeError("Посадка не подтверждена высотой и разоружением")

    def update(name):
        phase["phase"] = name
        publish(phase)

    def move(point, arm=False):
        remaining = end - clock()
        if remaining <= 0.5:
            raise TimeoutError("Исчерпан бюджет времени миссии")
        x, y = world(config, point)
        result = control.navigate_wait(
            x=x, y=y, z=z, yaw=config["yaw"], speed=config["speed"],
            frame_id="map", auto_arm=arm, tolerance=tolerance, timeout=min(move_timeout, remaining),
        )
        if result is False or getattr(result, "success", True) is False:
            raise RuntimeError(f"Контроллер отклонил узел {point}")
        pose = control.get_telemetry(frame_id="map")
        if not all(math.isfinite(getattr(pose, axis, math.nan)) for axis in ("x", "y", "z")) or (
            math.dist((pose.x, pose.y, pose.z), (x, y, z)) > tolerance * 1.5
        ):
            raise RuntimeError(f"Достижение узла {point} не подтверждено")
        return pose

    def observe(deadline):
        markers, colors = Counter(), Counter()
        samples = {}
        valid = 0
        for _ in range(3):
            remaining = deadline - clock()
            if remaining <= 0.05:
                break
            image = drone_camera.read_numpy(encoding="bgr8", timeout=min(0.65, remaining))
            if image is None or image.shape != config["imageShape"]:
                continue
            valid += 1
            result = detect(image)
            markers.update({item["id"] for item in result["markers"] if item["id"] in FIGURES})
            by_color = {item["color"]: item for item in result["boxes"]}
            colors.update(by_color.keys())
            for name, item in by_color.items():
                samples.setdefault(name, []).append({**item, "detectedAt": result["observedAt"]})
        if valid < 2:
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
            if projection and math.isfinite(yaw) and abs(math.remainder(yaw - config["yaw"], math.tau)) < 0.10:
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
        update("Взлёт")
        attempted_arm = True
        pose = move(visited[0], arm=True)
        update("Считывание ArUco")
        markers, hits = observe(min(end - return_reserve, clock() + 2.2))
        if len(markers) != 1:
            raise RuntimeError(f"Стартовая метка неоднозначна: {markers}")
        marker = markers[0]
        phase["markerId"] = marker
        print(f"Стартовый ArUco: ID {marker} · {FIGURES[marker]}", flush=True)
        update("Поиск ящиков")
        log_boxes(hits, pose)
        for point in plan["search"][1:]:
            # Keep enough time to retrace the verified nodes and start landing.
            if end - clock() < (len(visited) + 1) * move_timeout + return_reserve + 2.2:
                break
            pose = move(point)
            visited.append(point)
            _, hits = observe(min(end - return_reserve, clock() + 2.2))
            log_boxes(hits, pose)
            if len(phase["boxObservations"]) == 2:
                break
        if len(visited) == 1:
            raise RuntimeError("Бюджет времени не позволяет выполнить поисковый перелёт")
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
    parser.add_argument("--log", type=Path, help="Сохранить состояния миссии в отдельный JSONL")
    args = parser.parse_args()
    try:
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        if args.flight and raw.get("example", False):
            raise ValueError("Учебный пример предназначен для проверки конфигурации")
        config = validate(raw)
        detect = build_detector(config["dictionary"], config["samples"])
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    for plan in config["plans"]:
        print(f"Старт {plan['search'][0]} → {world(config, plan['search'][0])} м, узлов поиска: {len(plan['search'])}")
    if not args.flight:
        print("Конфигурация проверена. Полёт не запускался.")
        return

    from contextlib import ExitStack
    import threading
    import rclpy
    from rclpy.context import Context
    from rclpy.qos import qos_profile_sensor_data
    import sverk_interfaces
    from std_msgs.msg import String

    with ExitStack() as stack:
        log = stack.enter_context(args.log.open("x", encoding="utf-8")) if args.log else None
        context = Context()
        rclpy.init(args=[], context=context)
        stack.callback(context.try_shutdown)
        node = rclpy.create_node("snake_solo_monitor", context=context)
        stack.callback(node.destroy_node)
        publisher = node.create_publisher(String, "/mission/monitor", qos_profile_sensor_data)
        latest = "{}"
        stop = threading.Event()

        def telemetry_loop():
            while not stop.wait(0.25):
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

        drone = sverk_interfaces.init(drone_id=config["droneId"])
        stack.callback(drone.close)
        try:
            run_mission(drone, config, detect, publish)
        finally:
            time.sleep(1.0)


if __name__ == "__main__":
    main()
