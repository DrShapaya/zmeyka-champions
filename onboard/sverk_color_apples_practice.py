"""Single-drone camera search for the SVERK Color Apples practice scene."""

from collections import Counter
import math
import time

import cv2
import numpy as np
import sverk_interfaces


# Keep a full 25 cm square in view between adjacent 80 cm grid rows.
HEIGHT = 1.25
GRID = (-1.6, -0.8, 0.0, 0.8, 1.6)
SEARCH_LIMIT = 93.0
# OpenCV hue uses 0–179. Keep the green band separate from the olive floor.
COLORS = {"красный": (1, 10), "жёлтый": (24, 9), "зелёный": (65, 8)}
KERNEL = np.ones((3, 3), dtype=np.uint8)


def square_colors(frame):
    """Adapt ground_vision's HSV and filled-square filters to RGB frames."""
    hue, saturation, brightness = cv2.split(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV))
    hue = hue.astype(np.int16)
    for color, (center, hue_tolerance) in COLORS.items():
        delta = np.abs(hue - center)
        mask = (np.minimum(delta, 180 - delta) <= hue_tolerance) & (saturation >= 100) & (brightness >= 70)
        clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, KERNEL)
        count, components, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if not 80 <= area <= frame.shape[0] * frame.shape[1] * 0.2:
                continue
            pixels = components[y:y + height, x:x + width] == index
            contour = cv2.findNonZero(pixels.astype(np.uint8))
            _, (w, h), _ = cv2.minAreaRect(contour)
            if min(w, h) >= 16 and max(w, h) <= 1.55 * min(w, h) and area >= 0.82 * (w + 1) * (h + 1):
                yield color
                break


def observe(camera):
    votes = Counter()
    for index in range(3):
        if index:
            time.sleep(0.12)
        frame = camera.read_numpy(encoding="rgb8", timeout=1.0)
        if frame is not None and frame.shape == (240, 320, 3):
            votes.update(square_colors(frame))
    return {color for color, count in votes.items() if count >= 2}


def check(result, message):
    if result is False or getattr(result, "success", True) is False:
        raise RuntimeError(f"{message}: {result}")


def main():
    started = time.monotonic()
    drone = sverk_interfaces.init(drone_id="drone_1")
    control = drone.control
    armed_attempt = False
    seen = set()
    visited = 0

    def report(message):
        print(f"[{time.monotonic() - started:05.1f} с] {message}", flush=True)

    def move(x, y, z, frame, timeout, arm=False):
        check(control.navigate_wait(
            x=x, y=y, z=z, yaw=0, speed=0.8, frame_id=frame,
            auto_arm=arm, tolerance=0.20, timeout=timeout,
        ), f"Перелёт к ({x:.2f}, {y:.2f}, {z:.2f})")

    try:
        drone.camera.configure(width=320, height=240, fov=65, frame_rate=10)
        start = control.get_telemetry(frame_id="map")
        if start.armed or not all(math.isfinite(value) for value in (start.x, start.y, start.z)):
            raise RuntimeError("Нужна конечная стартовая поза в map и разоружённый дрон")
        start_x, start_y, start_z = start.x, start.y, start.z
        report(f"Старт map ({start.x:.2f}, {start.y:.2f}, {start.z:.2f})")
        armed_attempt = True
        move(0.0, 0.0, HEIGHT, "body", 15.0, arm=True)
        route = [(x, y) for row, y in enumerate(GRID)
                 for x in (GRID if row % 2 == 0 else GRID[::-1])]
        route = min((route, route[::-1]),
                    key=lambda points: math.hypot(points[0][0] - start_x, points[0][1] - start_y))
        for x, y in route:
            remaining = SEARCH_LIMIT - (time.monotonic() - started)
            if remaining < 4.0:
                break
            move(x, y, start_z + HEIGHT, "map", min(12.0, remaining - 3.5))
            visited += 1
            report(f"Точка {visited}/{len(route)} map ({x:.1f}, {y:.1f})")
            for color in sorted(observe(drone.camera) - seen):
                seen.add(color)
                report(f"Найден ящик: {color} по изображению камеры")
            if len(seen) == len(COLORS):
                break
        report(f"Поиск завершён: {visited}/{len(route)} точек, {len(seen)}/{len(COLORS)} цветов")
        move(start_x, start_y, start_z + HEIGHT, "map", 9.0)
        report("Возврат к старту выполнен")
    finally:
        try:
            if armed_attempt:
                check(control.land(), "Команда посадки")
                deadline = time.monotonic() + 12.0
                pose = control.get_telemetry(frame_id="map")
                while pose.armed and time.monotonic() < deadline:
                    time.sleep(0.2)
                    pose = control.get_telemetry(frame_id="map")
                if pose.armed is not False or not math.isfinite(pose.z) or abs(pose.z - start_z) > 0.15:
                    raise RuntimeError(f"Посадка не подтверждена: z={pose.z}, armed={pose.armed}")
                report(f"Посадка подтверждена: z={pose.z:.2f}, armed={pose.armed}")
        finally:
            drone.close()
    if len(seen) != len(COLORS):
        raise RuntimeError(f"Найдено только {len(seen)}/{len(COLORS)} цветов")
    report("Миссия завершена")


if __name__ == "__main__":
    main()
