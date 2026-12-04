"""Load field measurements and the figure bank before starting real hardware."""

import json
import math
import os
from ipaddress import IPv4Address

import cv2
import numpy as np

import config


def load_field(path, *, require_network=True):
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or profile.get("example", False):
        raise ValueError("Нужен проверенный профиль текущего полигона.")
    origin = profile["origin"]
    step = profile["step"]
    if len(origin) != 2 or not all(type(v) in (int, float) and math.isfinite(v) for v in origin):
        raise ValueError("Нужны координаты нижнего левого узла.")
    if type(step) not in (int, float) or not config.MIN_SAFE_LANDING_DIST <= step <= 2:
        raise ValueError("Шаг сетки должен обеспечивать допустимый интервал посадки.")
    layout = profile["markerRows"]
    if (len(layout) != 4 or any(len(row) != 4 for row in layout)
        or {marker for row in layout for marker in row} != set(range(16))
        or {layout[0][0], layout[0][-1], layout[-1][0], layout[-1][-1]} != set(config.FIGURES)):
        raise ValueError("Нужны 16 уникальных ID и правильные угловые метки.")

    figures = profile["figures"]
    if set(figures) != {str(marker) for marker in config.FIGURES}:
        raise ValueError("Укажите все четыре фигуры, согласованные с организаторами.")
    offsets = {}
    for marker, points in figures.items():
        if (len(points) < 4 or points[0] != points[-1]
            or any(len(point) != 2 or any(type(axis) is not int or not 0 <= axis <= 3 for axis in point)
                   for point in points)
            or len({tuple(point) for point in points[:-1]}) != len(points) - 1):
            raise ValueError(f"Фигура {marker} должна замыкаться внутри сетки без повторных узлов.")
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            dx, dy = abs(x1 - x2), abs(y1 - y2)
            if dx and dy and dx != dy:
                raise ValueError(f"Участки фигуры {marker} должны идти по оси или диагонали сетки.")
        offsets[int(marker)] = [(x - 1.5, y - 1.5) for x, y in points]

    colors = profile["boxColors"]
    if len(colors) != 2 or len(set(colors)) != 2 or any(color not in config.BOX_COLOR_PROFILES for color in colors):
        raise ValueError("Выберите два измеренных цветовых профиля.")
    dictionary = profile["dictionary"]
    if not isinstance(dictionary, str) or not dictionary.startswith("DICT_") or not isinstance(getattr(cv2.aruco, dictionary, None), int):
        raise ValueError("Нужен словарь ArUco площадки.")
    height = profile["height"]
    if type(height) not in (int, float) or not 0.3 <= height <= config.MAX_FLIGHT_HEIGHT:
        raise ValueError("Укажите фактическую рабочую высоту.")
    projection = profile["boxProjection"]
    if (not isinstance(projection, list) or len(projection) != 3 or any(not isinstance(row, list) or len(row) != 3 or
        any(type(coefficient) not in (int, float) or not math.isfinite(coefficient) for coefficient in row)
        for row in projection)):
        raise ValueError("Нужна измеренная матрица проекции ящиков 3×3.")
    if not abs(float(np.linalg.det(projection))) > 1e-10:
        raise ValueError("Матрица проекции вырождена.")
    laptop = IPv4Address(os.environ.get("LAPTOP_IP", "127.0.0.1"))
    if require_network and (laptop.is_loopback or laptop.is_unspecified or laptop.is_multicast):
        raise ValueError("Задайте LAPTOP_IP в сети организаторов.")
    if config.PACKET_WIRE_FORMAT not in ("json_full", "json_compact"):
        raise ValueError("Неизвестный формат пакета ESP-NOW.")

    config.GRID_STEP = step
    config.FIELD_MIN_X, config.FIELD_MIN_Y = origin
    config.FIELD_MAX_X, config.FIELD_MAX_Y = (value + 3 * step for value in origin)
    config.FIELD_CENTER_X, config.FIELD_CENTER_Y = (value + 1.5 * step for value in origin)
    config.GRID_ORIGIN_X, config.GRID_ORIGIN_Y = origin
    config.FIELD_MIN, config.FIELD_MAX = config.FIELD_MIN_X, config.FIELD_MAX_X
    config.ARUCO_GRID_LAYOUT_4X4 = layout
    config.CENTER_FIGURES_OFFSET_STEPS = offsets
    config.ACTIVE_BOX_COLORS = colors
    config.ARUCO_DICTS_TO_TRY = (dictionary,)
    config.NAVIGATION_FRAME = "aruco_map"
    config.FLIGHT_HEIGHT = height
    config.CAMERA_BOX_PROJECTION = projection
