"""
Двухэтапный детектор квадратных физических коробок (`синий` / `голубой` и резервные цвета)
и стартовых угловых ArUco-маркеров (`0, 3, 12, 15` на сетке 4x4 `0..15`).

Архитектура распознавания коробок (`BoxDetector`):
1. Этап 1 — Раздельные цветовые маски HSV + RGB + подавление ArUco-меток:
   - `голубой` (cyan): H в диапазоне `84..102` + сопоставимые высокие каналы G и B
     (`min(G, B) / max(G, B) >= 0.62`) при подавленном канале R (`B > R`, `G > R`).
   - `синий` (blue): H в диапазоне `104..134` + строгое преобладание B над R и G.
   - Поддержка любых дополнительных откалиброванных профилей из `config.py`.
2. Этап 2 — Инвариантный к повороту камеры (0..360°) геометрический фильтр квадрата:
   - Морфологическая очистка (`MORPH_OPEN` + `MORPH_CLOSE`) и внешние контуры `cv2.findContours`.
   - Аппроксимация `cv2.approxPolyDP`: строго 4 вершины, выпуклый контур (`cv2.isContourConvex`),
     все 4 угла близки к 90° (`|cos(angle)| <= 0.35`).
   - Проверка `cv2.minAreaRect`: отношение сторон `min(w, h) / max(w, h) >= 0.72`
     и заполненность прямоугольника `area / (w * h) >= 0.80` (надёжно отсекает круги `pi/4 ≈ 0.785`,
     полосы разметки, блики пола и чёрно-белые ArUco-маркеры).
3. Межкадровая верификация (`TemporalBoxTracker`):
   - Подтверждение по голосованию минимум в 2 из 3 последовательных кадров и строго однократный учёт.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class BoxDetection:
    color: str
    center_px: tuple[int, int]
    area: float
    square_ratio: float             # min(w, h) / max(w, h) in [0..1]
    rectangularity: float           # area / (w * h) in [0..1]
    solidity: float                 # area / convexHullArea in [0..1]
    max_angle_cos: float            # max |cos(vertex_angle)| по 4 углам (0.0 = идеальные 90°)
    confidence: float
    quad_points: np.ndarray         # 4 вершины квадрата approxPolyDP (4x2 int32)
    box_points: np.ndarray          # 4 вершины minAreaRect (4x2 int32)
    norm_offset_xy: tuple[float, float]


@dataclass(frozen=True)
class ArucoDetection:
    marker_id: int
    figure_name: str | None
    center_px: tuple[int, int]
    corners: np.ndarray             # 4x2 float32
    area: float
    dist_from_center_px: float


def _get_aruco_dict(dict_name: str):
    dict_id = getattr(cv2.aruco, dict_name, None)
    if dict_id is None:
        return None
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)


def _detect_markers_with_dict(gray: np.ndarray, aruco_dict):
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        return detector.detectMarkers(gray)
    params = cv2.aruco.DetectorParameters_create()
    return cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)


def detect_all_aruco_markers(
    bgr_frame: np.ndarray,
    dict_names: Sequence[str] | None = None,
) -> list[ArucoDetection]:
    """
    Распознаёт все ArUco-маркеры в кадре (как сетку поля `0..15`, так и угловые метки фигур `0, 3, 12, 15`).
    Отсортировано по близости к оптическому центру кадра.
    """
    if bgr_frame is None or bgr_frame.size == 0:
        return []

    gray = (
        cv2.cvtColor(bgr_frame[:, :, :3], cv2.COLOR_BGR2GRAY)
        if bgr_frame.ndim == 3
        else bgr_frame
    )
    h, w = gray.shape[:2]
    cx0, cy0 = w * 0.5, h * 0.5

    dicts = dict_names if dict_names is not None else config.ARUCO_DICTS_TO_TRY
    by_id_and_pos: dict[tuple[int, int, int], ArucoDetection] = {}

    for dname in dicts:
        aruco_dict = _get_aruco_dict(dname)
        if aruco_dict is None:
            continue
        corners_list, ids, _ = _detect_markers_with_dict(gray, aruco_dict)
        if ids is None:
            continue

        for pts_raw, mid_raw in zip(corners_list, ids.flatten()):
            mid = int(mid_raw)
            pts = np.asarray(pts_raw, dtype=np.float32).reshape(4, 2)
            mcx = int(round(float(np.mean(pts[:, 0]))))
            mcy = int(round(float(np.mean(pts[:, 1]))))
            area = float(cv2.contourArea(pts))
            dist_c = math.hypot(mcx - cx0, mcy - cy0)
            key = (mid, mcx // 20, mcy // 20)
            if key not in by_id_and_pos or area > by_id_and_pos[key].area:
                by_id_and_pos[key] = ArucoDetection(
                    marker_id=mid,
                    figure_name=config.FIGURES.get(mid),
                    center_px=(mcx, mcy),
                    corners=pts,
                    area=area,
                    dist_from_center_px=dist_c,
                )

    return sorted(by_id_and_pos.values(), key=lambda d: d.dist_from_center_px)


def detect_corner_aruco(bgr_frame: np.ndarray) -> ArucoDetection | None:
    """
    Возвращает стартовую угловую ArUco-метку из Приложения 3 (`0` — Квадрат,
    `3` — Прямоугольник, `12` — Трапеция, `15` — Ромб), ближайшую к центру кадра.
    Внутренние метки поля (`1, 2, 4..11, 13, 14`) автоматически игнорируются как не угловые.
    """
    for det in detect_all_aruco_markers(bgr_frame):
        if det.marker_id in config.FIGURES:
            return det
    return None


def _max_vertex_abs_cos(quad_4x2: np.ndarray) -> float:
    """Вычисляет максимальный |cos(угла)| по всем 4 вершинам четырёхугольника (для 90° cos = 0)."""
    pts = quad_4x2.astype(np.float64).reshape(4, 2)
    max_cos = 0.0
    for i in range(4):
        p_prev = pts[(i - 1) % 4]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return 1.0
        cos_a = abs(float(np.dot(v1, v2)) / denom)
        if cos_a > max_cos:
            max_cos = cos_a
    return max_cos


def _find_valid_square_quad(cnt: np.ndarray, max_angle_cos: float) -> tuple[np.ndarray, float] | None:
    """
    Проверяет контур через `cv2.approxPolyDP`:
    - ровно 4 вершины;
    - выпуклый контур (`cv2.isContourConvex`);
    - углы при всех 4 вершинах близки к 90° (`|cos(angle)| <= max_angle_cos`).
    """
    peri = cv2.arcLength(cnt, True)
    if peri <= 1e-3:
        return None

    for eps_k in config.BOX_APPROX_EPS_FACTORS:
        approx = cv2.approxPolyDP(cnt, float(eps_k) * peri, True)
        if len(approx) == config.BOX_REQUIRED_VERTICES and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2)
            max_cos = _max_vertex_abs_cos(quad)
            if max_cos <= max_angle_cos:
                return quad.astype(np.int32), max_cos
    return None


class BoxDetector:
    """
    Детектор физических квадратных коробок (`синий`, `голубой` и резервные цвета) на полу полигона.
    Принимает кадр BGR (`uint8`, стандарт OpenCV и `drone.image.take_picture()`).
    """

    def __init__(
        self,
        color_profiles: dict[str, dict] | None = None,
        active_colors: Sequence[str] | None = None,
    ) -> None:
        self.reload_from_config(color_profiles=color_profiles, active_colors=active_colors)

    def reload_from_config(
        self,
        color_profiles: dict[str, dict] | None = None,
        active_colors: Sequence[str] | None = None,
    ) -> None:
        self.color_profiles = (
            dict(config.BOX_COLOR_PROFILES) if color_profiles is None else dict(color_profiles)
        )
        self.active_colors = (
            list(config.ACTIVE_BOX_COLORS) if active_colors is None else list(active_colors)
        )
        k = max(3, int(config.BOX_MORPH_KERNEL_SIZE) | 1)
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (k + 2, k + 2))

    def _build_aruco_exclusion_mask(
        self, bgr_frame: np.ndarray, predetected_aruco: Sequence[ArucoDetection] | None = None
    ) -> np.ndarray:
        """Маска исключения чёрно-белых ArUco-маркеров поля 4x4 (255 = исключить)."""
        h, w = bgr_frame.shape[:2]
        excl = np.zeros((h, w), dtype=np.uint8)
        if not config.MASK_OUT_ARUCO_REGIONS:
            return excl

        markers = (
            list(predetected_aruco)
            if predetected_aruco is not None
            else detect_all_aruco_markers(bgr_frame)
        )
        for m in markers:
            poly = m.corners.astype(np.int32)
            cv2.fillConvexPoly(excl, poly, 255)
        if markers:
            pad = max(5, int(min(h, w) * 0.02))
            excl = cv2.dilate(excl, np.ones((pad, pad), dtype=np.uint8), iterations=1)
        return excl

    def build_color_mask(
        self,
        blurred_bgr: np.ndarray,
        hsv: np.ndarray,
        profile: dict,
        exclusion_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Этап 1: Раздельная цветовая фильтрация в пространствах HSV + RGB + морфология:
        - Для `голубой`: H=84..102 + сопоставимость G и B (`gb_balance_min`) при подавленном R.
        - Для `синий`: H=104..134 + строгое преобладание B над R и G (`b_over_r`, `b_over_g`).
        """
        h, w = blurred_bgr.shape[:2]

        hsv_mask = np.zeros((h, w), dtype=np.uint8)
        for low, high in profile.get("hsv_ranges", []):
            low_arr = np.array(low, dtype=np.uint8)
            high_arr = np.array(high, dtype=np.uint8)
            hsv_mask = cv2.bitwise_or(hsv_mask, cv2.inRange(hsv, low_arr, high_arr))

        b_ch = blurred_bgr[:, :, 0].astype(np.float32)
        g_ch = blurred_bgr[:, :, 1].astype(np.float32)
        r_ch = blurred_bgr[:, :, 2].astype(np.float32)

        r_min, g_min, b_min = profile.get("rgb_min", (0, 0, 0))
        r_max, g_max, b_max = profile.get("rgb_max", (255, 255, 255))
        min_chroma = float(profile.get("min_chroma", 30))

        max_rgb = np.maximum(np.maximum(r_ch, g_ch), b_ch)
        min_rgb = np.minimum(np.minimum(r_ch, g_ch), b_ch)
        chroma = max_rgb - min_rgb

        rgb_bool = (
            (r_ch >= r_min) & (r_ch <= r_max)
            & (g_ch >= g_min) & (g_ch <= g_max)
            & (b_ch >= b_min) & (b_ch <= b_max)
            & (chroma >= min_chroma)
        )

        dom = profile.get("dominance", {})
        if "r_over_g" in dom:
            rgb_bool &= r_ch >= (g_ch * float(dom["r_over_g"]))
        if "r_over_b" in dom:
            rgb_bool &= r_ch >= (b_ch * float(dom["r_over_b"]))
        if "g_over_r" in dom:
            rgb_bool &= g_ch >= (r_ch * float(dom["g_over_r"]))
        if "g_over_b" in dom:
            rgb_bool &= g_ch >= (b_ch * float(dom["g_over_b"]))
        if "b_over_r" in dom:
            rgb_bool &= b_ch >= (r_ch * float(dom["b_over_r"]))
        if "b_over_g" in dom:
            rgb_bool &= b_ch >= (g_ch * float(dom["b_over_g"]))
        if "gb_balance_min" in dom:
            # Сопоставимость зелёного и синего каналов для голубого (cyan): min(G,B)/max(G,B) >= порога
            gb_min = np.minimum(g_ch, b_ch)
            gb_max = np.maximum(np.maximum(g_ch, b_ch), 1.0)
            rgb_bool &= (gb_min / gb_max) >= float(dom["gb_balance_min"])

        combined = cv2.bitwise_and(hsv_mask, (rgb_bool.astype(np.uint8) * 255))
        if exclusion_mask is not None:
            combined = cv2.bitwise_and(combined, cv2.bitwise_not(exclusion_mask))

        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self.kernel_open)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self.kernel_close)
        return combined

    def detect(
        self,
        frame: np.ndarray,
        input_encoding: str = "bgr",
        predetected_aruco: Sequence[ArucoDetection] | None = None,
    ) -> list[BoxDetection]:
        """
        Распознаёт квадратные цветные коробки на кадре камеры.
        Отличает квадратную коробку от кругов, полос разметки, пола и чёрно-белых ArUco-маркеров.
        """
        if frame is None or frame.size == 0:
            return []

        bgr = frame[:, :, :3]
        if input_encoding.lower() == "rgb":
            bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)

        h, w = bgr.shape[:2]
        scale = (w * h) / float(config.CAMERA_REF_WIDTH * config.CAMERA_REF_HEIGHT)
        min_area = max(80.0, config.BOX_MIN_AREA_REF * scale)
        max_area = max(min_area * 4.0, config.BOX_MAX_AREA_REF * scale)

        blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        excl = self._build_aruco_exclusion_mask(bgr, predetected_aruco=predetected_aruco)

        detections: list[BoxDetection] = []
        for color_name in self.active_colors:
            profile = self.color_profiles.get(color_name)
            if not profile:
                continue

            mask = self.build_color_mask(blurred, hsv, profile, exclusion_mask=excl)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            best_for_color: BoxDetection | None = None
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area or area > max_area:
                    continue

                # 1. Проверка minAreaRect (устойчива к любому углу поворота камеры)
                rect = cv2.minAreaRect(cnt)
                (rcx, rcy), (rw, rh), _ = rect
                if rw < 6.0 or rh < 6.0:
                    continue

                square_ratio = min(rw, rh) / max(rw, rh)
                if square_ratio < config.BOX_MIN_SQUARE_RATIO:
                    # Отсекаем прямоугольные полосы разметки и фермы
                    continue

                rectangularity = area / max(rw * rh, 1.0)
                if rectangularity < config.BOX_MIN_RECT_FILL:
                    # Отсекаем круги (для круга pi/4 ≈ 0.785 < 0.80) и рваные пятна
                    continue

                hull = cv2.convexHull(cnt)
                hull_area = float(cv2.contourArea(hull))
                solidity = area / max(hull_area, 1.0)
                if solidity < config.BOX_MIN_SOLIDITY:
                    continue

                # 2. Проверка аппроксимации полигоном approxPolyDP: 4 вершины, выпуклый, углы ~90°
                quad_res = _find_valid_square_quad(cnt, config.BOX_MAX_ANGLE_COS)
                if quad_res is None:
                    continue
                quad_pts, max_cos = quad_res

                box_pts = cv2.boxPoints(rect).astype(np.int32)
                cx_px = int(round(rcx))
                cy_px = int(round(rcy))
                norm_ox = (rcx - w * 0.5) / max(w * 0.5, 1.0)
                norm_oy = (rcy - h * 0.5) / max(h * 0.5, 1.0)

                conf = min(
                    1.0,
                    0.40 * square_ratio
                    + 0.35 * min(1.0, rectangularity / 0.95)
                    + 0.25 * max(0.0, 1.0 - max_cos / max(config.BOX_MAX_ANGLE_COS, 0.05)),
                )

                cand = BoxDetection(
                    color=color_name,
                    center_px=(cx_px, cy_px),
                    area=round(area, 1),
                    square_ratio=round(square_ratio, 3),
                    rectangularity=round(rectangularity, 3),
                    solidity=round(solidity, 3),
                    max_angle_cos=round(max_cos, 3),
                    confidence=round(conf, 3),
                    quad_points=quad_pts,
                    box_points=box_pts,
                    norm_offset_xy=(round(norm_ox, 3), round(norm_oy, 3)),
                )
                if best_for_color is None or (cand.confidence * cand.area) > (
                    best_for_color.confidence * best_for_color.area
                ):
                    best_for_color = cand

            if best_for_color is not None:
                detections.append(best_for_color)

        detections.sort(key=lambda d: (d.confidence, d.area), reverse=True)
        return detections

    @staticmethod
    def estimate_box_world_xy(
        drone_x: float,
        drone_y: float,
        drone_z: float,
        drone_yaw: float,
        det: BoxDetection,
        hfov_deg: float = 62.2,
        aspect_wh: float = 4.0 / 3.0,
    ) -> tuple[float, float] | None:
        """Пересчитывает положение квадратной коробки в кадре в мировые координаты пола `(X, Y)`."""
        height = max(0.25, float(drone_z))
        half_w_m = height * math.tan(math.radians(hfov_deg * 0.5))
        half_h_m = half_w_m / max(aspect_wh, 0.5)

        ox, oy = det.norm_offset_xy
        projection = config.CAMERA_BOX_PROJECTION
        if projection is not None:
            if abs(drone_z - config.FLIGHT_HEIGHT) > config.NODE_ARRIVAL_TOL:
                return None
            u, v, w = [sum(a * b for a, b in zip(row, (ox, oy, 1))) for row in projection]
            if abs(w) < 1e-8:
                return None
            dx_body, dy_body = u / w, v / w
        else:
            dx_body = -oy * half_h_m
            dy_body = -ox * half_w_m

        cos_y = math.cos(drone_yaw)
        sin_y = math.sin(drone_yaw)
        wx = drone_x + (dx_body * cos_y - dy_body * sin_y)
        wy = drone_y + (dx_body * sin_y + dy_body * cos_y)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None
        return (round(wx, 3), round(wy, 3))

    def annotate_frame(
        self,
        bgr_frame: np.ndarray,
        boxes: Sequence[BoxDetection],
        aruco_markers: Sequence[ArucoDetection] = (),
    ) -> np.ndarray:
        """Рисует контуры квадратных коробок и угловых ArUco-маркеров для отладки и `/out_detection`."""
        vis = bgr_frame[:, :, :3].copy()
        h, w = vis.shape[:2]

        cv2.line(vis, (w // 2 - 15, h // 2), (w // 2 + 15, h // 2), (180, 180, 180), 1)
        cv2.line(vis, (w // 2, h // 2 - 15), (w // 2, h // 2 + 15), (180, 180, 180), 1)

        for m in aruco_markers:
            pts = m.corners.astype(np.int32)
            color = (0, 210, 255) if m.figure_name else (155, 155, 155)
            cv2.polylines(vis, [pts], True, color, 2)
            label = f"ID={m.marker_id}" + (f" [{m.figure_name}]" if m.figure_name else "")
            cv2.putText(
                vis,
                label,
                (max(6, m.center_px[0] - 38), max(20, m.center_px[1] - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
            )

        for b in boxes:
            hex_c = self.color_profiles.get(b.color, {}).get("display_hex", "#06b6d4").lstrip("#")
            try:
                rgb_c = (int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16))
                draw_bgr = (rgb_c[2], rgb_c[1], rgb_c[0])
            except Exception:
                draw_bgr = (255, 180, 0)

            cv2.polylines(vis, [b.quad_points], True, draw_bgr, 3)
            cv2.circle(vis, b.center_px, 5, (255, 255, 255), -1)
            info = f"SQ {b.color}: sq={b.square_ratio:.2f} fill={b.rectangularity:.2f}"
            cv2.putText(
                vis,
                info,
                (max(8, b.center_px[0] - 75), max(24, b.center_px[1] - 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                draw_bgr,
                2,
            )

        return vis


class TemporalBoxTracker:
    """
    Межкадровый фильтр подтверждения квадратных коробок (голосование >= `min_hits` из `window_size` кадров,
    по умолчанию минимум 2 из 3 кадров) с защитой от повторного учёта по цвету и координатам!
    """

    def __init__(
        self,
        window_size: int | None = None,
        min_hits: int | None = None,
        dedup_radius: float | None = None,
        max_boxes: int | None = None,
    ) -> None:
        self.window_size = max(1, int(config.BOX_VOTE_WINDOW if window_size is None else window_size))
        self.min_hits = max(1, int(config.BOX_VOTE_MIN_HITS if min_hits is None else min_hits))
        self.dedup_radius = float(config.BOX_DEDUP_RADIUS if dedup_radius is None else dedup_radius)
        self.max_boxes = int(config.EXPECTED_BOXES if max_boxes is None else max_boxes)

        self._history: dict[str, deque[tuple[BoxDetection, tuple[float, float]] | None]] = {}
        self.confirmed_boxes: list[dict[str, Any]] = []

    def update(
        self,
        frame_detections: Sequence[BoxDetection],
        world_xy_by_color: dict[str, tuple[float, float]],
        snap_fn,
        elapsed_sec: float,
    ) -> list[dict[str, Any]]:
        """
        Обновляет скользящее окно из `window_size` (3) кадров и возвращает список
        ТОЛЬКО ЧТО впервые подтверждённых коробок (2 из 3 кадров).
        """
        if len(self.confirmed_boxes) >= self.max_boxes:
            return []

        by_color = {d.color: d for d in frame_detections}
        tracked_colors = set(self._history.keys()) | set(by_color.keys())

        newly_confirmed: list[dict[str, Any]] = []
        for cname in sorted(tracked_colors):
            buf = self._history.setdefault(cname, deque(maxlen=self.window_size))
            if cname in by_color:
                buf.append((by_color[cname], world_xy_by_color[cname]))
            else:
                buf.append(None)

            valid_hits = [item for item in buf if item is not None]
            if len(valid_hits) < self.min_hits:
                continue

            avg_wx = sum(pt[0] for _, pt in valid_hits) / len(valid_hits)
            avg_wy = sum(pt[1] for _, pt in valid_hits) / len(valid_hits)
            last_det = valid_hits[-1][0]

            # Однократный учёт: отклоняем, если этот цвет уже засчитан ИЛИ в радиусе dedup_radius уже есть коробка
            is_duplicate = any(
                rec["color"] == cname
                or math.hypot(rec["raw_x"] - avg_wx, rec["raw_y"] - avg_wy) < self.dedup_radius
                for rec in self.confirmed_boxes
            )
            if is_duplicate or len(self.confirmed_boxes) >= self.max_boxes:
                continue

            snapped = snap_fn((avg_wx, avg_wy))
            record = {
                "color": cname,
                "x": round(float(snapped[0]), 3),
                "y": round(float(snapped[1]), 3),
                "raw_x": round(avg_wx, 3),
                "raw_y": round(avg_wy, 3),
                "time": round(float(elapsed_sec), 1),
                "wall_time": time.strftime("%H:%M:%S"),
                "detectedAt": datetime.now(timezone.utc).isoformat(),
                "square_ratio": last_det.square_ratio,
                "rectangularity": last_det.rectangularity,
                "solidity": last_det.solidity,
                "hex": config.BOX_COLOR_PROFILES.get(cname, {}).get("display_hex", "#06b6d4"),
            }
            self.confirmed_boxes.append(record)
            newly_confirmed.append(record)

        return newly_confirmed
