"""Downward camera geometry and OpenCV detections on a flat survey area."""

from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np


CAMERA_TO_BODY = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)


@dataclass(frozen=True)
class BlueBox:
    center: tuple[float, float]
    outline: np.ndarray


@dataclass(frozen=True)
class FloorBoxObservation:
    center: tuple[float, float]
    uncertainty: float


def find_blue_boxes(
    frame: np.ndarray, min_area_px: float | None = None, *, include_partial: bool = True,
) -> list[BlueBox]:
    """Find blue or cyan box lids in a BGR camera frame."""
    height, width = frame.shape[:2]
    if min_area_px is None:
        min_area_px = max(120, height * width / 2300)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (86, 75, 45), (135, 255, 255))
    clean = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    span = min(17, max(3, (min(height, width) // 75) | 1))
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((span, span), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area_px:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        edges = sum((x == 0, y == 0, x + w == width, y + h == height))
        if edges == 4 or (edges and not include_partial) or area > 0.9 * height * width:
            continue
        rectangle = cv2.minAreaRect(contour)
        short, long = sorted(rectangle[1])
        if short < 8 or short / long < 0.48 or area < 0.64 * short * long:
            continue
        hull = cv2.convexHull(contour)
        silhouette = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
        if not 4 <= len(silhouette) <= 6:
            continue
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
        original_blue = cv2.countNonZero(cv2.bitwise_and(blue[y:y+h, x:x+w], region))
        blue_fraction = 0.55 if edges >= 2 else 0.35
        if original_blue >= blue_fraction * area:
            boxes.append(BlueBox(rectangle[0], cv2.boxPoints(rectangle)))
    return boxes


def has_blue_box(frame: np.ndarray) -> bool:
    """Return whether the BGR camera frame contains at least one blue box."""
    return bool(find_blue_boxes(frame))


def draw_blue_boxes(frame: np.ndarray, boxes: list[BlueBox]) -> None:
    for number, box in enumerate(boxes, 1):
        outline = np.rint(box.outline).astype(np.int32)
        cv2.polylines(frame, [outline], True, (255, 195, 65), 2)
        cv2.putText(frame, f"Blue {number}", tuple(outline.min(axis=0) - [0, 7]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 160), 2, cv2.LINE_AA)


def box_locations_on_floor(frame: np.ndarray, geometry: dict) -> list[FloorBoxObservation]:
    """Estimate box locations and parallax uncertainty using camera pose from ROS TF."""
    boxes = find_blue_boxes(frame, include_partial=False)
    if not boxes:
        return []
    camera = np.asarray(geometry["camera_matrix"], dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(geometry["distortion"], dtype=np.float64)
    pixels = np.asarray([box.center for box in boxes], dtype=np.float64).reshape(-1, 1, 2)
    unproject = cv2.fisheye.undistortPoints if geometry["distortion_model"] == "equidistant" else cv2.undistortPoints
    points = unproject(pixels, camera, distortion).reshape(-1, 2)
    rays = np.column_stack((points, np.ones(len(points))))
    quaternion = np.asarray(geometry["rotation"], dtype=float)
    length = np.linalg.norm(quaternion)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("ROS передал некорректную ориентацию камеры")
    vector, scalar = quaternion[:3] / length, quaternion[3] / length
    cross = np.cross(vector, rays)
    rays += 2 * (scalar * cross + np.cross(vector, cross))
    origin = np.asarray(geometry["origin"], dtype=float)
    height = origin[2] - geometry["floor_z"]
    if not np.isfinite(origin).all() or not np.isfinite(height) or height <= 0:
        raise ValueError("Поза камеры или плоскость пола недоступны")
    result = []
    xlo, xhi, ylo, yhi = geometry["bounds"]
    # A lid seen from the side can project past the box's footprint at floor level.
    lid_height = min(0.25, height * 0.8)
    for ray in rays:
        if np.isfinite(ray).all() and ray[2] < -0.25:
            ground_direction = ray[:2] / -ray[2]
            x, y = origin[:2] + (height - lid_height / 2) * ground_direction
            if xlo <= x <= xhi and ylo <= y <= yhi:
                uncertainty = float(0.12 + lid_height / 2 * np.linalg.norm(ground_direction))
                result.append(FloorBoxObservation((float(x), float(y)), uncertainty))
    return result


@dataclass(frozen=True)
class Pose:
    north: float
    east: float
    height: float
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    @property
    def xy(self):
        return np.array([self.north, self.east])

    def camera_to_ned(self):
        roll, pitch, yaw = map(radians, (self.roll, self.pitch, self.yaw))
        cr, sr = cos(roll), sin(roll)
        cp, sp = cos(pitch), sin(pitch)
        cy, sy = cos(yaw), sin(yaw)
        body_to_ned = np.array([
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ])
        return body_to_ned @ CAMERA_TO_BODY


class Vision:
    def __init__(self, config):
        self.width, self.height = config["size_px"]
        self.matrix = np.asarray(config["matrix"], dtype=np.float64)
        self.distortion = np.asarray(config["distortion"], dtype=np.float64)
        if (
            self.matrix.shape != (3, 3)
            or not np.isfinite(self.matrix).all()
            or self.matrix[0, 0] <= 0 or self.matrix[1, 1] <= 0
            or self.distortion.ndim != 1 or self.distortion.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(self.distortion).all()
            or min(self.width, self.height) < 32
        ):
            raise ValueError("Invalid camera calibration or frame size")
        cx, cy = self.matrix[0, 2], self.matrix[1, 2]
        if not (0 < cx < self.width - 1 and 0 < cy < self.height - 1):
            raise ValueError("Camera optical center must be inside the calibrated frame")
        dictionary_id = getattr(cv2.aruco, config["aruco_dictionary"], None)
        if dictionary_id is None:
            raise ValueError("Unknown ArUco dictionary")
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        self.detector = cv2.aruco.ArucoDetector(self.dictionary)
        self.blue_min_area = float(config["blue_min_area_px"])
        if not 0 < self.blue_min_area < self.width * self.height:
            raise ValueError("Invalid minimum area for blue objects")

    def check_frame(self, frame):
        if frame.shape != (self.height, self.width, 3):
            raise ValueError("Camera frame size does not match the calibration")

    def _normalized_pixels(self, points):
        pixels = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pixels, self.matrix, self.distortion).reshape(-1, 2)

    def sample_spacing(self, clearance, overlap, position_tolerance):
        cx, cy = self.matrix[0, 2], self.matrix[1, 2]
        # Use the narrowest side of the calibrated view and ignore the outer 5%.
        pixels = [
            (0.05 * self.width, cy), (0.95 * self.width, cy),
            (cx, 0.05 * self.height), (cx, 0.95 * self.height),
        ]
        rays = self._normalized_pixels(pixels)
        if not (rays[0, 0] < 0 < rays[1, 0] and rays[2, 1] < 0 < rays[3, 1]):
            raise ValueError("Camera calibration leaves too little usable image around its center")
        half_footprint = clearance * min(abs(rays[0, 0]), rays[1, 0], abs(rays[2, 1]), rays[3, 1])
        spacing = 2 * (half_footprint * (1 - overlap) - position_tolerance)
        if not spacing > 0:
            raise ValueError("Camera view is too narrow for this altitude and position tolerance")
        return spacing

    def offsets(self, pixels, pose, surface_height):
        if len(pixels) == 0:
            return []
        rays = np.column_stack((self._normalized_pixels(pixels), np.ones(len(pixels))))
        rays_ned = rays @ pose.camera_to_ned().T
        clearance = pose.height - surface_height
        return [
            ray[:2] * (clearance / ray[2]) if clearance > 0 and ray[2] > 0.1 else None
            for ray in rays_ned
        ]

    def detect(self, frame, annotated=None, *, include_partial=False):
        self.check_frame(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        tags = {} if ids is None else {
            int(tag): square.reshape(4, 2).mean(axis=0)
            for tag, square in zip(ids.flat, corners)
        }
        if annotated is not None and ids is not None:
            cv2.aruco.drawDetectedMarkers(annotated, corners, ids, (75, 235, 155))

        boxes = find_blue_boxes(frame, min_area_px=self.blue_min_area, include_partial=include_partial)
        if annotated is not None:
            draw_blue_boxes(annotated, boxes)
        return tags, [box.center for box in boxes]
