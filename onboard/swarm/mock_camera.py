"""Synthetic camera for the swarm self-test."""

import math

import cv2
import numpy as np

from core.grid_planner import Point2D


def build_mock_world_camera(
    corner_xy: Point2D,
    marker_id: int,
    virtual_boxes: list[tuple[str, Point2D, tuple[int, int, int], float]],
):
    """Генератор виртуальных кадров пола с квадратными коробками и угловым ArUco для `--mock`."""
    aruco_dict = (
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "getPredefinedDictionary")
        else cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
    )
    if hasattr(cv2.aruco, "generateImageMarker"):
        m_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 96)
    else:
        m_gray = np.zeros((96, 96), dtype=np.uint8)
        cv2.aruco.drawMarker(aruco_dict, marker_id, 96, m_gray, 1)
    m_bgr = cv2.cvtColor(m_gray, cv2.COLOR_GRAY2BGR)

    def render(dx: float, dy: float, _dz: float) -> np.ndarray:
        frame = np.full((480, 640, 3), 212, dtype=np.uint8)
        if math.hypot(dx - corner_xy[0], dy - corner_xy[1]) <= 0.35:
            frame[192:288, 272:368] = m_bgr
        for _cname, (bx, by), bgr_col, ang_deg in virtual_boxes:
            if math.hypot(dx - bx, dy - by) <= 0.34:
                ox = int((bx - dx) * 180)
                oy = int((dy - by) * 180)
                rect = ((320.0 + ox, 240.0 + oy), (90.0, 90.0), float(ang_deg))
                pts = cv2.boxPoints(rect).astype(np.int32)
                cv2.fillConvexPoly(frame, pts, bgr_col)
        return frame

    return render
