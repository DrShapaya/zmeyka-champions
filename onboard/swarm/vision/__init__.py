"""Модуль компьютерного зрения: квадратные синяя/голубая коробки и угловые ArUco-маркеры (0, 3, 12, 15)."""
from .box_detector import (
    ArucoDetection,
    BoxDetection,
    BoxDetector,
    TemporalBoxTracker,
    detect_all_aruco_markers,
    detect_corner_aruco,
)

__all__ = [
    "ArucoDetection",
    "BoxDetection",
    "BoxDetector",
    "TemporalBoxTracker",
    "detect_all_aruco_markers",
    "detect_corner_aruco",
]
