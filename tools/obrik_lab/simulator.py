"""Render a synthetic survey scene for the same detector used in flight."""

import asyncio
from dataclasses import replace

import cv2
import numpy as np

from vision import Pose


class SimulatedDrone:
    def __init__(self):
        self.actual_pose = Pose(0, 0, 0)
        self.airborne = False

    async def takeoff(self, altitude):
        self.airborne = True
        await self.goto((0, 0), altitude)

    async def goto(self, target, altitude):
        if not self.airborne:
            raise RuntimeError("The simulated drone is on the ground")
        self.actual_pose = Pose(*target, altitude)
        await asyncio.sleep(0)

    def pose(self):
        # A fixed odometry error exercises localization against visible tags.
        pose = self.actual_pose
        return replace(pose, north=pose.north + 0.08, east=pose.east - 0.06)

    async def land(self):
        self.actual_pose = replace(self.actual_pose, height=0)
        self.airborne = False
        return True


class SimulatedCamera:
    def __init__(self, vision, drone, survey, scene):
        self.vision = vision
        self.drone = drone
        self.survey = survey
        self.scene = scene
        hidden = set(scene.get("hidden_markers", []))
        self.markers = [
            (xy, cv2.aruco.generateImageMarker(vision.dictionary, tag, 100))
            for tag, xy in survey.markers.items() if tag not in hidden
        ]

    async def read(self):
        frame = np.full((self.vision.height, self.vision.width, 3), 235, dtype=np.uint8)
        pose = self.drone.actual_pose
        rotation = pose.camera_to_ned().T
        translation = -rotation @ np.array([pose.north, pose.east, -pose.height])
        rotation_vector, _ = cv2.Rodrigues(rotation)

        def square(xy, height, size):
            n, e = xy
            half = size / 2
            corners = np.array([
                [n + half, e - half, -height], [n + half, e + half, -height],
                [n - half, e + half, -height], [n - half, e - half, -height],
            ])
            pixels, _ = cv2.projectPoints(
                corners, rotation_vector, translation, self.vision.matrix, self.vision.distortion,
            )
            return pixels.reshape(4, 2).astype(np.float32)

        for key, color in [("blue_boxes_ne_m", (230, 80, 20)), ("orange_boxes_ne_m", (20, 120, 230))]:
            for xy in self.scene.get(key, []):
                pixels = square(xy, self.survey.box_height, size=0.22)
                cv2.fillConvexPoly(frame, np.rint(pixels).astype(np.int32), color)

        source = np.float32([[0, 0], [99, 0], [99, 99], [0, 99]])
        for xy, marker in self.markers:
            destination = square(xy, height=0, size=0.22)
            if (destination[:, 0].max() < 0 or destination[:, 0].min() >= self.vision.width
                    or destination[:, 1].max() < 0 or destination[:, 1].min() >= self.vision.height):
                continue
            transform = cv2.getPerspectiveTransform(source, destination)
            warped = cv2.warpPerspective(
                marker, transform, (self.vision.width, self.vision.height),
                flags=cv2.INTER_NEAREST, borderValue=235,
            )
            ink = warped == 0
            frame[ink] = 0
        return frame
