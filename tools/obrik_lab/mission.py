"""Fly a bounded survey, find mapped ArUco tags and count blue boxes."""

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
import json
from math import ceil, isfinite
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from vision import Vision


POSITION_TOLERANCE_M = 0.15
ALTITUDE_TOLERANCE_M = 0.15
CONFIRMING_FRAMES = 2
FRAMES_PER_WAYPOINT = 3


def point(value):
    xy = tuple(map(float, value))
    if len(xy) != 2 or not all(map(isfinite, xy)):
        raise ValueError("Expected a finite [north, east] coordinate")
    return xy


def positive(value, name):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class Survey:
    position_tolerance = POSITION_TOLERANCE_M
    altitude_tolerance = ALTITUDE_TOLERANCE_M

    def __init__(self, config, vision):
        self.lower = point(config["area"]["min_ne_m"])
        self.upper = point(config["area"]["max_ne_m"])
        if not all(lo < hi for lo, hi in zip(self.lower, self.upper)) or not self.contains((0, 0)):
            raise ValueError("Survey rectangle must have positive dimensions and contain [0, 0]")
        self.altitude = positive(config["altitude_m"], "altitude_m")
        self.box_height = positive(config["box_height_m"], "box_height_m")
        self.box_radius = positive(config["box_merge_radius_m"], "box_merge_radius_m")
        self.marker_gate = positive(config["marker_max_offset_m"], "marker_max_offset_m")
        self.timeout = positive(config["search_timeout_s"], "search_timeout_s")
        self.passes = positive_int(config["search_passes"], "search_passes")
        self.expected_boxes = positive_int(config["expected_boxes"], "expected_boxes")
        overlap = float(config["coverage_overlap"])
        if not 0 <= overlap < 1:
            raise ValueError("coverage_overlap must be in [0, 1)")
        self.markers = {int(tag): point(position) for tag, position in config["markers"].items()}
        max_id = len(vision.dictionary.bytesList) - 1
        if not self.markers or any(
            not (0 <= tag <= max_id and self.contains(position))
            for tag, position in self.markers.items()
        ):
            raise ValueError("Each surveyed tag must have a valid ID and a position inside the area")
        clearance = self.altitude - self.box_height - ALTITUDE_TOLERANCE_M
        self.spacing = vision.sample_spacing(clearance, overlap, POSITION_TOLERANCE_M)

    def contains(self, xy):
        return all(lo <= value <= hi for value, lo, hi in zip(xy, self.lower, self.upper))

    def grid(self):
        north_min, east_min = self.lower
        north_width, east_width = np.subtract(self.upper, self.lower)
        rows, columns = ceil(north_width / self.spacing), ceil(east_width / self.spacing)
        if rows * columns > 2000:
            raise ValueError("Survey needs over 2000 waypoints at the configured height and overlap")
        norths = [north_min + (i + 0.5) * north_width / rows for i in range(rows)]
        easts = [east_min + (i + 0.5) * east_width / columns for i in range(columns)]
        return [
            (float(north), float(east))
            for row, north in enumerate(norths)
            for east in (easts if row % 2 == 0 else reversed(easts))
        ]


@dataclass
class BoxTrack:
    xy: np.ndarray
    frames: int = 1

    def add(self, position):
        self.frames += 1
        self.xy += (position - self.xy) / self.frames


class Findings:
    def __init__(self, survey):
        self.survey = survey
        self.marker_frames = Counter()
        self.visited_markers = set()
        self.tracks = []
        self.correction = np.zeros(2)
        self.correction_time = None
        self.marker_pose = None

    @property
    def seen_markers(self):
        return {tag for tag, count in self.marker_frames.items() if count >= CONFIRMING_FRAMES}

    @property
    def boxes(self):
        return [track.xy for track in self.tracks if track.frames >= CONFIRMING_FRAMES]

    def update(self, vision, frame, pose):
        tags, blue = vision.detect(frame)
        offsets = vision.offsets(list(tags.values()), pose, surface_height=0)
        corrections = {}
        for tag, offset in zip(tags, offsets):
            if tag in self.survey.markers and offset is not None:
                delta = np.asarray(self.survey.markers[tag]) - pose.xy - offset
                if np.linalg.norm(delta) <= self.survey.marker_gate:
                    corrections[tag] = delta

        now = monotonic()
        if corrections:
            median = np.median(list(corrections.values()), axis=0)
            inliers = {
                tag: delta for tag, delta in corrections.items()
                if np.linalg.norm(delta - median) <= self.survey.position_tolerance
            }
            if inliers:
                self.marker_frames.update(inliers.keys())
                self.correction = np.mean(list(inliers.values()), axis=0)
                self.correction_time = now
                self.marker_pose = pose.xy + self.correction

        corrected = pose.xy
        if self.correction_time is not None and now - self.correction_time < 5:
            corrected = corrected + self.correction
        points = [corrected + offset for offset in vision.offsets(blue, pose, self.survey.box_height)
                  if offset is not None]
        self._merge_boxes([xy for xy in points if self.survey.contains(xy)])

    def _merge_boxes(self, positions):
        candidates = sorted(
            (float(np.linalg.norm(xy - track.xy)), index, track_index)
            for index, xy in enumerate(positions)
            for track_index, track in enumerate(self.tracks)
        )
        matched_positions, matched_tracks = set(), set()
        for distance, index, track_index in candidates:
            if distance > self.survey.box_radius:
                break
            if index not in matched_positions and track_index not in matched_tracks:
                self.tracks[track_index].add(positions[index])
                matched_positions.add(index)
                matched_tracks.add(track_index)
        self.tracks.extend(BoxTrack(xy) for index, xy in enumerate(positions) if index not in matched_positions)


async def run_survey(survey, vision, drone, camera):
    grid = survey.grid()
    findings = Findings(survey)
    scanned = set()
    issues = []

    async def scan_at(target):
        await drone.goto(target, survey.altitude)
        for _ in range(FRAMES_PER_WAYPOINT):
            frame = await camera.read()
            findings.update(vision, frame, drone.pose())

    def targets_found():
        return (findings.visited_markers == survey.markers.keys()
                and findings.seen_markers == survey.markers.keys()
                and len(findings.boxes) == survey.expected_boxes)

    async def search():
        for pass_number in range(survey.passes):
            for target in grid if pass_number % 2 == 0 else reversed(grid):
                await scan_at(target)
                scanned.add(target)
            for tag, target in survey.markers.items():
                if tag not in findings.visited_markers or tag not in findings.seen_markers:
                    await scan_at(target)
                    findings.visited_markers.add(tag)
            if targets_found():
                return

    landed = False
    try:
        await drone.takeoff(survey.altitude)
        try:
            await asyncio.wait_for(search(), survey.timeout)
        except TimeoutError:
            issues.append("search_timeout")
        await drone.goto((0, 0), survey.altitude)
    except Exception as error:
        issues.append(f"{type(error).__name__}: {error}")
    finally:
        try:
            landed = await drone.land()
        except Exception as error:
            issues.append(f"Landing: {type(error).__name__}: {error}")

    return {
        "status": "complete" if landed and not issues and len(scanned) == len(grid) and targets_found()
        else "incomplete",
        "landed": landed,
        "survey_waypoints": {"scanned": len(scanned), "planned": len(grid)},
        "markers_seen": sorted(findings.seen_markers),
        "markers_visited": sorted(findings.visited_markers),
        "markers_missing": sorted(survey.markers.keys() - findings.seen_markers),
        "last_marker_pose_ne_m": (
            np.round(findings.marker_pose, 3).tolist() if findings.marker_pose is not None else None
        ),
        "boxes_expected": survey.expected_boxes,
        "boxes_found_ne_m": [np.round(xy, 3).tolist() for xy in findings.boxes],
        "issues": issues,
    }


async def main(args):
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    vision = Vision(config["camera"])
    survey = Survey(config, vision)
    if args.fly:
        if "simulation" in config:
            raise ValueError("A test scene is present. Use a config with measured field and camera data for flight.")
        from px4 import Camera, Px4

        async with Camera(config["camera"]["index"], vision) as camera:
            async with Px4(config["px4"], survey) as drone:
                result = await run_survey(survey, vision, drone, camera)
    else:
        from simulator import SimulatedCamera, SimulatedDrone

        drone = SimulatedDrone()
        camera = SimulatedCamera(vision, drone, survey, config["simulation"])
        result = await run_survey(survey, vision, drone, camera)

    print(json.dumps({"mode": "px4" if args.fly else "simulation", **result}, indent=2))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--fly", action="store_true", help="Run on an armed-capable PX4 vehicle")
    try:
        sys.exit(asyncio.run(main(parser.parse_args())))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Mission setup failed: {error}")
