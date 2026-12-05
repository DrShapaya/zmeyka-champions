import copy
import math
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "onboard"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "onboard" / "swarm"))
from ground_vision import build_detector  # noqa: E402
from solo_mission import run_mission, validate  # noqa: E402
from solo_web import SoloPanel  # noqa: E402


FIELD = {
    "droneId": "test", "origin": [0, 0], "size": [4, 4], "step": 0.8,
    "height": 0.90, "speed": 0.5, "yaw": 0, "seconds": 90, "frameSize": [320, 240],
    "dictionary": "DICT_4X4_50", "colors": ["red=ff0000", "yellow=ffff00"],
    "starts": [{"search": [[0, 0], [1, 0], [2, 0], [2, 1]],
                "figures": {"3": [[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1], [0, 0]]}}],
}

LOOP = [[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2], [3, 3], [2, 3],
        [2, 2], [2, 1], [1, 1], [1, 2], [1, 3], [0, 3], [0, 2], [0, 1]]
AIRBORNE_FIELD = {
    **FIELD, "navigationFrame": "aruco_map", "acquireAfterTakeoff": True, "holdYaw": True,
    "origin": [-1.5, -1.5], "speed": 0.3, "height": 1, "seconds": 180,
    "startMarkers": {str(i): point for i, point in enumerate(LOOP)},
    "starts": [{"completeLoop": True, "search": LOOP[i:] + LOOP[:i + 1]} for i in range(len(LOOP))],
}


class FakeDrone:
    def __init__(self, frames, initial_x=0, reject=None, simulated_move_time=0):
        self.control = self.camera = self
        self.frames = iter(frames)
        self.pose = SimpleNamespace(armed=False, x=initial_x, y=0, z=0, yaw=0)
        self.landings = 0
        self.moves = []
        self.reject = reject
        self.now = 0
        self.simulated_move_time = simulated_move_time

    def read_numpy(self, **kwargs):
        self.now += .15
        return next(self.frames, None)

    def get_telemetry(self, **kwargs):
        return self.pose

    def navigate_wait(self, **kwargs):
        self.moves.append(kwargs)
        self.now += min(kwargs["timeout"], self.simulated_move_time)
        if self.reject == len(self.moves):
            return False
        for axis in ("x", "y", "z"):
            setattr(self.pose, axis, kwargs[axis] + (getattr(self.pose, axis) if kwargs["frame_id"] == "body" else 0))
        if "yaw" in kwargs:
            self.pose.yaw = kwargs["yaw"]
        self.pose.armed = True
        return None

    def land(self, **kwargs):
        self.landings += 1
        self.pose.armed = False
        self.pose.z = 0


def frame(marker=False, target=None, ring=False):
    image = np.full((240, 320, 3), 235, np.uint8)
    if marker:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        code = cv2.aruco.generateImageMarker(dictionary, 3, 72)
        image[20:92, 20:92] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
    if target:
        box = cv2.boxPoints(((148, 135), (36, 36), 45)).astype(np.int32)
        cv2.fillConvexPoly(image, box, target)
    if ring:
        cv2.circle(image, (250, 140), 30, (0, 255, 255), 5)
    return image


class SoloMissionTests(unittest.TestCase):
    def setUp(self):
        self.config = validate(FIELD)
        self.detect = build_detector(self.config["dictionary"], self.config["samples"])

    def execute(self, drone):
        log = []
        result = run_mission(drone, self.config, self.detect, lambda state: log.append(copy.deepcopy(state)),
                             clock=lambda: drone.now)
        return result, log

    def test_detector_rejects_ring_and_keeps_rotated_square(self):
        self.assertEqual(self.detect(frame(ring=True))["boxes"], [])
        self.assertEqual([box["color"] for box in self.detect(frame(target=(0, 0, 255)))["boxes"]], ["red"])

    def test_detector_keeps_rectangular_crate_face(self):
        image = frame()
        cv2.rectangle(image, (100, 100), (180, 130), (0, 0, 255), -1)
        self.assertEqual([box["color"] for box in self.detect(image)["boxes"]], ["red"])

    def test_landing_waits_for_disarm_and_ground_height(self):
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3 +
                          [frame(target=(0, 0, 255))] * 3 + [frame(target=(0, 255, 255))] * 3)

        def land(**kwargs):
            drone.landings += 1

        def descend(seconds):
            drone.now += seconds
            drone.pose.z = max(0, drone.pose.z - seconds)
            drone.pose.armed = drone.pose.z > 0

        drone.land = land
        result = run_mission(drone, self.config, self.detect, lambda state: None,
                             clock=lambda: drone.now, sleep=descend)
        self.assertEqual(result["phase"], "Посадка подтверждена")
        self.assertFalse(drone.pose.armed)
        self.assertEqual(drone.pose.z, 0)

    def test_disarmed_in_air_is_not_confirmed_landing(self):
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3 +
                          [frame(target=(0, 0, 255))] * 3 + [frame(target=(0, 255, 255))] * 3)

        def land(**kwargs):
            drone.pose.armed = False

        drone.land = land
        with self.assertRaisesRegex(RuntimeError, "высотой"):
            self.execute(drone)

    def test_landing_timeout_does_not_report_success(self):
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3 +
                          [frame(target=(0, 0, 255))] * 3 + [frame(target=(0, 255, 255))] * 3)
        drone.land = lambda **kwargs: None
        with self.assertRaisesRegex(RuntimeError, "разоружением"):
            run_mission(drone, self.config, self.detect, lambda state: None,
                        clock=lambda: drone.now,
                        sleep=lambda seconds: setattr(drone, "now", drone.now + seconds))
        self.assertTrue(drone.pose.armed)

    def test_complete_run_and_projected_detections(self):
        # Test-only fixed projection, with no reference to real camera geometry.
        self.config["pixelToGround"] = [[.002, 0, -.32], [0, .002, -.24], [0, 0, 1]]
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3 +
                          [frame(target=(0, 0, 255))] * 3 + [frame(target=(0, 255, 255))] * 3)
        result, log = self.execute(drone)
        self.assertEqual(result["markerId"], 3)
        self.assertEqual([item["color"] for item in result["boxes"]], ["red", "yellow"])
        self.assertTrue(all(math.isfinite(item["x"]) and "detectedAt" in item for item in result["boxes"]))
        self.assertEqual(drone.landings, 1)
        self.assertEqual((drone.pose.x, drone.pose.y), (0, 0))
        self.assertEqual(log[-1]["phase"], "Посадка подтверждена")
        self.assertEqual(sum(move["auto_arm"] for move in drone.moves), 1)

    def test_unknown_start_does_not_send_commands(self):
        drone = FakeDrone([frame()], initial_x=0.4)
        with self.assertRaisesRegex(RuntimeError, "стартовом"):
            self.execute(drone)
        self.assertEqual(drone.moves, [])
        self.assertEqual(drone.landings, 0)

    def test_rejected_waypoint_attempts_landing(self):
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3, reject=2)
        with self.assertRaisesRegex(RuntimeError, "отклонил"):
            self.execute(drone)
        self.assertEqual(drone.landings, 1)

    def test_ambiguous_marker_or_camera_drop_lands(self):
        drone = FakeDrone([frame(), frame(marker=True)])
        with self.assertRaisesRegex(RuntimeError, "Камера"):
            self.execute(drone)
        self.assertEqual(drone.landings, 1)
        drone = FakeDrone([frame()] * 4)
        with self.assertRaisesRegex(RuntimeError, "метка"):
            self.execute(drone)
        self.assertEqual(drone.landings, 1)

    def test_missing_targets_still_land_and_do_not_create_map_coordinates(self):
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3 + [frame(target=(0, 0, 255))] * 9)
        result, _ = self.execute(drone)
        self.assertEqual(result["boxes"], [])
        self.assertEqual([item["color"] for item in result["boxObservations"]], ["red"])
        self.assertEqual(drone.landings, 1)

    def test_invalid_route_rejected(self):
        settings = copy.deepcopy(FIELD)
        settings["starts"][0]["search"] = [[0, 0], [2, 0]]
        with self.assertRaisesRegex(ValueError, "соседние"):
            validate(settings)

    def test_closed_route_without_enough_time_fails_validation(self):
        settings = copy.deepcopy(FIELD)
        settings.update(step=2, speed=0.15, seconds=60)
        settings["starts"] = [{"completeLoop": True, "search": [[0, 0], [1, 0], [1, 1], [0, 0]]}]
        with self.assertRaisesRegex(ValueError, "полный круг"):
            validate(settings)

    def test_mismatched_expected_marker_lands_after_body_takeoff(self):
        settings = copy.deepcopy(FIELD)
        settings.update(expectedStartMarker=0)
        settings["starts"][0].pop("figures")
        self.config = validate(settings)
        drone = FakeDrone([frame(marker=True)] * 50)
        with self.assertRaisesRegex(RuntimeError, "метка"):
            run_mission(drone, self.config, self.detect, lambda state: None, clock=lambda: drone.now,
                        sleep=lambda seconds: setattr(drone, "now", drone.now + seconds))
        self.assertEqual([move["frame_id"] for move in drone.moves], ["body"])
        self.assertEqual(drone.landings, 1)

    def test_closed_route_finishes_at_start_even_if_both_boxes_are_found_early(self):
        settings = copy.deepcopy(FIELD)
        settings.update(expectedStartMarker=0, holdYaw=True)
        points = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
        settings["starts"] = [{"completeLoop": True, "search": points}]
        drone = FakeDrone([frame()] * 30)
        drone.pose.yaw = 0.4
        boxes = [{"color": color, "pixelX": 10, "pixelY": 20} for color in ("red", "yellow")]

        def detect(_image):
            return {"markers": [{"id": 0}], "boxes": boxes, "observedAt": "sample"}

        result = run_mission(drone, validate(settings), detect, lambda state: None, clock=lambda: drone.now)
        self.assertEqual([(move["x"], move["y"]) for move in drone.moves],
                         [(x * settings["step"], y * settings["step"]) for x, y in points])
        self.assertNotIn("yaw", drone.moves[0])
        self.assertTrue(all(move["yaw"] == 0.4 for move in drone.moves[1:]))
        self.assertEqual(len(result["boxObservations"]), 2)
        self.assertEqual(drone.landings, 1)

    def test_early_return_keeps_time_for_landing(self):
        self.config["seconds"] = 44
        drone = FakeDrone([frame()] + [frame(marker=True)] * 3 + [frame()] * 9, simulated_move_time=4)
        _, log = self.execute(drone)
        self.assertEqual(len(drone.moves), 3)  # takeoff, first node, back to pad
        self.assertEqual(drone.landings, 1)
        self.assertEqual(log[-1]["phase"], "Посадка подтверждена · объекты 0/2")


class SoloPanelTests(unittest.TestCase):
    def test_profile_upload_is_atomic_and_refused_during_flight(self):
        settings = copy.deepcopy(FIELD)
        settings["expectedStartMarker"] = 0
        settings["starts"][0].pop("figures")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            path.write_text(json.dumps(settings), encoding="utf-8")
            panel = SoloPanel(path)
            original = path.read_bytes()
            self.assertEqual(panel.configure({**settings, "height": 99})[1], 400)
            self.assertEqual(path.read_bytes(), original)
            updated = {**settings, "height": 1.0}
            result, code = panel.configure(updated)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["height"], 1)
            self.assertEqual(panel.status()["profileDigest"], result["profileDigest"])
            self.assertEqual(panel.start("obsolete")[1], 409)
            panel.process = SimpleNamespace(poll=lambda: None)
            self.assertEqual(panel.configure(settings)[1], 409)
            self.assertEqual(len(list(Path(folder).glob('*.json'))), 1)

    def test_airborne_acquisition_accepts_px4_readiness_without_ground_camera_or_battery(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        profile = Path(folder.name) / "route.json"
        panel = SoloPanel(profile)
        self.assertEqual(panel.configure(AIRBORNE_FIELD)[1], 200)
        for key, value in {"disarmed": True, "checks_pass": True}.items():
            panel.observe(key, value)
        self.assertEqual(panel.status()["state"], "ready")
        panel.observe("checks_pass", False)
        self.assertEqual(panel.start()[1], 409)

    def test_bridge_checks_profile_and_live_telemetry_before_start(self):
        settings = copy.deepcopy(FIELD)
        settings.update(expectedStartMarker=0)
        settings["starts"][0].pop("figures")
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder) / "route.json"
            profile.write_text(json.dumps(settings), encoding="utf-8")
            panel = SoloPanel(profile)
            self.assertEqual(panel.start()[1], 409)
            for key, value in {
                "disarmed": True, "checks_pass": True, "battery": .7,
                "local_valid": True, "heading_valid": True, "camera_ready": True,
            }.items():
                panel.observe(key, value)
            self.assertEqual(panel.status()["state"], "ready")
            panel.observe("marker", 1)
            self.assertEqual(panel.status()["state"], "ready")
            with patch("solo_web.subprocess.Popen") as launch, patch("solo_web.Path.open"), \
                    patch("solo_web.Path.read_text", side_effect=FileNotFoundError):
                launch.return_value.poll.return_value = None
                self.assertEqual(panel.start()[1], 202)
                self.assertEqual(panel.start()[1], 409)
                self.assertEqual(panel.stop()[1], 202)
                self.assertEqual(panel.stop()[1], 202)
                launch.return_value.send_signal.assert_called_once()
            command = launch.call_args.args[0]
            profile.write_text(json.dumps({**settings, "height": 1.8}), encoding="utf-8")
            result = subprocess.run([sys.executable, command[2], str(profile),
                                     "--profile-sha256", command[-1]], capture_output=True)
            self.assertEqual(result.returncode, 2)


class AirborneStartTests(unittest.TestCase):
    def setUp(self):
        self.config = validate(AIRBORNE_FIELD)
        self.config["imageShape"] = (240, 320, 3)

    def run_start(self, marker, *, seen=None, fresh=True, offset=0):
        config = self.config
        node = config["startMarkers"][marker]
        x, y = [origin + index * config["step"] for origin, index in zip(config["origin"], node)]

        class Drone(FakeDrone):
            def __init__(self):
                super().__init__([frame()] * 100)
                self.local = SimpleNamespace(armed=False, x=.25, y=-.4, z=.38, yaw=.2)
                self.route = SimpleNamespace(armed=False, x=x + offset, y=y, z=0, yaw=0)

            def get_telemetry(self, frame_id, **kwargs):
                return self.local if frame_id == "map" else self.route

            def read_numpy(self, **kwargs):
                if not self.moves:
                    raise AssertionError("The camera must first be read after takeoff")
                return super().read_numpy(**kwargs)

            def navigate_wait(self, **kwargs):
                if kwargs["frame_id"] == "body":
                    self.moves.append(kwargs)
                    self.local.x += kwargs["x"]
                    self.local.y += kwargs["y"]
                    self.local.z += kwargs["z"]
                    self.route.z = kwargs["z"]
                    self.route.armed = self.local.armed = True
                    return
                self.pose = self.route
                return super().navigate_wait(**kwargs)

            def land(self, **kwargs):
                self.landings += 1
                self.local.z = .38
                self.route.z = 0
                self.local.armed = self.route.armed = False

        drone = Drone()

        def detect(_image):
            self.assertTrue(drone.moves, "Recognition must follow takeoff")
            return {"markers": [{"id": marker if seen is None else seen}],
                    "boxes": [], "observedAt": "sample"}

        self.drone = drone
        return run_mission(drone, config, detect, lambda state: None, clock=lambda: drone.now,
                           sleep=lambda seconds: setattr(drone, "now", drone.now + seconds),
                           route_pose_fresh=lambda since=None: fresh)

    def test_all_sixteen_starts_lift_vertically_and_complete_perimeter(self):
        perimeter = set(self.config["plans"][0]["search"][:-1])
        for marker in range(16):
            with self.subTest(marker=marker):
                result = self.run_start(marker)
                moves = self.drone.moves
                self.assertEqual((moves[0]["x"], moves[0]["y"], moves[0]["z"]), (0, 0, 1))
                self.assertEqual(moves[0]["frame_id"], "body")
                self.assertEqual(moves[0]["speed"], 0.3)
                self.assertTrue(all(move["frame_id"] == "aruco_map" for move in moves[1:]))
                self.assertEqual(sum(move["auto_arm"] for move in moves), 1)
                visited = {(round((move["x"] + 1.5) / self.config["step"]),
                            round((move["y"] + 1.5) / self.config["step"])) for move in moves[1:]}
                self.assertTrue(perimeter <= visited)
                self.assertEqual(result["markerId"], marker)
                self.assertEqual(self.drone.landings, 1)

    def test_unknown_marker_lands_before_horizontal_motion(self):
        with self.assertRaisesRegex(RuntimeError, "метка"):
            self.run_start(0, seen=42)
        self.assertEqual(len(self.drone.moves), 1)
        self.assertEqual(self.drone.landings, 1)

    def test_missing_localization_lands_before_horizontal_motion(self):
        with self.assertRaisesRegex(RuntimeError, "позиции ArUco"):
            self.run_start(0, fresh=False)
        self.assertEqual(len(self.drone.moves), 1)
        self.assertEqual(self.drone.landings, 1)

    def test_missing_map_coordinates_lands_before_horizontal_motion(self):
        with self.assertRaisesRegex(RuntimeError, "не вернул координаты"):
            self.run_start(3, offset=float("nan"))
        self.assertEqual(len(self.drone.moves), 1)
        self.assertEqual(self.drone.landings, 1)


if __name__ == "__main__":
    unittest.main()
