"""Bridge ROS camera frames and ground recognition to the team panel over SSH."""

import argparse
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Lock, Thread
from time import monotonic
from uuid import UUID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18092)
    parser.add_argument("--duration", type=int, default=45)
    parser.add_argument("--camera-topic", default="/camera_1/image_raw")
    parser.add_argument("--solo-config", type=Path)
    parser.add_argument("--pose-topic", default="/aruco/loc/pose_cov")
    options = parser.parse_args()
    if not 1 <= options.duration <= 60:
        parser.error("--duration must be from 1 to 60 seconds")

    # OpenCV and cv_bridge on the board are built against the Ubuntu NumPy.
    sys.path.insert(0, "/usr/lib/python3/dist-packages")
    import cv2
    from cv_bridge import CvBridge, CvBridgeError
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from px4_msgs.msg import BatteryStatus, VehicleLandDetected, VehicleLocalPosition, VehicleStatus
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from solo_web import SoloPanel
    import config
    from vision.box_detector import BoxDetector, detect_all_aruco_markers

    detector = BoxDetector()
    bridge = CvBridge()
    solo = SoloPanel(options.solo_config.resolve() if options.solo_config else None, options.pose_topic)
    votes = deque(maxlen=config.BOX_VOTE_WINDOW)
    found = set()
    markers = {}
    lock = Lock()
    result = {"state": "idle"}
    images = {}
    deadline = 0.0
    next_frame = 0.0
    log_path = Path(__file__).with_name("panel-live.log")

    def snapshot(frame):
        height, width = frame.shape[:2]
        if max(width, height) > 480:
            scale = 480 / max(width, height)
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                               interpolation=cv2.INTER_AREA)
        encoded, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 58])
        if not encoded:
            raise ValueError("JPEG encoding failed")
        return jpeg.tobytes()

    def on_image(message):
        nonlocal next_frame, result
        now = monotonic()
        if now < next_frame:
            return
        with lock:
            run = deadline if result["state"] == "running" else None
        next_frame = now + (0.25 if run else 0.6)
        try:
            frame = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            raw = snapshot(frame)
        except (CvBridgeError, cv2.error, ValueError) as error:
            node.get_logger().warning(str(error), throttle_duration_sec=5)
            return
        with lock:
            images["snapshot"] = (now, raw)
        route = solo.route
        if run is None and route is None:
            return

        if route is not None and not route["airborne_acquisition"]:
            camera_ready = frame.shape == route["image_shape"]
            corner_ids = set()
            if camera_ready:
                corner_ids = {
                    marker.marker_id for marker in detect_all_aruco_markers(frame, [route["dictionary"]])
                    if marker.figure_name
                }
            solo.observe_camera(route, next(iter(corner_ids)) if len(corner_ids) == 1 else None)
        if run is None:
            return
        aruco = detect_all_aruco_markers(frame)
        boxes = detector.detect(frame, predetected_aruco=aruco)
        annotated = snapshot(detector.annotate_frame(frame, boxes, aruco))
        colors = {box.color for box in boxes}
        with lock:
            if result["state"] != "running" or deadline != run:
                return
            votes.append(colors)
            counts = Counter(color for frame_colors in votes for color in frame_colors)
            found.update(color for color, count in counts.items() if count >= config.BOX_VOTE_MIN_HITS)
            markers.update({marker.marker_id: marker.figure_name for marker in aruco})
            result = {
                "state": "running",
                "runId": result["runId"],
                "frames": result["frames"] + 1,
                "boxes": [color for color in detector.active_colors if color in found],
                "markers": [{"id": marker, "figure": markers[marker]} for marker in sorted(markers)],
            }
            images["frame"] = (now, annotated)

    def finish_check():
        nonlocal result
        with lock:
            if result["state"] != "running" or monotonic() < deadline:
                return
            result = {**result, "state": "done" if result["frames"] else "error"}
            if not result["frames"]:
                result["error"] = "Камера не вернула кадры."
            completed = result
        log_path.write_text(json.dumps(completed, ensure_ascii=False) + "\n", encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def authorized(self):
            if self.headers.get("X-Camera-Check") != "1":
                self.send_error(403)
                return False
            return True

        def do_POST(self):
            nonlocal deadline, result
            if self.path == "/solo/profile":
                if not self.flight_authorized():
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 65536:
                        raise ValueError("Профиль должен занимать от 1 до 65536 байт")
                    raw = json.loads(self.rfile.read(size))
                    if not isinstance(raw, dict):
                        raise ValueError("Нужен JSON-объект профиля")
                    body, code = solo.configure(raw)
                except (ValueError, TypeError) as error:
                    body, code = {"message": str(error)}, 400
                self.send_json(body, code)
                return
            if self.path in ("/solo/start", "/solo/stop"):
                if self.flight_authorized():
                    if self.path == "/solo/start":
                        body, code = solo.start(self.headers.get("X-Profile-SHA256"))
                    else:
                        body, code = solo.stop()
                    self.send_json(body, code)
                return
            if self.path != "/check":
                self.send_error(404)
                return
            if not self.authorized():
                return
            try:
                run_id = str(UUID(self.headers.get("X-Camera-Run", "")))
            except ValueError:
                self.send_error(400)
                return
            with lock:
                if result.get("runId") == run_id:
                    accepted = 200
                elif result["state"] == "running":
                    accepted = 409
                else:
                    votes.clear()
                    found.clear()
                    markers.clear()
                    images.pop("frame", None)
                    result = {"state": "running", "runId": run_id, "frames": 0, "boxes": [], "markers": []}
                    deadline = monotonic() + options.duration
                    accepted = 202
                status = result
            self.send_json(status, accepted)

        def do_GET(self):
            if self.path == "/solo/status":
                if self.flight_authorized():
                    self.send_json(solo.status(), 200)
                return
            if not self.authorized():
                return
            if self.path == "/check":
                with lock:
                    status = result
                self.send_json(status, 200)
                return
            if self.path not in ("/snapshot", "/frame"):
                self.send_error(404)
                return
            with lock:
                image = images.get(self.path[1:])
            if image is None or monotonic() - image[0] > 4:
                self.send_response(204)
                self.end_headers()
                return
            self.send_body(image[1], 200, "image/jpeg")

        def flight_authorized(self):
            if self.headers.get("X-Flight-Control") != "1":
                self.send_error(403)
                return False
            return True

        def send_json(self, data, status):
            self.send_body(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                           status, "application/json; charset=utf-8")

        def send_body(self, body, status, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, _format, *_args):
            pass

    rclpy.init()
    node = rclpy.create_node("team_ground_vision_web")
    node.create_subscription(Image, options.camera_topic, on_image, qos_profile_sensor_data)
    if solo.profile is not None:
        def position(message):
            point = message.pose.pose.position
            solo.observe("pose", (message.header.frame_id, point.x, point.y))

        def vehicle(message):
            solo.observe("disarmed", message.arming_state == VehicleStatus.ARMING_STATE_DISARMED)
            solo.observe("checks_pass", message.pre_flight_checks_pass)

        node.create_subscription(PoseWithCovarianceStamped, options.pose_topic, position, qos_profile_sensor_data)
        node.create_subscription(VehicleStatus, "/fmu/out/vehicle_status", vehicle, qos_profile_sensor_data)
        node.create_subscription(VehicleLandDetected, "/fmu/out/vehicle_land_detected",
                                 lambda msg: solo.observe("landed", msg.landed), qos_profile_sensor_data)
        node.create_subscription(BatteryStatus, "/fmu/out/battery_status",
                                 lambda msg: solo.observe("battery", float(msg.remaining)), qos_profile_sensor_data)
        def local_position(message):
            solo.observe("local_valid", message.xy_valid and message.z_valid)
            if message.z_valid:
                solo.observe("local_z", float(message.z))

        node.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position",
                                 local_position, qos_profile_sensor_data)
    node.create_timer(0.25, finish_check)
    try:
        with ThreadingHTTPServer(("127.0.0.1", options.port), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            print(f"Ground vision bridge at 127.0.0.1:{options.port} ({options.camera_topic})", flush=True)
            try:
                rclpy.spin(node)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass
            finally:
                server.shutdown()
                thread.join()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
