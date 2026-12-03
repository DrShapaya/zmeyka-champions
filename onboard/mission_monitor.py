"""Read-only HTTP bridge for the Obrik's ROS 2 monitoring data."""

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--pose-topic", default="/aruco/loc/pose_cov")
    options = parser.parse_args()
    lock = threading.Lock()
    latest = {"pose": None, "mission": None, "groundVision": None}

    def remember(key, value):
        with lock:
            latest[key] = (time.monotonic(), value)

    def on_pose(message):
        point = message.pose.pose.position
        if all(math.isfinite(value) for value in (point.x, point.y, point.z)):
            remember("pose", {"x": point.x, "y": point.y, "z": point.z,
                              "frame": message.header.frame_id})

    def on_json(key, message):
        if len(message.data) > 16000:
            return
        try:
            value = json.loads(message.data)
            if isinstance(value, dict):
                json.dumps(value, allow_nan=False)
                remember(key, value)
        except ValueError:
            pass

    class MonitorHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/api/mission":
                self.send_error(404)
                return
            now = time.monotonic()
            with lock:
                # Retain no stale position or mission message after the source stops.
                data = {key: item[1] if item and now - item[0] <= 2 else None
                        for key, item in latest.items()}
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format, *_args):
            pass

    rclpy.init()
    node = rclpy.create_node("mission_monitor")
    node.create_subscription(PoseWithCovarianceStamped, options.pose_topic, on_pose,
                             qos_profile_sensor_data)
    node.create_subscription(String, "/mission/monitor",
                             lambda message: on_json("mission", message), qos_profile_sensor_data)
    node.create_subscription(String, "/mission/ground_vision",
                             lambda message: on_json("groundVision", message), qos_profile_sensor_data)
    try:
        with ThreadingHTTPServer((options.bind, options.port), MonitorHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                node.get_logger().info(f"Read-only monitor at {options.bind}:{options.port}")
                rclpy.spin(node)
            except KeyboardInterrupt:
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
