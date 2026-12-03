"""Read-only ArUco and two-color camera check for the ground checkpoint."""

import argparse
from datetime import datetime, timezone
import json
import re
import time


FIGURES = {0: "Квадрат", 42: "Прямоугольник", 48: "Трапеция", 6: "Ромб"}


def color_sample(value):
    match = re.fullmatch(r"([^=]+)=#?([0-9a-fA-F]{6})", value)
    if not match:
        raise argparse.ArgumentTypeError("Укажите название цвета и HEX, например красный=eb3831.")
    name, code = match.groups()
    return name, tuple(bytes.fromhex(code))[::-1]


def build_detector(dictionary, samples):
    import cv2
    import numpy as np

    dictionary_id = getattr(cv2.aruco, dictionary, None) if dictionary.startswith("DICT_") else None
    if not isinstance(dictionary_id, int):
        raise ValueError(f"Неизвестный словарь ArUco: {dictionary}")
    marker_dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detect_markers = cv2.aruco.ArucoDetector(marker_dictionary).detectMarkers
    else:
        def detect_markers(gray):
            return cv2.aruco.detectMarkers(gray, marker_dictionary)
    colors = cv2.cvtColor(np.array([[sample for _, sample in samples]], dtype=np.uint8),
                          cv2.COLOR_BGR2HSV)[0].astype(np.int16)
    if any(saturation < 65 or brightness < 50 for _, saturation, brightness in colors):
        raise ValueError("Нужны два различимых насыщенных цветовых образца.")
    if min(abs(int(colors[0][0]) - int(colors[1][0])), 180 - abs(int(colors[0][0]) - int(colors[1][0]))) <= 20:
        raise ValueError("Цветовые образцы слишком близки по оттенку.")
    kernel = np.ones((3, 3), dtype=np.uint8)

    def detect(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, ids, _ = detect_markers(gray)
        stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        markers = [] if ids is None else [
            {"id": marker, "figure": FIGURES.get(marker)}
            for marker in sorted({int(item) for item in ids.flatten()})
        ]
        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
        boxes = []
        min_area = max(25, width * height * 0.001)
        for (name, _), (hue, saturation, brightness) in zip(samples, colors):
            hue_delta = np.abs(hsv[:, :, 0] - hue)
            mask = ((np.minimum(hue_delta, 180 - hue_delta) <= 10)
                    & (hsv[:, :, 1] >= max(65, saturation // 2))
                    & (hsv[:, :, 2] >= max(50, brightness // 3)))
            clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            count, components, stats, centers = cv2.connectedComponentsWithStats(clean, connectivity=8)
            candidates = []
            for i in range(1, count):
                left, top, w, h, area = stats[i]
                if not min_area <= area <= width * height * 0.45:
                    continue
                contour = cv2.findNonZero((components[top:top + h, left:left + w] == i).astype(np.uint8))
                (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
                filled = area / ((rw + 1) * (rh + 1))
                if min(rw, rh) > 0 and max(rw, rh) / min(rw, rh) <= 3.0 and filled >= 0.72:
                    candidates.append(i)
            if candidates:
                largest = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
                x, y = centers[largest]
                boxes.append({"color": name, "pixelX": round(float(x)), "pixelY": round(float(y))})
        return {"observedAt": stamp, "markers": markers, "boxes": boxes}

    return detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dictionary", required=True, help="Словарь ArUco, подтверждённый на площадке")
    parser.add_argument("--colors", nargs=2, type=color_sample, required=True, metavar=("ЦВЕТ_А", "ЦВЕТ_Б"))
    parser.add_argument("--image", help="Проверить сохранённый кадр без ROS")
    parser.add_argument("--camera-topic", default="/camera_1/image_raw")
    options = parser.parse_args()
    try:
        detect = build_detector(options.dictionary, options.colors)
    except ValueError as error:
        parser.error(str(error))

    if options.image:
        import cv2
        import numpy as np

        with open(options.image, "rb") as source:
            frame = cv2.imdecode(np.frombuffer(source.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            parser.error("Не удалось прочитать изображение.")
        print(json.dumps(detect(frame), ensure_ascii=False))
        return

    import rclpy
    from cv_bridge import CvBridge, CvBridgeError
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("mission_ground_vision")
    publisher = node.create_publisher(String, "/mission/ground_vision", qos_profile_sensor_data)
    bridge = CvBridge()
    next_frame_at = 0.0
    last_signature = None

    def observe(message):
        nonlocal next_frame_at, last_signature
        now = time.monotonic()
        if now < next_frame_at:
            return
        next_frame_at = now + 0.4
        try:
            result = detect(bridge.imgmsg_to_cv2(message, desired_encoding="bgr8"))
        except CvBridgeError as error:
            node.get_logger().warning(str(error), throttle_duration_sec=5)
            return
        publisher.publish(String(data=json.dumps(result, ensure_ascii=False)))
        signature = tuple(item["id"] for item in result["markers"]), tuple(item["color"] for item in result["boxes"])
        if signature != last_signature:
            last_signature = signature
            print(json.dumps(result, ensure_ascii=False), flush=True)

    node.create_subscription(Image, options.camera_topic, observe, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
