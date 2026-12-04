"""Start and supervise the configured solo mission from the team panel."""

import json
from hashlib import sha256
from math import dist, isfinite
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Lock
from time import monotonic


class SoloPanel:
    def __init__(self, profile):
        self.profile = profile
        self.lock = Lock()
        self.process = None
        self.stop_requested = False
        self.samples = {}
        self.route = None
        self.profile_error = "Не загружен полётный профиль площадки."
        if profile is not None:
            from solo_mission import mission_detector, validate, world
            try:
                data = profile.read_bytes()
                raw = json.loads(data.decode("utf-8"))
                mission = validate(raw)
                plan = mission["plans"][0]
                if (raw.get("example", False) or len(mission["plans"]) != 1
                    or plan["figures"] or mission["expectedStartMarker"] is None):
                    raise ValueError("Нужен один проверенный маршрут поиска со стартовой меткой и без фигуры.")
                mission_detector(mission)
                self.route = {
                    "marker": mission["expectedStartMarker"],
                    "start": world(mission, plan["search"][0]),
                    "tolerance": min(0.15, mission["step"] / 4),
                    "points": len(plan["search"]),
                    "frame": mission["navigationFrame"],
                    "dictionary": mission["dictionary"],
                    "image_shape": mission["imageShape"],
                    "digest": sha256(data).hexdigest(),
                }
            except (OSError, KeyError, TypeError, ValueError) as error:
                self.profile_error = str(error)

    def observe(self, key, value):
        with self.lock:
            self.samples[key] = (monotonic(), value)

    def readiness(self):
        if self.route is None:
            return self.profile_error
        now = monotonic()

        def fresh(key):
            sample = self.samples.get(key)
            return sample[1] if sample and now - sample[0] <= 2.0 else None

        if fresh("disarmed") is not True:
            return "PX4 не подтвердил, что моторы разоружены."
        if fresh("checks_pass") is not True:
            return "Предполётная проверка PX4 не пройдена."
        battery = fresh("battery")
        if battery is None or not isfinite(battery) or not 0.4 <= battery <= 1:
            return "Нужны свежие данные о заряде не ниже 40%."
        if fresh("local_valid") is not True:
            return "PX4 не подтвердил локальную позицию."
        pose = fresh("pose")
        if pose is None or pose[0] != self.route["frame"]:
            return "Нет свежей позиции в системе координат маршрута."
        if not dist(pose[1:], self.route["start"]) <= self.route["tolerance"]:
            return "Обрик не на стартовой точке маршрута."
        if fresh("marker") != self.route["marker"]:
            return f"Камера ещё не подтвердила стартовую метку {self.route['marker']}."
        return None

    def status(self):
        with self.lock:
            return self._status()

    def _status(self):
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                message = "Посадка запрошена." if self.stop_requested else "Одиночный сценарий выполняется."
                return {"state": "running", "message": message}
            if self.stop_requested or code != 0:
                message = "Сценарий прерван. Проверьте посадку и состояние моторов."
            else:
                message = "Сценарий подтвердил посадку и разоружение."
            return {"state": "finished", "message": message, "code": code, "ready": self.readiness() is None}
        reason = self.readiness()
        if reason:
            return {"state": "blocked", "message": reason}
        return {"state": "ready", "message": f"Стартовая метка {self.route['marker']}. Узлов маршрута: {self.route['points']}."}

    def start(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return self._status(), 409
            reason = self.readiness()
            if reason:
                return {"state": "blocked", "message": reason}, 409
            program = Path(__file__).with_name("solo_mission.py")
            output = program.with_name("panel-solo.log")
            env = dict(os.environ)
            env["PYTHONPATH"] = "/usr/lib/python3/dist-packages" + os.pathsep + env.get("PYTHONPATH", "")
            try:
                with output.open("w", encoding="utf-8") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-u", str(program), str(self.profile), "--flight",
                         "--profile-sha256", self.route["digest"]],
                        cwd=program.parent, env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                    self.stop_requested = False
            except OSError as error:
                return {"state": "blocked", "message": str(error)}, 502
            return self._status(), 202

    def stop(self):
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return self._status(), 409
            if not self.stop_requested:
                try:
                    self.process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    return self._status(), 409
                self.stop_requested = True
            return self._status(), 202
