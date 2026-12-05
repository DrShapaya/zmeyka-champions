"""Start and supervise the configured solo mission from the team panel."""

import json
from hashlib import sha256
from math import dist, isfinite
import os
from pathlib import Path
import tempfile
import signal
import subprocess
import sys
from threading import Lock
from time import monotonic
from uuid import uuid4


class SoloPanel:
    def __init__(self, profile, pose_topic="/aruco/loc/pose_cov"):
        self.profile = profile
        self.pose_topic = pose_topic
        self.lock = Lock()
        self.process = None
        self.stop_requested = False
        self.run_log = None
        self.samples = {}
        self.run_ground_z = None
        self.route = None
        self.profile_error = "Не загружен полётный профиль площадки."
        if profile is not None:
            from solo_mission import mission_detector, validate, world
            try:
                data = profile.read_bytes()
                raw = json.loads(data.decode("utf-8"))
                mission = validate(raw)
                plan = mission["plans"][0]
                if (raw.get("example", False) or any(item["figures"] for item in mission["plans"])
                    or (not mission["acquireAfterTakeoff"] and
                        (len(mission["plans"]) != 1 or mission["expectedStartMarker"] is None))):
                    raise ValueError("Нужен проверенный маршрут поиска с определением стартовой метки и без фигуры.")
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
                    "airborne_acquisition": mission["acquireAfterTakeoff"],
                    "height": mission["height"],
                    "start_markers": list(mission["startMarkers"]),
                }
            except (OSError, KeyError, TypeError, ValueError) as error:
                self.profile_error = str(error)

    def observe(self, key, value):
        with self.lock:
            self.samples[key] = (monotonic(), value)

    def observe_camera(self, route, marker):
        with self.lock:
            if self.route is route:
                self.samples["marker"] = (monotonic(), marker)

    def configure(self, raw):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return {"message": "Сначала завершите текущий полёт."}, 409
            if self.profile is None:
                return {"message": "На борту не настроен путь полётного профиля."}, 409
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json",
                                                 dir=self.profile.parent, delete=False) as output:
                    temporary = Path(output.name)
                    json.dump(raw, output, ensure_ascii=False, allow_nan=False)
                candidate = SoloPanel(temporary)
                if candidate.route is None:
                    return {"message": candidate.profile_error}, 400
                os.replace(temporary, self.profile)
                self.route = candidate.route
                self.samples.pop("marker", None)
                self.process = None
                self.run_log = None
                self.stop_requested = False
                return {"state": "configured", "message": "Маршрут сохранён на борту.",
                        "profileDigest": self.route["digest"]}, 200
            except (OSError, ValueError, TypeError, KeyError) as error:
                return {"message": str(error)}, 400
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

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
        if self.route["airborne_acquisition"]:
            return None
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
            return {**self._status(), "profileDigest": self.route["digest"] if self.route else None}

    def _status(self):
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                message = "Посадка запрошена." if self.stop_requested else "Одиночный сценарий выполняется."
                if self.run_log is not None and not self.stop_requested:
                    try:
                        record = json.loads(self.run_log.read_text(encoding="utf-8").splitlines()[-1])
                        message = (f"{record['phase']} · метка {record.get('markerId', '—')}"
                                   f" · коробки {len(record.get('boxObservations', []))}/2")
                    except (OSError, ValueError, IndexError, KeyError):
                        pass
                return {"state": "running", "message": message}
            if self.stop_requested or code != 0:
                message = "Сценарий прерван. Проверьте посадку и состояние моторов."
            else:
                message = "Сценарий подтвердил посадку и разоружение."
            disarmed = self.samples.get("disarmed")
            landed = bool(code == 0 and not self.stop_requested)
            if not landed and disarmed and disarmed[1] is True and monotonic() - disarmed[0] <= 2:
                # The failed run may have landed, but disarming alone cannot confirm touchdown.
                landed_sample = self.samples.get("landed")
                landed = bool(landed_sample and landed_sample[1] is True and monotonic() - landed_sample[0] <= 2)
                local_z = self.samples.get("local_z")
                if local_z and self.run_ground_z is not None and monotonic() - local_z[0] <= 2:
                    landed = landed or abs(local_z[1] - self.run_ground_z) <= 0.15
                if not landed and self.run_log:
                    try:
                        record = json.loads(self.run_log.read_text(encoding="utf-8").splitlines()[-1])
                        landed = record.get("landed") is True
                    except (OSError, ValueError, IndexError):
                        pass
            return {"state": "finished", "message": message, "code": code, "landed": landed,
                    "ready": self.readiness() is None}
        reason = self.readiness()
        if reason:
            return {"state": "blocked", "message": reason}
        if self.route["airborne_acquisition"]:
            return {"state": "ready", "message":
                    f"Подъём {self.route['height']:g} м, чтение метки под дроном, полный облёт и посадка."}
        return {"state": "ready", "message": f"Стартовая метка {self.route['marker']}. Узлов маршрута: {self.route['points']}."}

    def start(self, expected_digest=None):
        with self.lock:
            if expected_digest is not None and (self.route is None or self.route["digest"] != expected_digest):
                return {"state": "blocked", "message": "Маршрут изменился. Загрузите задание заново."}, 409
            if self.process is not None and self.process.poll() is None:
                return self._status(), 409
            reason = self.readiness()
            if reason:
                return {"state": "blocked", "message": reason}, 409
            z_sample = self.samples.get("local_z")
            self.run_ground_z = z_sample[1] if z_sample and monotonic() - z_sample[0] <= 2 else None
            program = Path(__file__).with_name("solo_mission.py")
            output = program.with_name("panel-solo.log")
            self.run_log = program.with_name(f"panel-solo-{uuid4().hex}.jsonl")
            env = dict(os.environ)
            env["PYTHONPATH"] = "/usr/lib/python3/dist-packages" + os.pathsep + env.get("PYTHONPATH", "")
            try:
                with output.open("w", encoding="utf-8") as log:
                    self.process = subprocess.Popen(
                        [sys.executable, "-u", str(program), str(self.profile), "--flight",
                         "--log", str(self.run_log),
                         "--pose-topic", self.pose_topic,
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
