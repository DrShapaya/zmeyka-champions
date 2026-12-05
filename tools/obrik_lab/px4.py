"""MAVSDK flight and OpenCV camera adapters for the survey mission."""

import asyncio
from math import hypot, isfinite, sqrt
from threading import Event, Thread
from time import monotonic

import cv2
from mavsdk_grpc import System
from mavsdk_grpc.offboard import PositionNedYaw
from mavsdk_grpc.telemetry import FlightMode, LandedState

from vision import Pose


class Camera:
    def __init__(self, index, vision):
        self.index = int(index)
        self.vision = vision
        self.stop = Event()
        self.worker = Thread(target=self._capture, name="survey-camera", daemon=True)
        self.sample = None
        self.error = None

    async def __aenter__(self):
        self.worker.start()
        try:
            self.vision.check_frame(await self.read())
        except BaseException:
            self.stop.set()
            raise
        return self

    async def __aexit__(self, *_):
        self.stop.set()
        await asyncio.to_thread(self.worker.join, 1)

    def _capture(self):
        capture = None
        try:
            capture = cv2.VideoCapture(self.index)
            if not capture.isOpened():
                raise RuntimeError(f"Camera {self.index} did not open")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.vision.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.vision.height)
            while not self.stop.is_set():
                ok, frame = capture.read()
                if ok:
                    self.sample = (monotonic(), frame)
                else:
                    self.stop.wait(0.03)
        except Exception as error:
            self.error = error
        finally:
            if capture is not None:
                capture.release()

    async def read(self):
        after = monotonic()
        while monotonic() - after < 3:
            if self.error is not None:
                raise RuntimeError(f"Camera error: {self.error}")
            sample = self.sample
            if sample is not None and sample[0] > after:
                return sample[1]
            await asyncio.sleep(0.02)
        raise RuntimeError("No fresh camera frame in 3 seconds")


class Px4:
    def __init__(self, config, survey):
        self.survey = survey
        self.vehicle = System()
        self.address = config["mavlink_address"]
        self.min_battery = float(config["min_battery_percent"])
        self.waypoint_timeout = float(config["waypoint_timeout_s"])
        self.landing_timeout = float(config["landing_timeout_s"])
        if (not 0 < self.min_battery <= 100
                or not all(isfinite(x) and x > 0 for x in (self.waypoint_timeout, self.landing_timeout))):
            raise ValueError("Invalid PX4 battery threshold or timeouts")
        self.samples = {}
        self.tasks = []
        self.origin = None
        self.arm_attempted = False
        self.lift_requested = False

    async def __aenter__(self):
        await self._command(self.vehicle.connect(system_address=self.address), "MAVSDK startup", 15)
        self._subscribe("link", self.vehicle.core.connection_state())
        try:
            await self._wait(lambda: self._connected(), 12, "MAVLink heartbeat")
            telemetry = self.vehicle.telemetry
            self._subscribe("position", telemetry.position_velocity_ned())
            self._subscribe("attitude", telemetry.attitude_euler())
            self._subscribe("health", telemetry.health())
            self._subscribe("mode", telemetry.flight_mode())
            self._subscribe("landed", telemetry.landed_state())
            self._subscribe("armed", telemetry.armed())
            self._subscribe("battery", telemetry.battery())
            await self._command(telemetry.set_rate_position_velocity_ned(10), "local position rate")
            await self._command(telemetry.set_rate_attitude_euler(10), "attitude rate")
            await self._wait(self._ready, 15, "disarmed PX4 on the ground with valid local position")
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *_):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def _subscribe(self, name, stream):
        async def watch():
            async for value in stream:
                self.samples[name] = (monotonic(), value)

        self.tasks.append(asyncio.create_task(watch(), name=name))

    def _value(self, name, max_age=None):
        sample = self.samples.get(name)
        if sample is None or (max_age is not None and monotonic() - sample[0] > max_age):
            return None
        return sample[1]

    def _connected(self):
        link = self._value("link")
        return link is not None and link.is_connected

    async def _wait(self, check, timeout, description):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            for task in self.tasks:
                if task.done():
                    raise RuntimeError(f"Telemetry stream stopped: {task.get_name()}") from task.exception()
            if check():
                return
            await asyncio.sleep(0.05)
        raise RuntimeError(f"Timed out waiting for {description}")

    @staticmethod
    async def _command(awaitable, description, timeout=5):
        try:
            return await asyncio.wait_for(awaitable, timeout)
        except TimeoutError as error:
            raise RuntimeError(f"Timed out sending {description}") from error

    def _ready(self):
        health = self._value("health")
        return (
            self._connected() and health is not None and health.is_armable and health.is_local_position_ok
            and self._on_ground() and self._value("mode", 3) is not None
            and self._value("position", 1) is not None
            and self._value("attitude", 1) is not None and self._value("battery", 5) is not None
        )

    def _check_battery(self):
        battery = self._value("battery", 5)
        if battery is None or not isfinite(battery.remaining_percent):
            raise RuntimeError("Battery state is unavailable")
        if battery.remaining_percent < self.min_battery:
            raise RuntimeError(f"Battery below {self.min_battery:g}%")

    async def takeoff(self, altitude):
        if not self._ready():
            raise RuntimeError("PX4 is no longer ready for takeoff")
        self._check_battery()
        position = self._value("position", 1).position
        yaw = self._value("attitude", 1).yaw_deg
        self.origin = (position.north_m, position.east_m, position.down_m)
        if not all(map(isfinite, (*self.origin, yaw))):
            raise RuntimeError("Initial position or yaw is invalid")
        await self._command(self.vehicle.offboard.set_position_ned(PositionNedYaw(*self.origin, yaw)),
                            "initial position setpoint")
        await asyncio.sleep(1.2)
        if not self._ready():
            raise RuntimeError("PX4 lost takeoff readiness while priming Offboard")
        self._check_battery()
        self.arm_attempted = True
        await self._command(self.vehicle.action.arm(), "arm")
        await self._wait(lambda: self._value("armed", 3) is True, 5, "confirmed arming")
        await self._command(self.vehicle.offboard.start(), "start Offboard")
        await self._wait(lambda: self._value("mode", 3) == FlightMode.OFFBOARD, 5, "Offboard mode")
        self.lift_requested = True
        await self.goto((0, 0), altitude)

    def pose(self):
        if not self._connected() or self._value("mode", 3) != FlightMode.OFFBOARD:
            raise RuntimeError("MAVLink disconnected or PX4 left Offboard mode")
        self._check_battery()
        health = self._value("health")
        sample = self._value("position", 1)
        attitude = self._value("attitude", 1)
        if health is None or not health.is_local_position_ok or sample is None or attitude is None:
            raise RuntimeError("Local position or attitude lost")
        position = sample.position
        n0, e0, d0 = self.origin
        pose = Pose(position.north_m - n0, position.east_m - e0, d0 - position.down_m,
                    attitude.roll_deg, attitude.pitch_deg, attitude.yaw_deg)
        if not all(map(isfinite, (pose.north, pose.east, pose.height, pose.roll, pose.pitch, pose.yaw))):
            raise RuntimeError("Non-finite local position or attitude")
        for value, lower, upper in zip(pose.xy, self.survey.lower, self.survey.upper):
            if not lower - 0.3 <= value <= upper + 0.3:
                raise RuntimeError("PX4 reports the drone outside the survey area")
        return pose

    async def goto(self, target, altitude):
        if not self.survey.contains(target) or altitude != self.survey.altitude:
            raise ValueError("Waypoint is outside the configured survey")
        self.pose()
        n0, e0, d0 = self.origin
        n, e = target
        await self._command(self.vehicle.offboard.set_position_ned(PositionNedYaw(n0 + n, e0 + e, d0 - altitude, 0)),
                            "waypoint setpoint")
        stable_since = None

        def arrived():
            nonlocal stable_since
            pose = self.pose()
            velocity = self._value("position", 1).velocity
            speed = sqrt(velocity.north_m_s ** 2 + velocity.east_m_s ** 2 + velocity.down_m_s ** 2)
            yaw_error = abs((pose.yaw + 180) % 360 - 180)
            close = (
                hypot(pose.north - n, pose.east - e) <= self.survey.position_tolerance
                and abs(pose.height - altitude) <= self.survey.altitude_tolerance
                and speed < 0.25 and yaw_error < 6 and max(abs(pose.roll), abs(pose.pitch)) < 8
            )
            if not close:
                stable_since = None
                return False
            now = monotonic()
            if stable_since is None:
                stable_since = now
            return now - stable_since >= 0.25

        await self._wait(arrived, self.waypoint_timeout, f"stable position at {target}")

    async def land(self):
        if not self.arm_attempted:
            return False
        if not self.lift_requested:
            if self._connected() and self._value("landed", 3) == LandedState.ON_GROUND:
                await self._command(self.vehicle.action.disarm(), "disarm on ground")
            return False

        mode = self._value("mode", 3)
        if not self._connected():
            raise RuntimeError("MAVLink disconnected before landing confirmation")
        if not self._on_ground():
            if mode == FlightMode.OFFBOARD:
                await self._command(self.vehicle.action.land(), "land")
            elif mode != FlightMode.LAND:
                raise RuntimeError(f"PX4 selected {mode}; landing unconfirmed")
        await self._wait(self._on_ground, self.landing_timeout, "PX4 touchdown and disarm")
        return True

    def _on_ground(self):
        return (self._connected() and self._value("landed", 3) == LandedState.ON_GROUND
                and self._value("armed", 3) is False)
