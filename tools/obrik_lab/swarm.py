"""Очная «Змейка» ТУСУР. Логика миссии и локальный стенд."""

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import hypot
from pathlib import Path
from threading import Thread
from time import sleep

import cv2
import numpy as np


FIGURES = {
    0: ("Квадрат", (0, 2, 10, 8, 0)),
    3: ("Прямоугольник", (0, 3, 11, 8, 0)),
    12: ("Трапеция", (0, 3, 9, 8, 0)),
    15: ("Ромб", (1, 6, 9, 4, 1)),
}
COLORS = {
    "синий": ((95, 90, 60), (135, 255, 255), (230, 80, 20)),
    "зелёный": ((40, 90, 60), (85, 255, 255), (30, 190, 30)),
}
RADIO_HZ = 5
ASSEMBLY_LIMIT_S = 180
FLIGHT_LIMIT_S = 600


def adjacent(a, b):
    ar, ac = divmod(a, 4)
    br, bc = divmod(b, 4)
    return max(abs(ar - br), abs(ac - bc)) == 1


NEIGHBORS = {node: [other for other in range(16) if adjacent(node, other)] for node in range(16)}


def advance(chain, target):
    if target in chain or not adjacent(chain[0], target):
        return None
    r, c = divmod(target, 4)
    pr, pc = divmod(chain[0], 4)
    for a, b in zip(chain, chain[1:]):
        ar, ac = divmod(a, 4)
        br, bc = divmod(b, 4)
        # Two opposing diagonals would intersect during one move.
        if ar + br == r + pr and ac + bc == c + pc:
            return None
    return (target, *chain[:-1])


def contour(corners):
    route = [corners[0]]
    for start, end in zip(corners, corners[1:]):
        row, col = divmod(start, 4)
        end_row, end_col = divmod(end, 4)
        dr, dc = end_row - row, end_col - col
        count = max(abs(dr), abs(dc))
        if count == 0 or (dr and dc and abs(dr) != abs(dc)):
            raise ValueError(f"Недопустимый сегмент фигуры {start} → {end}")
        route.extend((row + i * (dr // count)) * 4 + col + i * (dc // count)
                     for i in range(1, count + 1))
    return route


def can_follow(chain, route):
    for node in route:
        chain = advance(chain, node)
        if chain is None:
            return False
    return True


def find_route(chain, target, continuation=()):
    queue = deque([(chain, ())])
    visited = {chain}
    while queue:
        positions, route = queue.popleft()
        if positions[0] == target and can_follow(positions, continuation):
            return route
        for node in NEIGHBORS[positions[0]]:
            next_positions = advance(positions, node)
            if next_positions is not None and next_positions not in visited:
                visited.add(next_positions)
                queue.append((next_positions, (*route, node)))
    raise RuntimeError(f"Нет прохода к узлу {target}")


class TableCamera:
    def __init__(self, apples):
        self.apples = apples
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(self.dictionary)

    def observe(self, node):
        image = np.full((220, 320, 3), 240, np.uint8)
        marker = cv2.aruco.generateImageMarker(self.dictionary, node, 100)
        image[50:150, 40:140] = marker[..., None]
        if node in self.apples:
            cv2.rectangle(image, (208, 76), (266, 136), COLORS[self.apples[node]][2], -1)
        _, ids, _ = self.detector.detectMarkers(image)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        found = [color for color, (low, high, _) in COLORS.items()
                 if cv2.countNonZero(cv2.inRange(hsv, low, high)) > 250]
        return (int(ids[0, 0]) if ids is not None and len(ids) == 1 else None), found


@dataclass
class Drone:
    node: int
    airborne: bool = False


class SwarmDemo:
    def __init__(self, corner, apple_count=2, tick=0.0, spacing=1.0, height=1.4):
        if not 0 < height <= 4 or not 0 < spacing:
            raise ValueError("Высота должна быть в пределах 0–4 м, шаг сетки положительный")
        # Mirror only the initial layout. Figure coordinates stay fixed on the field.
        def place(node):
            row, col = divmod(node, 4)
            return (3 - row if corner >= 12 else row) * 4 + (3 - col if corner % 4 else col)

        self.drones = {i: Drone(place(node)) for i, node in enumerate((0, 2, 1))}
        self.camera = TableCamera(dict(zip((place(3), place(7)), tuple(COLORS)[:apple_count])))
        self.first_steps = tuple(map(place, (1, 2, 3, 7)))
        self.spacing, self.height, self.tick = spacing, height, tick
        self.phase, self.marker, self.figure = "Ожидание", None, None
        self.chain, self.trail, self.apples = [], [], {}
        self.packets, self.events = [], []
        self.time = 0.0
        self.figure_completed = False
        self.latest = {}

    def snapshot(self):
        nodes = [self.drones[i].node for i in self.chain]
        return {
            "mode": "simulation", "phase": self.phase, "time_s": self.time,
            "marker": self.marker, "figure": self.figure, "chain": self.chain.copy(),
            "trail": self.trail.copy(), "apples": list(self.apples.values()),
            "drones": [{"id": i, "node": d.node, "height_m": self.height if d.airborne else 0}
                       for i, d in self.drones.items()],
            "distances_m": [self.spacing * hypot(a // 4 - b // 4, a % 4 - b % 4)
                            for a, b in zip(nodes, nodes[1:])],
        }

    def packet(self, sender, kind, **fields):
        self.packets.append({"time_s": self.time, "sender": sender, "kind": kind, **fields})

    def step(self, seconds=1):
        for _ in range(round(seconds * RADIO_HZ)):
            self.latest = self.snapshot()
            distances = dict(zip(self.chain[1:], self.latest["distances_m"]))
            for sender, drone in self.drones.items():
                self.packet(sender, "telemetry", node=drone.node, stage=self.phase,
                            role="leader" if sender == 0 else "follower",
                            distance_m=distances.get(sender))
            if self.tick:
                sleep(self.tick / RADIO_HZ)
            self.time = round(self.time + 1 / RADIO_HZ, 3)

    def move(self, node):
        chain = tuple(self.drones[i].node for i in self.chain)
        positions = advance(chain, node)
        if positions is None:
            raise RuntimeError(f"Небезопасный переход формации {chain} → {node}")
        for i, position in zip(self.chain, positions):
            self.drones[i].node = position
        self.trail.append(node)
        self.step()

    def join(self):
        slot = len(self.trail) - len(self.chain) - 1
        if slot < 0:
            return False
        occupied = {self.drones[i].node for i in self.chain}
        for start in range(slot, -1, -1):
            path = self.trail[start:slot + 1]
            if occupied.intersection(path):
                break
            follower = next((i for i in (1, 2) if i not in self.chain
                             and self.drones[i].node == path[0]), None)
            if follower is None:
                continue
            if self.time + 1 + len(path) >= ASSEMBLY_LIMIT_S:
                return False
            self.phase = "Присоединение ведомого"
            self.packet(0, "takeoff", receiver=follower, path=path)
            self.drones[follower].airborne = True
            self.step()
            for node in path[1:]:
                self.drones[follower].node = node
                self.step()
            self.packet(follower, "tail_ack", receiver=0, node=path[-1])
            self.chain.append(follower)
            self.events.append({"joined": follower, "path": path})
            self.phase = "Поиск яблок"
            return True
        return False

    def search(self):
        queue = deque(self.first_steps)
        remaining = set(range(16))
        while self.time < ASSEMBLY_LIMIT_S and len(self.chain) < 3:
            node = self.trail[-1]
            remaining.discard(node)
            _, colors = self.camera.observe(node)
            for color in colors:
                self.apples.setdefault(color, {"color": color, "node": node, "time_s": self.time})
            if len(self.apples) >= len(self.chain):
                self.join()
                if len(self.chain) == 3:
                    return
            if not queue:
                if not remaining:
                    self.step(ASSEMBLY_LIMIT_S - self.time)
                    return
                positions = tuple(self.drones[i].node for i in self.chain)
                queue.extend(min((find_route(positions, n) for n in sorted(remaining)), key=len))
            self.move(queue.popleft())

    def run(self):
        issue = None
        try:
            self.phase = "Взлёт лидера"
            self.chain.append(0)
            self.drones[0].airborne = True
            self.trail.append(self.drones[0].node)
            self.step()
            self.phase = "Считывание метки"
            self.marker, _ = self.camera.observe(self.trail[-1])
            self.figure, corners = FIGURES[self.marker]
            print(f"ArUco ID {self.marker}: {self.figure}", flush=True)
            self.step()
            self.phase = "Поиск яблок"
            self.search()
            self.phase = "Выполнение фигуры"
            route = contour(corners)
            positions = tuple(self.drones[i].node for i in self.chain)
            for node in (*find_route(positions, route[0], route[1:]), *route[1:]):
                if self.time + 2 > FLIGHT_LIMIT_S:
                    raise RuntimeError("Лимит полёта")
                self.move(node)
            self.figure_completed = True
        except (RuntimeError, KeyError) as error:
            issue = str(error)
        finally:
            self.phase = "Посадка"
            self.step()
            for drone in self.drones.values():
                drone.airborne = False
            self.phase = "Посадка завершена"
            self.latest = self.snapshot()
        return {**self.latest, "figure_completed": self.figure_completed, "issue": issue,
                "status": "complete" if self.figure_completed and len(self.chain) == 3 else "partial",
                "joins": self.events}


def monitor(demo, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/state":
                body = json.dumps(demo.latest).encode()
                kind = "application/json"
            elif self.path == "/":
                body = Path(__file__).with_name("swarm_monitor.html").read_bytes()
                kind = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--corner", type=int, choices=FIGURES, default=0)
    cli.add_argument("--apples", type=int, choices=(0, 1, 2), default=2)
    cli.add_argument("--monitor", type=int, metavar="PORT")
    cli.add_argument("--radio-log", type=Path)
    args = cli.parse_args()
    demo = SwarmDemo(args.corner, args.apples, tick=0.6 if args.monitor else 0)
    with monitor(demo, args.monitor) if args.monitor else nullcontext() as server:
        if server:
            Thread(target=server.serve_forever, daemon=True).start()
            print(f"Монитор: http://127.0.0.1:{args.monitor}", flush=True)
        try:
            print(json.dumps(demo.run(), ensure_ascii=False))
            if args.radio_log:
                with args.radio_log.open("w", encoding="utf-8") as file:
                    for packet in demo.packets:
                        file.write(json.dumps(packet, ensure_ascii=False) + "\n")
            while server:
                sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            if server:
                server.shutdown()
