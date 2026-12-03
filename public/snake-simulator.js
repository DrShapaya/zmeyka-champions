// Discrete model of the competition. Coordinates and radio acknowledgements
// come from the simulated field, never from the live monitoring endpoints.
export const figures = new Map([
  [0, 'Квадрат'], [42, 'Прямоугольник'], [48, 'Трапеция'], [6, 'Ромб'],
]);

const figureRoutes = new Map([
  [0, [[1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1], [0, 0]]],
  [42, [[1, 0], [2, 0], [3, 0], [3, 1], [2, 1], [1, 1], [0, 1], [0, 0]]],
  [48, [[1, 0], [2, 0], [3, 0], [2, 1], [1, 1], [0, 0]]],
  [6, [[1, 1], [2, 2], [3, 1], [4, 0], [3, -1], [2, -2], [1, -1], [0, 0]]],
]);
const key = (point) => point.join(',');
const metric = ([ax, ay], [bx, by]) => (ax - bx) ** 2 + (ay - by) ** 2;
const adjacent = ([ax, ay], [bx, by]) =>
  Math.max(Math.abs(ax - bx), Math.abs(ay - by)) === 1;
const directions = [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]];

function routeTo(start, goal, occupied) {
  const queue = [[start]];
  const seen = new Set([key(start), ...occupied.map(key)]);
  for (const route of queue) {
    const [x, y] = route.at(-1);
    if (key([x, y]) === key(goal)) return route.slice(1);
    for (const [dx, dy] of directions) {
      const step = [x + dx, y + dy];
      if (Math.max(...step.map(Math.abs)) > 6 || seen.has(key(step))) continue;
      seen.add(key(step));
      queue.push([...route, step]);
    }
  }
  throw new Error(`Узел ${key(goal)} недоступен`);
}

export function simulateSnake({
  markerId,
  followers = [{ id: 32, pad: [-2, 1] }, { id: 33, pad: [4, 2] }],
  detections = ['А', 'А', 'Б'],
  ackDelay = 4,
  lostAck = [],
} = {}) {
  if (!figures.has(markerId)) throw new Error('Неизвестный стартовый маркер');
  if (!Number.isInteger(ackDelay) || ackDelay < 1) throw new Error('Некорректная задержка подтверждения');
  const leader = { id: 31, pad: [0, 0] };
  const drones = [leader, ...followers];
  if (followers.length > 2 || new Set(drones.map(drone => drone.id)).size !== drones.length ||
      new Set(drones.map(drone => key(drone.pad))).size !== drones.length ||
      drones.some(drone => !Number.isInteger(drone.id) || !Array.isArray(drone.pad) ||
        drone.pad.length !== 2 || drone.pad.some(value => !Number.isInteger(value) || Math.abs(value) > 6))) {
    throw new Error('Некорректные стартовые точки или номера аппаратов');
  }
  const states = new Map(drones.map(drone => [drone.id, [...drone.pad, 0]]));
  const chain = [leader];
  const trace = [leader.pad];
  const found = new Set();
  const timeline = [];
  let time = 0;
  const record = (event, details = {}) => {
    const positions = Object.fromEntries([...states].map(([id, point]) => [id, [...point]]));
    const airborne = Object.values(positions).filter(point => point[2] > 0).map(key);
    if (new Set(airborne).size !== airborne.length) {
      throw new Error(`Совпали позиции летящих аппаратов при событии ${event}: ${airborne.join(' / ')}`);
    }
    timeline.push({ time, event, chain: chain.map(drone => drone.id), positions, ...details });
  };
  const move = (point, event) => {
    if (!adjacent(trace.at(-1), point)) throw new Error('Доступны только соседние узлы');
    time++;
    trace.push(point);
    chain.forEach((drone, index) => states.set(drone.id, [...trace.at(-index - 1), 1]));
    record(event);
  };
  record('ready');
  time++;
  states.set(leader.id, [...leader.pad, 1]);
  record('takeoff', { id: leader.id });
  record('marker', { markerId, figure: figures.get(markerId) });
  move([1, 0], 'search');
  move([2, 0], 'search');
  for (const color of detections) {
    if (time >= 180 || chain.length === drones.length && found.size === 2) break;
    if (found.has(color)) {
      record('duplicate', { color });
      continue;
    }
    if (found.size === 2) break;
    if (found.size) move([2, 1], 'search');
    found.add(color);
    record('detected', { color });
    const join = trace.at(-chain.length - 1);
    const candidates = followers.filter(drone => !chain.includes(drone)).sort((left, right) =>
      metric(left.pad, join) - metric(right.pad, join) || left.id - right.id);
    const next = candidates[0];
    if (!next) continue;
    const occupied = chain.map(drone => states.get(drone.id).slice(0, 2));
    const approach = routeTo(next.pad, join, occupied);
    const delay = Math.max(ackDelay, approach.length + 1);
    record('join-command', { id: next.id, join });
    if (lostAck.includes(next.id) || time + delay > 180) {
      time = 180;
      record('join-timeout', { id: next.id });
      break;
    }
    time++;
    states.set(next.id, [...next.pad, 1]);
    record('follower-takeoff', { id: next.id });
    for (const point of approach) {
      time++;
      states.set(next.id, [...point, 1]);
      record('join-approach', { id: next.id });
    }
    time += delay - approach.length - 1;
    chain.push(next);
    record('joined', { id: next.id, join });
  }
  if (chain.length < drones.length && time < 180) {
    time = 180;
    record('assembly-ended');
  }
  // Return via unused nodes so the lead cannot cut across the occupied tail.
  const tail = chain.slice(1).map(drone => states.get(drone.id).slice(0, 2));
  const figure = figureRoutes.get(markerId);
  const returnPath = routeTo(trace.at(-1), leader.pad, [...tail, ...figure.slice(0, chain.length - 1)]);
  for (const point of returnPath) move(point, 'return-to-entry');
  record('figure-start', { markerId });
  for (const point of figure) move(point, 'figure');
  for (const point of figure.slice(0, chain.length - 1)) move(point, 'clear-figure');
  record('figure-complete');

  // In the grid model, route each aircraft to its own pad while the others hold.
  // All participating aircraft descend together after reaching those pads.
  const parking = [...chain.slice(1).reverse(), leader];
  for (const drone of parking) {
    const occupied = chain.filter(other => other !== drone).map(other => states.get(other.id).slice(0, 2));
    const current = states.get(drone.id).slice(0, 2);
    for (const point of routeTo(current, drone.pad, occupied)) {
      time++;
      states.set(drone.id, [...point, 1]);
      record('return-to-pad', { id: drone.id });
    }
  }
  time++;
  chain.forEach(drone => states.set(drone.id, [...drone.pad, 0]));
  record('landed');
  return { markerId, timeline, assembled: chain.length, figureMax: [0, 7, 13, 20][chain.length], elapsed: time };
}
