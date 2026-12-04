import { figures, simulateSnake } from './snake-simulator.js';

export { figures };
export const duration = 38;

const followers = [{ id: 32, pad: [-2, 1] }, { id: 33, pad: [4, 2] }];
const aircraft = [
  { id: 31, name: 'Лидер №31', color: '#66d9f4', battery: 95 },
  { id: 32, name: 'Ведомый №32', color: '#78e1be', battery: 92 },
  { id: 33, name: 'Ведомый №33', color: '#ffce88', battery: 90 },
];

export function rehearse(markerId, count, loseAck = false) {
  const result = simulateSnake({
    markerId,
    followers: followers.slice(0, count - 1),
    lostAck: loseAck && count > 1 ? [followers[count - 2].id] : [],
  });
  const playbackTime = time => time === result.elapsed ? duration : time / result.elapsed * duration;
  const drones = aircraft.slice(0, count).map(drone => ({
    ...drone,
    track: result.timeline.map(event => [playbackTime(event.time), ...event.positions[drone.id]]),
  }));
  const labels = {
    marker: event => `ArUco ID ${event.markerId} · ${event.figure}`,
    search: () => 'Поиск ящиков',
    'join-command': event => `Ожидание ведомого №${event.id}`,
    joined: event => `Ведомый №${event.id} в хвосте`,
    'join-timeout': event => `Тайм-аут ведомого №${event.id}`,
    'assembly-ended': () => 'Сборка завершена по тайм-ауту',
    'return-to-entry': () => 'Возврат к точке входа',
    'figure-start': () => 'Выполнение фигуры',
    'figure-complete': () => 'Синхронная посадка',
    landed: () => 'Миссия завершена',
  };
  const phases = [];
  for (const event of result.timeline) {
    const label = labels[event.event]?.(event);
    if (label && label !== phases.at(-1)?.label) phases.push({ at: playbackTime(event.time), label });
  }
  const targets = {
    А: { name: 'Ящик А · красный', x: 2, y: 1 },
    Б: { name: 'Ящик Б · зелёный', x: 3, y: 1 },
  };
  const boxes = result.timeline.filter(event => event.event === 'detected').map(event => ({
    ...targets[event.color], at: playbackTime(event.time), simulatedAt: event.time,
  }));
  return { drones, phases, boxes, result };
}

export function positionAt(track, time) {
  const next = track.findIndex(point => point[0] > time);
  if (next === 0) return track[0].slice(1);
  if (next < 0) return track.at(-1).slice(1);
  const [startTime, ...from] = track[next - 1];
  const [endTime, ...to] = track[next];
  return from.map((value, axis) => value + (to[axis] - value) * (time - startTime) / (endTime - startTime));
}
