import assert from 'node:assert/strict';
import { test } from 'node:test';
import { figures, simulateSnake } from '../public/snake-simulator.js';
import { duration, positionAt, rehearse } from '../public/rehearsal.js';

for (const [markerId, label] of figures) {
  test(`${label}: цепочка проходит фигуру след в след и садится в текущих узлах`, () => {
    const run = simulateSnake({ markerId });
    const end = run.timeline.at(-1).positions;
    const beforeLanding = run.timeline.at(-2).positions;
    for (const [id, point] of Object.entries(end)) assert.deepEqual(point, [...beforeLanding[id].slice(0, 2), 0]);
    assert.equal(run.assembled, 3);
    assert.equal(run.figureMax, 20);
    assert.ok(run.elapsed < 600);
    const last = [];
    for (const event of run.timeline.filter(item => ['figure-start', 'figure', 'clear-figure'].includes(item.event))) {
      last.push(event.positions[31]);
      for (const [index, id] of event.chain.entries()) {
        if (last.length > index) assert.deepEqual(event.positions[id], last.at(-index - 1));
      }
    }
    const figure = run.timeline.filter(event => event.event === 'figure');
    assert.deepEqual(figure.at(-1).positions[31], [0, 0, 1]);
    assert.ok(run.timeline.some(event => event.event === 'duplicate'));
    assert.equal(run.timeline.filter(event => event.event === 'join-command').length, 2);
    for (const count of [1, 2, 3]) {
      for (const loseAck of [false, true]) {
        const replay = rehearse(markerId, count, loseAck);
        assert.equal(replay.drones.length, count);
        for (const { track } of replay.drones) {
          assert.ok(track.every(([at], i) => !i || at >= track[i - 1][0]));
          assert.equal(positionAt(track, 0)[2], 0);
          assert.equal(positionAt(track, duration)[2], 0);
          for (let t = 0; t < duration; t += 0.25) assert.ok(positionAt(track, t).every(Number.isFinite));
        }
      }
    }
  });
}

test('выбор ближайшего по расстоянию и меньшего номера при равенстве', () => {
  const equidistant = simulateSnake({
    markerId: 0,
    followers: [{ id: 33, pad: [1, -1] }, { id: 32, pad: [1, 1] }],
  });
  assert.equal(equidistant.timeline.find(event => event.event === 'join-command').id, 32);
  const closest = simulateSnake({ markerId: 0, followers: [{ id: 32, pad: [5, 1] }, { id: 33, pad: [1, 1] }] });
  assert.equal(closest.timeline.find(event => event.event === 'join-command').id, 33);
});

test('цепочка ждёт подтверждения и пропускает ведомого после тайм-аута', () => {
  const run = simulateSnake({ markerId: 12, lostAck: [33] });
  assert.equal(run.assembled, 2);
  assert.equal(run.figureMax, 13);
  const command = run.timeline.find(event => event.event === 'join-command' && event.id === 33);
  const timeout = run.timeline.find(event => event.event === 'join-timeout');
  assert.equal(timeout.time, 180);
  assert.deepEqual(timeout.positions, command.positions);
  assert.ok(run.timeline.find(event => event.event === 'figure-start').time >= timeout.time);
  assert.equal(run.timeline.at(-1).positions[33][2], 0);
});

test('один лидер, отсутствие объектов, запоздалое подтверждение и неизвестный ID', () => {
  assert.equal(simulateSnake({ markerId: 3, followers: [] }).figureMax, 7);
  assert.equal(simulateSnake({ markerId: 15, detections: [] }).figureMax, 7);
  assert.equal(simulateSnake({ markerId: 0, ackDelay: 181 }).figureMax, 7);
  assert.throws(() => simulateSnake({ markerId: 99 }), /Неизвестный/);
});
