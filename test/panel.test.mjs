import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import test from 'node:test';
import { buildFlightProfile, parseFieldMap } from '../public/route-editor.js';
import { createFlightGroup } from '../flight-group.mjs';
import { classifyExchange } from '../public/swarm-status.js';
import { createSwarmMonitor } from '../swarm-monitor.mjs';

test('real route profile validates the closed figure and defaults to one meter at 0.3 m/s', () => {
  const field = { origin: [0, 0], step: 1, frame: 'aruco_map', dictionary: 'DICT_4X4_100',
    nodes: Array.from({ length: 16 }, (_, id) => [id % 4, Math.floor(id / 4)]) };
  const profile = buildFlightProfile(field, [0, 1, 5, 4, 0]);
  assert.equal(profile.height, 1);
  assert.equal(profile.speed, 0.3);
  assert.equal(profile.acquireAfterTakeoff, true);
  assert.deepEqual(profile.starts[1].search, [[1, 0], [1, 1], [0, 1], [0, 0], [1, 0]]);
  assert.throws(() => buildFlightProfile(field, [0, 1, 5]), /Замкните/);
});

test('group starts one board at a time and waits for confirmed touchdown', async () => {
  const drones = [31, 32].map(boardId => ({ id: `b${boardId}`, name: `Board ${boardId}`, boardId,
    groundVisionPort: 18000 + boardId }));
  const reports = new Map();
  const started = [];
  const digest = 'a'.repeat(64);
  let linkLost = false;
  const group = createFlightGroup(drones, async (drone, action, profile, expected) => {
    if (action === 'profile') {
      assert.equal(profile.droneId, `drone_${drone.boardId}`);
      reports.set(drone.id, { state: 'ready', profileDigest: digest });
      return { profileDigest: digest };
    }
    if (action === 'start') {
      assert.equal(expected, digest);
      started.push(drone.id);
      reports.set(drone.id, { state: 'running' });
      if (linkLost) throw new Error('timeout after sending');
      return { state: 'running' };
    }
    return reports.get(drone.id);
  });
  assert.equal((await group.prepare({ ids: ['b31', 'b32'], profile: { acquireAfterTakeoff: true } }))[0], 200);
  assert.equal((await group.soloStart(() => assert.fail('legacy start blocked')))[0], 409);
  linkLost = true;
  assert.equal((await group.start())[0], 502);
  assert.equal(group.snapshot().activeId, 'b31');
  assert.equal((await group.start())[0], 409);
  reports.set('b31', { state: 'finished', code: 0, landed: false });
  await group.tick();
  assert.equal(group.snapshot().activeId, 'b31');
  reports.set('b31', { state: 'finished', code: 0, landed: true });
  await group.tick();
  assert.deepEqual(started, ['b31']);
  assert.equal(group.snapshot().nextId, 'b32');
  linkLost = false;
  assert.equal((await group.start())[0], 202);
  assert.deepEqual(started, ['b31', 'b32']);
});

test('swarm reports use live board data and ESP-NOW peer distances', () => {
  const leader = { id: 'leader', boardId: 31, host: '192.0.2.31', role: 'Лидер' };
  const follower = { id: 'follower', boardId: 32, host: '192.0.2.32', role: 'Ведомый' };
  let time = 10000;
  const receiver = createSwarmMonitor([leader, follower], { now: () => time });
  const packet = {
    source: 'drone_telemetry', frame_id: 'aruco_map', drone_id: 31, team_id: 44,
    espnow_mode: 'UART:/dev/ttyS2', run_id: 'trial', timestamp: 10,
    stage: 'FIGURE', x: -0.5, y: 1.5, z: 1.3, marker_decoded: true, marker_id: 12, chain: [31, 32],
    peers: { 32: { dist_to_prev: 1.42, age_sec: 0.2 } },
    grid: { origin_x: -1.5, origin_y: -1.5, step: 1 }, trace: [[-1.5, 1.5], [-0.5, 1.5]],
    boxes: [{ x: 0.5, y: 0.5, color: 'синий', detectedAt: '2026-12-04T10:00:00Z' }],
  };
  const ingest = (body, address = leader.host) => receiver.receive(Buffer.from(JSON.stringify(body)), address);
  ingest(packet, follower.host);
  ingest({ ...packet, espnow_mode: 'SIM_UDP' });
  assert.equal(receiver.report(leader), null);
  ingest(packet);
  const actual = receiver.report(leader);
  assert.equal(actual.mission.markerId, 12);
  assert.equal(actual.mission.boxes[0].detectedAt, '2026-12-04T10:00:00Z');
  assert.deepEqual(actual.mission.distances, [{ from: 31, to: 32, m: 1.42 }]);
  assert.deepEqual(actual.mission.trace[1], { x: -.5, y: 1.5 });
  ingest({ ...packet, timestamp: 9, marker_id: 0 });
  assert.equal(receiver.report(leader).mission.markerId, 12);
  time += 1000;
  assert.deepEqual(receiver.report(leader).mission.distances, []);
  time += 600;
  assert.equal(receiver.report(leader), null);
});

test('ESP-NOW needs reciprocal observations on matching networks and ready bridges', () => {
  const board = (boardId, peers, networkId = 44, bridge = true) => ({
    boardId, swarm: { peers: peers.map(id => ({ id })), networkId, bridge },
  });
  const leader = board(31, [32]);
  assert.equal(classifyExchange(leader, board(32, [31])), 'both');
  assert.equal(classifyExchange(leader, board(32, [])), 'toA');
  assert.equal(classifyExchange(board(31, []), board(32, [31])), 'toB');
  assert.equal(classifyExchange(board(31, []), board(32, [])), 'none');
  assert.equal(classifyExchange(leader, board(32, [31], 43)), 'network');
  assert.equal(classifyExchange(leader, board(32, [31], 44, false)), 'bridge');
  assert.equal(classifyExchange(leader, { boardId: 32, swarm: null }), 'unknown');
});

test('editor imports an inverted-Y ArUco grid and rejects duplicate or distorted markers', () => {
  const rows = Array.from({ length: 16 }, (_, id) => `${id} 0.328 ${id % 4 - 1.5} ${1.5 - Math.floor(id / 4)} 0 0 0 0`);
  const build = lines => ['# dictionary: DICT_4X4_100', ...lines].join('\n');
  const grid = parseFieldMap(build(rows));
  assert.deepEqual(grid.origin, [-1.5, -1.5]);
  assert.equal(grid.step, 1);
  assert.deepEqual(grid.nodes[0], [0, 3]);
  assert.deepEqual(grid.nodes[15], [3, 0]);
  assert.throws(() => parseFieldMap(build([...rows, rows[0]])));
  assert.throws(() => parseFieldMap(build(['0 0.328 -1.5 1.45 0', ...rows.slice(1)])));
});

test('panel proxies camera and flight status through a loopback bridge', { timeout: 18000 }, async t => {
  const directory = await mkdtemp(join(tmpdir(), 'obrik-panel-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const traffic = [];
  const bridge = createServer((request, response) => {
    traffic.push([request.method, request.url]);
    if (request.url === '/snapshot') {
      response.writeHead(200, { 'Content-Type': 'image/jpeg' });
      response.end(Buffer.from([0xff, 0xd8, 0xff, 0xd9]));
    } else if (request.url === '/frame') {
      response.writeHead(204).end();
    } else {
      response.setHeader('Content-Type', 'application/json');
      const state = request.url === '/check' ? 'running' : 'blocked';
      response.writeHead(request.method === 'POST' ? (state === 'running' ? 202 : 409) : 200);
      response.end(JSON.stringify({ state, runId: request.headers['x-camera-run'] }));
    }
  }).listen(0, '127.0.0.1');
  t.after(() => bridge.close());
  await once(bridge, 'listening');
  const roster = join(directory, 'drones.json');
  await writeFile(roster, JSON.stringify([{
    id: 'test-31', name: 'Test 31', boardId: 31, host: '127.0.0.1', role: 'Лидер',
    groundVisionPort: bridge.address().port,
  }]));
  const child = spawn(process.execPath, ['server.mjs'], {
    env: { ...process.env, PORT: '0', DRONES_CONFIG: roster }, stdio: ['ignore', 'pipe', 'inherit'],
  });
  t.after(async () => {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill();
      await once(child, 'exit');
    }
  });
  const output = createInterface({ input: child.stdout });
  const [line] = await once(output, 'line', { signal: AbortSignal.timeout(6000) });
  const base = /http:\/\/127\.0\.0\.1:\d+/.exec(line)?.[0];
  assert.ok(base);
  const headers = { 'X-Flight-Control': '1' };
  assert.equal((await fetch(base + '/real-flight.js')).status, 200);
  assert.equal((await fetch(base + '/api/flights/start', { method: 'POST', headers })).status, 409);
  const action = '/api/solo/test-31/start';
  assert.equal((await fetch(base + action, { method: 'POST' })).status, 403);
  assert.equal((await fetch(base + action, { method: 'POST', headers: { ...headers, Origin: 'http://example.test' } })).status, 403);
  assert.equal((await fetch(base + action, { headers })).status, 405);
  assert.deepEqual(traffic, []);
  const blocked = await fetch(base + action, { method: 'POST', headers: { ...headers, Origin: base } });
  assert.equal(blocked.status, 409);
  assert.deepEqual(await blocked.json(), { state: 'blocked' });
  const check = await fetch(base + '/api/camera/test-31/check', {
    method: 'POST', headers: { 'X-Camera-Check': '1', 'X-Camera-Run': 'test-id' },
  });
  assert.equal(check.status, 202);
  assert.deepEqual(await check.json(), { state: 'running', runId: 'test-id' });
  const snapshot = await fetch(base + '/api/camera/test-31');
  assert.equal(snapshot.status, 200);
  assert.equal((await snapshot.arrayBuffer()).byteLength, 4);
  assert.equal((await fetch(base + '/api/camera/test-31/frame')).status, 204);
  assert.equal((await fetch(base + '/route-editor.js')).status, 200);
  const competition = spawn(process.execPath, ['server.mjs', '--competition'], {
    env: { ...process.env, PORT: '0', DRONES_CONFIG: roster }, stdio: ['ignore', 'pipe', 'inherit'],
  });
  t.after(() => competition.kill());
  const lines = createInterface({ input: competition.stdout });
  const [competitionLine] = await once(lines, 'line', { signal: AbortSignal.timeout(6000) });
  const competitionUrl = /http:\/\/127\.0\.0\.1:\d+/.exec(competitionLine)[0];
  const priorTraffic = traffic.length;
  assert.equal((await fetch(competitionUrl + '/api/panel-mode').then(res => res.json())).competition, true);
  for (const command of ['start', 'stop']) {
    assert.equal((await fetch(competitionUrl + `/api/solo/test-31/${command}`, { method: 'POST', headers })).status, 403);
  }
  assert.equal((await fetch(competitionUrl + '/api/camera/test-31/check', {
    method: 'POST', headers: { 'X-Camera-Check': '1' },
  })).status, 403);
  assert.equal(traffic.length, priorTraffic);
});
