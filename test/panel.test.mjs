import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import test from 'node:test';
import { parseFieldMap } from '../public/route-editor.js';
import { classifyExchange } from '../public/swarm-status.js';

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
});
