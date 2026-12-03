import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { isIP } from 'node:net';
import { resolve } from 'node:path';

const rosterPath = process.env.DRONES_CONFIG ? resolve(process.env.DRONES_CONFIG) : new URL('./drones.json', import.meta.url);
const drones = JSON.parse(await readFile(rosterPath, 'utf8'));
if (!Array.isArray(drones) || !drones.length) throw new Error('В списке должен быть хотя бы один аппарат.');
const droneIds = new Set();
for (const drone of drones) {
  if (!drone || typeof drone.id !== 'string' || !/^[a-z0-9-]+$/.test(drone.id) || droneIds.has(drone.id) ||
    typeof drone.name !== 'string' || !drone.name || isIP(drone.host) !== 4 ||
    (drone.role != null && typeof drone.role !== 'string') ||
    (drone.monitorPort != null && (!Number.isInteger(drone.monitorPort) || drone.monitorPort < 1 || drone.monitorPort > 65535))) {
    throw new Error('В drones.json нужны уникальные id, названия и IPv4-адреса аппаратов.');
  }
  droneIds.add(drone.id);
}

const assets = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/app.js', ['app.js', 'text/javascript; charset=utf-8']],
  ['/rehearsal.js', ['rehearsal.js', 'text/javascript; charset=utf-8']],
  ['/snake-simulator.js', ['snake-simulator.js', 'text/javascript; charset=utf-8']],
  ['/apple-detector.js', ['apple-detector.js', 'text/javascript; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
]);

async function getJson(url, timeout = 2200) {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(timeout), redirect: 'error' });
    if (response.ok) return await response.json();
  } catch {
    // У каждого источника свой тайм-аут, остальные ответы сохраняются.
  }
  return null;
}

function validPosition(value) {
  return value && [value.x, value.y, value.z].every(Number.isFinite);
}

function objectOrNull(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
}

async function readMission(drone) {
  const data = drone.monitorPort ?
    objectOrNull(await getJson(`http://${drone.host}:${drone.monitorPort}/api/mission`, 550)) : null;
  return {
    id: drone.id,
    name: drone.name,
    role: drone.role ?? null,
    reachable: Boolean(data),
    position: validPosition(data?.pose) ? data.pose : null,
    mission: objectOrNull(data?.mission),
    groundVision: objectOrNull(data?.groundVision),
  };
}

async function getTelemetry(host) {
  try {
    const response = await fetch(`http://${host}:8085/api/telemetry/stream`, {
      signal: AbortSignal.timeout(2200),
      redirect: 'error',
    });
    if (!response.ok || !response.body) return null;
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    try {
      while (pending.length < 8192) {
        const { done, value } = await reader.read();
        if (done) return null;
        pending += decoder.decode(value, { stream: true });
        const events = pending.split(/\r?\n\r?\n/);
        pending = events.pop();
        for (const event of events) {
          const data = event.split(/\r?\n/).filter(line => line.startsWith('data:')).map(line => line.slice(5)).join('\n');
          if (!data) continue;
          const telemetry = JSON.parse(data);
          if (telemetry.type === 'telemetry') return telemetry;
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
  } catch {
    // Поток телеметрии может быть недоступен при работающем веб-интерфейсе.
  }
  return null;
}

async function readDrone(drone) {
  const { host } = drone;
  const [ros, topics, vehicle, telemetry, swarm] = await Promise.all([
    getJson(`http://${host}/api/ros_status`),
    getJson(`http://${host}/api/topics`),
    getJson(`http://${host}:8085/api/vehicle`),
    getTelemetry(host),
    getJson(`http://${host}/api/swarm/status`),
  ]);
  const voltage = topics?.['/fmu/out/battery_status.voltage_v'];
  const reportedNetworkId = swarm?.live_params?.network_id;
  const peers = (Array.isArray(swarm?.peers) ? swarm.peers : [])
    .filter(peer => peer.fresh === true && Number.isInteger(peer.drone_id))
    .map(peer => ({
      id: peer.drone_id,
      x: Number.isFinite(peer.position?.x) ? peer.position.x : null,
      y: Number.isFinite(peer.position?.y) ? peer.position.y : null,
    }));
  return {
    ...drone,
    reached: Boolean(ros || topics || vehicle || telemetry || swarm),
    connected: typeof vehicle?.connected === 'boolean' ? vehicle.connected : null,
    ros: typeof ros?.ros_active === 'boolean' ? ros.ros_active : null,
    armed: vehicle?.connected === true && typeof telemetry?.armed === 'boolean' ? telemetry.armed : null,
    flightMode: vehicle?.connected === true && telemetry?.flight_mode !== 'UNKNOWN' ? telemetry?.flight_mode ?? null : null,
    voltage: typeof voltage === 'number' && Number.isFinite(voltage) ? voltage : null,
    swarm: swarm?.success ? {
      bridge: swarm.bridge_ok === true && swarm.status?.handshake_ok === true,
      networkId: Number.isInteger(reportedNetworkId) ? reportedNetworkId : null,
      peers,
    } : null,
  };
}

let currentPoll;
function readFleet() {
  currentPoll ??= Promise.all(drones.map(readDrone)).finally(() => { currentPoll = undefined; });
  return currentPoll;
}

async function sendSnapshot(response, drone) {
  try {
    const query = new URLSearchParams({ topic: '/camera_1/image_raw', type: 'jpeg' });
    const camera = await fetch(`http://${drone.host}:8080/snapshot?${query}`, {
      signal: AbortSignal.timeout(4500),
      redirect: 'error',
    });
    if (!camera.ok || !camera.headers.get('content-type')?.startsWith('image/jpeg') || !camera.body) {
      throw new Error('No JPEG snapshot');
    }
    const chunks = [];
    let size = 0;
    for await (const chunk of camera.body) {
      size += chunk.length;
      if (size > 5_000_000) throw new Error('Snapshot too large');
      chunks.push(chunk);
    }
    if (!size) throw new Error('Empty snapshot');
    response.writeHead(200, { 'Content-Type': 'image/jpeg' }).end(Buffer.concat(chunks, size));
  } catch {
    response.writeHead(502, { 'Content-Type': 'application/json; charset=utf-8' });
    response.end(JSON.stringify({ error: 'Камера дрона не вернула кадр.' }));
  }
}

createServer(async (request, response) => {
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('X-Content-Type-Options', 'nosniff');
  try {
    if (request.method !== 'GET') {
      response.writeHead(405, { Allow: 'GET' }).end();
      return;
    }
    const path = new URL(request.url, 'http://localhost').pathname;
    if (path === '/api/fleet') {
      response.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      response.end(JSON.stringify({ drones: await readFleet(), checkedAt: Date.now() }));
      return;
    }
    if (path === '/api/mission') {
      const reports = await Promise.all(drones.map(readMission));
      response.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      response.end(JSON.stringify({ reports, checkedAt: Date.now() }));
      return;
    }
    if (path.startsWith('/api/camera/')) {
      const id = path.slice('/api/camera/'.length);
      const drone = drones.find(candidate => candidate.id === id);
      if (drone) await sendSnapshot(response, drone);
      else response.writeHead(404).end();
      return;
    }
    const asset = assets.get(path);
    if (!asset) {
      response.writeHead(404).end();
      return;
    }
    const content = await readFile(new URL(`./public/${asset[0]}`, import.meta.url));
    response.writeHead(200, { 'Content-Type': asset[1] }).end(content);
  } catch {
    if (!response.headersSent) response.writeHead(500);
    response.end();
  }
}).listen(Number(process.env.PORT ?? 4173), '127.0.0.1', () => {
  console.log(`Панель оператора: http://127.0.0.1:${process.env.PORT ?? 4173}/`);
});
