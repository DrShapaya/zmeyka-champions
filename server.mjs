import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { isIP } from 'node:net';
import { resolve } from 'node:path';
import { createSwarmMonitor } from './swarm-monitor.mjs';

const rosterPath = process.env.DRONES_CONFIG ? resolve(process.env.DRONES_CONFIG) : new URL('./drones.json', import.meta.url);
const port = Number(process.env.PORT ?? 4173);
const competition = process.env.PANEL_MODE === 'competition' || process.argv.includes('--competition');
const drones = JSON.parse(await readFile(rosterPath, 'utf8'));
if (!Array.isArray(drones) || !drones.length) throw new Error('В списке должен быть хотя бы один аппарат.');
const droneIds = new Set();
const boardIds = new Set();
for (const drone of drones) {
  if (!drone || typeof drone.id !== 'string' || !/^[a-z0-9-]+$/.test(drone.id) || droneIds.has(drone.id) ||
    typeof drone.name !== 'string' || !drone.name || isIP(drone.host) !== 4 ||
    (drone.boardId != null && (!Number.isInteger(drone.boardId) || drone.boardId < 1 || boardIds.has(drone.boardId))) ||
    (drone.role != null && typeof drone.role !== 'string') ||
    (drone.groundVisionPort != null && (!Number.isInteger(drone.groundVisionPort) || drone.groundVisionPort < 1 || drone.groundVisionPort > 65535)) ||
    (drone.monitorPort != null && (!Number.isInteger(drone.monitorPort) || drone.monitorPort < 1 || drone.monitorPort > 65535))) {
    throw new Error('В drones.json нужны уникальные id, названия и IPv4-адреса аппаратов.');
  }
  droneIds.add(drone.id);
  if (drone.boardId != null) boardIds.add(drone.boardId);
}
const swarmMonitor = createSwarmMonitor(drones, {
  bind: process.env.SWARM_BIND,
  port: Number(process.env.SWARM_PORT ?? 5005),
  team: Number(process.env.SWARM_TEAM_ID ?? 44),
});

const assets = new Map([
  ['/real-flight.js', ['real-flight.js', 'text/javascript; charset=utf-8']],
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/app.js', ['app.js', 'text/javascript; charset=utf-8']],
  ['/rehearsal.js', ['rehearsal.js', 'text/javascript; charset=utf-8']],
  ['/snake-simulator.js', ['snake-simulator.js', 'text/javascript; charset=utf-8']],
  ['/apple-detector.js', ['apple-detector.js', 'text/javascript; charset=utf-8']],
  ['/route-editor.js', ['route-editor.js', 'text/javascript; charset=utf-8']],
  ['/swarm-status.js', ['swarm-status.js', 'text/javascript; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
]);

async function callFlightBridge(drone, action, profile, digest) {
  const headers = { 'X-Flight-Control': '1' };
  if (digest) headers['X-Profile-SHA256'] = digest;
  if (profile) headers['Content-Type'] = 'application/json';
  const url = `http://127.0.0.1:${drone.groundVisionPort}/solo/${action}`;
  let response;
  try {
    response = await fetch(url, {
      method: action === 'status' ? 'GET' : 'POST', headers,
      body: profile ? JSON.stringify(profile) : undefined,
      signal: AbortSignal.timeout(7000), redirect: 'error',
    });
  } catch (error) {
    const local = `127.0.0.1:${drone.groundVisionPort}`;
    const reason = error.cause?.code === 'ECONNREFUSED' ?
      `нет подключения на ${local}. Запустите SSH-туннель и бортовой веб-мост.` :
      `бортовой веб-мост на ${local} не ответил. Проверьте SSH-туннель и процесс на борту.`;
    throw new Error(`${drone.name}: ${reason}`, { cause: error });
  }
  const result = await response.json().catch(() => {
    throw new Error(`${drone.name}: мост вернул HTTP ${response.status} без статуса полёта. Проверьте версию бортовых скриптов.`);
  });
  if (!response.ok) {
    const error = new Error(result.message ?? `${drone.name} — ошибка ${response.status}`);
    error.status = response.status;
    error.body = result;
    throw error;
  }
  return result;
}
let flightGroup;
if (!competition) {
  try {
    const { createFlightGroup } = await import('./flight-group.mjs');
    flightGroup = createFlightGroup(drones, callFlightBridge);
    setInterval(() => void flightGroup.tick(), 1000).unref();
  } catch (error) {
    if (error.code !== 'ERR_MODULE_NOT_FOUND' || error.url !== new URL('./flight-group.mjs', import.meta.url).href) throw error;
  }
}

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
  const swarm = swarmMonitor.report(drone);
  if (swarm) return swarm;
  if (competition) {
    return { id: drone.id, name: drone.name, role: drone.role, reachable: false,
      position: null, mission: null, groundVision: null };
  }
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
    .filter(peer => peer?.fresh === true && Number.isInteger(peer.drone_id))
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

async function sendSnapshot(response, drone, annotated = false) {
  try {
    const url = drone.groundVisionPort
      ? `http://127.0.0.1:${drone.groundVisionPort}/${annotated ? 'frame' : 'snapshot'}`
      : `http://${drone.host}:8080/snapshot?topic=/camera_1/image_raw&type=jpeg&qos_profile=sensor_data`;
    const camera = await fetch(url, {
      headers: { 'X-Camera-Check': '1' },
      signal: AbortSignal.timeout(drone.groundVisionPort ? 12000 : 4500),
      redirect: 'error',
    });
    if (camera.status === 204 && annotated) {
      response.writeHead(204).end();
      return;
    }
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

const server = createServer(async (request, response) => {
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('X-Content-Type-Options', 'nosniff');
  try {
    const host = request.headers.host;
    const localPort = server.address().port;
    const localHosts = [`127.0.0.1:${localPort}`, `localhost:${localPort}`];
    if (localPort === 80) localHosts.push('127.0.0.1', 'localhost');
    if (!localHosts.includes(host) || (request.headers.origin && request.headers.origin !== `http://${host}`)) {
      response.writeHead(403).end();
      return;
    }
    const path = new URL(request.url, 'http://localhost').pathname;
    const flightAction = /^\/api\/flights\/(status|prepare|start|stop)$/.exec(path)?.[1];
    if (flightAction) {
      let code = 200;
      let body;
      if (request.headers['x-flight-control'] !== '1' || competition && flightAction !== 'status') {
        code = 403;
        body = { message: 'Управление полётом недоступно в этом режиме.' };
      } else if (request.method !== (flightAction === 'status' ? 'GET' : 'POST')) {
        code = 405;
        body = { message: 'Неверный метод запроса.' };
      } else if (!flightGroup) {
        code = 503;
        body = { message: 'Модуль группового управления недоступен.' };
      } else if (flightAction === 'status') {
        const available = await Promise.all(drones.filter(drone => drone.groundVisionPort).map(async drone => {
          try {
            return { id: drone.id, name: drone.name, status: await callFlightBridge(drone, 'status') };
          } catch (error) {
            return { id: drone.id, name: drone.name, status: { state: 'unavailable', message: error.message } };
          }
        }));
        body = { ...flightGroup.snapshot(), drones: available };
      } else if (flightAction === 'prepare') {
        try {
          let data = '';
          for await (const chunk of request) {
            data += chunk;
            if (Buffer.byteLength(data) > 65536) throw new Error('Слишком большой профиль.');
          }
          [code, body] = await flightGroup.prepare(JSON.parse(data));
        } catch (error) { code = 400; body = { message: error.message }; }
      } else {
        [code, body] = await flightGroup[flightAction]();
      }
      response.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' }).end(JSON.stringify(body));
      return;
    }
    const solo = /^\/api\/solo\/([a-z0-9-]+)\/(status|start|stop)$/.exec(path);
    if (solo) {
      const drone = drones.find(candidate => candidate.id === solo[1] && candidate.role === 'Лидер');
      const method = solo[2] === 'status' ? 'GET' : 'POST';
      if (!drone?.groundVisionPort) {
        response.writeHead(404).end();
      } else if (request.headers['x-flight-control'] !== '1') {
        response.writeHead(403).end();
      } else if (request.method !== method) {
        response.writeHead(405, { Allow: method }).end();
      } else if (competition) {
        response.writeHead(method === 'GET' ? 200 : 403, { 'Content-Type': 'application/json; charset=utf-8' })
          .end(JSON.stringify({ state: 'blocked', message: 'Зачётный режим: веб только для мониторинга.' }));
      } else if (solo[2] === 'start' && flightGroup) {
        const [code, body] = await flightGroup.soloStart(async () => {
          try { return [202, await callFlightBridge(drone, 'start')]; }
          catch (error) { return [error.status ?? 502, error.body ?? { message: error.message }]; }
        });
        response.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' }).end(JSON.stringify(body));
      } else {
        try {
          const result = await fetch(`http://127.0.0.1:${drone.groundVisionPort}/solo/${solo[2]}`, {
            method,
            headers: { 'X-Flight-Control': '1' },
            signal: AbortSignal.timeout(6000),
            redirect: 'error',
          });
          const body = await result.json();
          response.writeHead(result.status, { 'Content-Type': 'application/json; charset=utf-8' }).end(JSON.stringify(body));
        } catch {
          response.writeHead(502).end();
        }
      }
      return;
    }
    const check = /^\/api\/camera\/([a-z0-9-]+)\/check$/.exec(path);
    if (check && ['GET', 'POST'].includes(request.method)) {
      if (competition && request.method === 'POST') {
        response.writeHead(403).end();
        return;
      }
      const drone = drones.find(candidate => candidate.id === check[1]);
      if (!drone?.groundVisionPort || request.headers['x-camera-check'] !== '1') {
        response.writeHead(drone?.groundVisionPort ? 403 : 404).end();
        return;
      }
      try {
        const headers = { 'X-Camera-Check': '1' };
        if (typeof request.headers['x-camera-run'] === 'string') {
          headers['X-Camera-Run'] = request.headers['x-camera-run'];
        }
        const result = await fetch(`http://127.0.0.1:${drone.groundVisionPort}/check`, {
          method: request.method,
          headers,
          signal: AbortSignal.timeout(12000),
          redirect: 'error',
        });
        if (!result.ok) {
          response.writeHead([400, 409].includes(result.status) ? result.status : 502).end();
          return;
        }
        const data = await result.json();
        response.writeHead(result.status, { 'Content-Type': 'application/json; charset=utf-8' }).end(JSON.stringify(data));
      } catch (error) {
        console.error(`Проверка камеры ${drone.name}: ${error.message}`);
        response.writeHead(502).end();
      }
      return;
    }
    if (request.method !== 'GET') {
      response.writeHead(405, { Allow: 'GET' }).end();
      return;
    }
    if (path === '/api/panel-mode') {
      response.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' }).end(JSON.stringify({ competition }));
      return;
    }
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
    const snapshot = /^\/api\/camera\/([a-z0-9-]+)(\/frame)?$/.exec(path);
    if (snapshot) {
      const drone = drones.find(candidate => candidate.id === snapshot[1]);
      if (drone && (!snapshot[2] || drone.groundVisionPort)) await sendSnapshot(response, drone, Boolean(snapshot[2]));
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
});
server.listen(port, '127.0.0.1', () => {
  console.log(`Панель оператора: http://127.0.0.1:${server.address().port}/`);
});
