import { createSocket } from 'node:dgram';

const stages = new Map([
  ['INIT', 'Ожидание запуска'], ['GROUND', 'На земле'], ['TAKEOFF', 'Взлёт'],
  ['SCAN_MARKER', 'Считывание ArUco'], ['SEARCH', 'Поиск ящиков и сборка формации'],
  ['WAITING_JOIN', 'Ожидание подтверждения ведомого'], ['JOINING', 'Встраивание в хвост'],
  ['FOLLOWING', 'Движение в цепочке'],
  ['TO_FIGURE_ENTRY', 'Переход к началу фигуры'], ['FIGURE', 'Выполнение фигуры'],
  ['LANDING', 'Посадка'], ['FAILSAFE_LAND', 'Аварийная посадка'], ['DONE', 'Миссия завершена'],
]);

export function createSwarmMonitor(drones, { bind, port = 5005, team = 44, now = Date.now } = {}) {
  const packets = new Map();
  const roster = new Map(drones.filter(drone => drone.boardId != null).map(drone => [drone.boardId, drone]));
  const fresh = entry => entry && now() - entry.at <= 1500;
  const point = packet => packet && [packet.x, packet.y, packet.z].every(Number.isFinite);
  const socket = bind ? createSocket('udp4') : null;

  function receive(data, address) {
    if (data.length > 24000) return;
    let packet;
    try { packet = JSON.parse(data); } catch { return; }
    const drone = roster.get(packet?.drone_id);
    if (!drone || drone.host !== address || packet.team_id !== team || packet.source !== 'drone_telemetry' ||
      typeof packet.espnow_mode !== 'string' || !packet.espnow_mode.startsWith('UART:') ||
      packet.frame_id !== 'aruco_map' || !point(packet)) return;
    const previous = packets.get(drone.boardId);
    if (fresh(previous) && previous.packet.run_id === packet.run_id && previous.packet.timestamp > packet.timestamp) return;
    packets.set(drone.boardId, { at: now(), packet });
  }

  if (socket) {
    socket.on('message', (data, address) => receive(data, address.address));
    socket.on('error', error => console.error(`Приём телеметрии роя: ${error.message}`));
    socket.bind(port, bind);
  }

  function report(drone) {
    const entry = packets.get(drone.boardId);
    if (!fresh(entry)) return null;
    const { packet, at } = entry;
    const position = { x: packet.x, y: packet.y, z: packet.z, frame: packet.frame_id };
    const chain = Array.isArray(packet.chain) ? packet.chain.filter(id => roster.has(id)) : [];
    const distances = chain.slice(1).flatMap((to, index) => {
      // These records are the leader's received ESP-NOW packets, not Wi-Fi positions.
      const peer = packet.peers?.[to];
      if (!peer || !Number.isFinite(peer.age_sec) || peer.age_sec < 0 ||
        peer.age_sec * 1000 + now() - at > 1000 ||
        !Number.isFinite(peer.dist_to_prev) || peer.dist_to_prev <= 0) return [];
      return [{ from: chain[index], to, m: peer.dist_to_prev }];
    });
    const boxes = Array.isArray(packet.boxes) ? packet.boxes.filter(box => box &&
      [box.x, box.y].every(Number.isFinite) && typeof box.color === 'string').slice(0, 2).map(box => ({
      color: box.color, x: box.x, y: box.y,
      detectedAt: typeof box.detectedAt === 'string' ? box.detectedAt : null,
    })) : [];
    const mission = drone.role === 'Лидер' ? {
      runId: typeof packet.run_id === 'string' ? packet.run_id : undefined,
      phase: stages.get(packet.stage) ?? packet.stage,
      markerId: packet.marker_decoded === true && [0, 3, 12, 15].includes(packet.marker_id) ? packet.marker_id : null,
      trace: Array.isArray(packet.trace) ? packet.trace.filter(p => Array.isArray(p) && p.length === 2 &&
        p.every(Number.isFinite)).slice(-120).map(([x, y]) => ({ x, y })) : [],
      grid: packet.grid && ['origin_x', 'origin_y', 'step'].every(key => Number.isFinite(packet.grid[key])) &&
        packet.grid.step > 0 ? { x: packet.grid.origin_x, y: packet.grid.origin_y, step: packet.grid.step } : null,
      chain, distances, boxes,
    } : null;
    const role = drone.role !== 'Лидер' && [1, 2].includes(packet.slot) ? `Ведомый №${packet.slot}` : drone.role;
    return { id: drone.id, name: drone.name, role, reachable: true, position, mission, groundVision: null };
  }

  return { receive, report };
}
