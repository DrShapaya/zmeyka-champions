import { duration, figures, positionAt, rehearse } from './rehearsal.js';
import { detectBoxCandidates } from './apple-detector.js';
import { mountRouteEditor } from './route-editor.js';
import { classifyExchange } from './swarm-status.js';

const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
const inputs = [...ui.checks.querySelectorAll('input')];
const checksByMode = { demo: new Set(), live: new Set() };
const ctx = ui.map.getContext('2d');
const mapDroneColors = ['#fafafa', '#c9c9c9', '#a8a8a8'];
let mode = 'demo';
let mission = 'idle';
let startedAt = 0;
let frame = 0;
let elapsed = 0;
let liveFleet = null;
let liveError = false;
let liveRequest = null;
let liveCompletion = null;
let zoom = 1;
const journal = { demo: [], live: [] };
const timeFormat = new Intl.DateTimeFormat('ru-RU', { timeStyle: 'medium' });
const query = new URLSearchParams(location.search);
const configuredGridStep = Number(query.get('grid'));
const fieldGridStep = Number.isFinite(configuredGridStep) && configuredGridStep >= .05 && configuredGridStep <= 10
  ? configuredGridStep : null;
let lastLiveStatus = '';
let liveCheckedAt = null;
let cameraCatalog = '';
let visionFrame = null;
let visionLoad = 0;
let cameraCheckPending = false;
let cameraPreviewUrl;
let soloPending = false;
let soloPolling = false;
let soloCommandVersion = 0;
let soloStatus = null;
let competition = false;
let radioPending = false;
let monitorReports = [];
let monitorRequest = null;
let monitorCheckedAt = null;
let monitorRun = null;
let monitorCadence = null;
const trails = new Map();
const visionCanvas = ui['vision-frame'];
const visionCtx = visionCanvas.getContext('2d', { willReadFrequently: true });
let rehearsal = rehearse(0, 1);

function demoDrones() {
  return rehearsal.drones;
}

function node(tag, value = '', className = '') {
  const element = document.createElement(tag);
  element.textContent = value;
  element.className = className;
  return element;
}

function link(label, href) {
  const element = node('a', label);
  element.href = href;
  element.target = '_blank';
  element.rel = 'noopener noreferrer';
  return element;
}

function position(drone) {
  return positionAt(drone.track, elapsed);
}

function addEvent(text) {
  journal[mode].unshift({ text, time: new Date() });
  if (journal[mode].length > 20) journal[mode].pop();
  renderEvents();
}

function renderEvents() {
  const rows = journal[mode].map(event => {
    const row = node('li', '', 'event-row');
    const label = node('span');
    const dot = node('i', '', 'event-dot');
    dot.setAttribute('aria-hidden', 'true');
    label.append(dot, node('span', event.text));
    const time = node('time', timeFormat.format(event.time));
    time.dateTime = event.time.toISOString();
    row.append(label, time);
    return row;
  });
  if (!rows.length) rows.push(node('li', 'События появятся после первой проверки или запуска.', 'muted empty'));
  ui.events.replaceChildren(...rows);
}

function renderSummary() {
  const demo = mode === 'demo';
  const onlineIds = new Set([
    ...(liveFleet ?? []).filter(drone => drone.reached).map(drone => drone.id),
    ...monitorReports.filter(report => report.reachable).map(report => report.id),
  ]);
  const configured = liveFleet?.length ?? (monitorReports.length || null);
  const peerCount = liveFleet?.reduce((max, drone) => Math.max(max, drone.swarm?.peers.length ?? 0), 0);
  const swarmCheck = liveFleet?.some(drone => drone.swarm);
  const fleetValue = demo ? demoDrones().length : configured == null ? null : onlineIds.size;
  ui['metric-fleet'].textContent = fleetValue == null ? '—' : String(fleetValue).padStart(2, '0');
  ui['metric-fleet-note'].textContent = demo ? 'в симуляции' : configured == null ? 'нет данных' : `из ${configured} на связи`;
  ui['metric-link'].textContent = demo ? (checksByMode.demo.has('peers') ? 'ОК' : '—') : (swarmCheck ? String(peerCount) : '—');
  ui['metric-link-note'].textContent = demo ? 'проверка обмена' : 'соседей ESP-NOW';
  const liveMission = leaderMission();
  const boxes = demo ? rehearsal.boxes.filter(box => box.at <= elapsed) : liveBoxes();
  const boxCount = demo ? boxes.length : leaderMission() ?
    (new Set([...(boxes ?? []), ...liveObservations()].map(box => box.color))).size : null;
  ui['metric-vision'].textContent = boxCount == null ? '—' : String(boxCount).padStart(2, '0');
  const modelTime = Math.floor(elapsed / duration * rehearsal.result.elapsed);
  ui['metric-mission'].textContent = demo ? `${Math.floor(modelTime / 60)}:${String(modelTime % 60).padStart(2, '0')}` : phaseLabel(liveMission?.phase);
  ui['metric-mission-note'].textContent = demo ? 'время модели' : 'этап с борта';
}

function leaderMission() {
  return monitorReports.find(report => report.role === 'Лидер')?.mission;
}

function label(value) {
  return typeof value === 'string' && value.trim() ? value.slice(0, 100) : '—';
}

function phaseLabel(value) {
  return label(value).replace(/поиск (?:«яблок»|яблок(?!\p{L}))/giu, 'Поиск ящиков');
}

function liveBoxes() {
  const mission = leaderMission();
  const boxes = mission?.boxes ?? mission?.apples;
  return Array.isArray(boxes) ? boxes.filter(box => box && Number.isFinite(box.x) && Number.isFinite(box.y)).slice(0, 2) : null;
}

function liveObservations() {
  const observations = leaderMission()?.boxObservations;
  return Array.isArray(observations) ? observations
    .filter(box => box && Number.isFinite(box.pixelX) && Number.isFinite(box.pixelY)).slice(0, 2) : [];
}

function drawMap() {
  const { width, height } = ui.map.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (ui.map.width !== pixelWidth || ui.map.height !== pixelHeight) {
    ui.map.width = pixelWidth;
    ui.map.height = pixelHeight;
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const station = mode === 'live' && !competition &&
    liveFleet?.find(drone => drone.swarm?.peers.some(peer => peer.x !== null && peer.y !== null));
  const positioned = monitorReports.filter(report => report.position);
  const leaderFrame = positioned.find(report => report.role === 'Лидер')?.position.frame ?? positioned[0]?.position.frame;
  const monitored = positioned.filter(report => report.position.frame === leaderFrame);
  const peers = !monitored.length && station ? station.swarm.peers.filter(peer => peer.x !== null && peer.y !== null) : [];
  const boxes = mode === 'live' ? liveBoxes() ?? [] : rehearsal.boxes.filter(item => item.at <= elapsed);
  const liveMission = mode === 'live' ? leaderMission() : null;
  const grid = liveMission?.grid;
  const onboardTrace = liveMission?.trace ?? [];
  const coordinates = mode === 'live' ? [
    ...peers, ...monitored.map(report => report.position), ...boxes, ...onboardTrace,
    ...(grid ? [grid, { x: grid.x + 3 * grid.step, y: grid.y + 3 * grid.step }] : []),
    ...monitored.flatMap(report => trails.get(report.id) ?? []),
  ] : [];
  const rangeX = Math.max(mode === 'live' ? 3 : 6, ...coordinates.map(point => Math.abs(point.x)));
  const rangeY = Math.max(mode === 'live' ? 3 : 4, ...coordinates.map(point => Math.abs(point.y)));
  const scale = Math.max(.001, Math.min((width - 78) / (rangeX * 2), (height - 65) / (rangeY * 2)) * zoom);
  const x = value => width / 2 + value * scale;
  const y = value => height / 2 - value * scale;

  const baseStep = mode === 'live' ? grid?.step ?? fieldGridStep ?? 1 : 1;
  const gridUnits = baseStep * Math.max(1, Math.ceil(16 / (scale * baseStep)));
  const gridStep = gridUnits * scale;
  for (let dx = -Math.ceil(width / gridStep / 2); !grid && dx <= width / gridStep / 2; dx++) {
    const column = width / 2 + dx * gridStep;
    line(column, 0, column, height, dx === 0);
  }
  for (let dy = -Math.ceil(height / gridStep / 2); !grid && dy <= height / gridStep / 2; dy++) {
    const row = height / 2 + dy * gridStep;
    line(0, row, width, row, dy === 0);
  }
  if (grid) {
    const endX = grid.x + 3 * grid.step;
    const endY = grid.y + 3 * grid.step;
    for (let index = 0; index < 4; index++) {
      const column = x(grid.x + index * grid.step);
      const row = y(grid.y + index * grid.step);
      line(column, y(grid.y), column, y(endY), false);
      line(x(grid.x), row, x(endX), row, false);
    }
  }
  ui['map-scale'].textContent = `${gridUnits.toLocaleString('ru-RU', { maximumFractionDigits: 3 })} м`;
  ui['map-scale'].style.width = `${gridStep}px`;
  ui['zoom-out'].disabled = zoom <= .75;
  ui['zoom-in'].disabled = zoom >= 2.25;
  ui['zoom-reset'].disabled = zoom === 1;

  ctx.font = '12px Consolas, monospace';
  ctx.fillStyle = '#bdbdbd';
  ctx.fillText('0,0', x(0) + 7, y(0) + 15);
  ctx.fillText('+X', width - 27, y(0) - 8);
  if (mode === 'live') {
    ui['map-empty'].hidden = Boolean(monitored.length || peers.length || boxes.length);
    ui['map-caption'].textContent = monitored.length ? `ArUco · ${leaderFrame || 'кадр без имени'} · ${grid ? 'сетка с борта' : fieldGridStep ? 'сетка полигона от (0,0)' : 'метрическая сетка'}` :
      station ? `Позиции соседей по данным «${station.name}» · метры` : 'Ожидаем координаты с борта';
    for (const peer of peers) marker(`#${peer.id}`, peer.x, peer.y, mapDroneColors[0]);
    for (const report of monitored) {
      const color = mapDroneColors[report.role === 'Лидер' ? 0 : report.role?.includes('1') ? 1 : 2];
      ctx.strokeStyle = color;
      ctx.globalAlpha = .72;
      ctx.beginPath();
      const points = report.role === 'Лидер' && onboardTrace.length ? onboardTrace : trails.get(report.id) ?? [];
      points.forEach((point, index) => {
        if (index === 0) ctx.moveTo(x(point.x), y(point.y));
        else ctx.lineTo(x(point.x), y(point.y));
      });
      ctx.stroke();
      ctx.globalAlpha = 1;
      marker(`${report.role ?? 'Дрон'} · ${report.name}`, report.position.x, report.position.y, color);
    }
    for (const box of boxes) boxMarker(box);
    return;
  }
  ctx.fillStyle = '#ffffff04';
  ctx.fillRect(x(-5.65), y(3.55), 11.3 * scale, 7.1 * scale);
  ctx.strokeStyle = '#767676';
  ctx.strokeRect(x(-5.65), y(3.55), 11.3 * scale, 7.1 * scale);
  for (const [index, drone] of demoDrones().entries()) {
    ctx.strokeStyle = mapDroneColors[index];
    ctx.globalAlpha = .72;
    ctx.beginPath();
    const flown = drone.track.filter(([at]) => at <= elapsed);
    flown.push([elapsed, ...position(drone)]);
    flown.forEach(([, px, py], index) => {
      if (index === 0) ctx.moveTo(x(px), y(py));
      else ctx.lineTo(x(px), y(py));
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  for (const box of boxes) boxMarker(box);
  for (const [index, drone] of demoDrones().entries()) {
    const [px, py] = position(drone);
    marker(drone.name, px, py, mapDroneColors[index]);
  }

  function boxMarker(box) {
    ctx.fillStyle = '#181818';
    ctx.strokeStyle = '#e4e4e4';
    ctx.fillRect(x(box.x) - 5, y(box.y) - 5, 10, 10);
    ctx.strokeRect(x(box.x) - 5, y(box.y) - 5, 10, 10);
  }
  function marker(label, px, py, color) {
    const markerX = x(px);
    const markerY = y(py);
    if (markerX < 0 || markerX > width || markerY < 0 || markerY > height) return;
    ctx.strokeStyle = color;
    ctx.globalAlpha = .5;
    ctx.beginPath();
    ctx.arc(markerX, markerY, 12, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(markerX, markerY, 5, 0, Math.PI * 2);
    ctx.fill();
    const labelWidth = ctx.measureText(label).width;
    const preferredX = px > rangeX / 2 ? markerX - 13 - labelWidth : markerX + 13;
    const labelX = Math.max(8, Math.min(width - labelWidth - 8, preferredX));
    const labelY = Math.max(17, markerY - 13);
    ctx.fillStyle = '#181818';
    ctx.fillRect(labelX - 5, labelY - 13, labelWidth + 10, 18);
    ctx.fillStyle = color;
    ctx.fillText(label, labelX, labelY);
  }
}

function line(x1, y1, x2, y2, axis) {
  ctx.strokeStyle = axis ? '#575757' : '#303030';
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function renderFleet() {
  const fleet = mode === 'demo' ? demoDrones() : liveFleet ?? monitorReports;
  ui['fleet-count'].textContent = !fleet.length && mode === 'live' ? '—' : String(fleet.length);
  if (!fleet.length) {
    ui.fleet.replaceChildren(node('p', liveError ? 'Сервер панели не ответил.' : 'Запрашиваем телеметрию…', 'muted empty'));
    return;
  }
  const active = document.activeElement;
  const focusedLink = active?.tagName === 'A' && ui.fleet.contains(active) ? active.href : null;
  ui.fleet.replaceChildren(...fleet.map(drone => {
    const row = node('div', '', 'drone-row');
    const info = node('div', '', 'drone-info');
    const description = node('div');
    const badge = node('span', '⌖', 'drone-icon');
    badge.setAttribute('aria-hidden', 'true');
    description.append(node('strong', drone.name));
    info.append(badge, description);
    row.append(info);
    if (mode === 'demo') {
      const [x, y, z] = position(drone).map(value => value.toFixed(1));
      description.append(node('p', `X ${x} · Y ${y} · Z ${z} м · АКБ ${drone.battery}%`));
      row.append(node('span', mission === 'running' && Number(z) > 0 ? 'В воздухе' : 'На земле', 'tag'));
    } else {
      const ros = drone.ros === true ? 'ROS активен' : drone.ros === false ? 'ROS неактивен' : 'ROS —';
      const px4 = drone.connected === true ? 'PX4 подключён' : drone.connected === false ? 'PX4 отключён' : 'PX4 —';
      const voltage = Number.isFinite(drone.voltage) ? `${drone.voltage.toFixed(2)} В` : '—';
      const report = monitorReports.find(item => item.id === drone.id);
      if (drone.role) description.append(node('p', drone.role));
      if (report?.position) {
        const { x, y, z } = report.position;
        description.append(node('p', `X ${x.toFixed(2)} · Y ${y.toFixed(2)} · Z ${z.toFixed(2)} м`));
      }
      if (!document.body.classList.contains('judge-view')) {
        description.append(node('p', drone.reached ? `${px4} · ${ros} · Питание ${voltage}` : 'Нет ответа от систем стенда', drone.reached ? '' : 'offline'));
      } else {
        row.append(node('span', report?.position ? 'Позиция актуальна' : 'Нет позиции', 'tag'));
        return row;
      }
      if (typeof drone.armed === 'boolean') {
        const armed = drone.armed ? 'Моторы разблокированы' : 'Моторы заблокированы';
        description.append(node('p', drone.flightMode ? `${armed} · ${drone.flightMode}` : armed));
      }
      if (drone.swarm) {
        description.append(node('p', `ESP-NOW ${drone.swarm.bridge ? 'активен' : 'не готов'} · Соседей с актуальными данными: ${drone.swarm.peers.length}`));
      }
      if (Number.isInteger(drone.expectedSwarmNetworkId)) {
        const observed = drone.swarm?.networkId;
        const mismatch = Number.isInteger(observed) && observed !== drone.expectedSwarmNetworkId;
        description.append(node('p', `ID сети: ${observed ?? '—'} · Назначено: ${drone.expectedSwarmNetworkId}`, mismatch ? 'offline' : ''));
      }
      if (drone.host) {
        const links = node('div', '', 'drone-links');
        links.append(
          link('QGC', `http://${drone.host}:8085/`),
          link('Камера', `http://${drone.host}:8080/`),
          link('Рой', `http://${drone.host}/swarm_setting`),
          link('3D-карта', `http://${drone.host}:8888/rviz.html`),
        );
        row.append(links);
      }
    }
    return row;
  }));
  if (focusedLink) [...ui.fleet.querySelectorAll('a')].find(item => item.href === focusedLink)?.focus({ preventScroll: true });
}

function renderDetections() {
  const demo = mode === 'demo';
  const mapped = liveBoxes();
  const detections = demo ? rehearsal.boxes.filter(box => box.at <= elapsed) :
    [...(mapped ?? []), ...liveObservations().filter(box => !mapped?.some(item => item.color === box.color))];
  ui['vision-count'].textContent = detections ? String(detections.length) : '—';
  const content = (detections ?? []).map((box, index) => {
    const row = node('div', '', 'detection-row');
    const info = node('div');
    const detectionTime = box.detectedAt == null ? NaN : new Date(box.detectedAt).getTime();
    const details = Number.isFinite(box.x) && Number.isFinite(box.y) ?
      `X ${box.x.toFixed(2)} м · Y ${box.y.toFixed(2)} м` :
      `Пиксель (${box.pixelX}, ${box.pixelY}) · координаты карты ожидаются`;
    info.append(node('strong', demo ? box.name : `Ящик ${index + 1} · ${label(box.color)}`),
      node('p', demo ? `${details} · +${box.simulatedAt} с` :
        `${details} · ${Number.isFinite(detectionTime) ? timeFormat.format(detectionTime) : 'время не получено'}`));
    row.append(info);
    return row;
  });
  if (!content.length) {
    content.push(node('p', !demo && !leaderMission() ? 'Ожидаем результаты распознавания с борта.' : 'Ящики пока не обнаружены.', 'muted empty'));
  }
  ui.detections.replaceChildren(...content);
}

function renderControls() {
  const count = checksByMode[mode].size;
  const demo = mode === 'demo';
  const running = mission === 'running';
  const focusedAction = document.activeElement;
  ui.progress.textContent = `${count} / ${inputs.length}`;
  ui['progress-fill'].style.width = `${count / inputs.length * 100}%`;
  ui.checks.disabled = demo && running;
  ui.scenario.disabled = running;
  ui['marker-demo'].disabled = running;
  ui['fail-demo'].disabled = running || Number(ui.scenario.value) === 1;
  ui.launch.disabled = !demo || running;
  ui.launch.hidden = running;
  ui.stop.hidden = !running;
  ui.phase.hidden = !running;
  if (demo && running && focusedAction === ui.launch) ui.stop.focus({ preventScroll: true });
  if (demo && !running && focusedAction === ui.stop) ui.launch.focus({ preventScroll: true });

  const messages = {
    idle: 'Учебная симуляция готова к запуску.',
    running: '',
    complete: `Фигура завершена · в строю ${rehearsal.result.assembled} · максимум за фигуру по PDF: ${rehearsal.result.figureMax}`,
    stopped: 'Учебная миссия остановлена.',
  };
  ui['mission-status'].textContent = messages[mission];
  renderSummary();
}

function renderMode() {
  const demo = mode === 'demo';
  const showStandControls = !demo && !competition && !document.body.classList.contains('judge-view');
  realFlight?.setEnabled(showStandControls);
  ui['camera-lab-link'].hidden = !showStandControls;
  ui['demo-mode'].setAttribute('aria-pressed', demo);
  ui['live-mode'].setAttribute('aria-pressed', !demo);
  ui['mode-note'].textContent = demo ? 'Учебный полигон · лидер №31' : 'Команда «Чемпионы» · Обрик №31';
  ui.rehearsal.hidden = !demo;
  ui.monitor.hidden = demo;
  ui['solo-controls'].hidden = demo || competition || document.body.classList.contains('judge-view');
  ui['board-status'].hidden = demo;
  ui['map-caption'].textContent = demo ? 'Локальные координаты · метры' : 'Координаты появятся после подключения источника';
  ui['map-empty'].hidden = demo;
  ui['route-legend'].hidden = false;
  ui['map-source'].textContent = demo ? 'План XY' : 'ESP-NOW';
  ui.refresh.hidden = demo;
  ui['judge-view'].hidden = demo;
  ui['fleet-note'].textContent = demo ? 'Телеметрия учебного сценария' : 'ROS, полётный контроллер и питание';
  ui['check-note'].textContent = demo ? 'Техника безопасности и 4 проверки на земле' : 'Отметки оператора после проверки экспертом';
  ui['check-guidance'].hidden = demo;
  ui['vision-note'].textContent = demo ? 'Два ящика в учебном сценарии' : 'Наземная проверка распознавания ящиков';
  ui['ground-vision'].hidden = demo;
  ui['vision-check-controls'].hidden = demo;
  inputs.forEach(input => { input.checked = checksByMode[mode].has(input.id); });
  renderControls();
  renderFleet();
  renderDetections();
  renderEvents();
  drawMap();
  renderRadio();
  renderBoardStatus();
}

function renderBoardStatus() {
  const leader = liveFleet?.find(drone => drone.role === 'Лидер');
  const contact = soloStatus && soloStatus.state !== 'unavailable' && soloStatus.state !== 'uncertain';
  const ready = soloStatus?.state === 'ready' || (soloStatus?.state === 'finished' && soloStatus.ready);
  const running = soloStatus?.state === 'running';
  const values = [
    ['board-link', leader?.reached || contact ? 'Обрик на связи' : (liveCheckedAt || liveError ? 'Обрик не ответил' : 'Проверяем связь с Обриком'),
      leader?.reached || contact ? 'ok' : 'wait'],
    ['board-px4', leader?.connected === true ? 'PX4 подключён' : leader?.connected === false ? 'PX4 отключён' : 'Статус PX4 неизвестен',
      leader?.connected === true ? 'ok' : 'wait'],
    ['board-ready', ready ? 'Готов к запуску' : running ? 'Полётный сценарий выполняется' :
      soloStatus?.state === 'blocked' ? 'Запуск заблокирован' : 'Готовность не подтверждена', ready ? 'ok' : 'wait'],
  ];
  for (const [id, label, tone] of values) {
    ui[id].textContent = label;
    ui[id].dataset.tone = tone;
  }
  ui['board-reason'].textContent = soloStatus?.message ?? '';
}

function renderRadio() {
  const boards = ui['radio-boards'];
  const pairs = ui['radio-pairs'];
  const status = ui['radio-status'];
  boards.replaceChildren();
  pairs.replaceChildren();
  ui['radio-check'].disabled = mode !== 'live' || radioPending;
  if (mode !== 'live') {
    status.textContent = 'Переключитесь в режим «Стенд» для проверки реальных бортов.';
    return;
  }
  if (radioPending) {
    status.textContent = 'Читаем свежие данные ESP-NOW с каждого борта…';
    return;
  }
  if (!liveFleet?.length) {
    status.textContent = 'Ожидаем телеметрию бортов.';
    return;
  }
  status.textContent = liveFleet.length < 2
    ? 'Для проверки в обе стороны добавьте второй борт с его IP и номером в drones.json.'
    : `Обновлено в ${timeFormat.format(liveCheckedAt)}. Проверка по свежим входящим пакетам.`;
  for (const drone of liveFleet) {
    const radio = drone.swarm;
    const detail = radio
      ? `Мост ${radio.bridge ? 'активен' : 'не готов'} · сеть ${radio.networkId ?? '—'} · свежие соседи: ${radio.peers.map(peer => `№${peer.id}`).join(', ') || '—'}`
      : 'Показания ESP-NOW недоступны';
    const row = node('li');
    row.append(node('strong', drone.name), node('span', detail, 'muted'));
    boards.append(row);
  }
  for (const [index, a] of liveFleet.entries()) {
    for (const b of liveFleet.slice(index + 1)) {
      const exchange = classifyExchange(a, b);
      const detail = {
        unknown: 'Нужны номера и телеметрия обоих бортов',
        network: 'ID сети не совпадает или неизвестен',
        bridge: 'Один из мостов не готов',
        both: 'Обмен в обе стороны подтверждён',
        toA: `Только ${b.name} → ${a.name}`,
        toB: `Только ${a.name} → ${b.name}`,
        none: 'Свежих пакетов нет',
      }[exchange];
      const row = node('li');
      const indicator = node('span', detail, 'status-chip');
      indicator.dataset.tone = exchange === 'both' ? 'ok' : 'wait';
      row.append(node('strong', `${a.name} ↔ ${b.name}`), indicator);
      pairs.append(row);
    }
  }
}

function soloLeader() {
  return liveFleet?.find(drone => drone.role === 'Лидер' && drone.groundVisionPort);
}

function renderSoloStatus() {
  ui['solo-status'].textContent = soloStatus?.message ?? 'Ожидаем статус полёта с борта.';
  ui['solo-start'].disabled = competition;
  ui['solo-stop'].disabled = soloPending || !['running', 'uncertain'].includes(soloStatus?.state);
  renderBoardStatus();
}

async function updateSolo(action = 'status') {
  const leader = soloLeader();
  const polling = action === 'status';
  if (mode !== 'live' || !leader || (!polling && (competition || document.body.classList.contains('judge-view'))) ||
    soloPending || (polling && soloPolling)) return;
  if (polling) soloPolling = true;
  else {
    soloPending = true;
    soloCommandVersion++;
    renderSoloStatus();
  }
  const version = soloCommandVersion;
  try {
    const response = await fetch(`/api/solo/${encodeURIComponent(leader.id)}/${action}`, {
      method: action === 'status' ? 'GET' : 'POST',
      headers: { 'X-Flight-Control': '1' },
    });
    if (!response.ok && response.status !== 409) throw new Error('Solo status unavailable');
    const data = await response.json();
    if (version === soloCommandVersion) soloStatus = data;
  } catch {
    if (version === soloCommandVersion) {
      const uncertain = !polling || ['running', 'uncertain'].includes(soloStatus?.state);
      soloStatus = {
        state: uncertain ? 'uncertain' : 'unavailable',
        message: uncertain ? 'Связь с бортом потеряна. При необходимости перехватите управление пультом.' :
          'Мост управления полётом не ответил.',
      };
    }
  } finally {
    if (polling) soloPolling = false;
    else soloPending = false;
    renderSoloStatus();
  }
}

ui['solo-start'].onclick = () => {
  location.hash = 'route-section';
};
ui['solo-stop'].onclick = () => void updateSolo('stop');

function renderMonitor() {
  const onboard = monitorReports.some(report => report.reachable);
  const observed = leaderMission();
  const figure = figures.get(observed?.markerId);
  const active = monitorReports.some(report => report.position || report.mission || report.groundVision);
  ui['monitor-note'].textContent = active ? `Данные с борта · ${timeFormat.format(monitorCheckedAt)}` :
    onboard ? 'Мост на связи, ждём актуальные сообщения ROS' : 'Источник бортового мониторинга недоступен';
  ui['map-source'].textContent = active ? `Опрос ${timeFormat.format(monitorCheckedAt)}` :
    onboard ? 'Ожидаем сообщения ROS' : 'Нет ответа от моста';
  ui['monitor-phase'].textContent = phaseLabel(observed?.phase);
  ui['monitor-marker'].textContent = Number.isInteger(observed?.markerId) ? `ID ${observed.markerId} · ${figure ?? 'вне банка фигур'}` : '—';
  const chain = Array.isArray(observed?.chain) ? observed.chain.filter(Number.isInteger).slice(0, 3) : [];
  ui['monitor-chain'].textContent = chain.length ? chain.map(id => `№${id}`).join(' → ') : '—';
  const distances = Array.isArray(observed?.distances) ? observed.distances
    .filter(item => item && Number.isInteger(item.from) && Number.isInteger(item.to) && Number.isFinite(item.m) && item.m >= 0)
    .slice(0, 2) : [];
  ui['monitor-distances'].textContent = distances.length ? distances.map(item => `№${item.from}–№${item.to}: ${item.m.toFixed(2)} м`).join(' · ') : '—';
  const ground = monitorReports.find(report => report.role === 'Лидер')?.groundVision;
  const groundMarkers = (Array.isArray(ground?.markers) ? ground.markers : [])
    .filter(item => Number.isInteger(item?.id))
    .map(item => figures.has(item.id) ? `${item.id} (${figures.get(item.id)})` : String(item.id)).join(', ');
  const groundColors = (Array.isArray(ground?.boxes) ? ground.boxes : [])
    .filter(item => typeof item?.color === 'string').map(item => label(item.color)).join(', ');
  const groundTime = new Date(ground?.observedAt ?? '').getTime();
  ui['ground-vision'].textContent = ground ? `Камера борта · ArUco: ${groundMarkers || '—'} · Цвета: ${groundColors || '—'}` +
    (Number.isFinite(groundTime) ? ` · ${timeFormat.format(groundTime)}` : '') : 'Ожидаем результаты наземной проверки с борта.';
  renderSummary();
  renderFleet();
  renderDetections();
  drawMap();
}

async function pollMonitor() {
  if (mode !== 'live' || monitorRequest) return;
  const controller = new AbortController();
  monitorRequest = controller;
  const started = performance.now();
  try {
    const response = await fetch('/api/mission', { signal: controller.signal });
    if (!response.ok) throw new Error('Monitoring unavailable');
    const { reports, checkedAt } = await response.json();
    if (controller.signal.aborted) return;
    monitorReports = reports;
    monitorCheckedAt = checkedAt;
    const run = leaderMission()?.runId;
    if (typeof run === 'string' && run !== monitorRun) {
      trails.clear();
      monitorRun = run;
    }
    for (const report of monitorReports) {
      const point = report.position;
      if (!point) continue;
      const trail = trails.get(report.id) ?? [];
      const last = trail.at(-1);
      if (last && last.frame !== point.frame) trail.length = 0;
      if (!last || !trail.length || Math.hypot(point.x - last.x, point.y - last.y) >= .02) trail.push(point);
      if (trail.length > 600) trail.shift();
      trails.set(report.id, trail);
    }
  } catch {
    if (controller.signal.aborted) return;
    monitorReports = [];
    monitorCheckedAt = null;
  } finally {
    if (monitorRequest === controller) monitorRequest = null;
    if (mode === 'live' && !controller.signal.aborted) {
      renderMonitor();
      monitorCadence = setTimeout(pollMonitor, Math.max(0, 800 - (performance.now() - started)));
    }
  }
}

function tick(now) {
  if (mission !== 'running') return;
  const previous = elapsed;
  elapsed = Math.max(0, Math.min((now - startedAt) / 1000, duration));
  if (Math.floor(elapsed * 5) !== Math.floor(previous * 5)) {
    renderFleet();
    renderSummary();
  }
  const newBoxes = rehearsal.boxes.filter(box => previous < box.at && box.at <= elapsed);
  if (newBoxes.length) {
    renderDetections();
    for (const box of newBoxes) addEvent(`Обнаружен ${box.name.toLowerCase()}`);
  }
  for (const phase of rehearsal.phases) {
    if (previous < phase.at && phase.at <= elapsed) {
      ui.phase.textContent = phase.label;
      if (phase.at !== duration) addEvent(phase.label);
    }
  }
  if (elapsed === duration) {
    mission = 'complete';
    renderControls();
    renderFleet();
    addEvent('Учебная миссия завершена');
  }
  drawMap();
  if (mission === 'running') frame = requestAnimationFrame(tick);
}

async function pollLive() {
  if (mode !== 'live') return;
  if (liveRequest) return liveCompletion;
  const controller = new AbortController();
  liveRequest = controller;
  let finish;
  liveCompletion = new Promise(resolve => { finish = resolve; });
  ui.refresh.disabled = true;
  try {
    const response = await fetch('/api/fleet', { signal: controller.signal });
    if (!response.ok) throw new Error('Fleet API');
    const { drones, checkedAt } = await response.json();
    if (controller.signal.aborted) return;
    liveFleet = drones;
    liveCheckedAt = checkedAt;
    liveError = false;
    renderCameraOptions(drones);
    renderRadio();
    renderBoardStatus();
    if (soloLeader()) void updateSolo();
    else {
      soloStatus = null;
      renderSoloStatus();
    }
    const online = drones.filter(drone => drone.reached).length;
    const status = `Аппараты на связи: ${online} из ${drones.length}`;
    if (status !== lastLiveStatus) addEvent(status);
    lastLiveStatus = status;
  } catch {
    if (controller.signal.aborted) return;
    liveFleet = null;
    liveCheckedAt = null;
    renderCameraOptions([]);
    renderRadio();
    soloStatus = null;
    renderSoloStatus();
    liveError = true;
    const status = 'Сервер телеметрии не ответил';
    if (status !== lastLiveStatus) addEvent(status);
    lastLiveStatus = status;
  } finally {
    if (controller === liveRequest) {
      liveRequest = null;
      liveCompletion = null;
    }
    finish();
    if (mode === 'live' && !controller.signal.aborted) {
      renderFleet();
      renderSummary();
      drawMap();
      ui.refresh.disabled = false;
    }
  }
}

ui['demo-mode'].onclick = () => {
  if (mode === 'demo') return;
  liveRequest?.abort();
  liveRequest = null;
  monitorRequest?.abort();
  monitorRequest = null;
  clearTimeout(monitorCadence);
  monitorReports = [];
  setJudgeView(false);
  mode = 'demo';
  zoom = 1;
  renderMode();
};
ui['live-mode'].onclick = () => {
  if (mode === 'live') return;
  if (mission === 'running') {
    cancelAnimationFrame(frame);
    mission = 'stopped';
    ui.phase.textContent = 'Репетиция остановлена';
    addEvent('Учебная миссия остановлена при переходе на стенд');
  }
  mode = 'live';
  zoom = 1;
  liveFleet = null;
  liveCheckedAt = null;
  liveError = false;
  renderMode();
  renderMonitor();
  pollLive();
  pollMonitor();
};
ui.checks.onchange = event => {
  const input = event.target;
  if (!inputs.includes(input)) return;
  if (input.checked) checksByMode[mode].add(input.id);
  else checksByMode[mode].delete(input.id);
  addEvent(`${input.dataset.label} · ${input.checked ? 'подтверждено' : 'подтверждение снято'}`);
  renderControls();
};
ui.launch.onclick = () => {
  if (mode !== 'demo' || ui.launch.disabled) return;
  mission = 'running';
  elapsed = 0;
  startedAt = performance.now();
  ui.phase.textContent = 'Взлёт лидера';
  renderMode();
  addEvent('Учебная миссия запущена');
  frame = requestAnimationFrame(tick);
};
ui.stop.onclick = () => {
  cancelAnimationFrame(frame);
  mission = 'stopped';
  ui.phase.textContent = 'Репетиция остановлена';
  renderMode();
  addEvent('Учебная миссия остановлена');
};
function resetRehearsal() {
  if (mission === 'running') return;
  const count = Number(ui.scenario.value);
  rehearsal = rehearse(Number(ui['marker-demo'].value), count, count > 1 && ui['fail-demo'].checked);
  mission = 'idle';
  elapsed = 0;
  ui.phase.textContent = 'Ожидание запуска';
  renderMode();
}
ui.scenario.onchange = resetRehearsal;
ui['marker-demo'].onchange = resetRehearsal;
ui['fail-demo'].onchange = resetRehearsal;

function renderCameraOptions(drones) {
  const catalog = drones.map(drone => `${drone.id}:${drone.name}:${drone.groundVisionPort ?? ''}`).join(',');
  if (catalog === cameraCatalog) return;
  const before = ui['vision-drone'].value;
  cameraCatalog = catalog;
  if (drones.length) {
    ui['vision-drone'].replaceChildren(...drones.map(drone => {
      const option = node('option', drone.name);
      option.value = drone.id;
      option.dataset.groundVision = Boolean(drone.groundVisionPort);
      return option;
    }));
    if (drones.some(drone => drone.id === before)) ui['vision-drone'].value = before;
  } else {
    ui['vision-drone'].replaceChildren(node('option', 'Нет данных стенда'));
  }
  ui['vision-drone'].disabled = !drones.length;
  ui['vision-snapshot'].disabled = !drones.length;
  updateCameraCheckButton();
}

function updateCameraCheckButton() {
  const selected = ui['vision-drone'].selectedOptions[0];
  ui['vision-check'].disabled = cameraCheckPending || selected?.dataset.groundVision !== 'true';
  ui['vision-check-last'].disabled = ui['vision-check'].disabled;
  ui['vision-snapshot'].disabled = cameraCheckPending || !cameraCatalog;
}

function showCameraCheckResult(name, result) {
  const markers = result.markers.map(marker => marker.figure ? `${marker.id} (${marker.figure})` : marker.id);
  const message = `${name} · Коробки ${result.boxes.length}/2: ${result.boxes.join(', ') || '—'} · ArUco: ${markers.join(', ') || '—'}`;
  ui['vision-check-result'].textContent = message;
  return message;
}

function analyzeFrame() {
  if (!visionFrame) return;
  const colors = [ui['vision-a'].value, ui['vision-b'].value];
  const candidates = colors.map(color => {
    const rgb = color.slice(1).match(/../g).map(channel => Number.parseInt(channel, 16));
    return detectBoxCandidates(visionFrame.pixels, rgb);
  });
  visionFrame.results = candidates.map((regions, index) => ({ color: colors[index], count: regions.length }));
  visionCtx.putImageData(visionFrame.pixels, 0, 0);
  visionCtx.lineWidth = Math.max(2, visionCanvas.width / 235);
  const overlays = ['#ffce88', '#66d9f4'];
  for (const [index, regions] of candidates.entries()) {
    visionCtx.strokeStyle = overlays[index];
    visionCtx.setLineDash(index === 0 ? [] : [7, 5]);
    for (const box of regions) visionCtx.strokeRect(box.x, box.y, box.width, box.height);
  }
  visionCtx.setLineDash([]);
  ui['vision-result'].textContent = `Кандидаты: цвет А — ${candidates[0].length}, цвет Б — ${candidates[1].length}. Сверьте рамки с контрольными ящиками.`;
}

async function loadFrame(blob, source, request) {
  if (blob.size > 15_000_000) throw new Error('Файл больше 15 МБ.');
  const bitmap = await createImageBitmap(blob);
  try {
    if (request !== visionLoad) return;
    const scale = Math.min(1, 960 / Math.max(bitmap.width, bitmap.height));
    visionCanvas.width = Math.max(1, Math.round(bitmap.width * scale));
    visionCanvas.height = Math.max(1, Math.round(bitmap.height * scale));
    visionCtx.clearRect(0, 0, visionCanvas.width, visionCanvas.height);
    visionCtx.drawImage(bitmap, 0, 0, visionCanvas.width, visionCanvas.height);
    visionFrame = { pixels: visionCtx.getImageData(0, 0, visionCanvas.width, visionCanvas.height), source, time: Date.now() };
    hideCameraPreview();
    visionCanvas.hidden = false;
    ui['vision-placeholder'].hidden = true;
    ui['vision-clear'].disabled = false;
    ui['vision-source'].textContent = `${source} · ${timeFormat.format(visionFrame.time)}`;
    analyzeFrame();
    addEvent(`Кадр для проверки: ${source}`);
  } finally {
    bitmap.close();
  }
}

function hideCameraPreview() {
  const image = ui['vision-live-frame'];
  image.hidden = true;
  image.removeAttribute('src');
  if (cameraPreviewUrl) URL.revokeObjectURL(cameraPreviewUrl);
  cameraPreviewUrl = undefined;
}

async function showCameraPreview(endpoint, name) {
  const response = await fetch(endpoint).catch(() => null);
  if (response?.status !== 200) return;
  const image = ui['vision-live-frame'];
  const url = URL.createObjectURL(await response.blob());
  if (cameraPreviewUrl) URL.revokeObjectURL(cameraPreviewUrl);
  cameraPreviewUrl = url;
  image.src = url;
  image.hidden = false;
  visionFrame = null;
  visionCanvas.hidden = true;
  ui['vision-placeholder'].hidden = true;
  ui['vision-clear'].disabled = false;
  ui['vision-source'].textContent = `${name} · Обработанный кадр · ${timeFormat.format(Date.now())}`;
  ui['vision-result'].textContent = '';
}

async function watchCameraCheck(camera, name, runId, start = false) {
  const endpoint = `${camera}/check`;
  const headers = { 'X-Camera-Check': '1' };
  const status = ui['vision-check-result'];
  let canStart = start;
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    if (canStart) {
      const request = await fetch(endpoint, {
        method: 'POST',
        headers: { ...headers, 'X-Camera-Run': runId },
      }).catch(() => null);
      if (request?.status === 409) {
        status.textContent = `${name} · Проверка уже выполняется. Откройте «Последний результат».`;
        return null;
      }
      if (request?.status === 400) throw new Error('Invalid run identifier');
      if (request?.ok) canStart = false;
    }

    const progress = await fetch(endpoint, { headers }).catch(() => null);
    if (!progress?.ok) {
      status.textContent = `${name} · Ждём восстановления связи с бортом…`;
    } else {
      const result = await progress.json();
      if (result.runId === runId) {
        canStart = false;
        if (result.state === 'error') throw new Error(result.error);
        if (result.frames) {
          status.textContent = `${showCameraCheckResult(name, result)} · кадров: ${result.frames}`;
          await showCameraPreview(`${camera}/frame`, name).catch(() => {});
        } else {
          status.textContent = `${name} · Ожидаем первый кадр с борта…`;
        }
        if (result.state === 'done') return result;
      }
    }
    await new Promise(resolve => setTimeout(resolve, 750));
  }
  throw new Error('Camera check timed out');
}

ui['vision-file'].onchange = async () => {
  const [file] = ui['vision-file'].files;
  if (!file) return;
  const request = ++visionLoad;
  try {
    await loadFrame(file, `Файл «${file.name}»`, request);
  } catch {
    if (request === visionLoad) ui['vision-result'].textContent = 'Не удалось прочитать изображение. Выберите файл до 15 МБ.';
  }
};

ui['vision-snapshot'].onclick = async () => {
  const request = ++visionLoad;
  const select = ui['vision-drone'];
  const name = select.selectedOptions[0].textContent;
  ui['vision-snapshot'].disabled = true;
  ui['vision-result'].textContent = 'Запрашиваем кадр с камеры…';
  try {
    const response = await fetch(`/api/camera/${encodeURIComponent(select.value)}`);
    if (!response.ok) throw new Error('Camera unavailable');
    await loadFrame(await response.blob(), `Бортовая камера · ${name}`, request);
  } catch {
    if (request === visionLoad) ui['vision-result'].textContent = 'Дрон не отдал свежий кадр. Проверьте связь с бортом и камеру.';
  } finally {
    updateCameraCheckButton();
  }
};

ui['vision-drone'].onchange = updateCameraCheckButton;
ui['vision-check-last'].onclick = async () => {
  const select = ui['vision-drone'];
  const name = select.selectedOptions[0].textContent;
  const status = ui['vision-check-result'];
  const camera = `/api/camera/${encodeURIComponent(select.value)}`;
  const endpoint = `${camera}/check`;
  cameraCheckPending = true;
  updateCameraCheckButton();
  status.textContent = `${name} · Читаем последний результат…`;
  try {
    const response = await fetch(endpoint, { headers: { 'X-Camera-Check': '1' } });
    if (!response.ok) throw new Error('Camera check status unavailable');
    const result = await response.json();
    if (result.state === 'done') showCameraCheckResult(name, result);
    else if (result.state === 'running') {
      const completed = await watchCameraCheck(camera, name, result.runId);
      if (completed) showCameraCheckResult(name, completed);
    }
    else status.textContent = `${name} · Завершённой проверки пока нет.`;
  } catch {
    status.textContent = `${name} · Не удалось получить результат с борта.`;
  } finally {
    cameraCheckPending = false;
    updateCameraCheckButton();
  }
};
ui['vision-check'].onclick = async () => {
  const select = ui['vision-drone'];
  const status = ui['vision-check-result'];
  const name = select.selectedOptions[0].textContent;
  const camera = `/api/camera/${encodeURIComponent(select.value)}`;
  cameraCheckPending = true;
  hideCameraPreview();
  ui['vision-placeholder'].hidden = !visionCanvas.hidden;
  updateCameraCheckButton();
  status.textContent = `${name} · Наземная проверка выполняется на борту…`;
  try {
    const result = await watchCameraCheck(camera, name, crypto.randomUUID(), true);
    if (result) addEvent(showCameraCheckResult(name, result));
  } catch {
    status.textContent = `${name} · Проверка не выполнена. Проверьте SSH-туннель и журнал на борту.`;
  } finally {
    cameraCheckPending = false;
    updateCameraCheckButton();
  }
};

ui['vision-clear'].onclick = () => {
  visionLoad++;
  visionFrame = null;
  hideCameraPreview();
  visionCanvas.hidden = true;
  ui['vision-placeholder'].hidden = false;
  ui['vision-clear'].disabled = true;
  ui['vision-file'].value = '';
  ui['vision-source'].textContent = '';
  ui['vision-result'].textContent = 'Выберите цвет вручную или нажмите на ящик в загруженном кадре.';
};

ui['vision-a'].oninput = analyzeFrame;
ui['vision-b'].oninput = analyzeFrame;
visionCanvas.onclick = event => {
  if (!visionFrame) return;
  const bounds = visionCanvas.getBoundingClientRect();
  const x = Math.min(visionCanvas.width - 1, Math.floor((event.clientX - bounds.left) * visionCanvas.width / bounds.width));
  const y = Math.min(visionCanvas.height - 1, Math.floor((event.clientY - bounds.top) * visionCanvas.height / bounds.height));
  const offset = (y * visionCanvas.width + x) * 4;
  const rgb = visionFrame.pixels.data.slice(offset, offset + 3);
  const color = `#${Array.from(rgb, value => value.toString(16).padStart(2, '0')).join('')}`;
  ui[`vision-${ui['vision-sample'].value}`].value = color;
  analyzeFrame();
};

ui['export-evidence'].onclick = () => {
  const report = {
    generatedAt: new Date().toISOString(),
    mode: mode === 'demo' ? 'rehearsal' : 'ground-monitor',
    simulation: mode === 'demo' && mission === 'complete' ? rehearsal.result : null,
    checklist: inputs.map(input => ({ name: input.dataset.label, operatorConfirmed: checksByMode[mode].has(input.id) })),
    events: journal[mode].slice().reverse(),
    telemetry: mode === 'live' && liveFleet ? { checkedAt: new Date(liveCheckedAt).toISOString(), drones: liveFleet } : null,
    monitoring: mode === 'live' && monitorCheckedAt ? {
      checkedAt: new Date(monitorCheckedAt).toISOString(),
      runId: monitorRun,
      reports: monitorReports,
      trails: Object.fromEntries(trails),
    } : null,
    frame: visionFrame ? { source: visionFrame.source, time: new Date(visionFrame.time).toISOString(), candidates: visionFrame.results } : null,
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
  const download = node('a');
  download.href = url;
  download.download = `obrik-${mode}-report.json`;
  download.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

function setJudgeView(enabled) {
  document.body.classList.toggle('judge-view', enabled);
  ui['judge-view'].setAttribute('aria-pressed', enabled);
  ui['judge-view'].textContent = enabled ? 'Вернуть стенд' : 'Экран эксперта';
  ui['solo-controls'].hidden = enabled || competition || mode !== 'live';
  const showStandControls = !enabled && !competition && mode === 'live';
  realFlight?.setEnabled(showStandControls);
  ui['camera-lab-link'].hidden = !showStandControls;
  if (mode === 'live') {
    ui['fleet-note'].textContent = enabled ? 'Актуальные координаты с борта' : 'ROS, полётный контроллер и питание';
    renderFleet();
  }
  renderSection();
}

ui['judge-view'].onclick = () => setJudgeView(!document.body.classList.contains('judge-view'));
ui.refresh.onclick = () => {
  pollLive();
  clearTimeout(monitorCadence);
  pollMonitor();
};
ui['radio-check'].onclick = async () => {
  radioPending = true;
  renderRadio();
  try { await pollLive(); }
  finally {
    radioPending = false;
    renderRadio();
  }
};

const sectionCards = {
  overview: ['.mission-panel', '#map-panel', '#fleet-section', '.recognition'],
  'route-section': ['#route-section', '#map-panel'],
  'fleet-section': ['#fleet-section', '#radio-section'],
  'vision-lab': ['#vision-lab', '.recognition'],
  'check-section': ['#check-section'],
  activity: ['#activity'],
};
const pageTitles = {
  overview: 'Мониторинг миссии', 'route-section': 'Карта и маршрут', 'fleet-section': 'Аппараты и связь',
  'vision-lab': 'Камера', 'check-section': 'Допуск', activity: 'Журнал',
};
function renderSection() {
  const requested = location.hash.slice(1);
  const page = !document.body.classList.contains('judge-view') && Object.hasOwn(sectionCards, requested)
    ? requested : 'overview';
  const active = sectionCards[page];
  document.body.dataset.section = page;
  for (const selector of new Set(Object.values(sectionCards).flat())) {
    document.querySelector(selector).hidden = !active.includes(selector);
  }
  document.querySelector('.summary').hidden = page !== 'overview';
  ui['page-title'].textContent = pageTitles[page];
  for (const link of document.querySelectorAll('.section-nav a')) {
    if (link.hash === `#${page}`) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  drawMap();
}

window.addEventListener('hashchange', () => {
  renderSection();
  window.scrollTo(0, 0);
});
ui['zoom-in'].onclick = () => { zoom = Math.min(2.25, zoom + .25); drawMap(); };
ui['zoom-out'].onclick = () => { zoom = Math.max(.75, zoom - .25); drawMap(); };
ui['zoom-reset'].onclick = () => { zoom = 1; drawMap(); };
new ResizeObserver(drawMap).observe(ui.map);
const routeEditor = mountRouteEditor(ui);
let realFlight;
renderSection();
setInterval(pollLive, 3000);
try {
  const response = await fetch('/api/panel-mode');
  if (!response.ok) throw new Error('Panel mode unavailable');
  ({ competition } = await response.json());
} catch {
  competition = true;
}
ui['real-flight-controls'].hidden = true;
if (!competition) {
  try {
    const { mountRealFlight } = await import('./real-flight.js');
    realFlight = mountRealFlight(ui, routeEditor);
  } catch (error) {
    console.warn('Модуль группового управления недоступен.', error);
  }
}
renderMode();
if (competition) {
  ui['demo-mode'].hidden = true;
  ui['live-mode'].click();
  setJudgeView(true);
  ui['judge-view'].hidden = true;
} else if (query.has('live')) {
  ui['live-mode'].click();
  if (query.has('judge')) setJudgeView(true);
}
