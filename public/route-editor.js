const defaults = {
  origin: [-1.5, -1.5], step: 1, frame: 'aruco_map', dictionary: 'DICT_4X4_100',
  nodes: Array.from({ length: 16 }, (_, id) => [id % 4, 3 - Math.floor(id / 4)]),
};
const corners = [0, 3, 12, 15];
const perimeter = [[0, 3], [1, 3], [2, 3], [3, 3], [3, 2], [3, 1], [3, 0],
  [2, 0], [1, 0], [0, 0], [0, 1], [0, 2]];
const storageKey = 'snake-route-editor-v1';
const profileSpeed = 0.3;
const profileSeconds = 180;
const equal = (a, b) => a[0] === b[0] && a[1] === b[1];
const adjacent = (a, b) => Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])) === 1;

export function parseFieldMap(text) {
  const dictionary = /^#\s*dictionary:\s*(\w+)/m.exec(text)?.[1];
  if (!['DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250'].includes(dictionary)) {
    throw new Error('В карте должен быть указан поддерживаемый словарь DICT_4X4.');
  }
  const coordinates = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const [id, length, x, y, z] = line.split(/\s+/).map(Number);
    if (!Number.isInteger(id) || id < 0 || id > 15 || coordinates[id] ||
      ![length, x, y, z].every(Number.isFinite) || length <= 0) {
      throw new Error('Нужны уникальные метки 0–15 с координатами карты.');
    }
    coordinates[id] = [x, y];
  }
  if (coordinates.filter(Boolean).length !== 16) throw new Error('В карте должны быть все 16 меток.');
  const origin = [Math.min(...coordinates.map(p => p[0])), Math.min(...coordinates.map(p => p[1]))];
  const step = (Math.max(...coordinates.map(p => p[0])) - origin[0]) / 3;
  const nodes = coordinates.map(point => point.map((value, axis) => Math.round((value - origin[axis]) / step)));
  if (!(step >= 0.2 && step <= 2) || new Set(nodes.map(point => point.join(','))).size !== 16 ||
    nodes.some((point, id) => point.some((index, axis) => index < 0 || index > 3 ||
      Math.abs(origin[axis] + step * index - coordinates[id][axis]) > 0.001))) {
    throw new Error('Карта должна быть квадратной сеткой 4×4 с одинаковым шагом по X и Y.');
  }
  return { origin, step, nodes, dictionary, frame: 'aruco_map' };
}

export function buildFlightProfile(field, route, height = 1, speed = profileSpeed) {
  if (!Number.isFinite(height) || height < 0.3 || height > 2 ||
      !Number.isFinite(speed) || speed < 0.15 || speed > 0.8) {
    throw new Error('Проверьте высоту и скорость.');
  }
  if (route.length < 4 || route[0] !== route.at(-1)) throw new Error('Замкните маршрут перед загрузкой на борт.');
  if (new Set(route.slice(0, -1)).size !== route.length - 1 || route.some(id => !field.nodes[id]) ||
      route.slice(1).some((id, index) => !adjacent(field.nodes[route[index]], field.nodes[id]))) {
    throw new Error('Маршрут должен проходить через соседние метки без повторных узлов.');
  }
  const loop = route.slice(0, -1);
  const minimumSeconds = Math.ceil(route.length * (Math.max(4, Math.SQRT2 * field.step / speed + 3) + 2.2) + 25);
  if (minimumSeconds > profileSeconds) throw new Error(`Для круга нужно минимум ${minimumSeconds} с при лимите ${profileSeconds} с.`);
  return {
    example: false, droneId: 'drone_31', navigationFrame: field.frame, expectedStartMarker: null,
    acquireAfterTakeoff: true, startMarkers: Object.fromEntries(loop.map(id => [id, field.nodes[id]])),
    origin: field.origin, size: [4, 4], step: field.step, height, speed,
    yaw: 0, holdYaw: true, seconds: profileSeconds, frameSize: [1280, 960],
    dictionary: field.dictionary, squareBoxes: true, pixelToGround: null,
    starts: loop.map((id, index) => ({ completeLoop: true,
      search: [...loop.slice(index), ...loop.slice(0, index), id].map(marker => field.nodes[marker]) })),
  };
}

export function mountRouteEditor(ui) {
  let field = structuredClone(defaults);
  let route = [];
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (saved?.field?.nodes?.length === 16 && Array.isArray(saved.route)) {
      field = saved.field;
      route = saved.route;
    }
  } catch {
    // The editor remains usable when browser storage is unavailable.
  }
  const byId = name => ui[`route-${name}`];
  const grid = byId('nodes');
  const feedback = byId('feedback');
  const inputs = ['x', 'y', 'step', 'frame', 'dictionary'].map(byId);
  const closed = () => route.length > 3 && route[0] === route.at(-1);
  const pointText = id => field.nodes[id].map((index, axis) =>
    Number((field.origin[axis] + index * field.step).toFixed(3))).join('; ');

  function draw() {
    const canvas = byId('lines');
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    ctx.strokeStyle = '#6de4d2';
    ctx.lineWidth = 3;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    route.forEach((id, i) => {
      const [x, y] = field.nodes[id];
      ctx[i ? 'lineTo' : 'moveTo']((x + 0.5) * width / 4, (3.5 - y) * height / 4);
    });
    ctx.stroke();
  }

  function render() {
    for (const button of grid.children) {
      const id = Number(button.dataset.marker);
      const index = route.indexOf(id);
      button.dataset.point = index === 0 ? 'start' : index > 0 ? 'route' : '';
      button.setAttribute('aria-pressed', index >= 0);
      button.title = `Метка ${id} · (${pointText(id)}) м`;
    }
    byId('sequence').textContent = route.length ? route.join(' → ') : 'Маршрут пуст';
    const minimumSeconds = Math.ceil(route.length * (Math.max(4, Math.SQRT2 * field.step / profileSpeed + 3) + 2.2) + 25);
    const exceedsBudget = closed() && minimumSeconds > profileSeconds;
    byId('details').textContent = (route.length
      ? `Старт ${route[0]} · (${pointText(route[0])}) м · участков: ${route.length - 1}`
      : 'Выберите форму или начните с любой метки.') +
      (exceedsBudget ? `. Для такого круга нужно минимум ${minimumSeconds} с при лимите ${profileSeconds} с.` : '');
    byId('download').disabled = route.length < 2 || exceedsBudget || inputs.some(input => !input.checkValidity());
    byId('undo').disabled = !route.length;
    byId('clear').disabled = !route.length;
    byId('close').disabled = route.length < 3 || closed() ||
      !adjacent(field.nodes[route[0]], field.nodes[route.at(-1)]);
    try { localStorage.setItem(storageKey, JSON.stringify({ field, route })); } catch {}
    draw();
    window.dispatchEvent(new Event('route-change'));
  }

  function append(id) {
    feedback.textContent = '';
    if (closed()) {
      feedback.textContent = 'Маршрут уже замкнут. Уберите последнюю точку, чтобы продолжить.';
    } else if (route.length && !adjacent(field.nodes[route.at(-1)], field.nodes[id])) {
      feedback.textContent = 'Выберите соседнюю метку.';
    } else if (route.includes(id) && (id !== route[0] || route.length < 3)) {
      feedback.textContent = 'Повторить можно стартовую метку при замыкании фигуры.';
    } else {
      route.push(id);
      render();
    }
  }

  function showField() {
    [inputs[0].value, inputs[1].value] = field.origin;
    inputs[2].value = field.step;
    inputs[3].value = field.frame;
    inputs[4].value = field.dictionary;
    grid.replaceChildren(...field.nodes.map(([x, y], id) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = String(id);
      button.dataset.marker = id;
      button.style.gridArea = `${4 - y} / ${x + 1}`;
      button.setAttribute('aria-label', `Метка ${id}`);
      button.onclick = () => append(id);
      return button;
    }));
    render();
  }

  for (const input of inputs) input.oninput = () => {
    if (inputs.every(item => item.checkValidity())) {
      field.origin = [inputs[0].valueAsNumber, inputs[1].valueAsNumber];
      field.step = inputs[2].valueAsNumber;
      field.frame = inputs[3].value;
      field.dictionary = inputs[4].value;
    }
    render();
  };
  byId('map-file').onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      if (file.size > 20000) throw new Error('Файл карты слишком большой.');
      field = parseFieldMap(await file.text());
      route = [];
      showField();
      feedback.textContent = `Карта загружена · ${file.name}.`;
    } catch (error) {
      feedback.textContent = error.message;
    } finally {
      event.target.value = '';
    }
  };
  byId('perimeter').onclick = () => {
    const start = corners.includes(route[0]) ? route[0] : 0;
    const index = perimeter.findIndex(point => equal(point, field.nodes[start]));
    if (index < 0) {
      feedback.textContent = 'Стартовая метка должна находиться на периметре.';
      return;
    }
    route = [...perimeter.slice(index), ...perimeter.slice(0, index), perimeter[index]]
      .map(point => field.nodes.findIndex(candidate => equal(point, candidate)));
    feedback.textContent = '';
    render();
  };
  byId('close').onclick = () => append(route[0]);
  byId('undo').onclick = () => { route.pop(); feedback.textContent = ''; render(); };
  byId('clear').onclick = () => { route = []; feedback.textContent = ''; render(); };
  byId('preset').onchange = () => {
    const polygons = {
      square: [[0, 3], [3, 3], [3, 0], [0, 0], [0, 3]],
      rectangle: [[0, 3], [3, 3], [3, 1], [0, 1], [0, 3]],
      diamond: [[1, 2], [2, 1], [1, 0], [0, 1], [1, 2]],
      trapezoid: [[0, 1], [3, 1], [2, 2], [1, 2], [0, 1]],
    };
    const polygon = polygons[byId('preset').value];
    if (!polygon) return;
    const points = [polygon[0]];
    for (let index = 1; index < polygon.length; index++) {
      let [x, y] = points.at(-1);
      const [endX, endY] = polygon[index];
      while (x !== endX || y !== endY) {
        x += Math.sign(endX - x);
        y += Math.sign(endY - y);
        points.push([x, y]);
      }
    }
    route = points.map(point => field.nodes.findIndex(candidate => equal(point, candidate)));
    feedback.textContent = '';
    render();
  };
  byId('download').onclick = () => {
    const profile = {
      example: true, droneId: 'drone_31', navigationFrame: field.frame, expectedStartMarker: route[0],
      origin: field.origin, size: [4, 4], step: field.step, height: 1, speed: profileSpeed,
      yaw: 0, holdYaw: true, seconds: profileSeconds, frameSize: [1280, 960],
      dictionary: field.dictionary, squareBoxes: true, pixelToGround: null,
      starts: [{ completeLoop: closed(), search: route.map(id => field.nodes[id]) }],
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(profile, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'solo-route-draft.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    feedback.textContent = 'Скачан черновик. Для полёта профиль проверяют и загружают на борт.';
  };
  new ResizeObserver(draw).observe(byId('board'));
  showField();
  return { profile(height, speed) {
    if (inputs.some(input => !input.checkValidity())) throw new Error('Исправьте параметры карты.');
    return buildFlightProfile(field, route, height, speed);
  } };
}
