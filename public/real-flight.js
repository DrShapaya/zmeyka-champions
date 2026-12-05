export function mountRealFlight(ui, editor) {
  const control = key => ui[`real-${key}`];
  const selection = new Set();
  let enabled = false;
  let pending = false;
  let polling = false;
  let requestVersion = 0;
  let configured = false;
  let revision = 0;
  let group = {};
  let message = '';

  function render() {
    const active = Boolean(group.activeId);
    const count = Number(control('count').value);
    const boards = group.available ?? [];
    for (const id of selection) if (!boards.some(board => board.id === id)) selection.delete(id);
    if (count === 1 && selection.size === 0 && boards.length === 1) selection.add(boards[0].id);
    const list = control('drones');
    const boardSignature = JSON.stringify(boards);
    if (list.dataset.boards !== boardSignature) {
      list.dataset.boards = boardSignature;
      list.replaceChildren(...boards.map(board => {
        const label = document.createElement('label');
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.value = board.id;
        checkbox.onchange = () => {
          if (checkbox.checked) selection.add(board.id);
          else selection.delete(board.id);
          invalidate();
        };
        label.append(checkbox, document.createTextNode(board.name));
        return label;
      }));
    }
    for (const checkbox of list.querySelectorAll('input')) {
      checkbox.checked = selection.has(checkbox.value);
      checkbox.disabled = pending || active || (!checkbox.checked && selection.size >= count);
    }
    for (const key of ['count', 'height', 'speed']) control(key).disabled = pending || active;
    control('prepare').disabled = !enabled || pending || active || selection.size !== count;
    control('start').disabled = !enabled || pending || active || !configured || group.state !== 'prepared';
    control('stop').disabled = !enabled || pending || !active;
    const next = boards.find(board => board.id === group.nextId);
    control('start').textContent = next ? `Запустить: ${next.name}` : 'Запустить реальный полёт';
    const boardMessage = (group.drones ?? []).find(board => selection.has(board.id))?.status?.message;
    const status = message || (group.state === 'blocked' && !active ? boardMessage : group.message) ||
      'Выберите фигуру и загрузите маршрут.';
    control('status').textContent = !active && boards.length < count ?
      `Настроено аппаратов: ${boards.length} из ${count}. ${status}` : status;
    const results = control('results');
    const summaries = (group.drones ?? []).filter(board => selection.has(board.id))
      .map(board => `${board.name} · ${board.status.message ?? board.status.state}`);
    const signature = JSON.stringify(summaries);
    if (results.dataset.statuses !== signature) {
      results.dataset.statuses = signature;
      results.replaceChildren(...summaries.map(summary => {
        const item = document.createElement('li');
        item.textContent = summary;
        return item;
      }));
    }
  }

  function invalidate() {
    revision++;
    configured = false;
    message = 'Загрузите текущий маршрут перед запуском.';
    render();
  }

  async function request(action, body) {
    const reading = action === 'status';
    if (!enabled || pending || (reading && polling)) return;
    if (reading) polling = true;
    else pending = true;
    const version = reading ? requestVersion : ++requestVersion;
    const before = revision;
    if (action !== 'status') message = '';
    render();
    try {
      const response = await fetch(`/api/flights/${action}`, {
        method: action === 'status' ? 'GET' : 'POST',
        headers: { 'X-Flight-Control': '1', 'Content-Type': 'application/json' },
        body: body && JSON.stringify(body),
      });
      const data = await response.json();
      if (version !== requestVersion) return;
      if (data.state) group = { ...group, ...data };
      if (!response.ok) throw new Error(data.message ?? `HTTP ${response.status}`);
      if (action === 'prepare' && before === revision) configured = true;
      if (group.state === 'finished') configured = false;
      if (action === 'status' && group.activeId) message = '';
    } catch (error) {
      if (version !== requestVersion) return;
      message = action === 'status' && group.activeId ? 'Статус борта недоступен. Проверьте аппарат.' : error.message;
      if (action === 'prepare') configured = false;
    } finally {
      if (reading) polling = false;
      else pending = false;
      render();
    }
  }

  control('count').onchange = () => {
    const count = Number(control('count').value);
    for (const id of [...selection].slice(count)) selection.delete(id);
    invalidate();
  };
  control('height').oninput = control('speed').oninput = invalidate;
  window.addEventListener('route-change', invalidate);
  control('prepare').onclick = () => {
    try {
      const profile = editor.profile(control('height').valueAsNumber, control('speed').valueAsNumber);
      void request('prepare', { ids: [...selection], profile });
    } catch (error) {
      message = error.message;
      render();
    }
  };
  control('start').onclick = () => {
    if (configured && window.confirm('Полётная зона свободна, и эксперт разрешил взлёт выбранного аппарата?')) void request('start');
  };
  control('stop').onclick = () => void request('stop');
  setInterval(() => { if (enabled) void request('status'); }, 1800);
  return { setEnabled(value) {
    const entering = value && !enabled;
    enabled = value;
    ui['real-flight-controls'].hidden = !value;
    if (entering) void request('status');
  } };
}
