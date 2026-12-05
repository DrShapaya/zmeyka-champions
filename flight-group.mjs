export function createFlightGroup(drones, bridge) {
  const eligible = drones.filter(drone => drone.groundVisionPort && Number.isInteger(drone.boardId));
  let queue = [];
  let running = null;
  let busy = false;
  let message = 'Выберите аппараты и замкните маршрут.';
  let state = 'idle';
  let stopping = false;

  function snapshot() {
    return { state, message, nextId: queue[0]?.drone.id ?? null, activeId: running?.drone.id ?? null,
      selected: queue.map(item => item.drone.id),
      available: eligible.map(({ id, name }) => ({ id, name })) };
  }

  async function exclusive(operation) {
    if (busy) return [409, { message: 'Подождите завершения текущего запроса.' }];
    busy = true;
    try { return await operation(); } finally { busy = false; }
  }

  function prepare(input) {
    return exclusive(async () => {
      if (running) return [409, { message: 'Сначала подтвердите завершение текущего полёта.' }];
      const { ids, profile } = input ?? {};
      if (!Array.isArray(ids) || !ids.length || ids.length > 3 || new Set(ids).size !== ids.length ||
          !profile || profile.acquireAfterTakeoff !== true) {
        return [400, { message: 'Выберите от одного до трёх аппаратов и подготовьте маршрут.' }];
      }
      const group = ids.map(id => eligible.find(drone => drone.id === id));
      if (group.some(drone => !drone) || new Set(group.map(drone => drone.groundVisionPort)).size !== group.length) {
        return [400, { message: 'Для выбранных аппаратов нужны отдельные бортовые мосты.' }];
      }
      // Discard the old queue before the first write. A partial upload must never be launchable.
      queue = [];
      try {
        const prepared = [];
        for (const drone of group) {
          const result = await bridge(drone, 'profile', { ...profile, droneId: drone.sdkDroneId ?? `drone_${drone.boardId}` });
          if (!/^[0-9a-f]{64}$/.test(result.profileDigest ?? '')) {
            throw new Error(`${drone.name}: борт не подтвердил версию маршрута.`);
          }
          prepared.push({ drone, digest: result.profileDigest });
        }
        queue = prepared;
        state = 'prepared';
        message = `Маршрут загружен. Следующий: ${queue[0].drone.name}.`;
        return [200, snapshot()];
      } catch (error) {
        state = 'blocked';
        message = error.message;
        return [502, snapshot()];
      }
    });
  }

  function start() {
    return exclusive(async () => {
      if (running || !queue.length) return [409, { message: 'Сначала загрузите маршрут или дождитесь посадки.' }];
      const next = queue[0];
      try {
        const statuses = await Promise.all(drones.filter(drone => drone.groundVisionPort).map(drone => bridge(drone, 'status')));
        if (statuses.some(status => status.state === 'running')) {
          return [409, { message: 'Дождитесь завершения активного полёта.' }];
        }
        const status = await bridge(next.drone, 'status');
        if (status.state !== 'ready' && status.ready !== true || status.profileDigest !== next.digest) {
          return [409, { message: status.profileDigest !== next.digest ? 'Маршрут изменился. Загрузите его снова.' :
            status.message ?? 'Борт пока не готов к взлёту.' }];
        }
      } catch (error) {
        return [502, { message: `Проверка перед запуском: ${error.message}` }];
      }
      running = next;
      stopping = false;
      state = 'running';
      message = `Запуск: ${next.drone.name}.`;
      try {
        const result = await bridge(next.drone, 'start', undefined, next.digest);
        message = result.message ?? message;
        return [202, snapshot()];
      } catch (error) {
        if (error.status && error.status < 500) {
          running = null;
          state = 'prepared';
          message = error.message;
          return [error.status, snapshot()];
        }
        state = 'uncertain';
        message = 'Статус запуска неизвестен. Проверьте аппарат и не запускайте следующий.';
        return [502, snapshot()];
      }
    });
  }

  function stop() {
    return exclusive(async () => {
      if (!running) return [409, { message: 'Нет активного полёта.' }];
      stopping = true;
      queue = [running];
      try {
        const result = await bridge(running.drone, 'stop');
        message = result.message ?? 'Посадка запрошена.';
        return [202, snapshot()];
      } catch (error) {
        message = `Статус посадки неизвестен. ${error.message}`;
        return [502, snapshot()];
      }
    });
  }

  async function tick() {
    if (!running || busy) return;
    await exclusive(async () => {
      try {
        const status = await bridge(running.drone, 'status');
        if (status.state === 'running') {
          state = 'running';
          message = status.message;
        } else if (status.state === 'finished' && status.landed === true) {
          const success = status.code === 0;
          const remaining = queue[0] === running ? queue.slice(1) : [];
          queue = stopping || !success ? [running] : remaining;
          running = null;
          stopping = false;
          state = queue.length ? 'prepared' : 'finished';
          message = queue.length ? `Посадка подтверждена. Следующий: ${queue[0].drone.name}.` : status.message;
        } else {
          state = 'uncertain';
          message = 'Посадка ещё не подтверждена. Проверьте состояние аппарата.';
        }
      } catch {
        state = 'uncertain';
        message = 'Связь с активным бортом потеряна. Проверьте аппарат.';
      }
    });
  }

  return { snapshot, prepare, start, stop, tick,
    soloStart: operation => exclusive(async () => running || queue.length
      ? [409, { state: 'blocked', message: 'Групповое задание уже подготовлено или выполняется.' }]
      : operation()) };
}
