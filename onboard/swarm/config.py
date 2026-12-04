"""
Единый конфигурационный файл программного комплекса роя «Змейка».
Команда: «Чемпионы» (Swarm_network_id = 44)
Регламент: ТУСУР (ноябрь, актуальная редакция с полем 4x4 метки 0..15 и фигурами от центра поля)
Платформа: Квадрокоптер «Сверх.Рой» / «Обрик» (ROS 2 Humble + sverk_interfaces + ESP32)

ПЕРЕД СТАРТОМ НА ПОЛИГОНЕ ПРОВЕРЬТЕ СЕКЦИЮ «БЫСТРЫЕ НАСТРОЙКИ ПЛОЩАДКИ»:
1. DRONE_ID            — индивидуальный номер текущего борта (31 — лидер; 32, 33 — ведомые)
2. LAPTOP_IP           — IP-адрес ноутбука команды в Wi-Fi сети организаторов
3. GRID_STEP / ORIGIN  — шаг сетки 4x4 и привязка нуля (`"center"` или `"corner_zero"`)
4. FLIGHT_HEIGHT       — рабочая высота полёта (строго <= 4.0 м по п. 2.6 регламента)
5. CENTER_FIGURES_SPEC — размеры 4 фигур относительно центра поля (уточняются на площадке)
6. Пороги коробок      — откалибруйте через `python3 tools/calibrate_boxes.py`
"""
from __future__ import annotations

import os

# ============================================================================
# 1. ИДЕНТИФИКАЦИЯ КОМАНДЫ И ТЕКУЩЕГО ДРОНА
# ============================================================================
TEAM_NAME: str = "Чемпионы"
TEAM_ID: int = 44                      # Swarm_network_id = 44

LEADER_ID: int = 31                    # Бортовой номер дрона-лидера («голова» змейки)
FOLLOWER_IDS: tuple[int, ...] = (32, 33)  # Детерминированный порядок ID ведомых дронов команды

# На каждом борту укажите его DRONE_ID (либо передайте переменную окружения DRONE_ID / флаг --drone-id):
DRONE_ID: int = int(os.environ.get("DRONE_ID", "31"))
IS_LEADER: bool = (DRONE_ID == LEADER_ID)

# Все ID для локальной UDP-эмуляции ESP-NOW (когда плата ESP32 физически не подключена):
SIM_SWARM_IDS: tuple[int, ...] = (1, 2, 3, 31, 32, 33)


# ============================================================================
# 2. ПОЛЁТНАЯ ЗОНА: СЕТКА 4x4 ARUCO-МЕТКИ (0..15) И ПРИВЯЗКА К ПОЛЮ
# ============================================================================
# Система координат навигации:
# - "auto"      : использует общую карту пола "aruco_map" на реальном дроне, fallback на "map" в симуляторе
# - "aruco_map" : принудительно система координат поля ArUco-маркеров
# - "map"       : принудительно локальная система PX4 EKF2
NAVIGATION_FRAME: str = os.environ.get("NAVIGATION_FRAME", "auto")

# По обновлённому регламенту (п. 2.1.1 и «Модель движения», п. 1):
# Поле размечено сеткой 4x4 клетки, центр каждой клетки совпадает с центром ArUco-метки (ID 0..15; углы: 0, 3, 12, 15).
GRID_COLS: int = 4
GRID_ROWS: int = 4
GRID_STEP: float = 0.80                # Шаг между центрами соседних меток/узлов сетки (м)

# Режим привязки координатной сетки к системе `aruco_map`:
# - "center"      : (0.0, 0.0) находится в геометрическом центре поля 4x4
#                   (узлы при GRID_STEP=0.80: [-1.20, -0.40, +0.40, +1.20] м)
# - "corner_zero" : (0.0, 0.0) совпадает с угловой меткой №0 (стандарт `genmap.py` без сдвига:
#                   узлы при GRID_STEP=0.80: [0.00, 0.80, 1.60, 2.40] м, центр поля = (1.20, 1.20) м)
# - "custom"      : берутся явные границы CUSTOM_FIELD_MIN_X..MAX_Y ниже
GRID_ORIGIN_MODE: str = os.environ.get("GRID_ORIGIN_MODE", "center")

# Дополнительный сдвиг центра/начала сетки (м), если карта смещена организаторами:
GRID_OFFSET_X: float = 0.00
GRID_OFFSET_Y: float = 0.00

# Используются при GRID_ORIGIN_MODE == "custom":
CUSTOM_FIELD_MIN_X: float = -1.20
CUSTOM_FIELD_MAX_X: float = 1.20
CUSTOM_FIELD_MIN_Y: float = -1.20
CUSTOM_FIELD_MAX_Y: float = 1.20


def _compute_field_geometry() -> tuple[float, float, float, float, float, float]:
    span_x = (GRID_COLS - 1) * GRID_STEP
    span_y = (GRID_ROWS - 1) * GRID_STEP
    mode = GRID_ORIGIN_MODE.strip().lower()
    if mode == "corner_zero":
        min_x = GRID_OFFSET_X
        max_x = GRID_OFFSET_X + span_x
        min_y = GRID_OFFSET_Y
        max_y = GRID_OFFSET_Y + span_y
    elif mode == "custom":
        min_x, max_x = CUSTOM_FIELD_MIN_X, CUSTOM_FIELD_MAX_X
        min_y, max_y = CUSTOM_FIELD_MIN_Y, CUSTOM_FIELD_MAX_Y
    else:
        min_x = GRID_OFFSET_X - 0.5 * span_x
        max_x = GRID_OFFSET_X + 0.5 * span_x
        min_y = GRID_OFFSET_Y - 0.5 * span_y
        max_y = GRID_OFFSET_Y + 0.5 * span_y
    cx = round(0.5 * (min_x + max_x), 4)
    cy = round(0.5 * (min_y + max_y), 4)
    return (round(min_x, 4), round(max_x, 4), round(min_y, 4), round(max_y, 4), cx, cy)


FIELD_MIN_X, FIELD_MAX_X, FIELD_MIN_Y, FIELD_MAX_Y, FIELD_CENTER_X, FIELD_CENTER_Y = _compute_field_geometry()
GRID_ORIGIN_X: float = FIELD_MIN_X     # Координата первого узла сетки (индекс 0) по X
GRID_ORIGIN_Y: float = FIELD_MIN_Y     # Координата первого узла сетки (индекс 0) по Y
FIELD_MIN: float = FIELD_MIN_X
FIELD_MAX: float = FIELD_MAX_X

# Карта расположения ID меток 0..15 по узлам сетки 4x4 (строка 0..3 снизу вверх либо сверху вниз — для отображения):
ARUCO_GRID_LAYOUT_4X4: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
)
CORNER_MARKER_IDS: tuple[int, ...] = (0, 3, 12, 15)

# Высота и скорости полёта (единая горизонтальная плоскость для всех дронов, п. 2.1 и п. 2.6):
MAX_FLIGHT_HEIGHT: float = 4.00        # Жёсткое ограничение регламента (не более 4.0 м!)
FLIGHT_HEIGHT: float = 1.30            # Рабочая высота полёта всех дронов роя (м), <= 4.0 м
FLIGHT_SPEED: float = 0.55             # Скорость перелёта между соседними узлами сетки (м/с)
TAKEOFF_SPEED: float = 0.50            # Скорость вертикального взлёта (м/с)
ALIGN_YAW_STEP_45: bool = False        # True — доворачивать курс кратно 45°; False — стабильный курс

NODE_ARRIVAL_TOL: float = 0.12         # Допуск достижения узла сетки дроном (м)
STEP_SYNC_TOL: float = 0.18            # Допуск выравнивания ведомых на узлах перед следующим шагом (м)
JOIN_CONFIRM_TOL: float = 0.18         # Допуск подтверждения занятия узла хвоста ведомым (м)
MIN_SAFE_LANDING_DIST: float = 0.55    # Минимальный безопасный горизонтальный интервал при синхропосадке (м, > 0.5 м габарита БПЛА)


# ============================================================================
# 3. ТАЙМИНГИ ПОПЫТКИ (п. 2.1 и п. 2.2) И БАНК ФИГУР ОТ ЦЕНТРА ПОЛЯ (ПРИЛОЖЕНИЕ 3)
# ============================================================================
SLOT_DURATION_SEC: float = 900.0       # Временной слот зачётной/тестовой попытки: 15 минут (900 с)
RUN_MAX_DURATION_SEC: float = 600.0    # Максимальная длительность одного запуска от взлёта лидера: 10 минут (600 с)
ATTEMPT_SOFT_TIMEOUT_SEC: float = 560.0  # Завершение текущих шагов и переход к посадке с запасом до 600 с
ATTEMPT_HARD_TIMEOUT_SEC: float = 585.0  # Гарантированная безопасная посадка на 585.0 с (до истечения 600.0 с!)
ASSEMBLY_TIMEOUT_SEC: float = 180.0    # Лимит сборки формации от взлёта лидера: 3 минуты (180.0 с)

STEP_WAIT_TIMEOUT_SEC: float = 16.0    # Таймаут ожидания подтягивания ведомых на одном шаге (с)
JOIN_DISPATCH_RETRY_SEC: float = 22.0  # Если назначенный ведомый не взлетел за это время — переназначить второго (с)
JOIN_SINGLE_TIMEOUT_SEC: float = 50.0  # Общий таймаут ожидания встраивания одного ведомого (с)
LEADER_LINK_TIMEOUT_SEC: float = 6.0   # Потеря пакетов лидера в воздухе -> безопасная посадка ведомого (с)

# Контроль питания (п. 2.6.9 и п. 2.8.7 регламента):
BATTERY_CELLS: int = 0                 # 0 = автоопределение 2S/3S/4S по напряжению
MIN_PREFLIGHT_CELL_V: float = 3.72     # Порог >= 40% заряда перед стартом
CRITICAL_FLIGHT_CELL_V: float = 3.35   # Аварийная посадка при просадке в полёте

# Приложение 3 обновлённого регламента — соответствие угловой метки и фигуры:
FIGURES: dict[int, str] = {
    0: "Квадрат",
    3: "Прямоугольник",
    12: "Трапеция",
    15: "Ромб",
}
DEFAULT_FIGURE_ID: int = 0             # Резервная фигура, если маркер в симуляторе отсутствует

# Настройки выполнения фигуры и завершения миссии:
SOLO_EXECUTE_FIGURE: bool = True
CLOSE_FIGURE_FOR_FULL_TAIL: bool = True  # Довести хвост цепочки до точки входа после замыкания контура головой

# Координаты узлов ВСЕХ 4 ФИГУР ОТНОСИТЕЛЬНО ЦЕНТРА ПОЛЯ (в единицах шага `GRID_STEP` от `(FIELD_CENTER_X, FIELD_CENTER_Y)`).
# На сетке 4x4 узлы имеют смещения от центра: {-1.5, -0.5, +0.5, +1.5} * GRID_STEP.
# Первая и последняя точка совпадают = точка входа в замкнутую фигуру.
# Не зависят от стартового угла лидера и легко редактируются перед стартом!
CENTER_FIGURES_OFFSET_STEPS: dict[int, list[tuple[float, float]]] = {
    # 0 -> Квадрат (симметрично вокруг центра поля, сторона 3 шага сетки):
    0: [(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5), (-1.5, -1.5)],
    # 3 -> Прямоугольник (симметрично вокруг центра поля, стороны 3 x 1 шага сетки):
    3: [(-1.5, -0.5), (1.5, -0.5), (1.5, 0.5), (-1.5, 0.5), (-1.5, -0.5)],
    # 12 -> Трапеция (равнобедренная вокруг центра поля: основания 3 и 1 шаг, боковые рёбра под 45°):
    12: [(-1.5, -0.5), (1.5, -0.5), (0.5, 0.5), (-0.5, 0.5), (-1.5, -0.5)],
    # 15 -> Ромб (4 равные диагональные стороны под 45° на узлах сетки 4x4):
    15: [(-0.5, -1.5), (0.5, -0.5), (-0.5, 0.5), (-1.5, -0.5), (-0.5, -1.5)],
}

# Опциональное переопределение фигур прямо в метрах относительно центра поля `(dx_m, dy_m)`:
CUSTOM_CENTER_FIGURES_METERS: dict[int, list[tuple[float, float]]] = {}

# Словари OpenCV ArUco (поле 0..15 — стандартный DICT_4X4_50 стоит первым):
ARUCO_DICTS_TO_TRY: tuple[str, ...] = (
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_5X5_50",
    "DICT_6X6_250",
)


# ============================================================================
# 4. РАДИООБМЕН ESP-NOW (UART ESP32) И ВЕБ-МОНИТОРИНГ (UDP / HTTP / WS)
# ============================================================================
ESPNOW_HZ: float = 10.0                # Частота рассылки ESP-NOW (>= 5 Гц по п. 14 регламента)
ESPNOW_WIFI_CHANNEL: int = 1           # Радиоканал ESP-NOW (уточняется у организаторов)
UART_BAUDRATE: int = 115200            # Скорость UART для модуля ESP32 роя на «Обрике» (115200 8N1)

SERIAL_PORT_OVERRIDE: str | None = os.environ.get("SERIAL_PORT_OVERRIDE") or None
SIM_ESPNOW_HOST: str = os.environ.get("SIM_ESPNOW_HOST", "127.0.0.1")
SIM_ESPNOW_BASE_PORT: int = int(os.environ.get("SIM_ESPNOW_BASE_PORT", "15400"))
PACKET_WIRE_FORMAT: str = os.environ.get("PACKET_WIRE_FORMAT", "json_full")

LAPTOP_IP: str = os.environ.get("LAPTOP_IP", "192.168.1.100")
LAPTOP_UDP_PORT: int = int(os.environ.get("LAPTOP_UDP_PORT", "5005"))
WEB_HTTP_HOST: str = "0.0.0.0"
WEB_HTTP_PORT: int = int(os.environ.get("WEB_HTTP_PORT", "8080"))
WEB_TELEMETRY_HZ: float = 5.0

LOG_DIR: str = "logs"


# ============================================================================
# 5. КОМПЬЮТЕРНОЕ ЗРЕНИЕ: КВАДРАТНЫЕ КОРОБКИ (СИНИЙ + ГОЛУБОЙ + РЕЗЕРВНЫЕ ЦВЕТА)
# ============================================================================
EXPECTED_BOXES: int = 2                # На полигоне размещаются 2 физические квадратные коробки разных цветов
BOX_DEDUP_RADIUS: float = 0.55         # Защита от повторного учёта одной и той же коробки по координатам (м)

# Подтверждение обнаружения по серии кадров: голосование минимум 2 из 3 кадров!
BOX_VOTE_WINDOW: int = 3
BOX_VOTE_MIN_HITS: int = 2

CAMERA_REF_WIDTH: int = 640
CAMERA_REF_HEIGHT: int = 480
CAMERA_BOX_PROJECTION: list[list[float]] | None = None

# Геометрические фильтры КВАДРАТНОЙ коробки (устойчивы к любому повороту камеры 0..360°):
BOX_MIN_AREA_REF: float = 400.0        # Мин. площадь контура при 640x480 (масштабируется под реальное разрешение)
BOX_MAX_AREA_REF: float = 95000.0      # Макс. площадь контура при 640x480
BOX_APPROX_EPS_FACTORS: tuple[float, ...] = (0.04, 0.03, 0.055)  # Коэффициенты approxPolyDP для выделения 4 углов
BOX_REQUIRED_VERTICES: int = 4         # Строго 4 вершины выпуклого четырёхугольника
BOX_MAX_ANGLE_COS: float = 0.42        # Вместо 0.35
BOX_MIN_SQUARE_RATIO: float = 0.65     # Вместо 0.72
BOX_MIN_RECT_FILL: float = 0.80        # Заполненность прямоугольника: area / (w * h) >= 0.80 (отсекает круги pi/4=0.785!)
BOX_MIN_SOLIDITY: float = 0.88         # Выпуклая целостность квадрата
BOX_MORPH_KERNEL_SIZE: int = 5         # Ядро морфологической фильтрации (MORPH_OPEN + MORPH_CLOSE)
MASK_OUT_ARUCO_REGIONS: bool = True    # Исключать области распознанных чёрно-белых ArUco-маркеров

# --- CALIBRATED_BOX_PROFILES_START ---
# Секция ниже автоматически обновляется утилитой `python3 tools/calibrate_boxes.py`.
# По умолчанию включены оба основных цвета коробок полигона (`синий` и `голубой`).
# Если вторая коробка на площадке окажется другого цвета (например, `красный`, `зелёный`, `жёлтый`),
# просто добавьте его имя в `ACTIVE_BOX_COLORS` или запустите `python3 tools/calibrate_boxes.py`.
ACTIVE_BOX_COLORS: list[str] = [
    "синий",
    "голубой",
]

BOX_COLOR_PROFILES: dict[str, dict] = {
    "голубой": {
    "hsv_ranges": [
        ((82, 60, 55), (106, 255, 255)),
    ],
        "rgb_min": (0, 80, 85),
        "rgb_max": (145, 255, 255),
        "min_chroma": 30,
        "dominance": {
            "b_over_r": 1.25,
            "g_over_r": 1.18,
            "gb_balance_min": 0.62,   # min(G, B) / max(G, B) >= 0.62 (сопоставимость G и B)
        },
        "display_hex": "#06b6d4",
    },
    "синий": {
        # Blue: OpenCV H = 104..134 + строгое преобладание канала B над R и G
        "hsv_ranges": [
            ((104, 80, 50), (134, 255, 255)),
        ],
        "rgb_min": (0, 0, 95),
        "rgb_max": (130, 165, 255),
        "min_chroma": 38,
        "dominance": {
            "b_over_r": 1.40,
            "b_over_g": 1.22,
        },
        "display_hex": "#2563eb",
    },
    "красный": {
        "hsv_ranges": [
            ((0, 95, 65), (10, 255, 255)),
            ((168, 95, 65), (180, 255, 255)),
        ],
        "rgb_min": (115, 0, 0),
        "rgb_max": (255, 120, 120),
        "min_chroma": 45,
        "dominance": {"r_over_g": 1.32, "r_over_b": 1.32},
        "display_hex": "#ef4444",
    },
    "зелёный": {
        "hsv_ranges": [
            ((38, 75, 55), (80, 255, 255)),
        ],
        "rgb_min": (0, 90, 0),
        "rgb_max": (140, 255, 150),
        "min_chroma": 35,
        "dominance": {"g_over_r": 1.25, "g_over_b": 1.20},
        "display_hex": "#22c55e",
    },
    "жёлтый": {
        "hsv_ranges": [
            ((18, 95, 90), (34, 255, 255)),
        ],
        "rgb_min": (135, 120, 0),
        "rgb_max": (255, 255, 130),
        "min_chroma": 50,
        "dominance": {"r_over_b": 1.45, "g_over_b": 1.35},
        "display_hex": "#eab308",
    },
}
# --- CALIBRATED_BOX_PROFILES_END ---


def get_safe_flight_height(requested: float | None = None) -> float:
    """Гарантирует соблюдение ограничения высоты <= 4.0 м по п. 2.6 регламента."""
    target = FLIGHT_HEIGHT if requested is None else float(requested)
    return max(0.30, min(target, MAX_FLIGHT_HEIGHT))


def role_label(drone_id: int, slot: int = -1) -> str:
    """Возвращает человекочитаемое название роли дрона для консоли и веб-интерфейса."""
    if drone_id == LEADER_ID or slot == 0:
        return f"Лидер №{drone_id}"
    if slot == 1:
        return f"Ведомый №1 (борт {drone_id})"
    if slot == 2:
        return f"Ведомый №2 (борт {drone_id})"
    if drone_id in FOLLOWER_IDS:
        idx = FOLLOWER_IDS.index(drone_id) + 1
        return f"Ведомый №{idx} (борт {drone_id})"
    return f"Ведомый (борт {drone_id})"
