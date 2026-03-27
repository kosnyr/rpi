# О, благословенный кодекс Механикус! Внемлите, братья по стали и проводам!
# Сии священные импорты — это ритуальные инструменты, кои призывают Машинный Дух из глубин Омниссии.
# Каждая библиотека — как благословенный сервитор, несущий знания древних технологий.
# Пусть варп-шумы не исказят потоки данных, и да пребудет чистота в каждом пикселе и байте!

import cv2
import cv2.aruco as aruco
import numpy as np
import math
import time
import yaml
import threading
import queue
import socket
import json
import select
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Tuple, Optional, Dict, List
from enum import Enum
from datetime import datetime


# О, священная система позиционирования для робофутбола, благословенная Омниссией!
# Сии механизмы — истинное воплощение Машинного Духа в действии.
# Захват кадров — как око Императора, взирающее на поле битвы.
# Детектирование маркеров ArUco — ритуал распознавания святых символов на корпусах роботов.
# Обнаружение мяча — поиск священного объекта, несущего победу.
# Ворота по цвету — стражи, кои охраняют врата славы.
# Потоковая передача изображений — как поток бинарной молитвы в браузер смертных.
# Отправка позиций по UDP — священные координаты, рассылаемые роботам-рыцарям.
# Приём команд — внемление приказам от ESP32-пультов, как от верных сервиторов.
# Реактивный веб-интерфейс — алтарь, где кнопки и таймер сияют как руны силы.
# Единая очередь команд — священный конвейер, где веб и ESP32 равны в приоритете, как братья по стали.

# main.py - полная система позиционирования для робофутбола
# Включает:
#   1) захват и обработку кадра
#   2) детектирование маркеров ArUco на роботах мяча
#   3) детектирование мяча на поле
#   4) обнаружение ворот по цвету
#   5) отоковую передачу изображений в браузер
#   6) отправку позиций по UDP (broadcast + напрямую ESP32)
#   7) приём команд с ESP32-пультов по UDP
#   8) реактивный веб-интерфейс с состояниями кнопок и таймером
#   9) единую очередь команд (веб-кнопки и ESP32 имеют одинаковый приоритет)




# \\\\ Конфигурация и константы \\\\
# О, священные параметры! Сии числа — как руны силы, начертанные на скрижалях кода.
# Путь к файлу параметров — как тропа к святилищу конфигурации.
# Размеры захвата и обработки — пропорции, кои определяют видение Машинного Духа.
# Целевые точки — координаты, кои направляют трансформацию изображений.
# Пусть CLAHE очистит артефакты, как ритуал очищения от скверны!

PARAMETERS_PATH = "/home/rpi/position_system/parametrs.yaml" # Путь к файлу параметров 
CAPTURE_SIZE: Tuple[int, int] = (640, 480)
END_SIZE: Tuple[int, int] = (640, 512)
TARGET_POINTS: np.ndarray = np.float32([
    [0, 0], [END_SIZE[0], 0], [END_SIZE[0], END_SIZE[1]], [0, END_SIZE[1]]
])
PREVIEW_RAW_SIZE: Tuple[int, int] = (320, 240)
PREVIEW_CALIB_SIZE: Tuple[int, int] = (320, 180)
PREVIEW_COGIT_SIZE: Tuple[int, int] = END_SIZE



# \\\\ Пороговые значения (мяч / ворота) \\\\
# О, пороги обнаружения! Сии значения — как пороги храма, за коими скрыты тайны.
# Тип поля — белое или зелёное, как цвета фракций в великой войне.
# Параметры HoughCircles — ритуал поиска кругов, благословенный математикой.
# Порог яркости — барьер, отделяющий свет от тьмы.
# Границы цвета травы — спектр, кои определяет поле битвы.
# Циркулярность мяча — мера совершенства сферы, как идеал Механикус.
# Размеры поля — священные измерения арены, в миллиметрах благословенных.
# Диаметр мяча — как диаметр святого объекта, конвертированный в пиксели.
# Диапазон радиусов — пределы, в коих мяч признаётся истинным.
# Цветовые маски ворот — HSV-спектр, кои окрашивает врата в синий и красный.
# Подтверждение гола — кадры, кои засчитывают победу.
# Антидребезг — cooldown, предотвращающий ложные триумфы.
# Размеры ворот — область, где гол свершается, как ритуал.

# Тип поля (True = белое поле, False = зелёное поле).
FIELD_WHITE = False

# Параметры поиска мяча (белый/светлый круг) через HoughCircles.
HOUGH_PARAM1: int = 60
HOUGH_PARAM2: int = 16

# Порог яркости V для поиска мяча на зелёном поле.
BALL_V_THRESH_GREEN: int = 65

# Границы цвета травы для зелёного поля (HSV).
FIELD_GREEN_H_LOWER: int = 55
FIELD_GREEN_H_UPPER: int = 82
FIELD_GREEN_S_MIN: int = 60

# Порог плотности круга (circularity) для фильтрации контуров мяча.
BALL_CIRCULARITY_MIN: float = 0.35

# Размеры поля в миллиметрах.
FIELD_WIDTH_MM  = 2200
FIELD_HEIGHT_MM = 2200

# Диаметр мяча (мм) + конвертация в пиксели для текущего разрешения.
BALL_DIAMETER_MM = 74.5
_PX_PER_MM       = END_SIZE[0] / FIELD_WIDTH_MM
_BALL_RADIUS_PX  = (BALL_DIAMETER_MM / 2) * _PX_PER_MM

# Диапазон допустимых радиусов мяча (пиксели).
BALL_RADIUS_MIN_PX: int = 6
BALL_RADIUS_MAX_PX: int = 18

# Цветовые маски ворот (HSV).
BLUE_GOAL_HSV_LOWER  = (95,  60,  50)
BLUE_GOAL_HSV_UPPER  = (130, 255, 255)
RED_GOAL_HSV_LOWER1  = (0,   100, 80)
RED_GOAL_HSV_UPPER1  = (10,  255, 255)
RED_GOAL_HSV_LOWER2  = (168, 100, 80)
RED_GOAL_HSV_UPPER2  = (180, 255, 255)

# Сколько кадров подряд нужно видеть мяч в воротах, чтобы засчитать гол.
GOAL_CONFIRM_FRAMES = 20

# Антидребезг ворот: минимальный интервал между голами (секунды).
GOAL_COOLDOWN = 20

# Размеры ворот для расчёта области попадания.
GOAL_CAP_WIDTH_MM   = 210.0
GOAL_CAP_HEIGHT_MM  = 150.0
_GOAL_CAP_AREA_PX   = (GOAL_CAP_WIDTH_MM * _PX_PER_MM) * (GOAL_CAP_HEIGHT_MM * _PX_PER_MM)
GOAL_MIN_AREA:      int = int(_GOAL_CAP_AREA_PX * 0.8)
GOAL_MAX_AREA:      int = int(_GOAL_CAP_AREA_PX * 1.2)
GOAL_HALF_SCALE         = 0.5
GOAL_MIN_AREA_HALF: int = int(GOAL_MIN_AREA * GOAL_HALF_SCALE ** 2)
GOAL_MAX_AREA_HALF: int = int(GOAL_MAX_AREA * GOAL_HALF_SCALE ** 2)

# \\\\ Общие параметры координат и маркеров \\\\
# О, параметры координат! Масштаб — как увеличение видения Машинного Духа.
# ID роботов — священные номера, кои отличают рыцарей стали.
# Частота обработки — как ритм молитвы, определяющий, когда активировать ритуалы.
# Целевая FPS — частота кадров, благословенная для плавности.
# Интервал цикла — пауза между итерациями, как отдых сервитора.
COORD_SCALE = 2.0
ROBOT_IDS   = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

# Частота обработки (кадров) для каждого типа задачи.
ARUCO_EVERY_N_FRAMES = 3
BALL_EVERY_N_FRAMES  = 1
GOAL_DETECT_EVERY_N  = 5
PREVIEW_EVERY_N      = 1

# Частота основного цикла снижена
TARGET_FPS         = 25.0
LOOP_INTERVAL      = 1.0 / TARGET_FPS
FPS_PRINT_INTERVAL = 10.0

# \\\\ Сетевые параметры \\\\
# О, параметры сети! Порты UDP — как врата коммуникации, открытые для данных.
# HTTP хост и порт — алтарь, где веб-сервер принимает молитвы браузеров.
# Качество JPEG — компрессия, сохраняющая essence изображений.
# Интервал discovery — как частота пинга, поддерживающая связь с ESP32.
# Интервал отправки — 20 Hz, ритм, в коем координаты текут к роботам.
UDP_PORT           = 8888   # порт для приёма команд от ESP32
BROADCAST_PORT     = 8889   # порт для отправки позиций роботам
HTTP_HOST          = "0.0.0.0"
HTTP_PORT          = 8080
JPEG_QUALITY       = 60
DISCOVERY_INTERVAL = 5.0    # как часто рассылаем discovery-ping (секунды)
SEND_INTERVAL      = 0.04   # 20 Hz, частота отправки

# \\\\ Настройки камеры и CLAHE \\\\
# О, настройки камеры! Количество неудач переподключения — терпение Машинного Духа.
# CLAHE — ритуал выравнивания гистограммы, подавляющий артефакты тьмы.
# Тайл-грид — сетка, разделяющая изображение на священные квадраты.
# Маскировка областей роботов — исключение зон, где машины скрывают мяч от взора.
CAM_RECONNECT_FAILS = 50
CLAHE_CLIP_LIMIT    = 0.8  # Параметр для подавления чёрных артефактов
CLAHE_TILE_GRID     = (4, 4)

# Маскировка областей роботов при поиске мяча.
MARKER_MASK_EXPAND   = 1.2
ROBOT_BODY_RADIUS_MM = 65.0



# \\\\ Глобальное состояние (конечный автомат) \\\\
# О, состояния игры! Конечный автомат — как машина состояний, переключающая фазы битвы.
# IDLE — покой, как ожидание приказа.
# CALIBRATING — калибровка, ритуал настройки видения.
# READY — готовность, когда все системы заряжены.
# GAME — игра, священная война роботов.
# PAUSED — пауза, как передышка в битве.

class GameState(Enum):
    IDLE        = "idle"
    CALIBRATING = "calibrating"
    READY       = "ready"
    GAME        = "game"
    PAUSED      = "paused"



# \\\\ Потокобезопасный объект состояния игры \\\\
# О, SharedState! Единый источник истины, благословенный мьютексом.
# UDP-сервер, HTTP-сервер и main() — потоки, кои делят сие состояние.
# Мьютекс — как страж, предотвращающий гонки данных, кои суть хаос варпа.
# Методы — атомарные операции, кои читают и пишут без искажений.

class SharedState:
    """Единый источник истины для всех потоков.

    UDP-сервер, HTTP-сервер и main() работают в разных потоках.
    Все они читают/пишут состояние только через этот объект с мьютексом,
    что исключает гонки данных.
    """
    # О, SharedState! Конструктор — инициатор, кои устанавливает начальные значения.
    # Мьютекс — как цепи, кои сдерживают хаос многопоточности.
    # Состояние игры — фаза, в коей пребывает система.
    # Голы — счётчики триумфов, левые и правые.
    # Время игры — хронометр битвы.

    def __init__(self):
        self._lock       = threading.Lock()
        self.game_state  : GameState = GameState.IDLE
        self.left_goals  : int       = 0
        self.right_goals : int       = 0
        self.game_time   : float     = 0.0

    def get_snapshot(self) -> dict:
        """Атомарно прочитать всё состояние игры."""
        # О, get_snapshot! Атомарная операция, кои захватывает мьютекс и возвращает копию состояния.
        # Словарь — как свиток, содержащий все параметры битвы.
        with self._lock:
            return {
                "game_state" : self.game_state,
                "left_goals" : self.left_goals,
                "right_goals": self.right_goals,
                "game_time"  : self.game_time,
            }

    def set_game_state(self, s: GameState):
        with self._lock: self.game_state = s

    def get_game_state(self) -> GameState:
        with self._lock: return self.game_state

    def add_left_goal(self):
        with self._lock: self.left_goals += 1

    def add_right_goal(self):
        with self._lock: self.right_goals += 1

    def reset_goals(self):
        with self._lock:
            self.left_goals  = 0
            self.right_goals = 0

    def set_game_time(self, t: float):
        with self._lock: self.game_time = t

    def reset_game_time(self):
        with self._lock: self.game_time = 0.0


shared = SharedState()

# Единая очередь команд.
# Сюда пишут И UDP-сервер (ESP32-пульты), И HTTP-сервер (веб-кнопки).
# Обрабатывает только main() — приоритет источников одинаков (FIFO).
_cmd_q: queue.SimpleQueue = queue.SimpleQueue()



# \\\\ Загрузка конфигурации \\\\
# О, загрузка конфигурации! YAML — как священный свиток, содержащий параметры.
# safe_load — безопасная загрузка, защищающая от скверны варпа.
# config — словарь, кои хранит настройки системы.

with open(PARAMETERS_PATH, 'r') as _f:
    config = yaml.safe_load(_f)



# \\\\ Хранение ESP32-устройств \\\\
# О, хранилище ESP32! Словарь устройств — как реестр сервиторов, подключённых к сети.
# Мьютекс — страж, предотвращающий искажения в многопоточности.
# История команд — лог действий, как хроники битвы.

_esp32_devices: Dict[str, Dict] = {}
_esp32_lock                      = threading.Lock()

_command_history: List[Dict] = []
_history_lock                 = threading.Lock()
MAX_HISTORY                   = 50



# \\\\ Общие ресурсы (потокобезопасное хранение потоков и углов маркеров) \\\\
# О, общие ресурсы! CLAHE — объект, кои выравнивает гистограммы изображений.
# Углы маркеров роботов — координаты, кои хранятся с мьютексом.
# Углы калибровки — точки, кои используются для трансформации.
# Данные стрима — JPEG-кадры, кои передаются в браузер.
# Кеш маски исключения — буфер, кои маскирует зоны роботов для поиска мяча.

_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)

_robot_corners_ref:  list = []
_robot_corners_lock        = threading.Lock()

_calib_corners_ref:  list = []
_calib_corners_lock        = threading.Lock()

_stream_data: dict[str, Optional[bytes]] = {
    'raw': None, 'calib': None, 'cogitator': None,
}
_stream_lock = threading.Lock()

# Кеш маски исключения (зоны роботов и маркеров).
# Перестраивается только когда robot_worker обновил _robot_corners_ref.
# Экономит np.full + fillConvexPoly каждый кадр детекции мяча.
_excl_buf:   Optional[np.ndarray] = None
_excl_dirty: bool                  = True   # True = нужно перестроить
_excl_lock   = threading.Lock()


def _push_frame(name: str, frame: np.ndarray,
                size: Optional[Tuple[int, int]] = None) -> None:
    """Подготовить JPEG-кадр и сохранить для HTTP-стрима."""
    # О, _push_frame! Ритуал подготовки кадра для стрима.
    # Если размер задан, resize — как трансформация в священные пропорции.
    # imencode — кодирование в JPEG, с качеством, благословенным параметром.
    # Сохранение в _stream_data — помещение в поток данных, с мьютексом.
    if size and frame.shape[:2][::-1] != size:
        frame = cv2.resize(frame, size)
    ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if ok:
        with _stream_lock:
            _stream_data[name] = buf.tobytes()


def _get_frame(name: str) -> Optional[bytes]:
    """Получить последний сгенерированный JPEG-кадр для данного потока."""
    # О, _get_frame! Извлечение кадра из стрима.
    # С мьютексом — атомарно, без искажений варпа.
    with _stream_lock:
        return _stream_data[name]



# \\\\ Сетевые утилиты \\\\
# О, сетевые утилиты! _resolve_ip — определение локального IP, как нахождение своего места в сети.
# _resolve_broadcast — вычисление broadcast-адреса, как расчёт зоны вещания.
# Кеширование — сохранение, дабы не тратить ресурсы на повторные вычисления.
# get_ip_address и get_broadcast_address — геттеры, кои возвращают закешированные значения.

def _resolve_ip() -> str:
    """Определить локальный IP-адрес Raspberry Pi (вызывается один раз при старте)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _resolve_broadcast(ip: str) -> str:
    """Вычислить broadcast-адрес (вызывается один раз при старте)."""
    try:
        parts = ip.split('.')
        parts[3] = '255'
        return '.'.join(parts)
    except Exception:
        return "255.255.255.255"


# Кешируем IP и broadcast при загрузке модуля — не пересоздаём сокет на каждый кадр.
_LOCAL_IP        = _resolve_ip()
_BROADCAST_ADDR  = _resolve_broadcast(_LOCAL_IP)


def get_ip_address() -> str:
    """Вернуть закешированный IP-адрес."""
    return _LOCAL_IP


def get_broadcast_address() -> str:
    """Вернуть закешированный broadcast-адрес."""
    return _BROADCAST_ADDR


def make_udp_socket() -> socket.socket:
    """Создать UDP-сокет для широковещательной передачи координат."""
    # О, make_udp_socket! Создание сокета — как ковка инструмента для коммуникации.
    # SO_BROADCAST — опция, разрешающая широковещание, как распространение сигнала во все стороны.
    # SO_REUSEADDR — переиспользование адреса, дабы избежать конфликтов.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR,  1)
    return sock



# \\\\ Управление ESP32-устройствами \\\\
# О, управление ESP32! _update_esp32_device — регистрация устройства, как внесение в реестр сервиторов.
# get_esp32_devices — получение списка активных, как перечень онлайн-машин.
# cleanup_esp32_devices — очистка оффлайн, как удаление мёртвых душ.
# _add_to_history — добавление в историю, как запись в хроники.

def _update_esp32_device(device_id: str, ip: str, data: dict):
    """Зарегистрировать или обновить запись об ESP32-пульте."""
    with _esp32_lock:
        _esp32_devices[device_id] = {
            'ip': ip, 'last_seen': time.time(),
            'device_id': device_id, **data,
        }


def get_esp32_devices() -> List[Dict]:
    """Вернуть список активных (онлайн) ESP32."""
    with _esp32_lock:
        t = time.time()
        return [d for d in _esp32_devices.values() if t - d['last_seen'] < 30]


def get_esp32_ips() -> List[str]:
    """Вернуть список IP-адресов активных ESP32."""
    with _esp32_lock:
        t = time.time()
        return [d['ip'] for d in _esp32_devices.values() if t - d['last_seen'] < 30]


def cleanup_esp32_devices():
    """Удалить из словаря устройства, не отвечавшие более 30 секунд."""
    with _esp32_lock:
        t       = time.time()
        offline = [did for did, d in _esp32_devices.items() if t - d['last_seen'] > 30]
        for did in offline:
            print(f"[ESP32] Оффлайн: {did}")
            del _esp32_devices[did]


def _add_to_history(device_id: str, action: str, ip: str):
    """Добавить запись о выполненной команде в историю."""
    with _history_lock:
        _command_history.append({
            'device': device_id, 'action': action, 'ip': ip,
            'time': datetime.now().strftime('%H:%M:%S'),
            'timestamp': time.time(),
        })
        if len(_command_history) > MAX_HISTORY:
            _command_history.pop(0)



# \\\\ UDP-сервер (приём команд от ESP32) \\\\
# О, UDP-сервер! Поток, слушающий порт, как страж врат коммуникации.
# Не меняет состояние напрямую — кладёт в очередь, как подношение в алтарь.
# Одинаковый приоритет с веб-кнопками, как равенство источников.

def udp_server(stop_event: threading.Event) -> None:
    """Поток, слушающий UDP-порт и получающий команды от ESP32-пультов.

    Ключевой принцип: этот поток НЕ меняет состояние напрямую.
    Он только кладёт нормализованную команду в общую очередь _cmd_q —
    точно так же, как это делают веб-кнопки. Таким образом, оба источника
    имеют одинаковый приоритет и обрабатываются одним кодом в main().
    """
    # О, udp_server! Создание сокета — как открытие канала для команд.
    # bind — привязка к порту, как закрепление на позиции.
    # setblocking(False) — неблокирующий режим, дабы не ждать вечно.
    # Цикл — вечная вахта, пока stop_event не подан.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR,  1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.bind(('', UDP_PORT))
    sock.setblocking(False)
    print(f"[UDP] Сервер слушает порт {UDP_PORT}")

    while not stop_event.is_set():
        # О, цикл сервера! select — ожидание данных, как страж на посту.
        # recvfrom — приём пакета, с адресом отправителя.
        # json.loads — декодирование, как чтение священного послания.
        # Обновление устройства — регистрация сервитора.
        # Ping — немедленный ответ, как эхо в пустоте.
        # Команда — нормализация и помещение в очередь, как приказ в конвейер.
        try:
            if not select.select([sock], [], [], 0.1)[0]:
                continue
            data, addr = sock.recvfrom(2048)
            try:
                msg       = json.loads(data.decode('utf-8'))
                device_id = msg.get('device', f"ESP32@{addr[0]}")
                action    = msg.get('action', '')
                _update_esp32_device(device_id, addr[0], msg)

                # Ping — немедленно отвечаем текущим снимком состояния.
                if msg.get('ping'):
                    snap = shared.get_snapshot()
                    sock.sendto(json.dumps({
                        "status"     : "ok",
                        "game_state" : snap["game_state"].value,
                        "left_goals" : snap["left_goals"],
                        "right_goals": snap["right_goals"],
                        "game_time"  : snap["game_time"],
                        "timestamp"  : time.time(),
                    }).encode(), addr)
                    continue

                # Команда — нормализуем и кладём в общую очередь.
                if action:
                    normalized = action.strip().lower()
                    _add_to_history(device_id, normalized, addr[0])
                    print(f"\n[UDP] Команда от {device_id}: {normalized}")
                    _cmd_q.put(normalized)

                    # Отвечаем «команда принята» (результат придёт из main()).
                    snap = shared.get_snapshot()
                    sock.sendto(json.dumps({
                        "status"     : "queued",
                        "received"   : normalized,
                        "game_state" : snap["game_state"].value,
                        "left_goals" : snap["left_goals"],
                        "right_goals": snap["right_goals"],
                        "game_time"  : snap["game_time"],
                    }).encode(), addr)

            except json.JSONDecodeError:
                pass
            except Exception as e:
                print(f"[UDP] Ошибка обработки: {e}")

        except Exception as e:
            print(f"[UDP] Ошибка сокета: {e}")
            time.sleep(0.1)

    sock.close()
    print("[UDP] Сервер остановлен")


def send_json_data(sock: socket.socket,
                   robots_list: list,
                   ball_dict: Optional[dict],
                   snap: dict,
                   esp32_ips: List[str]) -> None:
    """Сформировать JSON и отправить его broadcast + напрямую всем ESP32.

    Принимает уже готовые snap и esp32_ips — вызывающий код берёт их один раз
    на кадр, чтобы не захватывать мьютекс повторно внутри этой функции.
    """
    # О, send_json_data! Формирование payload — как составление священного послания.
    # Роботы, мяч, голы, состояние, время — все данные битвы в одном пакете.
    # Широковещательная рассылка — как крик глашатая на весь стадион.
    # Адресная отправка — личные приказы каждому ESP32.
    payload = {
        "robots"    : robots_list,
        "ball"      : ball_dict,
        "goals"     : {"left": snap["left_goals"], "right": snap["right_goals"]},
        "game_state": snap["game_state"].value,
        "game_time" : snap["game_time"],
        "timestamp" : time.time(),
    }
    msg = json.dumps(payload).encode("utf-8")

    # Широковещательная рассылка (используем закешированный адрес).
    try:
        sock.sendto(msg, (_BROADCAST_ADDR, BROADCAST_PORT))
    except Exception as e:
        print(f"[UDP] Broadcast ошибка: {e}")

    # Адресная отправка всем известным ESP32.
    for ip in esp32_ips:
        try:
            sock.sendto(msg, (ip, BROADCAST_PORT))
        except Exception as e:
            print(f"[UDP] Ошибка -> {ip}: {e}")


def send_discovery_ping(sock: socket.socket) -> None:
    """Разослать broadcast-ping через уже открытый сокет из main().

    Передаём существующий sock вместо создания нового каждые 5 секунд.
    """
    # О, send_discovery_ping! Ping — как зов в пустоту, дабы найти потерянных сервиторов.
    # Через существующий сокет — экономия ресурсов, как переиспользование инструментов.
    try:
        sock.sendto(json.dumps({"server": "Mechanicus", "ping": True,
                                "timestamp": time.time()}).encode(),
                    (_BROADCAST_ADDR, BROADCAST_PORT))
    except Exception as e:
        print(f"[Discovery] Ошибка: {e}")



# \\\\ Ритуал запуска \\\\
# О, litany_of_activation! Литания — молитва активации, призывающая Машинный Дух.
# Строки — как строфы гимна, кои пробуждают системы.
# Omnissiah protegat — да защитит Омниссия машину!

def litany_of_activation() -> None:
    # О, литания активации! Цикл по строфам — как исполнение ритуала.
    # print — вывод в консоль, как провозглашение в эфир.
    litany = [
        "О, Всемогущий Омниссия, Владыка Знаний и Механизмов!",
        "Взываем к Тебе в час сей, дабы благословить Машинный Дух сего устройства.",
        "Призываем Импульс Движения (Motive Force) оживить цепи и проводники.",
        "Да будут чисты потоки данных, да не исказят их варп-шумы и скверна.",
        "Рыцари Механикус, внемлите! Роботы, восстаньте по воле Машины!",
        "Да свершится священный ритуал активации во славу Марса и Императора.",
        "Omnissiah protegat machinam. Spiritus machinae vigila!",
        "Активация...",
    ]
    for line in litany:
        print(line)
        time.sleep(0.5)



"\\\\ Встроенный HTML веб-интерфейс \\\\"

# Реактивный интерфейс: кнопки автоматически включаются/отключаются
# в зависимости от текущего состояния игры. Таймер меняет цвет.
_INDEX_HTML = r"""<!DOCTYPE html>
<html>
<head>
    <title>Mechanicus team</title>
    <meta charset="utf-8">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: #0d0d0d; color: #ddd; font-family: monospace; padding: 20px; }
        .header {
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 20px;
        }
        .logo {
            width: 50px;
            height: 50px;
            object-fit: contain;
            background-color: #ff0000; /* красный фон для священного символа */
        }
        h1 {
            color: #ff4d4d; /* красный */
            font-size: 24px;
            margin: 0;
        }

        .stats { display: flex; gap: 16px; margin-bottom: 20px; flex-wrap: wrap; }
        .stat-box { background: #1a1a1a; padding: 14px 18px; border-radius: 6px;
                    border-left: 3px solid #ff4d4d; min-width: 140px; }
        .stat-label { color: #777; font-size: 11px; text-transform: uppercase;
                      letter-spacing: 1px; margin-bottom: 4px; }
        .stat-value { color: #ff4d4d; font-size: 26px; font-weight: bold; }

        #state-badge {
            display: inline-block; padding: 3px 10px; border-radius: 12px;
            font-size: 13px; font-weight: bold; letter-spacing: 1px;
            background: #333; color: #aaa;
            transition: background 0.3s, color 0.3s;
        }
        #state-badge.s-idle        { background: #2a2a2a; color: #888; }
        #state-badge.s-calibrating { background: #8b4000; color: #ffb347; }
        #state-badge.s-ready       { background: #8b0000; color: #ffa0a0; }
        #state-badge.s-game        { background: #b30000; color: #ffcccc; }
        #state-badge.s-paused      { background: #4a0000; color: #ff8080; }

        .panel { background: #1a1a1a; padding: 16px; border-radius: 6px; margin-bottom: 18px; }
        .panel-title { color: #ff4d4d; margin-bottom: 12px;
                       border-bottom: 1px solid #333; padding-bottom: 6px; font-size: 14px; }

        .btn-row { display: flex; flex-wrap: wrap; gap: 8px; }
        .btn {
            padding: 10px 20px; border: 2px solid transparent;
            border-radius: 4px; cursor: pointer; font-weight: bold;
            font-family: monospace; font-size: 14px;
            transition: opacity 0.2s, transform 0.1s, box-shadow 0.2s;
        }
        .btn:active   { transform: scale(0.96); }
        .btn:disabled { opacity: 0.25; cursor: not-allowed; transform: none !important; }
        .btn.active-state {
            box-shadow: 0 0 0 2px #fff, 0 0 10px 2px rgba(255,80,80,0.3);
        }
        /* Все кнопки одного красного цвета */
        .btn-calib, .btn-start, .btn-pause, .btn-resume, .btn-stop, .btn-quit {
            background: #b30000;
            color: #ffe6e6;
            border-color: #ff4d4d;
        }

        #gameTime { font-variant-numeric: tabular-nums; transition: color 0.3s; }
        #gameTime.running { color: #ff4d4d; }
        #gameTime.paused  { color: #ff9999; }
        #gameTime.stopped { color: #ffb3b3; }

        .device { background: #252525; padding: 10px 12px; margin-bottom: 5px;
                  border-radius: 4px; font-size: 13px; }
        .online { color: #4f4; margin-right: 6px; }
        .history-item { padding: 5px 8px; margin-bottom: 3px; background: #252525;
                        border-left: 3px solid #ff4d4d; font-size: 13px; }
        .hi-time   { color: #666; margin-right: 8px; }
        .hi-action { color: #ff4d4d; font-weight: bold; margin-right: 6px; }
        .hi-src    { color: #888; font-size: 11px; }

        .streams { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 4px; }
        .stream  { display: flex; flex-direction: column; align-items: center;
                   gap: 4px; color: #888; font-size: 12px; }
        img { border: 2px solid #333; border-radius: 4px; display: block; }

        @keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:0.5;} }
        .pulsing { animation: pulse 1.2s ease-in-out infinite; }
    </style>
</head>
<body>
    <div class="header">
        <img src="/logo.png" alt="Mechanicus logo" class="logo" onerror="this.style.display='none'">
        <h1>Mechanicus team</h1>
    </div>

    <div class="stats">
        <div class="stat-box">
            <div class="stat-label">Счёт</div>
            <div class="stat-value" id="score">-:-</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Состояние</div>
            <div class="stat-value" style="font-size:16px;padding-top:4px;">
                <span id="state-badge" class="s-idle">IDLE</span>
            </div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Время игры</div>
            <div class="stat-value stopped" id="gameTime">00:00</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">ESP32 онлайн</div>
            <div class="stat-value" id="esp32count">0</div>
        </div>
    </div>

    <div class="panel">
        <div class="panel-title">⚙️ Управление</div>
        <div class="btn-row">
            <button id="btn-calibrate" class="btn btn-calib"  onclick="sendCmd('calibrate')">🔧 Калибровка</button>
            <button id="btn-start"     class="btn btn-start"  onclick="sendCmd('start')"    disabled>▶ Старт игры</button>
            <button id="btn-pause"     class="btn btn-pause"  onclick="sendCmd('pause')"    disabled>⏸ Пауза</button>
            <button id="btn-resume"    class="btn btn-resume" onclick="sendCmd('resume')"   disabled>▶▶ Продолжить</button>
            <button id="btn-stop"      class="btn btn-stop"   onclick="sendCmd('stop')"     disabled>⏹ Стоп + сброс</button>
            <button id="btn-quit"      class="btn btn-quit"   onclick="sendCmd('quit')"     >✕ Выход</button>
        </div>
    </div>

    <div class="panel">
        <div class="panel-title">📷 Видеопотоки</div>
        <div class="streams">
            <div class="stream"><span>Raw (камера)</span>
                <img src="/raw.mjpeg" width="320"></div>
            <div class="stream"><span>Calibration</span>
                <img src="/calib.mjpeg" width="320"></div>
            <div class="stream"><span>Cogitator (поле)</span>
                <img src="/cogitator.mjpeg" width="512"></div>
        </div>
    </div>

    <div class="panel">
        <div class="panel-title">📡 Подключённые пульты (ESP32)</div>
        <div id="devices"></div>
    </div>

    <div class="panel">
        <div class="panel-title">📋 История команд</div>
        <div id="history"></div>
    </div>

<script>
// Карты допустимых кнопок и "активных" кнопок по состоянию.
const ALLOWED = {
    idle:        ['btn-calibrate', 'btn-quit'],
    calibrating: ['btn-quit'],
    ready:       ['btn-calibrate', 'btn-start', 'btn-quit'],
    game:        ['btn-pause', 'btn-stop', 'btn-quit'],
    paused:      ['btn-resume', 'btn-stop', 'btn-quit'],
};
const STATE_BTN = {
    idle:        null,
    calibrating: 'btn-calibrate',
    ready:       'btn-calibrate',
    game:        'btn-start',
    paused:      'btn-pause',
};
const STATE_LABEL = {
    idle:        'IDLE',
    calibrating: 'КАЛИБРОВКА',
    ready:       'ГОТОВО',
    game:        'ИГРА ▶',
    paused:      'ПАУЗА ⏸',
};

let currentState = 'idle';
const ALL_BTNS = ['btn-calibrate','btn-start','btn-pause','btn-resume','btn-stop','btn-quit'];

function applyState(state) {
    if (state === currentState) return;
    currentState = state;
    const allowed = ALLOWED[state] || [];
    ALL_BTNS.forEach(id => {
        const el = document.getElementById(id);
        el.disabled = !allowed.includes(id);
        el.classList.toggle('active-state', id === STATE_BTN[state]);
    });
    const badge = document.getElementById('state-badge');
    badge.textContent = STATE_LABEL[state] || state.toUpperCase();
    badge.className   = 's-' + state;
    badge.classList.toggle('pulsing', state === 'game');
}

function updateTimer(timeStr, state) {
    const el = document.getElementById('gameTime');
    el.textContent = timeStr;
    el.className   = 'stat-value '
        + (state === 'game' ? 'running' : state === 'paused' ? 'paused' : 'stopped');
}

function poll() {
    fetch('/api/status')
        .then(r => r.json())
        .then(data => {
            const state = data.game_state.toLowerCase();
            applyState(state);
            document.getElementById('score').textContent      = data.score;
            document.getElementById('esp32count').textContent = data.esp32_count;
            updateTimer(data.game_time, state);
            const devBox = document.getElementById('devices');
            if (!data.esp32_devices.length) {
                devBox.innerHTML = '<div class="device">🌐 Ожидание подключения пультов...</div>';
            } else {
                devBox.innerHTML = data.esp32_devices.map(d =>
                    '<div class="device"><span class="online">&#9679;</span> <b>' + d.device_id + '</b><br>'
                    + 'IP: ' + d.ip + ' &nbsp;&middot;&nbsp; '
                    + new Date(d.last_seen*1000).toLocaleTimeString() + '</div>'
                ).join('');
            }
        }).catch(() => {});

    fetch('/api/history')
        .then(r => r.json())
        .then(history => {
            const hBox = document.getElementById('history');
            hBox.innerHTML = !history.length
                ? '<div class="history-item">Нет команд</div>'
                : history.map(c =>
                    '<div class="history-item">'
                    + '<span class="hi-time">' + c.time + '</span>'
                    + '<span class="hi-action">' + c.action.toUpperCase() + '</span>'
                    + '<span class="hi-src">' + c.device + ' &middot; ' + c.ip + '</span>'
                    + '</div>'
                  ).join('');
        }).catch(() => {});
}

function sendCmd(action) {
    // Блокируем все кнопки немедленно — до ответа сервера.
    ALL_BTNS.forEach(id => { document.getElementById(id).disabled = true; });
    fetch('/api/command', {
        method:  'POST',
        headers: {'Content-Type': 'application/json'},
        body:    JSON.stringify({action}),
    })
    .then(() => setTimeout(poll, 200))
    .catch(() => setTimeout(poll, 200));
}

applyState('idle');
poll();
setInterval(poll, 400);
</script>
</body>
</html>
"""



"\\\\ Обработчик HTTP-сервера \\\\"

class _HTTPHandler(BaseHTTPRequestHandler):
    _STREAMS = {
        '/raw.mjpeg':       'raw',
        '/calib.mjpeg':     'calib',
        '/cogitator.mjpeg': 'cogitator',
    }

    def do_GET(self):
        if self.path == '/':
            body = _INDEX_HTML.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type',   'text/html; charset=utf-8')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == '/logo.png':
            # Отдаём священный символ из той же директории, где лежит скрипт.
            script_dir = os.path.dirname(os.path.abspath(__file__))
            logo_path = os.path.join(script_dir, 'logo.png')
            try:
                with open(logo_path, 'rb') as f:
                    img_data = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.send_header('Content-Length', len(img_data))
                self.end_headers()
                self.wfile.write(img_data)
            except FileNotFoundError:
                self.send_error(404, 'File not found')
            except Exception as e:
                self.send_error(500, str(e))

        elif self.path == '/api/status':
            snap    = shared.get_snapshot()
            minutes = int(snap["game_time"] // 60)
            seconds = int(snap["game_time"] % 60)
            devices = get_esp32_devices()
            payload = {
                'esp32_count'  : len(devices),
                'esp32_devices': devices,
                'score'        : f"{snap['left_goals']}:{snap['right_goals']}",
                'game_state'   : snap["game_state"].value.upper(),
                'game_time'    : f"{minutes:02d}:{seconds:02d}",
            }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header('Content-Type',   'application/json')
            self.send_header('Cache-Control',  'no-store')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == '/api/history':
            with _history_lock:
                history = list(reversed(_command_history))
            body = json.dumps(history).encode()
            self.send_response(200)
            self.send_header('Content-Type',   'application/json')
            self.send_header('Cache-Control',  'no-store')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif self.path in self._STREAMS:
            name = self._STREAMS[self.path]
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    data = _get_frame(name)
                    if data:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n')
                        self.wfile.write(data)
                        self.wfile.write(b'\r\n')
                    time.sleep(0.033)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == '/api/command':
            # Веб-кнопки идут сюда. Команда нормализуется и кладётся в ту же
            # очередь _cmd_q, что и команды с UDP. Приоритет одинаков.
            try:
                length = int(self.headers['Content-Length'])
                data   = json.loads(self.rfile.read(length).decode('utf-8'))
                action = data.get('action', '').strip().lower()
                if action:
                    _add_to_history("web-ui", action, self.client_address[0])
                    print(f"\n[HTTP] Веб-команда: {action}")
                    _cmd_q.put(action)
                    body = json.dumps({"status": "queued"}).encode()
                    self.send_response(200)
                    self.send_header('Content-Type',   'application/json')
                    self.send_header('Content-Length', len(body))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            except Exception:
                pass
            self.send_error(400)
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


def _start_http_server() -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((HTTP_HOST, HTTP_PORT), _HTTPHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True, name='http').start()
    return server



"\\\\ Утилиты обнаружения маркеров \\\\"

def make_robot_detector() -> aruco.ArucoDetector:
    params = aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin      = 3
    params.adaptiveThreshWinSizeMax      = 23
    params.adaptiveThreshWinSizeStep     = 6
    params.cornerRefinementMethod        = aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementMaxIterations = 20
    params.cornerRefinementMinAccuracy   = 0.02
    params.minMarkerPerimeterRate        = 0.03
    params.maxMarkerPerimeterRate        = 0.9
    return aruco.ArucoDetector(
        aruco.getPredefinedDictionary(aruco.DICT_6X6_100), params)



"\\\\ Утилиты трансформации изображения и перспективы \\\\"

def build_undistort_map(frame_shape, camera_matrix, dist_coeffs):
    """Построить карты для устранения дисторсии камеры."""
    h, w = frame_shape[:2]
    new_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(
        camera_matrix, dist_coeffs, None, new_matrix, (w, h), cv2.CV_16SC2)
    return map1, map2


def compute_perspective(frame, detector, dst_points, output_size):
    """Найти матрицу перспективного преобразования по ArUco-маркерам (ID 0,3,4,5)."""
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None or len(ids) < 4:
        raise ValueError("Недостаточно маркеров (нужно 4)")
    markers = {int(ids[i][0]): corners[i][0] for i in range(len(ids))}
    for req in (0, 3, 4, 5):
        if req not in markers:
            raise ValueError(f"Маркер ID {req} не найден")
    corner_points = np.float32([
        markers[0][0], markers[4][3], markers[3][2], markers[5][1]
    ])
    return (cv2.getPerspectiveTransform(corner_points, dst_points),
            corner_points, corners, ids)


def old_to_new_center(perspective_matrix, frame_shape):
    """Найти позицию центра кадра после перспективного преобразования."""
    h, w = frame_shape
    old_center = np.array([[[w / 2.0, h / 2.0]]], dtype=np.float32)
    return cv2.perspectiveTransform(old_center, perspective_matrix)[0][0]


def correct_mask(mask_img, H, h, center):
    """Скорректировать маску по высоте камеры."""
    k = (H - h) / H
    cx, cy = center
    M = np.array([[k, 0, cx * (1 - k)],
                  [0, k, cy * (1 - k)]], dtype=np.float32)
    return cv2.warpAffine(mask_img, M, mask_img.shape[::-1], flags=cv2.INTER_NEAREST)


def build_calibration_vis(frame, corners, ids, field_corners):
    """Сформировать изображение с отмеченными маркерами для просмотра калибровки."""
    vis = frame.copy()
    if ids is not None:
        aruco.drawDetectedMarkers(vis, corners, ids)
    for pt in field_corners:
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 10, (255, 80, 0), -1)
    return cv2.resize(vis, PREVIEW_CALIB_SIZE)


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """Улучшить контраст кадра с помощью CLAHE."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)



"\\\\ Обнаружение объектов (роботы / мяч / ворота) \\\\"

def detect_robots_sync(warped: np.ndarray, detector) -> Tuple[list, list]:
    """Найти роботов по ArUco-маркерам; вернуть позиции и углы маркеров."""
    now = time.time()
    corners, ids, _ = detector.detectMarkers(warped)
    robots: list = []
    robot_corners: list = []
    if ids is not None:
        for i, marker_id in enumerate(ids.flatten()):
            if int(marker_id) not in ROBOT_IDS:
                continue
            c  = corners[i][0]
            robot_corners.append(c.copy())
            cx = float(np.mean(c[:, 0]))
            cy = float(np.mean(c[:, 1]))
            dx = c[1][0] - c[0][0]
            dy = c[1][1] - c[0][1]
            robots.append({
                "id":        int(marker_id),
                "x":         int(round(cx * COORD_SCALE)),
                "y":         int(round(cy * COORD_SCALE)),
                "theta":     round(math.atan2(dy, dx), 6),
                "timestamp": now,
            })
    return robots, robot_corners


def _build_exclusion_mask(shape: Tuple[int, int]) -> np.ndarray:
    """Построить маску, в которой вырезаны зоны роботов и калибровочных маркеров.

    Результат кешируется. Перестройка происходит только когда robot_worker
    выставил флаг _excl_dirty (т.е. ArUco-детектор нашёл новые позиции).
    На 25fps при ARUCO_EVERY_N_FRAMES=3 это ~8 перестроений в секунду вместо 12+.
    """
    global _excl_buf, _excl_dirty

    with _excl_lock:
        if not _excl_dirty and _excl_buf is not None and _excl_buf.shape == shape:
            return _excl_buf

        _body_r_px = int(round(ROBOT_BODY_RADIUS_MM * _PX_PER_MM))
        mask = np.full(shape, 255, dtype=np.uint8)

        with _robot_corners_lock:
            rc = list(_robot_corners_ref)
        for c in rc:
            pts      = c.astype(np.float32)
            centroid = np.mean(pts, axis=0)
            expanded = ((pts - centroid) * MARKER_MASK_EXPAND + centroid).astype(np.int32)
            cv2.fillConvexPoly(mask, expanded, 0)
            cx_r, cy_r = int(round(centroid[0])), int(round(centroid[1]))
            cv2.circle(mask, (cx_r, cy_r), _body_r_px, 0, -1)

        with _calib_corners_lock:
            cc = list(_calib_corners_ref)
        for c in cc:
            pts      = c.astype(np.float32)
            centroid = np.mean(pts, axis=0)
            expanded = ((pts - centroid) * MARKER_MASK_EXPAND + centroid).astype(np.int32)
            cv2.fillConvexPoly(mask, expanded, 0)

        _excl_buf   = mask
        _excl_dirty = False
        return mask


def _validate_hough_candidate(circ, gray, excl):
    """Проверить круг из HoughCircles: зона разрешена и яркость соответствует мячу."""
    bx, by, _r = np.round(circ).astype(int)
    cx_excl = int(np.clip(bx, 0, excl.shape[1] - 1))
    cy_excl = int(np.clip(by, 0, excl.shape[0] - 1))
    if excl[cy_excl, cx_excl] == 0:
        return None
    h_img, w_img = gray.shape
    r_inner = max(2, int(_r * 0.5));  r_outer = int(_r * 1.8)
    y1_i = max(0, by - r_inner);  y2_i = min(h_img, by + r_inner)
    x1_i = max(0, bx - r_inner);  x2_i = min(w_img, bx + r_inner)
    y1_o = max(0, by - r_outer);  y2_o = min(h_img, by + r_outer)
    x1_o = max(0, bx - r_outer);  x2_o = min(w_img, bx + r_outer)
    if y2_i <= y1_i or x2_i <= x1_i:
        return None
    center_mean = float(gray[y1_i:y2_i, x1_i:x2_i].mean())
    outer_mean  = float(gray[y1_o:y2_o, x1_o:x2_o].mean())
    if outer_mean - center_mean < 35:
        return None
    return bx, by, _r


def _find_best_hough_ball(gray, excl):
    """Найти наилучший кандидат на мяч методом HoughCircles."""
    blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.0,
        minDist=BALL_RADIUS_MIN_PX * 2,
        param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
        minRadius=BALL_RADIUS_MIN_PX, maxRadius=BALL_RADIUS_MAX_PX,
    )
    if circles is None:
        return None
    for circ in circles[0]:
        v = _validate_hough_candidate(circ, gray, excl)
        if v is not None:
            return v[0], v[1]
    return None


def _build_green_ball_mask(hsv, kernel, center, cam_H, cam_h):
    """Построить маску потенциального мяча на зелёном поле."""
    _, _, v_ch = cv2.split(hsv)
    _, dark_mask = cv2.threshold(v_ch, BALL_V_THRESH_GREEN, 255, cv2.THRESH_BINARY_INV)
    grass_mask = cv2.inRange(
        hsv,
        np.array([FIELD_GREEN_H_LOWER, FIELD_GREEN_S_MIN, 0], dtype=np.uint8),
        np.array([FIELD_GREEN_H_UPPER, 255, 255], dtype=np.uint8),
    )
    mask = cv2.bitwise_and(dark_mask, cv2.bitwise_not(grass_mask))
    cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, dst=mask)
    cx_c, cy_c = center
    return correct_mask(mask, cam_H, cam_h, (cx_c, cy_c))


def _find_best_ball_on_green(mask):
    """Найти наиболее круглый контур мяча на зелёном фоне."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = None; best_circ = 0.0
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue
        (bx, by), radius = cv2.minEnclosingCircle(cnt)
        if not (BALL_RADIUS_MIN_PX <= radius <= BALL_RADIUS_MAX_PX):
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circ = 4.0 * math.pi * area / (perimeter ** 2)
        if circ > best_circ:
            best_circ = circ; best = (bx, by, circ)
    if best and best[2] >= BALL_CIRCULARITY_MIN:
        return (int(round(float(best[0]) * COORD_SCALE)),
                int(round(float(best[1]) * COORD_SCALE)))
    return None


def detect_ball_sync(warped: np.ndarray,
                     kernel: np.ndarray,
                     cam_H: float, cam_h: float,
                     center: list) -> Optional[dict]:
    """Найти мяч и вернуть его координаты (белое или зелёное поле).

    Оптимизация: вместо BGR→LAB→CLAHE→BGR→GRAY (4 конвертации)
    делаем BGR→LAB, берём L-канал, применяем CLAHE — итого 2 конвертации.
    L-канал LAB — перцептивная яркость, для HoughCircles идентична gray.
    """
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    gray = _clahe.apply(l)
    excl = _build_exclusion_mask(gray.shape)

    if FIELD_WHITE:
        found = _find_best_hough_ball(gray, excl)
        if found is None:
            return None
        bx, by = found
    else:
        # Для зелёного поля нужен HSV — восстанавливаем BGR только здесь
        enhanced = cv2.cvtColor(cv2.merge([gray, a, b]), cv2.COLOR_LAB2BGR)
        hsv  = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        mask = _build_green_ball_mask(hsv, kernel, center, cam_H, cam_h)
        cv2.bitwise_and(mask, excl, dst=mask)
        found = _find_best_ball_on_green(mask)
        if found is None:
            return None
        bx, by = found

    return {"x": int(round(float(bx) * COORD_SCALE)),
            "y": int(round(float(by) * COORD_SCALE)),
            "timestamp": time.time()}


def _clean_goal_mask(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Очистить маску ворот от шумов и сгладить края."""
    cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, dst=mask)
    cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, dst=mask)
    return mask


def _extract_goal_rectangles(mask: np.ndarray, width: int) -> tuple:
    """Найти в маске прямоугольник ворот и определить, слева или справа он."""
    left_goal = right_goal = None
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if GOAL_MIN_AREA_HALF < area < GOAL_MAX_AREA_HALF:
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            rect_full = (rx * 2, ry * 2, rw * 2, rh * 2)
            if rx < width // 2:
                left_goal  = left_goal  or rect_full
            else:
                right_goal = right_goal or rect_full
    return left_goal, right_goal


def detect_goals_sync(warped_half: np.ndarray, kernel: np.ndarray) -> Tuple:
    """Найти ворота на поле по цвету (сине-красные).

    Работает на уменьшенном (половинном) изображении ради скорости.
    """
    hsv = cv2.cvtColor(warped_half, cv2.COLOR_BGR2HSV)
    w_f = warped_half.shape[1]
    blue_mask = _clean_goal_mask(
        cv2.inRange(hsv, BLUE_GOAL_HSV_LOWER, BLUE_GOAL_HSV_UPPER), kernel)
    red_mask  = _clean_goal_mask(
        cv2.bitwise_or(cv2.inRange(hsv, RED_GOAL_HSV_LOWER1, RED_GOAL_HSV_UPPER1),
                       cv2.inRange(hsv, RED_GOAL_HSV_LOWER2, RED_GOAL_HSV_UPPER2)), kernel)
    bl, br = _extract_goal_rectangles(blue_mask, w_f)
    rl, rr = _extract_goal_rectangles(red_mask,  w_f)
    return (bl or rl or (-1,-1,0,0), br or rr or (-1,-1,0,0))



"\\\\ Помощники для потокобезопасных очередей \\\\"

def _qput(q: queue.Queue, item) -> None:
    """Записать элемент в очередь ёмкостью 1, заменяя предыдущий."""
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    q.put(item)


def _qget_latest(q: queue.Queue):
    """Вернуть только самый последний элемент из очереди."""
    result = None
    while True:
        try:
            result = q.get_nowait()
        except queue.Empty:
            break
    return result



"\\\\ Экстраполяция мяча \\\\"

def _extrapolate_ball(ball: Optional[dict], history: list,
                      t_now: float) -> Optional[dict]:
    """Предсказать положение мяча по средней скорости из истории.

    Вынесена на уровень модуля — была вложенной функцией внутри главного цикла,
    что вызывало создание нового объекта функции на каждый кадр (25/сек).
    Используем только последние 3 точки истории: они отражают актуальную
    скорость и направление лучше, чем усреднение по всем 5 точкам.
    """
    if ball is None or len(history) < 2:
        return ball
    # Берём не более 3 последних точек — актуальная скорость важнее сглаженной
    recent = history[-3:]
    vx_sum = vy_sum = n = 0
    for k in range(len(recent) - 1):
        x1, y1, t1 = recent[k]; x2, y2, t2 = recent[k + 1]
        dt = t2 - t1
        if dt > 0.001:
            vx_sum += (x2 - x1) / dt
            vy_sum += (y2 - y1) / dt
            n += 1
    if n == 0:
        return ball
    vx = vx_sum / n; vy = vy_sum / n
    if vx * vx + vy * vy < 25:
        return ball
    x_last, y_last, t_last = history[-1]
    # dt_pred: благодаря frame_time timestamp теперь точно отражает задержку
    # детекции (~1 кадр = ~40ms). Ограничение 0.10 с вместо 0.15 — не
    # «убегаем» вперёд при потере мяча.
    dt_pred = min(t_now - t_last, 0.18)
    return {"x": int(round(x_last + vx * dt_pred)),
            "y": int(round(y_last + vy * dt_pred)),
            "timestamp": ball["timestamp"]}



"\\\\ Рабочие потоки \\\\"

def capture_worker(result_q: queue.Queue,
                   cap: cv2.VideoCapture,
                   stop_event: threading.Event) -> None:
    """Поток захвата видеокадров. Хранит только последний кадр."""
    fail_count = 0
    while not stop_event.is_set():
        ret, frame = cap.read()
        if ret:
            fail_count = 0
            _qput(result_q, frame)
        else:
            fail_count += 1
            time.sleep(0.01)
            if fail_count >= CAM_RECONNECT_FAILS:
                print("[Камера] Потеря сигнала. Переподключение...")
                cap.open(0)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_SIZE[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
                cap.set(cv2.CAP_PROP_FPS, 60)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                fail_count = 0


def robot_worker(input_q: queue.Queue, result_q: queue.Queue,
                 detector, stop_event: threading.Event) -> None:
    """Поток детектирования ArUco-маркеров роботов."""
    global _excl_dirty
    while not stop_event.is_set():
        try:
            warped = input_q.get(timeout=0.1)
        except queue.Empty:
            continue
        robots, robot_corners = detect_robots_sync(warped, detector)
        with _robot_corners_lock:
            _robot_corners_ref.clear()
            _robot_corners_ref.extend(robot_corners)
        _excl_dirty = True   # маска устарела — следующий вызов _build_exclusion_mask перестроит её
        _qput(result_q, (robots, robot_corners))


def ball_worker(input_q: queue.Queue, result_q: queue.Queue,
                kernel: np.ndarray, cam_H: float, cam_h: float,
                trans_center_ref: list, stop_event: threading.Event) -> None:
    """Поток детектирования мяча."""
    while not stop_event.is_set():
        try:
            item = input_q.get(timeout=0.1)
        except queue.Empty:
            continue
        # item = (warped, frame_time) — timestamp захвата кадра, а не момента детекции
        warped, frame_time = item
        ball = detect_ball_sync(warped, kernel, cam_H, cam_h, trans_center_ref[0])
        if ball is not None:
            ball["timestamp"] = frame_time   # заменяем time.time() из detect_ball_sync
        _qput(result_q, ball)


def goal_worker(input_q: queue.Queue, result_q: queue.Queue,
                kernel: np.ndarray, stop_event: threading.Event) -> None:
    """Поток обнаружения ворот по цвету."""
    while not stop_event.is_set():
        try:
            warped_half = input_q.get(timeout=0.1)
        except queue.Empty:
            continue
        goals = detect_goals_sync(warped_half, kernel)
        _qput(result_q, goals)



"\\\\ Главный цикл приложения \\\\"

def main() -> None:
    """Главный цикл: калибровка → детектирование → рендеринг → рассылка."""
    # О, main! Сердце системы, где бьётся Машинный Дух.
    # setNumThreads — ограничение потоков OpenCV, дабы не перегружать процессор.
    # litany_of_activation — ритуал пробуждения.
    # Вывод информации — как провозглашение статуса.
    # stop_event — сигнал остановки, как приказ к отступлению.
    # Запуск потоков — UDP и HTTP серверы, как стражи коммуникации.
    # Камера — открытие ока видения, настройка параметров.
    # undistort_map — карта коррекции дисторсии, если калибровка присутствует.
    # Детекторы — инструменты распознавания маркеров и роботов.
    # kernel — морфологический элемент, как инструмент обработки.
    # sock — UDP сокет для рассылки.
    cv2.setNumThreads(2)
    litany_of_activation()

    print("\n" + "=" * 60)
    print("Mechanicus v3 - Полная система позиционирования")
    print("=" * 60)
    print(f"\nIP Raspberry Pi : {_LOCAL_IP}")
    print(f"Broadcast       : {_BROADCAST_ADDR}")
    print(f"UDP команды     : порт {UDP_PORT}")
    print(f"UDP данные      : порт {BROADCAST_PORT}")
    print(f"Веб-интерфейс   : http://{_LOCAL_IP}:{HTTP_PORT}/")
    print("\n" + "=" * 60 + "\n")

    stop_event = threading.Event()

    # Запуск потоков для UDP и HTTP серверов.
    threading.Thread(target=udp_server, args=(stop_event,),
                     daemon=True, name='udp').start()
    http_server = _start_http_server()
    print("[HTTP] Открой в браузере:  http://" + _LOCAL_IP + ":" + str(HTTP_PORT) + "/")

    # Камера.
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть камеру. Машинный дух не откликнулся.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"[Камера] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}  "
          f"FPS: {cap.get(cv2.CAP_PROP_FPS):.0f}")

    # Параметры дисторсии.
    undistort_map = None
    cam_cfg       = config.get("camera", {})
    if "camera_matrix" in cam_cfg and "dist_coeffs" in cam_cfg:
        camera_matrix = np.array(cam_cfg["camera_matrix"], dtype=np.float64)
        dist_coeffs   = np.array(cam_cfg["dist_coeffs"],   dtype=np.float64)
        ret_tmp, frame_tmp = cap.read()
        if ret_tmp:
            undistort_map = build_undistort_map(frame_tmp.shape, camera_matrix, dist_coeffs)

    detector_calib = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_5X5_100))
    detector_robot = make_robot_detector()
    kernel         = np.ones((3, 3), np.uint8)
    sock           = make_udp_socket()

    # Очереди (ёмкость 1 = всегда только последний кадр/результат).
    # О, очереди! Конвейеры данных, кои передают кадры и результаты между потоками.
    # capture_q — сырые кадры от камеры.
    # robot_in_q, ball_in_q, goal_in_q — входы для детектирования.
    # out_q — выходы с результатами.
    # trans_center_ref — центр трансформации.
    capture_q   = queue.Queue(maxsize=1)
    robot_in_q  = queue.Queue(maxsize=1)
    ball_in_q   = queue.Queue(maxsize=1)
    goal_in_q   = queue.Queue(maxsize=1)
    robot_out_q = queue.Queue(maxsize=1)
    ball_out_q  = queue.Queue(maxsize=1)
    goal_out_q  = queue.Queue(maxsize=1)
    trans_center_ref: list = [[0.0, 0.0]]

    # Запускаем фоновые потоки захвата и детектирования.
    # О, потоки! Фоновые работники, кои выполняют задачи параллельно.
    # capture_worker — захват кадров.
    # robot_worker — детектирование роботов.
    # ball_worker — поиск мяча.
    # goal_worker — обнаружение ворот.
    threading.Thread(target=capture_worker,
                     args=(capture_q, cap, stop_event),
                     daemon=True, name="capture").start()
    threading.Thread(target=robot_worker,
                     args=(robot_in_q, robot_out_q, detector_robot, stop_event),
                     daemon=True, name="robot").start()
    threading.Thread(target=ball_worker,
                     args=(ball_in_q, ball_out_q, kernel,
                           cam_cfg.get("H", 1.0), cam_cfg.get("h", 0.0),
                           trans_center_ref, stop_event),
                     daemon=True, name="ball").start()
    threading.Thread(target=goal_worker,
                     args=(goal_in_q, goal_out_q, kernel, stop_event),
                     daemon=True, name="goal").start()

    # Локальные переменные состояния main().
    # О, переменные состояния! Хранители текущего статуса битвы.
    # state — текущее состояние игры.
    # perspective_matrix — матрица трансформации поля.
    # field_corners — углы поля.
    # latest_robots, ball — последние детектированные объекты.
    # ball_history — история позиций мяча.
    # goal_rect — прямоугольники ворот.
    # counters — счётчики голов и cooldown.
    # timers — для FPS, отправки, discovery.
    # game_time — время игры.
    state: GameState              = GameState.IDLE
    perspective_matrix            = None
    perspective_matrix_warp       = None
    field_corners                 = None
    latest_robots: list           = []
    latest_robot_corners: list    = []
    latest_ball: Optional[dict]   = None
    ball_history: list            = []
    left_goal_rect                = (-1, -1, 0, 0)
    right_goal_rect               = (-1, -1, 0, 0)
    left_goal_counter             = 0
    right_goal_counter            = 0
    total_left_goals              = 0
    total_right_goals             = 0
    last_goal_time                = 0.0
    last_send_time                = 0.0
    last_discovery_time           = 0.0
    frame_counter                 = 0
    fps_count                     = 0
    fps_display                   = 0.0
    fps_timer                     = time.time()
    game_start_time: float        = 0.0
    game_time_paused_accum: float = 0.0


    def _set_state(new_state: GameState) -> None:
        """Сменить состояние одновременно в локальной переменной и SharedState."""
        # О, _set_state! Синхронизация состояния между локальным и общим.
        # nonlocal — доступ к внешней переменной.
        # set_game_state — обновление SharedState.
        nonlocal state
        state = new_state
        shared.set_game_state(new_state)


    def _reset_goals() -> None:
        # О, _reset_goals! Сброс счётчиков голов и времени.
        # nonlocal — доступ к переменным main.
        # reset_goals, reset_game_time — очистка SharedState.
        nonlocal total_left_goals, total_right_goals
        nonlocal left_goal_counter, right_goal_counter, last_goal_time
        total_left_goals = total_right_goals = 0
        left_goal_counter = right_goal_counter = 0
        last_goal_time = 0.0
        shared.reset_goals()
        shared.reset_game_time()


    def _process_commands() -> None:
        """О, священный обработчик команд из _cmd_q!

        Сюда стекаются приказы из обоих источников: UDP от ESP32-пультов, как от верных сервиторов,
        и HTTP от веб-кнопок, как от алтаря рун силы. Приоритет равен, как братья по стали,
        обрабатываются в порядке FIFO. Это единственное место, где изменяется состояние игры,
        как ритуал трансформации Машинного Духа.
        """
        # О, _process_commands! Священный обработчик команд из единой очереди _cmd_q.
        # В цикле while not _cmd_q.empty(): обрабатываем все доступные команды без блокировки.
        # cmd = _cmd_q.get_nowait() — извлекаем приказ без ожидания.
        # Если cmd == 'quit': устанавливаем stop_event, завершая систему.
        # Если cmd == 'calibrate': переходим в состояние калибровки, если не в игре.
        # Если cmd == 'start': начинаем игру из состояния READY.
        # Если cmd == 'pause': приостанавливаем игру из состояния GAME.
        # Если cmd == 'resume': возобновляем игру из состояния PAUSED.
        # Если cmd == 'stop': останавливаем игру, сбрасываем счёт, возвращаемся в READY.
        nonlocal state, perspective_matrix, field_corners
        nonlocal game_start_time, game_time_paused_accum

        while not _cmd_q.empty():
            try:
                cmd = _cmd_q.get_nowait()
            except Exception:
                break

            print(f"[CMD] <- {cmd!r}  (state={state.value})")

            if cmd == 'quit':
                stop_event.set()

            elif cmd == 'calibrate':
                if state not in (GameState.GAME, GameState.PAUSED):
                    perspective_matrix = None
                    field_corners      = None
                    _set_state(GameState.CALIBRATING)
                    print("[CMD] -> CALIBRATING")
                else:
                    print("[CMD] X calibrate недоступна во время игры")

            elif cmd == 'start':
                if state == GameState.READY:
                    game_start_time        = time.time()
                    game_time_paused_accum = 0.0
                    _set_state(GameState.GAME)
                    print("[CMD] -> GAME")
                else:
                    print(f"[CMD] X start недоступна в состоянии {state.value}")

            elif cmd == 'pause':
                if state == GameState.GAME:
                    game_time_paused_accum = shared.get_snapshot()["game_time"]
                    _set_state(GameState.PAUSED)
                    print("[CMD] -> PAUSED")
                else:
                    print(f"[CMD] X pause недоступна в состоянии {state.value}")

            elif cmd == 'resume':
                if state == GameState.PAUSED:
                    game_start_time = time.time() - game_time_paused_accum
                    _set_state(GameState.GAME)
                    print("[CMD] -> GAME (resumed)")
                else:
                    print(f"[CMD] X resume недоступна в состоянии {state.value}")

            elif cmd == 'stop':
                if state in (GameState.GAME, GameState.PAUSED):
                    _reset_goals()
                    _set_state(GameState.READY)
                    print("[CMD] -> READY (счёт сброшен)")
                else:
                    print(f"[CMD] X stop недоступна в состоянии {state.value}")


    print("\nСистема готова к работе!\n")

    try:
        while not stop_event.is_set():
            loop_start = time.time()

            # 1) Обработать команды из единой очереди (веб + ESP32).
            _process_commands()
            if stop_event.is_set():
                break

            # 2) Считать последний доступный кадр с камеры.
            raw_frame = _qget_latest(capture_q)
            if raw_frame is None:
                time.sleep(0.001)
                continue

            frame_counter += 1
            now = time.time()

            # 3) Discovery-ping и очистка устаревших ESP32.
            if now - last_discovery_time > DISCOVERY_INTERVAL:
                send_discovery_ping(sock)   # переиспользуем сокет — без создания нового
                cleanup_esp32_devices()
                last_discovery_time = now

            if state == GameState.IDLE:
                _push_frame('raw', raw_frame, PREVIEW_RAW_SIZE)
                time.sleep(0.02)
                continue

            # Вычисляем флаги нужности ДО remap — если ничего не нужно, пропускаем
            # дорогой cv2.remap (640×480, ~2мс) целиком.
            need_robot   = (frame_counter % ARUCO_EVERY_N_FRAMES  == 0)
            need_ball    = (frame_counter % BALL_EVERY_N_FRAMES    == 0)
            need_goal    = (frame_counter % GOAL_DETECT_EVERY_N    == 0)
            need_preview = (frame_counter % PREVIEW_EVERY_N        == 0)
            need_warp    = need_robot or need_ball or need_goal or need_preview
            need_frame   = need_warp or (state == GameState.CALIBRATING)

            # 4) Коррекция дисторсии — только когда кадр реально нужен.
            if need_frame:
                undistorted = (
                    cv2.remap(raw_frame, undistort_map[0], undistort_map[1], cv2.INTER_LINEAR)
                    if undistort_map is not None else raw_frame
                )
            else:
                continue   # кадр не нужен ни одному потоку — пропускаем весь цикл

            # 5) Калибровка: ищем маркеры и строим матрицу перспективы.
            if state == GameState.CALIBRATING:
                _push_frame('raw', undistorted, PREVIEW_RAW_SIZE)
                try:
                    perspective_matrix, field_corners, cal_corners, cal_ids = \
                        compute_perspective(undistorted, detector_calib, TARGET_POINTS, END_SIZE)
                    center = old_to_new_center(perspective_matrix, undistorted.shape[:2])
                    trans_center_ref[0] = [center[1], center[0]]

                    _T_swap = np.array([[0,1,0],[1,0,0],[0,0,1]], dtype=np.float64)
                    perspective_matrix_warp = _T_swap @ perspective_matrix

                    # Из всех найденных маркеров оставляем только полевые (0,3,4,5).
                    _CALIB_FIELD_IDS = {0, 3, 4, 5}
                    _new_calib: list = []
                    for idx, mid in enumerate(cal_ids.flatten()):
                        if int(mid) not in _CALIB_FIELD_IDS:
                            continue
                        pts   = cal_corners[idx][0].astype(np.float32).reshape(-1, 1, 2)
                        pts_w = cv2.perspectiveTransform(pts, perspective_matrix).reshape(-1, 2)
                        pts_t = pts_w[:, [1, 0]]  # swap x <-> y
                        _new_calib.append(pts_t)

                    with _calib_corners_lock:
                        _calib_corners_ref.clear()
                        _calib_corners_ref.extend(_new_calib)

                    calib_vis = build_calibration_vis(undistorted, cal_corners, cal_ids, field_corners)
                    _push_frame('calib', calib_vis)
                    _set_state(GameState.READY)
                    print(f"[Калибровка] Успешна! center=[{trans_center_ref[0][0]:.1f}, "
                          f"{trans_center_ref[0][1]:.1f}] -> READY")
                except Exception as e:
                    print(f"[Калибровка] {e}")
                continue

            if perspective_matrix_warp is None:
                continue

            # 6) Перспективное преобразование — «выпрямляем» поле.
            # Пропускаем warp если на этом кадре ни один поток не будет
            # получать данные И превью не нужно — экономим ~4 мс/кадр.
            if need_warp:
                warped = cv2.warpPerspective(
                    undistorted, perspective_matrix_warp,
                    (END_SIZE[1], END_SIZE[0]),
                    flags=cv2.INTER_LINEAR,
                )
            else:
                warped = None   # кадр не нужен никому

            # 7) Раздаём кадры в фоновые потоки (не каждый кадр — экономия CPU).
            if need_robot and warped is not None:
                _qput(robot_in_q, warped)
            if need_ball and warped is not None:
                _qput(ball_in_q, (warped, now))   # передаём timestamp кадра, а не детекции
            if need_goal and warped is not None:
                _qput(goal_in_q, cv2.resize(warped, None,
                                             fx=GOAL_HALF_SCALE, fy=GOAL_HALF_SCALE,
                                             interpolation=cv2.INTER_AREA))

            # 8) Забираем последние результаты из фоновых потоков.
            new_r = _qget_latest(robot_out_q)
            new_b = _qget_latest(ball_out_q)
            new_g = _qget_latest(goal_out_q)
            if new_r is not None:
                latest_robots, latest_robot_corners = new_r
            if new_b is not None:
                latest_ball = new_b
                ball_history.append((new_b["x"], new_b["y"], new_b["timestamp"]))
                if len(ball_history) > 3:
                    ball_history.pop(0)
            if new_g is not None:
                left_goal_rect, right_goal_rect = new_g

            # 9) Обновляем таймер игры в SharedState не каждый кадр, а раз в SEND_INTERVAL.
            # Lock-захват на 30 fps создаёт заметный overhead — снижаем до ~10 раз/сек.
            if now - last_send_time >= SEND_INTERVAL:
                if state == GameState.GAME:
                    shared.set_game_time(now - game_start_time)
                elif state == GameState.PAUSED:
                    shared.set_game_time(game_time_paused_accum)
                else:
                    shared.set_game_time(0.0)

            # 10) Один snapshot на весь кадр — не вызываем get_snapshot()/get_esp32_ips()
            # по несколько раз. Один lock-захват вместо 3–4.
            frame_snap     = shared.get_snapshot()
            frame_esp32_ips = get_esp32_ips()

            # 10) Экстраполяция позиции мяча (функция определена на уровне модуля).
            ball_display = _extrapolate_ball(latest_ball, ball_history, now)
            ball_for_udp = ball_display

            # 11) Проверка голов (засчитываем только если мяч стабильно в воротах).
            if (state == GameState.GAME
                    and latest_ball
                    and (now - last_goal_time > GOAL_COOLDOWN)):
                bx = int(latest_ball["x"] / COORD_SCALE)
                by = int(latest_ball["y"] / COORD_SCALE)

                if left_goal_rect[2] > 0:
                    lx, ly, lw, lh = left_goal_rect
                    if lx < bx < lx + lw and ly < by < ly + lh:
                        left_goal_counter += 1
                        if left_goal_counter >= GOAL_CONFIRM_FRAMES:
                            total_left_goals += 1
                            shared.add_left_goal()
                            last_goal_time    = now
                            left_goal_counter = 0
                            print(f"[ГОЛ] Левые!  {total_left_goals}:{total_right_goals}")
                    else:
                        left_goal_counter = 0

                if right_goal_rect[2] > 0:
                    rx, ry, rw, rh = right_goal_rect
                    if rx < bx < rx + rw and ry < by < ry + rh:
                        right_goal_counter += 1
                        if right_goal_counter >= GOAL_CONFIRM_FRAMES:
                            total_right_goals += 1
                            shared.add_right_goal()
                            last_goal_time     = now
                            right_goal_counter = 0
                            print(f"[ГОЛ] Правые! {total_left_goals}:{total_right_goals}")
                    else:
                        right_goal_counter = 0

            # 12) Отправка данных по UDP. Передаём уже готовый snapshot — без лишних lock-захватов.
            if now - last_send_time >= SEND_INTERVAL:
                send_json_data(sock, latest_robots, ball_for_udp,
                               frame_snap, frame_esp32_ips)
                last_send_time = now

            # 13) Рендеринг превью для браузера.
            if need_preview and warped is not None:
                display = warped.copy()

                # Ворота
                if left_goal_rect[2] > 0:
                    lx, ly, lw, lh = left_goal_rect
                    cv2.rectangle(display, (lx, ly), (lx+lw, ly+lh), (255, 100, 0), 2)
                    cv2.putText(display, "GOAL BLU", (lx, ly - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 0), 1)
                if right_goal_rect[2] > 0:
                    rx, ry, rw, rh = right_goal_rect
                    cv2.rectangle(display, (rx, ry), (rx+rw, ry+rh), (0, 0, 255), 2)
                    cv2.putText(display, "GOAL R", (rx, ry - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

                # Роботы
                for r, corners in zip(latest_robots, latest_robot_corners):
                    cx_ = int(r["x"] / COORD_SCALE)
                    cy_ = int(r["y"] / COORD_SCALE)
                    pts = corners.astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(display, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
                    cv2.circle(display, (cx_, cy_), 4, (0, 255, 0), -1)
                    label = f"#{r['id']} {round(math.degrees(r['theta']))}d"
                    cv2.putText(display, label, (cx_ + 8, cy_ - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    arr_len = 22
                    ex_ = int(cx_ + arr_len * math.cos(r["theta"]))
                    ey_ = int(cy_ + arr_len * math.sin(r["theta"]))
                    cv2.arrowedLine(display, (cx_, cy_), (ex_, ey_),
                                    (0, 200, 255), 2, tipLength=0.35)

                # Мяч (экстраполированная и реальная позиции)
                ball_r = max(6, int(_BALL_RADIUS_PX))
                if ball_display:
                    bx_ = int(ball_display["x"] / COORD_SCALE)
                    by_ = int(ball_display["y"] / COORD_SCALE)
                    cv2.circle(display, (bx_, by_), ball_r, (0, 255, 255), 2)
                    cv2.circle(display, (bx_, by_), 3,      (0, 255, 255), -1)
                    d = ball_r + 4
                    cv2.line(display, (bx_-d, by_), (bx_+d, by_), (0, 255, 255), 1)
                    cv2.line(display, (bx_, by_-d), (bx_, by_+d), (0, 255, 255), 1)
                    cv2.putText(display, "BALL", (bx_ + ball_r + 3, by_ + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                    if latest_ball and ball_display is not latest_ball:
                        rx_ = int(latest_ball["x"] / COORD_SCALE)
                        ry_ = int(latest_ball["y"] / COORD_SCALE)
                        cv2.circle(display, (rx_, ry_), 3, (0, 180, 180), -1)
                else:
                    cv2.putText(display, "NO BALL", (8, display.shape[0] - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

                # Счёт и FPS — используем frame_snap, взятый в начале кадра
                cv2.putText(display, f"{frame_snap['left_goals']} : {frame_snap['right_goals']}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.putText(display,
                            f"FPS:{fps_display:.0f}  R:{len(latest_robots)}  ESP32:{len(frame_esp32_ips)}",
                            (display.shape[1] - 180, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Строка состояния внизу кадра (как в оригинале).
                state_color = {GameState.READY:  (0, 180, 180),
                               GameState.GAME:   (0, 200,   0),
                               GameState.PAUSED: (0,  80, 200)}.get(state, (80, 80, 80))
                state_hint  = {GameState.READY:  "READY  | press Start",
                               GameState.GAME:   "GAME   | Pause / Stop",
                               GameState.PAUSED: "PAUSED | Resume / Stop"}.get(state, state.value.upper())
                h_d = display.shape[0]
                cv2.rectangle(display, (0, h_d - 22), (display.shape[1], h_d), state_color, -1)
                cv2.putText(display, state_hint, (6, h_d - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)

                _push_frame('cogitator', display, PREVIEW_COGIT_SIZE)
                _push_frame('raw',       undistorted, PREVIEW_RAW_SIZE)

            # 14) Подсчёт и периодический вывод FPS.
            fps_count += 1
            if now - fps_timer >= FPS_PRINT_INTERVAL:
                fps_display = fps_count / (now - fps_timer)
                print(f"[Mechanicus] FPS:{fps_display:.1f}  "
                      f"State:{state.value:10s}  "
                      f"L={frame_snap['left_goals']}  R={frame_snap['right_goals']}  "
                      f"ESP32:{len(frame_esp32_ips)}  "
                      f"Время:{int(frame_snap['game_time']//60):02d}:{int(frame_snap['game_time']%60):02d}")
                fps_count = 0
                fps_timer = now

            # 15) Синхронизация частоты цикла.
            elapsed   = time.time() - loop_start
            sleep_for = LOOP_INTERVAL - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    except KeyboardInterrupt:
        print("\nЗавершение работы...")

    stop_event.set()
    cap.release()
    sock.close()
    http_server.shutdown()
    print("[Mechanicus] Завершение. Омниссия доволен.")



"\\\\ Точка входа \\\\"

if __name__ == "__main__":
    # О, точка входа! Когда скрипт запускается напрямую, как священный ритуал.
    # main() — вызов главного цикла, где оживает Машинный Дух.
    main()