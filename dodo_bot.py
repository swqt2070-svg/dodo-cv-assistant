# -*- coding: utf-8 -*-
"""OpenCV-помощник для игры Dodo.

Скрипт захватывает выбранное окно, выделяет игровую область, отслеживает
движущийся объект и заранее планирует нажатие в момент пересечения цели.

Основная идея оставлена простой: вся настройка находится в верхней части
файла, а ниже идут блоки захвата экрана, поиска объектов, трекинга и клика.
"""

import time
import statistics
import cv2
import numpy as np
import mss
import pyautogui
import pygetwindow as gw


# ==========================
# НАСТРОЙКИ
# ==========================

# Если выключить, скрипт будет только показывать расчеты и debug-окна.
AUTO_CLICK = True

# Тайминг.
# Если поздно — увеличь.
# Если рано — уменьши.
REACTION_OFFSET_SEC = 0.045

# Базовый короткий прогноз
MIN_SCHEDULE_TIME = 0.09
MAX_SCHEDULE_TIME_BASE = 0.36

# Чем выше/уже башня, тем короче прогноз
MAX_SCHEDULE_TIME_HIGH = 0.30
MAX_SCHEDULE_TIME_VERY_HIGH = 0.24

RESCHEDULE_THRESHOLD_SEC = 0.050

CLICK_COOLDOWN = 0.30
AFTER_CLICK_IGNORE_SEC = 0.30

USE_KEY_PRESS = True
KEY_TO_PRESS = "space"

IGNORE_TOP_RATIO = 0.18
BUTTON_ZONE_RATIO = 0.78

BACKGROUND_DIFF_THRESHOLD = 48

MIN_AREA = 100
MIN_MOVING_AREA = 850
MAX_AREA_RATIO = 0.30

MOVING_SEARCH_ABOVE_TARGET = 430
MOVING_SEARCH_BELOW_TARGET = 150

MIN_VALID_SPEED = 220
MAX_VALID_SPEED = 520

MOTION_HISTORY_SIZE = 8
MOTION_HISTORY_MIN_POINTS = 5

MAX_STILL_FRAMES = 5
MAX_TRACK_JUMP_X = 220
MAX_TRACK_JUMP_Y = 220

TOP_LAYER_BAND_H = 58
TOP_LAYER_MIN_PIXELS = 8

TARGET_SMOOTH_ALPHA = 0.40

# v22: защита цели/башни
MAX_TARGET_STEP_X = 45
MAX_TARGET_STEP_Y = 35

# Если новая башня внезапно меньше этой доли от прошлой хорошей — не верим ей
TOWER_AREA_DROP_RATIO = 0.35

# Сколько можно жить на последней хорошей башне/цели, если текущая потерялась
LAST_GOOD_TOWER_TTL = 0.80

# Башня считается достаточно хорошей для запоминания
MIN_GOOD_TOWER_AREA = 7000

SHOW_DEBUG = True
DEBUG_PRINT = False


# ==========================
# СОСТОЯНИЕ
# ==========================

last_moving_x = None
last_moving_y = None
last_seen_time = None

last_speed_x = 0.0
last_direction = None
still_frames = 0
motion_history = []

stable_target_x = None
stable_target_y = None

last_good_tower = None
last_good_tower_area = None
last_good_target_x = None
last_good_target_y = None
last_good_top_layer_box = None
last_good_time = 0

scheduled_click_time = None
scheduled_info = None

last_click_time = 0
ignore_until = 0

frame_id = 0


# ==========================
# ОКНО / ROI
# ==========================

def choose_window():
    """Показывает список подходящих окон и возвращает выбранное пользователем."""
    windows = []

    for w in gw.getAllWindows():
        title = w.title.strip()

        if not title:
            continue

        if w.width < 300 or w.height < 300:
            continue

        windows.append(w)

    if not windows:
        raise RuntimeError("Не найдено подходящих окон.")

    print("\nНайденные окна:\n")

    for i, w in enumerate(windows):
        print(
            f"{i}: {w.title} | "
            f"x={w.left}, y={w.top}, w={w.width}, h={w.height}"
        )

    while True:
        choice = input("\nВведи номер окна с игрой/браузером: ").strip()

        if choice.isdigit():
            idx = int(choice)

            if 0 <= idx < len(windows):
                selected = windows[idx]
                break

        print("Неверный номер окна.")

    try:
        selected.activate()
        time.sleep(0.5)
    except Exception:
        pass

    print("\nВыбрано окно:")
    print(selected.title)

    return selected


def grab_window(sct, window):
    """Делает снимок выбранного окна и возвращает кадр BGR для OpenCV."""
    region = {
        "left": int(window.left),
        "top": int(window.top),
        "width": int(window.width),
        "height": int(window.height)
    }

    img = np.array(sct.grab(region))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    return frame


def select_game_roi(frame):
    """Позволяет вручную выбрать область игры внутри окна."""
    print("\nВыдели мышкой ТОЛЬКО фиолетовую область игры.")
    print("Без карты, без панели браузера, без чёрных областей.")
    print("После выделения нажми Enter или Space.\n")

    roi = cv2.selectROI(
        "Выдели область игры",
        frame,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyWindow("Выдели область игры")

    x, y, w, h = roi

    if w < 150 or h < 150:
        raise RuntimeError("Выделенная область слишком маленькая.")

    result = {
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h)
    }

    print("ROI игры:", result)

    return result


def crop_roi(frame, roi):
    """Обрезает полный кадр окна до заранее выбранной игровой области."""
    return frame[
        roi["y"]:roi["y"] + roi["h"],
        roi["x"]:roi["x"] + roi["w"]
    ]


# ==========================
# МАСКА / ОБЪЕКТЫ
# ==========================

def make_object_mask(frame):
    """Строит маску объектов, отличающихся от фонового цвета игрового поля."""
    h, w = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    sample_points = [
        (int(w * 0.50), int(h * 0.28)),
        (int(w * 0.20), int(h * 0.35)),
        (int(w * 0.80), int(h * 0.35)),
        (int(w * 0.18), int(h * 0.52)),
        (int(w * 0.82), int(h * 0.52)),
    ]

    samples = []

    for cx, cy in sample_points:
        x1 = max(0, cx - 18)
        x2 = min(w, cx + 18)
        y1 = max(0, cy - 18)
        y2 = min(h, cy + 18)

        patch = hsv[y1:y2, x1:x2]

        if patch.size > 0:
            samples.append(patch.reshape(-1, 3))

    if not samples:
        return np.zeros((h, w), dtype=np.uint8)

    bg_pixels = np.vstack(samples)
    bg_hsv = np.median(bg_pixels, axis=0)

    bg_h = int(bg_hsv[0])
    bg_s = int(bg_hsv[1])
    bg_v = int(bg_hsv[2])

    H = hsv[:, :, 0].astype(np.int16)
    S = hsv[:, :, 1].astype(np.int16)
    V = hsv[:, :, 2].astype(np.int16)

    hue_diff = np.abs(H - bg_h)
    hue_diff = np.minimum(hue_diff, 180 - hue_diff)

    sat_diff = np.abs(S - bg_s)
    val_diff = np.abs(V - bg_v)

    mask = (
        ((hue_diff > 8) & (S > 35)) |
        (sat_diff > BACKGROUND_DIFF_THRESHOLD) |
        (val_diff > BACKGROUND_DIFF_THRESHOLD + 8)
    ).astype(np.uint8) * 255

    mask[:int(h * IGNORE_TOP_RATIO), :] = 0

    mask[:, :5] = 0
    mask[:, w - 5:] = 0

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def is_button_like(obj, frame):
    """Отсекает нижние UI-элементы, похожие на кнопку, а не на игровой объект."""
    h, w = frame.shape[:2]

    bw = obj["w"]
    bh = obj["h"]
    cy = obj["cy"]

    if cy > h * 0.76 and bw > w * 0.20 and bh > h * 0.035:
        return True

    if cy > h * 0.82 and obj["area"] < 10000:
        return True

    return False


def find_objects(frame, mask):
    """Находит контуры на маске и превращает их в словари игровых объектов."""
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = frame.shape[:2]
    max_area = h * w * MAX_AREA_RATIO

    objects = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area < MIN_AREA:
            continue

        if area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        if bw < 14 or bh < 8:
            continue

        if bw > w * 0.74:
            continue

        if bh > h * 0.74:
            continue

        obj = {
            "x": int(x),
            "y": int(y),
            "w": int(bw),
            "h": int(bh),
            "cx": int(x + bw // 2),
            "cy": int(y + bh // 2),
            "area": float(area),
            "contour": cnt
        }

        if is_button_like(obj, frame):
            continue

        objects.append(obj)

    return objects


# ==========================
# БАШНЯ / TARGET
# ==========================

def choose_tower(objects, frame):
    """Выбирает наиболее вероятную башню/основание среди найденных объектов."""
    if not objects:
        return None

    h, w = frame.shape[:2]

    candidates = []

    for obj in objects:
        if obj["cy"] < h * 0.36:
            continue

        if obj["cy"] > h * 0.84:
            continue

        if obj["area"] < 1200:
            continue

        if is_button_like(obj, frame):
            continue

        center_penalty = abs(obj["cx"] - w // 2) * 0.8
        score = obj["area"] - center_penalty + obj["h"] * 15

        candidates.append((score, obj))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)

    return candidates[0][1]


def tower_passes_stability_filter(tower):
    """Проверяет, похожа ли текущая башня на устойчивое детектирование."""
    global last_good_tower_area

    if tower is None:
        return False

    area = float(tower["area"])

    if area < MIN_GOOD_TOWER_AREA:
        return False

    if last_good_tower_area is not None:
        min_allowed = last_good_tower_area * TOWER_AREA_DROP_RATIO

        if area < min_allowed:
            return False

    return True


def estimate_target_from_top_layer(frame, mask, tower):
    """Оценивает точку попадания по верхнему видимому слою башни."""
    if tower is None:
        return None, None, None

    frame_h, frame_w = frame.shape[:2]

    tx = tower["x"]
    ty = tower["y"]
    tw = tower["w"]
    th = tower["h"]

    x1 = max(0, tx)
    y1 = max(0, ty)
    x2 = min(frame_w, tx + tw)
    y2 = min(frame_h, ty + th)

    tower_mask = mask[y1:y2, x1:x2]

    if tower_mask.size == 0:
        return tower["cx"], tower["y"], None

    row_counts = np.sum(tower_mask > 0, axis=1)
    candidate_rows = np.where(row_counts >= TOP_LAYER_MIN_PIXELS)[0]

    if len(candidate_rows) == 0:
        return tower["cx"], tower["y"], None

    top_row = int(candidate_rows[0])

    band_y1 = top_row
    band_y2 = min(tower_mask.shape[0], top_row + TOP_LAYER_BAND_H)

    band = tower_mask[band_y1:band_y2, :]

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        band.astype(np.uint8),
        connectivity=8
    )

    components = []

    for label in range(1, num_labels):
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])

        if area < 15:
            continue

        if bw < 8 or bh < 4:
            continue

        components.append({
            "x": bx,
            "y": by,
            "w": bw,
            "h": bh,
            "area": area,
            "cx": int(centroids[label][0]),
            "cy": int(centroids[label][1]),
        })

    if not components:
        ys, xs = np.where(band > 0)

        if len(xs) < 10:
            return tower["cx"], tower["y"], None

        target_x = x1 + int(np.mean(xs))
        target_y = y1 + band_y1 + int(np.mean(ys))

        return target_x, target_y, None

    components.sort(key=lambda c: c["area"], reverse=True)
    comp = components[0]

    target_x = x1 + comp["x"] + comp["w"] // 2
    target_y = y1 + band_y1 + comp["y"] + comp["h"] // 2

    top_layer_box = {
        "x": x1 + comp["x"],
        "y": y1 + band_y1 + comp["y"],
        "w": comp["w"],
        "h": comp["h"],
        "cx": target_x,
        "cy": target_y,
        "area": comp["area"]
    }

    return target_x, target_y, top_layer_box


def clamp_target_step(raw_x, raw_y):
    """Ограничивает резкий скачок цели между соседними кадрами."""
    global stable_target_x, stable_target_y

    if stable_target_x is None or stable_target_y is None:
        return raw_x, raw_y

    dx = raw_x - stable_target_x
    dy = raw_y - stable_target_y

    if abs(dx) > MAX_TARGET_STEP_X:
        raw_x = stable_target_x + MAX_TARGET_STEP_X * (1 if dx > 0 else -1)

    if abs(dy) > MAX_TARGET_STEP_Y:
        raw_y = stable_target_y + MAX_TARGET_STEP_Y * (1 if dy > 0 else -1)

    return raw_x, raw_y


def update_stable_target(raw_x, raw_y):
    """Сглаживает координаты цели, чтобы таймер не дергался от шума детектора."""
    global stable_target_x, stable_target_y

    if raw_x is None or raw_y is None:
        return stable_target_x, stable_target_y

    raw_x, raw_y = clamp_target_step(int(raw_x), int(raw_y))

    if stable_target_x is None or stable_target_y is None:
        stable_target_x = int(raw_x)
        stable_target_y = int(raw_y)
    else:
        stable_target_x = int(stable_target_x * (1 - TARGET_SMOOTH_ALPHA) + raw_x * TARGET_SMOOTH_ALPHA)
        stable_target_y = int(stable_target_y * (1 - TARGET_SMOOTH_ALPHA) + raw_y * TARGET_SMOOTH_ALPHA)

    return stable_target_x, stable_target_y


def update_last_good_tower(tower, target_x, target_y, top_layer_box):
    """Запоминает последнюю надежную башню на случай краткой потери детекции."""
    global last_good_tower, last_good_tower_area
    global last_good_target_x, last_good_target_y
    global last_good_top_layer_box, last_good_time

    if tower is None or target_x is None or target_y is None:
        return

    last_good_tower = dict(tower)
    last_good_tower_area = float(tower["area"])
    last_good_target_x = int(target_x)
    last_good_target_y = int(target_y)
    last_good_top_layer_box = dict(top_layer_box) if top_layer_box is not None else None
    last_good_time = time.time()


def get_effective_tower_and_target(live_tower, live_target_x, live_target_y, live_top_layer_box):
    """Возвращает текущую башню или короткое время держит последнюю надежную."""
    now = time.time()

    if live_tower is not None and tower_passes_stability_filter(live_tower):
        update_last_good_tower(live_tower, live_target_x, live_target_y, live_top_layer_box)
        return live_tower, live_target_x, live_target_y, live_top_layer_box, "live_tower"

    if last_good_tower is not None and now - last_good_time <= LAST_GOOD_TOWER_TTL:
        return (
            last_good_tower,
            last_good_target_x,
            last_good_target_y,
            last_good_top_layer_box,
            "last_good_tower"
        )

    return None, None, None, None, "no_valid_tower"


# ==========================
# MOVING
# ==========================

def is_bad_moving_candidate(obj, target_x, target_y, frame):
    """Отбрасывает объекты, которые слишком похожи на башню, кнопку или шум."""
    h, w = frame.shape[:2]

    if target_x is None or target_y is None:
        return True

    top_limit = max(int(h * 0.24), int(target_y - MOVING_SEARCH_ABOVE_TARGET))

    if obj["cy"] < top_limit:
        return True

    bottom_limit = min(int(h * BUTTON_ZONE_RATIO), int(target_y + MOVING_SEARCH_BELOW_TARGET))

    if obj["cy"] > bottom_limit:
        return True

    if obj["area"] < MIN_MOVING_AREA:
        return True

    dx_target = abs(obj["cx"] - target_x)
    dy_target = abs(obj["cy"] - target_y)

    if dx_target < 35 and dy_target < 65:
        return True

    if obj["area"] > 28000 and dy_target < 180:
        return True

    if obj["cy"] > h * 0.74 and obj["area"] < 9000:
        return True

    return False


def choose_moving_box(objects, tower, target_x, target_y, frame):
    """Выбирает движущийся объект, который нужно привести к целевой линии."""
    if target_x is None or target_y is None:
        return None

    candidates = []

    for obj in objects:
        # Не используем identity-сравнение, потому effective tower может быть копией.
        if tower is not None:
            same_tower_like = (
                abs(obj["cx"] - tower["cx"]) < 8 and
                abs(obj["cy"] - tower["cy"]) < 8 and
                abs(obj["area"] - tower["area"]) < 100
            )

            if same_tower_like:
                continue

        if is_button_like(obj, frame):
            continue

        if is_bad_moving_candidate(obj, target_x, target_y, frame):
            continue

        if last_moving_x is not None and last_moving_y is not None:
            dx_prev = obj["cx"] - last_moving_x
            dy_prev = obj["cy"] - last_moving_y

            jump_penalty = 0

            if abs(dx_prev) > MAX_TRACK_JUMP_X or abs(dy_prev) > MAX_TRACK_JUMP_Y:
                jump_penalty = 60000

            score = -(dx_prev * dx_prev + dy_prev * dy_prev * 2 + jump_penalty) + obj["area"] * 0.03
        else:
            score = abs(obj["cx"] - target_x) + obj["area"] * 0.003

        candidates.append((score, obj))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)

    return candidates[0][1]


# ==========================
# MOTION
# ==========================

def trim_motion_history():
    """Оставляет в истории только последние измерения движения."""
    global motion_history

    if len(motion_history) > MOTION_HISTORY_SIZE:
        motion_history = motion_history[-MOTION_HISTORY_SIZE:]


def add_motion_point(x, y):
    """Добавляет точку трека движущегося объекта."""
    global motion_history

    motion_history.append({
        "t": time.time(),
        "x": int(x),
        "y": int(y)
    })

    trim_motion_history()


def robust_speed_from_history():
    """Считает устойчивую скорость по медиане последних валидных смещений."""
    if len(motion_history) < MOTION_HISTORY_MIN_POINTS:
        return None, None

    speeds = []

    for i in range(1, len(motion_history)):
        p0 = motion_history[i - 1]
        p1 = motion_history[i]

        dt = p1["t"] - p0["t"]

        if dt <= 0:
            continue

        dx = p1["x"] - p0["x"]

        if abs(dx) < 1:
            continue

        speed = dx / dt

        if MIN_VALID_SPEED <= abs(speed) <= MAX_VALID_SPEED:
            speeds.append(speed)

    if len(speeds) < 3:
        return None, None

    median_speed = statistics.median(speeds)
    direction = "left_to_right" if median_speed > 0 else "right_to_left"

    return median_speed, direction


def update_motion(box):
    """Обновляет трек объекта и возвращает расчет движения для таймера."""
    global last_moving_x, last_moving_y, last_seen_time
    global last_speed_x, last_direction
    global still_frames

    if box is None:
        return None

    now = time.time()

    x = int(box["cx"])
    y = int(box["cy"])

    if last_moving_x is not None and last_moving_y is not None:
        dx_jump = x - last_moving_x
        dy_jump = y - last_moving_y

        if abs(dx_jump) > MAX_TRACK_JUMP_X or abs(dy_jump) > MAX_TRACK_JUMP_Y:
            reset_motion()

    if last_moving_x is None or last_seen_time is None:
        last_moving_x = x
        last_moving_y = y
        last_seen_time = now
        still_frames = 0
        add_motion_point(x, y)

        return {
            "mode": "detected",
            "x": x,
            "y": y,
            "dx": 0,
            "speed_x": 0.0,
            "direction": None,
            "is_moving": False,
            "history_points": len(motion_history),
            "still_frames": still_frames
        }

    dt = max(1 / 60, now - last_seen_time)

    dx = x - last_moving_x
    speed_x_instant = dx / dt

    if abs(dx) >= 1:
        still_frames = 0
        add_motion_point(x, y)
    else:
        still_frames += 1

        if still_frames >= MAX_STILL_FRAMES:
            reset_motion()

    robust_speed, robust_direction = robust_speed_from_history()

    if robust_speed is not None:
        last_speed_x = robust_speed
        last_direction = robust_direction

    last_moving_x = x
    last_moving_y = y
    last_seen_time = now

    is_moving = robust_speed is not None

    return {
        "mode": "detected",
        "x": x,
        "y": y,
        "dx": dx,
        "speed_x": robust_speed if robust_speed is not None else speed_x_instant,
        "direction": robust_direction,
        "is_moving": is_moving,
        "history_points": len(motion_history),
        "still_frames": still_frames
    }


def reset_motion():
    """Сбрасывает трек движущегося объекта."""
    global last_moving_x, last_moving_y, last_seen_time
    global last_speed_x, last_direction
    global still_frames, motion_history

    last_moving_x = None
    last_moving_y = None
    last_seen_time = None

    last_speed_x = 0.0
    last_direction = None

    still_frames = 0
    motion_history = []


# ==========================
# TIMER CLICK
# ==========================

def clear_schedule():
    """Очищает запланированное нажатие."""
    global scheduled_click_time, scheduled_info

    scheduled_click_time = None
    scheduled_info = None


def get_dynamic_max_schedule_time(top_layer_box):
    """Сужает окно планирования, когда верхний слой башни становится меньше."""
    if top_layer_box is None:
        return MAX_SCHEDULE_TIME_BASE

    width = top_layer_box.get("w", 999)

    if width <= 105:
        return MAX_SCHEDULE_TIME_VERY_HIGH

    if width <= 150:
        return MAX_SCHEDULE_TIME_HIGH

    return MAX_SCHEDULE_TIME_BASE


def compute_click_delay(motion, target_x, max_schedule_time):
    """Возвращает задержку до нажатия с учетом скорости и поправки реакции."""
    if motion is None:
        return None

    if not motion["is_moving"]:
        return None

    if motion["direction"] is None:
        return None

    if abs(motion["speed_x"]) < MIN_VALID_SPEED:
        return None

    if abs(motion["speed_x"]) > MAX_VALID_SPEED:
        return None

    moving_x = motion["x"]
    speed_x = motion["speed_x"]

    distance = target_x - moving_x

    if speed_x > 0 and distance <= 0:
        return None

    if speed_x < 0 and distance >= 0:
        return None

    time_to_target = distance / speed_x

    if time_to_target <= 0:
        return None

    click_delay = time_to_target - REACTION_OFFSET_SEC

    if click_delay < MIN_SCHEDULE_TIME:
        return None

    if click_delay > max_schedule_time:
        return None

    return click_delay, time_to_target


def maybe_schedule_click(motion, target_x, top_layer_box):
    """Создает или уточняет таймер клика, если объект движется к цели."""
    global scheduled_click_time, scheduled_info

    if target_x is None:
        return

    frozen_target = target_x if scheduled_info is None else scheduled_info["target_x"]
    frozen_top_layer_width = None if top_layer_box is None else top_layer_box.get("w")

    if scheduled_info is not None and scheduled_info.get("top_w") is not None:
        frozen_top_layer_width = scheduled_info.get("top_w")

    fake_top_box = None

    if frozen_top_layer_width is not None:
        fake_top_box = {"w": frozen_top_layer_width}

    max_schedule_time = get_dynamic_max_schedule_time(fake_top_box if fake_top_box else top_layer_box)

    result = compute_click_delay(motion, frozen_target, max_schedule_time)

    if result is None:
        return

    click_delay, time_to_target = result

    now = time.time()
    new_click_time = now + click_delay

    if scheduled_click_time is None:
        scheduled_click_time = new_click_time
        scheduled_info = {
            "created": now,
            "delay": click_delay,
            "time_to_target": time_to_target,
            "moving_x": motion["x"],
            "moving_y": motion["y"],
            "target_x": frozen_target,
            "speed_x": motion["speed_x"],
            "direction": motion["direction"],
            "top_w": frozen_top_layer_width
        }

        print(
            f"SCHEDULE | delay={click_delay:.3f}s "
            f"moving_x={motion['x']} target_x={frozen_target} "
            f"speed={int(motion['speed_x'])} dir={motion['direction']} "
            f"top_w={frozen_top_layer_width} max_t={max_schedule_time:.2f}"
        )

        return

    old_remaining = scheduled_click_time - now
    new_remaining = click_delay

    if abs(old_remaining - new_remaining) >= RESCHEDULE_THRESHOLD_SEC:
        scheduled_click_time = new_click_time
        scheduled_info = {
            "created": now,
            "delay": click_delay,
            "time_to_target": time_to_target,
            "moving_x": motion["x"],
            "moving_y": motion["y"],
            "target_x": frozen_target,
            "speed_x": motion["speed_x"],
            "direction": motion["direction"],
            "top_w": frozen_top_layer_width
        }

        print(
            f"RESCHEDULE | delay={click_delay:.3f}s "
            f"old_left={old_remaining:.3f}s "
            f"moving_x={motion['x']} target_x={frozen_target} "
            f"speed={int(motion['speed_x'])} dir={motion['direction']} "
            f"top_w={frozen_top_layer_width}"
        )


def execute_scheduled_click(window, roi):
    """Выполняет запланированное нажатие или логирует dry-run."""
    global last_click_time, ignore_until

    if scheduled_click_time is None:
        return False

    now = time.time()

    if now < scheduled_click_time:
        return False

    if now - last_click_time < CLICK_COOLDOWN:
        clear_schedule()
        return False

    action = "dry_run"

    if AUTO_CLICK:
        if USE_KEY_PRESS:
            pyautogui.press(KEY_TO_PRESS)
            action = f"key:{KEY_TO_PRESS}"
        else:
            click_x = int(window.left + roi["x"] + roi["w"] // 2)
            click_y = int(window.top + roi["y"] + roi["h"] // 2)

            pyautogui.click(click_x, click_y)
            action = f"click:{click_x},{click_y}"

    print(
        f"CLICK_TIMER | action={action} "
        f"planned_delay={scheduled_info['delay']:.3f}s "
        f"target_x={scheduled_info['target_x']} "
        f"moving_x={scheduled_info['moving_x']} "
        f"speed={int(scheduled_info['speed_x'])} "
        f"dir={scheduled_info['direction']} "
        f"top_w={scheduled_info.get('top_w')}"
    )

    last_click_time = now
    ignore_until = now + AFTER_CLICK_IGNORE_SEC

    clear_schedule()
    reset_motion()

    return True


# ==========================
# DEBUG
# ==========================

def draw_debug(
    frame,
    objects,
    live_tower,
    effective_tower,
    moving,
    top_layer_box,
    motion,
    target_x,
    target_y,
    status,
    tower_mode
):
    """Рисует debug-слой поверх текущего кадра."""
    debug = frame.copy()
    h, w = debug.shape[:2]

    for obj in objects:
        color = (255, 255, 255)

        if live_tower is not None and obj is live_tower:
            color = (0, 180, 0)

        if moving is not None and obj is moving:
            color = (0, 255, 255)

        cv2.rectangle(
            debug,
            (obj["x"], obj["y"]),
            (obj["x"] + obj["w"], obj["y"] + obj["h"]),
            color,
            2
        )

    if effective_tower is not None:
        cv2.rectangle(
            debug,
            (effective_tower["x"], effective_tower["y"]),
            (effective_tower["x"] + effective_tower["w"], effective_tower["y"] + effective_tower["h"]),
            (0, 255, 0),
            3
        )

        cv2.putText(
            debug,
            "TOWER",
            (effective_tower["x"], max(22, effective_tower["y"] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    if top_layer_box is not None:
        cv2.rectangle(
            debug,
            (top_layer_box["x"], top_layer_box["y"]),
            (top_layer_box["x"] + top_layer_box["w"], top_layer_box["y"] + top_layer_box["h"]),
            (255, 0, 255),
            2
        )

        cv2.putText(
            debug,
            "TOP",
            (top_layer_box["x"], max(22, top_layer_box["y"] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 255),
            2
        )

    if moving is not None:
        cv2.putText(
            debug,
            "MOVING",
            (moving["x"], max(22, moving["y"] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

    if target_x is not None:
        cv2.line(debug, (int(target_x), 0), (int(target_x), h), (255, 0, 0), 2)

    if target_y is not None:
        cv2.line(debug, (0, int(target_y)), (w, int(target_y)), (255, 0, 0), 1)

    if scheduled_info is not None:
        cv2.line(debug, (int(scheduled_info["target_x"]), 0), (int(scheduled_info["target_x"]), h), (0, 0, 255), 2)

    if motion is not None:
        cv2.circle(debug, (int(motion["x"]), int(motion["y"])), 6, (0, 255, 0), -1)

    if scheduled_click_time is not None:
        left = max(0.0, scheduled_click_time - time.time())
        line = f"{status} | {tower_mode} | SCHEDULED {left:.3f}s"
    else:
        line = f"{status} | {tower_mode} | no schedule"

    cv2.putText(
        debug,
        line,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    if motion is not None:
        line2 = (
            f"motion=({motion['x']},{motion['y']}) "
            f"dir={motion['direction']} "
            f"speed={int(motion['speed_x'])} "
            f"hist={motion['history_points']} sf={motion['still_frames']}"
        )
    else:
        line2 = "motion=None"

    cv2.putText(
        debug,
        line2,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        debug,
        "Milon356 DODO EZ | R=ROI | T=reset | Q=quit",
        (20, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    return debug


# ==========================
# MAIN
# ==========================

def main():
    """Запускает основной цикл захвата, трекинга и планирования нажатий."""
    global frame_id
    global stable_target_x, stable_target_y
    global last_good_tower, last_good_tower_area
    global last_good_target_x, last_good_target_y
    global last_good_top_layer_box, last_good_time

    window = choose_window()

    with mss.MSS() as sct:
        first_frame = grab_window(sct, window)
        roi = select_game_roi(first_frame)

        print("\nMilon356 DODO запущен.")
        print("\nКлавиши:")
        print("R — перевыбрать ROI")
        print("T — сбросить трекинг и таймер")
        print("Q — выход\n")

        while True:
            frame_id += 1

            if window.isMinimized:
                time.sleep(0.5)
                continue

            execute_scheduled_click(window, roi)

            if time.time() < ignore_until:
                time.sleep(0.005)
                continue

            try:
                window_frame = grab_window(sct, window)
            except Exception as e:
                print("Ошибка захвата окна:", e)
                time.sleep(0.5)
                continue

            frame = crop_roi(window_frame, roi)

            if frame.size == 0:
                time.sleep(0.2)
                continue

            mask = make_object_mask(frame)
            objects = find_objects(frame, mask)

            live_tower = choose_tower(objects, frame)
            raw_target_x, raw_target_y, live_top_layer_box = estimate_target_from_top_layer(frame, mask, live_tower)

            # Сначала пробуем обновить стабильную цель только если live tower годится.
            if live_tower is not None and tower_passes_stability_filter(live_tower):
                target_x, target_y = update_stable_target(raw_target_x, raw_target_y)
                effective_tower, target_x, target_y, top_layer_box, tower_mode = get_effective_tower_and_target(
                    live_tower,
                    target_x,
                    target_y,
                    live_top_layer_box
                )
            else:
                effective_tower, target_x, target_y, top_layer_box, tower_mode = get_effective_tower_and_target(
                    live_tower,
                    stable_target_x,
                    stable_target_y,
                    live_top_layer_box
                )

            moving = choose_moving_box(objects, effective_tower, target_x, target_y, frame)
            motion = update_motion(moving)

            status = "tracking"

            if effective_tower is None:
                status = "no_tower"
                reset_motion()
                stable_target_x = None
                stable_target_y = None
                clear_schedule()

            elif moving is None and scheduled_click_time is None:
                status = "no_moving"

            else:
                maybe_schedule_click(motion, target_x, top_layer_box)

            if DEBUG_PRINT and frame_id % 10 == 0:
                print(
                    f"DBG frame={frame_id} status={status} mode={tower_mode} "
                    f"live_tower={None if live_tower is None else (live_tower['cx'], live_tower['cy'], int(live_tower['area']))} "
                    f"tower={None if effective_tower is None else (effective_tower['cx'], effective_tower['cy'], int(effective_tower['area']))} "
                    f"top={None if top_layer_box is None else (top_layer_box['cx'], top_layer_box['cy'], top_layer_box['w'], top_layer_box['h'])} "
                    f"moving={None if moving is None else (moving['cx'], moving['cy'], int(moving['area']))} "
                    f"target={None if target_x is None else (target_x, target_y)} "
                    f"motion={None if motion is None else (motion['x'], motion['y'], motion['direction'], int(motion['speed_x']), motion['history_points'])} "
                    f"scheduled={None if scheduled_click_time is None else round(scheduled_click_time - time.time(), 3)} "
                    f"last_good_area={None if last_good_tower_area is None else int(last_good_tower_area)}"
                )

            if SHOW_DEBUG:
                debug = draw_debug(
                    frame=frame,
                    objects=objects,
                    live_tower=live_tower,
                    effective_tower=effective_tower,
                    moving=moving,
                    top_layer_box=top_layer_box,
                    motion=motion,
                    target_x=target_x,
                    target_y=target_y,
                    status=status,
                    tower_mode=tower_mode
                )

                cv2.imshow("Milon356 Dodo", debug)
                cv2.imshow("Mask", mask)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("r"):
                    print("\nПеревыбор ROI...")
                    window_frame = grab_window(sct, window)
                    roi = select_game_roi(window_frame)
                    reset_motion()
                    stable_target_x = None
                    stable_target_y = None
                    last_good_tower = None
                    last_good_tower_area = None
                    last_good_target_x = None
                    last_good_target_y = None
                    last_good_top_layer_box = None
                    last_good_time = 0
                    clear_schedule()

                if key == ord("t"):
                    print("\nСброс трекинга и таймера.")
                    reset_motion()
                    clear_schedule()

            time.sleep(0.005)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
