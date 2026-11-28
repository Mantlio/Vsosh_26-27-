import os
import json
import re
import time
import queue
import threading
from collections import deque

import cv2
import numpy as np
import dearpygui.dearpygui as dpg

import serial
import serial.tools.list_ports

from config import *
from robot_commands import (
    SHARED_FUNCTIONS,
    add_function,
    axis0,
    axis1,
    calib,
    grab,
    led_off,
    led_on,
    link,
    magnet,
    move,
    movex,
    release,
    stop_magnet,
    toggle,
)


# ============================================================
# НАСТРОЙКИ ПОЛЯ
# ============================================================

# ============================================================
# ARUCO
# ============================================================

def create_aruco_detector():

    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "В установленном OpenCV нет модуля aruco. "
            "Установите opencv-contrib-python."
        )

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(
        aruco.DICT_4X4_50
    )

    if hasattr(aruco, "DetectorParameters"):
        parameters = aruco.DetectorParameters()
    else:
        parameters = aruco.DetectorParameters_create()

    if hasattr(parameters, "cornerRefinementMethod"):
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

    if hasattr(parameters, "adaptiveThreshWinSizeMin"):
        parameters.adaptiveThreshWinSizeMin = 3

    if hasattr(parameters, "adaptiveThreshWinSizeMax"):
        parameters.adaptiveThreshWinSizeMax = 23

    if hasattr(parameters, "adaptiveThreshWinSizeStep"):
        parameters.adaptiveThreshWinSizeStep = 10

    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, parameters)
        return detector, dictionary, parameters

    return None, dictionary, parameters


def detect_markers(frame, detector, dictionary, parameters):

    if detector is not None:
        corners, ids, rejected = detector.detectMarkers(frame)
    else:
        corners, ids, rejected = cv2.aruco.detectMarkers(
            frame,
            dictionary,
            parameters=parameters
        )

    return corners, ids, rejected


def marker_object_corners(marker_id):

    cx, cy = MARKER_CENTERS_MM[marker_id]
    half = MARKER_SIZE_MM / 2.0

    return np.array([
        [cx - half, cy + half],
        [cx + half, cy + half],
        [cx + half, cy - half],
        [cx - half, cy - half],
    ], dtype=np.float32)


def build_homography(corners, ids):

    if ids is None:
        return None, []

    ids_flat = ids.flatten().astype(int)
    required = (27, 28, 29)

    if not all(marker_id in ids_flat for marker_id in required):
        return None, ids_flat.tolist()

    image_points = []
    field_points = []

    for marker_id in required:

        idx = int(np.where(ids_flat == marker_id)[0][0])

        img_corners = corners[idx].reshape(4, 2).astype(np.float32)
        real_corners = marker_object_corners(marker_id)

        image_points.append(img_corners)
        field_points.append(real_corners)

    image_points = np.concatenate(image_points, axis=0)
    field_points = np.concatenate(field_points, axis=0)

    H, _ = cv2.findHomography(
        image_points,
        field_points,
        method=0
    )

    if H is None or not np.all(np.isfinite(H)):
        return None, ids_flat.tolist()

    return H, ids_flat.tolist()


# ============================================================
# ГЕОМЕТРИЯ ИЗОБРАЖЕНИЯ
# ============================================================

def make_canvas_transform():

    physical_w = X_MAX_MM - X_MIN_MM
    physical_h = Y_MAX_MM - Y_MIN_MM

    scale = min(
        TEX_W / physical_w,
        TEX_H / physical_h
    )

    offset_x = (TEX_W - physical_w * scale) / 2.0
    offset_y = (TEX_H - physical_h * scale) / 2.0

    T = np.array([
        [scale, 0.0, offset_x - X_MIN_MM * scale],
        [0.0, -scale, offset_y + Y_MAX_MM * scale],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    return T, scale


CANVAS_TRANSFORM, PX_PER_MM = make_canvas_transform()


def field_to_canvas(x_mm, y_mm):

    p = CANVAS_TRANSFORM @ np.array([
        x_mm,
        y_mm,
        1.0
    ])

    return float(p[0] / p[2]), float(p[1] / p[2])


def draw_field_grid(img):

    red = (40, 40, 220)
    gray = (170, 170, 170)

    for c in range(COLS + 1):

        x = c * CELL_MM - CELL_MM / 2.0

        p1 = field_to_canvas(x, CELL_MM / 2.0)
        p2 = field_to_canvas(x, (ROWS + 0.5) * CELL_MM)

        cv2.line(
            img,
            tuple(np.round(p1).astype(int)),
            tuple(np.round(p2).astype(int)),
            red,
            1,
            cv2.LINE_AA
        )

    for r in range(ROWS + 1):

        y = (r + 0.5) * CELL_MM

        p1 = field_to_canvas(-CELL_MM / 2.0, y)
        p2 = field_to_canvas((COLS - 0.5) * CELL_MM, y)

        cv2.line(
            img,
            tuple(np.round(p1).astype(int)),
            tuple(np.round(p2).astype(int)),
            red,
            1,
            cv2.LINE_AA
        )

    for row in range(ROWS):

        for col in range(COLS):

            x_mm = col * CELL_MM
            y_mm = (row + 1) * CELL_MM

            px, py = field_to_canvas(x_mm, y_mm)

            cv2.circle(
                img,
                (int(round(px)), int(round(py))),
                3,
                (30, 30, 30),
                -1,
                cv2.LINE_AA
            )

    for col in range(COLS):

        px, py = field_to_canvas(col * CELL_MM, -5.0)

        cv2.putText(
            img,
            str(col),
            (int(px) - 5, int(py)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            gray,
            1,
            cv2.LINE_AA
        )

    for row, name in enumerate(ROW_NAMES):

        px, py = field_to_canvas(
            238.0,
            (row + 1) * CELL_MM
        )

        cv2.putText(
            img,
            name,
            (int(px), int(py) + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            gray,
            1,
            cv2.LINE_AA
        )


# ============================================================
# НАСТРОЙКИ ЦВЕТОВ
# ============================================================

def hue_in_profile(hue_channel, h_min, h_max):

    if int(h_min) <= int(h_max):

        return (
            (hue_channel >= int(h_min))
            & (hue_channel <= int(h_max))
        )

    return (
        (hue_channel >= int(h_min))
        | (hue_channel <= int(h_max))
    )


def classify_hsv_pixels(hsv_pixels, hsv_profiles):

    if hsv_pixels.size == 0:
        return "Другой", 0.0

    h = hsv_pixels[:, 0]
    s = hsv_pixels[:, 1]
    v = hsv_pixels[:, 2]

    counts = {}

    for name, profile in hsv_profiles.items():

        mask = (
            hue_in_profile(
                h,
                profile["h_min"],
                profile["h_max"]
            )
            & (s >= int(profile["s_min"]))
            & (s <= int(profile["s_max"]))
            & (v >= int(profile["v_min"]))
            & (v <= int(profile["v_max"]))
        )

        counts[name] = int(np.count_nonzero(mask))

    best_name = max(counts, key=counts.get)
    best_count = counts[best_name]

    matched_total = sum(counts.values())

    if best_count == 0 or matched_total == 0:
        return "Другой", 0.0

    dominance = best_count / max(matched_total, 1)

    if dominance < MIN_DOMINANT_RATIO:
        return "Другой", dominance

    return best_name, dominance


def detect_checker_color(
    warped_bgr,
    center,
    cell_px,
    sat_thresh=MIN_SATURATION,
    value_thresh=MIN_VALUE,
    inner_ratio=COLOR_INNER_RATIO,
    outer_ratio=COLOR_OUTER_RATIO,
    min_coverage=MIN_COLOR_COVERAGE,
    hsv_profiles=None
):

    cx, cy = int(round(center[0])), int(round(center[1]))

    radius = max(4, int(round(cell_px * outer_ratio)))

    x0 = cx - radius
    x1 = cx + radius + 1

    y0 = cy - radius
    y1 = cy + radius + 1

    h, w = warped_bgr.shape[:2]

    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None, 0.0, 0.0

    roi = warped_bgr[y0:y1, x0:x1]

    yy, xx = np.ogrid[
        -radius:radius + 1,
        -radius:radius + 1
    ]

    dist = np.sqrt(xx * xx + yy * yy)

    sample_mask = (
        (dist >= cell_px * inner_ratio)
        & (dist <= cell_px * outer_ratio)
    )

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    hsv_pixels = hsv[sample_mask].reshape(-1, 3)

    sample_count = max(
        int(np.count_nonzero(sample_mask)),
        1
    )

    if hsv_profiles is None:
        hsv_profiles = DEFAULT_HSV_PROFILES

    color_name, dominance = classify_hsv_pixels(
        hsv_pixels,
        hsv_profiles
    )

    matched = np.zeros(
        hsv_pixels.shape[0],
        dtype=bool
    )

    for profile in hsv_profiles.values():

        mask = (
            hue_in_profile(
                hsv_pixels[:, 0],
                profile["h_min"],
                profile["h_max"]
            )
            & (hsv_pixels[:, 1] >= int(profile["s_min"]))
            & (hsv_pixels[:, 1] <= int(profile["s_max"]))
            & (hsv_pixels[:, 2] >= int(profile["v_min"]))
            & (hsv_pixels[:, 2] <= int(profile["v_max"]))
        )

        matched |= mask

    coverage = (
        float(np.count_nonzero(matched))
        / sample_count
    )

    if coverage < float(min_coverage):
        return None, coverage, 0.0

    confidence = float(coverage * dominance)

    return color_name, coverage, confidence


# ============================================================
# ИСТОРИЯ РАСПОЗНАВАНИЯ
# ============================================================

class ColorHistory:

    def __init__(self, history_len=HISTORY_LEN):
        
        self.history = [
            [
                deque(maxlen=history_len)
                for _ in range(COLS)
            ]
            for _ in range(ROWS)
        ]

    def update(self, detections):

        stable = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]

        for row in range(ROWS):

            for col in range(COLS):

                q = self.history[row][col]

                q.append(detections[row][col])

                votes = [
                    value for value in q
                    if value is not None
                ]

                if not votes:
                    stable[row][col] = None
                    continue

                counts = {}

                for value in votes:
                    counts[value] = counts.get(value, 0) + 1

                winner = max(counts, key=counts.get)

                if counts[winner] >= max(
                    1,
                    (len(q) + 1) // 2
                ):
                    stable[row][col] = winner

        return stable

    def reset(self):

        for row in self.history:

            for q in row:
                q.clear()


def cell_coordinate(row, col):
    return f"{ROW_NAMES[row]}{col}"


def analyze_board(warped, tracker, params):

    cell_px = CELL_MM * PX_PER_MM

    raw_colors = [
        [None for _ in range(COLS)]
        for _ in range(ROWS)
    ]

    coverages = np.zeros(
        (ROWS, COLS),
        dtype=np.float32
    )

    confidences = np.zeros(
        (ROWS, COLS),
        dtype=np.float32
    )

    for row in range(ROWS):

        for col in range(COLS):

            center = field_to_canvas(
                col * CELL_MM,
                (row + 1) * CELL_MM
            )

            color, coverage, confidence = detect_checker_color(
                warped,
                center,
                cell_px,
                sat_thresh=params["sat_thresh"],
                value_thresh=params["value_thresh"],
                inner_ratio=params["inner_ratio"],
                outer_ratio=params["outer_ratio"],
                min_coverage=params["coverage_thresh"],
                hsv_profiles=params["hsv_profiles"]
            )

            raw_colors[row][col] = color
            coverages[row, col] = coverage
            confidences[row, col] = confidence

    stable_colors = tracker.update(raw_colors)

    return (
        stable_colors,
        coverages,
        confidences,
        raw_colors
    )


def build_detection_list(
    stable_colors,
    coverages,
    confidences
):

    detections = []

    for row in range(ROWS):

        for col in range(COLS):

            color = stable_colors[row][col]

            if color is not None:

                detections.append({
                    "coord": cell_coordinate(row, col),
                    "row": ROW_NAMES[row],
                    "col": col,
                    "color": color,
                    "coverage": float(coverages[row, col]),
                    "confidence": float(confidences[row, col])
                })

    return detections


def draw_results(
    warped,
    stable_colors,
    coverages,
    confidences,
    params
):

    out = warped.copy()

    if params["show_grid"]:
        draw_field_grid(out)

    cell_px = CELL_MM * PX_PER_MM

    for row in range(ROWS):

        for col in range(COLS):

            center = field_to_canvas(
                col * CELL_MM,
                (row + 1) * CELL_MM
            )

            cx = int(round(center[0]))
            cy = int(round(center[1]))

            color_name = stable_colors[row][col]

            if color_name is not None:

                bgr = params.get("color_bgr", {}).get(
                    color_name,
                    COLOR_BGR.get(color_name, COLOR_BGR["Другой"])
                )

                radius = max(
                    12,
                    int(cell_px * 0.23)
                )

                cv2.circle(
                    out,
                    (cx, cy),
                    radius,
                    bgr,
                    3,
                    cv2.LINE_AA
                )

                coord = cell_coordinate(row, col)

                cv2.putText(
                    out,
                    f"{coord} {color_name}",
                    (
                        cx - int(cell_px * 0.42),
                        cy - radius - 7
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    bgr,
                    1,
                    cv2.LINE_AA
                )

            if params["show_coverage"]:

                text = f"{coverages[row, col]:.2f}"

                cv2.putText(
                    out,
                    text,
                    (
                        cx - 17,
                        cy + int(cell_px * 0.35)
                    ),
                    cv2.FONT_HERSHEY_PLAIN,
                    0.8,
                    (255, 180, 0),
                    1,
                    cv2.LINE_AA
                )

    detections = build_detection_list(
        stable_colors,
        coverages,
        confidences
    )

    counts = {}

    for item in detections:

        counts[item["color"]] = (
            counts.get(item["color"], 0) + 1
        )

    cv2.putText(
        out,
        f"Checkers: {len(detections)}",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 180, 255),
        2,
        cv2.LINE_AA
    )

    return out, detections, counts


def draw_raw_frame(
    frame,
    corners,
    ids,
    message="Ожидание маркеров 27, 28, 29"
):

    out = frame.copy()

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(
            out,
            corners,
            ids
        )

    cv2.putText(
        out,
        message,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    return out


def fit_to_texture(
    img,
    width=TEX_W,
    height=TEX_H
):

    canvas = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    canvas[:] = (35, 35, 35)

    h, w = img.shape[:2]

    scale = min(
        width / w,
        height / h
    )

    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))

    resized = cv2.resize(
        img,
        (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    x = (width - nw) // 2
    y = (height - nh) // 2

    canvas[y:y + nh, x:x + nw] = resized

    return canvas


# ============================================================
# ГЛАВНОЕ ПРИЛОЖЕНИЕ
# ============================================================

# ==========================================
# ФУНКЦИИ УПРАВЛЕНИЯ РОБОТОМ
# ==========================================

class App:

    def __init__(self):
        self.command_done = threading.Event()
        self.last_command_response = ""
        self.algorithm_port_alias = {}
        self.algorithm_nodes = {}
        self.algorithm_output_to_node = {}
        self.algorithm_input_to_node = {}
        self.algorithm_links = []
        self.algorithm_link_items = []
        self.algorithm_node_count = 0

        self.detector, self.dictionary, self.aruco_params = (
            create_aruco_detector()
        )

        self.cap = None
        self.running = False

        self.tracker = ColorHistory()

        self.last_homography = None
        self.homography_age = 0
        self.max_homography_age = 8

        # Калибровка поля относительно робота (два независимых профиля).
        self.calibration_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration")
        os.makedirs(self.calibration_dir, exist_ok=True)
        self.calibration_mode = "static"
        self.static_calibration = self._load_calibration_file("static")
        self.dynamic_calibration = self._load_calibration_file("dynamic")
        self.robot_pose = None
        self.robot_pose_event = threading.Event()
        self.dynamic_samples = []
        self.manipulator_saved_settings = {}
        self.load_manipulator_settings()

        self.last_marker_ids = []

        self.last_output = np.zeros(
            (TEX_H, TEX_W, 3),
            dtype=np.uint8
        )

        self.last_source = None
        self.last_warped = None

        self.eyedropper_color = None
        self.sampled_hsv_profiles = {}
        self.custom_color_names = []
        self.custom_color_counter = 0
        self.color_picker_tags = {name: f"picker_{key}" for name, key in COLOR_PROFILE_KEYS.items()}
        self.custom_color_header_tags = {}

        self.last_detections = []
        # Текущее состояние поля: ровно 6 строк × 9 столбцов.
        # В ячейке хранится название распознанного цвета или None.
        self.last_board = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]

        self.last_coverages = np.zeros(
            (ROWS, COLS),
            dtype=np.float32
        )

        self.last_confidences = np.zeros(
            (ROWS, COLS),
            dtype=np.float32
        )

        self.frame_count = 0
        self.fps = 0.0
        self.fps_timer = time.time()

        self.custom_font_tag = None

        self.color_rgb = {
            name: (
                int(bgr[2]),
                int(bgr[1]),
                int(bgr[0])
            )
            for name, bgr in COLOR_BGR.items()
            if name != "Другой"
        }

        # Последовательный порт

        self.serial_connection = None
        self.serial_thread = None
        self.serial_running = False
        self.serial_queue = queue.Queue()
        self.serial_terminal_text = ""
        self.serial_autoscroll_pending = False

        self.command_history = []
        self.history_index = 0
        self.history_limit = 100
        self.history_draft = ""

    # ========================================================
    # ШРИФТЫ
    # ========================================================

    def send_and_wait(self, command, timeout=30):

        self.command_done.clear()
        self.last_command_response = ""

        if not self.send_algorithm_command(command):
            return False

        self.add_serial_output(
            f"Ожидание завершения: {command}"
        )

        if not self.command_done.wait(timeout):
            self.add_serial_output(
                f"Тайм-аут ожидания: {command}"
            )
            return False

        response = self.last_command_response

        if response.startswith("ERROR:"):
            self.add_serial_output(response)
            return False

        self.add_serial_output(
            f"Команда завершена: {response}"
        )

        return True

    def setup_fonts(self):
        """Загружает шрифт с поддержкой кириллицы для всего интерфейса."""

        font_candidates = [
            # Windows
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/tahoma.ttf",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            # macOS
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            # Пользовательский шрифт — только как последний вариант
            "ofont.ru_Russo One Gameloft.ttf",
        ]
        font_path = next(
            (path for path in font_candidates if os.path.isfile(path)),
            None
        )

        self.default_font = None
        self.code_font = None

        with dpg.font_registry():
            if font_path:
                with dpg.font(font_path, 17) as self.default_font:
                    dpg.add_font_range_hint(dpg.mvFontRangeHint_Default)
                    dpg.add_font_range_hint(dpg.mvFontRangeHint_Cyrillic)
                    dpg.add_font_range(0x2000, 0x206F)  # пунктуация
                    dpg.add_font_range(0x2190, 0x21FF)  # стрелки
                    dpg.add_font_range(0x25A0, 0x25FF)  # геометрические символы
                dpg.bind_font(self.default_font)

            mono_candidates = [
                "C:/Windows/Fonts/consola.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/System/Library/Fonts/Menlo.ttc",
            ]
            mono_path = next(
                (path for path in mono_candidates if os.path.isfile(path)),
                None
            )
            if mono_path:
                with dpg.font(mono_path, 16) as self.code_font:
                    dpg.add_font_range_hint(dpg.mvFontRangeHint_Default)
                    dpg.add_font_range_hint(dpg.mvFontRangeHint_Cyrillic)

    # ========================================================
    # ГЛАВНЫЙ ИНТЕРФЕЙС
    # ========================================================

    def build(self):

        self.setup_fonts()

        with dpg.texture_registry(tag="tex_registry"):

            initial = np.zeros(
                TEX_W * TEX_H * 4,
                dtype=np.float32
            )

            initial[3::4] = 1.0

            dpg.add_dynamic_texture(
                TEX_W,
                TEX_H,
                initial,
                tag="frame_tex"
            )

        with dpg.window(
            tag="main",
            no_title_bar=True,
            no_move=True,
            no_resize=True
        ):

            with dpg.tab_bar():

                with dpg.tab(label="Камера"):

                    with dpg.group(horizontal=True):

                        with dpg.child_window(
                            width=410,
                            height=850
                        ):
                            self.build_controls()

                        with dpg.child_window(
                            width=-1,
                            height=850
                        ):

                            dpg.add_image(
                                "frame_tex",
                                tag="frame_image"
                            )

                            dpg.add_text(
                                "",
                                tag="stream_status"
                            )

                with dpg.tab(label="Манипулятор"):
                    self.build_manipulator_tab()

                with dpg.tab(label="Терминал"):
                    self.build_terminal()

                with dpg.tab(label="Коды"):
                    self.build_code_editor()

        with dpg.handler_registry(
            tag="global_mouse_handlers"
        ):

            dpg.add_mouse_click_handler(
                button=dpg.mvMouseButton_Left,
                callback=self.on_image_click
            )

            dpg.add_key_press_handler(
                key=dpg.mvKey_Up,
                callback=self.serial_history_up
            )

            dpg.add_key_press_handler(
                key=dpg.mvKey_Down,
                callback=self.serial_history_down
            )

    # ========================================================
    # РЕДАКТОР PYTHON-ФУНКЦИЙ
    # ========================================================

    def build_code_editor(self):
        """Вкладка с десятью отдельными редакторами тела функций."""
        # Тема применяется непосредственно к полю ввода, а не ко всей вкладке.
        with dpg.theme() as self.code_editor_theme:
            with dpg.theme_component(dpg.mvInputText):
                dpg.add_theme_color(
                    dpg.mvThemeCol_FrameBg,
                    (30, 30, 30),
                    category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_color(
                    dpg.mvThemeCol_FrameBgHovered,
                    (38, 38, 38),
                    category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_color(
                    dpg.mvThemeCol_FrameBgActive,
                    (45, 45, 48),
                    category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_color(
                    dpg.mvThemeCol_Text,
                    (212, 212, 212),
                    category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_color(
                    dpg.mvThemeCol_Border,
                    (60, 60, 60),
                    category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_style(
                    dpg.mvStyleVar_FrameRounding,
                    2,
                    category=dpg.mvThemeCat_Core
                )
                dpg.add_theme_style(
                    dpg.mvStyleVar_FramePadding,
                    8,
                    8,
                    category=dpg.mvThemeCat_Core
                )

        dpg.add_separator()

        # Все редакторы находятся в одном столбце и изначально пустые.
        with dpg.child_window(width=-1, height=-1, border=False):
            for index in range(1, 11):
                self.add_code_function_card(index)

    def add_code_function_card(self, index):
        with dpg.child_window(width=-1, height=190, border=True):
            with dpg.group(horizontal=True):
                dpg.add_text(f"{index:02d}", color=(86, 156, 214))
                dpg.add_text(
                    f"function_{index}",
                    color=(220, 220, 170)
                )
                dpg.add_text("PYTHON", color=(120, 120, 120))

            editor_tag = f"python_function_{index}"
            dpg.add_input_text(
                tag=editor_tag,
                multiline=True,
                width=-1,
                height=125,
                default_value="",
                tab_input=True
            )
            dpg.bind_item_theme(editor_tag, self.code_editor_theme)
            if getattr(self, "code_font", None) is not None:
                dpg.bind_item_font(editor_tag, self.code_font)

            dpg.add_button(
                label=f"*>  Выполнить function_{index}",
                callback=self.execute_python_function,
                user_data=index,
                width=230
            )

    def execute_python_function(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):
        index = int(user_data)
        source = dpg.get_value(f"python_function_{index}")
        function_name = f"function_{index}"

        def send_named_command(command, wait=True):
            """Отправка команды с ожиданием завершения."""
            if wait:
                return self.send_and_wait(command)
            return self.send_algorithm_command(command)
        def move(x, y, z, feed=None):
            command = f"MOVE {x} {y} {z}"
            if feed is not None:
                command += f" {feed}"
            return send_named_command(command)

        def link(angle0, angle1):
            return send_named_command(f"LINK {angle0} {angle1}")

        def axis0(angle):
            return send_named_command(f"AXIS0 {angle}")

        def axis1(angle):
            return send_named_command(f"AXIS1 {angle}")

        def movex(x, feed=None):
            command = f"MOVEX {x}"
            if feed is not None:
                command += f" {feed}"
            return send_named_command(command)

        def grab():
            return send_named_command("GRAB")

        def release():
            return send_named_command("RELEASE")

        def toggle():
            return send_named_command("TOGGLE")

        def calib():
            return send_named_command("CALIB")

        def led_on():
            return send_named_command("LED_ON")

        def led_off():
            return send_named_command("LED_OFF")

        def magnet():
            return send_named_command("MAGNET")

        def stop_magnet():
            return send_named_command("STOPMAGNET")

        # ==========================================
        # ПРОСТРАНСТВО ИМЁН ДЛЯ PYTHON-РЕДАКТОРА
        # ==========================================

        namespace = {
            "__builtins__": __builtins__,
            "app": self,
            "dpg": dpg,
            "cv2": cv2,
            "np": np,
            "time": time,
            "serial": serial,

            "move": move,
            "link": link,
            "axis0": axis0,
            "axis1": axis1,
            "movex": movex,

            "grab": grab,
            "release": release,
            "toggle": toggle,
            "calib": calib,

            "led_on": led_on,
            "led_off": led_off,

            "magnet": magnet,
            "stop_magnet": stop_magnet,
            "move_to_cell": lambda cell, **kwargs: self.move_to_cell_calibrated(cell, **kwargs),
            "move_piece": lambda from_cell, to_cell, **kwargs: self.move_piece(from_cell, to_cell, **kwargs),
        }
        namespace.update(SHARED_FUNCTIONS)


        try:
            if not source.strip():
                raise ValueError("Поле функции пустое")

            indented_source = "\n".join(
                ("    " + line) if line.strip() else ""
                for line in source.splitlines()
            )
            wrapped_source = (
                f"def {function_name}(app):\n"
                f"{indented_source}\n"
            )
            compiled = compile(
                wrapped_source,
                f"<{function_name}>",
                "exec"
            )
            exec(compiled, namespace, namespace)
            namespace[function_name](self)

            self.add_serial_output(
                f"Python: {function_name} выполнена"
            )

        except Exception as error:
            self.add_serial_output(
                f"Ошибка Python в {function_name}: "
                f"{type(error).__name__}: {error}"
            )

    # ========================================================
    # ПАНЕЛЬ КАМЕРЫ
    # ========================================================

    # ========================================================
    # КАЛИБРОВКА ПОЛЯ / РОБОТА
    # ========================================================
    def _calibration_path(self, mode):
        return os.path.join(self.calibration_dir, f"field_robot_{mode}.json")

    def _load_calibration_file(self, mode):
        path = self._calibration_path(mode)
        if not os.path.isfile(path):
            return {"version": 1, "mode": mode, "samples": {}, "transform": None, "valid": False}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("mode") != mode or not isinstance(data.get("samples"), dict):
                raise ValueError("Неверная структура профиля")
            return data
        except Exception as exc:
            print(f"Не удалось загрузить {path}: {exc}")
            return {"version": 1, "mode": mode, "samples": {}, "transform": None, "valid": False}

    def _active_calibration(self):
        # В интерфейсе используется единый профиль калибровки.
        self.calibration_mode = "static"
        return self.static_calibration

    def _save_active_calibration(self):
        data = self._active_calibration()
        data["updated_unix"] = time.time()
        path = self._calibration_path(self.calibration_mode)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return path

    def _request_robot_pose(self, timeout=3.0):
        if not self.serial_connection or not self.serial_connection.is_open:
            raise RuntimeError("Сначала подключите контроллер")
        self.robot_pose = None
        self.robot_pose_event.clear()
        if not self.send_algorithm_command("GETPOS"):
            raise RuntimeError("Не удалось отправить GETPOS")
        if not self.robot_pose_event.wait(timeout):
            raise TimeoutError("Контроллер не ответил POS:...")
        return dict(self.robot_pose)

    def capture_calibration_sample(self, sender=None, app_data=None, user_data=None):
        try:
            cell = dpg.get_value("calibration_cell").strip().upper()
            match = re.fullmatch(r"([АБВГДЕ])([0-8])", cell)
            if not match:
                raise ValueError("Выберите клетку А0–Е8")
            row = ROW_NAMES.index(match.group(1))
            col = int(match.group(2))
            if self.last_homography is None or not {27, 28, 29}.issubset(set(self.last_marker_ids)):
                raise RuntimeError("Для контрольного снимка камера должна одновременно видеть ArUco 27, 28 и 29")
            pose = self._request_robot_pose()
            sample = {
                "field_mm": [float(col * CELL_MM), float((row + 1) * CELL_MM)],
                "robot_mm": [float(pose["x"]), float(pose["y"]), float(pose["z"])],
                "joint_deg": [float(pose["a0"]), float(pose["a1"])],
                "marker_ids": list(self.last_marker_ids),
                "timestamp": time.time()
            }
            data = self._active_calibration()
            data.setdefault("samples", {})[cell] = sample
            if self.calibration_mode == "dynamic":
                # Сохраняем кадр-состояние для eye-in-hand профиля.
                data["camera_samples"] = data.get("camera_samples", [])
                if self.last_homography is not None:
                    data["camera_samples"].append({
                        "cell": cell,
                        "H_img_to_field": self.last_homography.tolist(),
                        "robot_pose": pose,
                        "timestamp": time.time()
                    })
            self._save_active_calibration()
            dpg.set_value("calibration_status", f"Точка {cell} сохранена. Робот: X={pose['x']:.2f}, Y={pose['y']:.2f}, Z={pose['z']:.2f} мм")
        except Exception as exc:
            dpg.set_value("calibration_status", f"Ошибка: {exc}")

    def fit_and_save_calibration(self, sender=None, app_data=None, user_data=None):
        """Проверяет четыре угловые точки; промежуточные клетки вычисляются билинейно."""
        data = self._active_calibration()
        samples = data.get("samples", {})
        corners = (f"{ROW_NAMES[0]}0", f"{ROW_NAMES[0]}{COLS-1}",
                   f"{ROW_NAMES[-1]}0", f"{ROW_NAMES[-1]}{COLS-1}")
        missing = [cell for cell in corners if cell not in samples]
        if missing:
            dpg.set_value("calibration_status", "Запишите четыре угловые клетки: " + ", ".join(corners) + ". Не хватает: " + ", ".join(missing))
            return
        points = [samples[cell].get("robot_mm", []) for cell in corners]
        if any(len(point) != 3 or not np.all(np.isfinite(point)) for point in points):
            dpg.set_value("calibration_status", "Ошибка: в угловых точках отсутствуют корректные координаты XYZ")
            return
        data["corner_cells"] = list(corners)
        data["interpolation"] = "bilinear"
        data["valid"] = True
        data["transform"] = None
        data["cell_size_mm"] = CELL_MM
        path = self._save_active_calibration()
        self.update_calibration_height_display()
        z_values = [float(point[2]) for point in points]
        extra_count = max(0, len(samples) - 4)
        dpg.set_value("calibration_status", f"Калибровка сохранена: {path}\nУгловых точек: 4; дополнительных контрольных: {extra_count}; диапазон Z углов: {min(z_values):.2f}…{max(z_values):.2f} мм.")

    def field_to_robot_calibrated(self, x_field_mm, y_field_mm, mode=None):
        """Билинейная интерполяция XYZ по четырём углам игрового поля."""
        profile_mode = mode or self.calibration_mode
        data = self._load_calibration_file(profile_mode)
        if not data.get("valid") or data.get("interpolation") != "bilinear":
            raise RuntimeError(f"Профиль {profile_mode} не откалиброван по четырём углам")
        samples = data.get("samples", {})
        c00 = samples.get(f"{ROW_NAMES[0]}0", {}).get("robot_mm")
        c10 = samples.get(f"{ROW_NAMES[0]}{COLS-1}", {}).get("robot_mm")
        c01 = samples.get(f"{ROW_NAMES[-1]}0", {}).get("robot_mm")
        c11 = samples.get(f"{ROW_NAMES[-1]}{COLS-1}", {}).get("robot_mm")
        if any(point is None or len(point) != 3 for point in (c00, c10, c01, c11)):
            raise RuntimeError("В профиле отсутствуют четыре угловые точки")
        u = float(np.clip(float(x_field_mm) / ((COLS - 1) * CELL_MM), 0.0, 1.0))
        v = float(np.clip((float(y_field_mm) - CELL_MM) / ((ROWS - 1) * CELL_MM), 0.0, 1.0))
        result = ((1-u)*(1-v)*np.asarray(c00, dtype=float)
                  + u*(1-v)*np.asarray(c10, dtype=float)
                  + (1-u)*v*np.asarray(c01, dtype=float)
                  + u*v*np.asarray(c11, dtype=float))

        # Дополнительные контрольные клетки корректируют ошибку базовой
        # билинейной модели. Используем IDW по остаткам XYZ: точки влияют
        # сильнее рядом с собой, а в самой контрольной точке совпадение точное.
        corner_set = set(data.get("corner_cells", []))
        residuals = []
        query = np.asarray([float(x_field_mm), float(y_field_mm)], dtype=float)
        for cell, sample in samples.items():
            if cell in corner_set:
                continue
            field_xy = sample.get("field_mm")
            robot_xyz = sample.get("robot_mm")
            if not field_xy or len(field_xy) != 2 or not robot_xyz or len(robot_xyz) != 3:
                continue
            fx, fy = map(float, field_xy)
            fu = float(np.clip(fx / ((COLS - 1) * CELL_MM), 0.0, 1.0))
            fv = float(np.clip((fy - CELL_MM) / ((ROWS - 1) * CELL_MM), 0.0, 1.0))
            predicted = ((1-fu)*(1-fv)*np.asarray(c00, dtype=float)
                         + fu*(1-fv)*np.asarray(c10, dtype=float)
                         + (1-fu)*fv*np.asarray(c01, dtype=float)
                         + fu*fv*np.asarray(c11, dtype=float))
            residual = np.asarray(robot_xyz, dtype=float) - predicted
            distance = float(np.linalg.norm(query - np.asarray([fx, fy], dtype=float)))
            if distance < 1e-6:
                result = np.asarray(robot_xyz, dtype=float)
                residuals = []
                break
            residuals.append((distance, residual))
        if residuals:
            weights = np.asarray([1.0 / (distance ** 2) for distance, _ in residuals], dtype=float)
            correction = sum(weight * residual for weight, (_, residual) in zip(weights, residuals)) / float(weights.sum())
            result = result + correction

        if not np.all(np.isfinite(result)):
            raise RuntimeError("Некорректный результат интерполяции")
        return tuple(float(value) for value in result)

    def jog_manipulator(self, sender, app_data, user_data):
        axis, direction = user_data
        try:
            step = float(dpg.get_value("manipulator_jog_step"))
            if step <= 0:
                raise ValueError("Шаг перемещения должен быть больше нуля")
            pose = self._request_robot_pose()
            target = {key: float(pose[key]) for key in ("x", "y", "z")}
            target[axis] += direction * step
            feed = float(dpg.get_value("manipulator_jog_feed"))
            if feed <= 0:
                raise ValueError("Скорость должна быть больше нуля")
            ok = self.send_and_wait(f"MOVE {target['x']:.3f} {target['y']:.3f} {target['z']:.3f} {feed:.3f}", timeout=40)
            dpg.set_value("manipulator_status", "Перемещение выполнено" if ok else "Ошибка перемещения; проверьте терминал")
        except Exception as exc:
            dpg.set_value("manipulator_status", f"Ошибка: {exc}")

    def send_manipulator_action(self, sender=None, app_data=None, user_data=None):
        command, success_text = user_data
        ok = self.send_and_wait(command, timeout=40)
        dpg.set_value("manipulator_status", success_text if ok else f"Ошибка команды {command}; проверьте терминал")

    def refresh_manipulator_position(self, sender=None, app_data=None, user_data=None):
        try:
            pose = self._request_robot_pose()
            dpg.set_value("manipulator_position", f"X: {pose['x']:.2f} мм    Y: {pose['y']:.2f} мм    Z: {pose['z']:.2f} мм\nУглы: {pose['a0']:.2f}° / {pose['a1']:.2f}°")
        except Exception as exc:
            dpg.set_value("manipulator_status", f"Не удалось прочитать позицию: {exc}")

    def record_corner_calibration(self, sender=None, app_data=None, user_data=None):
        try:
            cell = dpg.get_value("calibration_cell").strip().upper()
            if not re.fullmatch(r"[АБВГДЕ][0-8]", cell):
                raise ValueError("Выберите клетку в диапазоне А0–Е8")
            corners = (f"{ROW_NAMES[0]}0", f"{ROW_NAMES[0]}{COLS-1}",
                       f"{ROW_NAMES[-1]}0", f"{ROW_NAMES[-1]}{COLS-1}")
            pose = self._request_robot_pose()
            data = self._active_calibration()
            data.setdefault("samples", {})[cell] = {
                "field_mm": [float(int(cell[1:]) * CELL_MM), float((ROW_NAMES.index(cell[0]) + 1) * CELL_MM)],
                "robot_mm": [float(pose["x"]), float(pose["y"]), float(pose["z"])],
                "joint_deg": [float(pose["a0"]), float(pose["a1"])],
                "timestamp": time.time()
            }
            data["valid"] = False
            data["transform"] = None
            self._save_active_calibration()
            saved = sorted(data["samples"].keys())
            self.update_calibration_height_display()
            corners_saved = sum(1 for corner in corners if corner in data["samples"])
            extra_saved = max(0, len(data["samples"]) - corners_saved)
            dpg.set_value("calibration_status", f"Записана точка {cell}: X={pose['x']:.2f}, Y={pose['y']:.2f}, Z={pose['z']:.2f} мм\nУгловых точек: {corners_saved}/4; дополнительных: {extra_saved}\nСохранённые клетки: {', '.join(saved)}")
        except Exception as exc:
            dpg.set_value("calibration_status", f"Ошибка записи точки: {exc}")

    def _cell_robot_target(self, cell, z_offset_mm=0.0, stack_step_mm=5.0,
                           stack_layers=0):
        """Вернуть XYZ центра клетки с поправкой рабочей высоты."""
        match = re.fullmatch(r"([АБВГДЕ])([0-8])", str(cell).strip().upper())
        if not match:
            raise ValueError("Клетка должна быть в диапазоне А0–Е8")
        row = ROW_NAMES.index(match.group(1))
        col = int(match.group(2))
        x, y, base_z = self.field_to_robot_calibrated(
            col * CELL_MM, (row + 1) * CELL_MM
        )
        return (float(x), float(y),
                float(base_z) + float(z_offset_mm) +
                int(stack_layers) * float(stack_step_mm))

    def _raise_travel_lower(self, x, y, target_z, safe_lift_mm, feed):
        """Строгая последовательность: поднять на месте → XY на безопасной Z → опустить."""
        lift, speed = float(safe_lift_mm), float(feed)
        if lift <= 0 or speed <= 0:
            raise ValueError("Безопасный подъём и скорость должны быть больше нуля")
        # Важно: сначала узнаём фактическую текущую позицию и поднимаемся
        # вертикально, не смещая XY.
        current = self._request_robot_pose()
        safe_z = max(float(current["z"]), float(target_z)) + lift
        if not self.send_and_wait(
            f"MOVE {current['x']:.3f} {current['y']:.3f} {safe_z:.3f} {speed:.3f}",
            timeout=45
        ):
            return False
        # Затем перемещаемся только по XY, сохраняя безопасную высоту.
        if not self.send_and_wait(
            f"MOVE {float(x):.3f} {float(y):.3f} {safe_z:.3f} {speed:.3f}",
            timeout=45
        ):
            return False
        # И только после этого опускаемся в целевую точку.
        return self.send_and_wait(
            f"MOVE {float(x):.3f} {float(y):.3f} {float(target_z):.3f} {speed:.3f}",
            timeout=45
        )

    def move_to_cell_calibrated(self, cell, safe_lift_mm=30.0, feed=20.0,
                                z_offset_mm=0.0, stack_step_mm=5.0,
                                stack_layers=0, height_mm=None):
        """Переместиться в центр клетки с заданной высотой.

        height_mm — высота относительно базовой поверхности клетки,
        полученной при калибровке. Положительное значение — выше поверхности,
        отрицательное — ниже. Если height_mm не задан, используется
        z_offset_mm для обратной совместимости со старыми скриптами.

        Пример: move_to_cell("А0", height_mm=12)
        """
        if height_mm is not None:
            z_offset_mm = float(height_mm)
        x, y, target_z = self._cell_robot_target(
            cell, z_offset_mm, stack_step_mm, stack_layers
        )
        return self._raise_travel_lower(x, y, target_z, safe_lift_mm, feed)

    def move_piece(self, from_cell, to_cell, safe_lift_mm=30.0, feed=20.0,
                   pick_z_offset_mm=0.0, place_z_offset_mm=0.0,
                   stack_step_mm=5.0, destination_layers=0,
                   use_magnet=True):
        """Перенести шашку между клетками.

        Последовательность: подняться над текущей точкой → к источнику → опустить;
        включить магнит; поднять → переехать к назначению → опустить;
        выключить магнит и поднять захват.
        Вызывается из GUI или Python-редактора: app.move_piece("А0", "Б1").
        """
        source = str(from_cell).strip().upper()
        destination = str(to_cell).strip().upper()
        if source == destination:
            raise ValueError("Исходная и конечная клетки совпадают")
        sx, sy, sz = self._cell_robot_target(source, pick_z_offset_mm)
        dx, dy, dz = self._cell_robot_target(
            destination, place_z_offset_mm, stack_step_mm, destination_layers
        )
        if not self._raise_travel_lower(sx, sy, sz, safe_lift_mm, feed):
            return False
        if use_magnet and not self.send_and_wait("GRAB", timeout=15):
            return False
        if not self._raise_travel_lower(dx, dy, dz, safe_lift_mm, feed):
            return False
        if use_magnet and not self.send_and_wait("RELEASE", timeout=15):
            return False
        # После отпускания поднимаемся вертикально над местом укладки.
        pose = self._request_robot_pose()
        final_safe_z = max(float(pose["z"]), dz) + float(safe_lift_mm)
        return self.send_and_wait(
            f"MOVE {pose['x']:.3f} {pose['y']:.3f} {final_safe_z:.3f} {float(feed):.3f}",
            timeout=45
        )

    def move_piece_from_gui(self, sender=None, app_data=None, user_data=None):
        try:
            src = dpg.get_value("piece_from_cell").strip().upper()
            dst = dpg.get_value("piece_to_cell").strip().upper()
            ok = self.move_piece(
                src, dst,
                safe_lift_mm=float(dpg.get_value("cell_safe_lift_mm")),
                feed=float(dpg.get_value("manipulator_jog_feed")),
                pick_z_offset_mm=float(dpg.get_value("cell_z_offset_mm")),
                place_z_offset_mm=float(dpg.get_value("cell_z_offset_mm")),
                stack_step_mm=float(dpg.get_value("cell_stack_step_mm")),
                destination_layers=int(dpg.get_value("cell_stack_layers"))
            )
            dpg.set_value("manipulator_status",
                          f"Шашка перенесена: {src} → {dst}" if ok else
                          f"Перенос {src} → {dst} прерван; проверьте терминал")
        except Exception as exc:
            dpg.set_value("manipulator_status", f"Ошибка переноса: {exc}")

    def move_to_selected_cell(self, sender=None, app_data=None, user_data=None):
        try:
            cell = dpg.get_value("cell_target_combo").strip().upper()
            ok = self.move_to_cell_calibrated(
                cell,
                safe_lift_mm=float(dpg.get_value("cell_safe_lift_mm")),
                feed=float(dpg.get_value("manipulator_jog_feed")),
                z_offset_mm=float(dpg.get_value("cell_z_offset_mm")),
                stack_step_mm=float(dpg.get_value("cell_stack_step_mm")),
                stack_layers=int(dpg.get_value("cell_stack_layers"))
            )
            dpg.set_value("manipulator_status", f"Манипулятор прибыл в центр клетки {cell}" if ok else f"Не удалось переместиться в {cell}; проверьте терминал")
        except Exception as exc:
            dpg.set_value("manipulator_status", f"Ошибка перехода к клетке: {exc}")

    def update_calibration_height_display(self):
        data = self._active_calibration()
        samples = data.get("samples", {})
        corners = (f"{ROW_NAMES[0]}0", f"{ROW_NAMES[0]}{COLS-1}",
                   f"{ROW_NAMES[-1]}0", f"{ROW_NAMES[-1]}{COLS-1}")
        lines = []
        for cell in corners:
            sample = samples.get(cell)
            if sample and len(sample.get("robot_mm", [])) >= 3:
                lines.append(f"{cell}: Z={sample['robot_mm'][2]:.2f} мм")
            else:
                lines.append(f"{cell}: не записана")
        dpg.set_value("calibration_height_values", "\n".join(lines))

    def reload_active_calibration(self, sender=None, app_data=None, user_data=None):
        loaded = self._load_calibration_file(self.calibration_mode)
        if self.calibration_mode == "static":
            self.static_calibration = loaded
        else:
            self.dynamic_calibration = loaded
        dpg.set_value("calibration_status", f"Загружен {self.calibration_mode}: {len(loaded.get('samples', {}))} точек; valid={loaded.get('valid')}")
        self.update_calibration_height_display()

    def clear_active_samples(self, sender=None, app_data=None, user_data=None):
        data = self._active_calibration()
        data["samples"] = {}
        data["transform"] = None
        data["valid"] = False
        data.pop("camera_samples", None)
        path = self._save_active_calibration()
        dpg.set_value("calibration_status", f"Точки очищены. Файл профиля: {path}")
        self.update_calibration_height_display()

    def show_save_manipulator_settings_dialog(self, sender=None, app_data=None, user_data=None):
        dpg.show_item("manipulator_save_dialog")

    def show_import_manipulator_settings_dialog(self, sender=None, app_data=None, user_data=None):
        dpg.show_item("manipulator_import_dialog")

    def save_manipulator_settings(self, sender=None, app_data=None, user_data=None):
        """Сохраняет параметры в выбранный пользователем JSON-файл."""
        path = app_data.get("file_path_name") if isinstance(app_data, dict) else None
        if not path:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manipulator_settings.json")
        if not path.lower().endswith(".json"):
            path += ".json"
        settings = {
            "version": 1,
            "jog_step_mm": float(dpg.get_value("manipulator_jog_step")),
            "feed_mm_s": float(dpg.get_value("manipulator_jog_feed")),
            "safe_lift_mm": float(dpg.get_value("cell_safe_lift_mm")),
            "z_offset_mm": float(dpg.get_value("cell_z_offset_mm")),
            "stack_step_mm": float(dpg.get_value("cell_stack_step_mm")),
            "stack_layers": int(dpg.get_value("cell_stack_layers")),
            "calibration_profile": "static"
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(settings, f, ensure_ascii=False, indent=2)
            dpg.set_value("manipulator_status", f"Настройки сохранены: {path}")
        except Exception as exc:
            dpg.set_value("manipulator_status", f"Не удалось сохранить настройки: {exc}")

    def load_manipulator_settings(self, path=None):
        """Загружает настройки необязательно: отсутствие JSON не мешает запуску."""
        if path is None:
            path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "manipulator_settings.json"
            )

        # Значения по умолчанию позволяют запустить приложение на чистой установке.
        defaults = {
            "step": 5.0,
            "feed": 20.0,
            "safe_lift": 30.0,
            "z_offset": 0.0,
            "stack_step": 5.0,
            "stack_layers": 0
        }
        self.manipulator_saved_settings = defaults.copy()

        if not os.path.isfile(path):
            print(
                f"Файл настроек не найден ({path}). "
                "Используются настройки по умолчанию."
            )
            return self.manipulator_saved_settings

        try:
            with open(path, "r", encoding="utf-8") as f:
                settings = json.load(f)

            values = {
                "step": float(settings.get("jog_step_mm", defaults["step"])),
                "feed": float(settings.get("feed_mm_s", defaults["feed"])),
                "safe_lift": float(settings.get("safe_lift_mm", defaults["safe_lift"])),
                "z_offset": float(settings.get("z_offset_mm", defaults["z_offset"])),
                "stack_step": float(settings.get("stack_step_mm", defaults["stack_step"])),
                "stack_layers": int(settings.get("stack_layers", defaults["stack_layers"]))
            }

            valid = (
                0.1 <= values["step"] <= 50.0
                and 1.0 <= values["feed"] <= 100.0
                and 1.0 <= values["safe_lift"] <= 100.0
                and -100.0 <= values["z_offset"] <= 100.0
                and -30.0 <= values["stack_step"] <= 30.0
                and 0 <= values["stack_layers"] <= 20
            )
            if not valid:
                raise ValueError("Значения настроек выходят за допустимые диапазоны")

            self.manipulator_saved_settings = values

        except Exception as exc:
            print(
                f"Не удалось загрузить настройки манипулятора из {path}: {exc}. "
                "Используются настройки по умолчанию."
            )
            self.manipulator_saved_settings = defaults.copy()

        return self.manipulator_saved_settings

    def import_manipulator_settings(self, sender=None, app_data=None, user_data=None):
        try:
            path = app_data.get("file_path_name") if isinstance(app_data, dict) else None
            if not path:
                path = dpg.get_value("manipulator_config_path").strip()
            if not path:
                raise ValueError("Файл не выбран")
            with open(path, "r", encoding="utf-8") as f:
                json.load(f)  # Проверяем, что файл содержит корректный JSON.
            self.load_manipulator_settings(path)
            saved = self.manipulator_saved_settings
            dpg.set_value("manipulator_jog_step", saved["step"])
            dpg.set_value("manipulator_jog_feed", saved["feed"])
            dpg.set_value("cell_safe_lift_mm", saved["safe_lift"])
            dpg.set_value("cell_z_offset_mm", saved["z_offset"])
            dpg.set_value("cell_stack_step_mm", saved["stack_step"])
            dpg.set_value("cell_stack_layers", saved["stack_layers"])
            dpg.set_value("manipulator_status", f"Настройки загружены из: {path}")
        except Exception as exc:
            dpg.set_value("manipulator_status", f"Ошибка импорта настроек: {exc}")

    def build_manipulator_tab(self):
        saved = getattr(self, "manipulator_saved_settings", {})
        step = saved.get("step", 5.0)
        feed = saved.get("feed", 20.0)
        safe_lift = saved.get("safe_lift", 30.0)
        z_offset = saved.get("z_offset", 0.0)
        stack_step = saved.get("stack_step", 5.0)
        stack_layers = saved.get("stack_layers", 0)
        with dpg.group(horizontal=True):
            # Слева — только калибровка поля.
            with dpg.child_window(width=410, height=790):
                dpg.add_text("Калибровка поля по углам и контрольным точкам", color=(255, 220, 0))
                dpg.add_text("Запишите четыре угла, затем при необходимости добавьте промежуточные клетки для уточнения геометрии поля.", wrap=375)
                calibration_cells = [f"{row}{col}" for row in ROW_NAMES for col in range(COLS)]
                dpg.add_combo(items=calibration_cells, default_value=f"{ROW_NAMES[0]}0", tag="calibration_cell", width=190, label="Клетка для записи")
                dpg.add_button(label="Записать текущую позицию", callback=self.record_corner_calibration, width=260)
                dpg.add_button(label="Проверить 4 точки и сохранить", callback=self.fit_and_save_calibration, width=260)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Загрузить профиль", callback=self.reload_active_calibration, width=145)
                    dpg.add_button(label="Сбросить точки", callback=self.clear_active_samples, width=145)
                dpg.add_text("Сначала обязательно запишите углы: А0, А8, Е0, Е8. Затем добавьте любые промежуточные клетки, например В4 или Б2. После этого нажмите «Проверить и сохранить».", wrap=375)
                dpg.add_text("Расчёт: билинейная модель по углам + плавная поправка по дополнительным контрольным точкам.", wrap=375)
                dpg.add_separator()
                dpg.add_text("Высота Z в угловых точках", color=(255, 220, 0))
                dpg.add_text("А0: не записана\nА8: не записана\nЕ0: не записана\nЕ8: не записана", tag="calibration_height_values", wrap=375)
                dpg.add_text("При калибровке поставьте кончик захвата почти вплотную к верхней поверхности шашки. Текущая Z будет сохранена как базовая высота.", wrap=375)
                dpg.add_text("Статус калибровки", color=(255, 220, 0))
                dpg.add_text("Ожидание калибровки", tag="calibration_status", wrap=375)
                self.update_calibration_height_display()
                active_calibration = self._active_calibration()
                if active_calibration.get("valid"):
                    dpg.set_value(
                        "calibration_status",
                        "Калибровка загружена. Манипулятор готов к работе после HOME."
                    )
                else:
                    dpg.set_value(
                        "calibration_status",
                        "Поле ещё не откалибровано. Приложение запущено в режиме настройки; "
                        "сначала запишите А0, А8, Е0, Е8 и сохраните калибровку."
                    )
            # Справа — панель ручного управления в стиле 3D-принтера.
            with dpg.child_window(width=-1, height=790):
                dpg.add_text("Управление манипулятором", color=(255, 220, 0))
                dpg.add_text("Перемещение по осям", color=(180, 210, 255))
                with dpg.group(horizontal=True):
                    dpg.add_text("Шаг, мм")
                    dpg.add_input_float(default_value=step, min_value=0.1, max_value=50.0, width=105, tag="manipulator_jog_step")
                    dpg.add_text("Скорость")
                    dpg.add_input_float(default_value=feed, min_value=1.0, max_value=100.0, width=105, tag="manipulator_jog_feed")
                with dpg.group(horizontal=True):
                    # XY-панель из трёх одинаковых строк: без Unicode-стрелок,
                    # которые отсутствуют в некоторых системных шрифтах.
                    with dpg.group():
                        with dpg.group(horizontal=True):
                            dpg.add_spacer(width=105)
                            dpg.add_button(label="Y+", width=105, height=58, callback=self.jog_manipulator, user_data=("y", 1))
                            dpg.add_spacer(width=105)
                        with dpg.group(horizontal=True):
                            dpg.add_button(label="X-", width=105, height=58, callback=self.jog_manipulator, user_data=("x", -1))
                            dpg.add_button(label="ЦЕНТР", width=105, height=58, enabled=False)
                            dpg.add_button(label="X+", width=105, height=58, callback=self.jog_manipulator, user_data=("x", 1))
                        with dpg.group(horizontal=True):
                            dpg.add_spacer(width=105)
                            dpg.add_button(label="Y-", width=105, height=58, callback=self.jog_manipulator, user_data=("y", -1))
                            dpg.add_spacer(width=105)
                    dpg.add_spacer(width=25)
                    with dpg.group():
                        dpg.add_text("Ось Z")
                        dpg.add_button(label="Z+", width=110, height=58, callback=self.jog_manipulator, user_data=("z", 1))
                        dpg.add_button(label="Z-", width=110, height=58, callback=self.jog_manipulator, user_data=("z", -1))
                dpg.add_separator()
                dpg.add_separator()
                dpg.add_text("Переход к клетке поля", color=(180, 210, 255))
                with dpg.group(horizontal=True):
                    dpg.add_combo(items=[f"{r}{c}" for r in ROW_NAMES for c in range(COLS)], default_value="А0", tag="cell_target_combo", width=120, label="Клетка")
                    dpg.add_button(label="Перейти в центр", callback=self.move_to_selected_cell, width=180, height=38)
                with dpg.group(horizontal=True):
                    dpg.add_input_float(label="Безопасный подъём Z, мм", default_value=safe_lift, min_value=1.0, max_value=100.0, width=190, tag="cell_safe_lift_mm")
                    dpg.add_input_float(label="Смещение рабочей Z, мм", default_value=z_offset, min_value=-100.0, max_value=100.0, width=190, tag="cell_z_offset_mm")
                with dpg.group(horizontal=True):
                    dpg.add_input_float(label="Высота одного слоя, мм", default_value=stack_step, min_value=-30.0, max_value=30.0, width=190, tag="cell_stack_step_mm")
                    dpg.add_input_int(label="Дополнительных слоёв", default_value=stack_layers, min_value=0, max_value=20, width=190, tag="cell_stack_layers")
                dpg.add_text("Базовая Z берётся из калибровки. Смещение корректирует касание, а количество слоёв × высота слоя задаёт уровень укладки. Знак зависит от направления оси Z — сначала проверьте на малом значении.", wrap=600)
                dpg.add_separator()
                dpg.add_text("Перенос шашки между клетками", color=(180, 210, 255))
                with dpg.group(horizontal=True):
                    dpg.add_combo(items=[f"{r}{c}" for r in ROW_NAMES for c in range(COLS)], default_value="А0", tag="piece_from_cell", width=120, label="Откуда")
                    dpg.add_text("→")
                    dpg.add_combo(items=[f"{r}{c}" for r in ROW_NAMES for c in range(COLS)], default_value="Б1", tag="piece_to_cell", width=120, label="Куда")
                    dpg.add_button(label="Перенести шашку", callback=self.move_piece_from_gui, width=180, height=38)
                dpg.add_text("Алгоритм: подняться вертикально → переместиться над клеткой → опуститься; захватить; повторить для клетки назначения; отпустить и подняться.", wrap=600)
                dpg.add_separator()
                dpg.add_text("Магнит / захват", color=(180, 210, 255))
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Включить магнит  ●", width=190, height=48, callback=self.send_manipulator_action, user_data=("GRAB", "Захват включён"))
                    dpg.add_button(label="Выключить магнит  ○", width=190, height=48, callback=self.send_manipulator_action, user_data=("RELEASE", "Захват выключен"))
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    dpg.add_button(label="HOME — ноль X", width=170, height=40, callback=self.send_manipulator_action, user_data=("HOME", "Ноль X найден"))
                    dpg.add_button(label="Обновить позицию", width=170, height=40, callback=self.refresh_manipulator_position)
                dpg.add_text("Позиция неизвестна", tag="manipulator_position", wrap=600)
                dpg.add_text("Готов к управлению", tag="manipulator_status", wrap=600)
                dpg.add_separator()
                dpg.add_text("Настройки управления", color=(255, 220, 0))
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Сохранить настройки…", callback=self.show_save_manipulator_settings_dialog, width=210, height=42)
                    dpg.add_button(label="Загрузить настройки…", callback=self.show_import_manipulator_settings_dialog, width=210, height=42)
                dpg.add_text("Сохранить — выберите папку и имя JSON-файла. Загрузить — выберите ранее сохранённый JSON. Текущие значения на экране заменятся значениями из файла.", wrap=600)
                with dpg.file_dialog(directory_selector=False, show=False, callback=self.save_manipulator_settings,
                                     tag="manipulator_save_dialog", width=700, height=420,
                                     default_filename="manipulator_settings.json"):
                    dpg.add_file_extension(".json", color=(120, 220, 120), custom_text="JSON")
                with dpg.file_dialog(directory_selector=False, show=False, callback=self.import_manipulator_settings,
                                     tag="manipulator_import_dialog", width=700, height=420):
                    dpg.add_file_extension(".json", color=(120, 220, 120), custom_text="JSON")
                dpg.add_text("Важно: перед движением выполните HOME. Проверяйте направление осей и свободный ход на малом шаге.", color=(255, 190, 100), wrap=600)

    def build_controls(self):

        dpg.add_text(
            "Источник видео",
            color=(255, 220, 0)
        )

        dpg.add_combo(
            items=["0", "1", "2", "3", "4"],
            default_value="0",
            label="Камера",
            tag="cam_idx",
            width=150
        )

        with dpg.group(horizontal=True):

            dpg.add_button(
                label="Старт",
                width=155,
                callback=self.start
            )

            dpg.add_button(
                label="Стоп",
                width=155,
                callback=self.stop
            )

        dpg.add_button(
            label="Сбросить стабилизацию",
            width=325,
            callback=self.reset_history
        )

        dpg.add_separator()

        dpg.add_text(
            "Распознавание цвета",
            color=(255, 220, 0)
        )

        dpg.add_slider_int(
            label="Порог насыщенности",
            default_value=65,
            min_value=0,
            max_value=255,
            tag="p_sat",
            width=190
        )

        dpg.add_slider_int(
            label="Минимальная яркость",
            default_value=45,
            min_value=0,
            max_value=255,
            tag="p_value",
            width=190
        )

        dpg.add_slider_float(
            label="Цветная площадь",
            default_value=0.13,
            min_value=0.01,
            max_value=0.80,
            tag="p_coverage",
            width=190,
            format="%.2f"
        )

        dpg.add_slider_float(
            label="Внутренний радиус",
            default_value=0.10,
            min_value=0.03,
            max_value=0.25,
            tag="p_inner",
            width=190,
            format="%.2f"
        )

        dpg.add_slider_float(
            label="Внешний радиус",
            default_value=0.31,
            min_value=0.15,
            max_value=0.45,
            tag="p_outer",
            width=190,
            format="%.2f"
        )

        dpg.add_separator()

        dpg.add_text(
            "Выбор цветов шашек",
            color=(255, 220, 0)
        )

        dpg.add_slider_int(
            label="Допуск оттенка",
            min_value=1,
            max_value=25,
            default_value=8,
            tag="hue_tolerance",
            width=260
        )

        with dpg.group(tag="color_profiles_group"):
            for color_name, key in COLOR_PROFILE_KEYS.items():

                rgb = self.color_rgb[color_name]

                with dpg.collapsing_header(
                    label=color_name,
                    default_open=(color_name == "Красный")
                ):

                    dpg.add_color_picker(
                        label="Эталонный цвет",
                        tag=f"picker_{key}",
                        default_value=[
                            rgb[0],
                            rgb[1],
                            rgb[2],
                            255
                        ],
                        no_alpha=True,
                        width=260,
                        callback=self.on_color_picker,
                        user_data=color_name
                    )

                    dpg.add_button(
                        label=f"Пипетка: взять с камеры##{key}",
                        width=260,
                        callback=self.arm_eyedropper,
                        user_data=color_name
                    )

        dpg.add_separator()
        dpg.add_text("Добавить собственный цвет", color=(100, 220, 140))
        dpg.add_input_text(
            label="Название",
            tag="new_color_name",
            width=250,
            hint="Например: Бирюзовый"
        )
        dpg.add_color_picker(
            label="Новый цвет",
            tag="new_color_picker",
            default_value=[40, 190, 170, 255],
            no_alpha=True,
            width=260
        )
        dpg.add_button(
            label="＋ Добавить цвет",
            width=260,
            callback=self.add_custom_color
        )
        dpg.add_text(
            "Новые цвета появятся в списке распознавания ниже.",
            wrap=300
        )

        dpg.add_button(
            label="Сбросить цвета по умолчанию",
            width=325,
            callback=self.reset_hsv_profiles
        )

        dpg.add_separator()

        dpg.add_text(
            "Отображение",
            color=(255, 220, 0)
        )

        dpg.add_checkbox(
            label="Сетка поля",
            default_value=True,
            tag="show_grid"
        )

        dpg.add_checkbox(
            label="Доля цветных пикселей",
            default_value=False,
            tag="show_coverage"
        )

        dpg.add_separator()

        dpg.add_text(
            "Статистика",
            color=(255, 220, 0)
        )

        dpg.add_text("FPS: -", tag="stat_fps")
        dpg.add_text("Маркеры: -", tag="stat_markers")
        dpg.add_text("Всего шашек: 0", tag="stat_total")
        dpg.add_text("Состояние: -", tag="stat_status")

        dpg.add_text(
            "По цветам:",
            color=(255, 220, 0)
        )

        dpg.add_text(
            "Пока нет обнаружений",
            tag="stat_colors",
            wrap=325
        )

        dpg.add_separator()

        dpg.add_text("Поле камеры (6×9)")

        with dpg.child_window(
            height=260,
            width=335,
            border=True
        ):

            dpg.add_text(
                "Нет обнаруженных шашек",
                tag="detections_text",
                wrap=315
            )

    # ========================================================
    # ТЕРМИНАЛ
    # ========================================================

    def build_terminal(self):

        dpg.add_text("COM-порт")

        with dpg.group(horizontal=True):

            dpg.add_combo(
                items=[],
                width=180,
                tag="serial_port"
            )

            dpg.add_button(
                label="Обновить",
                callback=self.refresh_serial_ports
            )

        dpg.add_text("Скорость передачи")

        dpg.add_combo(
            items=[
                "9600",
                "19200",
                "38400",
                "57600",
                "115200"
            ],
            default_value="115200",
            width=180,
            tag="serial_baud"
        )

        with dpg.group(horizontal=True):

            dpg.add_button(
                label="Подключить",
                callback=self.connect_serial
            )

            dpg.add_button(
                label="Отключить",
                callback=self.disconnect_serial
            )

        dpg.add_separator()

        dpg.add_input_text(
            label="Команда",
            tag="serial_command",
            width=400,
            on_enter=True,
            callback=self.send_serial_command
        )

        with dpg.group(horizontal=True):

            dpg.add_button(
                label="Отправить",
                callback=self.send_serial_command
            )

            dpg.add_button(
                label="Очистить терминал",
                callback=self.clear_serial_terminal
            )

        dpg.add_separator()

        dpg.add_text("Приём и передача данных")

        # Отдельное прокручиваемое окно: Dear PyGui управляет прокруткой
        # контейнера, а не многострочного input_text.
        with dpg.child_window(
            tag="serial_output",
            width=-1,
            height=500,
            border=True,
            horizontal_scrollbar=True
        ):
            dpg.add_text(
                "",
                tag="serial_output_text",
                wrap=0
            )

        self.refresh_serial_ports()

    def refresh_serial_ports(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        ports = [
            port.device
            for port in serial.tools.list_ports.comports()
        ]

        dpg.configure_item(
            "serial_port",
            items=ports
        )

        if ports:
            dpg.set_value(
                "serial_port",
                ports[0]
            )

    def connect_serial(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        if self.serial_connection and self.serial_connection.is_open:
            self.add_serial_output("Уже подключено")
            return

        port = dpg.get_value("serial_port")
        baud = int(dpg.get_value("serial_baud"))

        if not port:
            self.add_serial_output(
                "Ошибка: COM-порт не выбран"
            )
            return

        try:

            self.serial_connection = serial.Serial(
                port,
                baudrate=baud,
                timeout=0.1
            )

            self.serial_running = True

            self.serial_thread = threading.Thread(
                target=self.serial_reader,
                daemon=True
            )

            self.serial_thread.start()

            self.add_serial_output(
                f"Подключено: {port}, {baud}"
            )

        except Exception as error:

            self.serial_connection = None

            self.add_serial_output(
                f"Ошибка подключения: {error}"
            )


    def serial_reader(self):

        while self.serial_running:

            connection = self.serial_connection

            if connection is None:
                break

            try:
                if connection.in_waiting:
                    data = connection.readline().decode(
                        "utf-8",
                        errors="replace"
                    ).strip()

                    if not data:
                        continue

                    # Передаём ВСЕ полученные сообщения в терминал
                    self.serial_queue.put(data)

                    # Телеметрия GETPOS: POS:x,y,z,a0,a1
                    if data.startswith("POS:"):
                        try:
                            values = [float(v) for v in data[4:].split(",")]
                            if len(values) == 5 and all(np.isfinite(values)):
                                self.robot_pose = dict(zip(("x", "y", "z", "a0", "a1"), values))
                                self.robot_pose_event.set()
                        except Exception:
                            pass

                    # Ответы о завершении команд обрабатываем отдельно
                    if data.startswith("OK:") or data.startswith("ERROR:"):
                        self.last_command_response = data
                        self.command_done.set()

            except Exception as error:
                self.serial_queue.put(
                    f"Ошибка чтения: {error}"
                )
                break

            time.sleep(0.005)


    def add_command_history(self, command):

        command = command.strip()

        if not command:
            return

        if (
            self.command_history
            and self.command_history[-1] == command
        ):

            self.history_index = len(self.command_history)
            return

        self.command_history.append(command)

        if len(self.command_history) > self.history_limit:
            self.command_history.pop(0)

        self.history_index = len(self.command_history)

    def serial_history_up(self, sender, app_data):

        if not dpg.is_item_focused("serial_command"):
            return

        if not self.command_history:
            return

        if self.history_index == len(self.command_history):

            self.history_draft = dpg.get_value(
                "serial_command"
            )

        if self.history_index > 0:
            self.history_index -= 1

        dpg.set_value(
            "serial_command",
            self.command_history[self.history_index]
        )

    def serial_history_down(self, sender, app_data):

        if not dpg.is_item_focused("serial_command"):
            return

        if not self.command_history:
            return

        if self.history_index < len(self.command_history):
            self.history_index += 1

        if self.history_index == len(self.command_history):

            dpg.set_value(
                "serial_command",
                self.history_draft
            )

        else:

            dpg.set_value(
                "serial_command",
                self.command_history[self.history_index]
            )

    def send_serial_command(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        command = dpg.get_value(
            "serial_command"
        ).strip()

        if not command:
            return

        if command.lower() == "help":

            help_text = """
Доступные команды:

help                 - список команд
MOVE x y z           - перемещение
LINK angle0 angle1   - углы звеньев
AXIS0 angle          - поворот оси 0
AXIS1 angle          - поворот оси 1
MOVEX x [feed]       - движение только по X (Y и Z без изменений)
GRAB                 - захватить объект
RELEASE              - отпустить объект
TOGGLE               - переключить состояние
HOME / CALIB         - поиск нуля линейной оси X по концевику
LED_ON               - включить светодиод
LED_OFF              - выключить светодиод
MAGNET               - непрерывный вывод углов датчиков
STOPMAGNET           - остановить вывод углов датчиков
"""

            self.add_serial_output(help_text)

            dpg.set_value(
                "serial_command",
                ""
            )

            return

        if (
            not self.serial_connection
            or not self.serial_connection.is_open
        ):

            self.add_serial_output(
                "Ошибка: нет подключения"
            )

            return

        try:

            self.serial_connection.write(
                (command + "\n").encode("utf-8")
            )

            self.add_command_history(command)

            self.add_serial_output(
                f"> {command}"
            )

            dpg.set_value(
                "serial_command",
                ""
            )

            self.history_draft = ""

        except Exception as error:

            self.add_serial_output(
                f"Ошибка отправки: {error}"
            )

    def clear_serial_terminal(self, sender=None, app_data=None, user_data=None):
        self.serial_terminal_text = ""
        self.serial_autoscroll_pending = True
        if dpg.does_item_exist("serial_output_text"):
            dpg.set_value("serial_output_text", "")

    def add_serial_output(self, message):
        if not dpg.does_item_exist("serial_output_text"):
            return

        self.serial_terminal_text += str(message) + "\n"
        # Ограничиваем историю, чтобы длительный поток не раздувал память.
        lines = self.serial_terminal_text.splitlines(keepends=True)
        if len(lines) > 5000:
            self.serial_terminal_text = "".join(lines[-5000:])

        dpg.set_value("serial_output_text", self.serial_terminal_text)
        self.serial_autoscroll_pending = True

    def disconnect_serial(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        self.serial_running = False

        connection = self.serial_connection
        self.serial_connection = None

        if connection:

            try:
                connection.close()
            except Exception:
                pass

        self.add_serial_output("Отключено")

    # ========================================================
    # ОБЩАЯ ОТПРАВКА КОМАНД
    # ========================================================

    def send_algorithm_command(self, command):

        if (
            not self.serial_connection
            or not self.serial_connection.is_open
        ):

            self.add_serial_output(
                "Ошибка: сначала подключите COM-порт"
            )

            return False

        try:

            self.serial_connection.write(
                (command.strip() + "\n").encode("utf-8")
            )

            self.add_serial_output(
                f"> {command}"
            )

            return True

        except Exception as error:

            self.add_serial_output(
                f"Ошибка отправки: {error}"
            )

            return False

    def execute_algorithm(self, commands):

        if not commands:
            self.add_serial_output(
                "Алгоритм пуст"
            )
            return

        if (
            not self.serial_connection
            or not self.serial_connection.is_open
        ):

            self.add_serial_output(
                "Ошибка: сначала подключите COM-порт"
            )

            return

        self.add_serial_output(
            f"Запуск алгоритма: {len(commands)} команд"
        )

        for command in commands:

            if not self.send_and_wait(command):
                self.add_serial_output(
                    "Алгоритм остановлен"
                )
                return

        self.add_serial_output(
            "Все команды выполнены"
        )

        self.add_serial_output(
            "Отправка алгоритма завершена"
        )

    # ========================================================
    # ТЕКСТОВЫЙ РЕДАКТОР
    # ========================================================

    def build_text_editor(self):

        dpg.add_text(
            "Текстовый редактор алгоритмов",
            color=(255, 220, 0)
        )

        dpg.add_text(
            "Одна команда на строку. Строки с # считаются комментариями."
        )

        dpg.add_input_text(
            tag="algorithm_text",
            multiline=True,
            width=-1,
            height=550,
            default_value=""
        )

        with dpg.group(horizontal=True):

            dpg.add_button(
                label="Запустить алгоритм",
                width=200,
                callback=self.run_text_algorithm
            )

            dpg.add_button(
                label="Очистить",
                width=120,
                callback=lambda: dpg.set_value(
                    "algorithm_text",
                    ""
                )
            )


        dpg.add_separator()

        dpg.add_text(
            "Поддерживаемые команды:",
            color=(255, 220, 0)
        )

        dpg.add_text(
            "MOVE x y z\n"
            "LINK angle0 angle1\n"
            "AXIS0 angle\n"
            "GRAB\n"
            "RELEASE\n"
            "TOGGLE\n"
            "CALIB\n"
            "LED_ON\n"
            "LED_OFF"
        )

    def parse_algorithm(self, text):

        commands = []

        allowed = {
            "GRAB": 0,
            "RELEASE": 0,
            "TOGGLE": 0,
            "CALIB": 0,
            "LED_ON": 0,
            "LED_OFF": 0,
            "MOVE": 3,
            "LINK": 2,
            "AXIS0": 1
        }

        for line_number, line in enumerate(
            text.splitlines(),
            start=1
        ):

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            command = parts[0].upper()
            args = parts[1:]

            if command not in allowed:

                raise ValueError(
                    f"Строка {line_number}: "
                    f"неизвестная команда {command}"
                )

            expected = allowed[command]

            if len(args) != expected:

                raise ValueError(
                    f"Строка {line_number}: "
                    f"команда {command} ожидает "
                    f"{expected} параметров, "
                    f"получено {len(args)}"
                )

            if expected:

                try:

                    numbers = [
                        float(value)
                        for value in args
                    ]

                except ValueError:

                    raise ValueError(
                        f"Строка {line_number}: "
                        f"параметры должны быть числами"
                    )

                if not all(
                    np.isfinite(value)
                    for value in numbers
                ):

                    raise ValueError(
                        f"Строка {line_number}: "
                        f"недопустимое числовое значение"
                    )

                command_line = (
                    command + " " +
                    " ".join(
                        f"{value:g}"
                        for value in numbers
                    )
                )

            else:

                command_line = command

            commands.append(command_line)

        return commands

    def run_text_algorithm(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        text = dpg.get_value(
            "algorithm_text"
        )

        try:

            commands = self.parse_algorithm(text)

        except ValueError as error:

            self.add_serial_output(
                f"Ошибка алгоритма: {error}"
            )

            return

        self.execute_algorithm(commands)

    # ========================================================
    # НОДОВЫЙ РЕДАКТОР
    # ========================================================

    def build_node_editor(self):

        self.algorithm_port_alias.clear()
        self.algorithm_nodes.clear()
        self.algorithm_output_to_node.clear()
        self.algorithm_input_to_node.clear()
        self.algorithm_links.clear()
        self.algorithm_link_items.clear()
        self.algorithm_node_count = 0

        with dpg.group():

            dpg.add_text(
                "Нодовый редактор алгоритмов",
                color=(100, 200, 255)
            )

            dpg.add_text(
                "Соединяй выход предыдущего узла "
                "со входом следующего."
            )

            with dpg.group(horizontal=True):

                for command in [
                    "MOVE", "LINK", "AXIS0",
                    "GRAB", "RELEASE"
                ]:

                    dpg.add_button(
                        label=command,
                        callback=lambda s, a, u: self.add_algorithm_node(u),
                        user_data=command
                    )

            with dpg.group(horizontal=True):

                for command in [
                    "TOGGLE", "CALIB",
                    "LED_ON", "LED_OFF"
                ]:

                    dpg.add_button(
                        label=command,
                        callback=lambda s, a, u: self.add_algorithm_node(u),
                        user_data=command
                    )

            with dpg.group(horizontal=True):

                dpg.add_button(
                    label="Очистить связи",
                    callback=self.clear_algorithm_links
                )

                dpg.add_button(
                    label="Выполнить алгоритм",
                    callback=self.run_visual_algorithm
                )

            dpg.add_spacer(height=5)

            with dpg.node_editor(
                tag="algorithm_node_editor",
                callback=self.algorithm_link_callback,
                delink_callback=self.algorithm_delink_callback,
                minimap=True,
                minimap_location=dpg.mvNodeMiniMap_Location_BottomRight
            ):

                with dpg.node(
                    label="START",
                    tag="algorithm_start_node",
                    pos=(50, 200)
                ):

                    with dpg.node_attribute(
                        tag="algorithm_start_output",
                        attribute_type=dpg.mvNode_Attr_Output
                    ):

                        dpg.add_text("Начало алгоритма")

            self.algorithm_output_to_node[
                "algorithm_start_output"
            ] = "algorithm_start_node"

            self.algorithm_port_alias[
                dpg.get_alias_id("algorithm_start_output")
            ] = "algorithm_start_output"

        with dpg.group(horizontal=True):

            dpg.add_button(
                label="VARIABLE",
                callback=lambda: self.add_algorithm_node("VARIABLE")
            )

            dpg.add_button(
                label="IF",
                callback=lambda: self.add_algorithm_node("IF")
            )

            dpg.add_button(
                label="ELSE",
                callback=lambda: self.add_algorithm_node("ELSE")
            )

    
    def add_algorithm_node(self, command, parameters=None):

        if parameters is None:
            parameters = {}

        self.algorithm_node_count += 1

        node_id = f"algorithm_node_{self.algorithm_node_count}"
        input_id = f"{node_id}_input"

        x = 250 + ((self.algorithm_node_count - 1) % 4) * 220
        y = 80 + ((self.algorithm_node_count - 1) // 4) * 220

        outputs = []

        with dpg.node(
            label=command,
            tag=node_id,
            parent="algorithm_node_editor",
            pos=(x, y)
        ):

            # Вход
            with dpg.node_attribute(
                tag=input_id,
                attribute_type=dpg.mvNode_Attr_Input
            ):
                dpg.add_text("Вход")

            # Переменная
            if command == "VARIABLE":

                with dpg.node_attribute(
                    attribute_type=dpg.mvNode_Attr_Static
                ):

                    dpg.add_input_text(
                        label="Имя",
                        tag=f"{node_id}_name",
                        default_value=parameters.get("name", "speed"),
                        width=130
                    )

                    dpg.add_input_float(
                        label="Значение",
                        tag=f"{node_id}_value",
                        default_value=float(parameters.get("value", 100)),
                        width=130
                    )

            # Условие IF
            elif command == "IF":

                with dpg.node_attribute(
                    attribute_type=dpg.mvNode_Attr_Static
                ):

                    dpg.add_input_text(
                        label="Левое значение",
                        tag=f"{node_id}_left",
                        default_value=parameters.get("left", "speed"),
                        width=130
                    )

                    dpg.add_combo(
                        items=[">", "<", "==", "!=", ">=", "<="],
                        default_value=parameters.get("operator", ">"),
                        tag=f"{node_id}_operator",
                        width=130
                    )

                    dpg.add_input_text(
                        label="Правое значение",
                        tag=f"{node_id}_right",
                        default_value=parameters.get("right", "50"),
                        width=130
                    )

                # Два выхода условия
                true_output = f"{node_id}_true"
                false_output = f"{node_id}_false"

                with dpg.node_attribute(
                    tag=true_output,
                    attribute_type=dpg.mvNode_Attr_Output
                ):
                    dpg.add_text("TRUE")

                with dpg.node_attribute(
                    tag=false_output,
                    attribute_type=dpg.mvNode_Attr_Output
                ):
                    dpg.add_text("FALSE")

                outputs = [true_output, false_output]

            # Остальные команды
            elif command in ("MOVE", "LINK", "AXIS0"):

                with dpg.node_attribute(
                    attribute_type=dpg.mvNode_Attr_Static
                ):

                    if command == "MOVE":

                        for axis, default in [
                            ("x", 100),
                            ("y", 50),
                            ("z", 30)
                        ]:

                            dpg.add_input_float(
                                label=axis.upper(),
                                tag=f"{node_id}_{axis}",
                                default_value=float(
                                    parameters.get(axis, default)
                                ),
                                width=130
                            )

                    elif command == "LINK":

                        for axis, default in [
                            ("angle0", 90),
                            ("angle1", 90)
                        ]:

                            dpg.add_input_float(
                                label=axis,
                                tag=f"{node_id}_{axis}",
                                default_value=float(
                                    parameters.get(axis, default)
                                ),
                                width=130
                            )

                    elif command == "AXIS0":

                        dpg.add_input_float(
                            label="Угол",
                            tag=f"{node_id}_angle",
                            default_value=float(
                                parameters.get("angle", 90)
                            ),
                            width=130
                        )

            # Обычный выход
            if command != "IF":

                output_id = f"{node_id}_output"

                with dpg.node_attribute(
                    tag=output_id,
                    attribute_type=dpg.mvNode_Attr_Output
                ):
                    dpg.add_text(
                        "Далее" if command != "ELSE" else "Ветка ELSE"
                    )

                outputs = [output_id]

        # Сохраняем информацию о ноде
        self.algorithm_nodes[node_id] = {
            "command": command,
            "input": input_id,
            "outputs": outputs
        }

        self.algorithm_input_to_node[input_id] = node_id

        self.algorithm_port_alias[
            dpg.get_alias_id(input_id)
        ] = input_id

        for output_id in outputs:

            self.algorithm_output_to_node[output_id] = node_id

            self.algorithm_port_alias[
                dpg.get_alias_id(output_id)
            ] = output_id

        return node_id


    def add_move_node(self):
        self.add_algorithm_node("MOVE")

    def add_link_node(self):
        self.add_algorithm_node("LINK")

    def add_axis_node(self):
        self.add_algorithm_node("AXIS0")

    def add_grab_node(self):
        self.add_algorithm_node("GRAB")

    def add_release_node(self):
        self.add_algorithm_node("RELEASE")

    def add_led_on_node(self):
        self.add_algorithm_node("LED_ON")

    def add_led_off_node(self):
        self.add_algorithm_node("LED_OFF")

    def add_toggle_node(self):
        self.add_algorithm_node("TOGGLE")

    def add_calib_node(self):
        self.add_algorithm_node("CALIB")

    def algorithm_link_callback(self, sender, app_data):

        print("\n========== NODE LINK ==========")
        print("SENDER:", sender)
        print("APP_DATA:", repr(app_data))

        if not isinstance(app_data, (tuple, list)) or len(app_data) != 2:
            print("ERROR: unexpected app_data format")
            return

        # Получаем числовые ID портов от DearPyGui
        first_id, second_id = app_data

        # Преобразуем числовые ID в строковые алиасы
        first = self.algorithm_port_alias.get(first_id)
        second = self.algorithm_port_alias.get(second_id)

        print("RESOLVED PORTS:", first, second)

        # Проверяем, удалось ли определить оба порта
        if first is None or second is None:
            print("ERROR: port alias not found")
            print("KNOWN ALIASES:", self.algorithm_port_alias)

            self.add_serial_output(
                f"Не удалось определить порты связи: {app_data!r}"
            )
            return

        # Определяем, где выход, а где вход
        if first in self.algorithm_output_to_node:
            output_attr = first
            input_attr = second

        elif second in self.algorithm_output_to_node:
            output_attr = second
            input_attr = first

        else:
            print("ERROR: no output port found:", first, second)

            self.add_serial_output(
                "Не найден выходной порт"
            )
            return

        # Проверяем существование входного порта
        if input_attr not in self.algorithm_input_to_node:
            print("ERROR: no input port found:", input_attr)

            self.add_serial_output(
                f"Не найден входной порт: {input_attr}"
            )
            return

        # Получаем имена узлов
        output_node = self.algorithm_output_to_node[output_attr]
        input_node = self.algorithm_input_to_node[input_attr]

        # Запрещаем соединение узла с самим собой
        if output_node == input_node:
            self.add_serial_output(
                "Нельзя соединить узел сам с собой"
            )
            return

        # Проверяем, не занят ли вход или выход
        for link in self.algorithm_links:

            if link["input"] == input_attr:
                self.add_serial_output(
                    "Этот вход уже соединён"
                )
                return

            if link["output"] == output_attr:
                self.add_serial_output(
                    "Этот выход уже соединён"
                )
                return

        # Создаём визуальную связь
        try:
            link_id = dpg.add_node_link(
                output_attr,
                input_attr,
                parent=sender
            )

        except Exception as error:
            print("ERROR creating node link:", repr(error))

            self.add_serial_output(
                f"Ошибка создания связи: {error}"
            )
            return

        # Сохраняем связь
        self.algorithm_links.append({
            "output": output_attr,
            "input": input_attr,
            "item": link_id
        })

        self.algorithm_link_items.append(link_id)

        print(
            "LINK CREATED:",
            output_node,
            "->",
            input_node
        )

        print("LINK ID:", link_id)

        self.add_serial_output(
            f"Связь создана: {output_node} -> {input_node}"
        )

    def algorithm_delink_callback(self, sender, app_data):

            print("\n========== NODE DELINK ==========")
            print("SENDER:", sender)
            print("APP_DATA:", repr(app_data))
            print("CURRENT LINKS:", self.algorithm_links)

            link_to_delete = None

            for link in self.algorithm_links:
                if str(link["item"]) == str(app_data):
                    link_to_delete = link
                    break

            if link_to_delete is None:
                print("LINK NOT FOUND:", app_data)
                return

            self.algorithm_links.remove(link_to_delete)

            link_id = link_to_delete["item"]

            if link_id in self.algorithm_link_items:
                self.algorithm_link_items.remove(link_id)

            print(
                "LINK REMOVED:",
                link_to_delete["output"],
                "->",
                link_to_delete["input"]
            )

            self.add_serial_output(
                "Связь успешно удалена"
            )

    def delete_selected_algorithm_links(self):

        try:
            selected_links = dpg.get_selected_links(
                "algorithm_node_editor"
            )

            print("SELECTED LINKS:", repr(selected_links))

            if not selected_links:
                return

            for selected_id in selected_links:

                link_to_delete = None

                for link in self.algorithm_links:
                    if link["item"] == selected_id:
                        link_to_delete = link
                        break

                if link_to_delete is None:
                    print("LINK NOT FOUND:", selected_id)
                    continue

                # Удаляем визуальную связь
                if dpg.does_item_exist(selected_id):
                    dpg.delete_item(selected_id)

                # Удаляем запись о связи
                self.algorithm_links.remove(link_to_delete)

                if selected_id in self.algorithm_link_items:
                    self.algorithm_link_items.remove(selected_id)

                print(
                    "LINK DELETED:",
                    link_to_delete["output"],
                    "->",
                    link_to_delete["input"]
                )

                self.add_serial_output("Связь удалена")

            # Сбрасываем выделение
            dpg.clear_selected_links(
                "algorithm_node_editor"
            )

        except Exception as error:
            print(
                "DELETE SELECTED LINKS ERROR:",
                repr(error)
            )

    def clear_algorithm_links(
    self,
    sender=None,
    app_data=None,
    user_data=None
):
        deleted_count = 0
        for link in list(self.algorithm_links):
            link_id = link["item"]
            if dpg.does_item_exist(link_id):
                dpg.delete_item(link_id)
                deleted_count += 1

        self.algorithm_links.clear()
        self.algorithm_link_items.clear()
        self.add_serial_output(
            f"Все связи удалены. Удалено: {deleted_count}"
        )

        print("ALL NODE LINKS CLEARED")

    def get_visual_algorithm(self):

        # Карта переходов между портами
        next_node = {}

        for link in self.algorithm_links:
            next_node[link["output"]] = link["input"]

        current_output = "algorithm_start_output"

        commands = []
        variables = {}
        visited = set()

        def get_value(value):

            value = str(value).strip()

            # Если значение совпадает с именем переменной
            if value in variables:
                return variables[value]

            # Иначе пробуем прочитать число
            try:
                number = float(value)

                if not np.isfinite(number):
                    raise ValueError("Недопустимое число")

                return number

            except ValueError:
                raise ValueError(
                    f"Неизвестная переменная или число: {value}"
                )

        while current_output in next_node:

            input_attr = next_node[current_output]

            node_id = self.algorithm_input_to_node.get(input_attr)

            if node_id is None:
                raise ValueError("Не удалось определить следующую ноду")

            if node_id in visited:
                raise ValueError("Обнаружен цикл в алгоритме")

            visited.add(node_id)

            node_data = self.algorithm_nodes[node_id]
            command = node_data["command"]

            # ==============================================
            # VARIABLE
            # ==============================================

            if command == "VARIABLE":

                name = dpg.get_value(f"{node_id}_name").strip()
                value = dpg.get_value(f"{node_id}_value")

                if not name.isidentifier():
                    raise ValueError(
                        f"Некорректное имя переменной: {name}"
                    )

                if not np.isfinite(value):
                    raise ValueError(
                        f"Некорректное значение переменной: {name}"
                    )

                variables[name] = float(value)

                self.add_serial_output(
                    f"Переменная {name} = {value:g}"
                )

            # ==============================================
            # IF
            # ==============================================

            elif command == "IF":

                left_text = dpg.get_value(
                    f"{node_id}_left"
                )

                right_text = dpg.get_value(
                    f"{node_id}_right"
                )

                operator = dpg.get_value(
                    f"{node_id}_operator"
                )

                left = get_value(left_text)
                right = get_value(right_text)

                conditions = {
                    ">": left > right,
                    "<": left < right,
                    "==": left == right,
                    "!=": left != right,
                    ">=": left >= right,
                    "<=": left <= right
                }

                if operator not in conditions:
                    raise ValueError(
                        f"Неизвестное условие: {operator}"
                    )

                result = conditions[operator]

                self.add_serial_output(
                    f"IF: {left} {operator} {right} = {result}"
                )

                if result:
                    current_output = node_data["outputs"][0]
                else:
                    current_output = node_data["outputs"][1]

                continue

            # ==============================================
            # ELSE
            # ==============================================

            elif command == "ELSE":

                self.add_serial_output(
                    "Выполняется ветка ELSE"
                )

            # ==============================================
            # MOVE
            # ==============================================

            elif command == "MOVE":

                x = dpg.get_value(f"{node_id}_x")
                y = dpg.get_value(f"{node_id}_y")
                z = dpg.get_value(f"{node_id}_z")

                values = [x, y, z]

                if not all(np.isfinite(v) for v in values):
                    raise ValueError("Некорректные параметры MOVE")

                commands.append(
                    f"MOVE {x:g} {y:g} {z:g}"
                )

            # ==============================================
            # LINK
            # ==============================================

            elif command == "LINK":

                angle0 = dpg.get_value(
                    f"{node_id}_angle0"
                )

                angle1 = dpg.get_value(
                    f"{node_id}_angle1"
                )

                if not all(
                    np.isfinite(v)
                    for v in [angle0, angle1]
                ):
                    raise ValueError("Некорректные параметры LINK")

                commands.append(
                    f"LINK {angle0:g} {angle1:g}"
                )

            # ==============================================
            # AXIS0
            # ==============================================

            elif command == "AXIS0":

                angle = dpg.get_value(
                    f"{node_id}_angle"
                )

                if not np.isfinite(angle):
                    raise ValueError("Некорректный угол AXIS0")

                commands.append(
                    f"AXIS0 {angle:g}"
                )

            # ==============================================
            # ОСТАЛЬНЫЕ КОМАНДЫ
            # ==============================================

            else:

                commands.append(command)

            # Переход к следующей ноде
            current_output = node_data["outputs"][0]

        if not visited:
            raise ValueError(
                "Нет соединённого с началом алгоритма блока"
            )

        return commands

    def run_visual_algorithm(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        try:
            commands = self.get_visual_algorithm()

        except Exception as error:
            self.add_serial_output(
                f"Ошибка нодового алгоритма: {error}"
            )
            return

        if not commands:
            self.add_serial_output(
                "Алгоритм выполнен: команды для манипулятора отсутствуют"
            )
            return

        self.execute_algorithm(commands)

    # ========================================================
    # ПИПЕТКА
    # ========================================================

    def draw_eyedropper_cursor(self, image):

        if (
            self.eyedropper_color is None
            or not dpg.does_item_exist("frame_image")
        ):
            return image

        mouse_x, mouse_y = dpg.get_mouse_pos(
            local=False
        )

        image_x, image_y = dpg.get_item_rect_min(
            "frame_image"
        )

        image_w, image_h = dpg.get_item_rect_size(
            "frame_image"
        )

        if image_w <= 0 or image_h <= 0:
            return image

        if not (
            image_x <= mouse_x < image_x + image_w
            and image_y <= mouse_y < image_y + image_h
        ):
            return image

        px = int(
            (mouse_x - image_x) * TEX_W / image_w
        )

        py = int(
            (mouse_y - image_y) * TEX_H / image_h
        )

        radius = 7

        cv2.rectangle(
            image,
            (
                max(0, px - radius),
                max(0, py - radius)
            ),
            (
                min(TEX_W - 1, px + radius),
                min(TEX_H - 1, py + radius)
            ),
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.drawMarker(
            image,
            (px, py),
            (255, 255, 255),
            cv2.MARKER_CROSS,
            13,
            1,
            cv2.LINE_AA
        )

        return image

    def arm_eyedropper(
        self,
        sender,
        app_data,
        user_data
    ):

        self.eyedropper_color = user_data

        dpg.set_value(
            "stream_status",
            f"ПИПЕТКА «{user_data}» АКТИВНА: "
            "наведите рамку на шашку и щёлкните ЛКМ"
        )

    def on_image_click(self, sender, app_data):

        if self.eyedropper_color is None:
            return

        if (
            self.last_warped is None
            or not dpg.does_item_exist("frame_image")
        ):

            dpg.set_value(
                "stream_status",
                "Пипетка: сначала запустите камеру"
            )

            return

        mouse_x, mouse_y = dpg.get_mouse_pos(
            local=False
        )

        image_x, image_y = dpg.get_item_rect_min(
            "frame_image"
        )

        image_w, image_h = dpg.get_item_rect_size(
            "frame_image"
        )

        if not (
            image_x <= mouse_x < image_x + image_w
            and image_y <= mouse_y < image_y + image_h
        ):
            return

        px = int(
            (mouse_x - image_x)
            * TEX_W / max(image_w, 1)
        )

        py = int(
            (mouse_y - image_y)
            * TEX_H / max(image_h, 1)
        )

        px = max(0, min(TEX_W - 1, px))
        py = max(0, min(TEX_H - 1, py))

        radius = 7

        x0 = max(0, px - radius)
        x1 = min(TEX_W, px + radius + 1)

        y0 = max(0, py - radius)
        y1 = min(TEX_H, py + radius + 1)

        patch = self.last_warped[y0:y1, x0:x1]

        hsv = cv2.cvtColor(
            patch,
            cv2.COLOR_BGR2HSV
        ).reshape(-1, 3)

        useful = hsv[
            (hsv[:, 1] >= 35)
            & (hsv[:, 2] >= 30)
        ]

        if len(useful) < 12:

            dpg.set_value(
                "stream_status",
                "Пипетка: мало насыщенных пикселей"
            )

            return

        hue_values = useful[:, 0].astype(
            np.float32
        )

        angles = (
            hue_values
            * (2.0 * np.pi / 180.0)
        )

        mean_angle = np.arctan2(
            np.sin(angles).mean(),
            np.cos(angles).mean()
        )

        center_h = int(
            round(
                (mean_angle % (2.0 * np.pi))
                * 180.0 / (2.0 * np.pi)
            )
        ) % 180

        hue_dist = np.abs(
            (
                (hue_values - center_h + 90.0)
                % 180.0
            ) - 90.0
        )

        tolerance = int(
            dpg.get_value("hue_tolerance")
        )

        spread = (
            int(np.percentile(hue_dist, 90)) + 2
        )

        half_width = max(
            tolerance,
            min(25, spread)
        )

        s_min = max(
            25,
            int(np.percentile(useful[:, 1], 10) * 0.65)
        )

        v_min = max(
            20,
            int(np.percentile(useful[:, 2], 10) * 0.60)
        )

        profile = {
            "h_min": (center_h - half_width) % 180,
            "h_max": (center_h + half_width) % 180,
            "s_min": s_min,
            "s_max": 255,
            "v_min": v_min,
            "v_max": 255
        }

        color_name = self.eyedropper_color

        self.sampled_hsv_profiles[color_name] = profile

        median_bgr = np.median(
            patch.reshape(-1, 3),
            axis=0
        ).astype(np.uint8)

        median_rgb = cv2.cvtColor(
            median_bgr.reshape(1, 1, 3),
            cv2.COLOR_BGR2RGB
        )[0, 0]

        rgb = tuple(
            int(v)
            for v in median_rgb
        )

        self.color_rgb[color_name] = rgb

        picker_tag = self.color_picker_tags.get(color_name)
        if picker_tag and dpg.does_item_exist(picker_tag):
            dpg.set_value(
                picker_tag,
            [rgb[0], rgb[1], rgb[2], 255]
        )

        self.tracker.reset()
        self.eyedropper_color = None

        dpg.set_value(
            "stream_status",
            f"Эталон «{color_name}» откалиброван. "
            f"HSV H={center_h} ± {half_width}, "
            f"S≥{s_min}, V≥{v_min}"
        )

    # ========================================================
    # НАСТРОЙКА ЦВЕТОВ
    # ========================================================

    def add_custom_color(self, sender=None, app_data=None, user_data=None):
        name = dpg.get_value("new_color_name").strip()
        if not name:
            dpg.set_value("stream_status", "Введите название нового цвета")
            return
        if name in self.color_rgb:
            dpg.set_value("stream_status", f"Цвет «{name}» уже существует")
            return
        if name == "Другой":
            dpg.set_value("stream_status", "Это название зарезервировано")
            return

        values = dpg.get_value("new_color_picker")
        rgb = tuple(max(0, min(255, int(round(float(v))))) for v in values[:3])
        self.custom_color_counter += 1
        key = f"custom_{self.custom_color_counter}"
        picker_tag = f"picker_{key}"
        self.color_rgb[name] = rgb
        self.custom_color_names.append(name)
        self.color_picker_tags[name] = picker_tag

        with dpg.group(parent="color_profiles_group"):
            header_tag = f"custom_color_header_{key}"
            self.custom_color_header_tags[name] = header_tag
            with dpg.collapsing_header(label=name, tag=header_tag, default_open=True):
                dpg.add_color_picker(
                    label="Эталонный цвет",
                    tag=picker_tag,
                    default_value=[*rgb, 255],
                    no_alpha=True,
                    width=260,
                    callback=self.on_color_picker,
                    user_data=name
                )
                dpg.add_button(
                    label=f"Пипетка: взять с камеры##{key}",
                    width=260,
                    callback=self.arm_eyedropper,
                    user_data=name
                )
                dpg.add_button(
                    label=f"Удалить цвет##{key}",
                    width=260,
                    callback=self.remove_custom_color,
                    user_data=name
                )

        self.tracker.reset()
        dpg.set_value("new_color_name", "")
        dpg.set_value("stream_status", f"Добавлен цвет «{name}»")

    def remove_custom_color(self, sender, app_data, user_data):
        name = user_data
        if name not in self.custom_color_names:
            return
        self.custom_color_names.remove(name)
        self.color_rgb.pop(name, None)
        self.sampled_hsv_profiles.pop(name, None)
        self.color_picker_tags.pop(name, None)
        header_tag = self.custom_color_header_tags.pop(name, None)
        if header_tag and dpg.does_item_exist(header_tag):
            dpg.delete_item(header_tag)
        if self.eyedropper_color == name:
            self.eyedropper_color = None
        self.tracker.reset()
        dpg.set_value("stream_status", f"Цвет «{name}» удалён")

    def on_color_picker(
        self,
        sender,
        app_data,
        user_data
    ):

        values = list(app_data)

        self.color_rgb[user_data] = tuple(
            max(
                0,
                min(
                    255,
                    int(round(float(v)))
                )
            )
            for v in values[:3]
        )

        self.tracker.reset()

    def read_hsv_profiles_from_gui(self):

        profiles = {}

        tolerance = int(
            dpg.get_value("hue_tolerance")
        )

        for color_name, rgb in self.color_rgb.items():

            pixel = np.uint8([[
                [
                    rgb[0],
                    rgb[1],
                    rgb[2]
                ]
            ]])

            h, sat, val = cv2.cvtColor(
                pixel,
                cv2.COLOR_RGB2HSV
            )[0, 0]

            hue = int(h)

            profiles[color_name] = {
                "h_min": (hue - tolerance) % 180,
                "h_max": (hue + tolerance) % 180,
                "s_min": max(40, int(sat * 0.45)),
                "s_max": 255,
                "v_min": max(25, int(val * 0.35)),
                "v_max": 255
            }

        profiles.update(
            self.sampled_hsv_profiles
        )

        return profiles

    def reset_hsv_profiles(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        self.sampled_hsv_profiles = {}

        for name in list(self.custom_color_names):
            header_tag = self.custom_color_header_tags.pop(name, None)
            if header_tag and dpg.does_item_exist(header_tag):
                dpg.delete_item(header_tag)
            self.color_rgb.pop(name, None)
            self.color_picker_tags.pop(name, None)
        self.custom_color_names.clear()

        for color_name, key in COLOR_PROFILE_KEYS.items():

            bgr = COLOR_BGR[color_name]

            rgb = (
                int(bgr[2]),
                int(bgr[1]),
                int(bgr[0])
            )

            self.color_rgb[color_name] = rgb

            tag = f"picker_{key}"

            if dpg.does_item_exist(tag):

                dpg.set_value(
                    tag,
                    [
                        rgb[0],
                        rgb[1],
                        rgb[2],
                        255
                    ]
                )

        if dpg.does_item_exist("hue_tolerance"):
            dpg.set_value("hue_tolerance", 8)

        self.tracker.reset()

        dpg.set_value(
            "stream_status",
            "Цвета сброшены по умолчанию"
        )

    def collect_params(self):

        inner = float(
            dpg.get_value("p_inner")
        )

        outer = float(
            dpg.get_value("p_outer")
        )

        if outer <= inner + 0.03:
            outer = min(
                0.45,
                inner + 0.05
            )

        return {
            "sat_thresh": int(
                dpg.get_value("p_sat")
            ),

            "value_thresh": int(
                dpg.get_value("p_value")
            ),

            "coverage_thresh": float(
                dpg.get_value("p_coverage")
            ),

            "inner_ratio": inner,
            "outer_ratio": outer,

            "show_grid": bool(
                dpg.get_value("show_grid")
            ),

            "show_coverage": bool(
                dpg.get_value("show_coverage")
            ),

            "hsv_profiles": self.read_hsv_profiles_from_gui(),
            "color_bgr": {
                name: (rgb[2], rgb[1], rgb[0])
                for name, rgb in self.color_rgb.items()
            }
        }

    # ========================================================
    # УПРАВЛЕНИЕ КАМЕРОЙ
    # ========================================================

    def start(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        if self.running:
            self.stop()

        idx = int(
            dpg.get_value("cam_idx")
        )

        self.cap = cv2.VideoCapture(idx)

        if not self.cap.isOpened():

            self.cap.release()
            self.cap = None

            dpg.set_value(
                "stream_status",
                f"Камера {idx} не открылась"
            )

            return

        self.cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            1280
        )

        self.cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            720
        )

        self.cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        self.running = True

        self.tracker.reset()

        self.last_homography = None
        self.homography_age = 0

        self.frame_count = 0
        self.fps_timer = time.time()

        self.last_detections = []
        self.last_board = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]

        dpg.set_value(
            "stream_status",
            f"Камера {idx}: поток активен"
        )

    def stop(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        self.running = False

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        if dpg.does_item_exist("stream_status"):

            dpg.set_value(
                "stream_status",
                "Поток остановлен"
            )

    def reset_history(
        self,
        sender=None,
        app_data=None,
        user_data=None
    ):

        self.tracker.reset()
        self.last_detections = []
        self.last_board = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]

        dpg.set_value(
            "stream_status",
            "История распознавания сброшена"
        )

    # ========================================================
    # ВЫВОД КАДРА
    # ========================================================

    def upload(self, bgr):

        rgb = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2RGB
        )

        rgba = np.dstack([
            rgb,
            np.full(
                rgb.shape[:2],
                255,
                np.uint8
            )
        ])

        dpg.set_value(
            "frame_tex",
            (rgba.astype(np.float32) / 255.0).ravel()
        )

        self.last_output = bgr.copy()

    def update_detection_panel(
        self,
        detections,
        counts
    ):

        # Компактное отображение матрицы 6×9.
        # Полные названия цветов остаются в self.last_board.
        color_codes = {
            "Красный": "КР",
            "Жёлтый": "ЖЛ",
            "Зелёный": "ЗЛ",
            "Синий": "СН",
            "Пурпурный": "ПР",
            "Другой": "ДР",
        }
        for custom_name in self.custom_color_names:
            color_codes[custom_name] = custom_name[:2].upper()

        header = "     " + " ".join(f"{col + 1:>2}" for col in range(COLS))
        lines = [header]

        for row in range(ROWS):
            cells = [
                color_codes.get(self.last_board[row][col], "--")
                for col in range(COLS)
            ]
            lines.append(
                f"{ROW_NAMES[row]}  " + " ".join(f"{value:>2}" for value in cells)
            )

        text = "\n".join(lines)

        dpg.set_value(
            "detections_text",
            text
        )

        if counts:

            color_order = [
                "Красный",
                "Жёлтый",
                "Зелёный",
                "Синий",
                "Пурпурный",
                "Другой"
            ]

            color_order.extend(
                name for name in self.custom_color_names
                if name not in color_order
            )
            color_order.extend(
                name for name in counts
                if name not in color_order
            )
            summary = [
                f"{name}: {counts[name]}"
                for name in color_order
                if counts.get(name, 0) > 0
            ]

            dpg.set_value(
                "stat_colors",
                "\n".join(summary)
            )

        else:

            dpg.set_value(
                "stat_colors",
                "Пока нет обнаружений"
            )

    # ========================================================
    # ОБРАБОТКА КАДРА
    # ========================================================

    def tick(self):

        if not self.running or self.cap is None:
            return

        ok, frame = self.cap.read()

        if not ok:

            dpg.set_value(
                "stream_status",
                "Не удалось прочитать кадр"
            )

            return

        self.last_source = frame.copy()

        corners, ids, _ = detect_markers(
            frame,
            self.detector,
            self.dictionary,
            self.aruco_params
        )

        H_img_to_mm, marker_ids = build_homography(
            corners,
            ids
        )

        self.last_marker_ids = marker_ids

        if H_img_to_mm is not None:

            self.last_homography = H_img_to_mm
            self.homography_age = 0

        else:

            self.homography_age += 1

        if (
            self.last_homography is None
            or self.homography_age > self.max_homography_age
        ):

            raw_view = draw_raw_frame(
                frame,
                corners,
                ids,
                "Нужны одновременно маркеры 27, 28 и 29"
            )

            self.upload(
                fit_to_texture(raw_view)
            )

            dpg.set_value(
                "stat_markers",
                f"Маркеры: {marker_ids}"
            )

            dpg.set_value(
                "stat_status",
                "Ожидание всех трёх маркеров"
            )

            self.update_fps()

            return

        H_img_to_canvas = (
            CANVAS_TRANSFORM @ self.last_homography
        )

        warped = cv2.warpPerspective(
            frame,
            H_img_to_canvas,
            (TEX_W, TEX_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(45, 45, 45)
        )

        self.last_warped = warped.copy()

        params = self.collect_params()

        (
            stable_colors,
            coverages,
            confidences,
            raw_colors
        ) = analyze_board(
            warped,
            self.tracker,
            params
        )

        output, detections, counts = draw_results(
            warped,
            stable_colors,
            coverages,
            confidences,
            params
        )

        if self.homography_age > 0:

            cv2.putText(
                output,
                "Маркеры временно не видны: используется последняя геометрия",
                (20, TEX_H - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 165, 255),
                1,
                cv2.LINE_AA
            )

        output = self.draw_eyedropper_cursor(
            output
        )

        self.last_detections = detections
        # Единый массив состояния поля: [6][9], индекс [строка][столбец].
        self.last_board = [list(row) for row in stable_colors]

        self.last_coverages = coverages.copy()
        self.last_confidences = confidences.copy()

        self.upload(output)

        dpg.set_value(
            "stat_markers",
            f"Маркеры: {marker_ids}"
        )

        dpg.set_value(
            "stat_total",
            f"Всего шашек: {len(detections)}"
        )

        dpg.set_value(
            "stat_status",
            "Геометрия активна"
            if self.homography_age == 0
            else "Используется последняя геометрия"
        )

        self.update_detection_panel(
            detections,
            counts
        )

        dpg.set_value(
            "stream_status",
            "Распознавание цвета активно"
        )

        self.update_fps()

    def update_fps(self):

        self.frame_count += 1

        now = time.time()
        elapsed = now - self.fps_timer

        if elapsed >= 0.5:

            self.fps = self.frame_count / elapsed

            dpg.set_value(
                "stat_fps",
                f"FPS: {self.fps:.1f}"
            )

            self.frame_count = 0
            self.fps_timer = now

def main():

    dpg.create_context()
    app = None

    try:
        app = App()
        app.build()

        dpg.create_viewport(
            title="ArUco Line Tracker — Robot Control",
            width=1740,
            height=930,
            resizable=True
        )

        dpg.setup_dearpygui()
        dpg.show_viewport()

        dpg.set_primary_window(
            "main",
            True
        )

        while dpg.is_dearpygui_running():

            app.tick()

            while not app.serial_queue.empty():

                message = app.serial_queue.get()

                app.add_serial_output(message)

            dpg.render_dearpygui_frame()

            if app.serial_autoscroll_pending and dpg.does_item_exist("serial_output"):
                try:
                    dpg.set_y_scroll(
                        "serial_output",
                        dpg.get_y_scroll_max("serial_output")
                    )
                    app.serial_autoscroll_pending = False
                except Exception:
                    pass

    finally:

        if app is not None:
            try:
                app.stop()
            except Exception:
                pass
            try:
                app.disconnect_serial()
            except Exception:
                pass

        dpg.destroy_context()




if __name__ == "__main__":
    main()