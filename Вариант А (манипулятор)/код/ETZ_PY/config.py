MARKER_SIZE_MM = 18.0
CELL_MM = 28.0
MARKER_CENTERS_MM = {
    27: (0.0, 0.0),
    28: (8 * CELL_MM, 0.0),
    29: (9 * CELL_MM, 6 * CELL_MM),
}
COLS = 9
ROWS = 6
ROW_NAMES = ["А", "Б", "В", "Г", "Д", "Е"]
X_MIN_MM = -20.0
X_MAX_MM = 270.0
Y_MIN_MM = -20.0
Y_MAX_MM = 190.0
TEX_W = 1280
TEX_H = 720
HISTORY_LEN = 5

DEFAULT_HSV_PROFILES = {
    "Красный": {"h_min": 0, "h_max": 10, "s_min": 65, "s_max": 255, "v_min": 45, "v_max": 255},
    "Жёлтый": {"h_min": 21, "h_max": 35, "s_min": 65, "s_max": 255, "v_min": 45, "v_max": 255},
    "Зелёный": {"h_min": 36, "h_max": 85, "s_min": 55, "s_max": 255, "v_min": 35, "v_max": 255},
    "Синий": {"h_min": 95, "h_max": 130, "s_min": 65, "s_max": 255, "v_min": 35, "v_max": 255},
    "Пурпурный": {"h_min": 131, "h_max": 159, "s_min": 55, "s_max": 255, "v_min": 40, "v_max": 255},
}

COLOR_PROFILE_KEYS = {
    "Красный": "red",
    "Жёлтый": "yellow",
    "Зелёный": "green",
    "Синий": "blue",
    "Пурпурный": "purple",
}

COLOR_BGR = {
    "Красный": (40, 40, 235),
    "Жёлтый": (0, 220, 255),
    "Зелёный": (40, 210, 40),
    "Синий": (235, 90, 30),
    "Пурпурный": (210, 50, 180),
    "Другой": (220, 220, 220),
}

COLOR_INNER_RATIO = 0.10
COLOR_OUTER_RATIO = 0.31
MIN_SATURATION = 65
MIN_VALUE = 45
MIN_COLOR_COVERAGE = 0.13
MIN_DOMINANT_RATIO = 0.32
