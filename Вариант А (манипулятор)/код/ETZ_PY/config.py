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
CHIP_DIAMETER_MM = 26.0
CHIP_DIAMETER_TOLERANCE_MM = 5.0
MIN_CHIP_CIRCULARITY = 0.55
MAX_CHIP_CENTER_OFFSET_MM = CELL_MM * 0.45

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
    "Белый": (235, 235, 235),
    "Серый": (128, 128, 128),
    "Чёрный": (20, 20, 20),
    "Другой": (220, 220, 220),
}

NEUTRAL_COLOR_NAMES = ("Белый", "Серый", "Чёрный")

COLOR_INNER_RATIO = 0.10
COLOR_OUTER_RATIO = 0.31
MIN_SATURATION = 65
MIN_VALUE = 45
MIN_COLOR_COVERAGE = 0.13
MIN_DOMINANT_RATIO = 0.32

NEUTRAL_MAX_SATURATION = 55
NEUTRAL_PAPER_PERCENTILE = 70
NEUTRAL_MAX_BRIGHTNESS_SPREAD = 0.18
BLACK_PAPER_BRIGHTNESS_RATIO = 0.32
WHITE_PAPER_BRIGHTNESS_RATIO = 0.81
WHITE_RIM_DARKER_RATIO = 0.12
MIN_WHITE_RIM_FRACTION = 0.10
