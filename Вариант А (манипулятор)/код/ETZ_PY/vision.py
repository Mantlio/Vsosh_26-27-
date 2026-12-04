import cv2
import numpy as np
from collections import deque
from dataclasses import dataclass

from config import *


@dataclass(frozen=True)
class Chip:
    center_mm: tuple[float, float]
    color: str | None = None
    aruco_id: int | None = None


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

    if ids is None or corners is None:
        return None, []

    ids_flat = ids.flatten().astype(int)
    calibration_ids = [27, 28, 29]
    used_ids = [
        marker_id
        for marker_id in calibration_ids
        if np.count_nonzero(ids_flat == marker_id) == 1
    ]

    if len(used_ids) < 2:
        return None, ids_flat.tolist()

    image_points = []
    field_points = []

    for marker_id in used_ids:

        idx = int(np.where(ids_flat == marker_id)[0][0])

        img_corners = corners[idx].reshape(4, 2).astype(np.float32)
        real_corners = marker_object_corners(marker_id)

        image_points.append(img_corners)
        field_points.append(real_corners)

    image_points = np.concatenate(image_points, axis=0)
    field_points = np.concatenate(field_points, axis=0)

    H, inliers = cv2.findHomography(
        image_points,
        field_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0
    )

    if (
        H is None
        or inliers is None
        or not np.all(np.isfinite(H))
        or np.linalg.matrix_rank(H) < 3
    ):
        return None, ids_flat.tolist()

    inliers = inliers.reshape(-1, 4)
    supported_markers = np.count_nonzero(inliers.sum(axis=1) >= 3)
    if supported_markers < 2:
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
CANVAS_TO_FIELD_TRANSFORM = np.linalg.inv(CANVAS_TRANSFORM)


def field_to_canvas(x_mm, y_mm):

    p = CANVAS_TRANSFORM @ np.array([
        x_mm,
        y_mm,
        1.0
    ])

    return float(p[0] / p[2]), float(p[1] / p[2])


def canvas_to_field(x_px, y_px):
    point = CANVAS_TO_FIELD_TRANSFORM @ np.array(
        [x_px, y_px, 1.0]
    )
    return float(point[0] / point[2]), float(point[1] / point[2])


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


def build_hsv_profiles(color_rgb, tolerance, sampled_profiles=None):
    profiles = {}

    for color_name, rgb in color_rgb.items():
        if color_name in NEUTRAL_COLOR_NAMES:
            continue

        pixel = np.uint8([[[rgb[0], rgb[1], rgb[2]]]])
        hue, saturation, value = cv2.cvtColor(
            pixel,
            cv2.COLOR_RGB2HSV
        )[0, 0]

        if int(saturation) < NEUTRAL_MAX_SATURATION:
            continue

        hue = int(hue)
        tolerance = int(tolerance)
        profiles[color_name] = {
            "h_min": (hue - tolerance) % 180,
            "h_max": (hue + tolerance) % 180,
            "s_min": max(40, int(saturation * 0.45)),
            "s_max": 255,
            "v_min": max(25, int(value * 0.35)),
            "v_max": 255,
        }

    if sampled_profiles:
        profiles.update({
            name: profile
            for name, profile in sampled_profiles.items()
            if name not in NEUTRAL_COLOR_NAMES
        })

    return profiles


def classify_hsv_pixels(hsv_pixels, hsv_profiles):

    if hsv_pixels.size == 0 or not hsv_profiles:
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


def find_colored_checker_candidates(warped_bgr, hsv_profiles):
    hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), dtype=np.uint8)
    min_diameter = CHIP_DIAMETER_MM - CHIP_DIAMETER_TOLERANCE_MM
    max_diameter = CHIP_DIAMETER_MM + CHIP_DIAMETER_TOLERANCE_MM
    min_area = np.pi * (min_diameter / 2.0) ** 2 * 0.55
    max_area = np.pi * (max_diameter / 2.0) ** 2 * 1.15
    candidates = {}

    for profile in hsv_profiles.values():
        hue_mask = hue_in_profile(
            hsv[:, :, 0],
            profile["h_min"],
            profile["h_max"],
        )
        color_mask = (
            hue_mask
            & (hsv[:, :, 1] >= int(profile["s_min"]))
            & (hsv[:, :, 1] <= int(profile["s_max"]))
            & (hsv[:, :, 2] >= int(profile["v_min"]))
            & (hsv[:, :, 2] <= int(profile["v_max"]))
        ).astype(np.uint8) * 255
        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_OPEN,
            kernel,
        )
        contours, _ = cv2.findContours(
            color_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:
            area_px = cv2.contourArea(contour)
            area_mm2 = area_px / (PX_PER_MM ** 2)
            if not min_area <= area_mm2 <= max_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            width_mm = width / PX_PER_MM
            height_mm = height / PX_PER_MM
            if not (
                min_diameter <= width_mm <= max_diameter
                and min_diameter <= height_mm <= max_diameter
            ):
                continue

            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = 4.0 * np.pi * area_px / (perimeter ** 2)
            if circularity < MIN_CHIP_CIRCULARITY:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            center_px = (
                moments["m10"] / moments["m00"],
                moments["m01"] / moments["m00"],
            )
            center_mm = canvas_to_field(*center_px)
            col = int(round(center_mm[0] / CELL_MM))
            row = int(round(center_mm[1] / CELL_MM)) - 1
            if not (0 <= row < ROWS and 0 <= col < COLS):
                continue

            expected_center = (
                col * CELL_MM,
                (row + 1) * CELL_MM,
            )
            offset = np.hypot(
                center_mm[0] - expected_center[0],
                center_mm[1] - expected_center[1],
            )
            if offset > MAX_CHIP_CENTER_OFFSET_MM:
                continue

            contour_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            cv2.drawContours(
                contour_mask,
                [contour],
                -1,
                255,
                thickness=cv2.FILLED,
            )
            pixels = hsv[contour_mask > 0]
            color_name, dominance = classify_hsv_pixels(
                pixels,
                hsv_profiles,
            )
            if color_name == "Другой":
                continue

            candidate = {
                "color": color_name,
                "center_mm": center_mm,
                "coverage": min(1.0, area_mm2 / (np.pi * (CHIP_DIAMETER_MM / 2.0) ** 2)),
                "confidence": float(dominance * min(circularity, 1.0)),
            }
            cell = (row, col)
            previous = candidates.get(cell)
            if previous is None or candidate["confidence"] > previous["confidence"]:
                candidates[cell] = candidate

    return candidates


def estimate_paper_gray(warped_bgr, gray=None):
    if gray is None:
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    field_corners = np.array([
        field_to_canvas(-CELL_MM / 2.0, CELL_MM / 2.0),
        field_to_canvas((COLS - 0.5) * CELL_MM, CELL_MM / 2.0),
        field_to_canvas((COLS - 0.5) * CELL_MM, (ROWS + 0.5) * CELL_MM),
        field_to_canvas(-CELL_MM / 2.0, (ROWS + 0.5) * CELL_MM),
    ], dtype=np.float32)
    field_mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillPoly(field_mask, [np.round(field_corners).astype(np.int32)], 255)
    field_pixels = gray[field_mask > 0]

    if field_pixels.size == 0:
        return None

    bright_threshold = np.percentile(
        field_pixels,
        NEUTRAL_PAPER_PERCENTILE
    )
    paper_pixels = field_pixels[field_pixels >= bright_threshold]
    paper_gray = float(np.median(paper_pixels))
    return paper_gray if paper_gray > 0 else None


def detect_neutral_checker_color(
    warped_bgr,
    center,
    cell_px,
    paper_gray,
    max_saturation=NEUTRAL_MAX_SATURATION,
    hsv_frame=None,
    smooth_gray=None,
):
    if paper_gray is None or paper_gray <= 0:
        return None, 0.0, 0.0

    cx, cy = int(round(center[0])), int(round(center[1]))
    checker_radius = max(4, int(round(cell_px * 0.46)))
    outer_radius = int(np.ceil(checker_radius * 1.22))
    x0, x1 = cx - outer_radius, cx + outer_radius + 1
    y0, y1 = cy - outer_radius, cy + outer_radius + 1
    height, width = warped_bgr.shape[:2]

    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None, 0.0, 0.0

    rows, columns = np.ogrid[-outer_radius:outer_radius + 1, -outer_radius:outer_radius + 1]
    distance_squared = (columns ** 2) + (rows ** 2)
    core_mask = distance_squared <= (0.45 * checker_radius) ** 2
    rim_mask = (
        (distance_squared >= (0.71 * checker_radius) ** 2)
        & (distance_squared <= outer_radius ** 2)
    )

    if hsv_frame is None:
        hsv_frame = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    hsv = hsv_frame[y0:y1, x0:x1]
    core_saturation = hsv[:, :, 1][core_mask]
    if core_saturation.size == 0:
        return None, 0.0, 0.0

    neutral_pixels = core_saturation <= int(max_saturation)
    saturation_fraction = float(np.count_nonzero(neutral_pixels)) / core_saturation.size
    if saturation_fraction < MIN_COLOR_COVERAGE:
        return None, 0.0, 0.0

    if smooth_gray is None:
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        smooth_gray = cv2.medianBlur(gray, 5)
    smooth_roi = smooth_gray[y0:y1, x0:x1]
    core_brightness = smooth_roi[core_mask]
    low, median, high = np.percentile(core_brightness, [10, 50, 90])
    max_spread = NEUTRAL_MAX_BRIGHTNESS_SPREAD * paper_gray
    spread = float(high - low)
    if spread > max_spread:
        return None, 0.0, 0.0

    relative_brightness = float(median) / paper_gray
    brightness_confidence = max(0.0, 1.0 - spread / max(max_spread, 1.0))

    if relative_brightness < BLACK_PAPER_BRIGHTNESS_RATIO:
        return "Чёрный", saturation_fraction, saturation_fraction * brightness_confidence

    if relative_brightness < WHITE_PAPER_BRIGHTNESS_RATIO:
        return "Серый", saturation_fraction, saturation_fraction * brightness_confidence

    rim_brightness = smooth_roi[rim_mask]
    if rim_brightness.size == 0:
        return None, 0.0, 0.0

    dark_limit = float(median) - WHITE_RIM_DARKER_RATIO * paper_gray
    rim_fraction = float(np.count_nonzero(rim_brightness <= dark_limit)) / rim_brightness.size
    if rim_fraction < MIN_WHITE_RIM_FRACTION:
        return None, 0.0, 0.0

    confidence = saturation_fraction * min(1.0, rim_fraction / MIN_WHITE_RIM_FRACTION)
    return "Белый", saturation_fraction, confidence


def detect_checker_color(
    warped_bgr,
    center,
    cell_px,
    sat_thresh=MIN_SATURATION,
    value_thresh=MIN_VALUE,
    inner_ratio=COLOR_INNER_RATIO,
    outer_ratio=COLOR_OUTER_RATIO,
    min_coverage=MIN_COLOR_COVERAGE,
    hsv_profiles=None,
    paper_gray=None,
    hsv_frame=None,
    smooth_gray=None,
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

    yy, xx = np.ogrid[
        -radius:radius + 1,
        -radius:radius + 1
    ]

    dist = np.sqrt(xx * xx + yy * yy)

    sample_mask = (
        (dist >= cell_px * inner_ratio)
        & (dist <= cell_px * outer_ratio)
    )

    if hsv_frame is None:
        hsv_frame = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
    hsv = hsv_frame[y0:y1, x0:x1]

    hsv_pixels = hsv[sample_mask].reshape(-1, 3)
    hsv_pixels = hsv_pixels[
        (hsv_pixels[:, 1] >= int(sat_thresh))
        & (hsv_pixels[:, 2] >= int(value_thresh))
    ]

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

    if coverage >= float(min_coverage) and color_name != "Другой":
        confidence = float(coverage * dominance)
        return color_name, coverage, confidence

    if paper_gray is None:
        paper_gray = estimate_paper_gray(warped_bgr)

    neutral_color, neutral_coverage, neutral_confidence = detect_neutral_checker_color(
        warped_bgr,
        center,
        cell_px,
        paper_gray,
        max_saturation=min(int(sat_thresh), NEUTRAL_MAX_SATURATION),
        hsv_frame=hsv_frame,
        smooth_gray=smooth_gray,
    )
    if neutral_color is not None:
        return neutral_color, neutral_coverage, neutral_confidence

    return None, coverage, 0.0


# ============================================================
# ИСТОРИЯ РАСПОЗНАВАНИЯ
# ============================================================

class ColorHistory:

    def __init__(self, history_len=HISTORY_LEN):
        self.history_len = max(1, int(history_len))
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

                required_votes = max(2, (len(q) + 1) // 2)
                if len(q) >= 2 and counts[winner] >= required_votes:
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
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    hsv_frame = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    smooth_gray = cv2.medianBlur(gray, 5)
    paper_gray = estimate_paper_gray(warped, gray)
    colored_candidates = find_colored_checker_candidates(
        warped,
        params["hsv_profiles"],
    )

    raw_colors = [
        [None for _ in range(COLS)]
        for _ in range(ROWS)
    ]
    centers_mm = [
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

            candidate = colored_candidates.get((row, col))
            if candidate is not None:
                color = candidate["color"]
                coverage = candidate["coverage"]
                confidence = candidate["confidence"]
                centers_mm[row][col] = candidate["center_mm"]
            else:
                color, coverage, confidence = detect_checker_color(
                    warped,
                    center,
                    cell_px,
                    sat_thresh=params["sat_thresh"],
                    value_thresh=params["value_thresh"],
                    inner_ratio=params["inner_ratio"],
                    outer_ratio=params["outer_ratio"],
                    min_coverage=params["coverage_thresh"],
                    hsv_profiles=params["hsv_profiles"],
                    paper_gray=paper_gray,
                    hsv_frame=hsv_frame,
                    smooth_gray=smooth_gray,
                )
                if color in params["hsv_profiles"]:
                    color = None
                    confidence = 0.0
                elif color is not None:
                    centers_mm[row][col] = (
                        float(col * CELL_MM),
                        float((row + 1) * CELL_MM),
                    )

            raw_colors[row][col] = color
            coverages[row, col] = coverage
            confidences[row, col] = confidence

    stable_colors = tracker.update(raw_colors)

    return (
        stable_colors,
        coverages,
        confidences,
        raw_colors,
        centers_mm,
    )


def build_detection_list(
    stable_colors,
    coverages,
    confidences,
    centers_mm=None,
):

    detections = []

    for row in range(ROWS):

        for col in range(COLS):

            color = stable_colors[row][col]

            if color is not None:
                center_mm = (
                    centers_mm[row][col]
                    if centers_mm is not None and centers_mm[row][col] is not None
                    else (float(col * CELL_MM), float((row + 1) * CELL_MM))
                )

                detections.append({
                    "coord": cell_coordinate(row, col),
                    "row": ROW_NAMES[row],
                    "col": col,
                    "color": color,
                    "position_source": (
                        "contour"
                        if color not in NEUTRAL_COLOR_NAMES
                        else "cell_center"
                    ),
                    "coverage": float(coverages[row, col]),
                    "confidence": float(confidences[row, col]),
                    "chip": Chip(
                        center_mm=center_mm,
                        color=color,
                    ),
                })

    return detections


def draw_results(
    warped,
    stable_colors,
    coverages,
    confidences,
    params,
    centers_mm=None,
):

    out = warped.copy()

    if params["show_grid"]:
        draw_field_grid(out)

    cell_px = CELL_MM * PX_PER_MM

    for row in range(ROWS):

        for col in range(COLS):

            center_mm = (
                centers_mm[row][col]
                if centers_mm is not None and centers_mm[row][col] is not None
                else (col * CELL_MM, (row + 1) * CELL_MM)
            )
            center = field_to_canvas(*center_mm)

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
        confidences,
        centers_mm,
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
