import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from config import COLS, ROWS
import config
import vision
from gui import App
from vision import (
    Chip,
    ColorHistory,
    analyze_board,
    build_hsv_profiles,
    find_colored_checker_candidates,
    build_homography,
    build_detection_list,
    classify_hsv_pixels,
    detect_checker_color,
    hue_in_profile,
)


class VisionTests(unittest.TestCase):

    def test_red_hue_wraps_at_zero(self):
        hue = np.array([0, 5, 11, 179, 175], dtype=np.uint8)
        mask = hue_in_profile(hue, 175, 10)
        self.assertTrue(mask[0])
        self.assertTrue(mask[-1])
        self.assertFalse(mask[2])

    def test_red_profile_classification(self):
        profiles = {
            "Красный": {
                "h_min": 0,
                "h_max": 10,
                "s_min": 65,
                "s_max": 255,
                "v_min": 45,
                "v_max": 255,
            }
        }
        hsv_pixels = np.array([
            [3, 200, 200],
            [5, 180, 180],
            [120, 200, 200],
        ], dtype=np.uint8)
        name, dominance = classify_hsv_pixels(hsv_pixels, profiles)
        self.assertEqual(name, "Красный")
        self.assertGreater(dominance, 0.5)

    def test_neutral_picker_colors_do_not_create_red_hue_profiles(self):
        color_rgb = {
            name: (bgr[2], bgr[1], bgr[0])
            for name, bgr in config.COLOR_BGR.items()
            if name != "Другой"
        }
        profiles = build_hsv_profiles(color_rgb, tolerance=8)
        pixels = np.array([
            [179, 159, 154],
            [1, 150, 155],
            [178, 170, 150],
        ], dtype=np.uint8)

        color, dominance = classify_hsv_pixels(pixels, profiles)

        self.assertEqual(color, "Красный")
        self.assertGreaterEqual(dominance, 0.32)
        self.assertNotIn("Белый", profiles)
        self.assertNotIn("Серый", profiles)
        self.assertNotIn("Чёрный", profiles)

    def test_blue_checker_detection_respects_saturation(self):
        warped = np.zeros((100, 100, 3), dtype=np.uint8)
        warped[:] = (20, 20, 20)
        cv2.circle(warped, (50, 50), 12, (255, 0, 0), -1)

        profiles = {
            "Синий": {
                "h_min": 95,
                "h_max": 130,
                "s_min": 65,
                "s_max": 255,
                "v_min": 35,
                "v_max": 255,
            }
        }

        color, coverage, confidence = detect_checker_color(
            warped,
            (50, 50),
            cell_px=40,
            sat_thresh=65,
            value_thresh=35,
            inner_ratio=0.10,
            outer_ratio=0.31,
            min_coverage=0.13,
            hsv_profiles=profiles,
        )

        self.assertEqual(color, "Синий")
        self.assertGreater(coverage, 0.13)
        self.assertGreater(confidence, 0.0)

    def test_detects_black_and_gray_checkers_by_paper_brightness(self):
        for bgr, expected_color in (
            ((25, 25, 25), "Чёрный"),
            ((115, 115, 115), "Серый"),
        ):
            with self.subTest(color=expected_color):
                image = np.full((100, 100, 3), 220, dtype=np.uint8)
                cv2.circle(image, (50, 50), 18, bgr, -1)

                color, coverage, confidence = detect_checker_color(
                    image,
                    (50, 50),
                    cell_px=40,
                    sat_thresh=65,
                    value_thresh=35,
                    paper_gray=220,
                )

                self.assertEqual(color, expected_color)
                self.assertGreater(coverage, 0.13)
                self.assertGreater(confidence, 0.0)

    def test_detects_white_checker_only_with_a_dark_rim(self):
        image = np.full((100, 100, 3), 220, dtype=np.uint8)
        cv2.circle(image, (50, 50), 18, (60, 60, 60), -1)
        cv2.circle(image, (50, 50), 13, (240, 240, 240), -1)

        color, coverage, confidence = detect_checker_color(
            image,
            (50, 50),
            cell_px=40,
            sat_thresh=65,
            value_thresh=35,
            paper_gray=220,
        )

        self.assertEqual(color, "Белый")
        self.assertGreater(coverage, 0.13)
        self.assertGreater(confidence, 0.0)

        blank_field = np.full((100, 100, 3), 220, dtype=np.uint8)
        color, _, _ = detect_checker_color(
            blank_field,
            (50, 50),
            cell_px=40,
            sat_thresh=65,
            value_thresh=35,
            paper_gray=220,
        )
        self.assertIsNone(color)

    def test_full_board_pipeline_detects_neutral_chip_objects(self):
        image = np.full(
            (config.TEX_H, config.TEX_W, 3),
            (45, 45, 45),
            dtype=np.uint8,
        )
        field = np.array([
            vision.field_to_canvas(-config.CELL_MM / 2, config.CELL_MM / 2),
            vision.field_to_canvas(
                (config.COLS - 0.5) * config.CELL_MM,
                config.CELL_MM / 2,
            ),
            vision.field_to_canvas(
                (config.COLS - 0.5) * config.CELL_MM,
                (config.ROWS + 0.5) * config.CELL_MM,
            ),
            vision.field_to_canvas(
                -config.CELL_MM / 2,
                (config.ROWS + 0.5) * config.CELL_MM,
            ),
        ], dtype=np.int32)
        cv2.fillPoly(image, [field], (220, 220, 220))

        radius = round(13 * vision.PX_PER_MM)
        test_checkers = (
            (1, "Чёрный", (25, 25, 25)),
            (3, "Серый", (115, 115, 115)),
            (5, "Белый", (240, 240, 240)),
        )
        for col, _, bgr in test_checkers:
            center = tuple(round(v) for v in vision.field_to_canvas(
                col * config.CELL_MM,
                2 * config.CELL_MM,
            ))
            if bgr == (240, 240, 240):
                cv2.circle(image, center, radius, (60, 60, 60), -1)
                cv2.circle(image, center, round(radius * 0.72), bgr, -1)
            else:
                cv2.circle(image, center, radius, bgr, -1)

        params = {
            "sat_thresh": 65,
            "value_thresh": 35,
            "inner_ratio": 0.10,
            "outer_ratio": 0.31,
            "coverage_thresh": 0.13,
            "hsv_profiles": config.DEFAULT_HSV_PROFILES,
        }
        tracker = ColorHistory()
        for _ in range(3):
            stable, _, _, raw, _ = analyze_board(image, tracker, params)

        for col, color_name, _ in test_checkers:
            self.assertEqual(raw[1][col], color_name)
            self.assertEqual(stable[1][col], color_name)

        detections = build_detection_list(
            stable,
            np.ones((ROWS, COLS), dtype=np.float32),
            np.ones((ROWS, COLS), dtype=np.float32),
        )
        chips = {
            detection["chip"].color: detection["chip"]
            for detection in detections
        }
        self.assertEqual(chips["Серый"].center_mm, (84.0, 56.0))

    def test_colored_checker_is_located_and_validated_in_mm(self):
        image = np.full(
            (config.TEX_H, config.TEX_W, 3),
            (220, 220, 220),
            dtype=np.uint8,
        )
        center = vision.field_to_canvas(59.0, 53.0)
        cv2.circle(
            image,
            tuple(round(value) for value in center),
            round((config.CHIP_DIAMETER_MM / 2) * vision.PX_PER_MM),
            (40, 40, 235),
            -1,
        )
        profiles = build_hsv_profiles(
            {"Красный": (235, 40, 40)},
            tolerance=8,
        )

        candidates = find_colored_checker_candidates(image, profiles)

        self.assertIn((1, 2), candidates)
        self.assertAlmostEqual(candidates[(1, 2)]["center_mm"][0], 59.0, delta=0.5)
        self.assertAlmostEqual(candidates[(1, 2)]["center_mm"][1], 53.0, delta=0.5)

        small_spot = np.full_like(image, (220, 220, 220))
        cv2.circle(
            small_spot,
            tuple(round(value) for value in center),
            round(8 * vision.PX_PER_MM),
            (40, 40, 235),
            -1,
        )
        self.assertEqual(
            find_colored_checker_candidates(small_spot, profiles),
            {},
        )

    def test_board_pipeline_returns_measured_checker_center(self):
        image = np.full(
            (config.TEX_H, config.TEX_W, 3),
            (45, 45, 45),
            dtype=np.uint8,
        )
        field = np.array([
            vision.field_to_canvas(-config.CELL_MM / 2, config.CELL_MM / 2),
            vision.field_to_canvas(
                (config.COLS - 0.5) * config.CELL_MM,
                config.CELL_MM / 2,
            ),
            vision.field_to_canvas(
                (config.COLS - 0.5) * config.CELL_MM,
                (config.ROWS + 0.5) * config.CELL_MM,
            ),
            vision.field_to_canvas(
                -config.CELL_MM / 2,
                (config.ROWS + 0.5) * config.CELL_MM,
            ),
        ], dtype=np.int32)
        cv2.fillPoly(image, [field], (220, 220, 220))
        center = vision.field_to_canvas(59.0, 53.0)
        cv2.circle(
            image,
            tuple(round(value) for value in center),
            round((config.CHIP_DIAMETER_MM / 2) * vision.PX_PER_MM),
            (40, 40, 235),
            -1,
        )

        params = {
            "sat_thresh": 65,
            "value_thresh": 35,
            "inner_ratio": 0.10,
            "outer_ratio": 0.31,
            "coverage_thresh": 0.13,
            "hsv_profiles": build_hsv_profiles(
                {"Красный": (235, 40, 40)},
                tolerance=8,
            ),
        }
        tracker = ColorHistory()
        for _ in range(3):
            stable, coverage, confidence, raw, centers = analyze_board(
                image,
                tracker,
                params,
            )

        self.assertEqual(raw[1][2], "Красный")
        self.assertEqual(stable[1][2], "Красный")
        self.assertAlmostEqual(centers[1][2][0], 59.0, delta=0.5)
        self.assertAlmostEqual(centers[1][2][1], 53.0, delta=0.5)
        detections = build_detection_list(
            stable,
            coverage,
            confidence,
            centers,
        )
        chip = next(item["chip"] for item in detections if item["coord"] == "Б2")
        self.assertAlmostEqual(chip.center_mm[0], 59.0, delta=0.5)
        self.assertAlmostEqual(chip.center_mm[1], 53.0, delta=0.5)

    def test_homography_accepts_two_markers(self):
        from vision import marker_object_corners

        field_to_image = np.array([
            [2.0, 0.0, 300.0],
            [0.0, 2.0, 100.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        corners = []
        ids = np.array([[27], [28]], dtype=np.int32)

        for marker_id in (27, 28):
            field_corners = marker_object_corners(marker_id)
            points = []
            for point in field_corners:
                projected = field_to_image @ np.array([point[0], point[1], 1.0])
                points.append(projected[:2] / projected[2])
            corners.append(np.array([points], dtype=np.float32))

        homography, detected_ids = build_homography(corners, ids)

        self.assertIsNotNone(homography)
        self.assertEqual(detected_ids, [27, 28])

    def test_homography_rejects_when_only_one_marker_supports_it(self):
        from vision import marker_object_corners

        field_to_image = np.array([
            [2.0, 0.0, 300.0],
            [0.0, 2.0, 100.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        corners = []
        ids = np.array([[27], [28]], dtype=np.int32)
        for marker_id in (27, 28):
            field_corners = marker_object_corners(marker_id)
            points = []
            for point in field_corners:
                projected = field_to_image @ np.array([point[0], point[1], 1.0])
                points.append(projected[:2] / projected[2])
            points = np.array(points, dtype=np.float32)
            if marker_id == 28:
                points += np.array([300.0, -250.0], dtype=np.float32)
            corners.append(points.reshape(1, 4, 2))

        homography, detected_ids = build_homography(corners, ids)

        self.assertIsNone(homography)
        self.assertEqual(detected_ids, [27, 28])

    def test_color_history_requires_majority(self):
        tracker = ColorHistory(history_len=3)
        blue_detections = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]
        blue_detections[0][0] = "Синий"

        red_detections = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]
        red_detections[0][0] = "Красный"

        first = tracker.update(blue_detections)
        second = tracker.update(red_detections)
        third = tracker.update(blue_detections)

        self.assertIsNone(first[0][0])
        self.assertIsNone(second[0][0])
        self.assertEqual(third[0][0], "Синий")

    def test_detections_include_lesson_chip_objects(self):
        colors = [
            [None for _ in range(COLS)]
            for _ in range(ROWS)
        ]
        colors[1][2] = "Серый"
        detections = build_detection_list(
            colors,
            np.ones((ROWS, COLS), dtype=np.float32),
            np.ones((ROWS, COLS), dtype=np.float32),
        )

        chip = detections[0]["chip"]
        self.assertIsInstance(chip, Chip)
        self.assertEqual(chip.center_mm, (56.0, 56.0))
        self.assertEqual(chip.color, "Серый")
        self.assertIsNone(chip.aruco_id)

    def test_robot_calibration_preserves_saved_points_and_rejects_extrapolation(self):
        samples = {
            "А0": {"field_mm": [0.0, 28.0], "robot_mm": [10.0, 20.0, 30.0]},
            "А8": {"field_mm": [224.0, 28.0], "robot_mm": [234.0, 20.0, 30.0]},
            "Е0": {"field_mm": [0.0, 168.0], "robot_mm": [10.0, 160.0, 30.0]},
            "Е8": {"field_mm": [224.0, 168.0], "robot_mm": [234.0, 160.0, 30.0]},
            "Б2": {"field_mm": [28.0, 56.0], "robot_mm": [25.0, 50.0, 35.0]},
        }
        calibration = {
            "version": 1,
            "mode": "static",
            "samples": samples,
            "valid": True,
            "interpolation": "bilinear",
            "corner_cells": ["А0", "А8", "Е0", "Е8"],
        }

        with tempfile.TemporaryDirectory() as calibration_dir:
            path = os.path.join(calibration_dir, "field_robot_static.json")
            with open(path, "w", encoding="utf-8") as calibration_file:
                json.dump(calibration, calibration_file)

            app = App.__new__(App)
            app.calibration_dir = calibration_dir
            self.assertEqual(
                app.field_to_robot_calibrated(0.0, 28.0, mode="static"),
                (10.0, 20.0, 30.0),
            )
            self.assertEqual(
                app.field_to_robot_calibrated(28.0, 56.0, mode="static"),
                (25.0, 50.0, 35.0),
            )
            with self.assertRaises(ValueError):
                app.field_to_robot_calibrated(-1.0, 28.0, mode="static")


if __name__ == "__main__":
    unittest.main()
