"""Deterministic unit tests for vision/scripts/verify_tflite.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_tflite import (  # noqa: E402
    check_model_size,
    decode_yolo_output,
    dequantize,
    non_max_suppression,
    parse_input_shape,
)


class VerifyTfliteTests(unittest.TestCase):
    def test_check_model_size_enforces_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "tiny.tflite"
            model_file.write_bytes(b"0" * (2 * 1024 * 1024))  # 2 MB

            size_mb, within_ok = check_model_size(model_file, max_mb=12.0)
            _, within_fail = check_model_size(model_file, max_mb=1.0)

            self.assertAlmostEqual(size_mb, 2.0, places=2)
            self.assertTrue(within_ok)
            self.assertFalse(within_fail)

    def test_decode_yolo_output_parses_channel_first_layout(self) -> None:
        labels = ["Eggs", "Tomatoes"]
        # Shape: [4 + 2, 3 anchors] = [6, 3], normalized coords
        output_2d = [
            [0.5, 0.2, 0.8],  # cx
            [0.5, 0.2, 0.8],  # cy
            [0.2, 0.1, 0.2],  # w
            [0.2, 0.1, 0.2],  # h
            [0.9, 0.1, 0.1],  # class 0 (Eggs)
            [0.1, 0.85, 0.05],  # class 1 (Tomatoes)
        ]

        detections = decode_yolo_output(
            output_2d, labels, conf_threshold=0.5, iou_threshold=0.45, input_size=640
        )

        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["label"], "Eggs")
        self.assertEqual(detections[0]["box"], [256.0, 256.0, 384.0, 384.0])
        self.assertEqual(detections[1]["label"], "Tomatoes")

    def test_decode_yolo_output_parses_transposed_anchor_first_layout(self) -> None:
        labels = ["Eggs", "Tomatoes"]
        # Shape: [3 anchors, 4 + 2] = [3, 6], pixel coords
        output_2d = [
            [320.0, 320.0, 100.0, 100.0, 0.88, 0.05],
            [100.0, 100.0, 50.0, 50.0, 0.10, 0.12],
            [500.0, 500.0, 80.0, 80.0, 0.05, 0.77],
        ]

        detections = decode_yolo_output(
            output_2d, labels, conf_threshold=0.5, iou_threshold=0.45, input_size=640
        )

        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["label"], "Eggs")
        self.assertEqual(detections[1]["label"], "Tomatoes")

    def test_non_max_suppression_suppresses_same_class_overlaps_only(self) -> None:
        detections = [
            {"class_id": 0, "label": "Eggs", "confidence": 0.92, "box": [100, 100, 200, 200]},
            {"class_id": 0, "label": "Eggs", "confidence": 0.80, "box": [105, 105, 205, 205]},
            {"class_id": 1, "label": "Tomatoes", "confidence": 0.75, "box": [102, 102, 202, 202]},
        ]

        kept = non_max_suppression(detections, iou_threshold=0.45)

        self.assertEqual(len(kept), 2)
        self.assertEqual([d["label"] for d in kept], ["Eggs", "Tomatoes"])
        self.assertEqual(kept[0]["confidence"], 0.92)

    def test_dequantize_applies_scale_and_zero_point(self) -> None:
        value = dequantize(raw_value=148, scale=0.00390625, zero_point=20)
        self.assertAlmostEqual(value, 0.5, places=6)

    def test_parse_input_shape_supports_nhwc_and_nchw(self) -> None:
        self.assertEqual(parse_input_shape([1, 640, 640, 3]), ("NHWC", 640, 640))
        self.assertEqual(parse_input_shape([1, 3, 640, 640]), ("NCHW", 640, 640))
        with self.assertRaises(ValueError):
            parse_input_shape([2, 640, 640, 3])
        with self.assertRaises(ValueError):
            parse_input_shape([1, 640, 640, 4])


if __name__ == "__main__":
    unittest.main()
