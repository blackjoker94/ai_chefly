"""Verify an exported YOLOv8n TFLite ingredient detector and decode detections.

The core decoding, dequantization, and Non-Maximum Suppression (NMS) helpers use
pure Python so they can be unit-tested anywhere without TensorFlow installed.
Running live TFLite inference requires ``ai-edge-litert``, ``tflite-runtime``,
or ``tensorflow`` (pre-configured in the Google Colab notebook).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence


def load_labels(labels_path: Path) -> list[str]:
    """Load non-empty class labels from ``labels.txt`` in class-ID order."""
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    labels = [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not labels:
        raise ValueError(f"Labels file is empty: {labels_path}")
    return labels


def check_model_size(model_path: Path, max_mb: float = 12.0) -> tuple[float, bool]:
    """Return ``(size_mb, within_budget)`` for an exported TFLite file."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    size_mb = model_path.stat().st_size / (1024 * 1024)
    return round(size_mb, 3), size_mb <= max_mb


def dequantize(raw_value: float, scale: float, zero_point: int) -> float:
    """Convert an int8/uint8 quantized tensor value back to float32."""
    if scale == 0:
        return float(raw_value)
    return (float(raw_value) - float(zero_point)) * float(scale)


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union for two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def non_max_suppression(
    detections: list[dict[str, Any]],
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Run per-class greedy Non-Maximum Suppression sorted by confidence."""
    if not detections:
        return []

    by_class: dict[int, list[dict[str, Any]]] = {}
    for det in detections:
        by_class.setdefault(int(det["class_id"]), []).append(det)

    kept: list[dict[str, Any]] = []
    for cls_dets in by_class.values():
        ordered = sorted(cls_dets, key=lambda d: float(d["confidence"]), reverse=True)
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            best_box = tuple(float(v) for v in best["box"])
            ordered = [
                candidate
                for candidate in ordered
                if compute_iou(
                    best_box,  # type: ignore[arg-type]
                    tuple(float(v) for v in candidate["box"]),  # type: ignore[arg-type]
                )
                <= iou_threshold
            ]

    return sorted(kept, key=lambda d: float(d["confidence"]), reverse=True)


def _normalize_output_layout(
    output_2d: Sequence[Sequence[float]],
    num_classes: int,
) -> tuple[list[list[float]], bool]:
    """Ensure output is accessed cleanly regardless of ``[C, N]`` vs ``[N, C]`` layout.

    Returns ``(anchors_rows, valid)`` where each anchor row is ``[cx, cy, w, h, cls...]``.
    """
    if not output_2d or not output_2d[0]:
        raise ValueError("Model output tensor is empty.")

    rows = len(output_2d)
    cols = len(output_2d[0])
    expected_channels = 4 + num_classes

    if rows == expected_channels and cols != expected_channels:
        # Standard Ultralytics layout: [4 + num_classes, num_anchors]
        anchors = [[float(output_2d[c][i]) for c in range(rows)] for i in range(cols)]
        return anchors, True
    if cols == expected_channels and rows != expected_channels:
        # Transposed layout: [num_anchors, 4 + num_classes]
        anchors = [[float(v) for v in row] for row in output_2d]
        return anchors, True
    if rows == expected_channels and cols == expected_channels:
        # Ambiguous square tensor: follow Ultralytics [C, N] default.
        anchors = [[float(output_2d[c][i]) for c in range(rows)] for i in range(cols)]
        return anchors, True

    raise ValueError(
        f"Output shape [{rows}, {cols}] does not match 4 + {num_classes} = "
        f"{expected_channels} channels for labels.txt."
    )


def decode_yolo_output(
    output_2d: Sequence[Sequence[float]],
    labels: list[str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    input_size: int = 640,
) -> list[dict[str, Any]]:
    """Decode Ultralytics YOLOv8 output tensor into NMS-filtered detections."""
    if not labels:
        raise ValueError("labels must be non-empty.")

    anchors, _ = _normalize_output_layout(output_2d, len(labels))
    if not anchors:
        return []

    max_coord = max(max(abs(row[0]), abs(row[1]), abs(row[2]), abs(row[3])) for row in anchors)
    scale_factor = float(input_size) if (max_coord <= 1.5 and input_size > 2) else 1.0

    candidates: list[dict[str, Any]] = []
    for anchor in anchors:
        class_scores = anchor[4:]
        best_cls_id = 0
        best_score = float(class_scores[0])
        for idx, score in enumerate(class_scores[1:], start=1):
            score_f = float(score)
            if score_f > best_score:
                best_score = score_f
                best_cls_id = idx

        if best_score < conf_threshold:
            continue

        cx = anchor[0] * scale_factor
        cy = anchor[1] * scale_factor
        w = anchor[2] * scale_factor
        h = anchor[3] * scale_factor
        if w <= 0.0 or h <= 0.0:
            continue

        x1 = max(0.0, min(float(input_size), cx - w / 2.0))
        y1 = max(0.0, min(float(input_size), cy - h / 2.0))
        x2 = max(0.0, min(float(input_size), cx + w / 2.0))
        y2 = max(0.0, min(float(input_size), cy + h / 2.0))

        candidates.append(
            {
                "class_id": best_cls_id,
                "label": labels[best_cls_id],
                "confidence": round(best_score, 4),
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )

    return non_max_suppression(candidates, iou_threshold=iou_threshold)


def _load_tflite_interpreter_class() -> Any:
    """Import a TFLite Interpreter from LiteRT, tflite_runtime, or TensorFlow."""
    candidates = [
        ("ai_edge_litert.interpreter", "Interpreter"),
        ("tflite_runtime.interpreter", "Interpreter"),
        ("tensorflow.lite", "Interpreter"),
    ]
    for module_name, attr_name in candidates:
        try:
            module = importlib.import_module(module_name)
            return getattr(module, attr_name)
        except (ImportError, AttributeError):
            continue
    return None


def parse_input_shape(shape: Sequence[int]) -> tuple[str, int, int]:
    """Identify NHWC ``[1, H, W, 3]`` or NCHW ``[1, 3, H, W]`` input tensor layout."""
    dims = [int(d) for d in shape]
    if len(dims) != 4 or dims[0] != 1:
        raise ValueError(f"Expected 4D input tensor with batch=1, got {dims}.")
    if dims[3] == 3 and dims[1] > 3 and dims[2] > 3:
        return "NHWC", dims[1], dims[2]
    if dims[1] == 3 and dims[2] > 3 and dims[3] > 3:
        return "NCHW", dims[2], dims[3]
    raise ValueError(
        f"Expected input tensor shape [1, H, W, 3] or [1, 3, H, W], got {dims}."
    )


def _prepare_input_tensor(
    image_path: Path | None,
    input_details: dict[str, Any],
) -> Any:
    """Load and preprocess an image (or zero tensor if omitted) for TFLite/LiteRT inference."""
    import numpy as np  # imported lazily so core functions stay stdlib-only

    layout, height, width = parse_input_shape(input_details["shape"])
    dtype = input_details["dtype"]

    if image_path is None:
        arr = np.zeros((1, height, width, 3), dtype=np.float32)
    else:
        from PIL import Image

        if not image_path.is_file():
            raise FileNotFoundError(f"Sample image not found: {image_path}")
        img = Image.open(image_path).convert("RGB").resize((width, height))
        arr = np.asarray(img, dtype=np.float32)[None, ...] / 255.0

    if layout == "NCHW":
        arr = np.transpose(arr, (0, 3, 1, 2))

    if np.dtype(dtype) == np.float32:
        return arr.astype(np.float32)

    scale, zero_point = input_details.get("quantization", (0.0, 0))
    if scale and scale > 0:
        quantized = np.round(arr / scale + zero_point)
    else:
        quantized = np.round(arr * 255.0)

    info = np.iinfo(dtype)
    return np.clip(quantized, info.min, info.max).astype(dtype)


def verify_tflite_model(
    model_path: Path,
    labels_path: Path,
    image_path: Path | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_mb: float = 12.0,
) -> dict[str, Any]:
    """Run shape, size, and inference verification on an exported TFLite model."""
    labels = load_labels(labels_path)
    size_mb, within_budget = check_model_size(model_path, max_mb=max_mb)

    interpreter_cls = _load_tflite_interpreter_class()
    if interpreter_cls is None:
        raise RuntimeError(
            "No TFLite runtime installed in this Python environment "
            "(tried ai-edge-litert, tflite-runtime, tensorflow). "
            "Run verify_tflite.py inside Google Colab or install ai-edge-litert."
        )

    interpreter = interpreter_cls(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_tensor = _prepare_input_tensor(image_path, input_details)
    interpreter.set_tensor(input_details["index"], input_tensor)

    t0 = time.perf_counter()
    interpreter.invoke()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    raw_output = interpreter.get_tensor(output_details["index"])
    if raw_output.ndim != 3 or raw_output.shape[0] != 1:
        raise ValueError(f"Expected 3D output tensor [1, ...], got {list(raw_output.shape)}.")

    output_2d = raw_output[0]
    scale, zero_point = output_details.get("quantization", (0.0, 0))
    if str(output_details["dtype"]) != "float32" and scale and scale > 0:
        output_2d = (output_2d.astype("float32") - float(zero_point)) * float(scale)

    layout, height, width = parse_input_shape(input_details["shape"])
    input_size = max(height, width)
    detections = decode_yolo_output(
        output_2d=output_2d.tolist(),
        labels=labels,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        input_size=input_size,
    )

    unique_ingredients: list[str] = []
    for det in detections:
        if det["label"] not in unique_ingredients:
            unique_ingredients.append(det["label"])

    return {
        "model_path": str(model_path),
        "size_mb": size_mb,
        "within_size_budget": within_budget,
        "max_mb_budget": max_mb,
        "num_labels": len(labels),
        "input_layout": layout,
        "input_shape": [int(x) for x in input_details["shape"]],
        "input_dtype": str(input_details["dtype"]),
        "output_shape": [int(x) for x in output_details["shape"]],
        "output_dtype": str(output_details["dtype"]),
        "latency_ms": latency_ms,
        "detected_ingredients": unique_ingredients,
        "detections": detections,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for verify_tflite."""
    parser = argparse.ArgumentParser(
        description="Verify an exported YOLOv8n TFLite model against Chefly's contracts."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to .tflite model file.")
    parser.add_argument("--labels", type=Path, required=True, help="Path to labels.txt file.")
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional sample food image. If omitted, runs a synthetic zero-tensor smoke test.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (default: 0.25).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for NMS (default: 0.45).",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=12.0,
        help="Maximum allowed .tflite size in MB (default: 12.0).",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save verification report JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report = verify_tflite_model(
            model_path=args.model,
            labels_path=args.labels,
            image_path=args.image,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            max_mb=args.max_mb,
        )
    except RuntimeError as exc:
        print(f"Runtime unavailable: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Model: {report['model_path']} | Size: {report['size_mb']} MB "
        f"(budget <= {report['max_mb_budget']} MB: {report['within_size_budget']})"
    )
    print(
        f"Input: {report['input_shape']} ({report['input_dtype']}) | "
        f"Output: {report['output_shape']} ({report['output_dtype']}) | "
        f"Latency: {report['latency_ms']} ms"
    )
    print(f"Detected ingredients ({len(report['detected_ingredients'])}): {report['detected_ingredients']}")
    for det in report["detections"][:10]:
        print(f"  - {det['label']}: {det['confidence']:.2f} box={det['box']}")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.save_json}")

    return 0 if report["within_size_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
