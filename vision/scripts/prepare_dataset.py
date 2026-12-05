"""Prepare, normalize, and validate a YOLO object-detection dataset for Chefly.

Supports Roboflow and Kaggle YOLO exports without requiring third-party packages
at import time (uses PyYAML when available and falls back to a stdlib parser).
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - exercised when PyYAML is absent
    yaml = None

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_CLASSES_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "classes.yaml"


@dataclass(frozen=True)
class ClassesConfig:
    """Normalized class taxonomy loaded from ``classes.yaml``."""

    canonical_classes: list[str]
    display_names: dict[str, str]
    synonyms: dict[str, str]


@dataclass(frozen=True)
class LabeledSample:
    """Single image paired with validated YOLO annotations."""

    image_path: Path
    boxes: list[tuple[str, float, float, float, float]]


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing YAML comments outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_scalar(raw: str) -> Any:
    """Parse a basic YAML scalar or inline list/dict using stdlib."""
    value = raw.strip()
    if not value:
        return ""
    if (value.startswith("[") and value.endswith("]")) or (
        value.startswith("{") and value.endswith("}")
    ):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "~"}:
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    return value


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file using PyYAML if available, otherwise a stdlib fallback."""
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}

    result: dict[str, Any] = {}
    current_key: str | None = None

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue

        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()

        if indent == 0:
            if ":" not in stripped:
                continue
            key, rest = stripped.split(":", 1)
            key = str(_parse_scalar(key.strip()))
            rest = rest.strip()
            if rest:
                result[key] = _parse_scalar(rest)
                current_key = None
            else:
                result[key] = None
                current_key = key
            continue

        if current_key is None:
            continue

        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:].strip())
            if result[current_key] is None:
                result[current_key] = []
            if isinstance(result[current_key], list):
                result[current_key].append(item)
        elif ":" in stripped:
            sub_key_raw, sub_val_raw = stripped.split(":", 1)
            sub_key = _parse_scalar(sub_key_raw.strip())
            sub_val = _parse_scalar(sub_val_raw.strip())
            if result[current_key] is None:
                result[current_key] = {}
            if isinstance(result[current_key], dict):
                result[current_key][sub_key] = sub_val

    for k, v in list(result.items()):
        if v is None:
            result[k] = {}
    return result


def dump_yaml_file(data: dict[str, Any], path: Path) -> None:
    """Write a simple YAML mapping using PyYAML if available or stdlib formatting."""
    if yaml is not None:
        path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return

    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            for item in value:
                escaped = str(item).replace('"', '\\"')
                lines.append(f'  - "{escaped}"')
        elif isinstance(value, dict):
            lines.append(f"{key}:")
            for sub_k, sub_v in value.items():
                lines.append(f"  {sub_k}: {sub_v}")
        else:
            lines.append(f"{key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_snake_case(name: str) -> str:
    """Convert an arbitrary ingredient label to clean lowercase snake_case."""
    normalized = name.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def load_classes_config(config_path: Path) -> ClassesConfig:
    """Load canonical ingredient classes, display names, and synonym mappings."""
    raw = load_yaml_file(config_path)
    canonical = [to_snake_case(str(c)) for c in raw.get("classes", []) if str(c).strip()]

    raw_display = raw.get("display_names", {}) or {}
    display_names = {
        to_snake_case(str(k)): str(v).strip() for k, v in raw_display.items()
    }
    for cls in canonical:
        display_names.setdefault(cls, cls.replace("_", " ").title())

    raw_synonyms = raw.get("synonyms", {}) or {}
    synonyms: dict[str, str] = {}
    for raw_k, raw_v in raw_synonyms.items():
        k_norm = to_snake_case(str(raw_k))
        v_norm = to_snake_case(str(raw_v))
        if k_norm and v_norm:
            synonyms[k_norm] = v_norm
    for cls in canonical:
        synonyms[cls] = cls

    return ClassesConfig(
        canonical_classes=canonical,
        display_names=display_names,
        synonyms=synonyms,
    )


def extract_source_class_names(data_yaml: dict[str, Any]) -> list[str]:
    """Extract ordered class names from Ultralytics data.yaml (list or int-keyed dict)."""
    names = data_yaml.get("names")
    if isinstance(names, list):
        return [str(item) for item in names]
    if isinstance(names, dict):
        ordered = sorted(names.items(), key=lambda kv: int(kv[0]))
        return [str(val) for _, val in ordered]
    raise ValueError("data.yaml must contain 'names' as a list or index mapping.")


def map_class_name(
    raw_name: str,
    config: ClassesConfig,
    mode: str,
) -> str | None:
    """Map a raw dataset class name to a target class key or None if dropped."""
    snake = to_snake_case(raw_name)
    if not snake:
        return None
    mapped = config.synonyms.get(snake, snake)
    if mode == "canonical":
        return mapped if mapped in config.canonical_classes else None
    return mapped


def _resolve_images_dir(source_dir: Path, raw_spec: Any, fallbacks: list[str]) -> Path | None:
    """Resolve a split's image directory robustly across Roboflow and Kaggle layouts."""
    candidates: list[Path] = []
    if isinstance(raw_spec, str) and raw_spec.strip():
        spec_path = Path(raw_spec.strip())
        if spec_path.is_absolute():
            candidates.append(spec_path)
        else:
            candidates.append((source_dir / spec_path).resolve())
            trimmed = spec_path
            while trimmed.parts and trimmed.parts[0] == "..":
                trimmed = Path(*trimmed.parts[1:])
                candidates.append((source_dir / trimmed).resolve())

    for fb in fallbacks:
        candidates.append((source_dir / fb).resolve())

    for candidate in candidates:
        if candidate.is_dir():
            if (candidate / "images").is_dir():
                return candidate / "images"
            return candidate
    return None


def _resolve_labels_dir(images_dir: Path) -> Path:
    """Locate the YOLO labels directory corresponding to an images directory."""
    if images_dir.name == "images":
        sibling = images_dir.parent / "labels"
        if sibling.is_dir():
            return sibling
    if images_dir.parent.name == "images":
        parallel = images_dir.parent.parent / "labels" / images_dir.name
        if parallel.is_dir():
            return parallel
    return images_dir


def _clamp_unit(value: float, tol: float = 1e-5) -> float | None:
    """Clamp tiny floating-point overshoot within [0, 1]; return None if out of bounds."""
    if -tol <= value < 0.0:
        return 0.0
    if 1.0 < value <= 1.0 + tol:
        return 1.0
    if 0.0 <= value <= 1.0:
        return value
    return None


def _parse_label_file(
    label_path: Path,
    source_names: list[str],
    config: ClassesConfig,
    mode: str,
    dropped_counter: Counter[str],
) -> tuple[list[tuple[str, float, float, float, float]], int]:
    """Parse and validate a YOLO .txt label file. Returns (valid_boxes, invalid_lines)."""
    if not label_path.is_file():
        return [], 0

    valid_boxes: list[tuple[str, float, float, float, float]] = []
    invalid_lines = 0

    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            invalid_lines += 1
            continue
        try:
            raw_cls_idx = int(float(parts[0]))
            cx_raw, cy_raw, w_raw, h_raw = (float(x) for x in parts[1:5])
        except ValueError:
            invalid_lines += 1
            continue

        if raw_cls_idx < 0 or raw_cls_idx >= len(source_names):
            invalid_lines += 1
            continue

        cx = _clamp_unit(cx_raw)
        cy = _clamp_unit(cy_raw)
        w = _clamp_unit(w_raw)
        h = _clamp_unit(h_raw)
        if cx is None or cy is None or w is None or h is None or w <= 0.0 or h <= 0.0:
            invalid_lines += 1
            continue

        raw_name = source_names[raw_cls_idx]
        mapped_name = map_class_name(raw_name, config, mode)
        if mapped_name is None:
            dropped_counter[raw_name] += 1
            continue

        valid_boxes.append((mapped_name, cx, cy, w, h))

    return valid_boxes, invalid_lines


def _collect_split_samples(
    images_dir: Path | None,
    source_names: list[str],
    config: ClassesConfig,
    mode: str,
    dropped_counter: Counter[str],
) -> tuple[list[LabeledSample], int, int]:
    """Collect valid labeled image samples from a split directory."""
    if images_dir is None or not images_dir.is_dir():
        return [], 0, 0

    labels_dir = _resolve_labels_dir(images_dir)
    image_files = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    samples: list[LabeledSample] = []
    invalid_lines = 0
    skipped_empty = 0

    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        boxes, bad_count = _parse_label_file(
            label_path, source_names, config, mode, dropped_counter
        )
        invalid_lines += bad_count
        if not boxes:
            skipped_empty += 1
            continue
        samples.append(LabeledSample(image_path=img_path, boxes=boxes))

    return samples, invalid_lines, skipped_empty


def _fill_missing_splits(
    split_samples: dict[str, list[LabeledSample]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[LabeledSample]]:
    """Deterministically create missing val/test splits from train when needed."""
    train = list(split_samples["train"])
    val = list(split_samples["val"])
    test = list(split_samples["test"])

    if not train or (val and test):
        return {"train": train, "val": val, "test": test}

    rng = random.Random(seed)
    rng.shuffle(train)

    total = len(train)
    need_val = not val
    need_test = not test

    val_count = max(1, round(total * val_ratio)) if need_val and total >= 3 else 0
    test_count = max(1, round(total * test_ratio)) if need_test and total >= 4 else 0

    # Keep at least 1 sample in train.
    while val_count + test_count >= total and (val_count > 0 or test_count > 0):
        if test_count >= val_count and test_count > 0:
            test_count -= 1
        elif val_count > 0:
            val_count -= 1

    cursor = 0
    if need_val and val_count > 0:
        val = train[cursor : cursor + val_count]
        cursor += val_count
    if need_test and test_count > 0:
        test = train[cursor : cursor + test_count]
        cursor += test_count
    train = train[cursor:]

    return {"train": train, "val": val, "test": test}


def _ordered_class_list(
    present_classes: set[str],
    canonical_classes: list[str],
) -> list[str]:
    """Order classes reproducibly: canonical order first, then sorted extras."""
    canonical_set = set(canonical_classes)
    ordered = [c for c in canonical_classes if c in present_classes]
    extras = sorted(c for c in present_classes if c not in canonical_set)
    return ordered + extras


def prepare_dataset(
    source_dir: Path,
    output_dir: Path,
    classes_config_path: Path = DEFAULT_CLASSES_CONFIG,
    mode: str = "normalize",
    min_boxes: int = 1,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Clean, normalize, split, and export a YOLO dataset ready for Ultralytics."""
    if mode not in {"normalize", "canonical"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if min_boxes < 1:
        raise ValueError("min_boxes must be >= 1")
    if not (0.0 <= val_ratio < 0.5 and 0.0 <= test_ratio < 0.5 and val_ratio + test_ratio < 0.9):
        raise ValueError("Invalid val_ratio/test_ratio split fractions.")

    data_yaml_path = source_dir / "data.yaml"
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"Expected data.yaml inside source directory: {source_dir}")

    config = load_classes_config(classes_config_path)
    source_yaml = load_yaml_file(data_yaml_path)
    source_names = extract_source_class_names(source_yaml)

    split_dirs = {
        "train": _resolve_images_dir(
            source_dir, source_yaml.get("train"), ["train/images", "images/train", "train"]
        ),
        "val": _resolve_images_dir(
            source_dir,
            source_yaml.get("val"),
            ["valid/images", "val/images", "images/valid", "images/val", "valid", "val"],
        ),
        "test": _resolve_images_dir(
            source_dir, source_yaml.get("test"), ["test/images", "images/test", "test"]
        ),
    }

    dropped_counter: Counter[str] = Counter()
    raw_samples: dict[str, list[LabeledSample]] = {}
    total_invalid_lines = 0
    total_skipped_empty = 0

    for split_name, img_dir in split_dirs.items():
        samples, bad_lines, skipped_empty = _collect_split_samples(
            img_dir, source_names, config, mode, dropped_counter
        )
        raw_samples[split_name] = samples
        total_invalid_lines += bad_lines
        total_skipped_empty += skipped_empty

    # Count boxes across all splits before applying min_boxes pruning.
    raw_class_counts: Counter[str] = Counter()
    for samples in raw_samples.values():
        for sample in samples:
            for cls_name, *_ in sample.boxes:
                raw_class_counts[cls_name] += 1

    kept_class_set = {cls for cls, count in raw_class_counts.items() if count >= min_boxes}
    pruned_rare = {cls: count for cls, count in raw_class_counts.items() if count < min_boxes}
    for cls, count in pruned_rare.items():
        dropped_counter[f"{cls} (<min_boxes={min_boxes})"] += count

    filtered_samples: dict[str, list[LabeledSample]] = {}
    for split_name, samples in raw_samples.items():
        split_kept: list[LabeledSample] = []
        for sample in samples:
            boxes = [b for b in sample.boxes if b[0] in kept_class_set]
            if boxes:
                split_kept.append(LabeledSample(image_path=sample.image_path, boxes=boxes))
            else:
                total_skipped_empty += 1
        filtered_samples[split_name] = split_kept

    total_images = sum(len(v) for v in filtered_samples.values())
    if total_images == 0 or not kept_class_set:
        raise ValueError(
            "Zero valid labeled images remain after filtering. "
            "Check --mode (try 'normalize' instead of 'canonical') or your dataset labels."
        )

    final_splits = _fill_missing_splits(filtered_samples, val_ratio, test_ratio, seed)
    ordered_classes = _ordered_class_list(kept_class_set, config.canonical_classes)
    class_to_id = {cls: idx for idx, cls in enumerate(ordered_classes)}

    if output_dir.exists():
        shutil.rmtree(output_dir)

    final_box_counts: Counter[str] = Counter()
    split_image_counts: dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        samples = final_splits[split_name]
        images_out = output_dir / split_name / "images"
        labels_out = output_dir / split_name / "labels"
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        split_image_counts[split_name] = len(samples)

        used_stems: set[str] = set()
        for idx, sample in enumerate(samples):
            stem = sample.image_path.stem
            if stem in used_stems:
                stem = f"{stem}_{idx}"
            used_stems.add(stem)

            dst_img = images_out / f"{stem}{sample.image_path.suffix.lower()}"
            shutil.copy2(sample.image_path, dst_img)

            label_lines: list[str] = []
            for cls_name, cx, cy, w, h in sample.boxes:
                cls_id = class_to_id[cls_name]
                label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                final_box_counts[cls_name] += 1

            (labels_out / f"{stem}.txt").write_text(
                "\n".join(label_lines) + "\n", encoding="utf-8"
            )

    display_list = [
        config.display_names.get(cls, cls.replace("_", " ").title())
        for cls in ordered_classes
    ]

    output_yaml: dict[str, Any] = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "val/images" if split_image_counts["val"] > 0 else "train/images",
        "test": "test/images"
        if split_image_counts["test"] > 0
        else ("val/images" if split_image_counts["val"] > 0 else "train/images"),
        "nc": len(ordered_classes),
        "names": ordered_classes,
    }
    dump_yaml_file(output_yaml, output_dir / "data.yaml")
    (output_dir / "labels.txt").write_text("\n".join(display_list) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "source_dir": str(source_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "mode": mode,
        "num_classes": len(ordered_classes),
        "classes": ordered_classes,
        "display_labels": display_list,
        "splits": split_image_counts,
        "total_images": sum(split_image_counts.values()),
        "total_boxes": sum(final_box_counts.values()),
        "class_box_counts": {cls: final_box_counts[cls] for cls in ordered_classes},
        "skipped_empty_images": total_skipped_empty,
        "invalid_label_lines": total_invalid_lines,
        "dropped_annotations": dict(dropped_counter),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    """Print a concise human-readable dataset preparation summary."""
    print(f"Prepared Chefly YOLO dataset -> {summary['output_dir']}")
    print(f"Mode: {summary['mode']} | Classes: {summary['num_classes']} | Total images: {summary['total_images']} | Total boxes: {summary['total_boxes']}")
    splits = summary["splits"]
    print(f"Splits -> train: {splits['train']}, val: {splits['val']}, test: {splits['test']}")
    print(
        f"Cleaned -> skipped_empty_images: {summary['skipped_empty_images']}, "
        f"invalid_label_lines: {summary['invalid_label_lines']}"
    )
    if summary["dropped_annotations"]:
        print(f"Dropped classes/annotations: {summary['dropped_annotations']}")
    print("Top classes by box count:")
    top = sorted(summary["class_box_counts"].items(), key=lambda kv: kv[1], reverse=True)[:15]
    for cls_name, count in top:
        print(f"  - {cls_name}: {count}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for prepare_dataset."""
    parser = argparse.ArgumentParser(
        description="Normalize, clean, and prepare a YOLO ingredient dataset for Chefly."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to raw downloaded YOLO dataset folder containing data.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for cleaned YOLO dataset.",
    )
    parser.add_argument(
        "--classes-config",
        type=Path,
        default=DEFAULT_CLASSES_CONFIG,
        help=f"Path to classes.yaml taxonomy (default: {DEFAULT_CLASSES_CONFIG}).",
    )
    parser.add_argument(
        "--mode",
        choices=["normalize", "canonical"],
        default="normalize",
        help=(
            "'normalize' merges synonyms and keeps all valid ingredient classes; "
            "'canonical' keeps only classes listed in classes.yaml."
        ),
    )
    parser.add_argument(
        "--min-boxes",
        type=int,
        default=1,
        help="Drop classes with fewer than N total boxes (default: 1).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Validation split ratio if source lacks a val/valid split (default: 0.10).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.10,
        help="Test split ratio if source lacks a test split (default: 0.10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = prepare_dataset(
            source_dir=args.source,
            output_dir=args.output,
            classes_config_path=args.classes_config,
            mode=args.mode,
            min_boxes=args.min_boxes,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
    except Exception as exc:  # pragma: no cover - surfaced to CLI users
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
