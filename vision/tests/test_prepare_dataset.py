"""Deterministic unit tests for vision/scripts/prepare_dataset.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_dataset import DEFAULT_CLASSES_CONFIG, prepare_dataset  # noqa: E402


def _write_fake_dataset(
    root: Path,
    names: list[str],
    train_items: dict[str, str],
    val_items: dict[str, str] | None = None,
    test_items: dict[str, str] | None = None,
    use_roboflow_relative_paths: bool = False,
) -> None:
    """Create a minimal YOLO-formatted directory structure on disk."""
    splits: dict[str, dict[str, str]] = {"train": train_items}
    if val_items is not None:
        splits["valid" if use_roboflow_relative_paths else "val"] = val_items
    if test_items is not None:
        splits["test"] = test_items

    for split_dir_name, items in splits.items():
        img_dir = root / split_dir_name / "images"
        lbl_dir = root / split_dir_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem, label_text in items.items():
            (img_dir / f"{stem}.jpg").write_bytes(b"fake-jpg-bytes")
            (lbl_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    names_lines = "\n".join(f"  - {n}" for n in names)
    if use_roboflow_relative_paths:
        yaml_text = (
            "train: ../train/images\n"
            "val: ../valid/images\n"
            "test: ../test/images\n"
            f"nc: {len(names)}\n"
            f"names:\n{names_lines}\n"
        )
    else:
        yaml_text = (
            "train: train/images\n"
            "val: val/images\n"
            f"nc: {len(names)}\n"
            f"names:\n{names_lines}\n"
        )
    (root / "data.yaml").write_text(yaml_text, encoding="utf-8")


class PrepareDatasetTests(unittest.TestCase):
    def test_normalizes_synonyms_and_writes_display_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            out = tmp_path / "clean"
            _write_fake_dataset(
                src,
                names=["Tomatoes", "cherry_tomato", "eggs"],
                train_items={
                    "img1": "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n",
                    "img2": "2 0.4 0.4 0.2 0.2\n",
                },
                val_items={"val1": "0 0.5 0.5 0.3 0.3\n"},
                test_items={"test1": "2 0.5 0.5 0.3 0.3\n"},
                use_roboflow_relative_paths=True,
            )

            summary = prepare_dataset(src, out, DEFAULT_CLASSES_CONFIG, mode="normalize")

            self.assertEqual(summary["classes"], ["egg", "tomato"])
            self.assertEqual(summary["display_labels"], ["Eggs", "Tomatoes"])
            self.assertEqual(summary["class_box_counts"], {"egg": 2, "tomato": 3})
            labels_txt = (out / "labels.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(labels_txt, ["Eggs", "Tomatoes"])

    def test_canonical_mode_drops_unmapped_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            out = tmp_path / "clean"
            _write_fake_dataset(
                src,
                names=["tomatoes", "soda_can"],
                train_items={
                    "img1": "0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n",
                    "img2": "1 0.5 0.5 0.2 0.2\n",
                },
                val_items={"val1": "0 0.5 0.5 0.2 0.2\n"},
            )

            summary = prepare_dataset(src, out, DEFAULT_CLASSES_CONFIG, mode="canonical")

            self.assertEqual(summary["classes"], ["tomato"])
            self.assertEqual(summary["total_images"], 2)
            self.assertEqual(summary["dropped_annotations"], {"soda_can": 2})

    def test_normalize_mode_retains_extra_ingredient_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            out = tmp_path / "clean"
            _write_fake_dataset(
                src,
                names=["Tomatoes", "Sweet-Basil"],
                train_items={"img1": "0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n"},
                val_items={"val1": "1 0.5 0.5 0.2 0.2\n"},
            )

            summary = prepare_dataset(src, out, DEFAULT_CLASSES_CONFIG, mode="normalize")

            self.assertEqual(summary["classes"], ["tomato", "sweet_basil"])
            self.assertEqual(summary["display_labels"], ["Tomatoes", "Sweet Basil"])

    def test_filters_malformed_and_out_of_range_bounding_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            out = tmp_path / "clean"
            _write_fake_dataset(
                src,
                names=["egg"],
                train_items={
                    "good_and_bad": (
                        "0 0.5 0.5 0.2 0.2\n"
                        "99 0.5 0.5 0.2 0.2\n"
                        "0 1.4 0.5 0.2 0.2\n"
                        "0 0.5 0.5 0.0 0.2\n"
                        "bad_line\n"
                    ),
                },
                val_items={"val1": "0 0.5 0.5 0.2 0.2\n"},
            )

            summary = prepare_dataset(src, out, DEFAULT_CLASSES_CONFIG, mode="canonical")

            self.assertEqual(summary["invalid_label_lines"], 4)
            self.assertEqual(summary["total_boxes"], 2)

    def test_creates_deterministic_val_and_test_splits_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            out_a = tmp_path / "clean_a"
            out_b = tmp_path / "clean_b"
            train_items = {f"img_{i:02d}": "0 0.5 0.5 0.2 0.2\n" for i in range(10)}
            _write_fake_dataset(src, names=["egg"], train_items=train_items)

            summary_a = prepare_dataset(src, out_a, DEFAULT_CLASSES_CONFIG, seed=123)
            summary_b = prepare_dataset(src, out_b, DEFAULT_CLASSES_CONFIG, seed=123)

            self.assertEqual(summary_a["splits"], {"train": 8, "val": 1, "test": 1})
            self.assertEqual(summary_a["splits"], summary_b["splits"])
            val_files_a = [p.name for p in (out_a / "val" / "images").iterdir()]
            val_files_b = [p.name for p in (out_b / "val" / "images").iterdir()]
            self.assertEqual(val_files_a, val_files_b)

    def test_raises_when_zero_valid_annotations_remain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            out = tmp_path / "clean"
            _write_fake_dataset(
                src,
                names=["non_food_item"],
                train_items={"img1": "0 0.5 0.5 0.2 0.2\n"},
            )

            with self.assertRaises(ValueError):
                prepare_dataset(src, out, DEFAULT_CLASSES_CONFIG, mode="canonical")


if __name__ == "__main__":
    unittest.main()
