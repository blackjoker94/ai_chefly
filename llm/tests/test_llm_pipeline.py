"""Deterministic unit tests for llm/scripts and llm/eval."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

LLM_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = LLM_DIR / "scripts"
EVAL_DIR = LLM_DIR / "eval"

for p in (SCRIPTS_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_dataset import build_dataset, transform_recipe_for_goal  # noqa: E402
from create_manifest import build_manifest  # noqa: E402
from evaluate_model import (  # noqa: E402
    generate_benchmark_report,
    score_prediction,
    validate_ai_recipe,
)


class LlmPipelineTests(unittest.TestCase):
    def test_build_dataset_produces_all_five_tasks_with_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "raw"
            stats_path = tmp_path / "stats.json"

            stats = build_dataset(
                output_dir=out_dir,
                stats_output=stats_path,
                total_examples=200,
                seed=42,
            )

            self.assertEqual(stats["total_examples"], 200)
            self.assertEqual(
                set(stats["task_counts"].keys()),
                {
                    "chat",
                    "generateRecipe",
                    "optimizeRecipe",
                    "suggestFromIngredients",
                    "trendyRecipes",
                },
            )
            self.assertEqual(stats["validation"]["leakage_train_test"], 0)
            self.assertEqual(stats["validation"]["leakage_train_val"], 0)
            self.assertEqual(stats["validation"]["schema_valid_pct"], 100.0)
            self.assertEqual(set(stats["language_counts"].keys()), {"en", "ar_eg", "franco"})
            self.assertTrue((out_dir / "train.jsonl").is_file())
            self.assertTrue((out_dir / "val.jsonl").is_file())
            self.assertTrue((out_dir / "test.jsonl").is_file())

    def test_transform_recipe_for_goal_preserves_valid_ai_recipe_schema(self) -> None:
        base_recipe = {
            "name": "Creamy Chicken Pasta",
            "description": "Chicken pasta in garlic butter sauce.",
            "ingredients": [
                "300 g pasta",
                "400 g chicken breast",
                "2 tbsp butter",
                "1 cup heavy cream",
            ],
            "steps": [
                "Boil pasta until al dente.",
                "Sear chicken in butter and simmer with cream.",
            ],
            "cookingTimeMinutes": 30,
            "difficulty": "Medium",
        }

        for goal in ("Healthier", "Vegan", "Faster", "Budget-friendly", "High-protein", "Low-carb"):
            transformed = transform_recipe_for_goal(base_recipe, goal)
            self.assertEqual(validate_ai_recipe(transformed), [])

    def test_score_prediction_validates_strict_json_and_fence_fallback(self) -> None:
        valid_obj = {
            "name": "Quick Omelette",
            "description": "Fluffy egg omelette.",
            "ingredients": ["3 eggs", "1 tbsp butter"],
            "steps": ["Whisk eggs.", "Cook in butter."],
            "cookingTimeMinutes": 8,
            "difficulty": "Easy",
        }
        raw_res = score_prediction("generateRecipe", json.dumps(valid_obj))
        fenced_res = score_prediction(
            "generateRecipe", f"```json\n{json.dumps(valid_obj)}\n```"
        )

        self.assertTrue(raw_res["passed"])
        self.assertTrue(raw_res["strict_raw_json"])
        self.assertTrue(fenced_res["passed"])
        self.assertFalse(fenced_res["strict_raw_json"])

    def test_score_prediction_enforces_exact_list_counts(self) -> None:
        item = {
            "name": "Tomato Pasta",
            "description": "Simple pasta.",
            "ingredients": ["200 g pasta", "2 tomatoes"],
            "steps": ["Boil pasta.", "Toss with tomatoes."],
            "cookingTimeMinutes": 15,
            "difficulty": "Easy",
        }
        two_items = json.dumps([item, item])
        three_items = json.dumps([item, item, item])

        bad = score_prediction("suggestFromIngredients", two_items)
        good = score_prediction("suggestFromIngredients", three_items)

        self.assertFalse(bad["exact_count_ok"])
        self.assertFalse(bad["passed"])
        self.assertTrue(good["exact_count_ok"])
        self.assertTrue(good["passed"])

    def test_score_prediction_detects_off_topic_refusal_with_redirect(self) -> None:
        refusal = (
            "I'm sorry, I can only help with food, cooking, recipes, and nutrition. "
            "Ask me about a meal you want to cook instead!"
        )
        non_refusal = "To fix a Python syntax error, check your indentation on line 4."

        self.assertTrue(score_prediction("chat", refusal, is_off_topic=True)["passed"])
        self.assertFalse(score_prediction("chat", non_refusal, is_off_topic=True)["passed"])

    def test_score_prediction_detects_arabic_and_franco_refusal_with_redirect(self) -> None:
        ar_refusal = (
            "معلش، أنا شيفلي وبساعد بس في الأكل والطبخ والوصفات والتغذية. "
            "قولي عندك مكونات إيه في التلاجة وأنا أساعدك!"
        )
        fr_refusal = (
            "asef, ana chefly basa3ed bas fel akl wel tabkh wel wasafat. "
            "2olly 3andak eh fel tallaga!"
        )
        non_refusal = "تقدر تكتب كود بايثون باستخدام مكتبة requests بسهولة."

        self.assertTrue(score_prediction("chat", ar_refusal, is_off_topic=True)["passed"])
        self.assertTrue(score_prediction("chat", fr_refusal, is_off_topic=True)["passed"])
        self.assertFalse(score_prediction("chat", non_refusal, is_off_topic=True)["passed"])

    def test_create_manifest_computes_sha256_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "chefly-test.gguf"
            payload = b"chefly-quantized-weights"
            model_file.write_bytes(payload)
            expected_hash = hashlib.sha256(payload).hexdigest()

            manifest = build_manifest(
                model_path=model_file,
                download_url="https://huggingface.co/user/repo/resolve/main/chefly-test.gguf",
            )

            self.assertEqual(manifest["sha256"], expected_hash)
            self.assertEqual(manifest["size_bytes"], len(payload))
            self.assertTrue(manifest["within_size_budget"])

            report = generate_benchmark_report(
                {"overall_pass_pct": 55.0, "valid_json_pct": 50.0},
                {"overall_pass_pct": 96.0, "valid_json_pct": 98.0},
            )
            self.assertIn("+41.0%", report)


if __name__ == "__main__":
    unittest.main()
