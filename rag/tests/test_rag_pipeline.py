"""Deterministic unit tests for build_recipe_db.py and query_rag.py."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_recipe_db import build_recipe_db, extract_ingredient_tokens  # noqa: E402
from query_rag import (  # noqa: E402
    format_rag_context,
    get_trendy_recipes,
    search_recipes,
    suggest_from_ingredients,
)


def _sample_recipes() -> list[dict]:
    return [
        {
            "name": "Quick Shakshuka",
            "description": "Eggs poached in spiced tomato onion sauce.",
            "ingredients": ["4 large eggs", "3 ripe tomatoes", "1 onion", "2 cloves garlic"],
            "steps": ["Saute onion and garlic.", "Simmer tomatoes.", "Poach eggs in sauce."],
            "cookingTimeMinutes": 20,
            "difficulty": "Easy",
            "cuisine": "Egyptian",
            "tags": ["egyptian", "breakfast"],
            "is_trendy": True,
        },
        {
            "name": "Tomato Pasta Bowl",
            "description": "Simple garlic tomato pasta for busy nights.",
            "ingredients": [
                "300 g spaghetti pasta",
                "4 tomatoes",
                "3 cloves garlic",
                "2 tbsp olive oil",
                "50 g cheddar cheese",
                "1 onion",
            ],
            "steps": ["Boil pasta.", "Cook tomato garlic sauce.", "Toss with cheese."],
            "cookingTimeMinutes": 18,
            "difficulty": "Easy",
            "cuisine": "Italian",
            "tags": ["pasta", "quick"],
            "is_trendy": False,
        },
    ]


class RagPipelineTests(unittest.TestCase):
    def test_extract_ingredient_tokens_normalizes_quantities_and_synonyms(self) -> None:
        tokens = extract_ingredient_tokens(
            [
                "3 large eggs",
                "2 cloves minced garlic",
                "2 tbsp olive oil",
                "1 red bell pepper, diced",
            ]
        )
        self.assertEqual(tokens, ["bell_pepper", "egg", "garlic", "olive_oil"])

    def test_build_recipe_db_creates_schema_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            db_path = tmp_path / "recipes.db"
            recipes = _sample_recipes()
            # Add a duplicate slug and an invalid record (only 1 ingredient)
            recipes.append(dict(recipes[0]))
            recipes.append(
                {
                    "name": "Broken Dish",
                    "ingredients": ["1 egg"],
                    "steps": ["Only one step"],
                    "cookingTimeMinutes": 10,
                }
            )
            curated.write_text(json.dumps(recipes), encoding="utf-8")

            summary = build_recipe_db(output_path=db_path, curated_path=curated)

            self.assertEqual(summary["total_recipes"], 2)
            self.assertEqual(summary["duplicate_rows_skipped"], 1)
            self.assertEqual(summary["invalid_rows_skipped"], 1)

            conn = sqlite3.connect(db_path)
            try:
                fts_rows = conn.execute("SELECT COUNT(*) FROM recipes_fts").fetchone()[0]
                meta_total = conn.execute(
                    "SELECT value FROM metadata WHERE key = 'total_recipes'"
                ).fetchone()[0]
            finally:
                conn.close()

            self.assertEqual(fts_rows, 2)
            self.assertEqual(meta_total, "2")

    def test_build_recipe_db_ingests_external_csv_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            csv_path = tmp_path / "extra.csv"
            db_path = tmp_path / "recipes.db"
            curated.write_text(json.dumps(_sample_recipes()), encoding="utf-8")
            csv_path.write_text(
                'name,minutes,ingredients,steps,description,tags\n'
                '"Garlic Butter Rice",15,"[\'1 cup rice\', \'2 cloves garlic\', \'1 tbsp butter\']",'
                '"[\'Melt butter.\', \'Toast garlic and rice.\', \'Simmer until fluffy.\']",'
                '"Fast buttery garlic rice.","[\'quick\', \'side\']"\n',
                encoding="utf-8",
            )

            summary = build_recipe_db(
                output_path=db_path, curated_path=curated, extra_files=[csv_path]
            )
            self.assertEqual(summary["total_recipes"], 3)

    def test_suggest_from_ingredients_ranks_higher_coverage_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            db_path = tmp_path / "recipes.db"
            curated.write_text(json.dumps(_sample_recipes()), encoding="utf-8")
            build_recipe_db(output_path=db_path, curated_path=curated)

            results = suggest_from_ingredients(
                db_path, ["Eggs", "Tomatoes", "Onion", "Garlic"], limit=2
            )

            self.assertEqual(results[0]["name"], "Quick Shakshuka")
            self.assertEqual(
                set(results[0].keys()) - {"_rag"},
                {
                    "name",
                    "description",
                    "ingredients",
                    "steps",
                    "cookingTimeMinutes",
                    "difficulty",
                },
            )

    def test_search_recipes_stems_plurals_and_sanitizes_punctuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            db_path = tmp_path / "recipes.db"
            curated.write_text(json.dumps(_sample_recipes()), encoding="utf-8")
            build_recipe_db(output_path=db_path, curated_path=curated)

            results = search_recipes(db_path, 'tomatoes "pasta" (quick)!', limit=3)

            self.assertTrue(results)
            self.assertEqual(results[0]["name"], "Tomato Pasta Bowl")

    def test_get_trendy_recipes_returns_valid_ai_recipe_dicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            db_path = tmp_path / "recipes.db"
            curated.write_text(json.dumps(_sample_recipes()), encoding="utf-8")
            build_recipe_db(output_path=db_path, curated_path=curated)

            trendy = get_trendy_recipes(db_path, limit=5)

            self.assertEqual(len(trendy), 1)
            self.assertEqual(trendy[0]["name"], "Quick Shakshuka")
            self.assertEqual(trendy[0]["difficulty"], "Easy")

    def test_format_rag_context_respects_max_chars(self) -> None:
        context = format_rag_context(_sample_recipes(), max_chars=140)
        self.assertTrue(context)
        self.assertLessEqual(len(context), 140)

    def test_suggest_from_arabic_and_franco_ingredients(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            db_path = tmp_path / "recipes.db"
            curated.write_text(json.dumps(_sample_recipes()), encoding="utf-8")
            build_recipe_db(output_path=db_path, curated_path=curated)

            ar_res = suggest_from_ingredients(db_path, ["بيض", "طماطم", "بصل"], limit=2)
            franco_res = suggest_from_ingredients(db_path, ["beid", "tamatem", "basal"], limit=2)

            self.assertEqual(ar_res[0]["name"], "Quick Shakshuka")
            self.assertEqual(franco_res[0]["name"], "Quick Shakshuka")

    def test_search_recipes_matches_arabic_and_franco_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            curated = tmp_path / "curated.json"
            db_path = tmp_path / "recipes.db"
            sample = _sample_recipes()
            sample[0]["name"] = "Egyptian Koshari"
            curated.write_text(json.dumps(sample), encoding="utf-8")
            build_recipe_db(output_path=db_path, curated_path=curated)

            ar_search = search_recipes(db_path, "كشري", limit=2)
            franco_search = search_recipes(db_path, "koshary", limit=2)

            self.assertEqual(ar_search[0]["name"], "Egyptian Koshari")
            self.assertEqual(franco_search[0]["name"], "Egyptian Koshari")


if __name__ == "__main__":
    unittest.main()
