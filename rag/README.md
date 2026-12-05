# Phase 2 — Offline Recipe RAG (`rag/`)

Builds a fast, zero-dependency **SQLite + FTS5** offline recipe database (`exports/rag/recipes.db`) aligned with Chefly's `AiRecipe` schema and Phase 1's ingredient classes (`vision/configs/classes.yaml`).

---

## Quick Start (Runs 100% Locally on Python 3 Stdlib)

```powershell
# 1. Build exports/rag/recipes.db
python rag/scripts/build_recipe_db.py

# 2. Run the 50-query schema, latency (<50 ms), and relevance benchmark
python rag/scripts/eval_rag.py

# 3. Try queries from your terminal
python rag/scripts/query_rag.py ingredients "Eggs, Tomatoes, Onion"
python rag/scripts/query_rag.py search "quick egyptian lentils"
python rag/scripts/query_rag.py trendy

# 4. Run unit tests
python -m unittest discover -s rag/tests -v
```

---

## Expanding to 10,000+ Recipes (Optional Kaggle CSV)

`build_recipe_db.py` accepts Food.com (`RAW_recipes.csv`) or RecipeNLG-style CSV/JSON/JSONL files via `--extra-files` while keeping curated Egyptian & trendy dishes first:

```powershell
python rag/scripts/build_recipe_db.py --extra-files path\to\RAW_recipes.csv --max-recipes 10000
```

---

## SQLite Schema (`recipes.db`)

- **`recipes`**: Core `AiRecipe` payload (`name`, `description`, `ingredients_json`, `steps_json`, `cooking_time_minutes`, `difficulty`) plus `cuisine`, `tags_json`, `is_trendy`, `ingredient_count`, `source`.
- **`recipe_ingredients`**: Normalized `(recipe_id, token)` lookup table indexed by `token` for instant pantry coverage ranking.
- **`recipes_fts`**: Standalone SQLite `FTS5` virtual table (`porter unicode61` tokenizer) for BM25 full-text search.
- **`metadata`**: Build timestamp, schema version, and recipe counts.

### Flutter (`sqflite`) Query Templates for Phase 4

```sql
-- 1. Ingredient pantry matching (ranked by matched count + coverage ratio)
SELECT r.*, COUNT(DISTINCT ri.token) AS matched_count
FROM recipes r
JOIN recipe_ingredients ri ON ri.recipe_id = r.id
WHERE ri.token IN (?, ?, ?)
GROUP BY r.id
ORDER BY
  (COUNT(DISTINCT ri.token) * 2.0) +
  ((CAST(COUNT(DISTINCT ri.token) AS REAL) / MAX(1, r.ingredient_count)) * 3.0) DESC,
  r.cooking_time_minutes ASC
LIMIT 3;

-- 2. Full-text BM25 search
SELECT r.*
FROM recipes_fts
JOIN recipes r ON r.id = CAST(recipes_fts.recipe_id AS INTEGER)
WHERE recipes_fts MATCH ?
ORDER BY bm25(recipes_fts, 4.0, 1.5, 2.0, 1.5, 1.0) ASC
LIMIT 5;

-- 3. Offline trendy dishes
SELECT * FROM recipes WHERE is_trendy = 1 ORDER BY cooking_time_minutes ASC LIMIT 5;
```
