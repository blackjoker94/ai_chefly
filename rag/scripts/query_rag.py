"""Offline Recipe RAG retriever querying Chefly's SQLite + FTS5 ``recipes.db``."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_recipe_db import (  # noqa: E402
    DEFAULT_DB_PATH,
    normalize_arabic_text,
    normalize_ingredient_query,
)

FTS_RESERVED_KEYWORDS = {"AND", "OR", "NOT", "NEAR"}


def sanitize_fts_query(raw_query: str, use_or: bool = False) -> str:
    """Sanitize EN, Arabic, or Franco text into a safe SQLite FTS5 MATCH expression."""
    normalized = normalize_arabic_text(raw_query)
    cleaned = re.sub(r"[^0-9A-Za-z_\u0600-\u06FF ]+", " ", normalized)
    tokens: list[str] = []
    for tok in cleaned.split():
        if not tok or tok.upper() in FTS_RESERVED_KEYWORDS:
            continue
        if any("\u0600" <= ch <= "\u06FF" for ch in tok) and tok.startswith("ال") and len(tok) > 3:
            tok = tok[2:]
        tokens.append(tok)
    if not tokens:
        return ""
    separator = " OR " if use_or else " "
    return separator.join(tokens)


ARABIC_DIFFICULTY_MAP = {
    "Easy": "سهل",
    "Medium": "متوسط",
    "Hard": "صعب",
}


def _row_to_ai_recipe(
    row: sqlite3.Row,
    rag_meta: dict[str, Any] | None = None,
    prefer_arabic: bool = False,
) -> dict[str, Any]:
    keys = set(row.keys())
    name = row["name"]
    description = row["description"]
    ingredients = json.loads(row["ingredients_json"])
    steps = json.loads(row["steps_json"])

    if prefer_arabic and {"name_ar", "description_ar", "ingredients_ar_json", "steps_ar_json"} <= keys:
        name_ar = (row["name_ar"] or "").strip()
        desc_ar = (row["description_ar"] or "").strip()
        ings_ar = json.loads(row["ingredients_ar_json"] or "[]")
        steps_ar = json.loads(row["steps_ar_json"] or "[]")
        if name_ar and ings_ar and steps_ar:
            name = name_ar
            description = desc_ar or description
            ingredients = ings_ar
            steps = steps_ar

    recipe: dict[str, Any] = {
        "name": name,
        "description": description,
        "ingredients": ingredients,
        "steps": steps,
        "cookingTimeMinutes": int(row["cooking_time_minutes"]),
        "difficulty": row["difficulty"],
    }
    if rag_meta is not None:
        recipe["_rag"] = rag_meta
    return recipe


def _open_readonly_db(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Recipe database not found at {db_path}. Run build_recipe_db.py first."
        )
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def search_recipes(
    db_path: Path,
    query: str,
    limit: int = 5,
    difficulty: str | None = None,
    max_minutes: int | None = None,
    prefer_arabic: bool = False,
) -> list[dict[str, Any]]:
    """Full-text BM25 search over ``recipes_fts`` with safe AND -> OR fallback."""
    if limit <= 0:
        return []
    and_expr = sanitize_fts_query(query, use_or=False)
    if not and_expr:
        return []

    conn = _open_readonly_db(db_path)
    try:
        rows = _run_fts_query(conn, and_expr, limit, difficulty, max_minutes)
        if not rows:
            or_expr = sanitize_fts_query(query, use_or=True)
            if or_expr and or_expr != and_expr:
                rows = _run_fts_query(conn, or_expr, limit, difficulty, max_minutes)

        return [
            _row_to_ai_recipe(
                row,
                rag_meta={
                    "score": round(-float(row["bm25_score"]), 4),
                    "cuisine": row["cuisine"],
                    "source": row["source"],
                },
                prefer_arabic=prefer_arabic,
            )
            for row in rows
        ]
    finally:
        conn.close()


def _run_fts_query(
    conn: sqlite3.Connection,
    fts_expr: str,
    limit: int,
    difficulty: str | None,
    max_minutes: int | None,
) -> list[sqlite3.Row]:
    where_clauses = ["recipes_fts MATCH ?"]
    params: list[Any] = [fts_expr]

    if difficulty:
        where_clauses.append("LOWER(r.difficulty) = LOWER(?)")
        params.append(difficulty.strip())
    if max_minutes is not None:
        where_clauses.append("r.cooking_time_minutes <= ?")
        params.append(int(max_minutes))

    params.append(int(limit))
    sql = f"""
        SELECT r.*, bm25(recipes_fts, 4.0, 1.5, 2.0, 1.5, 1.0) AS bm25_score
        FROM recipes_fts
        JOIN recipes r ON r.id = CAST(recipes_fts.recipe_id AS INTEGER)
        WHERE {' AND '.join(where_clauses)}
        ORDER BY bm25_score ASC, r.cooking_time_minutes ASC, r.id ASC
        LIMIT ?
    """
    return conn.execute(sql, params).fetchall()


def suggest_from_ingredients(
    db_path: Path,
    ingredients: list[str],
    limit: int = 3,
    cuisine: str | None = None,
    prefer_arabic: bool = False,
) -> list[dict[str, Any]]:
    """Rank recipes by matched pantry ingredients and ingredient coverage."""
    if limit <= 0:
        return []

    tokens = normalize_ingredient_query(ingredients)
    if not tokens:
        return []

    conn = _open_readonly_db(db_path)
    try:
        placeholders = ", ".join("?" for _ in tokens)
        where_parts = [f"ri.token IN ({placeholders})"]
        params: list[Any] = list(tokens)

        if cuisine:
            where_parts.append("LOWER(r.cuisine) = LOWER(?)")
            params.append(cuisine.strip())

        params.append(int(limit))
        sql = f"""
            SELECT
                r.*,
                COUNT(DISTINCT ri.token) AS matched_count,
                GROUP_CONCAT(DISTINCT ri.token) AS matched_tokens
            FROM recipes r
            JOIN recipe_ingredients ri ON ri.recipe_id = r.id
            WHERE {' AND '.join(where_parts)}
            GROUP BY r.id
            ORDER BY
                (
                    (COUNT(DISTINCT ri.token) * 2.0)
                    + ((CAST(COUNT(DISTINCT ri.token) AS REAL) / MAX(1, r.ingredient_count)) * 3.0)
                    + (CASE WHEN r.is_trendy = 1 THEN 0.2 ELSE 0.0 END)
                ) DESC,
                MAX(0, r.ingredient_count - COUNT(DISTINCT ri.token)) ASC,
                r.cooking_time_minutes ASC,
                r.id ASC
            LIMIT ?
        """
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for row in rows:
        matched_count = int(row["matched_count"])
        ing_count = max(1, int(row["ingredient_count"]))
        matched_list = sorted((row["matched_tokens"] or "").split(","))
        results.append(
            _row_to_ai_recipe(
                row,
                rag_meta={
                    "matched_ingredients": matched_list,
                    "matched_count": matched_count,
                    "missing_count": max(0, ing_count - matched_count),
                    "coverage": round(matched_count / ing_count, 3),
                    "cuisine": row["cuisine"],
                    "source": row["source"],
                },
                prefer_arabic=prefer_arabic,
            )
        )
        seen_names.add(row["name"].lower())

    if len(results) < limit:
        or_query = " ".join(tok.replace("_", " ") for tok in tokens)
        fallback = search_recipes(db_path, or_query, limit=limit * 2, prefer_arabic=prefer_arabic)
        for item in fallback:
            if item["name"].lower() in seen_names:
                continue
            results.append(item)
            seen_names.add(item["name"].lower())
            if len(results) >= limit:
                break

    return results[:limit]


def get_trendy_recipes(
    db_path: Path,
    limit: int = 5,
    prefer_arabic: bool = False,
) -> list[dict[str, Any]]:
    """Return curated trendy recipes in Chefly's ``AiRecipe`` format."""
    if limit <= 0:
        return []
    conn = _open_readonly_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT *
            FROM recipes
            WHERE is_trendy = 1
            ORDER BY cooking_time_minutes ASC, id ASC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [
            _row_to_ai_recipe(
                row,
                rag_meta={"cuisine": row["cuisine"], "source": row["source"], "is_trendy": True},
                prefer_arabic=prefer_arabic,
            )
            for row in rows
        ]
    finally:
        conn.close()


def format_rag_context(
    recipes: list[dict[str, Any]],
    max_chars: int = 1800,
    full_recipe: bool = False,
    prefer_arabic: bool = False,
) -> str:
    """Format retrieved recipes as compact grounding context for the Chef LLM."""
    if not recipes or max_chars <= 0:
        return ""

    blocks: list[str] = []
    current_len = 0
    for idx, recipe in enumerate(recipes, start=1):
        raw_ings = recipe.get("ingredients", [])
        raw_steps = recipe.get("steps", [])
        if prefer_arabic:
            diff_ar = ARABIC_DIFFICULTY_MAP.get(str(recipe.get("difficulty", "Medium")), "متوسط")
            ing_list = raw_ings if full_recipe else raw_ings[:8]
            ing_preview = "، ".join(ing_list)
            steps_preview = (
                " ".join(f"{i}. {s}" for i, s in enumerate(raw_steps, start=1))
                if full_recipe
                else " ".join(raw_steps[:2])
            )
            block = (
                f"{idx}. {recipe['name']} ({recipe['cookingTimeMinutes']} دقيقة، {diff_ar})\n"
                f"   المكونات: {ing_preview}\n"
                f"   الخطوات: {steps_preview}"
            )
        else:
            ing_list = raw_ings if full_recipe else raw_ings[:8]
            ing_preview = ", ".join(ing_list)
            steps_preview = (
                " ".join(f"{i}. {s}" for i, s in enumerate(raw_steps, start=1))
                if full_recipe
                else " ".join(raw_steps[:2])
            )
            block = (
                f"{idx}. {recipe['name']} ({recipe['cookingTimeMinutes']} min, {recipe['difficulty']})\n"
                f"   Ingredients: {ing_preview}\n"
                f"   Method: {steps_preview}"
            )
        added_len = len(block) + (2 if blocks else 0)
        if current_len + added_len > max_chars:
            if not blocks:
                return block[: max(0, max_chars - 3)] + "..." if max_chars > 3 else block[:max_chars]
            break
        blocks.append(block)
        current_len += added_len

    return "\n\n".join(blocks)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for query_rag."""
    parser = argparse.ArgumentParser(description="Query Chefly's offline recipes.db.")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite recipes.db (default: {DEFAULT_DB_PATH}).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ing_cmd = sub.add_parser("ingredients", help="Suggest recipes from available ingredients.")
    ing_cmd.add_argument("items", help="Comma-separated ingredient list, e.g. 'Eggs, Tomatoes, Onion'")
    ing_cmd.add_argument("--limit", type=int, default=3)
    ing_cmd.add_argument("--cuisine", default=None)
    ing_cmd.add_argument("--arabic", action="store_true")

    search_cmd = sub.add_parser("search", help="Full-text search recipes via FTS5.")
    search_cmd.add_argument("query", help="Search keywords, e.g. 'quick egyptian lentils'")
    search_cmd.add_argument("--limit", type=int, default=5)
    search_cmd.add_argument("--difficulty", default=None)
    search_cmd.add_argument("--max-minutes", type=int, default=None)
    search_cmd.add_argument("--arabic", action="store_true")

    trendy_cmd = sub.add_parser("trendy", help="Fetch curated trendy recipes.")
    trendy_cmd.add_argument("--limit", type=int, default=5)
    trendy_cmd.add_argument("--arabic", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ingredients":
            items = [
                part.strip()
                for part in re.split(r"[,،]+|\s+و\s+", args.items)
                if part.strip()
            ]
            results = suggest_from_ingredients(
                args.db, items, limit=args.limit, cuisine=args.cuisine, prefer_arabic=args.arabic
            )
        elif args.command == "search":
            results = search_recipes(
                args.db,
                args.query,
                limit=args.limit,
                difficulty=args.difficulty,
                max_minutes=args.max_minutes,
                prefer_arabic=args.arabic,
            )
        else:
            results = get_trendy_recipes(args.db, limit=args.limit, prefer_arabic=args.arabic)
    except Exception as exc:  # pragma: no cover
        print(f"Query error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
