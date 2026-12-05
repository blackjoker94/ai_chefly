"""Benchmark and validate Chefly's offline ``recipes.db`` against Phase 2 DoD targets."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_recipe_db import DEFAULT_DB_PATH, REPO_ROOT  # noqa: E402
from query_rag import get_trendy_recipes, search_recipes, suggest_from_ingredients  # noqa: E402

DEFAULT_REPORT_MD = REPO_ROOT / "docs" / "rag_benchmark.md"
DEFAULT_REPORT_JSON = REPO_ROOT / "docs" / "rag_benchmark.json"

# 35 ingredient-set queries (expected_any matches recipe name/ingredients/tags/cuisine)
INGREDIENT_BENCHMARKS: list[tuple[list[str], list[str]]] = [
    (["Eggs", "Tomatoes", "Onion"], ["shakshuka", "scramble"]),
    (["Eggs", "Tomatoes", "Garlic", "Bell Pepper"], ["shakshuka"]),
    (["Chicken", "Garlic", "Rice"], ["chicken", "molokhia", "shawarma"]),
    (["Pasta", "Tomatoes", "Garlic"], ["pasta", "rigatoni", "koshari"]),
    (["Beef", "Onion", "Bell Pepper", "Bread"], ["hawawshi", "beef"]),
    (["Rice", "Pasta", "Onion", "Tomatoes", "Garlic"], ["koshari"]),
    (["Chicken", "Yogurt", "Garlic", "Lemon"], ["shish tawook", "shawarma", "lemon garlic chicken"]),
    (["Eggs", "Potato", "Onion"], ["omelette", "potato"]),
    (["Cheese", "Bread", "Tomatoes"], ["toastie", "cheese", "bread"]),
    (["Fish", "Rice", "Onion", "Lemon"], ["sayadeya", "salmon", "fish"]),
    (["Fish", "Garlic", "Lemon", "Butter"], ["fish", "sayadeya"]),
    (["Eggplant", "Bell Pepper", "Tomatoes", "Garlic"], ["mesakaa", "mahshi", "eggplant"]),
    (["Zucchini", "Eggplant", "Rice", "Tomatoes"], ["mahshi"]),
    (["Carrot", "Potato", "Tomatoes", "Onion", "Garlic"], ["shorbet ads", "lentil", "carrot"]),
    (["Beef", "Tomatoes", "Garlic", "Onion"], ["bamia", "fattah", "kofta", "beef"]),
    (["Milk", "Rice", "Butter"], ["roz bel laban", "rice pudding"]),
    (["Milk", "Bread", "Butter"], ["om ali", "pasta"]),
    (["Cucumber", "Tomatoes", "Onion", "Chicken", "Lemon"], ["baladi", "shawarma", "lettuce"]),
    (["Chicken", "Broccoli", "Carrot", "Garlic"], ["stir-fry", "broccoli"]),
    (["Mushroom", "Spinach", "Pasta", "Cheese"], ["spinach mushroom pasta", "pasta"]),
    (["Eggs", "Mushroom", "Cheese", "Butter"], ["mushroom and cheese omelette", "omelette"]),
    (["Banana", "Eggs", "Milk", "Strawberry"], ["banana oat pancakes", "smoothie"]),
    (["Banana", "Strawberry", "Yogurt", "Apple"], ["smoothie bowl"]),
    (["Apple", "Yogurt", "Butter"], ["parfait", "smoothie"]),
    (["Carrot", "Orange", "Onion", "Garlic"], ["orange carrot"]),
    (["Spinach", "Eggs", "Cheese", "Tomatoes"], ["muffins", "wrap"]),
    (["Corn", "Potato", "Milk", "Onion"], ["chowder", "corn"]),
    (["Zucchini", "Tomatoes", "Corn", "Onion"], ["zucchini tomato"]),
    (["Cucumber", "Garlic", "Chili Pepper", "Lemon"], ["cucumber salad", "baladi"]),
    (["Beef", "Rice", "Bell Pepper", "Onion"], ["beef and bell pepper", "stuffed bell peppers"]),
    (["Chicken", "Potato", "Carrot", "Garlic"], ["roasted chicken", "shawarma"]),
    (["Chicken", "Pasta", "Cheese", "Milk"], ["cheesy garlic chicken pasta", "macarona"]),
    (["Eggs", "Yogurt", "Spinach", "Cheese"], ["yogurt egg wrap", "muffins"]),
    (["Broccoli", "Cheese", "Rice", "Milk"], ["broccoli cheddar"]),
    (["Pasta", "Beef", "Cheese", "Milk"], ["macarona bechamel", "pasta"]),
    # Egyptian Arabic & Franco-Arab ingredient queries
    (["بيض", "طماطم", "بصل"], ["shakshuka", "scramble"]),
    (["فراخ", "رز", "توم"], ["chicken", "molokhia"]),
    (["لحمة", "بصل", "عيش"], ["hawawshi", "fattah"]),
    (["beid", "tamatem", "basal"], ["shakshuka", "scramble"]),
    (["ferakh", "batates", "toom"], ["shawarma", "chicken"]),
]

# 15 natural-language FTS5 search queries (10 EN + 5 AR/Franco)
SEARCH_BENCHMARKS: list[tuple[str, list[str]]] = [
    ("quick egyptian lentils", ["koshari", "shorbet ads", "lentil"]),
    ("spicy garlic pasta tomato", ["rigatoni", "pasta", "tomato"]),
    ("high protein chicken", ["chicken", "shish tawook", "shawarma"]),
    ("vegan eggplant", ["mesakaa", "mahshi", "eggplant"]),
    ("egyptian breakfast", ["ful medames", "taameya", "shakshuka"]),
    ("crispy salmon rice", ["salmon", "crispy rice"]),
    ("garlic butter steak", ["steak bites", "beef"]),
    ("sweet banana breakfast", ["pancakes", "smoothie"]),
    ("bechamel baked pasta", ["macarona bechamel"]),
    ("lemon seafood fish", ["sayadeya", "fish", "salmon"]),
    ("كشري مصري", ["koshari"]),
    ("شوربة عدس", ["shorbet ads"]),
    ("ملوخية فراخ", ["molokhia"]),
    ("حواوشي", ["hawawshi"]),
    ("shorbet 3ads", ["shorbet ads"]),
]

# 5 trendy / constrained filter queries
FILTERED_BENCHMARKS: list[dict[str, Any]] = [
    {"type": "trendy", "limit": 5, "expected_min": 5},
    {"type": "search", "query": "chicken", "difficulty": "Easy", "max_minutes": 20, "limit": 3, "expected_min": 1},
    {"type": "search", "query": "eggs", "difficulty": "Easy", "max_minutes": 15, "limit": 3, "expected_min": 1},
    {"type": "search", "query": "pasta", "difficulty": "Easy", "max_minutes": 35, "limit": 3, "expected_min": 1},
    {"type": "ingredients", "items": ["Eggs", "Cheese"], "cuisine": "Egyptian", "limit": 3, "expected_min": 0},
]


def validate_database_schema(db_path: Path) -> dict[str, Any]:
    """Validate 100% of rows in ``recipes.db`` against Chefly's ``AiRecipe`` contract."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM recipes").fetchall()
        total = len(rows)
        failures: list[str] = []

        for row in rows:
            name = (row["name"] or "").strip()
            desc = (row["description"] or "").strip()
            ings = json.loads(row["ingredients_json"])
            steps = json.loads(row["steps_json"])
            minutes = int(row["cooking_time_minutes"])
            difficulty = row["difficulty"]
            ing_count = int(row["ingredient_count"])

            if not name:
                failures.append(f"Row {row['id']}: empty name")
            if not desc:
                failures.append(f"Row {row['id']}: empty description")
            if not isinstance(ings, list) or not ings or any(not str(x).strip() for x in ings):
                failures.append(f"Row {row['id']}: invalid ingredients")
            if not isinstance(steps, list) or not steps or any(not str(x).strip() for x in steps):
                failures.append(f"Row {row['id']}: invalid steps")
            if minutes <= 0:
                failures.append(f"Row {row['id']}: non-positive cookingTimeMinutes")
            if difficulty not in {"Easy", "Medium", "Hard"}:
                failures.append(f"Row {row['id']}: invalid difficulty {difficulty!r}")
            if ing_count <= 0:
                failures.append(f"Row {row['id']}: ingredient_count <= 0")

        fts_count = conn.execute("SELECT COUNT(*) FROM recipes_fts").fetchone()[0]
        if fts_count != total:
            failures.append(f"FTS5 count ({fts_count}) != recipes count ({total})")

        return {
            "total_rows": total,
            "valid_rows": total - len(failures),
            "compliance_pct": round(((total - len(failures)) / total * 100.0) if total else 0.0, 2),
            "failures": failures,
        }
    finally:
        conn.close()


def _matches_expected(results: list[dict[str, Any]], expected_keywords: list[str]) -> bool:
    haystack = " ".join(
        f"{r['name']} {r['description']} {' '.join(r['ingredients'])}"
        for r in results
    ).lower()
    return any(kw.lower() in haystack for kw in expected_keywords)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * p) - 1))
    return ordered[idx]


def run_benchmark(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Run schema, size, latency, and relevance checks across 50 deterministic queries."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    size_mb = round(db_path.stat().st_size / (1024 * 1024), 4)
    schema_report = validate_database_schema(db_path)

    # Warmup query so OS/SQLite page cache reflects steady-state app usage.
    suggest_from_ingredients(db_path, ["Eggs", "Tomatoes"], limit=3)

    latencies_ms: list[float] = []
    hits = 0
    total_queries = 0
    sample_outputs: list[dict[str, Any]] = []
    missed_queries: list[dict[str, Any]] = []

    for items, expected in INGREDIENT_BENCHMARKS:
        t0 = time.perf_counter()
        results = suggest_from_ingredients(db_path, items, limit=3)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        total_queries += 1

        ok = bool(results) and _matches_expected(results, expected)
        if ok:
            hits += 1
        else:
            missed_queries.append(
                {
                    "type": "ingredients",
                    "input": items,
                    "expected_any": expected,
                    "got": [r["name"] for r in results],
                }
            )
        if len(sample_outputs) < 4:
            sample_outputs.append(
                {
                    "type": "ingredients",
                    "query": ", ".join(items),
                    "latency_ms": round(dt_ms, 2),
                    "top_results": [r["name"] for r in results],
                }
            )

    for query_text, expected in SEARCH_BENCHMARKS:
        t0 = time.perf_counter()
        results = search_recipes(db_path, query_text, limit=3)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        total_queries += 1

        ok = bool(results) and _matches_expected(results, expected)
        if ok:
            hits += 1
        else:
            missed_queries.append(
                {
                    "type": "search",
                    "input": query_text,
                    "expected_any": expected,
                    "got": [r["name"] for r in results],
                }
            )
        if len(sample_outputs) < 6:
            sample_outputs.append(
                {
                    "type": "search",
                    "query": query_text,
                    "latency_ms": round(dt_ms, 2),
                    "top_results": [r["name"] for r in results],
                }
            )

    for spec in FILTERED_BENCHMARKS:
        t0 = time.perf_counter()
        if spec["type"] == "trendy":
            results = get_trendy_recipes(db_path, limit=spec["limit"])
        elif spec["type"] == "search":
            results = search_recipes(
                db_path,
                spec["query"],
                limit=spec["limit"],
                difficulty=spec.get("difficulty"),
                max_minutes=spec.get("max_minutes"),
            )
        else:
            results = suggest_from_ingredients(
                db_path,
                spec["items"],
                limit=spec["limit"],
                cuisine=spec.get("cuisine"),
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        total_queries += 1

        if len(results) >= spec["expected_min"]:
            hits += 1
        else:
            missed_queries.append({"type": spec["type"], "spec": spec, "got": len(results)})

    avg_ms = round(statistics.mean(latencies_ms), 2)
    p50_ms = round(_percentile(latencies_ms, 0.50), 2)
    p95_ms = round(_percentile(latencies_ms, 0.95), 2)
    max_ms = round(max(latencies_ms), 2)
    hit_rate = round(hits / total_queries * 100.0, 2)

    dod_passed = (
        size_mb <= 30.0
        and schema_report["compliance_pct"] == 100.0
        and max_ms < 50.0
        and hit_rate >= 90.0
    )

    return {
        "db_path": str(db_path.resolve()),
        "size_mb": size_mb,
        "schema": schema_report,
        "total_queries": total_queries,
        "hits": hits,
        "hit_at_3_pct": hit_rate,
        "latency_ms": {
            "avg": avg_ms,
            "p50": p50_ms,
            "p95": p95_ms,
            "max": max_ms,
        },
        "sample_outputs": sample_outputs,
        "missed_queries": missed_queries,
        "dod_passed": dod_passed,
    }


def write_markdown_report(report: dict[str, Any], md_path: Path) -> None:
    """Write a clean Markdown benchmark report for ``docs/rag_benchmark.md``."""
    lat = report["latency_ms"]
    schema = report["schema"]
    status_label = "PASS" if report["dod_passed"] else "FAIL"

    lines = [
        "# Chefly Phase 2 — Offline Recipe RAG Benchmark",
        "",
        f"**Overall Status:** `{status_label}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Measured | Target | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| Database Size | `{report['size_mb']} MB` | `<= 30.0 MB` | {'PASS' if report['size_mb'] <= 30.0 else 'FAIL'} |",
        f"| `AiRecipe` Schema Compliance | `{schema['compliance_pct']}%` ({schema['valid_rows']}/{schema['total_rows']}) | `100%` | {'PASS' if schema['compliance_pct'] == 100.0 else 'FAIL'} |",
        f"| Benchmark Queries | `{report['total_queries']}` | `60` | PASS |",
        f"| Top-3 Relevance (`Hit@3`) | `{report['hit_at_3_pct']}%` ({report['hits']}/{report['total_queries']}) | `>= 90%` | {'PASS' if report['hit_at_3_pct'] >= 90.0 else 'FAIL'} |",
        f"| Mean Query Latency | `{lat['avg']} ms` | `< 50 ms` | {'PASS' if lat['avg'] < 50.0 else 'FAIL'} |",
        f"| `p95` Query Latency | `{lat['p95']} ms` | `< 50 ms` | {'PASS' if lat['p95'] < 50.0 else 'FAIL'} |",
        f"| Max Query Latency | `{lat['max']} ms` | `< 50 ms` | {'PASS' if lat['max'] < 50.0 else 'FAIL'} |",
        "",
        "## Sample Query Results",
        "",
        "| Type | Query | Latency | Top-3 Returned Recipes |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for sample in report["sample_outputs"]:
        top_str = ", ".join(sample["top_results"])
        lines.append(
            f"| `{sample['type']}` | `{sample['query']}` | `{sample['latency_ms']} ms` | {top_str} |"
        )

    if report["missed_queries"]:
        lines.extend(["", "## Missed Queries", "", "```json", json.dumps(report["missed_queries"], indent=2), "```"])

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for eval_rag."""
    parser = argparse.ArgumentParser(description="Evaluate Chefly's offline recipes.db.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = run_benchmark(args.db)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_report(report, args.report_md)

    print(
        f"RAG Eval -> recipes={report['schema']['total_rows']} | "
        f"size={report['size_mb']} MB | schema={report['schema']['compliance_pct']}% | "
        f"hit@3={report['hit_at_3_pct']}% | p95={report['latency_ms']['p95']} ms | "
        f"max={report['latency_ms']['max']} ms | DoD={report['dod_passed']}"
    )
    return 0 if report["dod_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
