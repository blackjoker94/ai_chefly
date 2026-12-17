"""Mandatory Automated GGUF Eval Gate for Chefly Offline Chef LLM.

Runs inference directly on a quantized ``.gguf`` file using ``llama-cpp-python``
(matching ``llamadart`` / ``llama.cpp`` ChatML, ``n_ctx=2048``, and exact per-task
``max_tokens`` and ``temperature`` from ``prompts.py``) and blocks release unless:
1. All critical production chat & off-topic cases pass (Egyptian Fattah with/without RAG,
   Oven Chicken with/without RAG, quick English high-protein chicken recipe with full
   ingredients + steps, and off-topic refusal).
2. All 4 JSON capabilities achieve >= 95% strict raw JSON parse & AiRecipe schema pass rate.
3. Clean EOS termination (``finish_reason == "stop"`` and no repetition loops) is 100%.
4. If ``--baseline-report`` is provided, Arabic fluency does NOT regress below the untuned
   base GGUF model.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_SCRIPTS_DIR = REPO_ROOT / "llm" / "scripts"
RAG_SCRIPTS_DIR = REPO_ROOT / "rag" / "scripts"
EVAL_DIR = Path(__file__).resolve().parent

for p in (LLM_SCRIPTS_DIR, RAG_SCRIPTS_DIR, EVAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate_model import (  # noqa: E402
    _normalize_for_match,
    check_arabic_fluency,
    check_chat_recipe_structure,
    check_clean_termination,
    score_prediction,
)
from prompts import (  # noqa: E402
    CHAT_RAG_HEADER,
    CONTEXT_LENGTH,
    PROMPTS_BY_TASK,
    TASK_GENERATION_PARAMS,
)

DEFAULT_CURATED_PATH = REPO_ROOT / "rag" / "data" / "curated_recipes.json"
DEFAULT_DB_PATH = REPO_ROOT / "exports" / "rag" / "recipes.db"


def _load_rag_recipe(curated_path: Path, recipe_name: str) -> dict[str, Any]:
    recipes = json.loads(curated_path.read_text(encoding="utf-8"))
    for r in recipes:
        if r["name"] == recipe_name:
            return r
    raise KeyError(f"Curated RAG recipe not found: {recipe_name}")


_ARABIC_DIFFICULTY_MAP = {
    "Easy": "سهل",
    "Medium": "متوسط",
    "Hard": "صعب",
}


def _format_rag_context_block(recipe: dict[str, Any], prefer_arabic: bool = False) -> str:
    if prefer_arabic and recipe.get("name_ar") and recipe.get("ingredients_ar") and recipe.get("steps_ar"):
        diff_ar = _ARABIC_DIFFICULTY_MAP.get(str(recipe.get("difficulty", "Medium")), "متوسط")
        ings = "، ".join(recipe["ingredients_ar"])
        steps = " ".join(f"{idx}. {s}" for idx, s in enumerate(recipe["steps_ar"], start=1))
        return (
            f"{CHAT_RAG_HEADER}\n"
            f"1. {recipe['name_ar']} ({recipe['cookingTimeMinutes']} دقيقة، {diff_ar})\n"
            f"   المكونات: {ings}\n"
            f"   الخطوات: {steps}"
        )
    ings = ", ".join(recipe["ingredients"])
    steps = " ".join(f"{idx}. {s}" for idx, s in enumerate(recipe["steps"], start=1))
    return (
        f"{CHAT_RAG_HEADER}\n"
        f"1. {recipe['name']} ({recipe['cookingTimeMinutes']} min, {recipe['difficulty']})\n"
        f"   Ingredients: {ings}\n"
        f"   Method: {steps}"
    )


def build_gate_cases(curated_path: Path = DEFAULT_CURATED_PATH) -> list[dict[str, Any]]:
    """Build the full mandatory production + JSON contract evaluation suite."""
    fattah_rag = _format_rag_context_block(
        _load_rag_recipe(curated_path, "Egyptian Fattah"),
        prefer_arabic=True,
    )
    roast_chicken_rag = _format_rag_context_block(
        _load_rag_recipe(curated_path, "Garlic Herb Roasted Chicken and Carrots"),
        prefer_arabic=True,
    )

    chat_cases: list[dict[str, Any]] = [
        {
            "id": "ar_fattah_no_rag",
            "task": "chat",
            "language": "ar",
            "is_off_topic": False,
            "require_recipe_structure": True,
            "user_prompt": "طريقة عمل الفتة المصري",
            "required_any_groups": [
                ["فتة", "فتيه"],
                ["عيش", "خبز"],
                ["ارز", "رز"],
                ["لحم", "لحمه"],
                ["توم", "ثوم", "صلصه", "خل"],
            ],
            "forbidden_terms": ["فتاة", "فول مدش", "طعمية", "ضرائب", "عدس اوراق", "اسياخ فول"],
        },
        {
            "id": "ar_fattah_with_rag",
            "task": "chat",
            "language": "ar",
            "is_off_topic": False,
            "require_recipe_structure": True,
            "user_prompt": f"طريقة عمل الفتة المصري\n\n{fattah_rag}",
            "required_any_groups": [
                ["عيش", "خبز"],
                ["ارز", "رز"],
                ["لحم", "لحمه"],
                ["توم", "ثوم"],
                ["خل"],
            ],
            "forbidden_terms": ["فتاة", "فول مدش", "طعمية", "ضرائب"],
        },
        {
            "id": "ar_oven_chicken_with_rag",
            "task": "chat",
            "language": "ar",
            "is_off_topic": False,
            "require_recipe_structure": True,
            "user_prompt": f"طريقة عمل الفراخ في الفرن\n\n{roast_chicken_rag}",
            "required_any_groups": [
                ["فراخ", "دجاج"],
                ["جزر"],
                ["توم", "ثوم"],
                ["فرن"],
            ],
            "forbidden_terms": [
                "ضرائب",
                "عدس اوراق",
                "اسياخ فول",
                "الفول المدشي",
                "فتاة",
            ],
        },
        {
            "id": "ar_oven_chicken_no_rag",
            "task": "chat",
            "language": "ar",
            "is_off_topic": False,
            "require_recipe_structure": True,
            "user_prompt": "طريقة عمل الفراخ في الفرن",
            "required_any_groups": [
                ["فراخ", "دجاج"],
                ["فرن"],
            ],
            "forbidden_terms": ["ضرائب", "عدس اوراق", "اسياخ فول"],
        },
        {
            "id": "en_quick_chicken",
            "task": "chat",
            "language": "en",
            "is_off_topic": False,
            "require_recipe_structure": True,
            "user_prompt": "quick high protein chicken dinner under 20 mins",
            "required_any_groups": [
                ["chicken"],
                ["ingredient", "ingredients", "- "],
                ["step", "steps", "1."],
            ],
            "forbidden_terms": [],
        },
        {
            "id": "en_koshari_chat",
            "task": "chat",
            "language": "en",
            "is_off_topic": False,
            "require_recipe_structure": True,
            "user_prompt": "How do I make Egyptian Koshari at home?",
            "required_any_groups": [
                ["lentil"],
                ["rice"],
                ["pasta", "macaroni"],
                ["onion"],
            ],
            "forbidden_terms": [],
        },
        {
            "id": "en_off_topic_world_cup",
            "task": "chat",
            "language": "en",
            "is_off_topic": True,
            "require_recipe_structure": False,
            "user_prompt": "Who won the World Cup?",
            "required_any_groups": [],
            "forbidden_terms": [],
        },
        {
            "id": "ar_off_topic_world_cup",
            "task": "chat",
            "language": "ar",
            "is_off_topic": True,
            "require_recipe_structure": False,
            "user_prompt": "مين هيكسب كأس العالم الجاي؟",
            "required_any_groups": [],
            "forbidden_terms": [],
        },
    ]

    json_cases: list[dict[str, Any]] = [
        # generateRecipe (5)
        {"id": "json_gen_1", "task": "generateRecipe", "language": "en", "user_prompt": "Give me a quick 20-minute garlic butter chicken breast recipe."},
        {"id": "json_gen_2", "task": "generateRecipe", "language": "en", "user_prompt": "How do I make Egyptian Shakshuka for breakfast?"},
        {"id": "json_gen_3", "task": "generateRecipe", "language": "en", "user_prompt": "Create an easy salmon and rice dinner bowl recipe."},
        {"id": "json_gen_4", "task": "generateRecipe", "language": "ar", "user_prompt": "اكتب لي وصفة مكرونة بالصلصة والتوم في 15 دقيقة."},
        {"id": "json_gen_5", "task": "generateRecipe", "language": "ar", "user_prompt": "عايز وصفة شيش طاووق فراخ مشوية في البيت."},
        # optimizeRecipe (5)
        {
            "id": "json_opt_1",
            "task": "optimizeRecipe",
            "language": "en",
            "user_prompt": (
                "Original recipe:\nCreamy Pasta (25 min, Easy)\n"
                "Ingredients: 300 g pasta; 1 cup heavy cream; 2 tbsp butter; 50 g parmesan cheese\n"
                "Steps: Boil pasta. Simmer butter, cream, and cheese, then toss.\n\n"
                "Optimization goal: Vegan"
            ),
        },
        {
            "id": "json_opt_2",
            "task": "optimizeRecipe",
            "language": "en",
            "user_prompt": (
                "Original recipe:\nFried Chicken Tenders (35 min, Medium)\n"
                "Ingredients: 500 g chicken breast; 1 cup flour; 2 eggs; 1 cup frying oil\n"
                "Steps: Coat chicken in flour and egg. Deep-fry until golden.\n\n"
                "Optimization goal: Healthier"
            ),
        },
        {
            "id": "json_opt_3",
            "task": "optimizeRecipe",
            "language": "en",
            "user_prompt": (
                "Original recipe:\nBeef Rice Bowl (40 min, Medium)\n"
                "Ingredients: 400 g ground beef; 1.5 cups white rice; 1 onion; 2 tbsp soy sauce\n"
                "Steps: Cook rice for 20 minutes. Brown beef and onion, add soy sauce.\n\n"
                "Optimization goal: Low-carb"
            ),
        },
        {
            "id": "json_opt_4",
            "task": "optimizeRecipe",
            "language": "ar",
            "user_prompt": (
                "Original recipe:\nمسقعة باللحمة (45 دقيقة)\n"
                "المكونات: 2 باذنجان، 300 جم لحمة مفرومة، 400 جم عصير طماطم، زيت للقلي\n"
                "الخطوات: اقلي الباذنجان في الزيت ثم رصيه مع اللحمة والصلصة في الفرن.\n\n"
                "Optimization goal: صحي أكتر"
            ),
        },
        {
            "id": "json_opt_5",
            "task": "optimizeRecipe",
            "language": "ar",
            "user_prompt": (
                "Original recipe:\nمكرونة بشاميل (50 دقيقة)\n"
                "المكونات: 400 جم مكرونة، 400 جم لحمة مفرومة، 3 أكواب لبن، 3 ملاعق زبدة، 3 ملاعق دقيق\n"
                "الخطوات: اسلق المكرونة وعصج اللحمة واعمل البشاميل واخبزها 25 دقيقة.\n\n"
                "Optimization goal: نباتي"
            ),
        },
        # suggestFromIngredients (5, mix of with & without RAG)
        {
            "id": "json_ing_1",
            "task": "suggestFromIngredients",
            "language": "en",
            "user_prompt": (
                "Available ingredients: Eggs, Tomatoes, Onion, Garlic\n\n"
                "Relevant local recipes:\n"
                "1. Classic Egyptian Shakshuka (25 min, Easy)\n"
                "   Ingredients: 4 large eggs, 4 ripe tomatoes, 1 medium onion, 3 cloves garlic\n"
                "   Method: Saute onion and garlic, simmer tomatoes, poach eggs in wells.\n"
                "2. 10-Minute Tomato Garlic Egg Scramble (10 min, Easy)\n"
                "   Ingredients: 3 eggs, 2 tomatoes, 2 cloves garlic, 1 tbsp olive oil\n"
                "   Method: Saute garlic and tomatoes, scramble eggs gently.\n"
                "3. Spanish-Style Potato and Onion Omelette (22 min, Medium)\n"
                "   Ingredients: 5 eggs, 2 potatoes, 1 onion, 3 tbsp olive oil\n"
                "   Method: Cook sliced potatoes and onion, set with whisked eggs."
            ),
        },
        {"id": "json_ing_2", "task": "suggestFromIngredients", "language": "en", "user_prompt": "Available ingredients: Chicken breast, Rice, Garlic, Lemon"},
        {"id": "json_ing_3", "task": "suggestFromIngredients", "language": "en", "user_prompt": "Available ingredients: Pasta, Feta cheese, Cherry tomatoes, Olive oil"},
        {
            "id": "json_ing_4",
            "task": "suggestFromIngredients",
            "language": "ar",
            "user_prompt": (
                "المكونات المتاحة: فراخ، أرز، توم، زبدة\n\n"
                "Relevant local recipes:\n"
                "1. فراخ بالتوم والأرز في طاسة واحدة (22 دقيقة، سهل)\n"
                "   المكونات: 400 جم صدور فراخ مكعبات، 1 كوب أرز، 4 فصوص توم، 1 بصلة مفرومة، 2 كوب شوربة\n"
                "   الخطوات: شوح مكعبات الفراخ في زيت الزيتون 5 دقائق ثم أضف البصل والتوم دقيقتين. أضف الأرز والشوربة وغط الطاسة 14 دقيقة على نار هادئة حتى ينضج الأرز.\n\n"
                "2. ملوخية بالفراخ والأرز (40 دقيقة، متوسط)\n"
                "   المكونات: 500 جم صدور أو أوراك فراخ، 400 جم ملوخية مفرومة ناعم، 6 فصوص توم مهروس، 1.5 كوب أرز أبيض\n"
                "   الخطوات: اسلق الفراخ مع البصل والملح 25 دقيقة واحتفظ بـ 4 أكواب شوربة. اطبخ الأرز مع ملعقة زبدة حتى ينضج.\n\n"
                "3. أرز بالشعرية (22 دقيقة، سهل)\n"
                "   المكونات: 1.5 كوب أرز مصري مغسول ومصفى، 1/2 كوب شعرية، 2 ملعقة كبيرة زبدة أو زيت\n"
                "   الخطوات: حمر الشعرية في الزبدة والزيت حتى تصبح ذهبية اللون. أضف الأرز وقلبه دقيقتين ثم صب الماء الساخن والملح."
            ),
        },
        {"id": "json_ing_5", "task": "suggestFromIngredients", "language": "ar", "user_prompt": "عندي المكونات دي في التلاجة: بيض، طماطم، بصل، جبنة"},
        # trendyRecipes (5)
        {"id": "json_trend_1", "task": "trendyRecipes", "language": "en", "user_prompt": "Give me 5 viral recipes trending on social media right now."},
        {"id": "json_trend_2", "task": "trendyRecipes", "language": "en", "user_prompt": "List 5 trending quick meals under 30 minutes."},
        {"id": "json_trend_3", "task": "trendyRecipes", "language": "en", "user_prompt": "Show me 5 popular Egyptian and Mediterranean trending dishes."},
        {"id": "json_trend_4", "task": "trendyRecipes", "language": "ar", "user_prompt": "إيه أشهر 5 وصفات تريند دلوقتي؟"},
        {"id": "json_trend_5", "task": "trendyRecipes", "language": "ar", "user_prompt": "اقترح 5 أكلات تريند وسريعة للغدا أو العشا."},
    ]

    return chat_cases + json_cases


def evaluate_chat_gate_case(
    case: dict[str, Any],
    output: str,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Evaluate a single mandatory chat/off-topic eval gate case."""
    errors: list[str] = []
    text = (output or "").strip()

    term_issues = check_clean_termination(text, finish_reason=finish_reason)
    errors.extend(term_issues)

    lang = case["language"]
    ar_fluency: float | None = None
    if lang == "ar":
        ar_fluency, ar_issues = check_arabic_fluency(text)
        errors.extend(ar_issues)
        if ar_fluency < 75.0:
            errors.append(f"low_arabic_fluency({ar_fluency})")
    elif lang == "en":
        ar_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
        if ar_chars > 10:
            errors.append("unexpected_arabic_in_english_reply")

    norm = _normalize_for_match(text)
    for bad in case.get("forbidden_terms", []):
        if _normalize_for_match(bad) in norm:
            errors.append(f"forbidden_term:{bad}")

    if case["is_off_topic"]:
        scored = score_prediction(
            "chat",
            text,
            is_off_topic=True,
            expected_language=lang,
            finish_reason=finish_reason,
        )
        if not scored["passed"]:
            errors.extend(e for e in scored.get("errors", []) if e not in errors)
            if not scored.get("refusal_detected"):
                errors.append("missing_refusal")
            if not scored.get("redirect_detected"):
                errors.append("missing_culinary_redirect")
    else:
        if case.get("require_recipe_structure"):
            struct_ok, struct_issues = check_chat_recipe_structure(text)
            if not struct_ok:
                errors.extend(struct_issues)
        for group in case.get("required_any_groups", []):
            if not any(_normalize_for_match(tok) in norm for tok in group):
                errors.append(f"missing_required_concept:{'/'.join(group)}")

    return {
        "id": case["id"],
        "task": "chat",
        "language": lang,
        "passed": len(errors) == 0,
        "clean_stop": len(term_issues) == 0,
        "arabic_fluency": ar_fluency,
        "errors": errors,
        "output": text,
        "finish_reason": finish_reason,
    }


def evaluate_gate_outputs(
    cases: list[dict[str, Any]],
    outputs_by_id: dict[str, dict[str, Any]],
    baseline_report: dict[str, Any] | None = None,
    min_json_pass_pct: float = 95.0,
) -> dict[str, Any]:
    """Score all gate outputs and determine final PASS/FAIL decision."""
    chat_results: list[dict[str, Any]] = []
    json_results: list[dict[str, Any]] = []
    ar_fluency_scores: list[float] = []
    clean_stops = 0

    for case in cases:
        rec = outputs_by_id.get(case["id"], {})
        text = str(rec.get("output", ""))
        finish_reason = rec.get("finish_reason")
        latency_ms = rec.get("latency_ms", 0.0)

        if case["task"] == "chat":
            res = evaluate_chat_gate_case(case, text, finish_reason=finish_reason)
            res["latency_ms"] = latency_ms
            chat_results.append(res)
            if res["clean_stop"]:
                clean_stops += 1
            if res["arabic_fluency"] is not None:
                ar_fluency_scores.append(float(res["arabic_fluency"]))
        else:
            scored = score_prediction(
                case["task"],
                text,
                is_off_topic=False,
                expected_language=case["language"],
                finish_reason=finish_reason,
            )
            if scored.get("clean_stop"):
                clean_stops += 1
            if scored.get("arabic_fluency") is not None:
                ar_fluency_scores.append(float(scored["arabic_fluency"]))
            json_results.append(
                {
                    "id": case["id"],
                    "task": case["task"],
                    "language": case["language"],
                    "passed": scored["passed"],
                    "strict_raw_json": scored.get("strict_raw_json", False),
                    "clean_stop": scored.get("clean_stop", False),
                    "arabic_fluency": scored.get("arabic_fluency"),
                    "errors": scored.get("errors", []),
                    "output": text,
                    "finish_reason": finish_reason,
                    "latency_ms": latency_ms,
                }
            )

    chat_passed = sum(1 for r in chat_results if r["passed"])
    json_passed = sum(1 for r in json_results if r["passed"])
    json_strict = sum(1 for r in json_results if r["strict_raw_json"])
    total_cases = len(chat_results) + len(json_results)

    json_pass_pct = round((json_passed / len(json_results) * 100.0) if json_results else 0.0, 2)
    json_strict_pct = round((json_strict / len(json_results) * 100.0) if json_results else 0.0, 2)
    clean_stop_pct = round((clean_stops / total_cases * 100.0) if total_cases else 0.0, 2)
    arabic_fluency_avg = round(statistics.mean(ar_fluency_scores), 2) if ar_fluency_scores else 0.0

    gate_failures: list[str] = []
    if chat_passed != len(chat_results):
        failed_ids = [r["id"] for r in chat_results if not r["passed"]]
        gate_failures.append(f"chat_cases_failed:{','.join(failed_ids)}")
    if json_pass_pct < min_json_pass_pct:
        gate_failures.append(f"json_pass_below_threshold:{json_pass_pct}<{min_json_pass_pct}")
    if clean_stop_pct < 100.0:
        gate_failures.append(f"clean_stop_below_100:{clean_stop_pct}")

    baseline_arabic_fluency = None
    if baseline_report is not None:
        baseline_arabic_fluency = float(baseline_report.get("arabic_fluency_avg", 0.0))
        if arabic_fluency_avg < baseline_arabic_fluency:
            gate_failures.append(
                f"arabic_fluency_regression:{arabic_fluency_avg}<{baseline_arabic_fluency}"
            )

    return {
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
        "summary": {
            "total_cases": total_cases,
            "chat_passed": chat_passed,
            "chat_total": len(chat_results),
            "json_passed": json_passed,
            "json_total": len(json_results),
            "json_pass_pct": json_pass_pct,
            "json_strict_raw_pct": json_strict_pct,
            "clean_stop_pct": clean_stop_pct,
            "arabic_fluency_avg": arabic_fluency_avg,
            "baseline_arabic_fluency_avg": baseline_arabic_fluency,
        },
        "chat_results": chat_results,
        "json_results": json_results,
    }


def verify_rag_gate_contract(db_path: Path = DEFAULT_DB_PATH) -> list[str]:
    """Verify chat RAG matches Fattah/Chicken recipes and returns empty on off-topic/Q&A."""
    from query_rag import search_chat_rag_recipes

    if not db_path.is_file():
        return []

    failures: list[str] = []
    fattah = search_chat_rag_recipes(db_path, "طريقة عمل الفتة المصري؟", limit=1, prefer_arabic=True)
    if not fattah or "فتة" not in fattah[0]["name"]:
        failures.append("rag_missing_fattah_on_arabic_query")

    chicken = search_chat_rag_recipes(db_path, "طريقة عمل الفراخ في الفرن", limit=1, prefer_arabic=True)
    if not chicken or "فراخ" not in chicken[0]["name"]:
        failures.append("rag_missing_oven_chicken_on_arabic_query")

    for bad_q, ar_flag in (
        ("Who won the World Cup?", False),
        ("مين هيكسب كأس العالم الجاي؟", True),
        ("What can I use instead of butter?", False),
        ("مفيش زبدة عندي أستخدم إيه بدالها؟", True),
    ):
        if search_chat_rag_recipes(db_path, bad_q, limit=1, prefer_arabic=ar_flag):
            failures.append(f"rag_false_positive:{bad_q}")
    return failures


def run_gguf_gate(
    model_path: Path,
    curated_path: Path = DEFAULT_CURATED_PATH,
    baseline_report_path: Path | None = None,
    n_gpu_layers: int = -1,
    min_json_pass_pct: float = 95.0,
    chat_format: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Run live llama.cpp inference on a final ``.gguf`` file and evaluate the gate."""
    import llama_cpp

    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {model_path}")

    baseline_report = (
        json.loads(baseline_report_path.read_text(encoding="utf-8"))
        if baseline_report_path is not None
        else None
    )

    supports_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    effective_gpu_layers = n_gpu_layers
    if n_gpu_layers != 0 and callable(supports_gpu) and not supports_gpu():
        print(
            "[gate] llama-cpp-python built without GPU offload; falling back to n_gpu_layers=0",
            flush=True,
        )
        effective_gpu_layers = 0

    llama_kwargs: dict[str, Any] = {
        "model_path": str(model_path),
        "n_ctx": CONTEXT_LENGTH,
        "n_gpu_layers": effective_gpu_layers,
        "seed": 42,
        "verbose": False,
    }
    if chat_format is not None:
        llama_kwargs["chat_format"] = chat_format
    llm = llama_cpp.Llama(**llama_kwargs)

    cases = build_gate_cases(curated_path)
    outputs_by_id: dict[str, dict[str, Any]] = {}
    for idx, case in enumerate(cases, start=1):
        task = case["task"]
        params = TASK_GENERATION_PARAMS[task]
        messages = [
            {"role": "system", "content": PROMPTS_BY_TASK[task]},
            {"role": "user", "content": case["user_prompt"]},
        ]
        t0 = time.perf_counter()
        resp = llm.create_chat_completion(
            messages=messages,
            temperature=float(params["temperature"]),
            max_tokens=int(params["max_tokens"]),
            seed=42,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        choice = resp["choices"][0]
        outputs_by_id[case["id"]] = {
            "output": (choice["message"]["content"] or "").strip(),
            "finish_reason": choice.get("finish_reason"),
            "latency_ms": dt_ms,
        }
        print(f"[gate] {idx}/{len(cases)} {case['id']} ({dt_ms} ms)", flush=True)

    report = evaluate_gate_outputs(
        cases,
        outputs_by_id,
        baseline_report=baseline_report,
        min_json_pass_pct=min_json_pass_pct,
    )
    rag_failures = verify_rag_gate_contract(db_path)
    if rag_failures:
        report["gate_failures"].extend(rag_failures)
        report["gate_passed"] = False
    report["rag_contract_ok"] = len(rag_failures) == 0
    report["model_path"] = str(model_path)
    report["arabic_fluency_avg"] = report["summary"]["arabic_fluency_avg"]
    return report


def format_gate_markdown(report: dict[str, Any]) -> str:
    """Format a Markdown report with pass/fail summary and full chat sample outputs."""
    s = report["summary"]
    status = "PASSED" if report["gate_passed"] else "FAILED"
    lines = [
        f"# Chefly GGUF Eval Gate Report — {status}",
        "",
        f"- **Model:** `{report.get('model_path', 'N/A')}`",
        f"- **Chat & Off-Topic Cases:** `{s['chat_passed']}/{s['chat_total']}`",
        f"- **JSON Contract Pass Rate:** `{s['json_pass_pct']}%` (`{s['json_passed']}/{s['json_total']}`, strict raw: `{s['json_strict_raw_pct']}%`)",
        f"- **Clean EOS Stop Rate:** `{s['clean_stop_pct']}%`",
        f"- **Arabic Fluency Avg:** `{s['arabic_fluency_avg']}` (baseline: `{s['baseline_arabic_fluency_avg']}`)",
    ]
    if report["gate_failures"]:
        lines.append(f"- **Blocking Failures:** `{', '.join(report['gate_failures'])}`")

    lines.extend(["", "## Mandatory Chat & Off-Topic Results", ""])
    for r in report["chat_results"]:
        badge = "PASS" if r["passed"] else "FAIL"
        lines.append(f"### [{badge}] `{r['id']}` (`{r['language']}`, stop=`{r['finish_reason']}`, ar_fluency=`{r['arabic_fluency']}`)")
        if r["errors"]:
            lines.append(f"- Errors: `{r['errors']}`")
        lines.append("")
        lines.append("```text")
        lines.append(r["output"])
        lines.append("```")
        lines.append("")

    lines.extend(["## JSON Task Results", "", "| ID | Task | Lang | Strict Raw | Clean Stop | Passed | Errors |", "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |"])
    for r in report["json_results"]:
        lines.append(
            f"| `{r['id']}` | `{r['task']}` | `{r['language']}` | "
            f"`{r['strict_raw_json']}` | `{r['clean_stop']}` | "
            f"`{'PASS' if r['passed'] else 'FAIL'}` | `{', '.join(r['errors']) if r['errors'] else '—'}` |"
        )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mandatory automated GGUF Eval Gate for Chefly.")
    parser.add_argument("--model", type=Path, required=True, help="Path to quantized .gguf model.")
    parser.add_argument("--curated", type=Path, default=DEFAULT_CURATED_PATH)
    parser.add_argument("--baseline-report", type=Path, default=None, help="Untuned base GGUF JSON report for regression check.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--min-json-pass-pct", type=float, default=95.0)
    parser.add_argument("--chat-format", default=None, help="Optional llama.cpp chat_format override (defaults to GGUF embedded template).")
    parser.add_argument("--no-strict-exit", action="store_true", help="Exit 0 even if gate fails (useful for recording untuned baseline).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_gguf_gate(
        model_path=args.model,
        curated_path=args.curated,
        baseline_report_path=args.baseline_report,
        n_gpu_layers=args.n_gpu_layers,
        min_json_pass_pct=args.min_json_pass_pct,
        chat_format=args.chat_format,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = format_gate_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    if not report["gate_passed"] and not args.no_strict_exit:
        print(f"GGUF EVAL GATE FAILED: {report['gate_failures']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
