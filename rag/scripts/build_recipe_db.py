"""Build Chefly's offline SQLite + FTS5 Recipe RAG database (``recipes.db``).

Runs on Python 3 standard library only (``sqlite3``, ``json``, ``csv``, ``re``)
and aligns canonical ingredient tokens with ``vision/configs/classes.yaml`` so
Phase 1 camera detections match Phase 2 recipes 1-to-1.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VISION_SCRIPTS_DIR = REPO_ROOT / "vision" / "scripts"
if str(VISION_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_SCRIPTS_DIR))

from prepare_dataset import DEFAULT_CLASSES_CONFIG, load_classes_config, to_snake_case  # noqa: E402

DEFAULT_CURATED_PATH = REPO_ROOT / "rag" / "data" / "curated_recipes.json"
DEFAULT_DB_PATH = REPO_ROOT / "exports" / "rag" / "recipes.db"

UNIT_AND_STOP_WORDS = {
    "g",
    "gm",
    "gr",
    "gram",
    "grams",
    "kg",
    "ml",
    "l",
    "liter",
    "liters",
    "oz",
    "lb",
    "lbs",
    "cup",
    "cups",
    "tbsp",
    "tablespoon",
    "tablespoons",
    "tsp",
    "teaspoon",
    "teaspoons",
    "clove",
    "cloves",
    "slice",
    "slices",
    "can",
    "cans",
    "pinch",
    "dash",
    "handful",
    "bunch",
    "head",
    "heads",
    "piece",
    "pieces",
    "round",
    "rounds",
    "leaf",
    "leaves",
    "wedge",
    "wedges",
    "block",
    "large",
    "medium",
    "small",
    "thinly",
    "finely",
    "roughly",
    "fresh",
    "freshly",
    "dried",
    "ground",
    "minced",
    "chopped",
    "diced",
    "sliced",
    "grated",
    "shredded",
    "crushed",
    "melted",
    "softened",
    "warm",
    "cold",
    "hot",
    "ripe",
    "crisp",
    "boneless",
    "skinless",
    "cooked",
    "uncooked",
    "rinsed",
    "drained",
    "halved",
    "quartered",
    "cored",
    "seeded",
    "trimmed",
    "cubed",
    "wedged",
    "toasted",
    "squeezed",
    "juiced",
    "zested",
    "soaked",
    "overnight",
    "with",
    "liquid",
    "for",
    "and",
    "or",
    "of",
    "to",
    "taste",
    "optional",
    "into",
    "cut",
    "torn",
    "split",
    "short",
    "grain",
    "whole",
    "plain",
    "thick",
    "sweet",
    "white",
    "brown",
    "red",
    "green",
    "yellow",
    "baby",
    "elbow",
    "penne",
    "rigatoni",
    "spaghetti",
    "white_fish",
    "fillet",
    "fillets",
    "cubes",
    "strips",
    "florets",
    "batons",
    "flakes",
    "extract",
    "salt",
    "water",
}

MULTI_WORD_PHRASES: dict[str, str] = {
    "olive oil": "olive_oil",
    "extra virgin olive oil": "olive_oil",
    "bell pepper": "bell_pepper",
    "bell peppers": "bell_pepper",
    "green bell pepper": "bell_pepper",
    "red bell pepper": "bell_pepper",
    "yellow bell pepper": "bell_pepper",
    "chili pepper": "chili_pepper",
    "chili peppers": "chili_pepper",
    "chili pepper flakes": "chili_pepper",
    "chili flakes": "chili_pepper",
    "sweet potato": "potato",
    "sweet potatoes": "potato",
    "sweet corn": "corn",
    "fava beans": "fava_beans",
    "split fava beans": "fava_beans",
    "red lentils": "lentils",
    "brown lentils": "lentils",
    "heavy cream": "cream",
    "soy sauce": "soy_sauce",
    "white vinegar": "vinegar",
    "apple cider vinegar": "vinegar",
    "chicken broth": "broth",
    "beef broth": "broth",
    "vegetable broth": "broth",
    "green beans": "green_beans",
    "black pepper": "black_pepper",
    "chicken breast": "chicken",
    "chicken breasts": "chicken",
    "chicken thighs": "chicken",
    "ground beef": "beef",
    "stewing beef": "beef",
    "beef steak": "beef",
    "white fish": "fish",
    "fish fillets": "fish",
    "salmon fish": "fish",
    "rolled oats": "oats",
    "plain yogurt": "yogurt",
    "greek yogurt": "yogurt",
    "cheddar cheese": "cheese",
    "mozzarella cheese": "cheese",
    "parmesan cheese": "cheese",
    "feta cheese": "cheese",
    "baladi bread": "bread",
    "pita bread": "bread",
    "puff pastry": "pastry",
    "baking soda": "baking_soda",
    "vanilla extract": "vanilla",
}

EXTRA_PANTRY_SYNONYMS: dict[str, str] = {
    "lentil": "lentils",
    "lentils": "lentils",
    "chickpea": "chickpeas",
    "chickpeas": "chickpeas",
    "fava": "fava_beans",
    "okra": "okra",
    "molokhia": "molokhia",
    "tahini": "tahini",
    "cumin": "cumin",
    "coriander": "coriander",
    "paprika": "paprika",
    "allspice": "allspice",
    "cinnamon": "cinnamon",
    "parsley": "parsley",
    "mint": "mint",
    "oats": "oats",
    "flour": "flour",
    "sugar": "sugar",
    "honey": "honey",
    "vinegar": "vinegar",
    "cream": "cream",
    "broth": "broth",
    "stock": "broth",
    "soy_sauce": "soy_sauce",
    "tortilla": "bread",
    "tortillas": "bread",
    "flatbread": "bread",
    "flatbreads": "bread",
    "pita": "bread",
    "cheddar": "cheese",
    "mozzarella": "cheese",
    "feta": "cheese",
    "parmesan": "cheese",
    "salmon": "fish",
    "tuna": "fish",
    "shrimp": "fish",
    "cod": "fish",
    "tilapia": "fish",
    "chili": "chili_pepper",
    "chilli": "chili_pepper",
    "chilies": "chili_pepper",
    "jalapeno": "chili_pepper",
    "florets": "broccoli",
}

ARABIC_AND_FRANCO_PHRASES: dict[str, str] = {
    "فلفل رومي": "bell_pepper",
    "فلفل حامي": "chili_pepper",
    "زيت زيتون": "olive_oil",
    "صدور فراخ": "chicken",
    "وراك فراخ": "chicken",
    "لحمه مفرومه": "beef",
    "جبنه موتزاريلا": "cheese",
    "جبنه شيدر": "cheese",
    "جبنه فيتا": "cheese",
    "فول مدمس": "fava_beans",
    "عدس اصفر": "lentils",
    "عدس بجبه": "lentils",
    "عيش بلدي": "bread",
    "شوربه عدس": "lentils",
    "zeyt zatoon": "olive_oil",
    "zeit zatoon": "olive_oil",
    "felfel romy": "bell_pepper",
    "felfel 7amy": "chili_pepper",
    "lahma mafroma": "beef",
    "la7ma mafroma": "beef",
    "3esh balady": "bread",
}

ARABIC_AND_FRANCO_SYNONYMS: dict[str, str] = {
    # Egyptian Arabic
    "بيض": "egg",
    "بيضه": "egg",
    "طماطم": "tomato",
    "قوطه": "tomato",
    "فراخ": "chicken",
    "دجاج": "chicken",
    "فرخه": "chicken",
    "رز": "rice",
    "ارز": "rice",
    "توم": "garlic",
    "ثوم": "garlic",
    "مكرونه": "pasta",
    "معكرونه": "pasta",
    "اسباجتي": "pasta",
    "جبنه": "cheese",
    "جبن": "cheese",
    "بصل": "onion",
    "بصله": "onion",
    "بطاطس": "potato",
    "بطاطا": "potato",
    "فلفل": "bell_pepper",
    "خيار": "cucumber",
    "ليمون": "lemon",
    "عيش": "bread",
    "خبز": "bread",
    "لبن": "milk",
    "حليب": "milk",
    "زبده": "butter",
    "سمنه": "butter",
    "جزر": "carrot",
    "زيت": "olive_oil",
    "لحمه": "beef",
    "لحم": "beef",
    "سمك": "fish",
    "سلمون": "fish",
    "تونه": "fish",
    "جمبري": "fish",
    "كوسه": "zucchini",
    "باذنجان": "eggplant",
    "بتنجان": "eggplant",
    "موز": "banana",
    "تفاح": "apple",
    "برتقال": "orange",
    "فراوله": "strawberry",
    "بروكلي": "broccoli",
    "خس": "lettuce",
    "مشروم": "mushroom",
    "سبانخ": "spinach",
    "زبادي": "yogurt",
    "ذره": "corn",
    "شطه": "chili_pepper",
    "عدس": "lentils",
    "حمص": "chickpeas",
    "فول": "fava_beans",
    "ملوخيه": "molokhia",
    "باميه": "okra",
    "شوفان": "oats",
    "عسل": "honey",
    "سكر": "sugar",
    "دقيق": "flour",
    "خل": "vinegar",
    "بقدونس": "parsley",
    "كمون": "cumin",
    "كزبره": "coriander",
    # Franco-Arab
    "beid": "egg",
    "bed": "egg",
    "baid": "egg",
    "tamatem": "tomato",
    "tmatem": "tomato",
    "outa": "tomato",
    "2outa": "tomato",
    "ferakh": "chicken",
    "ferekh": "chicken",
    "farakh": "chicken",
    "roz": "rice",
    "rozz": "rice",
    "toom": "garlic",
    "toum": "garlic",
    "tom": "garlic",
    "makarona": "pasta",
    "macarona": "pasta",
    "gebna": "cheese",
    "gibna": "cheese",
    "basal": "onion",
    "batates": "potato",
    "batatas": "potato",
    "felfel": "bell_pepper",
    "kheyar": "cucumber",
    "khyar": "cucumber",
    "lamoon": "lemon",
    "lamon": "lemon",
    "3esh": "bread",
    "aish": "bread",
    "laban": "milk",
    "zebda": "butter",
    "gazar": "carrot",
    "zeit": "olive_oil",
    "zeyt": "olive_oil",
    "lahma": "beef",
    "la7ma": "beef",
    "samak": "fish",
    "gambari": "fish",
    "kosa": "zucchini",
    "kousa": "zucchini",
    "betengan": "eggplant",
    "betingan": "eggplant",
    "moz": "banana",
    "tofah": "apple",
    "tofa7": "apple",
    "bortoqal": "orange",
    "farawla": "strawberry",
    "sabanekh": "spinach",
    "zabady": "yogurt",
    "zabadi": "yogurt",
    "dora": "corn",
    "shatta": "chili_pepper",
    "3ads": "lentils",
    "ads": "lentils",
    "hommos": "chickpeas",
    "7omos": "chickpeas",
    "foul": "fava_beans",
    "ful": "fava_beans",
    "molokhia": "molokhia",
    "molokheya": "molokhia",
    "bamia": "okra",
}

CANONICAL_TO_ARABIC_FTS: dict[str, str] = {
    "egg": "بيض beid",
    "tomato": "طماطم قوطه tamatem",
    "chicken": "فراخ دجاج ferakh",
    "rice": "رز ارز roz",
    "garlic": "توم ثوم toom",
    "pasta": "مكرونه makarona",
    "cheese": "جبنه gebna",
    "onion": "بصل basal",
    "potato": "بطاطس batates",
    "bell_pepper": "فلفل رومي felfel",
    "cucumber": "خيار kheyar",
    "lemon": "ليمون lamoon",
    "bread": "عيش خبز بلدي 3esh",
    "milk": "لبن حليب laban",
    "butter": "زبده سمنه zebda",
    "carrot": "جزر gazar",
    "olive_oil": "زيت زيتون zeit",
    "beef": "لحمه مفرومه lahma la7ma",
    "fish": "سمك جمبري سلمون samak",
    "zucchini": "كوسه kosa",
    "eggplant": "باذنجان بتنجان betengan",
    "banana": "موز moz",
    "apple": "تفاح tofah",
    "orange": "برتقال bortoqal",
    "strawberry": "فراوله farawla",
    "broccoli": "بروكلي",
    "lettuce": "خس",
    "mushroom": "مشروم",
    "spinach": "سبانخ sabanekh",
    "yogurt": "زبادي zabady",
    "corn": "ذره dora",
    "chili_pepper": "فلفل حامي شطه shatta",
    "lentils": "عدس 3ads ads",
    "chickpeas": "حمص hommos",
    "fava_beans": "فول مدمس foul",
    "molokhia": "ملوخيه molokheya",
    "okra": "باميه bamia",
}

RECIPE_ARABIC_ALIASES: dict[str, str] = {
    "egyptian-koshari": "كشري مصري عدس مكرونه رز بصل koshary koshari",
    "egyptian-molokhia-with-chicken-and-rice": "ملوخيه بالفراخ والرز طشه توم molokheya molokhia",
    "egyptian-hawawshi": "حواوشي بلدي لحمه عيش حواوشى hawawshy hawawshi",
    "egyptian-fattah": "فته مصريه باللحمه والعيش والرز fattah fatta",
    "classic-egyptian-shakshuka": "شكشوكه بيض وطماطم وبصل فطار مصري shakshoka shakshuka",
    "ful-medames": "فول مدمس فطار مصري بالزيت والليمون foul ful",
    "egyptian-taameya-green-falafel": "طعميه فلافل مصريه بالفول المدشوش ta3meya tameya",
    "egyptian-bamia-okra-beef-stew": "باميه باللحمه وصلصه الطماطم bamia",
    "mahshi-stuffed-zucchini-and-eggplant": "محشي كوسه وباذنجان بالرز mahshy mahshi",
    "macarona-bechamel": "مكرونه بشاميل باللحمه المفرومه والجبنه makarona bashamel",
    "sayadeya-spiced-fish-and-rice": "سمك صياديه ورز بالبصل المكرمل sayadeya",
    "egyptian-mesakaa-eggplant-moussaka": "مسقعه باذنجان وفلفل وصلصه mesa2a3a mesakaa",
    "shish-tawook-chicken-skewers": "شيش طاووق فراخ مشويه بالزبادي shish tawook",
    "street-style-chicken-shawarma-wrap": "شاورما فراخ سوري ومصري عيش shawerma shawarma",
    "egyptian-kofta-kebab": "كفته مشويه لحمه كفته الحاتي kofta",
    "shorbet-ads-egyptian-red-lentil-soup": "شوربه عدس مصريه بالجزر والليمون shorbet 3ads ads",
    "roz-bel-laban-egyptian-rice-pudding": "رز بلبن حلو مصري بالمكسرات roz bel laban",
    "om-ali-egyptian-bread-pudding": "ام علي حلو مصري باللبن والزبده om 3ali om ali",
    "baladi-salad-with-grilled-chicken": "سلطه بلدي بالفراخ المشويه دايت صحي",
    "smash-burger-tacos": "سماش برجر تاكو تريند سريع",
    "crispy-rice-salmon-bowl": "سلمون مع رز مقرمش تريند",
    "garlic-butter-steak-bites": "مكعبات ستيك بالزبده والتوم سريع",
    "spicy-garlic-tomato-rigatoni": "مكرونه سبايسي بالصلصه والتوم",
    "baked-feta-and-cherry-tomato-pasta": "مكرونه بالجبنه الفيتا والطماطم تريند",
    "banana-oat-pancakes": "بان كيك شوفان وموز فطار صحي سريع",
    "10-minute-tomato-garlic-egg-scramble": "بيض بالطماطم والبصل سريع فطار",
    "20-minute-one-pan-garlic-chicken-and-rice": "فراخ بالتوم والرز في طاسه واحده سريع",
    "garlic-herb-roasted-chicken-and-carrots": "فراخ مشويه في الفرن بالجزر والبطاطس والتوم صينيه فراخ فرن",
}


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic letters, strip diacritics, and normalize Arabic punctuation."""
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("،", ",")
    )
    arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    return cleaned.translate(arabic_digits)


def _has_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def _lookup_arabic_synonym(word: str, synonyms: dict[str, str]) -> str | None:
    if word in synonyms:
        return synonyms[word]
    if word.startswith("ال") and len(word) > 3 and word[2:] in synonyms:
        return synonyms[word[2:]]
    if word.startswith("وال") and len(word) > 4 and word[3:] in synonyms:
        return synonyms[word[3:]]
    if word.startswith("و") and len(word) > 3 and word[1:] in synonyms:
        return synonyms[word[1:]]
    return None


def build_synonym_table(classes_config_path: Path = DEFAULT_CLASSES_CONFIG) -> dict[str, str]:
    """Combine Vision ``classes.yaml`` synonyms with English, Arabic, and Franco aliases."""
    table: dict[str, str] = {}
    if classes_config_path.is_file():
        cfg = load_classes_config(classes_config_path)
        table.update(cfg.synonyms)
    table.update(EXTRA_PANTRY_SYNONYMS)
    for k, v in ARABIC_AND_FRANCO_SYNONYMS.items():
        table[normalize_arabic_text(k.lower())] = v
    return table


def extract_ingredient_tokens(
    ingredients: list[str],
    synonym_table: dict[str, str] | None = None,
) -> list[str]:
    """Extract sorted unique canonical ingredient tokens from EN, AR, or Franco lines."""
    synonyms = synonym_table if synonym_table is not None else build_synonym_table()
    tokens: set[str] = set()

    combined_phrases = {**MULTI_WORD_PHRASES}
    for k, v in ARABIC_AND_FRANCO_PHRASES.items():
        combined_phrases[normalize_arabic_text(k.lower())] = v

    ordered_phrases = sorted(combined_phrases.items(), key=lambda kv: len(kv[0]), reverse=True)

    for raw_line in ingredients:
        cleaned = normalize_arabic_text(raw_line.lower())
        # Strip standalone quantities/measurements without breaking Franco words like "3esh" or "3ads".
        cleaned = re.sub(
            r"(?<![a-z0-9\u0600-\u06FF])\d+(?:[./]\d+)?\s*(?:g|gm|kg|ml|l|oz|lb|lbs)?(?![a-z0-9\u0600-\u06FF])",
            " ",
            cleaned,
        )
        cleaned = re.sub(r"[^a-z0-9\u0600-\u06FF\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            continue

        matched_phrase = False
        for phrase, canonical in ordered_phrases:
            pattern = rf"(?:^|\s){re.escape(phrase)}(?=\s|$)"
            if re.search(pattern, cleaned):
                tokens.add(canonical)
                cleaned = re.sub(pattern, " ", cleaned)
                matched_phrase = True

        words = [w for w in cleaned.split() if w not in UNIT_AND_STOP_WORDS and len(w) > 1]
        for word in words:
            if _has_arabic(word):
                mapped = _lookup_arabic_synonym(word, synonyms)
                if mapped:
                    tokens.add(mapped)
                elif not matched_phrase:
                    tokens.add(word)
                continue

            snake = to_snake_case(word)
            if not snake:
                continue
            if snake in synonyms:
                tokens.add(synonyms[snake])
            elif not matched_phrase:
                singular = snake[:-1] if snake.endswith("s") and len(snake) > 3 else snake
                tokens.add(synonyms.get(singular, snake))

    return sorted(tokens)


def normalize_ingredient_query(
    query_items: list[str],
    synonym_table: dict[str, str] | None = None,
) -> list[str]:
    """Normalize user-entered or camera-scanned ingredient chips into canonical tokens."""
    synonyms = synonym_table if synonym_table is not None else build_synonym_table()
    result: list[str] = []
    seen: set[str] = set()

    for item in query_items:
        extracted = extract_ingredient_tokens([item], synonym_table=synonyms)
        if not extracted:
            norm_item = normalize_arabic_text(item.strip().lower())
            if _has_arabic(norm_item):
                mapped = _lookup_arabic_synonym(norm_item, synonyms)
                extracted = [mapped or norm_item] if norm_item else []
            else:
                fallback = to_snake_case(norm_item)
                if fallback:
                    extracted = [synonyms.get(fallback, fallback)]
        for tok in extracted:
            if tok not in seen:
                seen.add(tok)
                result.append(tok)
    return result


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "recipe"


def _normalize_difficulty(raw_value: Any, minutes: int, step_count: int) -> str:
    if isinstance(raw_value, str):
        lower = raw_value.strip().lower()
        if lower in {"easy", "simple", "beginner"}:
            return "Easy"
        if lower in {"medium", "moderate", "intermediate"}:
            return "Medium"
        if lower in {"hard", "difficult", "advanced"}:
            return "Hard"
    if minutes <= 25 and step_count <= 5:
        return "Easy"
    if minutes <= 50:
        return "Medium"
    return "Hard"


def _parse_string_list(raw_val: Any) -> list[str]:
    if isinstance(raw_val, list):
        return [str(x).strip() for x in raw_val if str(x).strip()]
    if isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except (ValueError, SyntaxError):
                pass
        if "|" in text:
            return [p.strip() for p in text.split("|") if p.strip()]
        return [p.strip() for p in text.splitlines() if p.strip()]
    return []


def normalize_recipe_record(
    raw: dict[str, Any],
    source: str,
    synonym_table: dict[str, str],
) -> dict[str, Any] | None:
    """Validate and normalize a raw recipe dict into Chefly's ``AiRecipe`` schema."""
    name = str(raw.get("name") or raw.get("title") or "").strip()
    if not name:
        return None
    name = re.sub(r"\s+", " ", name)

    ingredients = _parse_string_list(raw.get("ingredients"))
    steps = _parse_string_list(raw.get("steps") or raw.get("directions"))
    if len(ingredients) < 2 or len(steps) < 2:
        return None

    raw_minutes = (
        raw.get("cookingTimeMinutes")
        if raw.get("cookingTimeMinutes") is not None
        else raw.get("cooking_time_minutes", raw.get("minutes"))
    )
    try:
        minutes = int(round(float(raw_minutes))) if raw_minutes is not None else 25
    except (TypeError, ValueError):
        return None
    if minutes <= 0 or minutes > 600:
        return None

    description = str(raw.get("description") or "").strip()
    if not description:
        description = f"{name} prepared with {', '.join(ingredients[:3])}."
    description = re.sub(r"\s+", " ", description)

    difficulty = _normalize_difficulty(raw.get("difficulty"), minutes, len(steps))
    cuisine = str(raw.get("cuisine") or "International").strip() or "International"
    tags = [t.lower() for t in _parse_string_list(raw.get("tags"))]
    is_trendy = bool(raw.get("is_trendy", False) or "trendy" in tags or "viral" in tags)

    tokens = extract_ingredient_tokens(ingredients, synonym_table=synonym_table)
    if not tokens:
        return None

    name_ar = re.sub(r"\s+", " ", str(raw.get("name_ar") or "").strip())
    description_ar = re.sub(r"\s+", " ", str(raw.get("description_ar") or "").strip())
    ingredients_ar = _parse_string_list(raw.get("ingredients_ar"))
    steps_ar = _parse_string_list(raw.get("steps_ar"))

    return {
        "slug": _slugify(name),
        "name": name,
        "description": description,
        "ingredients": ingredients,
        "steps": steps,
        "name_ar": name_ar,
        "description_ar": description_ar,
        "ingredients_ar": ingredients_ar,
        "steps_ar": steps_ar,
        "cookingTimeMinutes": minutes,
        "difficulty": difficulty,
        "cuisine": cuisine,
        "tags": tags,
        "is_trendy": is_trendy,
        "tokens": tokens,
        "source": source,
    }


def _load_records_from_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected JSON array in {path}")
        return [row for row in loaded if isinstance(row, dict)]
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    records.append(obj)
        return records
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            return list(csv.DictReader(fh))
    raise ValueError(f"Unsupported input file format: {path}")


def build_recipe_db(
    output_path: Path = DEFAULT_DB_PATH,
    curated_path: Path = DEFAULT_CURATED_PATH,
    extra_files: list[Path] | None = None,
    classes_config_path: Path = DEFAULT_CLASSES_CONFIG,
    max_recipes: int = 15000,
) -> dict[str, Any]:
    """Build SQLite + FTS5 ``recipes.db`` from curated and optional extra recipe files."""
    if not curated_path.is_file():
        raise FileNotFoundError(f"Curated recipes file not found: {curated_path}")

    synonym_table = build_synonym_table(classes_config_path)
    sources_with_paths: list[tuple[str, Path]] = [("curated", curated_path)]
    for extra in extra_files or []:
        sources_with_paths.append((extra.stem, extra))

    deduped: dict[str, dict[str, Any]] = {}
    invalid_count = 0
    duplicate_count = 0

    for source_name, file_path in sources_with_paths:
        raw_rows = _load_records_from_file(file_path)
        for raw_row in raw_rows:
            if len(deduped) >= max_recipes:
                break
            normalized = normalize_recipe_record(raw_row, source_name, synonym_table)
            if normalized is None:
                invalid_count += 1
                continue
            slug = normalized["slug"]
            if slug in deduped:
                duplicate_count += 1
                continue
            deduped[slug] = normalized

    if not deduped:
        raise ValueError("Zero valid recipes remained after normalization.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    conn = sqlite3.connect(output_path)
    try:
        conn.executescript(
            """
            PRAGMA journal_mode = DELETE;
            PRAGMA foreign_keys = ON;

            CREATE TABLE recipes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slug TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                ingredients_json TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                name_ar TEXT NOT NULL DEFAULT '',
                description_ar TEXT NOT NULL DEFAULT '',
                ingredients_ar_json TEXT NOT NULL DEFAULT '[]',
                steps_ar_json TEXT NOT NULL DEFAULT '[]',
                cooking_time_minutes INTEGER NOT NULL CHECK(cooking_time_minutes > 0),
                difficulty TEXT NOT NULL CHECK(difficulty IN ('Easy', 'Medium', 'Hard')),
                cuisine TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                is_trendy INTEGER NOT NULL DEFAULT 0,
                ingredient_count INTEGER NOT NULL,
                source TEXT NOT NULL
            );

            CREATE TABLE recipe_ingredients (
                recipe_id INTEGER NOT NULL REFERENCES recipes(id) ON DELETE CASCADE,
                token TEXT NOT NULL,
                PRIMARY KEY (recipe_id, token)
            );

            CREATE INDEX idx_recipe_ingredients_token ON recipe_ingredients(token);
            CREATE INDEX idx_recipes_trendy ON recipes(is_trendy);

            CREATE VIRTUAL TABLE recipes_fts USING fts5(
                recipe_id UNINDEXED,
                name,
                description,
                ingredients_text,
                cuisine,
                tags_text,
                tokenize='porter unicode61'
            );

            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        unique_tokens: set[str] = set()
        egyptian_count = 0
        trendy_count = 0
        arabic_translated_count = 0

        for recipe in deduped.values():
            has_arabic_translation = bool(
                recipe["name_ar"] and recipe["ingredients_ar"] and recipe["steps_ar"]
            )
            if has_arabic_translation:
                arabic_translated_count += 1

            cur = conn.execute(
                """
                INSERT INTO recipes (
                    slug, name, description, ingredients_json, steps_json,
                    name_ar, description_ar, ingredients_ar_json, steps_ar_json,
                    cooking_time_minutes, difficulty, cuisine, tags_json,
                    is_trendy, ingredient_count, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recipe["slug"],
                    recipe["name"],
                    recipe["description"],
                    json.dumps(recipe["ingredients"], ensure_ascii=False),
                    json.dumps(recipe["steps"], ensure_ascii=False),
                    recipe["name_ar"],
                    recipe["description_ar"],
                    json.dumps(recipe["ingredients_ar"], ensure_ascii=False),
                    json.dumps(recipe["steps_ar"], ensure_ascii=False),
                    recipe["cookingTimeMinutes"],
                    recipe["difficulty"],
                    recipe["cuisine"],
                    json.dumps(recipe["tags"], ensure_ascii=False),
                    1 if recipe["is_trendy"] else 0,
                    len(recipe["tokens"]),
                    recipe["source"],
                ),
            )
            recipe_id = cur.lastrowid

            conn.executemany(
                "INSERT INTO recipe_ingredients (recipe_id, token) VALUES (?, ?)",
                [(recipe_id, tok) for tok in recipe["tokens"]],
            )
            unique_tokens.update(recipe["tokens"])

            arabic_ing_terms = " ".join(
                CANONICAL_TO_ARABIC_FTS[tok]
                for tok in recipe["tokens"]
                if tok in CANONICAL_TO_ARABIC_FTS
            )
            arabic_alias_terms = RECIPE_ARABIC_ALIASES.get(recipe["slug"], "")
            normalized_tags = normalize_arabic_text(
                f"{' '.join(recipe['tags'])} {arabic_alias_terms}".strip()
            )
            normalized_ings = normalize_arabic_text(
                f"{' '.join(recipe['ingredients'])} {' '.join(recipe['ingredients_ar'])} {arabic_ing_terms}".strip()
            )

            conn.execute(
                """
                INSERT INTO recipes_fts (
                    recipe_id, name, description, ingredients_text, cuisine, tags_text
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    recipe_id,
                    normalize_arabic_text(f"{recipe['name']} {recipe['name_ar']}".strip()),
                    normalize_arabic_text(f"{recipe['description']} {recipe['description_ar']}".strip()),
                    normalized_ings,
                    normalize_arabic_text(recipe["cuisine"]),
                    normalized_tags,
                ),
            )

            if "egyptian" in recipe["cuisine"].lower() or "egyptian" in recipe["tags"]:
                egyptian_count += 1
            if recipe["is_trendy"]:
                trendy_count += 1

        meta_rows = [
            ("schema_version", "2"),
            ("built_at_utc", datetime.now(timezone.utc).isoformat()),
            ("total_recipes", str(len(deduped))),
            ("arabic_translated_count", str(arabic_translated_count)),
            ("trendy_count", str(trendy_count)),
            ("egyptian_count", str(egyptian_count)),
            ("unique_tokens", str(len(unique_tokens))),
            ("sources", json.dumps([name for name, _ in sources_with_paths])),
        ]
        conn.executemany("INSERT INTO metadata (key, value) VALUES (?, ?)", meta_rows)
        conn.commit()
        conn.execute("ANALYZE")
        conn.execute("VACUUM")
    finally:
        conn.close()

    size_mb = round(output_path.stat().st_size / (1024 * 1024), 4)
    return {
        "output_path": str(output_path.resolve()),
        "total_recipes": len(deduped),
        "arabic_translated_count": arabic_translated_count,
        "egyptian_count": egyptian_count,
        "trendy_count": trendy_count,
        "unique_ingredient_tokens": len(unique_tokens),
        "invalid_rows_skipped": invalid_count,
        "duplicate_rows_skipped": duplicate_count,
        "size_mb": size_mb,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for build_recipe_db."""
    parser = argparse.ArgumentParser(
        description="Build Chefly's offline SQLite + FTS5 recipes.db database."
    )
    parser.add_argument(
        "--curated",
        type=Path,
        default=DEFAULT_CURATED_PATH,
        help=f"Path to curated JSON recipes (default: {DEFAULT_CURATED_PATH}).",
    )
    parser.add_argument(
        "--extra-files",
        type=Path,
        nargs="*",
        default=[],
        help="Optional extra .json/.jsonl/.csv recipe datasets (e.g. Food.com RAW_recipes.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Destination SQLite DB path (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--classes-config",
        type=Path,
        default=DEFAULT_CLASSES_CONFIG,
        help=f"Path to classes.yaml taxonomy (default: {DEFAULT_CLASSES_CONFIG}).",
    )
    parser.add_argument(
        "--max-recipes",
        type=int,
        default=15000,
        help="Maximum recipes to ingest (default: 15000).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = build_recipe_db(
            output_path=args.output,
            curated_path=args.curated,
            extra_files=args.extra_files,
            classes_config_path=args.classes_config,
            max_recipes=args.max_recipes,
        )
    except Exception as exc:  # pragma: no cover
        print(f"Build failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
