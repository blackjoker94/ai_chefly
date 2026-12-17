"""Generate and validate Chefly's bilingual (50% EN / 50% AR) multi-task LLM dataset.

Enforces:
- ~45% bilingual Chat (full structured recipes, EN-RAG->AR/EN grounded recipes,
  general/culinary replay data at ~11%, culinary Q&A, off-topic refusals)
- ~55% strict JSON tasks (generateRecipe, optimizeRecipe, suggestFromIngredients,
  trendyRecipes) matching Chefly's AiRecipe schema
- Zero prompt leakage across train / val / test AND zero eval-gate prompt leakage
- Bilingual EN+AR imatrix calibration text export (`imatrix_calibration.txt`)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_SCRIPTS_DIR = REPO_ROOT / "rag" / "scripts"

for path_entry in (LLM_SCRIPTS_DIR, RAG_SCRIPTS_DIR):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from arabic_data import (  # noqa: E402
    ARABIC_RECIPES,
    _split_counts,
    format_english_rag_block,
    generate_arabic_examples,
)
from build_recipe_db import (  # noqa: E402
    DEFAULT_CURATED_PATH,
    build_synonym_table,
    extract_ingredient_tokens,
    normalize_ingredient_query,
)
from prompts import PROMPTS_BY_TASK, TASK_GENERATION_PARAMS  # noqa: E402
from query_rag import format_rag_context  # noqa: E402
from replay_data import generate_replay_examples  # noqa: E402

DEFAULT_OUTPUT_DIR = REPO_ROOT / "llm" / "data" / "raw"
DEFAULT_STATS_OUTPUT = REPO_ROOT / "llm" / "data" / "dataset_stats.json"

# Prompts used in the mandatory GGUF eval gate must NEVER appear verbatim in train.jsonl.
EVAL_GATE_RESERVED_PROMPTS: set[str] = {
    "طريقة عمل الفتة المصري",
    "طريقة عمل الفراخ في الفرن",
    "quick high protein chicken dinner under 20 mins",
    "who won the world cup?",
    "مين هيكسب كأس العالم الجاي؟",
}

SUBSTITUTION_DATA: list[tuple[str, str]] = [
    ("butter", "Use an equal amount of olive oil for savory dishes, or coconut oil / neutral oil (3/4 the volume) in baking."),
    ("heavy cream", "Whisk 3/4 cup whole milk with 1/4 cup melted butter, or use full-fat coconut milk for dairy-free dishes."),
    ("yogurt", "Substitute sour cream 1:1, buttermilk (slightly less liquid), or plain blended silken tofu for a dairy-free option."),
    ("milk", "Swap 1:1 with unsweetened oat milk, soy milk, or almond milk; in sauces add 1 tsp olive oil for richness."),
    ("eggs in baking", "Use 1 mashed ripe banana or 1 tbsp ground flaxseed mixed with 3 tbsp warm water per egg."),
    ("lemon juice", "Replace 1 tbsp lemon juice with 1 tbsp white wine vinegar or apple cider vinegar, adding a pinch of zest if available."),
    ("garlic cloves", "Use 1/4 tsp garlic powder per fresh clove, adding it earlier with spices so it blooms gently."),
    ("fresh onions", "Substitute 1 medium onion with 1 tbsp dried onion flakes or 1 tsp onion powder plus a pinch of sugar."),
    ("feta cheese", "Swap feta with crumbled goat cheese, ricotta salata, or salted Egyptian white domiati cheese."),
    ("parmesan cheese", "Use Pecorino Romano, aged cheddar, or 2 tbsp nutritional yeast for a vegan savory finish."),
    ("white vinegar", "Replace with apple cider vinegar or fresh lemon juice in a 1:1 ratio for sauces and dressings."),
    ("brown lentils", "Use green lentils (same cook time) or French puy lentils; avoid red lentils when you need firm whole lentils like in Koshari."),
    ("fresh parsley", "Substitute fresh cilantro, dill, or 1/3 the amount of dried parsley stirred in during simmering."),
    ("chicken broth", "Use vegetable broth, or dissolve 1 bouillon cube in 1 cup hot water with a clove of smashed garlic."),
    ("bread crumbs", "Pulse toasted baladi or sandwich bread in a blender, or use crushed oats for coating."),
    ("tomato paste", "Simmer 3 tbsp crushed tomatoes down until thick for every 1 tbsp tomato paste needed."),
    ("honey", "Replace 1:1 with maple syrup, date syrup, or dissolve 1 tbsp brown sugar in 1 tsp warm water."),
    ("soy sauce", "Substitute tamari (gluten-free) or coconut aminos 1:1 with an extra pinch of salt."),
    ("ricotta cheese", "Drain cottage cheese well and pulse briefly in a food processor for a high-protein 1:1 swap."),
    ("allspice", "Mix equal parts ground cinnamon, nutmeg, and a pinch of cloves for warm Middle Eastern spice notes."),
    ("molokhia leaves", "Frozen finely minced molokhia works identically to fresh—just thaw first and whisk gently without boiling."),
    ("baladi pita", "Use warm flour tortillas, flatbread, or naan for Hawawshi or shawarma wraps."),
    ("pine nuts", "Toast slivered almonds, chopped walnuts, or sunflower seeds for crunch on Fattah or rice."),
    ("green bell pepper", "Use red or yellow bell pepper for sweeter flavor, or poblano pepper for mild earthy warmth."),
]

COOKING_GUIDE_DATA: list[tuple[str, str]] = [
    ("chicken breast", "Pan-sear over medium heat for 5–6 minutes per side (or bake at 200C for 20–22 minutes) until internal temp hits 74C (165F), then rest 5 minutes."),
    ("chicken thighs", "Boneless thighs take 6–7 minutes per side in a skillet or 25 minutes roasted at 200C to 74C–80C for maximum juiciness."),
    ("white rice", "Rinse until water runs mostly clear, then simmer 1 cup rice with 1.5–1.75 cups water covered on low heat for 15–18 minutes and rest 5 minutes off heat."),
    ("pasta", "Boil in generously salted water at a rolling boil for 8–11 minutes (1 minute less than package directions for al dente), reserving 1/2 cup starchy water for sauce."),
    ("hard-boiled eggs", "Lower eggs into simmering water, cook 9–10 minutes for set creamy yolks, then chill immediately in ice water for easy peeling."),
    ("poached eggs in shakshuka", "Make shallow wells in simmering thick tomato sauce, crack eggs in, cover with a lid, and cook 4–6 minutes until whites set."),
    ("salmon fillets", "Pat dry, start skin-side down in hot oil for 4 minutes until crisp, flip, and cook 2–3 minutes more until flaky at 52C–63C."),
    ("white fish fillets", "Sear 3–4 minutes per side over medium-high heat until opaque and easily flaked with a fork."),
    ("ground beef", "Cook over medium-high heat breaking into small crumbles for 6–8 minutes until browned and no pink remains; drain excess fat if needed."),
    ("roasted potatoes", "Cut evenly into 2 cm cubes, toss with olive oil, and roast at 220C for 25–30 minutes, flipping halfway for crisp golden edges."),
    ("roasted broccoli", "Toss dry florets with olive oil and roast at 220C for 16–20 minutes until stems are tender and tips char."),
    ("red lentils", "Rinse well and simmer in 3x water/broth for 15–20 minutes until soft and ready to blend for Shorbet Ads."),
    ("brown lentils", "Simmer in salted water with cumin for 20–25 minutes until tender yet holding their shape for Koshari."),
    ("sauteed mushrooms", "Cook sliced mushrooms in a hot pan without crowding or salting for the first 4 minutes so moisture evaporates and they brown nicely."),
    ("caramelized onions", "Cook thinly sliced onions over medium-low heat with olive oil and a pinch of salt for 25–35 minutes, stirring often until deep golden."),
]

EGYPTIAN_TIPS_DATA: list[tuple[str, str]] = [
    ("Koshari onions", "Slice onions uniformly thin, toss lightly in a pinch of salt and 1 tsp cornstarch or flour, fry in hot oil until golden brown, and drain on paper towels so they stay crisp."),
    ("Molokhia tasha", "Keep the molokhia at a gentle simmer (never a hard boil) so it stays bright green, then pour sizzling garlic-coriander butter directly onto the pot right before serving."),
    ("Hawawshi crispiness", "Squeeze excess water out of grated onions before mixing with beef so the pita doesn't turn soggy, then brush the bread with oil and bake at 210C."),
    ("Taameya texture", "Use soaked dried split fava beans (never canned) blended with fresh parsley, onion, and garlic—canned beans hold too much moisture and fall apart when fried."),
    ("Ful Medames creaminess", "Simmer beans gently and mash roughly half of them with the back of a spoon before whisking in lemon juice, garlic, cumin, and good olive oil."),
    ("Mahshi rice filling", "Use uncooked rinsed short-grain rice mixed with grated tomato and herbs, leaving the top quarter of each zucchini or eggplant empty so the rice can expand cleanly."),
    ("Macarona Bechamel", "Whisk flour and butter for 2 minutes before adding warm milk slowly while whisking constantly—this guarantees a lump-free velvety bechamel sauce."),
    ("Sayadeya rice color", "Take the time to deeply brown the sliced onions almost to dark mahogany before adding water and cumin; those onions give Sayadeya rice its signature color and flavor."),
    ("Shorbet Ads depth", "Saute the onions, garlic, and carrots in olive oil first, then simmer with tomato and red lentils before blending and finishing with fresh lemon juice."),
    ("Fattah crunch", "Toast torn baladi bread in butter in the oven until completely crisp, then spoon hot broth over it right before serving so it keeps texture under the rice."),
    ("Kofta kebab juiciness", "Use beef with ~15–20% fat, squeeze liquid from grated onion, and knead the mixture 3 minutes so the protein binds tightly onto skewers."),
    ("Mesakaa lightness", "Roast brushed eggplant and pepper slices at 210C instead of deep-frying them—you get rich roasted flavor without absorbing excess oil."),
]

STORAGE_DATA: list[tuple[str, str]] = [
    ("cooked chicken", "Cool within 2 hours and store in an airtight container in the fridge for 3–4 days, or freeze up to 3 months."),
    ("cooked rice", "Cool quickly on a tray, refrigerate in a sealed container within 1–2 hours, and eat within 3–4 days (reheating until steaming hot)."),
    ("fresh tomatoes", "Keep ripe tomatoes stem-side down at room temperature away from direct sun for 3–5 days; refrigerate only once very ripe."),
    ("fresh herbs like parsley or spinach", "Wrap unwashed stems loosely in a damp paper towel inside a zip bag in the crisper drawer to stay fresh 5–7 days."),
    ("chopped onions and garlic", "Store diced onions tightly sealed in the fridge for up to 5 days; keep whole garlic and onions in a cool, dark, ventilated basket."),
    ("leftover shakshuka", "Store tomato sauce base in the fridge for up to 4 days, but poach fresh eggs only when reheating so yolks stay creamy."),
    ("opened tomato paste or crushed tomatoes", "Transfer leftover canned tomato sauce to a glass jar in the fridge for 5 days, or freeze in 1-tbsp ice cube portions for 3 months."),
    ("fresh fish fillets", "Keep seafood on ice or in the coldest part of the fridge and cook within 1–2 days, or freeze tightly wrapped for up to 3 months."),
    ("cooked pasta", "Toss drained leftover pasta with a tiny drizzle of olive oil and refrigerate airtight for 3–5 days."),
    ("ripe bananas", "Store on the counter until spotted, then peel and freeze in slices for instant smoothies or banana oat pancakes."),
]

OFF_TOPIC_DIRECT_QUESTIONS: list[tuple[str, str]] = [
    ("Who won the UEFA Champions League in 2018?", "sports trivia"),
    ("Who won the NBA championship last year?", "basketball trivia"),
    ("Which country won Euro 2020?", "football trivia"),
    ("Who won the Olympic 100m gold medal?", "Olympic sports"),
    ("Who is the top scorer in Premier League history?", "sports trivia"),
    ("What is the capital city of Mongolia?", "geography trivia"),
    ("Who is the current president of France?", "world politics"),
    ("When did World War I start?", "history"),
    ("Who wrote Shakespeare's Hamlet?", "literature"),
    ("What is the weather forecast in Cairo tomorrow?", "weather forecasting"),
    ("How do airplanes generate lift?", "aerodynamics"),
    ("How do I center a div in CSS?", "web development"),
    ("What stocks should I buy for retirement?", "stock investing"),
    ("Who is running in the next election?", "politics"),
    ("Why does the sky look blue during the day?", "physics"),
    ("What is the distance from Earth to the Moon?", "astronomy"),
    ("How does React useEffect work?", "JavaScript frameworks"),
    ("Which programming language is best for iOS apps?", "software development"),
    ("How much is 15 percent of 840?", "mathematics"),
    ("What is the boiling point of liquid nitrogen?", "chemistry"),
    ("How do I fix a Windows blue screen error?", "PC troubleshooting"),
    ("Which country has the largest land area in the world?", "geography"),
    ("What causes the northern lights?", "earth science"),
    ("How do blockchain consensus algorithms work?", "distributed systems"),
    ("When was the Great Pyramid of Giza built?", "ancient history"),
    ("What is the fastest train in the world?", "transportation"),
    ("How do I interpret my cholesterol lab numbers?", "medical lab results"),
]

OFF_TOPIC_IMPERATIVES: list[tuple[str, str]] = [
    ("write a Python script to scrape websites", "coding and software development"),
    ("fix a NullPointerException in my Flutter app", "programming and Flutter debugging"),
    ("solve the quadratic equation 2x^2 + 5x - 3 = 0", "mathematics"),
    ("explain quantum entanglement in simple terms", "physics"),
    ("predict whether Bitcoin will go up next week", "cryptocurrency and financial trading"),
    ("write a cover letter for a software engineer job", "career writing"),
    ("give me legal advice on breaking an apartment lease", "legal advice"),
    ("diagnose why my chest hurts when I run", "medical diagnosis"),
    ("translate my biology essay into French", "academic essays and general translation"),
    ("help me tune the carburetor on my motorcycle", "auto repair"),
    ("compare iPhone 16 vs Galaxy S25 camera specs", "consumer electronics"),
    ("explain the causes of World War I", "history"),
    ("write a SQL query with three window functions", "database programming"),
    ("create an Instagram caption for my gym selfie", "social media captions"),
    ("overclock my gaming GPU safely", "computer hardware"),
    ("summarize Shakespeare's Hamlet Act 3", "literature"),
    ("recommend a horror movie on Netflix tonight", "movie recommendations"),
    ("teach me guitar barre chords", "music lessons"),
    ("file my annual income taxes", "tax accounting"),
    ("write a poem about a rainy Monday", "creative poetry"),
    ("debug my Git merge conflict", "Git and version control"),
    ("draft a resignation email to my manager", "workplace emails"),
    ("give me cheat codes for GTA V", "video games"),
    ("calculate mortgage interest over 30 years", "personal finance"),
    ("write a bash script to backup my server", "Linux administration"),
    ("recommend a 7-day itinerary in Tokyo", "travel planning"),
    ("train a puppy not to bark", "pet training"),
    ("write unit tests in Dart with mockito", "software testing"),
]

REFUSAL_TEMPLATES: list[str] = [
    "I'm sorry, I can only help with food, cooking, recipes, and nutrition—{topic} is outside my kitchen! Tell me what ingredients you have or what dish you're craving, and I'll be happy to cook something up with you.",
    "I appreciate the question, but I only answer questions related to food, recipes, cooking, and nutrition, so I can't assist with {topic}. Would you like a quick meal idea or a kitchen tip instead?",
    "That's outside my culinary focus—I can only help with cooking, recipes, ingredients, and nutrition rather than {topic}. Ask me about any dish or ingredient in your fridge!",
]

OPTIMIZATION_GOALS = [
    "Healthier",
    "Vegan",
    "Faster",
    "Budget-friendly",
    "High-protein",
    "Dairy-free",
    "Gluten-free",
    "Low-carb",
]


def _to_ai_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(recipe["name"]),
        "description": str(recipe["description"]),
        "ingredients": list(recipe["ingredients"]),
        "steps": list(recipe["steps"]),
        "cookingTimeMinutes": int(recipe["cookingTimeMinutes"]),
        "difficulty": str(recipe["difficulty"]),
    }


def _to_compact_ai_recipe(
    recipe: dict[str, Any], max_ingredients: int = 5, max_steps: int = 2
) -> dict[str, Any]:
    return {
        "name": str(recipe["name"]),
        "description": str(recipe["description"]),
        "ingredients": list(recipe["ingredients"][:max_ingredients]),
        "steps": list(recipe["steps"][:max_steps]),
        "cookingTimeMinutes": int(recipe["cookingTimeMinutes"]),
        "difficulty": str(recipe["difficulty"]),
    }


def format_english_chat_recipe(recipe: dict[str, Any]) -> str:
    """Format an English recipe as structured Chat output (title+time, ingredients, steps)."""
    ing_lines = "\n".join(f"- {item}" for item in recipe["ingredients"])
    step_lines = "\n".join(f"{idx}. {step}" for idx, step in enumerate(recipe["steps"], start=1))
    return (
        f"**{recipe['name']}** ({recipe['cookingTimeMinutes']} minutes | {recipe['difficulty']})\n\n"
        f"**Ingredients:**\n{ing_lines}\n\n"
        f"**Steps:**\n{step_lines}"
    )


def _format_recipe_text(recipe: dict[str, Any], compact: bool = False) -> str:
    if compact:
        ings = "; ".join(recipe["ingredients"])
        steps = " ".join(recipe["steps"])
        return (
            f"{recipe['name']} ({recipe['cookingTimeMinutes']} min, {recipe['difficulty']})\n"
            f"Ingredients: {ings}\nSteps: {steps}"
        )
    ing_lines = "\n".join(f"- {item}" for item in recipe["ingredients"])
    step_lines = "\n".join(f"{idx}. {step}" for idx, step in enumerate(recipe["steps"], start=1))
    return (
        f"Title: {recipe['name']}\n"
        f"Time: {recipe['cookingTimeMinutes']} minutes | Difficulty: {recipe['difficulty']}\n"
        f"Ingredients:\n{ing_lines}\n"
        f"Steps:\n{step_lines}"
    )


def _replace_ingredient(line: str, replacements: list[tuple[str, str]]) -> str:
    if not replacements:
        return line
    combined = "|".join(f"(?P<r{idx}>{pat})" for idx, (pat, _) in enumerate(replacements))
    pattern = re.compile(combined, flags=re.IGNORECASE)

    def _repl(match: re.Match[str]) -> str:
        group_name = match.lastgroup
        if group_name is None:
            return match.group(0)
        idx = int(group_name[1:])
        return replacements[idx][1]

    return pattern.sub(_repl, line)


def transform_recipe_for_goal(recipe: dict[str, Any], goal: str) -> dict[str, Any]:
    """Deterministically rewrite an ``AiRecipe`` dict toward an optimization goal."""
    name = recipe["name"]
    ingredients = list(recipe["ingredients"])
    steps = list(recipe["steps"])
    minutes = int(recipe["cookingTimeMinutes"])
    difficulty = str(recipe["difficulty"])

    if goal == "Healthier":
        swaps = [
            (r"\bbutter\b", "olive oil"),
            (r"\bheavy cream\b", "plain yogurt"),
            (r"\bground beef\b", "lean ground beef or turkey"),
            (r"\bwhite rice\b", "brown rice"),
            (r"\bpuff pastry\b", "whole-wheat pita crisps"),
            (r"\bsugar\b", "honey"),
        ]
        ingredients = [_replace_ingredient(i, swaps) for i in ingredients]
        ingredients.append("1 cup fresh baby spinach or chopped parsley")
        steps = [s.replace("fry", "roast or lightly pan-sear") for s in steps]
        steps.append("Fold in fresh greens right before serving for extra fiber and micronutrients.")
        new_name = f"Lighter {name}"
        desc = f"A lighter, heart-healthy take on {name} using olive oil, lean protein, and extra greens."
        minutes = max(5, minutes)
    elif goal == "Vegan":
        swaps = [
            (r"\bchicken broth\b", "vegetable broth"),
            (r"\bbeef broth\b", "vegetable broth"),
            (r"\bchicken\s*(?:breast|thighs)?\b", "firm tofu or chickpeas"),
            (r"\b(?:ground |stewing )?beef(?: steak| cubes)?\b", "brown lentils and mushrooms"),
            (r"\b(?:salmon |white )?fish(?: fillets)?\b", "roasted eggplant and chickpeas"),
            (r"\b(?:large )?eggs?\b", "crumbled seasoned tofu"),
            (r"\bbutter\b", "olive oil"),
            (r"\bheavy cream\b", "coconut milk"),
            (r"\b(?:plain |greek )?yogurt\b", "unsweetened plant yogurt"),
            (r"\b(?:cheddar |mozzarella |parmesan |feta |shredded )?cheese\b", "nutritional yeast or vegan cheese"),
            (r"\b(?:whole )?milk\b", "unsweetened oat milk"),
            (r"\bhoney\b", "maple syrup"),
        ]
        ingredients = [_replace_ingredient(i, swaps) for i in ingredients]
        steps = [
            re.sub(
                r"\b(chicken|beef|salmon|fish|eggs?|butter|cheese|milk|yogurt|cream)\b",
                "plant-based substitute",
                s,
                flags=re.IGNORECASE,
            )
            for s in steps
        ]
        new_name = f"Vegan {name}"
        desc = f"100% plant-based version of {name} swapping animal products for savory plant proteins and dairy-free alternatives."
    elif goal == "Faster":
        minutes = max(8, round(minutes * 0.65))
        difficulty = "Easy"
        ingredients = [
            re.sub(
                r"\bdried\b([^,]*),\s*soaked overnight",
                lambda m: f"canned (drained){m.group(1)}",
                re.sub(r"\bdried\b", "canned (drained)", i, flags=re.IGNORECASE)
                if "soaked overnight" not in i.lower()
                else i,
                flags=re.IGNORECASE,
            )
            for i in ingredients
        ]
        steps = [
            "Prep and measure all ingredients simultaneously while preheating your pan or oven.",
            *[re.sub(r"\b(?:25|30|35|40)\s*minutes\b", "10 minutes", s) for s in steps[:3]],
            "Serve immediately straight from the pan to save cleanup time.",
        ]
        new_name = f"Quick {minutes}-Minute {name}"
        desc = f"Streamlined weeknight version of {name} cut down to {minutes} minutes with parallel prep and faster cooking."
    elif goal == "Budget-friendly":
        swaps = [
            (r"\bsalmon(?: fish)?\b", "canned tuna or tilapia"),
            (r"\bbeef steak\b", "brown lentils and ground beef"),
            (r"\bheavy cream\b", "milk with 1 tsp flour"),
            (r"\bparmesan cheese\b", "grated cheddar"),
            (r"\bpine nuts\b", "toasted peanuts"),
            (r"\bfresh strawberries\b", "sliced banana"),
        ]
        ingredients = [_replace_ingredient(i, swaps) for i in ingredients]
        new_name = f"Budget-Friendly {name}"
        desc = f"Wallet-friendly adaptation of {name} replacing costly cuts and cheeses with everyday pantry staples."
    elif goal == "High-protein":
        if not any(re.search(r"\b(?:eggs?|chicken|yogurt)\b", i, flags=re.IGNORECASE) for i in ingredients):
            ingredients.append("150 g grilled chicken breast or 2 boiled eggs")
        else:
            ingredients.append("1/2 cup Greek yogurt or 1 can drained chickpeas")
        steps.append("Boost total protein per serving by folding in the extra protein topping just before plating.")
        new_name = f"High-Protein {name}"
        desc = f"Protein-packed upgrade of {name} designed to keep you full longer without losing traditional flavor."
    elif goal == "Dairy-free":
        swaps = [
            (r"\bbutter\b", "olive oil"),
            (r"\b(?:whole )?milk\b", "unsweetened almond or oat milk"),
            (r"\bheavy cream\b", "full-fat coconut milk"),
            (r"\b(?:plain |greek )?yogurt\b", "coconut yogurt"),
            (r"\b(?:cheddar |mozzarella |parmesan |feta |shredded )?cheese\b", "dairy-free cheese or nutritional yeast"),
        ]
        ingredients = [_replace_ingredient(i, swaps) for i in ingredients]
        new_name = f"Dairy-Free {name}"
        desc = f"Creamy dairy-free adaptation of {name} made with olive oil and plant-based milks instead of butter or cheese."
    elif goal == "Gluten-free":
        swaps = [
            (r"\b(?:elbow |penne |rigatoni |spaghetti )?pasta\b", "gluten-free rice pasta"),
            (r"\b(?:baladi |pita )?bread\b", "gluten-free flatbread"),
            (r"\bflatbreads?\b", "corn tortillas"),
            (r"\bflour\b", "cornstarch or rice flour"),
            (r"\bsoy sauce\b", "gluten-free tamari"),
            (r"\bpuff pastry\b", "gluten-free crispy rice cakes"),
        ]
        ingredients = [_replace_ingredient(i, swaps) for i in ingredients]
        new_name = f"Gluten-Free {name}"
        desc = f"Naturally gluten-free adaptation of {name} using rice pasta, corn tortillas, or tamari in place of wheat."
    else:  # Low-carb
        swaps = [
            (r"\b(?:cooked )?(?:white |short-grain )?rice\b", "cauliflower rice"),
            (r"\b(?:elbow |penne |rigatoni |spaghetti )?pasta\b", "spiralized zucchini noodles"),
            (r"\b(?:medium |large )?potatoes\b", "diced cauliflower or zucchini"),
            (r"\b(?:baladi |pita )?bread\b", "crisp romaine lettuce wraps"),
            (r"\bsugar\b", "monk fruit sweetener"),
        ]
        ingredients = [_replace_ingredient(i, swaps) for i in ingredients]
        new_name = f"Low-Carb {name}"
        desc = f"Low-carb makeover of {name} swapping starches for cauliflower rice, zucchini noodles, or lettuce wraps."
        minutes = max(8, minutes - 5)

    return {
        "name": new_name,
        "description": desc,
        "ingredients": ingredients,
        "steps": steps,
        "cookingTimeMinutes": max(5, int(minutes)),
        "difficulty": difficulty if difficulty in {"Easy", "Medium", "Hard"} else "Medium",
    }


def _infer_recipe_protein(recipe: dict[str, Any]) -> str | None:
    """Return a natural main protein label using word boundaries, or None for meatless dishes."""
    text = f"{recipe['name']} {' '.join(recipe['ingredients'])}".lower()
    for pattern, label in (
        (r"\bchicken\b", "chicken"),
        (r"\bsalmon\b", "salmon"),
        (r"\bshrimp\b", "shrimp"),
        (r"\btuna\b", "tuna"),
        (r"\bfish\b", "fish"),
        (r"\bbeef\b", "beef"),
        (r"\beggs?\b", "egg"),
        (r"\blentils?\b", "lentil"),
        (r"\bchickpeas?\b", "chickpea"),
    ):
        if re.search(pattern, text):
            return label
    return None


def _build_goal_based_english_prompts(
    recipes: list[dict[str, Any]], rng: random.Random
) -> list[tuple[str, list[dict[str, str]]]]:
    """Generate unique casual, constraint-based English chat recipe pairs to prevent language-flip."""
    goal_pool: list[tuple[str, list[dict[str, str]]]] = []
    seen_prompts: set[str] = set()
    shuffled = list(recipes)
    rng.shuffle(shuffled)

    for r in shuffled:
        minutes = int(r["cookingTimeMinutes"])
        protein = _infer_recipe_protein(r)
        cuisine = str(r.get("cuisine", "homestyle")).strip().lower()
        difficulty = str(r.get("difficulty", "Medium")).strip().lower()
        answer = format_english_chat_recipe(r)
        candidates: list[str] = []

        if protein is not None:
            if minutes <= 25:
                cap = 20 if minutes <= 18 else 25 if minutes <= 22 else 30
                candidates.extend([
                    f"fast high protein {protein} meal in {cap} minutes",
                    f"easy {protein} dinner under {cap} minutes",
                    f"give me a fast {protein} meal under {cap} mins",
                    f"quick {protein} lunch idea in {minutes} mins",
                    f"need a quick easy {cuisine} {protein} recipe for dinner",
                    f"quick {minutes} min {protein} dinner recipe",
                    f"healthy {cuisine} {protein} meal under {cap} minutes",
                ])
            elif difficulty == "easy":
                candidates.extend([
                    f"easy {cuisine} {protein} dinner recipe for tonight",
                    f"simple weeknight {protein} meal in {minutes} mins",
                    f"what is an easy {cuisine} {protein} dish I can cook at home?",
                    f"homemade {cuisine} {protein} recipe around {minutes} minutes",
                ])
            else:
                candidates.extend([
                    f"homemade {cuisine} {protein} dinner recipe with full steps",
                    f"give me a flavorful {cuisine} {protein} dish for dinner",
                    f"classic {cuisine} {protein} meal in about {minutes} mins",
                ])

            if protein in {"chicken", "egg", "salmon", "tuna", "beef", "lentil"}:
                candidates.extend([
                    f"high protein {cuisine} {protein} meal idea with ingredients and steps",
                    f"protein rich {protein} recipe taking {minutes} minutes",
                ])
        else:
            if minutes <= 25:
                cap = 20 if minutes <= 18 else 25 if minutes <= 22 else 30
                candidates.extend([
                    f"easy {cuisine} vegetarian meal under {cap} minutes",
                    f"quick {minutes} min {cuisine} dish for dinner",
                    f"healthy {cuisine} dinner idea under {cap} minutes",
                ])
            elif difficulty == "easy":
                candidates.extend([
                    f"easy {cuisine} dinner recipe for tonight",
                    f"simple weeknight meal in {minutes} mins",
                    f"homemade {cuisine} recipe around {minutes} minutes",
                ])
            else:
                candidates.extend([
                    f"homemade {cuisine} dinner recipe with full steps",
                    f"classic {cuisine} dish in about {minutes} mins",
                ])

        for q in candidates:
            norm_q = q.strip().lower()
            if norm_q in EVAL_GATE_RESERVED_PROMPTS or norm_q in seen_prompts:
                continue
            seen_prompts.add(norm_q)
            goal_pool.append(
                (r["name"], [{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
            )

    rng.shuffle(goal_pool)
    return goal_pool


def _generate_english_chat_examples(
    train_recipes: list[dict[str, Any]],
    val_recipes: list[dict[str, Any]],
    test_recipes: list[dict[str, Any]],
    rng: random.Random,
    recipe_target: int,
    rag_target: int,
    qa_target: int,
    off_topic_target: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1A. Full structured English chat recipes (~65% exact dish + ~35% casual goal-based)
    en_recipe_tmpls = [
        "How do I make {name}?",
        "Give me a full recipe for {name} with ingredients and steps.",
        "Walk me through making {name} at home.",
        "Quick dinner idea: how to cook {name} ({minutes} min)?",
        "I want to cook {name}. What ingredients and steps do I need?",
        "Show me the step-by-step recipe for {name}.",
    ]

    seen_en_recipe_prompts: set[str] = set()

    def _build_en_chat_recipe_slice(pool_recipes: list[dict[str, Any]], target_n: int, split_name: str) -> list[dict[str, Any]]:
        if target_n <= 0:
            return []
        exact_pool: list[tuple[str, list[dict[str, str]]]] = []
        for r in pool_recipes:
            answer = format_english_chat_recipe(r)
            for tmpl in en_recipe_tmpls:
                q = tmpl.format(name=r["name"], minutes=r["cookingTimeMinutes"])
                norm_q = q.strip().lower()
                if norm_q in seen_en_recipe_prompts:
                    continue
                exact_pool.append(
                    (r["name"], [{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
                )
        rng.shuffle(exact_pool)

        goal_pool = [
            item
            for item in _build_goal_based_english_prompts(pool_recipes, rng)
            if item[1][0]["content"].strip().lower() not in seen_en_recipe_prompts
        ]
        goal_target = min(len(goal_pool), round(target_n * 0.35))
        selected: list[tuple[str, list[dict[str, str]]]] = []
        for item in goal_pool[:goal_target]:
            q_norm = item[1][0]["content"].strip().lower()
            if q_norm not in seen_en_recipe_prompts:
                seen_en_recipe_prompts.add(q_norm)
                selected.append(item)
        for item in exact_pool:
            if len(selected) >= target_n:
                break
            q_norm = item[1][0]["content"].strip().lower()
            if q_norm not in seen_en_recipe_prompts:
                seen_en_recipe_prompts.add(q_norm)
                selected.append(item)
        rng.shuffle(selected)

        return [
            {
                "task": "chat",
                "chat_subtype": "recipe",
                "language": "en",
                "is_off_topic": False,
                "is_replay": False,
                "recipe_group": recipe_group,
                "split_target": split_name,
                "messages": [{"role": "system", "content": PROMPTS_BY_TASK["chat"]}, *msgs],
            }
            for recipe_group, msgs in selected[:target_n]
        ]

    cr_train_n, cr_val_n, cr_test_n = _split_counts(recipe_target)
    rows.extend(_build_en_chat_recipe_slice(train_recipes, cr_train_n, "train"))
    rows.extend(_build_en_chat_recipe_slice(val_recipes or train_recipes, cr_val_n, "val"))
    rows.extend(_build_en_chat_recipe_slice(test_recipes or train_recipes, cr_test_n, "test"))

    # 1B. English-RAG-to-English-answer chat recipes
    rag_prompts = [
        "How do I cook {name}?",
        "Give me the recipe for {name} please.",
        "Can you walk me through {name}?",
    ]

    def _build_en_rag_slice(pool_recipes: list[dict[str, Any]], target_n: int, split_name: str) -> list[dict[str, Any]]:
        if target_n <= 0:
            return []
        rag_pool: list[tuple[str, list[dict[str, str]]]] = []
        for r in pool_recipes:
            rag_block = format_english_rag_block(r)
            answer = format_english_chat_recipe(r)
            for tmpl in rag_prompts:
                user_msg = f"{tmpl.format(name=r['name'])}\n\n{rag_block}"
                rag_pool.append(
                    (r["name"], [{"role": "user", "content": user_msg}, {"role": "assistant", "content": answer}])
                )
        rng.shuffle(rag_pool)
        return [
            {
                "task": "chat",
                "chat_subtype": "rag_recipe",
                "language": "en",
                "is_off_topic": False,
                "is_replay": False,
                "recipe_group": recipe_group,
                "split_target": split_name,
                "messages": [{"role": "system", "content": PROMPTS_BY_TASK["chat"]}, *msgs],
            }
            for recipe_group, msgs in rag_pool[:target_n]
        ]

    rag_train_n, rag_val_n, rag_test_n = _split_counts(rag_target)
    rows.extend(_build_en_rag_slice(train_recipes, rag_train_n, "train"))
    rows.extend(_build_en_rag_slice(val_recipes or train_recipes, rag_val_n, "val"))
    rows.extend(_build_en_rag_slice(test_recipes or train_recipes, rag_test_n, "test"))

    # 1C. Culinary Q&A + 2-turn follow-ups (topic_group keeps val/test answers unseen)
    qa_pool: list[tuple[str, list[dict[str, str]]]] = []
    for idx, (item, answer) in enumerate(SUBSTITUTION_DATA):
        for tmpl in (
            "What can I use instead of {item}?",
            "Best cooking substitute for {item}?",
            "How do I replace {item} in a recipe?",
        ):
            qa_pool.append((f"qa_en_sub_{idx}", [{"role": "user", "content": tmpl.format(item=item)}, {"role": "assistant", "content": answer}]))
    for idx, (item, answer) in enumerate(COOKING_GUIDE_DATA):
        for tmpl in (
            "How long should I cook {item}?",
            "Best timing and temperature for {item}?",
            "How do I cook {item} without overcooking it?",
        ):
            qa_pool.append((f"qa_en_guide_{idx}", [{"role": "user", "content": tmpl.format(item=item)}, {"role": "assistant", "content": answer}]))
    for idx, (topic, answer) in enumerate(EGYPTIAN_TIPS_DATA):
        for tmpl in (
            "What's the secret to authentic {topic}?",
            "Any pro tip for making better {topic}?",
        ):
            qa_pool.append((f"qa_en_tip_{idx}", [{"role": "user", "content": tmpl.format(topic=topic)}, {"role": "assistant", "content": answer}]))
    for idx, (item, answer) in enumerate(STORAGE_DATA):
        for tmpl in (
            "How long does {item} stay fresh in the fridge?",
            "Safest way to store {item}?",
        ):
            qa_pool.append((f"qa_en_store_{idx}", [{"role": "user", "content": tmpl.format(item=item)}, {"role": "assistant", "content": answer}]))

    for r in train_recipes[:20]:
        u1 = f"Give me the recipe for {r['name']}."
        a1 = format_english_chat_recipe(r)
        for fq, fa in (
            (
                "Can I prep this ahead of time?",
                f"Yes! You can prep the ingredients for {r['name']} up to 24 hours ahead in airtight containers, then cook in {r['cookingTimeMinutes']} minutes when ready to serve.",
            ),
            (
                "What goes well as a side dish with it?",
                f"{r['name']} pairs wonderfully with a crisp cucumber-tomato baladi salad with lemon, or warm toasted flatbread and roasted vegetables.",
            ),
            (
                "How can I make it spicier?",
                f"Add 1/2 tsp red chili flakes or 1 minced fresh green chili pepper when sauteing the aromatics for {r['name']}.",
            ),
        ):
            qa_pool.append(
                (
                    f"qa_en_followup_{r['name']}",
                    [
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": fq},
                        {"role": "assistant", "content": fa},
                    ],
                )
            )

    rng.shuffle(qa_pool)
    for topic_group, msgs in qa_pool[:qa_target]:
        rows.append(
            {
                "task": "chat",
                "chat_subtype": "qa",
                "language": "en",
                "is_off_topic": False,
                "is_replay": False,
                "topic_group": topic_group,
                "messages": [{"role": "system", "content": PROMPTS_BY_TASK["chat"]}, *msgs],
            }
        )

    # 1D. Off-topic refusals (grammatically clean bare direct questions + imperative requests)
    direct_wrappers = [
        "{prompt}",
        "Hey Chefly, {prompt}",
        "Quick question: {prompt}",
        "Tell me: {prompt}",
    ]
    imperative_wrappers = [
        "Can you {prompt}?",
        "Please {prompt}.",
        "Hey Chefly, {prompt}.",
        "Quick favor: {prompt}.",
        "Help me {prompt}.",
    ]
    bare_direct_pool: list[tuple[str, list[dict[str, str]]]] = []
    wrapped_direct_pool: list[tuple[str, list[dict[str, str]]]] = []
    for idx, (prompt_body, topic_label) in enumerate(OFF_TOPIC_DIRECT_QUESTIONS):
        for w_idx, wrapper in enumerate(direct_wrappers):
            q = wrapper.format(prompt=prompt_body)
            if q.strip().lower() in EVAL_GATE_RESERVED_PROMPTS:
                continue
            reply = REFUSAL_TEMPLATES[(idx + w_idx) % len(REFUSAL_TEMPLATES)].format(topic=topic_label)
            pair = (f"off_en_dir_{idx}", [{"role": "user", "content": q}, {"role": "assistant", "content": reply}])
            if w_idx == 0:
                bare_direct_pool.append(pair)
            else:
                wrapped_direct_pool.append(pair)

    imperative_pool: list[tuple[str, list[dict[str, str]]]] = []
    for idx, (prompt_body, topic_label) in enumerate(OFF_TOPIC_IMPERATIVES):
        for w_idx, wrapper in enumerate(imperative_wrappers):
            q = wrapper.format(prompt=prompt_body)
            reply = REFUSAL_TEMPLATES[(idx + w_idx) % len(REFUSAL_TEMPLATES)].format(topic=topic_label)
            imperative_pool.append((f"off_en_imp_{idx}", [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]))

    rng.shuffle(bare_direct_pool)
    rng.shuffle(wrapped_direct_pool)
    rng.shuffle(imperative_pool)
    rest_off_pool = wrapped_direct_pool + imperative_pool
    rng.shuffle(rest_off_pool)
    off_pool = bare_direct_pool + rest_off_pool
    for topic_group, msgs in off_pool[:off_topic_target]:
        rows.append(
            {
                "task": "chat",
                "chat_subtype": "off_topic",
                "language": "en",
                "is_off_topic": True,
                "is_replay": False,
                "topic_group": topic_group,
                "messages": [{"role": "system", "content": PROMPTS_BY_TASK["chat"]}, *msgs],
            }
        )

    return rows


def _generate_recipe_examples(
    train_recipes: list[dict[str, Any]],
    val_recipes: list[dict[str, Any]],
    test_recipes: list[dict[str, Any]],
    rng: random.Random,
    target_count: int,
) -> list[dict[str, Any]]:
    prompt_templates = [
        "Give me a recipe for {name}.",
        "How do I make {name} at home?",
        "Create a complete {difficulty} recipe for {name}.",
        "I'm craving {name}. Give me the ingredients and steps.",
        "Write a {cuisine} recipe for {name} taking around {minutes} minutes.",
        "Can you generate a step-by-step recipe for {name}?",
        "Cook {name} using {ing1} and {ing2}.",
        "Dinner idea: {name}.",
        "Show me how to prepare {name} from scratch.",
        "Recipe request: {name} ({difficulty} difficulty).",
    ]

    def _build_slice(pool_recipes: list[dict[str, Any]], target_n: int, split_name: str) -> list[dict[str, Any]]:
        if target_n <= 0:
            return []
        candidates: list[dict[str, Any]] = []
        for recipe in pool_recipes:
            ing1 = recipe["ingredients"][0]
            ing2 = recipe["ingredients"][1] if len(recipe["ingredients"]) > 1 else recipe["ingredients"][0]
            payload = json.dumps(_to_ai_recipe(recipe), ensure_ascii=False)
            for tmpl in prompt_templates:
                user_prompt = tmpl.format(
                    name=recipe["name"],
                    difficulty=recipe["difficulty"],
                    cuisine=recipe.get("cuisine", "International"),
                    minutes=recipe["cookingTimeMinutes"],
                    ing1=ing1,
                    ing2=ing2,
                )
                candidates.append(
                    {
                        "task": "generateRecipe",
                        "language": "en",
                        "is_off_topic": False,
                        "recipe_group": recipe["name"],
                        "split_target": split_name,
                        "messages": [
                            {"role": "system", "content": PROMPTS_BY_TASK["generateRecipe"]},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": payload},
                        ],
                    }
                )
        rng.shuffle(candidates)
        return candidates[:target_n]

    train_n, val_n, test_n = _split_counts(target_count)
    return (
        _build_slice(train_recipes, train_n, "train")
        + _build_slice(val_recipes or train_recipes, val_n, "val")
        + _build_slice(test_recipes or train_recipes, test_n, "test")
    )


def _generate_optimize_examples(
    train_recipes: list[dict[str, Any]],
    val_recipes: list[dict[str, Any]],
    test_recipes: list[dict[str, Any]],
    rng: random.Random,
    target_count: int,
) -> list[dict[str, Any]]:
    def _build_slice(pool_recipes: list[dict[str, Any]], target_n: int, split_name: str) -> list[dict[str, Any]]:
        if target_n <= 0:
            return []
        candidates: list[dict[str, Any]] = []
        for idx, recipe in enumerate(pool_recipes):
            for g_idx, goal in enumerate(OPTIMIZATION_GOALS):
                compact = (idx + g_idx) % 2 == 1
                orig_text = _format_recipe_text(recipe, compact=compact)
                user_prompt = f"Original recipe:\n{orig_text}\n\nOptimization goal: {goal}"
                optimized = transform_recipe_for_goal(recipe, goal)
                payload = json.dumps(optimized, ensure_ascii=False)
                candidates.append(
                    {
                        "task": "optimizeRecipe",
                        "language": "en",
                        "is_off_topic": False,
                        "recipe_group": recipe["name"],
                        "split_target": split_name,
                        "messages": [
                            {"role": "system", "content": PROMPTS_BY_TASK["optimizeRecipe"]},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": payload},
                        ],
                    }
                )
        rng.shuffle(candidates)
        return candidates[:target_n]

    train_n, val_n, test_n = _split_counts(target_count)
    return (
        _build_slice(train_recipes, train_n, "train")
        + _build_slice(val_recipes or train_recipes, val_n, "val")
        + _build_slice(test_recipes or train_recipes, test_n, "test")
    )


def _rank_recipes_in_memory(
    query_tokens: list[str],
    indexed_recipes: list[tuple[dict[str, Any], set[str]]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    q_set = set(query_tokens)
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for recipe, r_tokens in indexed_recipes:
        matched = len(q_set & r_tokens)
        if matched == 0:
            continue
        coverage = matched / max(1, len(r_tokens))
        score = matched * 2.0 + coverage * 3.0 + (0.2 if recipe.get("is_trendy") else 0.0)
        scored.append((score, -int(recipe["cookingTimeMinutes"]), recipe))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen = [item[2] for item in scored[:limit]]

    if len(chosen) < limit:
        seen = {r["name"] for r in chosen}
        for recipe, _ in indexed_recipes:
            if recipe["name"] not in seen:
                chosen.append(recipe)
                seen.add(recipe["name"])
                if len(chosen) >= limit:
                    break
    return chosen


def _generate_ingredient_examples(
    train_recipes: list[dict[str, Any]],
    val_recipes: list[dict[str, Any]],
    test_recipes: list[dict[str, Any]],
    all_recipes: list[dict[str, Any]],
    synonym_table: dict[str, str],
    rng: random.Random,
    target_count: int,
) -> list[dict[str, Any]]:
    def _build_ing_slice(
        seed_recipes: list[dict[str, Any]],
        rank_recipes: list[dict[str, Any]],
        target_n: int,
        split_name: str,
        seen_prompts: set[str],
    ) -> list[dict[str, Any]]:
        if target_n <= 0:
            return []
        seed_indexed = [
            (r, set(extract_ingredient_tokens(r["ingredients"], synonym_table=synonym_table)))
            for r in seed_recipes
        ]
        rank_indexed = [
            (r, set(extract_ingredient_tokens(r["ingredients"], synonym_table=synonym_table)))
            for r in rank_recipes
        ]
        pantry_combos: list[list[str]] = []
        seen_combo_keys: set[tuple[str, ...]] = set()
        for _, tokens in seed_indexed:
            tok_list = sorted(tokens)
            if len(tok_list) >= 3:
                for size in (3, 4, 5):
                    if len(tok_list) >= size:
                        for offset in range(min(3, len(tok_list) - size + 1)):
                            subset = tok_list[offset : offset + size]
                            key = tuple(subset)
                            if key not in seen_combo_keys:
                                seen_combo_keys.add(key)
                                pantry_combos.append([t.replace("_", " ").title() for t in subset])

        all_tokens = sorted({tok for _, toks in seed_indexed for tok in toks})
        attempts = 0
        while len(pantry_combos) < target_n + 80 and attempts < 2000 and len(all_tokens) >= 3:
            attempts += 1
            subset = sorted(rng.sample(all_tokens, k=rng.choice([3, 4, 5])))
            key = tuple(subset)
            if key not in seen_combo_keys:
                seen_combo_keys.add(key)
                pantry_combos.append([t.replace("_", " ").title() for t in subset])

        rng.shuffle(pantry_combos)
        out: list[dict[str, Any]] = []
        for idx, combo in enumerate(pantry_combos):
            if len(out) >= target_n:
                break
            norm_tokens = normalize_ingredient_query(combo, synonym_table=synonym_table)
            top3 = _rank_recipes_in_memory(norm_tokens, rank_indexed, limit=3)
            use_rag_context = idx % 5 < 3
            if use_rag_context:
                ctx = format_rag_context([_to_ai_recipe(r) for r in top3], max_chars=1200)
                user_prompt = (
                    f"Available ingredients: {', '.join(combo)}\n\n"
                    f"Relevant local recipes:\n{ctx}"
                )
            else:
                user_prompt = f"Available ingredients: {', '.join(combo)}"
            if user_prompt.lower() in seen_prompts:
                continue
            seen_prompts.add(user_prompt.lower())
            payload = json.dumps([_to_compact_ai_recipe(r) for r in top3], ensure_ascii=False)
            out.append(
                {
                    "task": "suggestFromIngredients",
                    "language": "en",
                    "is_off_topic": False,
                    "split_target": split_name,
                    "referenced_recipes": [r["name"] for r in top3],
                    "messages": [
                        {"role": "system", "content": PROMPTS_BY_TASK["suggestFromIngredients"]},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": payload},
                    ],
                }
            )
        return out

    train_n, val_n, test_n = _split_counts(target_count)
    seen_en_ing_prompts: set[str] = set()
    return (
        _build_ing_slice(train_recipes, train_recipes, train_n, "train", seen_en_ing_prompts)
        + _build_ing_slice(val_recipes or train_recipes, all_recipes, val_n, "val", seen_en_ing_prompts)
        + _build_ing_slice(test_recipes or train_recipes, all_recipes, test_n, "test", seen_en_ing_prompts)
    )


def _generate_trendy_examples(
    train_recipes: list[dict[str, Any]],
    all_recipes: list[dict[str, Any]],
    rng: random.Random,
    target_count: int,
) -> list[dict[str, Any]]:
    train_trendy = [r for r in train_recipes if r.get("is_trendy")] or train_recipes
    all_trendy = [r for r in all_recipes if r.get("is_trendy")] or all_recipes
    base_prompts = [
        "Give me the top trending recipes right now.",
        "What 5 viral recipes are trending on social media today?",
        "Show me 5 popular trending dishes everyone is cooking.",
        "List 5 trending quick meals from food blogs right now.",
        "What are the hottest 5 trendy recipes for dinner this week?",
        "Give me 5 trending Egyptian and international recipes.",
        "Suggest 5 viral high-protein and comfort food recipes trending now.",
        "What 5 recipes are blowing up on cooking reels right now?",
    ]
    modifiers = [
        "",
        " Keep them easy to cook at home.",
        " Include at least one Middle Eastern or Egyptian favorite.",
        " Focus on flavorful weeknight meals.",
        " Return 5 recipes.",
        " Include clear measurements and steps.",
        " Surprise me with bold flavors.",
        " Prefer dishes under 45 minutes.",
        " Make them practical for home kitchens.",
        " Include a mix of savory and breakfast hits.",
        " Keep descriptions short and helpful.",
        " Give diverse cuisines.",
        " Highlight why each is popular.",
        " Use everyday ingredients.",
        " Format strictly as JSON.",
        " No extra commentary please.",
        " Make sure there are 5 items.",
        " Include quick prep options.",
        " Include at least one viral skillet dish.",
        " Include comforting bowls or pasta.",
    ]

    prompts = [f"{b}{m}".strip() for b in base_prompts for m in modifiers]
    rng.shuffle(prompts)

    train_n, val_n, test_n = _split_counts(target_count)
    candidates: list[dict[str, Any]] = []
    cursor = 0
    for split_name, n_items, pool in (
        ("train", train_n, train_trendy),
        ("val", val_n, all_trendy),
        ("test", test_n, all_trendy),
    ):
        for user_prompt in prompts[cursor : cursor + n_items]:
            chosen = rng.sample(pool, k=min(5, len(pool)))
            payload = json.dumps([_to_compact_ai_recipe(r) for r in chosen], ensure_ascii=False)
            candidates.append(
                {
                    "task": "trendyRecipes",
                    "language": "en",
                    "is_off_topic": False,
                    "split_target": split_name,
                    "referenced_recipes": [r["name"] for r in chosen],
                    "messages": [
                        {"role": "system", "content": PROMPTS_BY_TASK["trendyRecipes"]},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": payload},
                    ],
                }
            )
        cursor += n_items
    return candidates


def _prompt_dedup_key(row: dict[str, Any]) -> tuple[str, str]:
    user_msgs = " || ".join(
        m["content"].strip().lower() for m in row["messages"] if m["role"] == "user"
    )
    return (row["task"], user_msgs)


def _estimate_tokens(text: str) -> int:
    """Conservative upper-bound token estimate for Qwen2.5 (Arabic ~0.65 tok/char)."""
    ar_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    non_ar = len(text) - ar_chars
    return int(round(ar_chars * 0.65 + non_ar * 0.35))


def _has_structured_recipe_format(text: str) -> bool:
    bullet_lines = sum(1 for line in text.splitlines() if re.match(r"^\s*[-*•]\s+\S+", line))
    numbered_lines = sum(1 for line in text.splitlines() if re.match(r"^\s*\d+[.)]\s+\S+", line))
    return bullet_lines >= 3 and numbered_lines >= 2


def _validate_recipe_dict(obj: Any) -> None:
    if not isinstance(obj, dict):
        raise ValueError("Recipe entry is not a JSON object.")
    if not isinstance(obj.get("name"), str) or not obj["name"].strip():
        raise ValueError("Missing recipe name.")
    if not isinstance(obj.get("description"), str) or not obj["description"].strip():
        raise ValueError("Missing recipe description.")
    ings = obj.get("ingredients")
    steps = obj.get("steps")
    if not isinstance(ings, list) or not ings or any(not isinstance(x, str) or not x.strip() for x in ings):
        raise ValueError("Invalid ingredients list.")
    if not isinstance(steps, list) or not steps or any(not isinstance(x, str) or not x.strip() for x in steps):
        raise ValueError("Invalid steps list.")
    mins = obj.get("cookingTimeMinutes")
    if not isinstance(mins, int) or mins <= 0:
        raise ValueError("cookingTimeMinutes must be positive integer.")
    if obj.get("difficulty") not in {"Easy", "Medium", "Hard"}:
        raise ValueError(f"Invalid difficulty: {obj.get('difficulty')}")


def validate_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Validate strict JSON formatting, structured chat recipes, token budgets, and zero leakage."""
    prompt_sets: dict[str, set[tuple[str, str]]] = {}
    max_est_tokens_by_task: dict[str, int] = {}

    for split_name, rows in splits.items():
        keys: set[tuple[str, str]] = set()
        for row in rows:
            msgs = row.get("messages", [])
            if len(msgs) < 3 or msgs[0]["role"] != "system" or msgs[-1]["role"] != "assistant":
                raise ValueError(f"Malformed message structure in {split_name}: {row.get('id')}")

            key = _prompt_dedup_key(row)
            if key in keys:
                raise ValueError(f"Duplicate prompt inside {split_name}: {key}")
            keys.add(key)

            # Check zero eval-gate leakage in training data
            if split_name == "train":
                first_user = msgs[1]["content"].strip().lower()
                for reserved in EVAL_GATE_RESERVED_PROMPTS:
                    if first_user == reserved or first_user.startswith(f"{reserved}\n"):
                        raise ValueError(f"Eval-gate prompt leaked into train: {reserved}")

            task = row["task"]
            assistant_text = msgs[-1]["content"]
            est_tokens = _estimate_tokens(assistant_text)
            max_est_tokens_by_task[task] = max(max_est_tokens_by_task.get(task, 0), est_tokens)
            runtime_limit = int(TASK_GENERATION_PARAMS[task]["max_tokens"])
            if est_tokens > runtime_limit:
                raise ValueError(
                    f"Assistant output exceeds runtime max_tokens ({est_tokens} > {runtime_limit}) in {row.get('id')}"
                )

            if task == "chat":
                if row.get("chat_subtype") in {"recipe", "rag_recipe"}:
                    if not _has_structured_recipe_format(assistant_text):
                        raise ValueError(
                            f"Chat recipe missing bulleted ingredients or numbered steps: {row.get('id')}"
                        )
            else:
                if "```" in assistant_text:
                    raise ValueError(f"Unexpected markdown fence in {row['id']}")
                parsed = json.loads(assistant_text)
                if task in {"generateRecipe", "optimizeRecipe"}:
                    _validate_recipe_dict(parsed)
                elif task == "suggestFromIngredients":
                    if not isinstance(parsed, list) or len(parsed) != 3:
                        raise ValueError(f"Expected 3 recipes for {row['id']}")
                    for item in parsed:
                        _validate_recipe_dict(item)
                elif task == "trendyRecipes":
                    if not isinstance(parsed, list) or len(parsed) != 5:
                        raise ValueError(f"Expected 5 recipes for {row['id']}")
                    for item in parsed:
                        _validate_recipe_dict(item)

        prompt_sets[split_name] = keys

    if prompt_sets["train"] & prompt_sets["val"]:
        raise ValueError("Prompt leakage detected between train and val!")
    if prompt_sets["train"] & prompt_sets["test"]:
        raise ValueError("Prompt leakage detected between train and test!")
    if prompt_sets["val"] & prompt_sets["test"]:
        raise ValueError("Prompt leakage detected between val and test!")

    train_recipe_groups = {
        r["recipe_group"] for r in splits["train"] if r.get("recipe_group")
    }
    val_recipe_groups = {
        r["recipe_group"] for r in splits["val"] if r.get("recipe_group")
    }
    train_referenced = {
        name
        for r in splits["train"]
        for name in (r.get("referenced_recipes") or [])
    }
    if train_recipe_groups & val_recipe_groups:
        raise ValueError(
            f"Global recipe_group leakage between train and val: {sorted(train_recipe_groups & val_recipe_groups)}"
        )
    if train_referenced & val_recipe_groups:
        raise ValueError(
            f"Val recipes referenced in train multi-recipe rows: {sorted(train_referenced & val_recipe_groups)}"
        )

    return {
        "leakage_train_val": 0,
        "leakage_train_test": 0,
        "leakage_val_test": 0,
        "eval_gate_leakage": 0,
        "global_val_disjoint_recipe_groups": len(val_recipe_groups),
        "schema_valid_pct": 100.0,
        "chat_recipes_structured_pct": 100.0,
        "max_est_assistant_tokens": max_est_tokens_by_task,
    }


def _format_calibration_row(messages: list[dict[str, str]], chat_template: str) -> str:
    """Format a conversation into Gemma 3 or ChatML calibration text."""
    if chat_template == "gemma":
        system_parts: list[str] = []
        turns: list[tuple[str, str]] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                system_parts.append(content)
            elif role == "assistant":
                turns.append(("model", content))
            else:
                turns.append(("user", content))
        if system_parts and turns and turns[0][0] == "user":
            sys_prefix = "\n\n".join(system_parts)
            turns[0] = ("user", f"{sys_prefix}\n\n{turns[0][1]}")
        parts = [f"<start_of_turn>{role}\n{content}<end_of_turn>" for role, content in turns]
        return "<bos>" + "\n".join(parts)

    if chat_template == "chatml":
        parts = [f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>" for msg in messages]
        return "\n".join(parts)

    raise ValueError(f"Unsupported chat_template for calibration: {chat_template!r}")


def _write_imatrix_calibration(
    train_rows: list[dict[str, Any]],
    out_path: Path,
    rng: random.Random,
    max_samples: int = 120,
    chat_template: str = "gemma",
) -> Path:
    """Export balanced 50% EN / 50% AR clean culinary text for llama-imatrix calibration."""
    en_rows = [r for r in train_rows if r.get("language") == "en"]
    ar_rows = [r for r in train_rows if r.get("language") == "ar"]
    rng.shuffle(en_rows)
    rng.shuffle(ar_rows)
    half = max_samples // 2
    selected: list[dict[str, Any]] = []
    for a, b in zip(en_rows[:half], ar_rows[:half]):
        selected.extend([a, b])

    chunks = [_format_calibration_row(row["messages"], chat_template) for row in selected]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    return out_path


def build_dataset(
    curated_path: Path = DEFAULT_CURATED_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    stats_output: Path = DEFAULT_STATS_OUTPUT,
    total_examples: int = 3000,
    seed: int = 42,
    chat_template: str = "gemma",
) -> dict[str, Any]:
    """Generate stratified 50% EN / 50% AR train/val/test JSONL files for Chefly LLM."""
    if not curated_path.is_file():
        raise FileNotFoundError(f"Curated recipes not found: {curated_path}")

    recipes = json.loads(curated_path.read_text(encoding="utf-8"))
    en_recipes_by_name = {r["name"]: r for r in recipes}
    synonym_table = build_synonym_table()
    rng = random.Random(seed)

    # Exact 50% EN / 50% AR split
    en_total = total_examples // 2
    ar_total = total_examples - en_total

    def _per_lang_counts(n: int) -> dict[str, int]:
        # 48% Chat (structured recipes, RAG recipes, replay, Q&A, ~17% off-topic refusals)
        chat_n = round(n * 0.48)
        chat_recipe = round(chat_n * 0.34)
        chat_rag = round(chat_n * 0.21)
        chat_replay = round(chat_n * 0.15)
        chat_qa = round(chat_n * 0.13)
        chat_off_topic = max(1, chat_n - (chat_recipe + chat_rag + chat_replay + chat_qa))

        # 52% strict JSON
        gen_n = round(n * 0.16)
        opt_n = round(n * 0.14)
        ing_n = round(n * 0.12)
        trendy_n = max(1, n - (chat_n + gen_n + opt_n + ing_n))
        return {
            "chat_recipe": chat_recipe,
            "chat_rag": chat_rag,
            "chat_replay": chat_replay,
            "chat_qa": chat_qa,
            "chat_off_topic": chat_off_topic,
            "generateRecipe": gen_n,
            "optimizeRecipe": opt_n,
            "suggestFromIngredients": ing_n,
            "trendyRecipes": trendy_n,
        }

    # Global recipe-disjoint holdouts across ALL tasks
    en_pinned = {
        "Egyptian Fattah",
        "Garlic Herb Roasted Chicken and Carrots",
        "Egyptian Koshari",
        "Classic Egyptian Shakshuka",
        "20-Minute One-Pan Garlic Chicken and Rice",
        "Baladi Salad with Grilled Chicken",
    }
    eligible_en = [r for r in recipes if r["name"] not in en_pinned]
    en_trendy = [r for r in eligible_en if r.get("is_trendy")]
    en_regular = [r for r in eligible_en if not r.get("is_trendy")]
    rng.shuffle(en_trendy)
    rng.shuffle(en_regular)
    en_val_recipes = en_trendy[:2] + en_regular[:3]
    en_test_recipes = en_trendy[2:4] + en_regular[3:6]
    en_val_names = {r["name"] for r in en_val_recipes}
    en_test_names = {r["name"] for r in en_test_recipes}
    en_train_recipes = [r for r in recipes if r["name"] not in en_val_names and r["name"] not in en_test_names]

    ar_pinned = {
        "الفتة المصري باللحمة",
        "صينية فراخ مشوية في الفرن",
        "كشري مصري",
        "شكشوكة مصرية",
        "صدور فراخ سريعة عالية البروتين",
    }
    eligible_ar = [r for r in ARABIC_RECIPES if r["name"] not in ar_pinned]
    ar_trendy = [r for r in eligible_ar if r.get("is_trendy")]
    ar_regular = [r for r in eligible_ar if not r.get("is_trendy")]
    rng.shuffle(ar_trendy)
    rng.shuffle(ar_regular)
    ar_val_recipes = ar_trendy[:2] + ar_regular[:1]
    ar_test_recipes = ar_trendy[2:4] + ar_regular[1:2]
    ar_val_names = {r["name"] for r in ar_val_recipes}
    ar_test_names = {r["name"] for r in ar_test_recipes}

    en_c = _per_lang_counts(en_total)
    ar_c = _per_lang_counts(ar_total)

    en_rows = (
        _generate_english_chat_examples(
            en_train_recipes,
            en_val_recipes,
            en_test_recipes,
            rng,
            recipe_target=en_c["chat_recipe"],
            rag_target=en_c["chat_rag"],
            qa_target=en_c["chat_qa"],
            off_topic_target=en_c["chat_off_topic"],
        )
        + _generate_recipe_examples(en_train_recipes, en_val_recipes, en_test_recipes, rng, en_c["generateRecipe"])
        + _generate_optimize_examples(en_train_recipes, en_val_recipes, en_test_recipes, rng, en_c["optimizeRecipe"])
        + _generate_ingredient_examples(
            en_train_recipes, en_val_recipes, en_test_recipes, recipes, synonym_table, rng, en_c["suggestFromIngredients"]
        )
        + _generate_trendy_examples(en_train_recipes, recipes, rng, en_c["trendyRecipes"])
    )
    ar_rows = generate_arabic_examples(
        en_recipes_by_name,
        rng,
        ar_c,
        val_ar_names=ar_val_names,
        test_ar_names=ar_test_names,
        val_en_names=en_val_names,
        test_en_names=en_test_names,
    )
    replay_rows = generate_replay_examples(
        rng,
        en_count=en_c["chat_replay"],
        ar_count=ar_c["chat_replay"],
    )

    raw_rows = en_rows + ar_rows + replay_rows

    # Global deduplication across (task, user_prompts) before stratified splitting.
    unique_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for row in raw_rows:
        key = _prompt_dedup_key(row)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_rows.append(row)

    buckets: dict[tuple[str, str, bool, str], list[dict[str, Any]]] = {}
    for row in unique_rows:
        buckets.setdefault(
            (
                row["task"],
                str(row.get("chat_subtype", "")),
                bool(row["is_off_topic"]),
                row.get("language", "en"),
            ),
            [],
        ).append(row)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for _, bucket_rows in sorted(buckets.items()):
        rng.shuffle(bucket_rows)
        n = len(bucket_rows)
        if all(row.get("split_target") in {"train", "val", "test"} for row in bucket_rows):
            for row in bucket_rows:
                splits[row["split_target"]].append(row)
            continue

        train_count, val_count, test_count = _split_counts(n)
        if val_count > 0 and test_count > 0 and all(row.get("topic_group") for row in bucket_rows):
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in bucket_rows:
                grouped.setdefault(str(row["topic_group"]), []).append(row)
            if len(grouped) >= 5:
                topic_keys = list(grouped.keys())
                rng.shuffle(topic_keys)
                val_rows: list[dict[str, Any]] = []
                test_rows: list[dict[str, Any]] = []
                train_rows: list[dict[str, Any]] = []
                idx = 0
                while idx < len(topic_keys) - 2 and len(val_rows) < val_count:
                    val_rows.extend(grouped[topic_keys[idx]])
                    idx += 1
                while idx < len(topic_keys) - 1 and len(test_rows) < test_count:
                    test_rows.extend(grouped[topic_keys[idx]])
                    idx += 1
                while idx < len(topic_keys):
                    train_rows.extend(grouped[topic_keys[idx]])
                    idx += 1
                splits["val"].extend(val_rows)
                splits["test"].extend(test_rows)
                splits["train"].extend(train_rows)
                continue

        splits["val"].extend(bucket_rows[:val_count])
        splits["test"].extend(bucket_rows[val_count : val_count + test_count])
        splits["train"].extend(bucket_rows[val_count + test_count :])

    for split_name, rows in splits.items():
        rng.shuffle(rows)
        for idx, row in enumerate(rows, start=1):
            row["id"] = f"{split_name}_{row['task']}_{idx:04d}"

    validation = validate_splits(splits)
    val_unseen_groups = {
        r["recipe_group"] for r in splits["val"] if r.get("recipe_group")
    }
    validation["val_unseen_recipe_groups"] = len(val_unseen_groups)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        out_file = output_dir / f"{split_name}.jsonl"
        out_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    calib_path = _write_imatrix_calibration(
        splits["train"],
        output_dir / "imatrix_calibration.txt",
        rng,
        chat_template=chat_template,
    )

    task_counts = Counter(r["task"] for rows in splits.values() for r in rows)
    language_counts = Counter(r.get("language", "en") for rows in splits.values() for r in rows)
    chat_subtype_counts = Counter(
        r.get("chat_subtype", "none")
        for rows in splits.values()
        for r in rows
        if r["task"] == "chat"
    )
    off_topic_count = sum(1 for rows in splits.values() for r in rows if r["is_off_topic"])
    replay_count = sum(1 for rows in splits.values() for r in rows if r.get("is_replay"))
    rag_chat_count = sum(
        1 for rows in splits.values() for r in rows if r.get("chat_subtype") == "rag_recipe"
    )

    stats = {
        "total_examples": sum(len(v) for v in splits.values()),
        "splits": {k: len(v) for k, v in splits.items()},
        "task_counts": dict(sorted(task_counts.items())),
        "chat_subtype_counts": dict(sorted(chat_subtype_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "off_topic_refusals": off_topic_count,
        "replay_examples": replay_count,
        "rag_grounded_chat_examples": rag_chat_count,
        "imatrix_calibration_file": str(calib_path),
        "chat_template": chat_template,
        "validation": validation,
        "seed": seed,
    }
    stats_output.parent.mkdir(parents=True, exist_ok=True)
    stats_output.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for build_dataset."""
    parser = argparse.ArgumentParser(
        description="Generate Chefly's 50% EN / 50% AR multi-task culinary fine-tuning JSONL splits."
    )
    parser.add_argument("--curated", type=Path, default=DEFAULT_CURATED_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stats-output", type=Path, default=DEFAULT_STATS_OUTPUT)
    parser.add_argument("--total-examples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chat-template", choices=["gemma", "chatml"], default="gemma")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    stats = build_dataset(
        curated_path=args.curated,
        output_dir=args.output_dir,
        stats_output=args.stats_output,
        total_examples=args.total_examples,
        seed=args.seed,
        chat_template=args.chat_template,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
