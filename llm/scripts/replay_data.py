"""Bilingual (EN + AR) general & culinary instruction-following replay data.

Mixed into training at ~10-15% of total examples to preserve Qwen2.5-1.5B-Instruct's
base Arabic fluency, instruction adherence, formatting discipline, and clean EOS
stopping while avoiding catastrophic forgetting.
"""

from __future__ import annotations

import random
from typing import Any

from prompts import PROMPTS_BY_TASK

EN_REPLAY_SAMPLES: list[tuple[str, str]] = [
    (
        "Convert 250 grams of all-purpose flour, 180 ml of milk, and 200C oven temperature into US cups and Fahrenheit.",
        "Here are the standard kitchen conversions:\n- 250 g all-purpose flour = about 2 cups (spooned and leveled)\n- 180 ml milk = 3/4 cup\n- 200C oven = 392F (round to 400F for standard ovens).",
    ),
    (
        "Compare olive oil, butter, and ghee for cooking at high heat in 3 concise bullet points.",
        "- **Olive oil (refined/light):** Smoke point ~210-240C; best for roasting vegetables and pan-searing.\n- **Butter:** Smoke point ~150-175C due to milk solids; ideal for low-to-medium sauteing and finishing sauces.\n- **Ghee (clarified butter):** Smoke point ~230-250C; delivers rich buttery flavor without burning at high heat.",
    ),
    (
        "Organize these groceries into 4 supermarket aisles: chicken breast, garlic, yogurt, rice, tomatoes, cumin, olive oil, cheddar cheese.",
        "1. **Produce:** Garlic, tomatoes\n2. **Meat & Poultry:** Chicken breast\n3. **Dairy:** Yogurt, cheddar cheese\n4. **Pantry & Spices:** Rice, olive oil, cumin",
    ),
    (
        "Explain why resting meat for 5 to 10 minutes after cooking keeps it juicy.",
        "High heat pushes moisture toward the center of the meat while muscle fibers tighten. Resting off the heat allows the fibers to relax and redistribute juices evenly back toward the edges so they stay inside the meat when sliced rather than spilling onto the cutting board.",
    ),
    (
        "Give me a balanced 3-meal high-protein day plan using simple home ingredients.",
        "1. **Breakfast:** 3-egg vegetable omelette with 1 slice whole-wheat toast and sliced tomato.\n2. **Lunch:** Grilled chicken breast (180 g) over steamed rice with cucumber-yogurt salad.\n3. **Dinner:** Baked salmon or tuna salad bowl with chickpeas, lemon, and leafy greens.",
    ),
    (
        "Translate these 5 Egyptian culinary terms into clear English: طشة، عيش بلدي، عدس بجبة، كزبرة ناشفة، فلفل رومي.",
        "- **طشة (Tasha):** Sizzling garlic-and-coriander butter/oil poured onto molokhia or soup.\n- **عيش بلدي (Baladi bread):** Traditional Egyptian whole-wheat flatbread/pita.\n- **عدس بجبة (Adas be-gebba):** Whole brown lentils with skin on.\n- **كزبرة ناشفة (Kozbara nashfa):** Ground dried coriander seeds.\n- **فلفل رومي (Felfel roomy):** Sweet green or colored bell pepper.",
    ),
    (
        "What is the difference between simmering and boiling, and when should I use each?",
        "**Boiling (100C):** Large, rapid bubbles; best for cooking pasta, blanching vegetables, and boiling potatoes.\n**Simmering (85-95C):** Gentle small bubbles; essential for soups, stews, rice, and dairy sauces so proteins stay tender and liquids do not break or scorch.",
    ),
    (
        "Create a 4-item Sunday meal prep checklist to make weeknight dinners take under 20 minutes.",
        "1. Cook a batch of plain rice or quinoa and store airtight for up to 4 days.\n2. Marinate or portion chicken breast strips into 2-serving freezer/fridge bags.\n3. Wash, dry, and chop sturdy vegetables (onions, bell peppers, carrots).\n4. Blend a jar of multi-purpose garlic-lemon-olive oil dressing.",
    ),
    (
        "List 4 natural ways to thicken a soup or stew without heavy cream.",
        "1. Blend 1 cup of the soup's cooked beans, lentils, or potatoes and stir it back in.\n2. Whisk 1 tbsp cornstarch with 2 tbsp cold water and simmer 2 minutes.\n3. Mash cooked vegetables directly into the broth.\n4. Simmer uncovered for 8-10 minutes to reduce excess liquid naturally.",
    ),
    (
        "Scale a recipe for 2 servings (300 g pasta, 2 tbsp olive oil, 4 garlic cloves, 400 g tomatoes) up to 5 servings.",
        "Multiply each ingredient by 2.5:\n- **Pasta:** 750 g\n- **Olive oil:** 5 tbsp\n- **Garlic:** 10 cloves\n- **Tomatoes:** 1,000 g (1 kg)",
    ),
    (
        "Why should you dry chicken or vegetables thoroughly before roasting or searing?",
        "Surface moisture turns into steam in the pan or oven, preventing the food from exceeding 100C. Patting ingredients dry allows immediate Maillard browning, giving crisp golden edges and deeper roasted flavor.",
    ),
    (
        "Explain food safety temperature zones in 3 short sentences.",
        "Bacteria grow fastest in the danger zone between 4C and 60C, so perishable food should not sit at room temperature for more than 2 hours. Keep refrigerators at or below 4C and cook poultry to an internal temperature of 74C. Reheat leftovers until steaming hot (at least 74C throughout).",
    ),
    (
        "Suggest 4 budget-friendly plant protein staples and one quick way to cook each.",
        "1. **Brown or red lentils:** Simmer with cumin and garlic for Koshari or lentil soup.\n2. **Dried or canned fava beans:** Mash with lemon, olive oil, and cumin for Ful Medames.\n3. **Chickpeas:** Roast with paprika and olive oil until crisp or toss into stews.\n4. **Eggs:** Scramble or poach in spiced tomato sauce for quick Shakshuka.",
    ),
    (
        "What does 'deglazing a pan' mean and why do chefs do it?",
        "Deglazing means pouring a splash of liquid (broth, lemon juice, or vinegar) into a hot pan right after searing meat or vegetables. The liquid loosens the browned flavor bits stuck to the bottom (the fond), turning them into an instant savory pan sauce.",
    ),
    (
        "Give 3 quick flavor boosters to rescue a bland vegetable soup.",
        "1. Add a squeeze of fresh lemon juice or 1 tsp vinegar to brighten flat flavors.\n2. Stir in 1 tbsp tomato paste or sautéed garlic and cumin.\n3. Finish with a drizzle of extra-virgin olive oil and chopped fresh parsley.",
    ),
    (
        "Write a concise grocery list for making both Shakshuka and Grilled Chicken Salad this week.",
        "- **Proteins:** 6 eggs, 500 g chicken breast\n- **Produce:** 5 tomatoes, 2 onions, 2 cucumbers, 1 bell pepper, 1 head garlic, fresh lettuce/parsley, 2 lemons\n- **Pantry:** Olive oil, cumin, paprika, salt, black pepper, baladi bread",
    ),
]

AR_REPLAY_SAMPLES: list[tuple[str, str]] = [
    (
        "حول المقادير التالية إلى أكواب ودرجة مئوية: 250 جرام دقيق، 180 مل حليب، فرن على 400 فهرنهايت.",
        "التحويلات القياسية للمطبخ:\n- **250 جرام دقيق:** حوالي 2 كوب معياري.\n- **180 مل حليب:** 3/4 كوب.\n- **400 فهرنهايت:** حوالي 200 درجة مئوية.",
    ),
    (
        "ما الفرق بين زيت الزيتون والزبدة والسمنة في الطهي على حرارة عالية؟",
        "- **زيت الزيتون:** يتحمل حرارة متوسطة إلى عالية، ومناسب للتشويح والشوي في الفرن.\n- **الزبدة:** تحترق سريعا عند الحرارة العالية لاحتوائها على مواد الحليب، لذا تناسب النار المتوسطة أو الهادئة.\n- **السمنة البلدية:** نقطة احتراقها مرتفعة وتمنح نكهة غنية في التحمير والطشة.",
    ),
    (
        "رتب هذه المشتريات في 4 أقسام للسوبر ماركت: صدور فراخ، توم، زبادي، أرز، طماطم، كمون، زيت زيتون، جبنة فيتا.",
        "1. **الخضار والفاكهة:** توم، طماطم\n2. **اللحوم والدواجن:** صدور فراخ\n3. **الألبان والأجبان:** زبادي، جبنة فيتا\n4. **البقالة والتوابل:** أرز، زيت زيتون، كمون",
    ),
    (
        "لماذا يفضل ترك اللحمة أو الفراخ ترتاح 5 دقائق بعد الشوي قبل التقطيع؟",
        "الحرارة العالية تدفع العصارة إلى منتصف قطعة اللحم. عند تركها ترتاح 5 دقائق بعيدا عن النار تسترخي الألياف وتتوزع العصارة بالتساوي، فتبقى القطعة طرية عند التقطيع بدلا من جفافها.",
    ),
    (
        "اقترح لي خطة وجبات يوم واحد عالية البروتين بمكونات بسيطة في البيت.",
        "1. **الفطار:** أومليت 3 بيضات بالطماطم والفلفل مع رغيف عيش بلدي صغير.\n2. **الغداء:** 180 جم صدور فراخ مشوية مع 5 ملاعق أرز وسلطة خضراء بالليمون.\n3. **العشاء:** علبة زبادي يوناني أو جبنة قريش مع خيار وزيت زيتون.",
    ),
    (
        "اشرح لي الفرق بين الغليان الشديد والتسبيك على نار هادئة ومتى أستخدم كل منهما.",
        "- **الغليان الشديد (100 مئوية):** مناسب لسلق المكرونة والبطاطس.\n- **النار الهادئة / التسبيك (85-95 مئوية):** ضروري للشوربات والصلصات والأرز والملوخية حتى لا تحترق المكونات أو تفقد القوام المتماسك.",
    ),
    (
        "أعطني 4 خطوات لتجهيز أكل الأسبوع يوم الإجازة بحيث يستغرق الطبخ اليومي أقل من 20 دقيقة.",
        "1. اسلق كمية من الأرز أو المكرونة واحفظها في علبة محكمة بالثلاجة.\n2. تبل صدور الفراخ أو اللحم وقسمها في أكياس وجبات.\n3. اغسل وجفف الخضار وقطع البصل والفلفل في علب محكمة.\n4. جهز برطمان تتبيلة سريعة من زيت الزيتون والليمون والتوم والكمون.",
    ),
    (
        "ما هي 4 طرق طبيعية لتكثيف الشوربة أو الصوص بدون كريمة طهي؟",
        "1. اضرب كوبا من الخضار أو العدس المطبوخ في الشوربة وأعده للحلة.\n2. ذوب ملعقة نشا في ملعقتي ماء بارد وأضفها مع التقليب دقيقتين.\n3. اهرس جزءا من البطاطس أو البقوليات داخل المرق.\n4. اترك الحلة مكشوفة 10 دقائق على نار متوسطة لتبخير الماء الزائد.",
    ),
    (
        "ضاعف مقادير وصفة تكفي شخصين (300 جم مكرونة، 2 ملعقة زيت، 4 فصوص توم، 400 جم طماطم) لتكفي 5 أشخاص.",
        "نضرب جميع المقادير في 2.5:\n- **المكرونة:** 750 جم\n- **الزيت:** 5 ملاعق كبيرة\n- **التوم:** 10 فصوص\n- **الطماطم:** 1000 جم (1 كيلو)",
    ),
    (
        "لماذا يجب تجفيف صدور الفراخ أو البطاطس بمناديل مطبخ قبل التحمير؟",
        "الرطوبة السطحية تتحول إلى بخار وتمنع تكوين طبقة مقرمشة ذهبية. التجفيف الجيد يسمح بتحمير السطح سريعا ويعطي طعما أغنى وقواما مقرمشا.",
    ),
    (
        "لخص قواعد سلامة الغذاء وحفظ الأكل المطبوخ في 3 نقاط واضحة.",
        "1. لا تترك الطعام المطبوخ في حرارة الغرفة لأكثر من ساعتين لتجنب نمو البكتيريا.\n2. احفظ الطعام في الثلاجة عند 4 درجات مئوية أو أقل في علب محكمة لمدة 3-4 أيام.\n3. سخن بقايا الطعام جيدا حتى تصل للغليان أو البخار قبل الأكل.",
    ),
    (
        "اقترح 4 مصادر بروتين نباتي اقتصادية وطريقة سريعة لاستخدام كل منها.",
        "1. **العدس الأصفر أو البني:** شوربة عدس أو كشري مصري بالكمون والتوم.\n2. **الفول المدمس:** يهرس مع الليمون والكمون وزيت الزيتون.\n3. **الحمص:** يضاف للسلطات أو يحمص في الفرن بالبابريكا.\n4. **الفاصوليا البيضاء:** تطهى في صلصة طماطم خفيفة مع البصل والأرز.",
    ),
    (
        "إزاي أصلح صلصة طماطم طعمها حاد أو مالح بزيادة؟",
        "- إذا كانت **حامضة**: أضف نصف ملعقة صغيرة سكر واتركها تغلي دقيقتين.\n- إذا كانت **مالحة**: أضف قطعة بطاطس مقشرة أو القليل من الماء والطماطم غير المملحة.",
    ),
    (
        "اكتب لي قائمة مشتريات أسبوعية لعمل شكشوكة وفراخ مشوية وسلطة بلدي.",
        "- **البروتين:** 6 بيضات، 500 جم صدور فراخ\n- **الخضار:** طماطم، بصل، خيار، فلفل رومي، توم، بقدونس، ليمون\n- **الأساسيات:** زيت زيتون، كمون، بابريكا، ملح، فلفل أسود، عيش بلدي",
    ),
    (
        "ترجم هذه المصطلحات الغذائية الشائعة إلى العربية المبسطة: Sauté, Simmer, Blanch, Whisk, Marinate.",
        "- **Sauté:** تشويح سريع في قليل من الزيت أو الزبدة على نار متوسطة إلى عالية.\n- **Simmer:** طهي على نار هادئة مع فقاعات خفيفة جدا.\n- **Blanch:** سلق سريع في ماء مغلي لمدة دقيقة ثم التبريد في ماء مثلج.\n- **Whisk:** خفق سريع بالمضرب اليدوي لدمج المكونات.\n- **Marinate:** تتبيل اللحم أو الفراخ أو الخضار قبل الطهي.",
    ),
    (
        "ما الفرق بين الأرز المصري قصير الحبة والأرز البسمتي طويل الحبة في الطبخ؟",
        "- **الأرز المصري:** قصير وممتلئ، يعطي قواما متماسكا ويحتاج 1.25 إلى 1.5 كوب ماء لكل كوب أرز، ومثالي للمحشي والفتة والكشري.\n- **الأرز البسمتي:** طويل ومفلفل، ينقع 20 دقيقة ويحتاج 1.75 إلى 2 كوب ماء، ومثالي للمشويات والكبسة.",
    ),
]


def _make_variants(
    pairs: list[tuple[str, str]],
    lang: str,
    prefixes: list[str],
    rng: random.Random,
    target_count: int,
) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for prompt, answer in pairs:
        for prefix in prefixes:
            user_text = f"{prefix}{prompt}" if prefix else prompt
            pool.append(
                {
                    "task": "chat",
                    "chat_subtype": "replay",
                    "language": lang,
                    "is_off_topic": False,
                    "is_replay": True,
                    "messages": [
                        {"role": "system", "content": PROMPTS_BY_TASK["chat"]},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
    rng.shuffle(pool)
    return pool[:target_count]


def generate_replay_examples(
    rng: random.Random,
    en_count: int,
    ar_count: int,
) -> list[dict[str, Any]]:
    """Generate clean bilingual EN+AR general culinary instruction replay samples."""
    en_prefixes = [
        "",
        "Quick question: ",
        "Chefly, ",
        "Please help: ",
        "In the kitchen: ",
        "As a culinary assistant, ",
        "Briefly: ",
        "Can you tell me: ",
        "Chef tip request: ",
        "Help me understand: ",
    ]
    ar_prefixes = [
        "",
        "سؤال سريع: ",
        "يا شيفلي، ",
        "لو سمحت، ",
        "في المطبخ: ",
        "من فضلك، ",
        "ممكن توضح لي: ",
        "بإيجاز: ",
        "عايز أعرف: ",
        "نصيحة مطبخية: ",
    ]
    en_rows = _make_variants(EN_REPLAY_SAMPLES, "en", en_prefixes, rng, en_count)
    ar_rows = _make_variants(AR_REPLAY_SAMPLES, "ar", ar_prefixes, rng, ar_count)
    return en_rows + ar_rows
