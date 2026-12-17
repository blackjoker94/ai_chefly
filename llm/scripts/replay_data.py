"""Bilingual (EN + AR) general & culinary instruction-following replay data.

Mixed into training at ~10-15% of chat examples to preserve base Arabic fluency,
instruction adherence, formatting discipline, and clean EOS stopping while avoiding
catastrophic forgetting and over-repetition of identical answers.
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
        "1. Cook a batch of plain rice or quinoa and store airtight for up to 4 days.\n2. Marinate or portion chicken breast strips into 2-serving freezer/fridge bags.\n3. Wash, dry, and chop sturdy vegetables (onions, bell peppers, carrots).\n4. Whisk together a small bottle of garlic-lemon-olive oil dressing.",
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
    (
        "How do I stop fried onions for Koshari from turning soggy after draining?",
        "Slice onions evenly thin, toss lightly with a pinch of salt and 1 tsp cornstarch, fry in hot oil until golden brown, and spread them in a single layer on paper towels.",
    ),
    (
        "What is the best way to thaw frozen chicken breast safely before dinner?",
        "Thaw chicken breast overnight in the refrigerator on a bottom-shelf plate, or submerge the sealed bag in cold tap water changed every 30 minutes—never thaw poultry at room temperature.",
    ),
    (
        "Give me 3 easy ways to boost protein in a vegetarian lentil or chickpea meal.",
        "1. Top warm lentils or chickpeas with plain Greek yogurt or crumbled feta cheese.\n2. Serve alongside quinoa or whole-grain toast instead of plain white rice.\n3. Add toasted pumpkin seeds, hemp seeds, or a soft-boiled egg.",
    ),
    (
        "Why does garlic turn bitter if added too early to a hot pan?",
        "Garlic has very low moisture and high natural sugars, so high dry heat scorches it within 30–45 seconds. Add minced garlic after onions soften, or lower the heat first.",
    ),
    (
        "What is the difference between baking soda and baking powder?",
        "**Baking soda** is pure sodium bicarbonate and needs an acidic ingredient (yogurt, lemon juice, or buttermilk) to rise. **Baking powder** already includes an acid, so it reacts automatically with moisture and oven heat.",
    ),
    (
        "How do I prevent pasta sauce from separating from the noodles?",
        "Save 1/2 cup of starchy pasta cooking water before draining, then toss the slightly undercooked pasta directly in the warm sauce over low heat for 1–2 minutes while splashing in the starchy water.",
    ),
    (
        "Give 3 knife safety and prep habits that speed up home cooking.",
        "1. Tuck fingertips inward like a claw while guiding food with your non-knife hand.\n2. Place a damp paper towel under your cutting board so it never slips.\n3. Keep one small bowl beside you for peels and scraps so your board stays clear.",
    ),
    (
        "Why should I bloom ground spices like cumin and paprika in warm oil?",
        "Most spice aroma compounds are fat-soluble, so warming ground cumin, coriander, or paprika gently in oil for 20–30 seconds releases deeper flavor throughout the dish without tasting raw or dusty.",
    ),
    (
        "How do I fix a tomato sauce that tastes overly acidic?",
        "Simmer the sauce uncovered for 5–10 minutes longer to mellow the raw tomato bite, then balance acidity with 1/2 tsp sugar, a finely grated carrot, or 1 tbsp butter/olive oil.",
    ),
    (
        "What causes roasted vegetables to turn mushy instead of crispy?",
        "Overcrowding the baking sheet traps steam and boils the vegetables. Spread pieces in a single layer with space between them, dry them well, and roast at 210–220C.",
    ),
    (
        "How can I keep yogurt from curdling when adding it to a hot chicken or curry sauce?",
        "Lower the heat to minimum, whisk the yogurt smooth first, and stir a spoonful of warm sauce into the yogurt to temper it before folding it back into the pan.",
    ),
    (
        "What is the safest way to check if whole chicken thighs or breasts are fully cooked without drying them out?",
        "Use an instant-read thermometer in the thickest part: 74C (165F) for breasts and 75–80C for juicy thighs, or slice slightly to confirm juices run clear with no pink center.",
    ),
    (
        "Suggest 3 quick healthy snacks I can assemble in under 5 minutes.",
        "1. Cucumber slices with hummus and a pinch of cumin.\n2. Plain Greek yogurt topped with sliced banana and cinnamon.\n3. Hard-boiled egg halves sprinkled with black pepper and paprika.",
    ),
    (
        "Why does rinsing white rice before cooking change the final texture?",
        "Rinsing washes away loose surface starch that otherwise turns gummy during simmering, leaving cooked grains lighter, separate, and fluffy.",
    ),
    (
        "How do I reheat leftover rice or pasta so it stays moist instead of dry?",
        "Sprinkle 1 tbsp water per serving over the rice or pasta, cover loosely with a lid or damp paper towel, and steam gently on the stovetop or microwave until hot throughout.",
    ),
    (
        "What is the difference between white, yellow, and red onions in everyday cooking?",
        "- **Yellow onions:** Balanced sweetness and sharpness; ideal for soups, stews, and sautéing.\n- **Red onions:** Milder crisp bite and vibrant color; best raw in salads or quick pickles.\n- **White onions:** Sharp and clean flavor; great for crispy fried toppings and salsas.",
    ),
    (
        "List 3 ways to reduce excess sodium in a soup or stew that accidentally got too salty.",
        "1. Dilute with a splash of unsalted broth, water, or plain crushed tomatoes.\n2. Add starchy unsalted ingredients like peeled potato quarters or extra cooked rice.\n3. Balance the palate with a squeeze of fresh lemon juice.",
    ),
    (
        "How long do dried spices stay potent in a kitchen pantry?",
        "Whole spices (cumin seeds, peppercorns, cinnamon sticks) keep peak flavor for 2–3 years, while ground spices stay vibrant for 6–12 months when stored cool and away from stove steam.",
    ),
    (
        "What makes an egg omelette fluffy instead of flat and rubbery?",
        "Whisk eggs just until yolk and white combine, cook over medium-low heat in melted butter or olive oil, and fold while the top surface is still slightly glossy rather than browned.",
    ),
    (
        "Give a 3-step template for building a balanced weeknight grain bowl.",
        "1. **Base:** Warm rice, quinoa, or roasted sweet potato cubes.\n2. **Protein + Veg:** Seared chicken, fish, eggs, or chickpeas plus roasted or crisp raw vegetables.\n3. **Sauce:** Lemon-tahini, garlic yogurt, or olive oil-herb dressing.",
    ),
    (
        "Why should you preheat a stainless steel or cast-iron skillet before adding oil?",
        "Preheating the dry pan expands the metal surface slightly so when cold oil hits it, the oil forms a smooth slick barrier that keeps fish or chicken from sticking.",
    ),
    (
        "How do I keep cut apples or potatoes from turning brown while prepping?",
        "Submerge potato pieces in a bowl of cold water until cooking, and toss sliced apples with a few drops of lemon juice diluted in water.",
    ),
    (
        "Explain the difference between extra-virgin olive oil and regular olive oil in 2 sentences.",
        "Extra-virgin olive oil is cold-pressed and unrefined with bold peppery flavor, making it ideal for dressings, finishing dishes, and gentle sautéing. Regular/light olive oil is refined for a neutral taste and higher smoke point, suited for roasting or searing.",
    ),
    (
        "What are 4 pantry staples that let you cook a fast dinner even when the fridge is nearly empty?",
        "1. **Dry pasta or rice** for a 15-minute base.\n2. **Canned tomatoes or tomato paste** for quick sauces.\n3. **Garlic and onions** for instant aromatic depth.\n4. **Canned chickpeas, lentils, or eggs** for fast protein.",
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
        "1. اسلق كمية من الأرز أو المكرونة واحفظها في علبة محكمة بالثلاجة.\n2. تبل صدور الفراخ أو اللحم وقسمها في أكياس وجبات.\n3. اغسل وجفف الخضار وقطع البصل والفلفل في علب محكمة.\n4. اخلط تتبيلة سريعة في زجاجة صغيرة من زيت الزيتون والليمون والتوم والكمون.",
    ),
    (
        "ما هي 4 طرق طبيعية لتكثيف الشوربة أو الصوص بدون كريمة طهي؟",
        "1. اضرب كوبا من الخضار أو العدس المطبوخ في الشوربة وأعده للحلة.\n2. ذوب ملعقة صغيرة نشا في ملعقتي ماء بارد وأضفها مع التقليب دقيقتين.\n3. اهرس جزءا من البطاطس أو البقوليات داخل المرق.\n4. اترك الحلة مكشوفة 10 دقائق على نار متوسطة لتبخير الماء الزائد.",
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
    (
        "ما هي الطريقة الآمنة لفك تجميد صدور الفراخ قبل الطهي؟",
        "انقل الفراخ المجمدة إلى الرف السفلي في الثلاجة قبلها بليلة كاملة، أو ضعها في كيس محكم داخل ماء بارد يتغير كل 30 دقيقة، وتجنب تركها في حرارة الغرفة.",
    ),
    (
        "كيف أمنع احتراق التوم المفروم أثناء التشويح؟",
        "لا تضع التوم في زيت ساخن جدا بمفرده؛ شوح البصل أولا ثم أضف التوم على نار متوسطة لمدة 30 إلى 45 ثانية فقط قبل إضافة الطماطم أو الشوربة.",
    ),
    (
        "ما هي 3 طرق بسيطة لزيادة البروتين في وجبة نباتية بالعدس أو الحمص؟",
        "1. أضف ملعقتين من الزبادي اليوناني أو جبنة قريش بجانب الوجبة.\n2. قدم البقوليات مع الكينوا أو عيش الحبوب الكاملة.\n3. زين الطبق بحبوب السمسم المحمصة أو الطحينة أو بيضة مسلوقة.",
    ),
    (
        "كيف أعرف أن الدجاج المشوي استوى تماما من الداخل بدون أن ينشف؟",
        "عند غرس شوكة في أسمك جزء يخرج العصير شفافا دون لون وردي، وتكون درجة الحرارة الداخلية 74 درجة مئوية؛ اتركه يرتاح 5 دقائق بعد الخروج من الفرن.",
    ),
    (
        "ليه الخضار المشوي في الفرن أحيانا بيطلع طري ومش مقرمش؟",
        "تكديس الخضار فوق بعضه في الصينية يحبس البخار ويسلقه بدلا من تحميره. وزع القطع في طبقة واحدة متباعدة على حرارة 210–220 درجة بعد تجفيفها.",
    ),
    (
        "إزاي أضيف الزبادي لتتبيلة أو صوص سخن من غير ما يقطع ويفصل؟",
        "اخفق الزبادي أولا بالشوكة، ثم هدئ النار وأضف ملعقة من الصوص الدافئ على الزبادي خارج النار لتدريج حرارته قبل إضافته للحلة.",
    ),
    (
        "ليه مهم نغسل الأرز المصري قبل السلق أو الطبيخ؟",
        "غسل الأرز يزيل النشا السطحي الزائد الذي يسبب التعجين، فيطلع الأرز مفلفلا وخفيفا دون أن يلتصق ببعضه.",
    ),
    (
        "ما فائدة تحميص التوابل مثل الكمون والكزبرة في قليل من الزيت قبل إضافة المكونات؟",
        "الزيوت العطرية في التوابل تذوب في الدهون، لذا تحميصها 20 إلى 30 ثانية في زيت دافئ يبرز النكهة بوضوح ويمنع الطعم النيئ.",
    ),
    (
        "إزاي أخلي صوص المكرونة يمسك في المكرونة وما ينفصلش في الطبق؟",
        "احتفظ بنصف كوب من ماء سلق المكرونة النشوي، وقلب المكرونة مع الصوص على نار هادئة دقيقة واحدة مع إضافة رشة من ماء السلق للربط.",
    ),
    (
        "ما هي 3 خطوات تحافظ على لون الملوخية الأخضر وطعمها المظبوط؟",
        "1. لا تترك الملوخية تغلي بشدة على النار.\n2. لا تغط الحلة وهي ساخنة بعد الطشة.\n3. أضف طشة التوم والكزبرة في السمنة الساخنة في آخر لحظة قبل التقديم.",
    ),
    (
        "إزاي أمنع التصاق السمك أو صدور الفراخ في الطاسة الاستانلس؟",
        "سخن الطاسة الجافة أولا حتى تسخن جيدا، ثم أضف الزيت واتركه يسخن قبل وضع البروتين، ولا تحركه إلا بعد أن يتحمر السطح ويفصل تلقائيا.",
    ),
    (
        "إزاي أحفظ البطاطس المقطعة أو التفاح من الاسمرار قبل الطهي؟",
        "انقع مكعبات البطاطس في ماء بارد حتى وقت الطهي، وقلب شرائح التفاح مع نقطتين من عصير الليمون لمنع الأكسدة.",
    ),
    (
        "ما الفرق بين البصل الأبيض والأحمر والأصفر في الاستخدام اليومي؟",
        "- **البصل الأصفر:** متوازن ومثالي للتسبيك والشوربة والطواجن.\n- **البصل الأحمر:** خفيف ومقرمش وممتاز للسلطات والمخلل.\n- **البصل الأبيض:** نكهته حادة وممتاز للتقلية المقرمشة.",
    ),
    (
        "أعطني 3 وجبات خفيفة صحية تتجهز في أقل من 5 دقائق.",
        "1. شرائح خيار مع حمص بالطحينة ورشة كمون.\n2. زبادي يوناني مع شرائح موز ورشة قرفة.\n3. بيض مسلوق مع رشة فلفل أسود وبابريكا.",
    ),
    (
        "ما المدة المناسبة لحفظ التوابل المطحونة والحبوب الكاملة في المطبخ؟",
        "التوابل الصحيحة مثل حبوب الكمون والفلفل الأسود تحتفظ بنكهتها 2 إلى 3 سنوات، بينما المطحونة يفضل استخدامها خلال 6 إلى 12 شهرا بعيدا عن البخار والحرارة.",
    ),
    (
        "إزاي أعمل أومليت هش ومرتفع ومش ناشف؟",
        "اخفق البيض بخفة فقط ليمتزج، وسوه على نار هادئة إلى متوسطة مع ملعقة زبدة أو زيت زيتون، واثنِ الأومليت والسطح ما زال طريا ولامعا.",
    ),
    (
        "ما هي 4 مكونات أساسية في دولاب المطبخ تنقذني لو التلاجة شبه فاضية؟",
        "1. مكرونة أو أرز كقاعدة سريعة.\n2. معجون طماطم أو طماطم معلبة للصلصة.\n3. بصل وتوم لإعطاء نكهة فورية.\n4. بيض أو عدس أو حمص كمصدر سريع للبروتين.",
    ),
    (
        "إزاي أضمن أمان لوح التقطيع والسكينة أثناء تجهيز الخضار؟",
        "ضع منديلا مبللا تحت لوح التقطيع حتى لا ينزلق، واثنِ أطراف أصابع اليد الممسكة بالخضار للداخل لحمايتها من النصل.",
    ),
    (
        "إزاي أطلع لحمة مسلوقة طرية وشوربة صافية من غير ريم؟",
        "ضع اللحمة في ماء مغلي وأزل الريم الذي يظهر في أول 5 دقائق قبل إضافة البصل وورق اللورا والحبهان، ثم هدئ النار واتركها تتسلق بهدوء.",
    ),
    (
        "ما أفضل طريقة لتجهيز خضار المحشي عشان الأرز يستوي مظبوط جواه؟",
        "تأكد أن الأرز غير مطهو ومصفى جيدا، واترك ربع الكوسة أو الباذنجان فارغا من الأعلى حتى يتمدد الأرز أثناء التسوية دون أن يخرج.",
    ),
    (
        "إزاي أعرف إن العجينة أو الكيكة استوت تماما في الفرن؟",
        "اغرس خلة خشبية في المنتصف بعد مرور معظم وقت الخبز؛ إذا خرجت نظيفة تماما دون عجين ملتصق فالكيكة جاهزة.",
    ),
    (
        "ما الفرق بين الخل الأبيض وخل التفاح في تتبيلات السلطة والمطبخ؟",
        "الخل الأبيض حموضته حادة وواضحة ومناسب للسلطات المصرية والمخلل وتنظيف الخضار، بينما خل التفاح طعمه ألطف وأغنى ومناسب للصوصات والدريسنج.",
    ),
    (
        "ليه يفضل تصفية البصل المبشور من مائه قبل خلطه مع الكفتة أو الحواوشي؟",
        "ماء البصل الزائد يمنع تماسك اللحم في الكفتة ويجعل عيش الحواوشي طريا؛ التصفية تحفظ الطعم وتضمن قواما متماسكا ومقرمشا.",
    ),
    (
        "أعطني معادلة بسيطة لتحضير طبق غداء متكامل وسريع في وعاء واحد.",
        "1. **النشويات:** أرز أو مكرونة أو بطاطس.\n2. **البروتين والخضار:** فراخ أو لحمة أو بقوليات مع خضار سوتيه أو مشوي.\n3. **النكهة:** صوص خفيف من الليمون والتوم وزيت الزيتون أو الزبادي.",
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
    for pair_idx, (prompt, answer) in enumerate(pairs):
        for prefix in prefixes:
            user_text = f"{prefix}{prompt}" if prefix else prompt
            pool.append(
                {
                    "task": "chat",
                    "chat_subtype": "replay",
                    "language": lang,
                    "is_off_topic": False,
                    "is_replay": True,
                    "topic_group": f"replay_{lang}_{pair_idx}",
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
        "Briefly: ",
        "Can you tell me: ",
        "Chef tip request: ",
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
    ]
    en_rows = _make_variants(EN_REPLAY_SAMPLES, "en", en_prefixes, rng, en_count)
    ar_rows = _make_variants(AR_REPLAY_SAMPLES, "ar", ar_prefixes, rng, ar_count)
    return en_rows + ar_rows
