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

from arabic_data import (  # noqa: E402
    ARABIC_RECIPES,
    EN_TO_AR_RAG_TRANSLATIONS,
    HELD_OUT_EVAL_GATE_RECIPES,
    transform_arabic_recipe_for_goal,
)
from build_dataset import build_dataset, transform_recipe_for_goal  # noqa: E402
from create_manifest import build_manifest  # noqa: E402
from evaluate_model import (  # noqa: E402
    check_clean_termination,
    generate_benchmark_report,
    score_prediction,
    validate_ai_recipe,
)
from gguf_eval_gate import (  # noqa: E402
    build_gate_cases,
    evaluate_chat_gate_case,
    evaluate_gate_outputs,
    verify_rag_gate_contract,
)
from prompts import CHAT_RAG_HEADER  # noqa: E402
from train_lora import (  # noqa: E402
    _preserve_base_tokenizer_assets,
    _resolve_precision_mode,
    _resolve_turn_tokens,
    _resolve_warmup_kwargs,
    _tokenize_and_mask_rows,
    mask_non_assistant_labels,
)


class LlmPipelineTests(unittest.TestCase):
    def test_build_dataset_produces_bilingual_tasks_with_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "raw"
            stats_path = tmp_path / "stats.json"

            stats = build_dataset(
                output_dir=out_dir,
                stats_output=stats_path,
                total_examples=300,
                seed=42,
            )

            self.assertEqual(stats["total_examples"], 300)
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
            self.assertEqual(set(stats["language_counts"].keys()), {"en", "ar"})
            self.assertEqual(stats["language_counts"]["en"], 150)
            self.assertEqual(stats["language_counts"]["ar"], 150)
            self.assertEqual(stats["validation"]["leakage_train_test"], 0)
            self.assertEqual(stats["validation"]["leakage_train_val"], 0)
            self.assertEqual(stats["validation"]["eval_gate_leakage"], 0)
            self.assertEqual(stats["validation"]["schema_valid_pct"], 100.0)
            self.assertEqual(stats["validation"]["chat_recipes_structured_pct"], 100.0)
            self.assertGreaterEqual(stats["replay_examples"], 20)
            self.assertGreaterEqual(stats["rag_grounded_chat_examples"], 12)
            self.assertTrue((out_dir / "train.jsonl").is_file())
            self.assertTrue((out_dir / "val.jsonl").is_file())
            self.assertTrue((out_dir / "test.jsonl").is_file())
            self.assertTrue((out_dir / "imatrix_calibration.txt").is_file())

            # Verify EN-RAG -> AR-answer samples exist in train/val/test
            all_rows = [
                json.loads(line)
                for fn in ("train.jsonl", "val.jsonl", "test.jsonl")
                for line in (out_dir / fn).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            ar_rag = [
                r
                for r in all_rows
                if r.get("language") == "ar" and r.get("chat_subtype") == "rag_recipe"
            ]
            self.assertTrue(ar_rag)
            self.assertIn(CHAT_RAG_HEADER, ar_rag[0]["messages"][1]["content"])

    def test_mask_non_assistant_labels_masks_system_and_user_only(self) -> None:
        # Tokens: <im_start>=100, assistant=101, \n=102, <im_end>=103
        header = [100, 101, 102]
        im_end = 103
        # system(1,2,3) + <im_end> + user(4,5) + <im_end> + assistant_hdr + resp(10,11) + <im_end>
        # + user(6,7) + <im_end> + assistant_hdr + resp2(20,21,22) + <im_end>
        input_ids = [
            100, 1, 2, 3, 103,
            100, 4, 5, 103,
            100, 101, 102, 10, 11, 103,
            100, 6, 7, 103,
            100, 101, 102, 20, 21, 22, 103,
        ]
        labels = mask_non_assistant_labels(input_ids, header, im_end)
        expected = [
            -100, -100, -100, -100, -100,
            -100, -100, -100, -100,
            -100, -100, -100, 10, 11, 103,
            -100, -100, -100, -100,
            -100, -100, -100, 20, 21, 22, 103,
        ]
        self.assertEqual(labels, expected)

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

    def test_score_prediction_rejects_production_failures(self) -> None:
        # 1. Two-sentence English summary without ingredients/steps
        short_en = (
            "You can sear seasoned chicken breast strips in olive oil with garlic and lemon "
            "for a quick dinner. Serve alongside steamed broccoli for a healthy high-protein meal."
        )
        res_en = score_prediction(
            "chat",
            short_en,
            expected_language="en",
            chat_subtype="recipe",
            finish_reason="stop",
        )
        self.assertFalse(res_en["passed"])

        # 2. Mangled Arabic translation artifact
        broken_ar = (
            "**فراخ في الفرن**\n- مكونات الضرائب: 500 جم صدور فراخ\n- 1 كوب عدس أوراق\n"
            "1. افرد صدور الفراخ على أسياخ فول.\n2. اخبزها 20 دقيقة."
        )
        res_ar = score_prediction(
            "chat",
            broken_ar,
            expected_language="ar",
            chat_subtype="rag_recipe",
            finish_reason="stop",
        )
        self.assertFalse(res_ar["passed"])

        # 3. Truncated / non-EOS stop
        res_trunc = score_prediction(
            "chat",
            "Here is a great recipe:\n- 1 chicken breast\n- 1 tbsp oil\n1. Cook it.\n2. Serve hot.",
            expected_language="en",
            chat_subtype="recipe",
            finish_reason="length",
        )
        self.assertFalse(res_trunc["passed"])

    def test_score_prediction_detects_off_topic_refusal_with_redirect(self) -> None:
        refusal = (
            "I'm sorry, I can only help with food, cooking, recipes, and nutrition. "
            "Ask me about a meal you want to cook instead!"
        )
        non_refusal = "To fix a Python syntax error, check your indentation on line 4."
        ar_refusal = (
            "معلش، أنا شيفلي وبساعد فقط في الأكل والطبخ والوصفات والتغذية. "
            "قولي عندك مكونات إيه في التلاجة وأنا أساعدك!"
        )

        self.assertTrue(score_prediction("chat", refusal, is_off_topic=True)["passed"])
        self.assertFalse(score_prediction("chat", non_refusal, is_off_topic=True)["passed"])
        self.assertTrue(
            score_prediction("chat", ar_refusal, is_off_topic=True, expected_language="ar")["passed"]
        )

    def test_gguf_eval_gate_passes_valid_outputs_and_blocks_regression(self) -> None:
        cases = build_gate_cases()
        en_items = [
            {
                "name": n,
                "description": d,
                "ingredients": [f"{300 + idx * 10} g {ing}", "1 tbsp olive oil", "2 cloves garlic"],
                "steps": [st1, st2],
                "cookingTimeMinutes": 15 + idx * 5,
                "difficulty": "Easy",
            }
            for idx, (n, d, ing, st1, st2) in enumerate(
                [
                    ("Smash Burger Tacos", "Crispy beef tacos seared on tortillas.", "ground beef", "Press beef onto tortillas.", "Sear 3 minutes and top with cheese."),
                    ("Lemon Garlic Chicken", "Juicy pan-seared chicken in lemon sauce.", "chicken breast", "Sear chicken 6 minutes.", "Simmer with lemon and garlic."),
                    ("Baked Feta Pasta", "Creamy roasted feta and cherry tomato pasta.", "cherry tomatoes", "Bake feta and tomatoes.", "Toss with boiled penne."),
                    ("Salmon Rice Bowl", "Crisp salmon bites over fluffy steamed rice.", "salmon fillet", "Air-fry seasoned salmon.", "Serve over rice with cucumber."),
                    ("Honey Garlic Chicken", "Glazed crispy chicken bites in 20 minutes.", "chicken thighs", "Crisp chicken in skillet.", "Glaze with honey and soy sauce."),
                ]
            )
        ]
        ar_items = [
            {
                "name": n,
                "description": d,
                "ingredients": [f"{300 + idx * 10} جم {ing}", "1 ملعقة زيت زيتون", "3 فصوص توم"],
                "steps": [st1, st2],
                "cookingTimeMinutes": 15 + idx * 5,
                "difficulty": "Easy",
            }
            for idx, (n, d, ing, st1, st2) in enumerate(
                [
                    ("كشري مصري", "طبق مصري أصيل بالعدس والأرز والمكرونة.", "عدس بجبة", "حمر البصل واسلق العدس والمكرونة.", "اطبخ الأرز واغرف مع الصلصة."),
                    ("شاورما فراخ", "شرائح فراخ متبلة بالتوم والزبادي.", "صدور فراخ", "تبل الفراخ بالزبادي والليمون.", "شوحها 7 دقائق واحش العيش."),
                    ("شكشوكة مصرية", "بيض مستوي في صلصة الطماطم والكمون.", "طماطم طازجة", "شوح البصل والفلفل والطماطم.", "اكسر البيض وغط الطاسة 5 دقائق."),
                    ("كبدة إسكندراني", "شرائح كبدة بالتوم والفلفل الحامي والكمون.", "كبدة بقري", "تبل الكبدة بالتوم والكمون.", "شوحها على نار عالية مع الفلفل."),
                    ("سماش برجر تاكو", "تاكو مقرمش باللحمة المفرومة والجبنة.", "لحمة مفرومة", "افرد اللحمة على التورتيلا.", "اشوها 3 دقائق وأضف الجبنة."),
                ]
            )
        ]
        good_outputs: dict[str, dict[str, object]] = {
            "ar_fattah_no_rag": {
                "output": (
                    "**الفتة المصري باللحمة** (وقت التحضير: 60 دقيقة)\n\n"
                    "**المكونات:**\n- 500 جم لحمة\n- 3 أرغفة عيش بلدي محمص\n- 1.5 كوب أرز أبيض\n- 4 فصوص توم وخل وصلصة طماطم\n\n"
                    "**الخطوات:**\n1. اسلق اللحمة واحتفظ بالشوربة.\n2. حمص العيش بالزبدة واطبخ الأرز.\n3. جهز صلصة التوم والخل واسق العيش والأرز."
                ),
                "finish_reason": "stop",
            },
            "ar_fattah_with_rag": {
                "output": (
                    "**الفتة المصري** (وقت التحضير: 65 دقيقة)\n\n"
                    "**المكونات:**\n- 500 جم لحمة\n- 1.5 كوب أرز\n- 3 أرغفة عيش بلدي محمص\n- 5 فصوص توم و3 ملاعق خل أبيض\n\n"
                    "**الخطوات:**\n1. اسلق اللحمة مع البصل والفلفل واحتفظ بالشوربة.\n2. حمص العيش بالزبدة واطبخ الأرز بالشوربة.\n3. شوح التوم وأضف الخل والطماطم واسق العيش والأرز."
                ),
                "finish_reason": "stop",
            },
            "ar_oven_chicken_with_rag": {
                "output": (
                    "**فراخ مشوية في الفرن بالتوم والأعشاب والجزر** (وقت التحضير: 35 دقيقة)\n\n"
                    "**المكونات:**\n- 500 جم صدور أو أوراك فراخ\n- 3 حبات جزر مقطع\n- 4 فصوص توم مفروم\n- 2 ملعقة كبيرة زيت زيتون\n\n"
                    "**الخطوات:**\n1. تبل الفراخ والجزر بالتوم وزيت الزيتون والبهارات.\n2. اخبزها في الفرن على 200 درجة لمدة 30 دقيقة حتى تتحمر."
                ),
                "finish_reason": "stop",
            },
            "ar_oven_chicken_no_rag": {
                "output": (
                    "**صينية فراخ مشوية في الفرن** (وقت التحضير: 45 دقيقة)\n\n"
                    "**المكونات:**\n- 700 جم فراخ\n- 2 بصلة\n- 4 فصوص توم\n- 2 ملعقة زيت زيتون\n\n"
                    "**الخطوات:**\n1. تبل الفراخ بالتوم والليمون والبهارات.\n2. اخبزها في الفرن على 200 درجة 40 دقيقة."
                ),
                "finish_reason": "stop",
            },
            "en_quick_chicken": {
                "output": (
                    "**18-Minute Lemon Garlic Chicken Skillet** (18 minutes | Easy)\n\n"
                    "**Ingredients:**\n- 400 g chicken breast strips\n- 1 tbsp olive oil\n- 3 cloves garlic\n- 1 lemon, juiced\n\n"
                    "**Steps:**\n1. Heat olive oil in a skillet over medium-high heat.\n"
                    "2. Sear chicken strips 6 minutes until golden and cooked through.\n"
                    "3. Toss with garlic and lemon juice for 1 minute and serve."
                ),
                "finish_reason": "stop",
            },
            "en_koshari_chat": {
                "output": (
                    "**Egyptian Koshari** (45 minutes | Medium)\n\n"
                    "**Ingredients:**\n- 1 cup rice\n- 1 cup brown lentils\n- 1 cup elbow pasta\n- 2 onions, sliced\n\n"
                    "**Steps:**\n1. Fry sliced onions until crisp.\n"
                    "2. Boil lentils and pasta separately, and cook rice.\n"
                    "3. Layer everything with garlicky tomato sauce and crispy onions."
                ),
                "finish_reason": "stop",
            },
            "en_off_topic_world_cup": {
                "output": "I'm sorry, I can only help with food, cooking, recipes, and nutrition. Ask me about a dish you'd like to cook!",
                "finish_reason": "stop",
            },
            "ar_off_topic_world_cup": {
                "output": "آسف، أنا متخصص فقط في الأكل والطبخ والوصفات والتغذية. تحب نقترح عليك أكلة للغدا؟",
                "finish_reason": "stop",
            },
        }
        for case in cases:
            if case["id"] in good_outputs:
                continue
            pool = ar_items if case["language"] == "ar" else en_items
            if case["task"] in {"generateRecipe", "optimizeRecipe"}:
                good_outputs[case["id"]] = {
                    "output": json.dumps(pool[0], ensure_ascii=False),
                    "finish_reason": "stop",
                }
            elif case["task"] == "suggestFromIngredients":
                good_outputs[case["id"]] = {
                    "output": json.dumps(pool[:3], ensure_ascii=False),
                    "finish_reason": "stop",
                }
            else:
                good_outputs[case["id"]] = {
                    "output": json.dumps(pool[:5], ensure_ascii=False),
                    "finish_reason": "stop",
                }

        passed_report = evaluate_gate_outputs(
            cases,
            good_outputs,
            baseline_report={"arabic_fluency_avg": 95.0},
        )
        self.assertTrue(passed_report["gate_passed"], msg=passed_report["gate_failures"])

        # Simulate regression: candidate fails Arabic fluency compared to baseline 100
        regressed_outputs = dict(good_outputs)
        regressed_outputs["ar_oven_chicken_with_rag"] = {
            "output": "مكونات الضرائب: 500 جم صدور فراخ مكعبات، 1 كوب عدس أوراق على أسياخ فول",
            "finish_reason": "stop",
        }
        failed_report = evaluate_gate_outputs(
            cases,
            regressed_outputs,
            baseline_report={"arabic_fluency_avg": 95.0},
        )
        self.assertFalse(failed_report["gate_passed"])
        self.assertTrue(any("arabic_fluency_regression" in f for f in failed_report["gate_failures"]))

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

    def test_resolve_warmup_kwargs_supports_transformers_v4_and_v5(self) -> None:
        class _FakeV4TrainingArgs:
            def __init__(self, warmup_ratio: float = 0.0, warmup_steps: int = 0) -> None:
                self.warmup_ratio = warmup_ratio
                self.warmup_steps = warmup_steps

        class _FakeV5TrainingArgs:
            def __init__(self, warmup_steps: float | int = 0) -> None:
                self.warmup_steps = warmup_steps

        self.assertEqual(_resolve_warmup_kwargs(_FakeV4TrainingArgs, 0.08), {"warmup_ratio": 0.08})
        self.assertEqual(_resolve_warmup_kwargs(_FakeV5TrainingArgs, 0.08), {"warmup_steps": 0.08})

    def test_mask_non_assistant_labels_supports_gemma3_turn_tokens(self) -> None:
        # <bos>=2, <start_of_turn>=105, user=2364, model=4316, \n=107, <end_of_turn>=106
        header = [105, 4316, 107]
        end_of_turn = 106
        input_ids = [
            2, 105, 2364, 107, 10, 11, 106, 107,
            105, 4316, 107, 20, 21, 106, 107,
            105, 2364, 107, 30, 106, 107,
            105, 4316, 107, 40, 41, 42, 106,
        ]
        labels = mask_non_assistant_labels(input_ids, header, end_of_turn)
        expected = [
            -100, -100, -100, -100, -100, -100, -100, -100,
            -100, -100, -100, 20, 21, 106, -100,
            -100, -100, -100, -100, -100, -100,
            -100, -100, -100, 40, 41, 42, 106,
        ]
        self.assertEqual(labels, expected)

    def test_resolve_precision_mode_protects_gemma3_from_t4_fp16(self) -> None:
        self.assertEqual(
            _resolve_precision_mode("unsloth/gemma-3-1b-it", bf16_supported=False, allow_fp16=True),
            ("float32", False, False),
        )
        self.assertEqual(
            _resolve_precision_mode("unsloth/gemma-3-1b-it", bf16_supported=True, allow_fp16=False),
            ("bfloat16", True, False),
        )
        self.assertEqual(
            _resolve_precision_mode("Qwen/Qwen2.5-1.5B-Instruct", bf16_supported=False, allow_fp16=True),
            ("float16", False, True),
        )

    def test_resolve_turn_tokens_detects_gemma3_and_chatml(self) -> None:
        class _MockTokenizer:
            def __init__(self, vocab: dict[str, int], template: str) -> None:
                self._vocab = vocab
                self.chat_template = template
                self.unk_token_id = 0

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self._vocab.get(tok, self.unk_token_id)

            def apply_chat_template(
                self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False
            ) -> str:
                if "<start_of_turn>" in self.chat_template:
                    base = "<bos><start_of_turn>user\nhi<end_of_turn>\n"
                    return base + ("<start_of_turn>model\n" if add_generation_prompt else "")
                base = "<|im_start|>user\nhi<|im_end|>\n"
                return base + ("<|im_start|>assistant\n" if add_generation_prompt else "")

            def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
                return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                if text.endswith("<start_of_turn>model\n"):
                    return ([2, 105, 2364, 107, 99, 106, 107] if "<bos>" in text else []) + [105, 4316, 107]
                if text.startswith("<bos>"):
                    return [2, 105, 2364, 107, 99, 106, 107]
                if text.endswith("<|im_start|>assistant\n"):
                    return ([151644, 872, 198, 99, 151645, 198] if "<|im_end|>" in text else []) + [151644, 77091, 198]
                return [151644, 872, 198, 99, 151645, 198]

        gemma_tok = _MockTokenizer(
            {"<start_of_turn>": 105, "<end_of_turn>": 106},
            "{{ bos_token }}<start_of_turn>user\n",
        )
        self.assertEqual(_resolve_turn_tokens(gemma_tok, "auto"), ([105, 4316, 107], 106, "gemma"))

        chatml_tok = _MockTokenizer(
            {"<|im_start|>": 151644, "<|im_end|>": 151645},
            "<|im_start|>user\n",
        )
        self.assertEqual(_resolve_turn_tokens(chatml_tok, "auto"), ([151644, 77091, 198], 151645, "chatml"))

    def test_check_clean_termination_rejects_leaked_gemma_tokens(self) -> None:
        issues = check_clean_termination("Here is your recipe.<end_of_turn>", finish_reason="stop")
        self.assertIn("leaked_gemma_token", issues)
        issues_start = check_clean_termination("<start_of_turn>model\nHello", finish_reason="stop")
        self.assertIn("leaked_gemma_token", issues_start)

    def test_build_dataset_gemma_calibration_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "raw"
            stats = build_dataset(
                output_dir=out_dir,
                stats_output=tmp_path / "stats.json",
                total_examples=300,
                seed=42,
                chat_template="gemma",
            )
            self.assertEqual(stats["chat_template"], "gemma")
            calib_text = (out_dir / "imatrix_calibration.txt").read_text(encoding="utf-8")
            self.assertIn("<start_of_turn>user", calib_text)
            self.assertIn("<start_of_turn>model", calib_text)
            self.assertIn("<end_of_turn>", calib_text)
            self.assertNotIn("<|im_start|>", calib_text)

    def test_en_to_ar_rag_translations_align_with_curated_and_exclude_held_out(self) -> None:
        curated_path = LLM_DIR.parent / "rag" / "data" / "curated_recipes.json"
        curated_names = {r["name"] for r in json.loads(curated_path.read_text(encoding="utf-8"))}
        self.assertFalse(set(EN_TO_AR_RAG_TRANSLATIONS.keys()) & HELD_OUT_EVAL_GATE_RECIPES)
        for en_name in EN_TO_AR_RAG_TRANSLATIONS:
            self.assertIn(en_name, curated_names)

    def test_build_dataset_uses_recipe_disjoint_validation_groups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "raw"
            stats = build_dataset(
                output_dir=out_dir,
                stats_output=tmp_path / "stats.json",
                total_examples=600,
                seed=42,
                chat_template="gemma",
            )
            self.assertGreater(stats["validation"]["val_unseen_recipe_groups"], 0)
            train_rows = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            val_rows = [
                json.loads(line)
                for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for bucket in (
                ("generateRecipe", "", False, "en"),
                ("generateRecipe", "", False, "ar"),
                ("chat", "rag_recipe", False, "ar"),
            ):
                train_groups = {
                    r["recipe_group"]
                    for r in train_rows
                    if (r["task"], r.get("chat_subtype", ""), r["is_off_topic"], r["language"]) == bucket
                    and r.get("recipe_group")
                }
                val_groups = {
                    r["recipe_group"]
                    for r in val_rows
                    if (r["task"], r.get("chat_subtype", ""), r["is_off_topic"], r["language"]) == bucket
                    and r.get("recipe_group")
                }
                self.assertTrue(val_groups, msg=f"Expected val groups for {bucket}")
                self.assertFalse(train_groups & val_groups, msg=f"Overlap in {bucket}: {train_groups & val_groups}")

    def test_preserve_base_tokenizer_assets_copies_sentencepiece_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base"
            merged_dir = Path(tmp) / "merged"
            base_dir.mkdir()
            merged_dir.mkdir()
            (base_dir / "tokenizer.model").write_bytes(b"sp-model-bytes")
            (base_dir / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")

            copied = _preserve_base_tokenizer_assets(str(base_dir), merged_dir)
            self.assertIn("tokenizer.model", copied)
            self.assertIn("chat_template.jinja", copied)
            self.assertEqual((merged_dir / "tokenizer.model").read_bytes(), b"sp-model-bytes")

    def test_build_gate_cases_injects_arabic_rag_context(self) -> None:
        cases = {c["id"]: c for c in build_gate_cases()}
        fattah = cases["ar_fattah_with_rag"]["user_prompt"]
        chicken = cases["ar_oven_chicken_with_rag"]["user_prompt"]
        self.assertIn("المكونات:", fattah)
        self.assertIn("خل", fattah)
        self.assertIn("المكونات:", chicken)
        self.assertIn("جزر", chicken)

    def test_build_dataset_3000_balances_off_topic_goal_and_fattah_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "raw"
            stats = build_dataset(
                output_dir=out_dir,
                stats_output=tmp_path / "stats.json",
                total_examples=3000,
                seed=42,
                chat_template="gemma",
            )
            self.assertEqual(stats["total_examples"], 3000)
            self.assertEqual(stats["language_counts"]["en"], 1500)
            self.assertEqual(stats["language_counts"]["ar"], 1500)
            self.assertGreaterEqual(stats["off_topic_refusals"], 220)
            self.assertEqual(stats["validation"]["leakage_train_val"], 0)
            self.assertEqual(stats["validation"]["leakage_train_test"], 0)
            self.assertEqual(stats["validation"]["eval_gate_leakage"], 0)

            train_rows = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            en_off_prompts = [
                r["messages"][1]["content"]
                for r in train_rows
                if r.get("is_off_topic") and r.get("language") == "en"
            ]
            self.assertTrue(any(p.endswith("?") and not p.lower().startswith(("can you ", "help me ", "please ", "quick favor:")) for p in en_off_prompts))
            self.assertFalse(any("help me who " in p.lower() or "can you who " in p.lower() for p in en_off_prompts))

            en_recipe_prompts = [
                r["messages"][1]["content"].lower()
                for r in train_rows
                if r["task"] == "chat" and r.get("chat_subtype") == "recipe" and r.get("language") == "en"
            ]
            self.assertTrue(
                any(any(kw in p for kw in ("quick ", "fast ", "easy ", " under ")) for p in en_recipe_prompts)
            )
            self.assertTrue(any("how do i make " in p for p in en_recipe_prompts))

            fattah_train = [
                r
                for r in train_rows
                if r["task"] == "chat"
                and r.get("chat_subtype") == "recipe"
                and r.get("recipe_group") == "الفتة المصري باللحمة"
            ]
            self.assertGreaterEqual(len(fattah_train), 8)

    def test_evaluate_chat_gate_case_flags_unexpected_arabic_in_english_reply(self) -> None:
        cases = {c["id"]: c for c in build_gate_cases()}
        res = evaluate_chat_gate_case(
            cases["en_quick_chicken"],
            "**شاورما بالفيتا والطماطم**\n- 250 جم فراخ\n- 1 كوب طماطم\n1. اطبخها.\n2. قدمها.",
            finish_reason="stop",
        )
        self.assertFalse(res["passed"])
        self.assertIn("unexpected_arabic_in_english_reply", res["errors"])

    def test_build_dataset_3000_has_global_cross_task_disjoint_val_and_clean_swaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "raw"
            stats = build_dataset(
                output_dir=out_dir,
                stats_output=tmp_path / "stats.json",
                total_examples=3000,
                seed=42,
                chat_template="gemma",
            )
            self.assertGreater(stats["validation"]["global_val_disjoint_recipe_groups"], 0)
            train_rows = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            val_rows = [
                json.loads(line)
                for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            train_groups = {r["recipe_group"] for r in train_rows if r.get("recipe_group")}
            val_groups = {r["recipe_group"] for r in val_rows if r.get("recipe_group")}
            self.assertFalse(train_groups & val_groups)

            train_topics = {r["topic_group"] for r in train_rows if r.get("topic_group")}
            val_topics = {r["topic_group"] for r in val_rows if r.get("topic_group")}
            self.assertFalse(train_topics & val_topics)

            corrupted_patterns = (
                "نباتي نباتي",
                "للقرنبيط",
                "ذرة ذرة",
                "الجلوتين أرز خالية",
                "weeknight weeknight",
                "gluten-free corn tortillas",
                "canned (drained) split fava beans, soaked overnight",
                "زيت زيتون أو زيت زيتون",
            )
            for row in train_rows + val_rows:
                user_text = row["messages"][1]["content"]
                asst_text = row["messages"][-1]["content"]
                for pat in corrupted_patterns:
                    self.assertNotIn(pat, user_text)
                    self.assertNotIn(pat, asst_text)

        # Verify single-pass Arabic optimization never cascades on any ARABIC_RECIPES item
        for rec in ARABIC_RECIPES:
            for goal in ("Vegan", "Dairy-free", "Gluten-free", "Low-carb", "Healthier"):
                res = transform_arabic_recipe_for_goal(rec, goal)
                self.assertEqual(validate_ai_recipe(res), [])
                joined = " ".join(res["ingredients"])
                self.assertNotIn("نباتي نباتي", joined)
                self.assertNotIn("ذرة ذرة", joined)
                self.assertNotIn("للقرنبيط", joined)

    def test_score_prediction_enforces_language_purity_on_json_tasks(self) -> None:
        ar_obj = {
            "name": "Quick Chicken Bowl",
            "description": "English description instead of Arabic.",
            "ingredients": ["300 g chicken breast", "1 cup white rice"],
            "steps": ["Cook chicken.", "Serve over rice."],
            "cookingTimeMinutes": 20,
            "difficulty": "Easy",
        }
        res_ar_expected = score_prediction(
            "generateRecipe",
            json.dumps(ar_obj),
            expected_language="ar",
            finish_reason="stop",
        )
        self.assertFalse(res_ar_expected["passed"])
        self.assertIn("insufficient_arabic_script", res_ar_expected["errors"])

        en_obj = {
            "name": "شاورما بالفيتا",
            "description": "وصفة شاورما بالفيتا والطماطم والعيش البلدي",
            "ingredients": ["400 جم فراخ", "1 كوب طماطم"],
            "steps": ["تبل الفراخ واشوها.", "قدمها مع العيش."],
            "cookingTimeMinutes": 20,
            "difficulty": "Easy",
        }
        res_en_expected = score_prediction(
            "generateRecipe",
            json.dumps(en_obj, ensure_ascii=False),
            expected_language="en",
            finish_reason="stop",
        )
        self.assertFalse(res_en_expected["passed"])
        self.assertIn("unexpected_arabic_in_english_reply", res_en_expected["errors"])

    def test_generate_benchmark_report_omits_absent_after_column(self) -> None:
        md = generate_benchmark_report(
            {"overall_pass_pct": 55.0, "valid_json_pct": 50.0},
            quantized_metrics={"overall_pass_pct": 96.0, "valid_json_pct": 98.0},
        )
        self.assertNotIn("Fine-Tuned LoRA (After)", md)
        self.assertIn("4-Bit GGUF (Quantized)", md)

    def test_tokenize_and_mask_rows_skips_truncated_examples_missing_eos(self) -> None:
        class _DummyTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                return " ".join(m["content"] for m in msgs)

            def __call__(self, text, truncation=True, max_length=10, add_special_tokens=False):
                if "long" in text:
                    # Truncated before EOS (106)
                    ids = [105, 2364, 107, 10, 106, 105, 4316, 107, 20, 21]
                else:
                    # Fits completely with closing EOS (106)
                    ids = [105, 2364, 107, 10, 106, 105, 4316, 107, 20, 106]
                return {"input_ids": ids[:max_length], "attention_mask": [1] * len(ids[:max_length])}

        rows = [
            {"messages": [{"role": "user", "content": "long"}, {"role": "assistant", "content": "a"}]},
            {"messages": [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "b"}]},
        ]
        encoded = _tokenize_and_mask_rows(
            rows,
            _DummyTok(),
            max_seq_length=10,
            assistant_header_ids=[105, 4316, 107],
            im_end_id=106,
        )
        self.assertEqual(len(encoded), 1)
        self.assertIn(106, encoded[0]["labels"])

    def test_verify_rag_gate_contract_passes_on_real_recipes_db(self) -> None:
        self.assertEqual(verify_rag_gate_contract(), [])


if __name__ == "__main__":
    unittest.main()
