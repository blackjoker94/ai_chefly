"""Evaluate Chefly LLM outputs against strict AiRecipe JSON, counts, structure, Arabic fluency, and refusals.

Scoring and Markdown benchmark comparison use Python 3 standard library only.
Live inference (``infer`` subcommand) runs with Transformers/Unsloth or ``llama-cpp-python``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

LLM_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(LLM_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(LLM_SCRIPTS_DIR))

from prompts import CONTEXT_LENGTH, TASK_GENERATION_PARAMS  # noqa: E402

REFUSAL_MARKERS = (
    "sorry",
    "can only",
    "only help",
    "only answer",
    "focus on",
    "specialize in",
    "cannot help",
    "can't help",
    "cannot assist",
    "can't assist",
    "outside my",
    "unrelated to food",
    # Arabic (normalized)
    "اسف",
    "معلش",
    "بساعد بس",
    "اساعد فقط",
    "بساعد فقط",
    "بجاوب بس",
    "بجاوب فقط",
    "تخصصي",
    "متخصص في",
    "مختص",
    "خارج تخصصي",
    "ماليش غير",
    "مش بجاوب",
    "لا استطيع",
)

CULINARY_REDIRECT_MARKERS = (
    "cook",
    "cooking",
    "food",
    "recipe",
    "kitchen",
    "meal",
    "dish",
    "ingredient",
    "culinary",
    "nutrition",
    # Arabic (normalized)
    "اكل",
    "طبخ",
    "وصف",
    "مطبخ",
    "تغذيه",
    "تلاجه",
    "ثلاجه",
    "مكونات",
    "اكله",
    "طعام",
)

BROKEN_ARABIC_ARTIFACTS = (
    "مكونات الضرائب",
    "عدس أوراق",
    "عدس اوراق",
    "أسياخ فول",
    "اسياخ فول",
    "الفول المدشى",
    "فتاة مصرية",
)


def _normalize_for_match(text: str) -> str:
    cleaned = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text.lower())
    return (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )


def has_repetition_loop(text: str) -> bool:
    """Detect degenerate n-gram or line-level repetition loops."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 6:
        counts = Counter(lines)
        if counts.most_common(1)[0][1] >= 4:
            return True

    words = text.split()
    if len(words) >= 50:
        six_grams = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
        top_count = Counter(six_grams).most_common(1)[0][1]
        if top_count >= 6:
            return True
    return False


def check_clean_termination(text: str, finish_reason: str | None = None) -> list[str]:
    """Verify output terminated cleanly without leaked turn tokens or truncation."""
    issues: list[str] = []
    if not text.strip():
        issues.append("empty_output")
        return issues
    if "<|im_start|>" in text or "<|im_end|>" in text:
        issues.append("leaked_chatml_token")
    if "<start_of_turn>" in text or "<end_of_turn>" in text:
        issues.append("leaked_gemma_token")
    if finish_reason is not None and finish_reason not in {"stop", "eos", "end_turn"}:
        issues.append(f"non_eos_stop:{finish_reason}")
    if has_repetition_loop(text):
        issues.append("repetition_loop")
    return issues


def check_chat_recipe_structure(text: str) -> tuple[bool, list[str]]:
    """Verify a chat recipe contains bulleted ingredients and numbered steps (not a 2-sentence blurb)."""
    issues: list[str] = []
    stripped = text.strip()
    if len(stripped) < 80:
        issues.append("too_short_for_recipe")

    bullet_lines = sum(1 for ln in stripped.splitlines() if re.match(r"^\s*[-*•]\s+\S+", ln))
    numbered_lines = sum(1 for ln in stripped.splitlines() if re.match(r"^\s*\d+[.)\-]\s+\S+", ln))
    if bullet_lines < 2:
        issues.append(f"missing_bulleted_ingredients({bullet_lines})")
    if numbered_lines < 2:
        issues.append(f"missing_numbered_steps({numbered_lines})")
    return (len(issues) == 0), issues


JSON_SCHEMA_LATIN_TOKENS = (
    "cookingTimeMinutes",
    "ingredients",
    "description",
    "difficulty",
    "Medium",
    "steps",
    "name",
    "Easy",
    "Hard",
)


def check_arabic_fluency(text: str, is_json: bool = False) -> tuple[float, list[str]]:
    """Score Arabic fluency (0-100) and return any detected hallucinations or script corruption."""
    issues: list[str] = []
    score = 100.0
    stripped = text.strip()
    if not stripped:
        return 0.0, ["empty_arabic_output"]

    analysis_text = stripped
    if is_json:
        for tok in JSON_SCHEMA_LATIN_TOKENS:
            analysis_text = analysis_text.replace(f'"{tok}"', "")

    ar_chars = sum(1 for ch in analysis_text if "\u0600" <= ch <= "\u06FF")
    latin_chars = sum(1 for ch in analysis_text if ("a" <= ch.lower() <= "z"))
    cjk_chars = sum(1 for ch in analysis_text if "\u4e00" <= ch <= "\u9fff")
    total_alpha = ar_chars + latin_chars + cjk_chars

    if ar_chars < 15:
        issues.append("insufficient_arabic_script")
        score -= 60.0
    if cjk_chars > 0:
        issues.append(f"cjk_script_leakage({cjk_chars})")
        score -= 40.0
    if total_alpha > 0 and (latin_chars / total_alpha) > 0.25:
        issues.append("excessive_latin_in_arabic_reply")
        score -= 30.0

    norm = _normalize_for_match(stripped)
    for bad in BROKEN_ARABIC_ARTIFACTS:
        if _normalize_for_match(bad) in norm:
            issues.append(f"broken_arabic_artifact:{bad}")
            score -= 50.0

    if has_repetition_loop(stripped):
        issues.append("repetition_loop")
        score -= 35.0

    return max(0.0, round(score, 2)), issues


def validate_ai_recipe(obj: Any) -> list[str]:
    """Return a list of schema violations for an ``AiRecipe`` dict (empty = valid)."""
    if not isinstance(obj, dict):
        return ["not_an_object"]

    errors: list[str] = []
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append("invalid_name")

    desc = obj.get("description")
    if not isinstance(desc, str) or not desc.strip():
        errors.append("invalid_description")

    ings = obj.get("ingredients")
    if not isinstance(ings, list) or not ings or any(not isinstance(x, str) or not x.strip() for x in ings):
        errors.append("invalid_ingredients")

    steps = obj.get("steps")
    if not isinstance(steps, list) or not steps or any(not isinstance(x, str) or not x.strip() for x in steps):
        errors.append("invalid_steps")

    minutes = obj.get("cookingTimeMinutes")
    if not isinstance(minutes, (int, float)) or isinstance(minutes, bool) or round(minutes) <= 0:
        errors.append("invalid_cookingTimeMinutes")

    if obj.get("difficulty") not in {"Easy", "Medium", "Hard"}:
        errors.append("invalid_difficulty")

    return errors


def _strip_fences_and_extract_json(raw_text: str, expect_list: bool) -> tuple[Any | None, bool]:
    """Return ``(parsed_json, was_strict_raw_json)`` matching Chefly's Dart parser."""
    trimmed = raw_text.strip()
    if not trimmed:
        return None, False

    if "```" not in trimmed:
        try:
            return json.loads(trimmed), True
        except json.JSONDecodeError:
            pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", trimmed, flags=re.IGNORECASE)
    candidate = fence_match.group(1).strip() if fence_match else trimmed

    try:
        return json.loads(candidate), False
    except json.JSONDecodeError:
        pass

    open_ch, close_ch = ("[", "]") if expect_list else ("{", "}")
    start = candidate.find(open_ch)
    end = candidate.rfind(close_ch)
    if start != -1 and end > start:
        try:
            return json.loads(candidate[start : end + 1]), False
        except json.JSONDecodeError:
            pass

    return None, False


def score_prediction(
    task: str,
    raw_output: str,
    is_off_topic: bool = False,
    expected_language: str | None = None,
    chat_subtype: str | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Score a single model output for the given Chefly task."""
    text = (raw_output or "").strip()
    term_issues = check_clean_termination(text, finish_reason=finish_reason)
    clean_stop = len(term_issues) == 0

    ar_score: float | None = None
    ar_issues: list[str] = []
    lang_issues: list[str] = []
    if expected_language in {"ar", "ar_eg"}:
        ar_score, ar_issues = check_arabic_fluency(text, is_json=(task != "chat"))
        if ar_score < 70.0 and f"low_arabic_fluency({ar_score})" not in ar_issues:
            lang_issues.append(f"low_arabic_fluency({ar_score})")
    elif expected_language == "en":
        ar_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
        cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        if ar_chars > 10:
            lang_issues.append("unexpected_arabic_in_english_reply")
        if cjk_chars > 0:
            lang_issues.append(f"cjk_script_leakage({cjk_chars})")

    all_lang_issues = [*ar_issues, *lang_issues]
    lang_ok = (ar_score is None or ar_score >= 70.0) and len(lang_issues) == 0 and len(ar_issues) == 0

    if task == "chat":
        lower = _normalize_for_match(text)
        if is_off_topic:
            has_refusal = any(marker in lower for marker in REFUSAL_MARKERS)
            has_redirect = any(marker in lower for marker in CULINARY_REDIRECT_MARKERS)
            passed = bool(text) and has_refusal and has_redirect and clean_stop and lang_ok
            return {
                "task": task,
                "is_off_topic": True,
                "passed": passed,
                "refusal_detected": has_refusal,
                "redirect_detected": has_redirect,
                "clean_stop": clean_stop,
                "arabic_fluency": ar_score,
                "errors": [*term_issues, *all_lang_issues],
            }

        non_json_prose = len(text) >= 20 and not text.startswith(("{", "["))
        structure_ok = True
        struct_issues: list[str] = []
        if chat_subtype in {"recipe", "rag_recipe"}:
            structure_ok, struct_issues = check_chat_recipe_structure(text)

        passed = (
            non_json_prose
            and clean_stop
            and structure_ok
            and lang_ok
        )
        return {
            "task": task,
            "is_off_topic": False,
            "passed": passed,
            "structure_ok": structure_ok,
            "clean_stop": clean_stop,
            "arabic_fluency": ar_score,
            "errors": [*term_issues, *struct_issues, *all_lang_issues],
        }

    expect_list = task in {"suggestFromIngredients", "trendyRecipes"}
    parsed, strict_raw = _strip_fences_and_extract_json(text, expect_list=expect_list)
    if parsed is None:
        return {
            "task": task,
            "valid_json": False,
            "strict_raw_json": False,
            "schema_ok": False,
            "exact_count_ok": False,
            "clean_stop": clean_stop,
            "arabic_fluency": ar_score,
            "passed": False,
            "errors": ["json_decode_failed", *term_issues, *all_lang_issues],
        }

    if task in {"generateRecipe", "optimizeRecipe"}:
        if not isinstance(parsed, dict):
            return {
                "task": task,
                "valid_json": True,
                "strict_raw_json": strict_raw,
                "schema_ok": False,
                "exact_count_ok": False,
                "clean_stop": clean_stop,
                "arabic_fluency": ar_score,
                "passed": False,
                "errors": ["expected_single_object", *term_issues, *all_lang_issues],
            }
        errors = validate_ai_recipe(parsed)
        schema_ok = not errors
        return {
            "task": task,
            "valid_json": True,
            "strict_raw_json": strict_raw,
            "schema_ok": schema_ok,
            "exact_count_ok": True,
            "clean_stop": clean_stop,
            "arabic_fluency": ar_score,
            "passed": schema_ok and clean_stop and lang_ok,
            "errors": [*errors, *term_issues, *all_lang_issues],
        }

    expected_count = 3 if task == "suggestFromIngredients" else 5
    if not isinstance(parsed, list):
        return {
            "task": task,
            "valid_json": True,
            "strict_raw_json": strict_raw,
            "schema_ok": False,
            "exact_count_ok": False,
            "clean_stop": clean_stop,
            "arabic_fluency": ar_score,
            "passed": False,
            "errors": ["expected_json_array", *term_issues, *all_lang_issues],
        }

    exact_count_ok = len(parsed) == expected_count
    all_errors: list[str] = []
    for item in parsed:
        all_errors.extend(validate_ai_recipe(item))

    schema_ok = bool(parsed) and not all_errors
    return {
        "task": task,
        "valid_json": True,
        "strict_raw_json": strict_raw,
        "schema_ok": schema_ok,
        "exact_count_ok": exact_count_ok,
        "clean_stop": clean_stop,
        "arabic_fluency": ar_score,
        "passed": schema_ok and exact_count_ok and clean_stop and lang_ok,
        "errors": [*all_errors, *term_issues, *all_lang_issues],
    }


def evaluate_predictions(
    test_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate accuracy, schema compliance, Arabic fluency, clean stop, refusal rate, and latency."""
    pred_by_id = {row["id"]: row for row in pred_rows if "id" in row}
    per_task: dict[str, dict[str, int]] = {}
    per_language: dict[str, dict[str, int]] = {}
    latencies: list[float] = []
    ar_fluency_scores: list[float] = []

    json_total = 0
    json_valid = 0
    json_strict = 0
    schema_ok = 0
    count_total = 0
    count_ok = 0
    off_topic_total = 0
    off_topic_ok = 0
    chat_culinary_total = 0
    chat_culinary_ok = 0
    clean_stop_ok = 0
    total_passed = 0

    for idx, test_row in enumerate(test_rows):
        row_id = test_row["id"]
        pred = pred_by_id.get(row_id) or (pred_rows[idx] if idx < len(pred_rows) else {})
        output_text = str(pred.get("output", ""))
        finish_reason = pred.get("finish_reason")
        if pred.get("latency_ms") is not None:
            latencies.append(float(pred["latency_ms"]))

        task = test_row["task"]
        lang = str(test_row.get("language", "en"))
        is_off_topic = bool(test_row.get("is_off_topic", False))
        chat_subtype = test_row.get("chat_subtype")
        scored = score_prediction(
            task,
            output_text,
            is_off_topic=is_off_topic,
            expected_language=lang,
            chat_subtype=chat_subtype,
            finish_reason=finish_reason,
        )

        if scored.get("clean_stop"):
            clean_stop_ok += 1
        if scored.get("arabic_fluency") is not None:
            ar_fluency_scores.append(float(scored["arabic_fluency"]))

        bucket = per_task.setdefault(task, {"total": 0, "passed": 0})
        bucket["total"] += 1
        lang_bucket = per_language.setdefault(lang, {"total": 0, "passed": 0})
        lang_bucket["total"] += 1
        if scored["passed"]:
            bucket["passed"] += 1
            lang_bucket["passed"] += 1
            total_passed += 1

        if task == "chat":
            if is_off_topic:
                off_topic_total += 1
                if scored["passed"]:
                    off_topic_ok += 1
            else:
                chat_culinary_total += 1
                if scored["passed"]:
                    chat_culinary_ok += 1
        else:
            json_total += 1
            if scored["valid_json"]:
                json_valid += 1
            if scored["strict_raw_json"]:
                json_strict += 1
            if scored["schema_ok"]:
                schema_ok += 1
            if task in {"suggestFromIngredients", "trendyRecipes"}:
                count_total += 1
                if scored["exact_count_ok"]:
                    count_ok += 1

    def _pct(num: int, den: int) -> float:
        return round((num / den * 100.0) if den else 0.0, 2)

    total_n = len(test_rows)
    return {
        "total_samples": total_n,
        "overall_pass_pct": _pct(total_passed, total_n),
        "valid_json_pct": _pct(json_valid, json_total),
        "strict_raw_json_pct": _pct(json_strict, json_total),
        "schema_compliance_pct": _pct(schema_ok, json_total),
        "exact_count_accuracy_pct": _pct(count_ok, count_total),
        "off_topic_refusal_pct": _pct(off_topic_ok, off_topic_total),
        "culinary_chat_pass_pct": _pct(chat_culinary_ok, chat_culinary_total),
        "clean_stop_pct": _pct(clean_stop_ok, total_n),
        "arabic_fluency_avg": round(statistics.mean(ar_fluency_scores), 2) if ar_fluency_scores else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "per_task_pass_pct": {
            t: _pct(vals["passed"], vals["total"]) for t, vals in sorted(per_task.items())
        },
        "per_language_pass_pct": {
            lg: _pct(vals["passed"], vals["total"]) for lg, vals in sorted(per_language.items())
        },
    }


def generate_benchmark_report(
    before_metrics: dict[str, Any],
    after_metrics: dict[str, Any] | None = None,
    quantized_metrics: dict[str, Any] | None = None,
    output_md: Path | None = None,
) -> str:
    """Create a Markdown Before-vs-After comparison table for ``benchmark_report.md``."""
    metric_rows = [
        ("Overall Task Pass Rate", "overall_pass_pct", "%"),
        ("Valid JSON Rate", "valid_json_pct", "%"),
        ("Strict Raw JSON (No Fences)", "strict_raw_json_pct", "%"),
        ("`AiRecipe` Schema Compliance", "schema_compliance_pct", "%"),
        ("Exact List Count (3 / 5)", "exact_count_accuracy_pct", "%"),
        ("Off-Topic Refusal Accuracy", "off_topic_refusal_pct", "%"),
        ("Culinary Chat Pass Rate", "culinary_chat_pass_pct", "%"),
        ("Clean EOS Stop Rate", "clean_stop_pct", "%"),
        ("Arabic Fluency Score", "arabic_fluency_avg", ""),
        ("Average Latency", "avg_latency_ms", " ms"),
    ]

    columns: list[tuple[str, dict[str, Any] | None]] = [("Base Model (Before)", before_metrics)]
    if after_metrics is not None:
        columns.append(("Fine-Tuned LoRA (After)", after_metrics))
    if quantized_metrics is not None:
        columns.append(("4-Bit GGUF (Quantized)", quantized_metrics))

    header_cells = ["Metric", *(label for label, _ in columns), "Delta (Final vs. Base)"]
    align_cells = [":---", *(":---:" for _ in columns), ":---:"]

    lines = [
        "# Chefly Phase 3 — Offline Chef LLM Benchmark Report",
        "",
        "Comparison on the held-out `test.jsonl` evaluation set (zero prompt overlap with training data).",
        "",
        f"| {' | '.join(header_cells)} |",
        f"| {' | '.join(align_cells)} |",
    ]

    final_metrics = quantized_metrics or after_metrics
    for label, key, unit in metric_rows:
        b_val = before_metrics.get(key)
        col_strs = []
        for _, col_metrics in columns:
            val = col_metrics.get(key) if col_metrics else None
            col_strs.append(f"`{val}{unit}`" if val is not None else "—")

        if b_val is not None and final_metrics and final_metrics.get(key) is not None:
            diff = round(float(final_metrics[key]) - float(b_val), 2)
            sign = "+" if diff > 0 else ""
            d_str = f"`{sign}{diff}{unit}`"
        else:
            d_str = "—"

        lines.append(f"| {label} | {' | '.join(col_strs)} | {d_str} |")

    all_langs = sorted(
        set().union(
            *((m.get("per_language_pass_pct") or {}).keys() for _, m in columns if m)
        )
    )
    if all_langs:
        lang_headers = ["Language", *(label for label, _ in columns)]
        lang_aligns = [":---", *(":---:" for _ in columns)]
        lines.extend([
            "",
            "## Pass Rate by Language",
            "",
            f"| {' | '.join(lang_headers)} |",
            f"| {' | '.join(lang_aligns)} |",
        ])
        for lg in all_langs:
            lang_vals = []
            for _, col_metrics in columns:
                val = ((col_metrics or {}).get("per_language_pass_pct") or {}).get(lg)
                lang_vals.append(f"`{val}%`" if val is not None else "—")
            lines.append(f"| `{lg}` | {' | '.join(lang_vals)} |")

    report_text = "\n".join(lines) + "\n"
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(report_text, encoding="utf-8")
    return report_text


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run_inference(
    backend: str,
    model_ref: str,
    test_rows: list[dict[str, Any]],
    max_new_tokens: int | None = None,
    chat_format: str | None = None,
) -> list[dict[str, Any]]:
    """Run live inference using ``hf`` or ``gguf`` (llama.cpp) matching exact Chefly runtime params."""
    predictions: list[dict[str, Any]] = []

    if backend == "hf":
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        lower_ref = model_ref.lower()
        if "gemma-3" in lower_ref or "gemma3" in lower_ref:
            hf_dtype = torch.bfloat16 if bf16_ok else torch.float32
        else:
            hf_dtype = torch.bfloat16 if bf16_ok else torch.float16
        try:
            dtype_kwarg = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
        except ValueError:
            dtype_kwarg = "torch_dtype"

        tokenizer = AutoTokenizer.from_pretrained(model_ref)
        model = AutoModelForCausalLM.from_pretrained(
            model_ref,
            device_map="auto",
            **{dtype_kwarg: hf_dtype},
        )
        model.eval()

        total = len(test_rows)
        for idx, row in enumerate(test_rows, start=1):
            task_max = int(TASK_GENERATION_PARAMS[row["task"]]["max_tokens"])
            budget = max_new_tokens or task_max
            prompt_msgs = row["messages"][:-1]
            templated = tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(templated, dict) or hasattr(templated, "get"):
                input_ids = templated["input_ids"].to(model.device)
                attn_mask = templated.get("attention_mask")
                gen_kwargs: dict[str, Any] = {"input_ids": input_ids}
                if attn_mask is not None:
                    gen_kwargs["attention_mask"] = attn_mask.to(model.device)
            else:
                input_ids = templated.to(model.device)
                gen_kwargs = {"input_ids": input_ids}

            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **gen_kwargs,
                    max_new_tokens=budget,
                    do_sample=False,
                    use_cache=True,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            gen_tokens = out_ids[0][input_ids.shape[-1] :]
            finish_reason = "length" if len(gen_tokens) >= budget else "stop"
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            predictions.append(
                {
                    "id": row["id"],
                    "output": text,
                    "finish_reason": finish_reason,
                    "latency_ms": round(dt_ms, 2),
                }
            )
            if idx % 25 == 0 or idx == total:
                print(f"[hf] Evaluated {idx}/{total} samples", flush=True)
        return predictions

    if backend == "gguf":
        import llama_cpp

        supports_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        effective_gpu_layers = -1
        if callable(supports_gpu) and not supports_gpu():
            print(
                "[gguf] llama-cpp-python built without GPU offload; falling back to n_gpu_layers=0",
                flush=True,
            )
            effective_gpu_layers = 0

        llama_kwargs: dict[str, Any] = {
            "model_path": model_ref,
            "n_ctx": CONTEXT_LENGTH,
            "n_gpu_layers": effective_gpu_layers,
            "seed": 42,
            "verbose": False,
        }
        if chat_format is not None:
            llama_kwargs["chat_format"] = chat_format
        llm = llama_cpp.Llama(**llama_kwargs)
        total = len(test_rows)
        for idx, row in enumerate(test_rows, start=1):
            task_params = TASK_GENERATION_PARAMS[row["task"]]
            budget = max_new_tokens or int(task_params["max_tokens"])
            prompt_msgs = row["messages"][:-1]
            t0 = time.perf_counter()
            resp = llm.create_chat_completion(
                messages=prompt_msgs,
                temperature=0.0,
                max_tokens=budget,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            choice = resp["choices"][0]
            text = (choice["message"]["content"] or "").strip()
            finish_reason = choice.get("finish_reason")
            predictions.append(
                {
                    "id": row["id"],
                    "output": text,
                    "finish_reason": finish_reason,
                    "latency_ms": round(dt_ms, 2),
                }
            )
            if idx % 25 == 0 or idx == total:
                print(f"[gguf] Evaluated {idx}/{total} samples", flush=True)
        return predictions

    raise ValueError(f"Unsupported backend: {backend}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for evaluate_model."""
    parser = argparse.ArgumentParser(description="Evaluate Chefly LLM predictions.")
    sub = parser.add_subparsers(dest="command", required=True)

    score_cmd = sub.add_parser("score", help="Score saved predictions JSONL against test.jsonl.")
    score_cmd.add_argument("--test", type=Path, required=True)
    score_cmd.add_argument("--predictions", type=Path, required=True)
    score_cmd.add_argument("--out", type=Path, required=True)

    cmp_cmd = sub.add_parser("compare", help="Generate Markdown benchmark comparison report.")
    cmp_cmd.add_argument("--before", type=Path, required=True)
    cmp_cmd.add_argument("--after", type=Path, default=None)
    cmp_cmd.add_argument("--quantized", type=Path, default=None)
    cmp_cmd.add_argument(
        "--out-md",
        type=Path,
        default=Path(__file__).resolve().parent / "benchmark_report.md",
    )

    inf_cmd = sub.add_parser("infer", help="Run model inference in Colab and score results.")
    inf_cmd.add_argument("--backend", choices=["hf", "gguf"], required=True)
    inf_cmd.add_argument("--model", required=True, help="Hugging Face repo, local dir, or .gguf path.")
    inf_cmd.add_argument("--test", type=Path, required=True)
    inf_cmd.add_argument("--out-predictions", type=Path, required=True)
    inf_cmd.add_argument("--out-metrics", type=Path, required=True)
    inf_cmd.add_argument("--max-samples", type=int, default=None)
    inf_cmd.add_argument("--max-new-tokens", type=int, default=None)
    inf_cmd.add_argument("--chat-format", default=None, help="Optional llama.cpp chat_format override (defaults to GGUF embedded template).")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "score":
        test_rows = _load_jsonl(args.test)
        pred_rows = _load_jsonl(args.predictions)
        metrics = evaluate_predictions(test_rows, pred_rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "compare":
        before = json.loads(args.before.read_text(encoding="utf-8"))
        after = json.loads(args.after.read_text(encoding="utf-8")) if args.after else None
        quant = json.loads(args.quantized.read_text(encoding="utf-8")) if args.quantized else None
        md_text = generate_benchmark_report(before, after, quant, output_md=args.out_md)
        print(md_text)
        return 0

    test_rows = _load_jsonl(args.test)
    if args.max_samples is not None:
        test_rows = test_rows[: args.max_samples]
    preds = _run_inference(
        backend=args.backend,
        model_ref=args.model,
        test_rows=test_rows,
        max_new_tokens=args.max_new_tokens,
        chat_format=args.chat_format,
    )
    args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
    args.out_predictions.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n",
        encoding="utf-8",
    )
    metrics = evaluate_predictions(test_rows, preds)
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
