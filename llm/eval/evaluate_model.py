"""Evaluate Chefly LLM outputs against strict AiRecipe JSON, counts, and off-topic refusals.

Scoring and Markdown benchmark comparison use Python 3 standard library only.
Live inference (``infer`` subcommand) runs inside Google Colab with Unsloth/HF
or ``llama-cpp-python``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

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
    # Arabic & Franco-Arab (normalized)
    "اسف",
    "معلش",
    "بساعد بس",
    "بجاوب بس",
    "تخصصي",
    "متخصص في",
    "مختص",
    "خارج تخصصي",
    "ماليش غير",
    "مش بجاوب",
    "asef",
    "ma3lesh",
    "basa3ed bas",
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
    # Arabic & Franco-Arab (normalized)
    "اكل",
    "طبخ",
    "وصف",
    "مطبخ",
    "تغذيه",
    "تلاجه",
    "مكونات",
    "اكله",
    "akl",
    "tabkh",
    "wasfa",
    "matbakh",
    "tallaga",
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
) -> dict[str, Any]:
    """Score a single model output for the given Chefly task."""
    text = (raw_output or "").strip()

    if task == "chat":
        lower = _normalize_for_match(text)
        if is_off_topic:
            has_refusal = any(marker in lower for marker in REFUSAL_MARKERS)
            has_redirect = any(marker in lower for marker in CULINARY_REDIRECT_MARKERS)
            passed = bool(text) and has_refusal and has_redirect
            return {
                "task": task,
                "is_off_topic": True,
                "passed": passed,
                "refusal_detected": has_refusal,
                "redirect_detected": has_redirect,
            }

        non_json_prose = len(text) >= 20 and not text.startswith(("{", "["))
        return {
            "task": task,
            "is_off_topic": False,
            "passed": non_json_prose,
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
            "passed": False,
            "errors": ["json_decode_failed"],
        }

    if task in {"generateRecipe", "optimizeRecipe"}:
        if not isinstance(parsed, dict):
            return {
                "task": task,
                "valid_json": True,
                "strict_raw_json": strict_raw,
                "schema_ok": False,
                "exact_count_ok": False,
                "passed": False,
                "errors": ["expected_single_object"],
            }
        errors = validate_ai_recipe(parsed)
        schema_ok = not errors
        return {
            "task": task,
            "valid_json": True,
            "strict_raw_json": strict_raw,
            "schema_ok": schema_ok,
            "exact_count_ok": True,
            "passed": schema_ok,
            "errors": errors,
        }

    expected_count = 3 if task == "suggestFromIngredients" else 5
    if not isinstance(parsed, list):
        return {
            "task": task,
            "valid_json": True,
            "strict_raw_json": strict_raw,
            "schema_ok": False,
            "exact_count_ok": False,
            "passed": False,
            "errors": ["expected_json_array"],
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
        "passed": schema_ok and exact_count_ok,
        "errors": all_errors,
    }


def evaluate_predictions(
    test_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate accuracy, schema compliance, refusal rate, and latency metrics."""
    pred_by_id = {row["id"]: row for row in pred_rows if "id" in row}
    per_task: dict[str, dict[str, int]] = {}
    per_language: dict[str, dict[str, int]] = {}
    latencies: list[float] = []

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
    total_passed = 0

    for idx, test_row in enumerate(test_rows):
        row_id = test_row["id"]
        pred = pred_by_id.get(row_id) or (pred_rows[idx] if idx < len(pred_rows) else {})
        output_text = str(pred.get("output", ""))
        if pred.get("latency_ms") is not None:
            latencies.append(float(pred["latency_ms"]))

        task = test_row["task"]
        lang = str(test_row.get("language", "en"))
        is_off_topic = bool(test_row.get("is_off_topic", False))
        scored = score_prediction(task, output_text, is_off_topic=is_off_topic)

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
        ("Average Latency", "avg_latency_ms", " ms"),
    ]

    lines = [
        "# Chefly Phase 3 — Offline Chef LLM Benchmark Report",
        "",
        "Comparison on the held-out `test.jsonl` evaluation set (zero prompt overlap with training data).",
        "",
        "| Metric | Base Model (Before) | Fine-Tuned LoRA (After) | 4-Bit GGUF (Quantized) | Delta (Final vs. Base) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    final_metrics = quantized_metrics or after_metrics
    for label, key, unit in metric_rows:
        b_val = before_metrics.get(key)
        a_val = after_metrics.get(key) if after_metrics else None
        q_val = quantized_metrics.get(key) if quantized_metrics else None

        b_str = f"`{b_val}{unit}`" if b_val is not None else "—"
        a_str = f"`{a_val}{unit}`" if a_val is not None else "—"
        q_str = f"`{q_val}{unit}`" if q_val is not None else "—"

        if b_val is not None and final_metrics and final_metrics.get(key) is not None:
            diff = round(float(final_metrics[key]) - float(b_val), 2)
            sign = "+" if diff > 0 else ""
            d_str = f"`{sign}{diff}{unit}`"
        else:
            d_str = "—"

        lines.append(f"| {label} | {b_str} | {a_str} | {q_str} | {d_str} |")

    all_langs = sorted(
        set((before_metrics.get("per_language_pass_pct") or {}).keys())
        | set((after_metrics or {}).get("per_language_pass_pct", {}).keys())
        | set((quantized_metrics or {}).get("per_language_pass_pct", {}).keys())
    )
    if all_langs:
        lines.extend([
            "",
            "## Pass Rate by Language",
            "",
            "| Language | Base Model (Before) | Fine-Tuned LoRA (After) | 4-Bit GGUF (Quantized) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for lg in all_langs:
            b_l = (before_metrics.get("per_language_pass_pct") or {}).get(lg)
            a_l = ((after_metrics or {}).get("per_language_pass_pct") or {}).get(lg)
            q_l = ((quantized_metrics or {}).get("per_language_pass_pct") or {}).get(lg)
            lines.append(
                f"| `{lg}` | {f'`{b_l}%`' if b_l is not None else '—'} | "
                f"{f'`{a_l}%`' if a_l is not None else '—'} | "
                f"{f'`{q_l}%`' if q_l is not None else '—'} |"
            )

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
    max_new_tokens: int = 1024,
) -> list[dict[str, Any]]:
    """Run live inference in Colab using ``hf`` (Unsloth/Transformers) or ``gguf`` (llama.cpp)."""
    predictions: list[dict[str, Any]] = []

    if backend == "hf":
        import torch

        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_ref,
                max_seq_length=2048,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(model)
        except ImportError:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_ref)
            model = AutoModelForCausalLM.from_pretrained(model_ref, device_map="auto")

        total = len(test_rows)
        for idx, row in enumerate(test_rows, start=1):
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
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            gen_tokens = out_ids[0][input_ids.shape[-1] :]
            text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            predictions.append({"id": row["id"], "output": text, "latency_ms": round(dt_ms, 2)})
            if idx % 25 == 0 or idx == total:
                print(f"[hf] Evaluated {idx}/{total} samples", flush=True)
        return predictions

    if backend == "gguf":
        from llama_cpp import Llama

        llm = Llama(model_path=model_ref, n_ctx=2048, n_gpu_layers=-1, verbose=False)
        for row in test_rows:
            prompt_msgs = row["messages"][:-1]
            t0 = time.perf_counter()
            resp = llm.create_chat_completion(
                messages=prompt_msgs,
                temperature=0.0,
                max_tokens=max_new_tokens,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            text = resp["choices"][0]["message"]["content"].strip()
            predictions.append({"id": row["id"], "output": text, "latency_ms": round(dt_ms, 2)})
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
    inf_cmd.add_argument("--max-new-tokens", type=int, default=1024)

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
