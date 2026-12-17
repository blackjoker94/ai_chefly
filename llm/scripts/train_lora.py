"""Conservative LoRA fine-tuning script for Chefly with assistant-only loss masking.

Key safeguards against catastrophic forgetting and broken stopping:
- Conservative LoRA rank (r=16, alpha=32, dropout=0.05), cosine schedule with warmup
- Safe Gemma 3 T4 precision handling (FP32 training on GPUs without BF16, eager attention, BF16 merge)
- Early stopping on validation loss (`load_best_model_at_end=True`)
- Assistant-only loss masking: system & user prompt tokens are masked to -100,
  while assistant response tokens AND closing turn EOS tokens (`<end_of_turn>` or `<|im_end|>`) are trained
- Preserves base model tokenizer & native chat template unmodified
- Merges best LoRA adapter into BF16/FP16 Hugging Face weights for imatrix GGUF export
"""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "llm" / "configs" / "train_config.json"
DEFAULT_TRAIN = REPO_ROOT / "llm" / "data" / "raw" / "train.jsonl"
DEFAULT_VAL = REPO_ROOT / "llm" / "data" / "raw" / "val.jsonl"


def mask_non_assistant_labels(
    input_ids: list[int],
    assistant_header_ids: list[int],
    im_end_id: int,
) -> list[int]:
    """Return labels of equal length to ``input_ids`` masking non-assistant tokens to ``-100``.

    Only tokens strictly following ``assistant_header_ids`` (e.g. ``<|im_start|>assistant\\n``)
    up to and including the matching ``im_end_id`` (``<|im_end|>``) are unmasked.
    Supports both single-turn and multi-turn ChatML conversations.
    """
    n = len(input_ids)
    header_len = len(assistant_header_ids)
    if header_len == 0:
        raise ValueError("assistant_header_ids must be non-empty.")

    labels = [-100] * n
    i = 0
    while i <= n - header_len:
        if input_ids[i : i + header_len] == assistant_header_ids:
            j = i + header_len
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


def _resolve_warmup_kwargs(training_args_cls: Any, warmup_ratio: float) -> dict[str, float]:
    """Return ``warmup_ratio`` on Transformers v4 or ``warmup_steps`` (float ratio) on v5+."""
    params = inspect.signature(training_args_cls.__init__).parameters
    if "warmup_ratio" in params:
        return {"warmup_ratio": warmup_ratio}
    return {"warmup_steps": warmup_ratio}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _is_gemma3_model(model_name: str) -> bool:
    lower = model_name.lower()
    return "gemma-3" in lower or "gemma3" in lower


def _resolve_precision_mode(
    base_model: str,
    bf16_supported: bool,
    allow_fp16: bool = True,
) -> tuple[str, bool, bool]:
    """Return ``(dtype_name, use_bf16, use_fp16)`` avoiding Gemma 3 FP16 overflow on T4."""
    effective_allow_fp16 = allow_fp16 and not _is_gemma3_model(base_model)
    if bf16_supported:
        return ("bfloat16", True, False)
    if effective_allow_fp16:
        return ("float16", False, True)
    return ("float32", False, False)


def _resolve_turn_tokens(tokenizer: Any, required_eos: str = "auto") -> tuple[list[int], int, str]:
    """Detect Gemma 3 or ChatML turn boundary tokens without mutating the tokenizer."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    tpl_str = str(getattr(tokenizer, "chat_template", "") or "")

    def _valid_token_id(token: str) -> int | None:
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is None or tid == unk_id:
            return None
        return int(tid)

    if required_eos and required_eos != "auto":
        eos_id = _valid_token_id(required_eos)
        if eos_id is None:
            raise ValueError(f"Required EOS token {required_eos!r} missing from tokenizer vocab.")
        template_name = "gemma" if required_eos == "<end_of_turn>" else "chatml"
    else:
        gemma_eos_id = _valid_token_id("<end_of_turn>")
        gemma_start_id = _valid_token_id("<start_of_turn>")
        chatml_eos_id = _valid_token_id("<|im_end|>")
        if gemma_eos_id is not None and (gemma_start_id is not None or "<start_of_turn>" in tpl_str):
            eos_id = gemma_eos_id
            template_name = "gemma"
        elif chatml_eos_id is not None:
            eos_id = chatml_eos_id
            template_name = "chatml"
        else:
            raise ValueError(
                "Could not detect turn EOS token (<end_of_turn> or <|im_end|>) in tokenizer vocab."
            )

    header_ids: list[int] = []
    if hasattr(tokenizer, "apply_chat_template") and callable(tokenizer):
        try:
            probe = [{"role": "user", "content": "hi"}]
            no_gen_text = tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=False
            )
            with_gen_text = tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True
            )
            ids_no_gen = list(tokenizer(no_gen_text, add_special_tokens=False)["input_ids"])
            ids_with_gen = list(tokenizer(with_gen_text, add_special_tokens=False)["input_ids"])
            if len(ids_with_gen) > len(ids_no_gen) and ids_with_gen[: len(ids_no_gen)] == ids_no_gen:
                header_ids = ids_with_gen[len(ids_no_gen) :]
        except Exception:
            header_ids = []

    if not header_ids:
        header_str = "<start_of_turn>model\n" if template_name == "gemma" else "<|im_start|>assistant\n"
        header_ids = list(tokenizer.encode(header_str, add_special_tokens=False))

    if not header_ids:
        raise ValueError(f"Could not resolve assistant turn header tokens for {template_name!r}.")
    return list(header_ids), int(eos_id), template_name


_TOKENIZER_ASSET_FILES = (
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)


def _preserve_base_tokenizer_assets(base_model: str, target_dir: Path) -> list[str]:
    """Preserve SentencePiece ``tokenizer.model`` & companion files omitted by transformers v5 save_pretrained."""
    if (target_dir / "tokenizer.model").is_file():
        return []

    target_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    local_base = Path(base_model)
    if local_base.is_dir():
        if not (local_base / "tokenizer.model").is_file():
            return []
        for fname in _TOKENIZER_ASSET_FILES:
            src = local_base / fname
            if src.is_file():
                shutil.copy2(src, target_dir / fname)
                copied.append(fname)
        return copied

    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return []

    try:
        sp_path = hf_hub_download(repo_id=base_model, filename="tokenizer.model")
    except Exception:
        return []

    shutil.copy2(sp_path, target_dir / "tokenizer.model")
    copied.append("tokenizer.model")
    for fname in _TOKENIZER_ASSET_FILES[1:]:
        try:
            src = hf_hub_download(repo_id=base_model, filename=fname)
            shutil.copy2(src, target_dir / fname)
            copied.append(fname)
        except Exception:
            continue
    return copied


def _tokenize_and_mask_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
    assistant_header_ids: list[int],
    im_end_id: int,
) -> list[dict[str, Any]]:
    encoded_rows: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        text = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=False,
        )
        input_ids = list(enc["input_ids"])
        attention_mask = list(enc["attention_mask"])
        labels = mask_non_assistant_labels(input_ids, assistant_header_ids, im_end_id)
        if all(lbl == -100 for lbl in labels) or im_end_id not in labels:
            skipped += 1
            continue
        encoded_rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )
    if skipped:
        print(f"[warn] Skipped {skipped} examples with no unmasked assistant tokens.", flush=True)
    if not encoded_rows:
        raise RuntimeError(
            "All examples were skipped during assistant-only masking; check chat template turn tokens."
        )
    return encoded_rows


def train_and_merge(
    config_path: Path,
    train_path: Path,
    val_path: Path,
    output_dir: Path,
    base_model_override: str | None = None,
    load_in_4bit_override: bool | None = None,
    learning_rate_override: float | None = None,
    epochs_override: int | None = None,
    lora_rank_override: int | None = None,
    skip_merge: bool = False,
) -> dict[str, Any]:
    """Run conservative LoRA training with assistant-only masking and FP16 merge."""
    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    base_model = base_model_override or cfg["base_model"]
    max_seq_length = int(cfg["max_seq_length"])
    load_in_4bit = bool(cfg["load_in_4bit"]) if load_in_4bit_override is None else load_in_4bit_override
    lora_cfg = dict(cfg["lora"])
    if lora_rank_override is not None:
        lora_cfg["r"] = lora_rank_override
        lora_cfg["lora_alpha"] = lora_rank_override * 2
    train_cfg = dict(cfg["training"])
    if learning_rate_override is not None:
        train_cfg["learning_rate"] = learning_rate_override
    if epochs_override is not None:
        train_cfg["num_train_epochs"] = epochs_override

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    allow_fp16 = bool(cfg.get("allow_fp16", True))
    train_dtype_name, use_bf16, use_fp16 = _resolve_precision_mode(
        base_model, bf16_supported=bf16_ok, allow_fp16=allow_fp16
    )
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    compute_dtype = dtype_map[train_dtype_name]

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    required_eos = cfg.get("loss_masking", {}).get("required_eos_token", "auto")
    assistant_header_ids, turn_eos_id, template_name = _resolve_turn_tokens(
        tokenizer, required_eos=required_eos
    )
    print(
        f"[setup] base_model={base_model} | template={template_name} | train_dtype={train_dtype_name} "
        f"| header_ids={assistant_header_ids} | eos_id={turn_eos_id}",
        flush=True,
    )

    train_raw = _load_jsonl(train_path)
    val_raw = _load_jsonl(val_path)
    train_records = _tokenize_and_mask_rows(
        train_raw, tokenizer, max_seq_length, assistant_header_ids, turn_eos_id
    )
    val_records = _tokenize_and_mask_rows(
        val_raw, tokenizer, max_seq_length, assistant_header_ids, turn_eos_id
    )

    # Sanity check: display token masking ratio on first sample
    s0 = train_records[0]
    unmasked = sum(1 for x in s0["labels"] if x != -100)
    print(
        f"[mask-check] Sample 0: total_tokens={len(s0['input_ids'])}, "
        f"trained_assistant_tokens={unmasked} ({unmasked / len(s0['input_ids']):.1%})",
        flush=True,
    )

    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)

    try:
        dtype_kwarg = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
    except ValueError:
        dtype_kwarg = "torch_dtype"

    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        dtype_kwarg: compute_dtype,
    }
    if _is_gemma3_model(base_model):
        model_kwargs["attn_implementation"] = "eager"
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    if load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    else:
        model.enable_input_require_grads()
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=str(lora_cfg["bias"]),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    pad_id = int(tokenizer.pad_token_id)

    def data_collator(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [pad_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for stale in ckpt_dir.glob("checkpoint-*"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
    extra_train_kwargs: dict[str, Any] = {}
    if "group_by_length" in inspect.signature(TrainingArguments.__init__).parameters:
        extra_train_kwargs["group_by_length"] = True

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        learning_rate=float(train_cfg["learning_rate"]),
        lr_scheduler_type=str(train_cfg["lr_scheduler_type"]),
        **_resolve_warmup_kwargs(TrainingArguments, float(train_cfg["warmup_ratio"])),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(train_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        weight_decay=float(train_cfg["weight_decay"]),
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        logging_steps=int(train_cfg["logging_steps"]),
        eval_strategy=str(train_cfg["eval_strategy"]),
        eval_steps=int(train_cfg["eval_steps"]),
        save_strategy=str(train_cfg["save_strategy"]),
        save_steps=int(train_cfg["save_steps"]),
        save_total_limit=int(train_cfg["save_total_limit"]),
        load_best_model_at_end=bool(train_cfg["load_best_model_at_end"]),
        metric_for_best_model=str(train_cfg["metric_for_best_model"]),
        greater_is_better=bool(train_cfg["greater_is_better"]),
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        seed=int(train_cfg["seed"]),
        report_to="none",
        **extra_train_kwargs,
    )

    patience = int(train_cfg.get("early_stopping_patience", 2))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    lora_dir = output_dir / "chefly_lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved best LoRA adapter -> {lora_dir}", flush=True)

    default_merge_dtype = "bfloat16" if _is_gemma3_model(base_model) or not allow_fp16 else "float16"
    merge_dtype_name = str(cfg.get("merge_dtype", default_merge_dtype)).lower()
    if merge_dtype_name not in dtype_map:
        raise ValueError(f"Unsupported merge_dtype: {merge_dtype_name!r}")
    merge_dtype = dtype_map[merge_dtype_name]

    merged_dir = output_dir / "chefly_merged"
    if not skip_merge:
        from peft import PeftModel

        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Merge onto clean BF16/FP16 base weights (never NF4) to avoid dequantization drift
        base_full = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="cpu",
            **{dtype_kwarg: merge_dtype},
        )
        peft_loaded = PeftModel.from_pretrained(base_full, str(lora_dir))
        merged = peft_loaded.merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        preserved = _preserve_base_tokenizer_assets(base_model, merged_dir)
        if preserved:
            print(f"Preserved base tokenizer assets -> {preserved}", flush=True)
        print(f"Saved merged {merge_dtype_name} model -> {merged_dir}", flush=True)

    summary = {
        "base_model": base_model,
        "chat_template": template_name,
        "train_dtype": train_dtype_name,
        "merge_dtype": merge_dtype_name,
        "load_in_4bit": load_in_4bit,
        "lora": lora_cfg,
        "learning_rate": train_cfg["learning_rate"],
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "train_loss": getattr(train_result, "training_loss", None),
        "best_eval_loss": eval_metrics.get("eval_loss"),
        "lora_dir": str(lora_dir),
        "merged_dir": str(merged_dir) if not skip_merge else None,
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conservative LoRA fine-tuning for Chefly with assistant-only loss masking."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--load-in-4bit", action="store_true", default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--skip-merge", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = train_and_merge(
        config_path=args.config,
        train_path=args.train,
        val_path=args.val,
        output_dir=args.output_dir,
        base_model_override=args.base_model,
        load_in_4bit_override=args.load_in_4bit,
        learning_rate_override=args.lr,
        epochs_override=args.epochs,
        lora_rank_override=args.lora_r,
        skip_merge=args.skip_merge,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
