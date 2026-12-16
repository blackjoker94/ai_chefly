# Phase 3 (v2) — Fine-Tuned & Quantized Offline Chef LLM (`llm/`)

Fine-tunes **Gemma 3 1B (`unsloth/gemma-3-1b-it`)** using **conservative anti-overfitting LoRA (`r=8, alpha=16, dropout=0.1, lr=5e-5`) with assistant-only loss masking** on Chefly's 2,400-example bilingual dataset (50% English / 50% verified Arabic with bilingual `recipes.db` RAG), quantizes to **4-bit GGUF (`Q4_K_M`, ~769 MB) with bilingual `imatrix` calibration**, and gates release via an automated **`llama.cpp` GGUF Eval Gate** compared against the untuned base GGUF.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackjoker94/ai_chefly/blob/main/llm/notebooks/finetune_chefly_llm.ipynb)

---

## Pipeline Overview

1. **Dataset (`llm/scripts/build_dataset.py`):**
   - **50% English / 50% verified Arabic** (no noisy Franco-Arab or machine-translated filler).
   - **45% Chat** (full structured recipes with ingredients + numbered steps, bilingual Arabic-RAG & English-RAG grounding, culinary Q&A, off-topic refusals, and ~10% bilingual general/culinary instruction replay) with recipe-disjoint validation groups.
   - **55% Strict JSON** (`generateRecipe`, `optimizeRecipe`, `suggestFromIngredients`, `trendyRecipes`) validated to fit under each capability's runtime `max_tokens`.
   - Exports `llm/data/raw/imatrix_calibration.txt` (50% EN / 50% AR in native Gemma 3 turn format) for quantization calibration.
2. **Training (`llm/scripts/train_lora.py` + `llm/configs/train_config.json`):**
   - Anti-overfitting LoRA (`r=8, alpha=16, dropout=0.1, lr=5e-5`, max 2 epochs, `eval_steps=25`), safe T4 precision (`float32` training on GPUs without native BF16, `attn_implementation="eager"` for Gemma 3, `bfloat16` merge), early stopping on recipe-disjoint `eval_loss`.
   - Masks all system/user tokens to `-100` so loss trains **only** assistant tokens and closing turn EOS (`<end_of_turn>` / `<|im_end|>`), and preserves SentencePiece `tokenizer.model` automatically in `chefly_merged`.
3. **Quantization (`llm/scripts/quantize_imatrix.sh`):**
   - Converts merged weights to BF16 GGUF, runs `llama-imatrix` on `imatrix_calibration.txt`, and quantizes to `Q4_K_M` (optional `--also-q5` for `Q5_K_M`).
4. **Mandatory GGUF Eval Gate (`llm/eval/gguf_eval_gate.py`):**
   - Runs directly on the final `.gguf` in `llama.cpp` (using the GGUF's embedded chat template, `n_ctx=2048`) with exact Chefly runtime prompts & `TASK_GENERATION_PARAMS`.
   - Verifies Egyptian Fattah (with & without RAG), Oven Chicken with & without RAG, English high-protein chicken recipe, off-topic refusals, >=95% strict JSON pass rate, 100% clean EOS stops, and zero Arabic fluency regression vs. the untuned base GGUF.

---

## Local Commands (Python 3 Stdlib — No GPU Needed)

```powershell
# Generate 2,400-example 50/50 EN/AR JSONL splits and imatrix_calibration.txt
python llm/scripts/build_dataset.py

# Run all LLM unit tests
python -m unittest discover -s llm/tests -v

# Inspect CLI options
python llm/scripts/train_lora.py --help
python llm/eval/gguf_eval_gate.py --help
python llm/eval/evaluate_model.py --help
python llm/scripts/create_manifest.py --help
```
