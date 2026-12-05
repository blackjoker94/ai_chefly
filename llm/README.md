# Phase 3 — Fine-Tuned & Quantized Offline Chef LLM (`llm/`)

Fine-tunes **Qwen2.5-1.5B-Instruct** using **Unsloth QLoRA** on Chefly's 3,000-example trilingual dataset (English + Egyptian Arabic + Franco-Arab), compares **Before vs. After** on a held-out test set, quantizes to **4-bit GGUF (`Q4_K_M`, ~950 MB)**, and publishes to **Hugging Face Hub** for zero-cost offline execution inside Chefly.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackjoker94/ai_chefly/blob/main/llm/notebooks/finetune_chefly_llm.ipynb)

---

## Step-by-Step Guide (Free Google Colab T4 GPU)

1. **Push `ai_chefly` to GitHub** using GitHub Desktop so Colab pulls the latest `llm/` scripts.
2. **Create a Hugging Face Write Token** at `https://huggingface.co/settings/tokens`.
3. **Open the Colab Notebook** using the badge above:
   - **Runtime -> Change runtime type -> T4 GPU -> Save**.
   - Click **Secrets (`🔑`)** in the left sidebar -> add `HF_TOKEN` -> toggle **Notebook access ON**.
4. **Run All Cells (~35–55 Minutes):**
   - Builds the 3,000-example trilingual dataset (`85% train / 7.5% val / 7.5% test`, 0% prompt leakage).
   - Evaluates the unmodified base model (**Before**), trains QLoRA for 2 epochs, evaluates (**After**), exports **4-bit GGUF**, publishes to your Hugging Face repo, and downloads `chefly_phase3_bundle.zip`.
5. **Unzip `chefly_phase3_bundle.zip`** into `D:\programming\projects\ai_chefly` so `exports/llm/model_manifest.json` and `llm/eval/benchmark_report.md` are tracked in Git.

---

## Local Commands (Python 3 Stdlib — No GPU Needed)

```powershell
# Generate 3,000-example trilingual JSONL splits in llm/data/raw/ (gitignored) and dataset_stats.json
python llm/scripts/build_dataset.py

# Run all LLM unit tests
python -m unittest discover -s llm/tests -v

# Check evaluator and manifest CLI options
python llm/eval/evaluate_model.py --help
python llm/scripts/create_manifest.py --help
```
