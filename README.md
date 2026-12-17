# Chefly AI (`ai_chefly`)

Custom **Computer Vision**, **Offline Recipe RAG**, and **Fine-Tuned On-Device LLM** pipelines built to power the [Chefly](https://github.com/blackjoker94/chefly) Flutter app **100% offline with \$0 backend hosting**.

> **Start here:** Read the full step-by-step engineering roadmap in [PLAN.md](PLAN.md).

---

## What This Repository Builds

| Module | Directory | Model / Tech | Output Artifact | Target Size |
| :--- | :--- | :--- | :--- | :--- |
| **Ingredient Camera Scanner** | `vision/` | Fine-tuned **YOLOv8n** (Object Detection) | `ingredient_detector.tflite` + `labels.txt` | ~6–10 MB (bundled in app) |
| **Offline Recipe RAG** | `rag/` | Curated Recipe Dataset + **SQLite FTS5** (+ optional embeddings) | `recipes.db` | ~15–30 MB (bundled in app) |
| **Offline Chef LLM** | `llm/` | **Gemma-3-1B-IT** (`unsloth/gemma-3-1b-it`, LoRA + bilingual `imatrix`) | 4-bit `Q4_K_M` GGUF on **Hugging Face** + `model_manifest.json` | ~769 MB (on-demand Wi-Fi download) |

---

## Repository Structure

```text
ai_chefly/
├── PLAN.md                 # Complete phase-by-phase engineering & ML roadmap
├── README.md               # Project overview & benchmark summary
├── .gitignore              # Blocks raw datasets, secrets, and large model binaries
├── vision/                 # Phase 1: YOLOv8n ingredient detection pipeline
│   ├── configs/            # Class lists & dataset YAML configs
│   ├── scripts/            # Dataset preparation & TFLite verification scripts
│   └── notebooks/          # Google Colab training notebooks
├── rag/                    # Phase 2: Offline recipe database & retrieval
│   ├── data/               # Cleaned schemas / sample fixtures (raw data gitignored)
│   └── scripts/            # SQLite FTS5 builder & retrieval benchmarks
├── llm/                    # Phase 3: Culinary LLM dataset, QLoRA training & evals
│   ├── scripts/            # Chefly instruction dataset generator & validator
│   ├── notebooks/          # Google Colab Unsloth QLoRA fine-tuning & quantization
│   └── eval/               # Before vs. After JSON/schema/refusal benchmarks
├── exports/                # Final artifacts & manifests handed off to chefly
│   └── README.md           # Handoff checklist & size budgets
└── docs/                   # Confusion matrices, benchmark charts, architecture diagrams
```

---

## Free Tools & Stack

- **Training Compute:** Google Colab (Free T4 GPU) + Google Drive checkpoints
- **Model Hosting:** Hugging Face Hub (Free model repository + manifest download)
- **Vision:** Ultralytics YOLOv8n → TensorFlow Lite (`int8` / `fp16`)
- **RAG:** Python + SQLite FTS5 (+ optional `all-MiniLM-L6-v2` embeddings)
- **LLM Fine-Tuning:** Unsloth + QLoRA + `llama.cpp` 4-bit quantization

---

## Companion Links

- **Flutter Mobile App:** [`blackjoker94/chefly`](https://github.com/blackjoker94/chefly) (`D:\programming\projects\chefly`)
- **Hugging Face Model Repo (v2 Gemma 3 1B):** [joe94/chefly-gemma3-1b-gguf](https://huggingface.co/joe94/chefly-gemma3-1b-gguf) *(v1 legacy: [joe94/chefly-qwen2.5-1.5b-gguf](https://huggingface.co/joe94/chefly-qwen2.5-1.5b-gguf))*
