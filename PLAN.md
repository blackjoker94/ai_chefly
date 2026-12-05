# Chefly AI (`ai_chefly`) — Master Engineering & ML Roadmap

> **Goal:** Replace Chefly's external Groq cloud dependency (`openai/gpt-oss-120b`) with **your own custom-trained, quantized, offline-capable AI stack** (Computer Vision + Recipe RAG + Fine-Tuned Chef LLM) at **\$0 hosting cost**, built step-by-step for both production quality and strong CV impact.

---

## 1. Vision & Architecture Overview

### Why `ai_chefly` Is a Separate Repository
Chefly's Flutter application lives in `chefly` (`D:\programming\projects\chefly`), while all Python data pipelines, Google Colab training notebooks, evaluation suites, and model export scripts live here in `ai_chefly` (`D:\programming\projects\ai_chefly`).

Keeping them separate gives three practical benefits:
1. **Clean Git History:** Flutter UI commits stay separated from Python ML experiments, notebooks, and benchmark reports.
2. **No Bloated App Repo:** Raw datasets, checkpoints, and multi-hundred-megabyte weights stay out of the mobile codebase (only final exported artifacts or manifest links move into `chefly`).
3. **Stronger Portfolio:** You showcase **two complementary engineering repositories** — a Clean Architecture Flutter app (`chefly`) and an end-to-end Applied ML repository (`ai_chefly`).

### How Everything Connects to Chefly's Flutter App

Chefly's AI layer is already cleanly isolated behind `AiRepoInterface` (`lib/features/ai/domain/repo/ai_repo_interface.dart`). Because `AiChatCubit` and `AiRecipeCubit` only depend on that interface, we do **not** have to rewrite screens or Cubits. Everything plugs into the `data/` layer via `HybridAiRepo` registered in `lib/core/di/injection.dart`.

```text
┌───────────────────────────────────────────────────────────────────────────┐
│                      Chefly Flutter App (chefly repo)                     │
│  Screens: AiChatScreen, ForYouScreen (+ Camera), OptimizeRecipeScreen,    │
│           TrendyFoodScreen                                                │
│     │                                                                     │
│     ▼                                                                     │
│  AiChatCubit / AiRecipeCubit  ──▶  AiRepoInterface (unchanged contract)   │
│                                           │                               │
│                                           ▼                               │
│                                     HybridAiRepo                          │
│   ┌──────────────────────────────────┬────────────────────────────────┐   │
│   │ 1. TfliteIngredientDetector      │ 2. LocalRecipeRagDataSource    │   │
│   │    (bundled ~6–10 MB .tflite)    │    (bundled ~15–30 MB SQLite)  │   │
│   │    Scans fridge/pantry photo ──▶ │    Matches real recipes offline│   │
│   └──────────────────────────────────┴────────────────────────────────┘   │
│                                           │                               │
│                                           ▼                               │
│   ┌───────────────────────────────────────────────────────────────────┐   │
│   │ 3. OnDeviceLlmDataSource (downloaded once from Hugging Face)      │   │
│   │    Fine-tuned 1B–1.5B 4-bit model (~700 MB – 1.1 GB on phone)      │   │
│   │    Handles chat, recipe generation, optimization & RAG grounding  │   │
│   └───────────────────────────────────┬───────────────────────────────┘   │
│                                       │ (optional fallback if not         │
│                                       ▼  downloaded yet & online)         │
│                               GroqDataSource                              │
└───────────────────────────────────────────────────────────────────────────┘
                                        ▲
                                        │ exports/ artifacts & manifests
┌───────────────────────────────────────┴───────────────────────────────────┐
│                    Chefly ML Pipeline (ai_chefly repo)                    │
│  vision/  ──▶  ingredient_detector.tflite + labels.txt                    │
│  rag/     ──▶  recipes.db (SQLite + FTS5 + optional embeddings)           │
│  llm/     ──▶  Fine-tuned 4-bit model on Hugging Face + model_manifest    │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Plain-English AI Glossary (For Flutter Developers)

If you are new to AI/ML, these are the only 6 concepts you need to understand this project:

- **Fine-Tuning (LoRA / QLoRA):** Instead of training an AI from scratch (which costs millions of dollars), we start from a smart open-weight small model and train a thin extra layer ("adapter") on Chefly's chef style and JSON format. **QLoRA** makes that training fit onto a free Google Colab GPU in ~1–2 hours.
- **4-Bit Quantization (GGUF / `.task`):** Normal AI model weights use 16-bit numbers, making even a small 1.5B model ~3 GB. Quantization compresses each weight to 4 bits (~4× smaller, ~700 MB–1.1 GB) so a mobile phone can hold it in RAM and generate text offline.
- **TFLite (TensorFlow Lite / LiteRT):** Google's fast mobile runtime for small neural networks. Our camera ingredient scanner uses a quantized YOLOv8n `.tflite` file (~6–10 MB) that runs in milliseconds on-device inside the APK.
- **Object Detection & `mAP@50`:** Unlike simple image classification (1 label per photo), object detection draws boxes around *multiple* ingredients in one fridge photo (e.g., eggs + tomatoes + onion). **`mAP@50`** (Mean Average Precision at 50% overlap) is the standard accuracy score from 0 to 100% used on CVs.
- **RAG (Retrieval-Augmented Generation) & Embeddings:** Instead of trusting a tiny LLM to memorize every recipe from memory (which causes made-up ingredients), RAG searches a real local SQLite recipe database first, grabs the top matching real recipes, and passes them to the model as context.
- **Evaluation Benchmarks:** Automated tests that run before and after fine-tuning (e.g., *Before: 54% valid JSON → After: 97% valid JSON*). Real numbers on GitHub and your CV prove your model actually improved rather than guessing.

---

## 3. Strict Integration Contracts with `chefly`

Every AI component we train or export must match the exact contracts already implemented in `chefly`.

### A. `AiRecipe` JSON Schema
Defined in `lib/features/ai/domain/entity/ai_recipe.dart` and parsed in `lib/features/ai/data/remote/groq_data_source.dart`:

```json
{
  "name": "string (non-empty)",
  "description": "string (1-2 sentences)",
  "ingredients": ["string", "..."],
  "steps": ["string", "..."],
  "cookingTimeMinutes": 25,
  "difficulty": "Easy"
}
```

Rules enforced by `GroqDataSource._recipeFromJson`:
- `name` must be a non-empty string (empty throws `AiFailure`).
- `ingredients` and `steps` are string arrays (empty items stripped).
- `cookingTimeMinutes` is an integer (`num?.round()`).
- `difficulty` must be one of `"Easy"`, `"Medium"`, or `"Hard"` (defaults to `"Medium"`).
- Responses should return **raw JSON only** (no extra prose or markdown fences), though Chefly's parser also strips ```` ```json ```` fences as a safety net.

### B. All 5 `AiCapability` Tasks (`ai_capability.dart` & `ai_prompts.dart`)
| Capability (`AiRepoInterface`) | Input | Output Format | Notes |
| :--- | :--- | :--- | :--- |
| `sendChatMessage(history, userMessage)` | Multi-turn `ChatMessage` history + message | Plain text | Culinary-only persona; politely declines off-topic questions. |
| `generateRecipe(prompt)` | Dish / craving prompt | Single `AiRecipe` JSON object | Generates full recipe from scratch or RAG context. |
| `optimizeRecipe(originalRecipe, optimizationGoal)` | Recipe text + goal (`Healthier`, `Vegan`, `Faster`, `Budget-friendly`, `High-protein`, or custom) | Single `AiRecipe` JSON object | Rewrites recipe toward the goal. |
| `suggestFromIngredients(ingredients)` | `List<String>` ingredients (from chips or camera scan) | JSON array of **3** `AiRecipe` objects | Grounded by `recipes.db` RAG retrieval + LLM formatting. |
| `getTrendyRecipes()` | Fixed prompt | JSON array of **5** `AiRecipe` objects | Combines curated local trendy/seasonal dishes + LLM. |

### C. Size, Storage & Memory Budget
| Component | Where It Lives | Play Store APK Impact | Phone Storage After Setup | Target RAM |
| :--- | :--- | :---: | :---: | :--- |
| Existing Chefly App | Play Store AAB/APK | ~25–35 MB | ~50–70 MB | ~150 MB |
| **Phase 1:** Ingredient Vision (`.tflite` + `labels.txt`) | Bundled in `chefly/assets/ml/` | +6–10 MB | +10 MB | ~80 MB |
| **Phase 2:** Offline Recipe RAG (`recipes.db`) | Bundled in `chefly/assets/db/` | +15–30 MB | +25 MB | ~30 MB |
| **Phase 3:** Fine-Tuned 4-bit Chef LLM | Hosted on **Hugging Face** (one-time Wi-Fi download inside app) | +10–15 MB (inference engine only) | +700 MB – 1.1 GB | ~1.5–2.2 GB (runs on 4–6 GB+ RAM phones) |
| **Total** | — | **~55–85 MB Play Store Download** | **~850 MB – 1.25 GB Total** | Fits mid-range Android devices |

---

## 4. Phase-by-Phase Execution Plan

### Phase 0 — Repository, Accounts & Tooling Setup
- **Goal:** Establish the `ai_chefly` workspace, GitHub remote, and free cloud GPU/model hosting accounts.
- **Step-by-Step Tasks:**
  1. Connect `D:\programming\projects\ai_chefly` to a new GitHub repository (`git remote add origin ...` + initial push).
  2. Verify free accounts:
     - **Google Colab** (free T4 GPU for training YOLOv8n & QLoRA LLM) + **Google Drive** (for saving training checkpoints if a Colab session disconnects).
     - **Hugging Face** (free model hosting + dataset access + read/write token for uploads).
     - **Roboflow / Kaggle** (free food/ingredient datasets if needed).
  3. Set up a lightweight local Python virtual environment (`python -m venv .venv`) for dataset cleaning, SQLite RAG building, and evaluation scripts (no local GPU required).
- **Free Tools:** Git, GitHub, Google Colab (T4 GPU), Hugging Face Hub, Python 3.10+.
- **Deliverables:** Initialized `ai_chefly` repo pushed to GitHub; verified Colab + Hugging Face access.
- **Definition of Done:** `git status` is clean, `.gitignore` blocks large weights/datasets/secrets, and a test Colab notebook can mount Google Drive and see a T4 GPU.

---

### Phase 1 — Custom On-Device Ingredient Vision Model (`vision/`)
- **Goal:** Turn Chefly's camera icon (`AppImages.camera` on `AiCapabilityScreen`) into a real offline ingredient scanner inside `ForYouScreen` — take a photo of fridge/table ingredients and auto-populate selected ingredient chips.
- **Inputs:** Public food/ingredient object-detection datasets (e.g., Roboflow / Open Images / Kaggle grocery subsets) + optional custom smartphone photos of Egyptian staples.
- **Step-by-Step Tasks:**
  1. **Define Target Class List (`vision/configs/classes.yaml`):** Pick **30–50 high-value everyday + Egyptian kitchen ingredients** (aligning with `ForYouScreen`'s quick chips & `ShopLocalDataSource`): `egg`, `tomato`, `chicken`, `rice`, `garlic`, `pasta`, `cheese`, `onion`, `potato`, `bell_pepper`, `cucumber`, `lemon`, `bread`, `milk`, `butter`, `carrot`, `olive_oil`, `beef`, `fish`, `zucchini`, `eggplant`, `banana`, `apple`, etc.
  2. **Prepare & Clean Dataset (`vision/scripts/`):** Merge dataset annotations into YOLO format, normalize class names, verify bounding boxes, and create clean `train` / `val` / `test` splits (e.g., 80% / 10% / 10%).
  3. **Train Model (`vision/notebooks/train_yolo_ingredients.ipynb`):** Fine-tune **YOLOv8n** (nano — built specifically for mobile) on Google Colab T4 GPU with augmentation and checkpoints saved to Google Drive.
  4. **Evaluate:** Compute **`mAP@50`**, **`mAP@50-95`**, per-class Precision/Recall, and save the confusion matrix & sample prediction images in `docs/`.
  5. **Export & Quantize:** Export the best checkpoint to **TFLite** (`float16` or `int8`, ~6–10 MB) + `labels.txt`, and verify the `.tflite` output tensor shapes in Python before moving to Flutter.
- **Free Tools:** Ultralytics YOLOv8, Google Colab (T4), Roboflow/Kaggle public datasets, TensorFlow Lite converter.
- **Deliverables:**
  - `vision/configs/classes.yaml` & `vision/scripts/prepare_dataset.py`
  - `vision/notebooks/train_yolo_ingredients.ipynb`
  - `exports/vision/ingredient_detector.tflite` (gitignored binary, copied to `chefly`) + `exports/vision/labels.txt`
  - Saved validation metrics & confusion matrix image in `docs/`.
- **Definition of Done:** Model detects common ingredients with **≥ 70% `mAP@50`** on the held-out test split, exports cleanly to `.tflite` under **12 MB**, and passes a Python inference smoke test on real fridge photos.

---

### Phase 2 — Offline Recipe Database & RAG Retriever (`rag/`)
- **Goal:** Ground Chefly's recipe suggestions and trending dishes in a **real, verified offline recipe database** (~5,000–15,000 recipes including Egyptian/Middle Eastern & international dishes) instead of letting a small LLM hallucinate ingredients or cook times.
- **Inputs:** Open-licensed recipe datasets (e.g., RecipeNLG / Food.com subsets + curated Egyptian dishes matching `ShopLocalDataSource` items like rice, seafood, bakery, fresh produce).
- **Step-by-Step Tasks:**
  1. **Curate & Normalize (`rag/scripts/build_recipe_db.py`):** Clean ingredient lists, standardize cooking steps, clamp difficulty (`Easy` / `Medium` / `Hard`), validate `cookingTimeMinutes > 0`, and normalize every record to match Chefly's `AiRecipe` schema.
  2. **Add Egyptian & Trending Tagging:** Tag ~50–100 authentic Egyptian & popular global dishes (`Koshari`, `Molokhia`, `Hawawshi`, `Fattah`, `Shakshuka`, `Butter Chicken`, `Smash Burger Tacos`, etc.) so `TrendyFoodScreen` and local queries feel tailored to Chefly.
  3. **Build SQLite + FTS5 Search Index:** Store recipes in `recipes.db` with SQLite **FTS5** full-text search + normalized ingredient token tables for exact & partial pantry matching (e.g., ranking recipes by `% of user's ingredients matched`).
  4. *(Optional Enhancement)* **Semantic Vector Search:** Precompute compact embeddings (`all-MiniLM-L6-v2`) or quantized float16 vectors for fuzzy queries like *"quick comforting dinner"*.
  5. **Benchmark Retrieval (`rag/scripts/eval_rag.py`):** Test query latency (<50 ms) and top-3 relevance across 50 sample ingredient sets.
- **Free Tools:** Python (`sqlite3`, `pandas`), Hugging Face `datasets`, optional `sentence-transformers`.
- **Deliverables:**
  - `rag/scripts/build_recipe_db.py` & `rag/scripts/eval_rag.py`
  - `exports/rag/recipes.db` (under 30 MB, gitignored binary, copied to `chefly`)
  - Retrieval benchmark report in `docs/`.
- **Definition of Done:** `recipes.db` is under **30 MB**, queries return top matching `AiRecipe`-compatible results in **< 50 ms** offline, and 100% of rows pass schema validation.

---

### Phase 3 — Fine-Tuned & Quantized Offline Chef LLM (`llm/`)
- **Goal:** Train your own small culinary LLM that runs **100% offline on Android**, speaks Chefly's persona, obeys strict `AiRecipe` JSON formatting, uses RAG context accurately, and refuses off-topic prompts — directly replacing Groq.
- **Base Model Candidates:**
  - **Primary Choice: `Qwen/Qwen2.5-1.5B-Instruct`** — strong structured JSON adherence, strong reasoning for its size, and solid Arabic/English support (fits Chefly's Cairo/Poppins setup).
  - **Ultra-Light Alternative: `google/gemma-3-1b-it`** — smallest footprint (~600–750 MB at 4-bit) and native Google MediaPipe `.task` compatibility.
- **Step-by-Step Tasks:**
  1. **Build Chefly Instruction Dataset (`llm/scripts/build_dataset.py`):**
     Generate and validate **2,000–3,000 clean `(system, user, assistant)` training examples** across all 5 Chefly capabilities:
     - ~35% `chat` (concise culinary Q&A + **off-topic polite refusals**).
     - ~20% `generateRecipe` (prompt → valid single `AiRecipe` JSON).
     - ~20% `optimizeRecipe` (recipe + goal → valid single `AiRecipe` JSON).
     - ~15% `suggestFromIngredients` (ingredients + RAG context → valid JSON array of 3 `AiRecipe` objects).
     - ~10% `trendyRecipes` (valid JSON array of 5 `AiRecipe` objects).
     - Split strictly into **85% train / 7.5% validation / 7.5% test** (with zero leakage).
  2. **Baseline Evaluation (Before Fine-Tuning) (`llm/eval/evaluate_model.py`):**
     Run the unmodified base model on the held-out test set and record:
     - Valid JSON rate (%)
     - Exact `AiRecipe` schema compliance (%)
     - Off-topic refusal accuracy (%)
     - Exact item count accuracy (3 for ingredients, 5 for trendy)
  3. **Fine-Tune with QLoRA (`llm/notebooks/finetune_chefly_llm.ipynb`):**
     Train on Google Colab T4 GPU using **Unsloth** (2× faster, low VRAM) for 2–3 epochs, saving LoRA checkpoints to Google Drive.
  4. **Post-Training Evaluation (After Fine-Tuning):**
     Re-run `evaluate_model.py` on the exact same held-out test set (plus the 4-bit quantized model!) and save the **Before vs. After comparison table** to `llm/eval/benchmark_report.md`.
  5. **Quantize & Publish to Hugging Face:**
     - Merge LoRA adapter into base weights.
     - Quantize to **4-bit** (`Q4_K_M` `.gguf` for `llama.cpp` Flutter bindings, or MediaPipe `.task` for Gemma).
     - Compute file size and **SHA-256 checksum**.
     - Upload the quantized model to your free Hugging Face repository and record metadata in `exports/llm/model_manifest.json`.
- **Free Tools:** Unsloth, Hugging Face `transformers` / `peft` / `trl`, `llama.cpp` quantization tools, Google Colab (T4 GPU), Hugging Face Hub.
- **Deliverables:**
  - `llm/scripts/build_dataset.py`
  - `llm/notebooks/finetune_chefly_llm.ipynb`
  - `llm/eval/evaluate_model.py` & `llm/eval/benchmark_report.md`
  - Public Hugging Face model repo (LoRA + 4-bit quantized weights)
  - `exports/llm/model_manifest.json` (download URL, version, file size, SHA-256 hash).
- **Definition of Done:** Quantized 4-bit model is **≤ 1.1 GB**, passes **≥ 95% valid `AiRecipe` JSON** on the held-out test set, outperforms the unmodified base model in `benchmark_report.md`, and streams/completes responses smoothly on a mid-range Android phone.

---

### Phase 4 — Handoff & Flutter Integration into `chefly`
- **Goal:** Wire the exported Vision, RAG, and Offline LLM artifacts into `D:\programming\projects\chefly` cleanly using Chefly's existing Clean Architecture rules (Cubits → `AiRepoInterface` → `data/`, `get_it`, sealed states, no `build_runner`).
- **Step-by-Step Tasks:**
  1. Copy `exports/vision/` (`ingredient_detector.tflite`, `labels.txt`) and `exports/rag/` (`recipes.db`) into `chefly/assets/` and register in `pubspec.yaml`.
  2. Implement `TfliteIngredientDetector` (`features/ai/data/local/`) and add a **Scan Ingredients** camera button in `ForYouScreen` (feeding detected ingredient names directly into `_selectedIngredients` chips).
  3. Implement `LocalRecipeRagDataSource` (`features/ai/data/local/`) querying `recipes.db` via `sqflite` for instant offline ingredient matching and trendy fallback.
  4. Implement `ModelDownloadManager` (using `model_manifest.json`: free-space check, resumable download with progress stream, SHA-256 verification, delete/manage model in Profile/AI settings).
  5. Implement `OnDeviceLlmDataSource` + `HybridAiRepo` (`features/ai/data/repo/hybrid_ai_repo.dart`):
     - If offline model is downloaded → run **100% locally on-device** (with RAG context injected for ingredient suggestions).
     - If offline model is not downloaded yet → optionally fall back to `GroqDataSource` (if online) or prompt the user to download the offline model.
  6. Update `lib/core/di/injection.dart` to wire `HybridAiRepo` behind `AiRepoInterface`.
  7. Write unit & widget tests (mocked TFLite/RAG/LLM data sources + download state transitions) and ensure `flutter analyze` (0 issues) and `flutter test` pass completely.
- **Deliverables:** Working offline camera scan + RAG + offline LLM chat/recipes inside `chefly`, all tests passing.
- **Definition of Done:** Airplane mode turned ON on a real Android phone → user scans ingredients with camera, gets recipe suggestions, chats with Chefly AI, and optimizes a recipe with zero internet connection.

---

### Phase 5 — Benchmarks, Model Cards & CV Polish
- **Goal:** Package the entire project so a recruiter or technical interviewer can verify your work in 60 seconds.
- **Step-by-Step Tasks:**
  1. Write a thorough **Hugging Face Model Card** (base model, dataset composition, QLoRA hyperparameters, Before/After eval table, intended culinary scope, limitations).
  2. Update `ai_chefly/README.md` with Vision (`mAP@50`), RAG (latency/relevance), and LLM (JSON %, refusal %, tokens/sec on Android) metrics + charts/images in `docs/`.
  3. Update `chefly/README.md` with the new Hybrid/Offline AI architecture diagram, Hugging Face model link, and an **offline demo GIF** recorded on a real device.
- **Deliverables:** Polished `README.md` in both repos, Hugging Face model card, and real-device demo media.

---

## 5. Risks, Pitfalls & How We Prevent Them

| Risk / Pitfall | Why It Happens | Our Built-In Mitigation |
| :--- | :--- | :--- |
| **Colab disconnects mid-training** | Free T4 sessions time out after inactivity or ~4–12 hrs | Save LoRA/YOLO checkpoints to **Google Drive** every epoch so training resumes without losing progress. |
| **GitHub rejects push (>100 MB file)** | `.tflite`, `.db`, or `.gguf` weights are too big for Git | `.gitignore` blocks all model/DB binaries; LLM weights live on **Hugging Face**, and small exports (`<30 MB`) move directly to `chefly/assets/` or GitHub Releases. |
| **Google Play 200 MB limit** | Bundling an 800 MB LLM inside `assets/` breaks Play Store limits | Only bundle Vision (~8 MB) + RAG DB (~25 MB); download the 4-bit LLM **on first AI launch** via `ModelDownloadManager`. |
| **Small 1B–1.5B LLM breaks JSON** | Small models sometimes add extra text or miss closing braces | Fine-tune specifically on Chefly's strict JSON schema (`Phase 3`) **and** keep `GroqDataSource`'s resilient fence-stripping JSON parser. |
| **App crashes with Out-Of-Memory (OOM) on Android** | Model + context window exceed free device RAM | Use 4-bit quantized 1B–1.5B model (~700 MB–1.1 GB), cap context window (`2048` tokens), check available RAM/storage, and unload model when idle. |
| **Slow emulator performance** | Android emulators run CPU-only emulation without mobile NPU/GPU acceleration | Always benchmark inference speed and camera scanning on a **physical Android phone**. |

---

## 6. Master Progress Checklist

- [ ] **Phase 0:** Connect `ai_chefly` to GitHub, verify Google Colab + Drive, create Hugging Face account & token
- [ ] **Phase 1:** Curate ingredient classes → Train YOLOv8n → Evaluate `mAP@50` → Export `ingredient_detector.tflite` + `labels.txt`
- [ ] **Phase 2:** Clean recipe dataset (incl. Egyptian dishes) → Build `recipes.db` (FTS5 + ingredient matcher) → Benchmark `<50 ms` retrieval
- [ ] **Phase 3:** Build 2k–3k Chefly instruction dataset → Run Before eval → QLoRA fine-tune on Colab → Run After eval → Quantize 4-bit & publish to Hugging Face
- [ ] **Phase 4:** Copy artifacts to `chefly` → Build `TfliteIngredientDetector`, `LocalRecipeRagDataSource`, `ModelDownloadManager`, `OnDeviceLlmDataSource`, `HybridAiRepo` → Run `flutter analyze` & `flutter test`
- [ ] **Phase 5:** Publish Hugging Face Model Card, update both READMEs with real benchmarks, and record offline demo GIF
