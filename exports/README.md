# Exports & Flutter Handoff (`exports/`)

This folder tracks the final exported ML artifacts produced by `ai_chefly` and how each one moves into the `chefly` Flutter app (`D:\programming\projects\chefly`).

> Large binary files (`*.tflite`, `*.db`, `*.gguf`, `*.task`) are ignored by `.gitignore` so GitHub stays fast and under the 100 MB file limit. Keep small manifests (`labels.txt`, `model_manifest.json`) in Git, copy bundled mobile assets directly into `chefly/assets/`, and host the quantized LLM on Hugging Face.

## Artifact Handoff Table

| Artifact | Source Phase | Where It Goes in `chefly` | Delivery Method | Size Budget | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `exports/vision/ingredient_detector.tflite` | Phase 1 (`vision/`) | `chefly/assets/ml/ingredient_detector.tflite` | Bundled in APK | ~6–10 MB | Built (3.29 MB, 19 classes, 94.32% mAP@50) |
| `exports/vision/labels.txt` | Phase 1 (`vision/`) | `chefly/assets/ml/labels.txt` | Bundled in APK | < 5 KB | Built (19 classes) |
| `exports/rag/recipes.db` | Phase 2 (`rag/`) | `chefly/assets/db/recipes.db` | Bundled in APK | ~15–30 MB | Built (curated v1 — expandable via CSV) |
| `exports/llm/model_manifest.json` | Phase 3 (`llm/`) | `chefly/assets/ml/model_manifest.json` | Bundled JSON pointing to Hugging Face URL + SHA-256 | < 5 KB | Built (SHA-256 + HF URL) |
| Quantized 4-bit LLM (`.gguf` or `.task`) | Phase 3 (`llm/`) | Downloaded at runtime to app private storage | One-time in-app download from Hugging Face | ~700 MB – 1.1 GB | Published on HF (940.37 MB Q4_K_M, 94.59% overall / 93.75% valid JSON) |
