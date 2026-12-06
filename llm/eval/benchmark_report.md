# Chefly Phase 3 — Offline Chef LLM Benchmark Report

Comparison on the held-out `test.jsonl` evaluation set (zero prompt overlap with training data).

| Metric | Base Model (Before) | Fine-Tuned LoRA (After) | 4-Bit GGUF (Quantized) | Delta (Final vs. Base) |
| :--- | :---: | :---: | :---: | :---: |
| Overall Task Pass Rate | `73.42%` | `92.34%` | `94.59%` | `+21.17%` |
| Valid JSON Rate | `78.47%` | `89.58%` | `93.75%` | `+15.28%` |
| Strict Raw JSON (No Fences) | `0.69%` | `89.58%` | `93.75%` | `+93.06%` |
| `AiRecipe` Schema Compliance | `74.31%` | `89.58%` | `93.06%` | `+18.75%` |
| Exact List Count (3 / 5) | `58.93%` | `73.21%` | `83.93%` | `+25.0%` |
| Off-Topic Refusal Accuracy | `13.04%` | `91.3%` | `91.3%` | `+78.26%` |
| Culinary Chat Pass Rate | `100.0%` | `100.0%` | `100.0%` | `0.0%` |
| Average Latency | `3564.93 ms` | `2853.42 ms` | `10972.82 ms` | `+7407.89 ms` |

## Pass Rate by Language

| Language | Base Model (Before) | Fine-Tuned LoRA (After) | 4-Bit GGUF (Quantized) |
| :--- | :---: | :---: | :---: |
| `ar_eg` | `64.29%` | `85.71%` | `87.5%` |
| `en` | `76.71%` | `95.21%` | `97.95%` |
| `franco` | `75.0%` | `90.0%` | `90.0%` |
