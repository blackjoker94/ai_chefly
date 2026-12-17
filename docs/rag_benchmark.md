# Chefly Phase 2 — Offline Recipe RAG Benchmark

**Overall Status:** `PASS`

## Summary Metrics

| Metric | Measured | Target | Status |
| :--- | :---: | :---: | :---: |
| Database Size | `0.3086 MB` | `<= 30.0 MB` | PASS |
| `AiRecipe` Schema Compliance | `100.0%` (62/62) | `100%` | PASS |
| Benchmark Queries | `60` | `60` | PASS |
| Top-3 Relevance (`Hit@3`) | `100.0%` (60/60) | `>= 90%` | PASS |
| Mean Query Latency | `2.69 ms` | `< 50 ms` | PASS |
| `p95` Query Latency | `3.99 ms` | `< 50 ms` | PASS |
| Max Query Latency | `4.08 ms` | `< 50 ms` | PASS |

## Sample Query Results

| Type | Query | Latency | Top-3 Returned Recipes |
| :--- | :--- | :---: | :--- |
| `ingredients` | `Eggs, Tomatoes, Onion` | `3.54 ms` | 10-Minute Tomato Garlic Egg Scramble, Classic Egyptian Shakshuka, Spanish-Style Potato and Onion Omelette |
| `ingredients` | `Eggs, Tomatoes, Garlic, Bell Pepper` | `3.57 ms` | Classic Egyptian Shakshuka, 10-Minute Tomato Garlic Egg Scramble, Stuffed Bell Peppers with Beef and Rice |
| `ingredients` | `Chicken, Garlic, Rice` | `3.39 ms` | 20-Minute One-Pan Garlic Chicken and Rice, Chicken, Broccoli and Carrot Stir-Fry, Egyptian Molokhia with Chicken and Rice |
| `ingredients` | `Pasta, Tomatoes, Garlic` | `3.38 ms` | 15-Minute Garlic Tomato Pasta, Baked Feta and Cherry Tomato Pasta, Spicy Garlic Tomato Rigatoni |
| `search` | `quick egyptian lentils` | `1.1 ms` | Shorbet Ads (Egyptian Red Lentil Soup), Egyptian Koshari |
| `search` | `spicy garlic pasta tomato` | `0.69 ms` | Spicy Garlic Tomato Rigatoni, Quick Spicy Beef and Tomato Pasta |
