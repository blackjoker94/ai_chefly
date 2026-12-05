# Chefly Phase 2 — Offline Recipe RAG Benchmark

**Overall Status:** `PASS`

## Summary Metrics

| Metric | Measured | Target | Status |
| :--- | :---: | :---: | :---: |
| Database Size | `0.1914 MB` | `<= 30.0 MB` | PASS |
| `AiRecipe` Schema Compliance | `100.0%` (62/62) | `100%` | PASS |
| Benchmark Queries | `60` | `60` | PASS |
| Top-3 Relevance (`Hit@3`) | `100.0%` (60/60) | `>= 90%` | PASS |
| Mean Query Latency | `5.71 ms` | `< 50 ms` | PASS |
| `p95` Query Latency | `10.4 ms` | `< 50 ms` | PASS |
| Max Query Latency | `30.53 ms` | `< 50 ms` | PASS |

## Sample Query Results

| Type | Query | Latency | Top-3 Returned Recipes |
| :--- | :--- | :---: | :--- |
| `ingredients` | `Eggs, Tomatoes, Onion` | `5.54 ms` | 10-Minute Tomato Garlic Egg Scramble, Classic Egyptian Shakshuka, Spanish-Style Potato and Onion Omelette |
| `ingredients` | `Eggs, Tomatoes, Garlic, Bell Pepper` | `5.74 ms` | Classic Egyptian Shakshuka, 10-Minute Tomato Garlic Egg Scramble, Stuffed Bell Peppers with Beef and Rice |
| `ingredients` | `Chicken, Garlic, Rice` | `5.49 ms` | 20-Minute One-Pan Garlic Chicken and Rice, Chicken, Broccoli and Carrot Stir-Fry, Egyptian Molokhia with Chicken and Rice |
| `ingredients` | `Pasta, Tomatoes, Garlic` | `8.64 ms` | 15-Minute Garlic Tomato Pasta, Baked Feta and Cherry Tomato Pasta, Spicy Garlic Tomato Rigatoni |
| `search` | `quick egyptian lentils` | `1.77 ms` | Shorbet Ads (Egyptian Red Lentil Soup), Egyptian Koshari, Baladi Salad with Grilled Chicken |
| `search` | `spicy garlic pasta tomato` | `1.01 ms` | Spicy Garlic Tomato Rigatoni, Quick Spicy Beef and Tomato Pasta |
