# Phase 1 — Ingredient Camera Scanner (`vision/`)

Fine-tunes **YOLOv8n** on a fridge/grocery ingredients dataset using a free **Google Colab T4 GPU**, evaluates `mAP@50`, and exports `ingredient_detector.tflite` (< 12 MB) + `labels.txt` for Chefly's `ForYouScreen`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/blackjoker94/ai_chefly/blob/main/vision/notebooks/train_yolo_ingredients.ipynb)

---

## Step-by-Step Guide (No Local GPU Needed)

### 1. Push This Folder to GitHub
Commit and push `vision/` to your `ai_chefly` repository using GitHub Desktop so Google Colab can clone your scripts directly.

### 2. Pick a Dataset (Roboflow or Kaggle)
- **Roboflow Universe (Recommended):** Go to `https://universe.roboflow.com/search?q=fridge+ingredients` -> open a public object detection project -> click **Download Dataset -> YOLOv8 -> Show Download Code** -> note the `workspace`, `project`, and `version` number.
- **Kaggle:** Pick any YOLO-formatted food/ingredient object detection dataset with bounding boxes (`data.yaml` + `.txt` labels) and copy its `owner/dataset-slug`.

### 3. Add Your API Key to Google Colab Secrets
Open the notebook in Google Colab using the **Open In Colab** badge above:
1. Click **Runtime -> Change runtime type -> T4 GPU -> Save**.
2. Click the **Secrets (key icon)** in the left sidebar and add:
   - `ROBOFLOW_API_KEY` (if using Roboflow), **or**
   - `KAGGLE_USERNAME` and `KAGGLE_KEY` (if using Kaggle).

### 4. Run the Notebook Cells Top-to-Bottom (~15–30 Minutes)
The notebook automatically:
1. Mounts Google Drive so training checkpoints survive any timeout.
2. Runs [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) to merge synonyms via [`configs/classes.yaml`](configs/classes.yaml), validate boxes, and build `labels.txt`.
3. Trains `yolov8n.pt` for 50 epochs (early stopping `patience=15`).
4. Evaluates `mAP@50` on the held-out test split and saves confusion matrix & training curves.
5. Exports `ingredient_detector.tflite` (`float16`), verifies tensor shapes with [`scripts/verify_tflite.py`](scripts/verify_tflite.py), and downloads `chefly_phase1_bundle.zip`.

### 5. Place Exported Files Back Into `ai_chefly`
Unzip `chefly_phase1_bundle.zip` into the root of `D:\programming\projects\ai_chefly`:
- `exports/vision/ingredient_detector.tflite` *(gitignored binary — will be copied to `chefly/assets/ml/`)*
- `exports/vision/labels.txt` *(tracked in Git)*
- `docs/vision_metrics.json`, `docs/confusion_matrix_normalized.png`, `docs/results.png` *(tracked in Git for your CV/README)*

---

## Local Verification & Unit Tests

All dataset cleaning, YOLO output decoding, and NMS logic run on vanilla Python 3 without TensorFlow:

```powershell
python -m unittest discover -s vision/tests -v
```

To inspect CLI options:

```powershell
python vision/scripts/prepare_dataset.py --help
python vision/scripts/verify_tflite.py --help
```
