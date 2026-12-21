# Animal Disease Prediction

A Flask web application with a calm, light healthcare UI for dual-mode animal health screening using **symptoms**, **skin photos**, or **both together**.

## Features

- **Flexible Dual-Mode Assessment:** Submit symptoms only, a skin photo only, or both combined (requests with neither are rejected).
- **Species-Filtered Symptom Model:** Random Forest covering **55 diseases across 9 species** (`Dog`, `Cat`, `Cow`, `Horse`, `Sheep`, `Goat`, `Pig`, `Chicken`, `Rabbit`), trained on merged real Kaggle records (`archive (2)`) + clinically structured veterinary profiles.
- **Skin Disease Image Classification:**
  - **Dogs:** `EfficientNetV2-S` (`ikchain/vet-dermatology-canine`, Apache 2.0) — 6 classes, **94.0%** verified accuracy on 433 real test photos. Auto-downloaded and slimmed (`81.6 MB`) on first use.
  - **Cattle (Cow):** `MobileNetV3-Large` (`17.0 MB`) trained on 3,244 real Kaggle cow images — 3 classes (*Foot and Mouth Disease*, *Healthy*, *Lumpy Skin Disease*), **92.8%** held-out test accuracy (`n=649`).
  - **Other species:** Falls back to the canine dermatology classifier with a clear species-coverage notice.
- **Clean Light UI:** Built around the Healthcare & Clinics palette (`#FFFFFF`, `#0F2A3D`, `#0E7C86`, `#E6F4F5`) with drag-and-drop photo preview, urgency badges, overview/next-step guidance, and print-ready summaries.

## Measured Accuracy

| Model | Scope | Held-out Metric |
|---|---|---|
| Canine Skin (`EfficientNetV2-S`) | 6 classes | **94.0%** (`407/433` real test images) |
| Cattle Skin (`MobileNetV3-Large`) | 3 classes | **92.8%** (`649` real test images, macro F1 `0.928`) |
| Symptom Classifier (`Random Forest`) | 55 diseases / 9 species | **91.9%** combined split (`43.4%` pure 53-row Kaggle subset) |

## Project Structure

```
Animal-Disease-Prediction/
├── app.py                  # Flask server & dual-mode prediction routes
├── disease_info.py         # Species, breeds, symptoms & 55-disease metadata
├── preprocess.py           # Feature-aligned preprocessing for inference
├── skin_model.py           # Canine & cattle image inference (+ auto-download)
├── train_model.py          # Symptom Random Forest trainer (Kaggle + profiles)
├── train_datasets.py       # Cattle MobileNetV3 trainer & canine verifier
├── train_skin_model.py     # Generic EfficientNetV2-S trainer for custom folders
├── models/
│   ├── data_model.pkl      # Compressed symptom model (11.3 MB)
│   ├── animal_data.csv     # Training dataset used by symptom model
│   └── skin/
│       ├── cattle_skin_mobilenet.pt   # Cattle skin model (17.0 MB)
│       └── skin_metrics.json
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
└── requirements.txt
```

## Setup & Run

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the web app
python app.py
```

Open **http://127.0.0.1:5000/** in your browser.

> **Disclaimer:** Always consult a licensed veterinarian for diagnosis and treatment.
