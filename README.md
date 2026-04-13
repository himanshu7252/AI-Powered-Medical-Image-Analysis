# AI-Powered Medical Image Analysis

A beginner-friendly, GitHub-ready project that trains an AI model to classify chest X-ray images as `NORMAL` or `PNEUMONIA` using public datasets and a realistic industry-style workflow.

## Why this project works well for a student portfolio

- Uses a real healthcare use case without requiring hospital access
- Works with public chest X-ray datasets from Kaggle or similar sources
- Shows the full ML lifecycle: preprocessing, training, evaluation, inference, and deployment
- Produces professional proof assets such as accuracy curves, confusion matrix plots, and API endpoints

## Selected approach

- Domain: Chest X-ray pneumonia detection
- Data source: Public dataset with `train`, `val` (optional), and `test` folders
- Default model: `MobileNetV2` transfer learning
- Alternate model: simple CNN for easy experimentation
- Serving option: lightweight Flask prediction API

## Project structure

```text
AI-Powered Medical Image Analysis/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── sample/
│   └── README.md
├── docs/
│   ├── architecture.md
│   └── github-proof-plan.md
├── images/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── notebooks/
│   └── README.md
├── outputs/
│   ├── figures/
│   │   └── .gitkeep
│   └── reports/
│       └── .gitkeep
├── src/
│   └── medical_image_analysis/
│       ├── __init__.py
│       ├── api.py
│       ├── config.py
│       ├── data.py
│       ├── evaluate.py
│       ├── model.py
│       ├── predict.py
│       ├── train.py
│       ├── utils.py
│       └── visualize.py
├── tests/
│   └── test_config.py
├── .gitignore
├── main.py
└── requirements.txt
```

## Expected dataset layout

Put the public dataset inside [data/README.md](data/README.md)'s recommended structure:

```text
data/raw/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/                  # optional
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

If `val/` is missing, the training code automatically creates a validation split from the training folder.

## Setup

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## How to run

### 1. Train the model

```bash
python main.py train --dataset data/raw/chest_xray --epochs 8 --model-type mobilenetv2
```

### 2. Evaluate on the test set

```bash
python main.py evaluate --dataset data/raw/chest_xray
```

### 3. Predict a single image

```bash
python main.py predict --image data/sample/example_xray.jpeg
```

### 4. Start the Flask API

```bash
python main.py serve
```

Sample API request with `curl`:

```bash
curl -X POST -F "image=@data/sample/example_xray.jpeg" http://127.0.0.1:5000/predict
```

## Generated outputs

After training and evaluation, the project saves:

- `models/pneumonia_classifier.keras`
- `models/best_model.keras`
- `outputs/reports/training_history.json`
- `outputs/reports/evaluation_metrics.json`
- `outputs/reports/dataset_summary.json`
- `outputs/figures/training_curves.png`
- `outputs/figures/confusion_matrix.png`
- `outputs/figures/sample_predictions.png`

These files are useful as screenshots and GitHub proof.

## Core modules

- [main.py](main.py): CLI entrypoint
- [config.py](src/medical_image_analysis/config.py): project settings
- [data.py](src/medical_image_analysis/data.py): dataset loading and validation
- [model.py](src/medical_image_analysis/model.py): CNN and MobileNetV2 architectures
- [train.py](src/medical_image_analysis/train.py): model training
- [evaluate.py](src/medical_image_analysis/evaluate.py): test metrics and plots
- [predict.py](src/medical_image_analysis/predict.py): single-image inference
- [api.py](src/medical_image_analysis/api.py): Flask inference API

## Portfolio tips

- Add screenshots from `outputs/figures/`
- Upload a short demo video of training or API prediction
- Mention that the system is a virtual simulation built on public data, not a clinical diagnostic tool
- Show commit-by-commit progress using [github-proof-plan.md](docs/github-proof-plan.md)
