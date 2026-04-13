# Project Architecture

## High-level objective

Build an AI system that takes a chest X-ray image as input and predicts whether the scan is `NORMAL` or shows `PNEUMONIA`.

## Block diagram

```text
Public Chest X-ray Dataset
        |
        v
Data Validation + Folder Checks
        |
        v
Image Loading + Resize + Batch Creation
        |
        v
Data Augmentation (train only)
        |
        v
Feature Extraction Model
  - MobileNetV2 (default)
  - Simple CNN (fallback)
        |
        v
Binary Classification Head
        |
        v
Prediction Score
        |
        +-------------------+
        |                   |
        v                   v
Evaluation Metrics      Flask API Inference
Accuracy / Recall       Upload image -> JSON result
Confusion Matrix
Training Curves
```

## Module breakdown

- `config.py`: central place for paths, training settings, and file names
- `data.py`: validates dataset structure and builds TensorFlow datasets
- `model.py`: builds either a simple CNN or a MobileNetV2 transfer-learning model
- `train.py`: trains the model, saves checkpoints, and records history
- `evaluate.py`: evaluates the model on the test set and generates proof assets
- `predict.py`: runs single-image inference and returns a readable prediction
- `api.py`: wraps inference in a Flask API for portfolio demos
- `visualize.py`: generates training curves, confusion matrix, and sample prediction grids

## Data flow

1. Images are read from `data/raw/chest_xray/`
2. The pipeline checks that required class folders exist
3. Images are resized to a consistent shape
4. Training images are augmented to improve generalization
5. The model learns to separate `NORMAL` and `PNEUMONIA`
6. The best model is saved in `models/`
7. Evaluation plots and reports are saved in `outputs/`

## Industry alignment

- Uses a realistic medical imaging pipeline
- Keeps training, evaluation, and deployment separate
- Produces auditable outputs for demonstrations and reports
- Clearly labels the system as a virtual simulation, not a clinical product
