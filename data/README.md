# Dataset Guide

This project is designed for public chest X-ray datasets that use the following folder layout:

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

## Recommended dataset sources

- Kaggle Chest X-Ray Images (Pneumonia)
- NIH public chest X-ray collections

## Notes

- Keep raw data inside `data/raw/`
- Save a few manually selected demo images in `data/sample/`
- If your dataset does not contain a `val/` folder, the training pipeline creates an 80/20 split from the training data
- Do not commit full datasets to GitHub
