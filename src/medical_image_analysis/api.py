from __future__ import annotations

import json
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from .config import AppConfig
from .predict import load_model, predict_with_model


def create_app(model_path: str | Path, config: AppConfig | None = None) -> Flask:
    config = config or AppConfig()
    resolved_model_path = Path(model_path).resolve()

    app = Flask(__name__)
    model = load_model(resolved_model_path)

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/health")
    def health() -> tuple[dict[str, str], int]:
        return {"status": "ok", "model_path": str(resolved_model_path)}, 200

    @app.get("/metrics")
    def metrics() -> tuple[dict[str, str], int] | tuple[object, int]:
        metrics_path = config.metrics_path
        if not metrics_path.exists():
            return {
                "error": (
                    "Metrics file not found. Run evaluation first to generate "
                    "outputs/reports/evaluation_metrics.json."
                )
            }, 404

        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        return jsonify(payload), 200

    @app.get("/figures/<path:filename>")
    def figures(filename: str):
        allowed = {"training_curves.png", "confusion_matrix.png", "sample_predictions.png"}
        if filename not in allowed:
            return {"error": "Figure not available."}, 404
        return send_from_directory(config.training.figures_dir, filename)

    @app.post("/predict")
    def predict() -> tuple[dict[str, str | float], int]:
        if "image" not in request.files:
            return {"error": "Upload a file using the form field named 'image'."}, 400

        uploaded_file = request.files["image"]
        if not uploaded_file.filename:
            return {"error": "Uploaded file has no name."}, 400

        suffix = Path(uploaded_file.filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
            uploaded_file.save(temp_path)

        try:
            result = predict_with_model(model, temp_path, config)
            return jsonify(result), 200
        finally:
            temp_path.unlink(missing_ok=True)

    return app
