from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    dataset_dir: Path = PROJECT_ROOT / "data" / "raw" / "chest_xray"
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 16
    seed: int = 42
    class_names: tuple[str, str] = ("NORMAL", "PNEUMONIA")


@dataclass
class ModelConfig:
    model_type: str = "mobilenetv2"
    learning_rate: float = 1e-4
    epochs: int = 8
    dropout_rate: float = 0.30
    dense_units: int = 128
    fine_tune: bool = False
    fine_tune_at: int = 100


@dataclass
class TrainingConfig:
    model_dir: Path = PROJECT_ROOT / "models"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    figures_dir: Path = PROJECT_ROOT / "outputs" / "figures"
    reports_dir: Path = PROJECT_ROOT / "outputs" / "reports"
    model_filename: str = "pneumonia_classifier.keras"
    best_model_filename: str = "best_model.keras"
    history_filename: str = "training_history.json"
    metrics_filename: str = "evaluation_metrics.json"
    dataset_summary_filename: str = "dataset_summary.json"


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return (*self.data.image_size, 3)

    @property
    def history_path(self) -> Path:
        return self.training.reports_dir / self.training.history_filename

    @property
    def metrics_path(self) -> Path:
        return self.training.reports_dir / self.training.metrics_filename

    @property
    def dataset_summary_path(self) -> Path:
        return self.training.reports_dir / self.training.dataset_summary_filename

    @property
    def training_curve_path(self) -> Path:
        return self.training.figures_dir / "training_curves.png"

    @property
    def confusion_matrix_path(self) -> Path:
        return self.training.figures_dir / "confusion_matrix.png"

    @property
    def prediction_grid_path(self) -> Path:
        return self.training.figures_dir / "sample_predictions.png"

    @property
    def model_path(self) -> Path:
        return self.training.model_dir / self.training.model_filename

    @property
    def best_model_path(self) -> Path:
        return self.training.model_dir / self.training.best_model_filename

    def ensure_directories(self) -> None:
        for path in (
            self.training.model_dir,
            self.training.outputs_dir,
            self.training.figures_dir,
            self.training.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def resolve_model_path(self) -> Path:
        if self.best_model_path.exists():
            return self.best_model_path
        return self.model_path
