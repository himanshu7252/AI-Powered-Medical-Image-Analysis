from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from medical_image_analysis.config import AppConfig
from medical_image_analysis.utils import count_files


def test_project_root_is_detected() -> None:
    config = AppConfig()
    assert config.project_root == PROJECT_ROOT


def test_default_paths_live_inside_repo() -> None:
    config = AppConfig()
    assert PROJECT_ROOT.as_posix() in config.model_path.as_posix()
    assert PROJECT_ROOT.as_posix() in config.metrics_path.as_posix()


def test_count_files_returns_zero_for_missing_folder(tmp_path: Path) -> None:
    assert count_files(tmp_path / "does_not_exist") == 0
