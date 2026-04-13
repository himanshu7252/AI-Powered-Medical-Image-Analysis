from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from medical_image_analysis.api import create_app
from medical_image_analysis.config import AppConfig
from medical_image_analysis.evaluate import evaluate_from_config
from medical_image_analysis.predict import predict_image
from medical_image_analysis.train import train_from_config
from medical_image_analysis.utils import to_serializable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI-Powered Medical Image Analysis project CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    common_parent = argparse.ArgumentParser(add_help=False)
    common_parent.add_argument("--dataset", type=str, default=None)
    common_parent.add_argument(
        "--model-type", choices=["mobilenetv2", "simple_cnn"], default=None
    )
    common_parent.add_argument("--epochs", type=int, default=None)
    common_parent.add_argument("--batch-size", type=int, default=None)
    common_parent.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
    )
    common_parent.add_argument("--model-path", type=str, default=None)

    subparsers.add_parser("train", parents=[common_parent], help="Train a model")
    subparsers.add_parser(
        "evaluate", parents=[common_parent], help="Evaluate a trained model"
    )

    predict_parser = subparsers.add_parser(
        "predict", parents=[common_parent], help="Run single-image inference"
    )
    predict_parser.add_argument("--image", type=str, required=True)

    serve_parser = subparsers.add_parser(
        "serve", parents=[common_parent], help="Start the Flask inference API"
    )
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=5000)
    serve_parser.add_argument("--debug", action="store_true")

    return parser


def apply_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.dataset:
        config.data.dataset_dir = Path(args.dataset).resolve()
    if args.model_type:
        config.model.model_type = args.model_type
    if args.epochs:
        config.model.epochs = args.epochs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.image_size:
        config.data.image_size = tuple(args.image_size)
    if args.model_path:
        config.training.model_filename = Path(args.model_path).name
        config.training.model_dir = Path(args.model_path).resolve().parent
    return config


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = apply_overrides(AppConfig(), args)

    if args.command == "train":
        print(json.dumps(to_serializable(train_from_config(config)), indent=2))
        return
    if args.command == "evaluate":
        print(json.dumps(to_serializable(evaluate_from_config(config)), indent=2))
        return
    if args.command == "predict":
        print(
            json.dumps(
                to_serializable(
                    predict_image(args.image, config.resolve_model_path(), config)
                ),
                indent=2,
            )
        )
        return
    if args.command == "serve":
        app = create_app(config.resolve_model_path(), config)
        app.run(host=args.host, port=args.port, debug=args.debug)
        return

    parser.error("Unknown command.")


if __name__ == "__main__":
    main()
