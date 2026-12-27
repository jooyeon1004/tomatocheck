"""MATA tomato experiment: train YOLOv8n and export a selected checkpoint."""
import argparse
from pathlib import Path

TRAIN_OPTIONS = dict(epochs=100, imgsz=640, batch=16, optimizer="AdamW",
                     lr0=0.01, project="tomato_project", name="yolov8n_tomato")
EXPORT_OPTIONS = dict(format="onnx", imgsz=640, dynamic=False, opset=12)


def require_file(value, suffixes):
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() not in suffixes or not path.is_file():
        raise FileNotFoundError(f"Expected an existing {suffixes} file: {path}")
    return path


def train_tomato_model(data, device="0"):
    dataset = require_file(data, (".yaml", ".yml"))
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    model.train(data=str(dataset), device=device, **TRAIN_OPTIONS)
    return require_file(model.trainer.best, (".pt",))


def export_to_onnx(weights):
    checkpoint = require_file(weights, (".pt",))
    from ultralytics import YOLO
    result = YOLO(str(checkpoint)).export(**EXPORT_OPTIONS)
    return require_file(result, (".onnx",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train", help="Train from a local dataset YAML")
    train.add_argument("--data", default="tomato_dataset.yaml")
    train.add_argument("--device", default="0", help="GPU index or cpu")
    train.add_argument("--export", action="store_true", help="Export the best checkpoint")
    export = sub.add_parser("export", help="Export existing weights without retraining")
    export.add_argument("--weights", required=True)
    args = parser.parse_args()
    if args.action == "train":
        checkpoint = train_tomato_model(args.data, args.device)
        print("Best checkpoint:", checkpoint)
        if not args.export:
            return
    else:
        checkpoint = args.weights
    print("ONNX:", export_to_onnx(checkpoint))


if __name__ == "__main__":
    main()
