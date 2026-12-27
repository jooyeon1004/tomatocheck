"""MATA strawberry video experiment. The original seven labels omit healthy fruit."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
LABELS = (
    "Angular Leaf Spot", "Anthracnose Fruit Rot", "Blossom Blight",
    "Gray Mold", "Leaf Spot", "Powdery Mildew Fruit", "Powdery Mildew Leaf",
)
EXPECTED = (1, 3, 256, 256)


def validate_input(info):
    if info.type != "tensor(float)" or len(info.shape) != 4 or any(
        isinstance(dim, int) and dim != target
        for dim, target in zip(info.shape, EXPECTED)
    ):
        raise ValueError(f"Expected float32 NCHW {EXPECTED}, got {info.type} {info.shape}")


def preprocess(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (256, 256)).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def top_label(output):
    scores = np.asarray(output)
    if scores.shape not in ((len(LABELS),), (1, len(LABELS))):
        raise ValueError(f"Expected 7 classification scores, got {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("Invalid model output (NaN or infinity)")
    scores = scores.reshape(-1)
    index = int(scores.argmax())
    return LABELS[index], float(scores[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=HERE / "Strawberry_good.mp4")
    parser.add_argument("--model", type=Path, default=HERE / "strawberry_best.onnx")
    parser.add_argument("--headless", action="store_true", help="Skip the video window")
    parser.add_argument("--limit", type=int, default=0, help="Maximum frames (0 = all)")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    for path in (args.model, args.video):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1:
        parser.error("Expected exactly one image input")
    info = session.get_inputs()[0]
    validate_input(info)
    cap = cv2.VideoCapture(str(args.video))
    count = 0
    print("Experimental top label only. No healthy class. Scores are not diagnoses.")
    try:
        if not cap.isOpened():
            parser.error(f"Cannot open video: {args.video}")
        while not args.limit or count < args.limit:
            ok, frame = cap.read()
            if not ok:
                break
            result = session.run(None, {info.name: preprocess(frame)})[0]
            label, score = top_label(result)
            count += 1
            line = f"{label}  score {score:.3f}"
            print(f"{count:06d}  {line}")
            if args.headless:
                continue
            scale = min(0.85, frame.shape[1] / 660.0)
            cv2.putText(frame, line, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("MATA | Strawberry | No healthy class", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
        if count == 0:
            parser.error("No frames decoded. Check the video codec and file.")
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
