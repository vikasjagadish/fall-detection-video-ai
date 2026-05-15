"""Run fall detection on a local video file.

Usage:
    python detect_video.py --input test.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_YOLO_WEIGHTS = ROOT_DIR / "trained-models" / "yolo_model_best.pt"
DEFAULT_LSTM_WEIGHTS = ROOT_DIR / "trained-models" / "lstm_model_best.keras"
DEFAULT_SCALER = ROOT_DIR / "trained-models" / "scaler.joblib"
DEFAULT_OUTPUT = ROOT_DIR / "output_detected.mp4"

WINDOW = 30
STATIC_FEATURES = 64
TOTAL_FEATURES = 128
LABELS = {0: "no_fall", 1: "fall", 2: "attention"}
SUPPORTED_FORMATS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}

REQUIRED_PACKAGES = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "torch": "torch",
    "ultralytics": "ultralytics",
    "tensorflow": "tensorflow",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect human falls in a local video file and save an annotated MP4."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the local input video, for example: test.mp4",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Path for the processed output video. Default: output_detected.mp4",
    )
    parser.add_argument(
        "--yolo-weights",
        default=str(DEFAULT_YOLO_WEIGHTS),
        help="YOLO pose weights. Default: trained-models/yolo_model_best.pt",
    )
    parser.add_argument(
        "--lstm-weights",
        default=str(DEFAULT_LSTM_WEIGHTS),
        help="LSTM weights. Default: trained-models/lstm_model_best.keras",
    )
    parser.add_argument(
        "--scaler",
        default=str(DEFAULT_SCALER),
        help="Optional StandardScaler joblib file from training. Default: trained-models/scaler.joblib",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Process without opening the live OpenCV video window.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Do not automatically install missing Python packages.",
    )
    parser.add_argument(
        "--fall-threshold",
        type=float,
        default=0.50,
        help="Minimum LSTM confidence required to show FALL DETECTED. Default: 0.50",
    )
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def validate_input_path(input_path: Path) -> None:
    if not input_path.exists():
        fail(
            f"Input video not found: {input_path}\n"
            "Place the video in this folder or pass the full Windows path, for example:\n"
            r'  python detect_video.py --input "C:\Videos\test.mp4"'
        )
    if not input_path.is_file():
        fail(f"Input path is not a file: {input_path}")
    if input_path.suffix.lower() not in SUPPORTED_FORMATS:
        fail(
            f"Unsupported video format '{input_path.suffix}'. Supported formats: "
            f"{', '.join(sorted(SUPPORTED_FORMATS))}"
        )


def validate_model_paths(yolo_path: Path, lstm_path: Path) -> None:
    missing = []
    if not yolo_path.exists():
        missing.append(("YOLO pose weights", yolo_path))
    if not lstm_path.exists():
        missing.append(("LSTM classifier weights", lstm_path))

    if missing:
        details = "\n".join(f"  - {name}: {path}" for name, path in missing)
        fail(
            "Missing trained model file(s):\n"
            f"{details}\n\n"
            "Required files:\n"
            f"  - {DEFAULT_YOLO_WEIGHTS}\n"
            f"  - {DEFAULT_LSTM_WEIGHTS}\n"
            "Place the files in trained-models/ or pass --yolo-weights and --lstm-weights."
        )


def ensure_dependencies(skip_install: bool, scaler_path: Path) -> None:
    required = dict(REQUIRED_PACKAGES)
    if scaler_path.exists():
        required["joblib"] = "joblib"

    missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
    if not missing:
        return

    if skip_install:
        fail(
            "Missing Python package(s): "
            f"{', '.join(missing)}\n"
            "Run without --skip-install to install them automatically, or install them manually with pip."
        )

    print(f"Installing missing package(s): {', '.join(missing)}")
    command = [sys.executable, "-m", "pip", "install", *missing]
    try:
        subprocess.check_call(command)
    except subprocess.CalledProcessError as exc:
        fail(
            "Automatic dependency installation failed.\n"
            f"Command: {' '.join(command)}\n"
            "Install the packages manually, then run this command again.\n"
            f"Original error code: {exc.returncode}"
        )


def load_scaler(scaler_path: Path) -> Any | None:
    if not scaler_path.exists():
        print(
            "WARNING: trained-models/scaler.joblib was not found. "
            "Continuing without feature scaling, but accuracy may be lower.\n"
            f"For best results, place the training scaler at: {scaler_path}"
        )
        return None

    import joblib

    return joblib.load(scaler_path)


def extract_box_features(box: Any, np: Any) -> Any:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2
    y_center = y1 + height / 2
    area = width * height
    aspect_ratio = width / height if height != 0 else 0
    return np.array(
        [x1, y1, x2, y2, x_center, y_center, width, height, area, aspect_ratio],
        dtype=np.float32,
    )


def normalize_box_features(features: Any, frame_shape: tuple[int, int, int], np: Any) -> Any:
    frame_height, frame_width = frame_shape[:2]
    max_area = frame_width * frame_height
    return np.array(
        [
            features[0] / frame_width,
            features[1] / frame_height,
            features[2] / frame_width,
            features[3] / frame_height,
            features[4] / frame_width,
            features[5] / frame_height,
            features[6] / frame_width,
            features[7] / frame_height,
            features[8] / max_area,
            features[9],
        ],
        dtype=np.float32,
    )


def extract_pose_features(pose_data: Any, frame_shape: tuple[int, int, int], np: Any) -> Any:
    frame_height, frame_width = frame_shape[:2]
    keypoints: list[float] = []

    if pose_data is not None and len(pose_data) > 0:
        for x, y, confidence in pose_data:
            keypoints.extend([x / frame_width, y / frame_height, confidence])

    pose_features = np.array(keypoints, dtype=np.float32)
    expected_pose_features = STATIC_FEATURES - 10
    if pose_features.size < expected_pose_features:
        pose_features = np.pad(
            pose_features,
            (0, expected_pose_features - pose_features.size),
            mode="constant",
        )
    elif pose_features.size > expected_pose_features:
        pose_features = pose_features[:expected_pose_features]

    return pose_features.astype(np.float32)


def diff_features(current: Any, previous: Any, np: Any) -> Any:
    if previous is None or previous.shape != current.shape:
        return np.zeros_like(current, dtype=np.float32)
    return (current - previous).astype(np.float32)


def build_feature_vector(box: Any, keypoints: Any, frame_shape: tuple[int, int, int], previous: Any, np: Any) -> Any:
    box_features = extract_box_features(box, np)
    normalized_box = normalize_box_features(box_features, frame_shape, np)
    pose_features = extract_pose_features(keypoints, frame_shape, np)
    static_features = np.concatenate([normalized_box, pose_features]).astype(np.float32)

    if static_features.size != STATIC_FEATURES:
        fail(f"Internal feature error: expected {STATIC_FEATURES} static features, got {static_features.size}.")

    velocity_features = diff_features(static_features, previous, np)
    all_features = np.concatenate([static_features, velocity_features]).astype(np.float32)

    if all_features.size != TOTAL_FEATURES:
        fail(f"Internal feature error: expected {TOTAL_FEATURES} features, got {all_features.size}.")

    return static_features, all_features


def draw_status(
    frame: Any,
    cv2: Any,
    frame_number: int,
    fps: float,
    fall_seen: bool,
    message: str,
    confidence: float | None,
) -> None:
    timestamp = frame_number / fps if fps > 0 else 0.0
    color = (0, 0, 255) if fall_seen else (255, 255, 255)
    status = "FALL DETECTED" if fall_seen else message
    confidence_text = f" | confidence: {confidence:.2f}" if confidence is not None else ""
    text = f"{status}{confidence_text} | frame: {frame_number} | time: {timestamp:.2f}s"

    cv2.rectangle(frame, (8, 8), (min(frame.shape[1] - 8, 760), 45), (0, 0, 0), -1)
    cv2.putText(frame, text, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)


def process_video(args: argparse.Namespace) -> None:
    import cv2
    import numpy as np
    import torch
    from tensorflow.keras.models import load_model
    from ultralytics import YOLO

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    yolo_path = Path(args.yolo_weights).expanduser().resolve()
    lstm_path = Path(args.lstm_weights).expanduser().resolve()
    scaler_path = Path(args.scaler).expanduser().resolve()

    validate_input_path(input_path)
    validate_model_paths(yolo_path, lstm_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device.upper()}")
    if device == "cuda":
        print(f"CUDA GPU: {torch.cuda.get_device_name(0)}")

    scaler = load_scaler(scaler_path)
    model_yolo = YOLO(str(yolo_path))
    model_lstm = load_model(str(lstm_path), compile=False)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        fail(f"OpenCV could not open the video. The file may be corrupt or unsupported: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 30.0
        print("WARNING: Could not read video FPS. Using 30 FPS for timestamps and output.")
    if width <= 0 or height <= 0:
        fail("OpenCV opened the video but could not read valid frame dimensions.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        fail(f"Could not create output video writer: {output_path}")

    window_name = "Fall Detection - Video File"
    if not args.no_display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    sequences_by_id: dict[int, list[Any]] = defaultdict(list)
    previous_features_by_id: dict[int, Any] = {}
    predictions_by_id: dict[int, tuple[int, float]] = {}

    frame_number = 0
    fall_count = 0
    print(f"Processing: {input_path}")
    print(f"Saving to: {output_path}")
    print("Press q in the video window to stop early.")

    try:
        while True:
            valid, frame = cap.read()
            if not valid:
                break

            frame_number += 1
            annotated = frame.copy()
            fall_seen_this_frame = False
            highest_fall_confidence: float | None = None

            results = model_yolo.track(frame, persist=True, verbose=False, device=device)
            result = results[0] if results else None

            if (
                result is not None
                and result.boxes is not None
                and len(result.boxes) > 0
                and result.keypoints is not None
            ):
                boxes = result.boxes.xyxy.cpu().numpy()
                keypoints = result.keypoints.data.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else np.ones(len(boxes))
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.cpu().numpy().astype(int)
                else:
                    track_ids = np.arange(len(boxes), dtype=int)

                for box, kp, track_id, detection_confidence in zip(boxes, keypoints, track_ids, confidences):
                    previous = previous_features_by_id.get(int(track_id))
                    static_features, all_features = build_feature_vector(box, kp, frame.shape, previous, np)
                    previous_features_by_id[int(track_id)] = static_features.copy()

                    sequence = sequences_by_id[int(track_id)]
                    sequence.append(all_features)
                    if len(sequence) > WINDOW:
                        sequence.pop(0)

                    has_lstm_prediction = False
                    if len(sequence) == WINDOW:
                        input_sequence = np.array(sequence, dtype=np.float32)
                        if scaler is not None:
                            input_sequence = scaler.transform(input_sequence)
                        prediction = model_lstm.predict(np.expand_dims(input_sequence, axis=0), verbose=0)
                        class_id = int(np.argmax(prediction[0]))
                        confidence = float(prediction[0][class_id])
                        predictions_by_id[int(track_id)] = (class_id, confidence)
                        has_lstm_prediction = True

                    prediction_pair = predictions_by_id.get(int(track_id))
                    if prediction_pair is None:
                        label = "warming_up"
                        confidence = float(detection_confidence)
                    else:
                        class_id, confidence = prediction_pair
                        label = LABELS.get(class_id, "unknown")

                    is_fall = label == "fall" and confidence >= args.fall_threshold
                    color = (0, 0, 255) if is_fall else (0, 255, 255) if label == "attention" else (0, 255, 0)

                    if is_fall:
                        fall_seen_this_frame = True
                        highest_fall_confidence = max(highest_fall_confidence or 0.0, confidence)

                    x1, y1, x2, y2 = box.astype(int)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width - 1, x2), min(height - 1, y2)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                    if label == "warming_up":
                        box_text = f"ID {int(track_id)} person det {confidence:.2f} warmup {len(sequence)}/{WINDOW}"
                    else:
                        box_label = "FALL DETECTED" if is_fall else label
                        suffix = " new" if has_lstm_prediction else ""
                        box_text = f"ID {int(track_id)} {box_label} {confidence:.2f}{suffix}"
                    text_y = max(24, y1 - 10)
                    cv2.putText(
                        annotated,
                        box_text,
                        (x1, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            if fall_seen_this_frame:
                fall_count += 1

            draw_status(
                annotated,
                cv2,
                frame_number,
                fps,
                fall_seen_this_frame,
                "processing",
                highest_fall_confidence,
            )
            writer.write(annotated)

            if not args.no_display:
                cv2.imshow(window_name, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped early by user.")
                    break

            if total_frames > 0 and frame_number % max(1, total_frames // 10) == 0:
                percent = (frame_number / total_frames) * 100
                print(f"Processed {percent:.0f}% ({frame_number}/{total_frames})")

    finally:
        cap.release()
        writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"Done. Frames processed: {frame_number}. Frames with fall alert: {fall_count}.")
    print(f"Output video: {output_path}")


def main() -> None:
    args = parse_args()

    input_path = Path(args.input).expanduser().resolve()
    yolo_path = Path(args.yolo_weights).expanduser().resolve()
    lstm_path = Path(args.lstm_weights).expanduser().resolve()
    scaler_path = Path(args.scaler).expanduser().resolve()

    validate_input_path(input_path)
    validate_model_paths(yolo_path, lstm_path)
    ensure_dependencies(args.skip_install, scaler_path)
    process_video(args)


if __name__ == "__main__":
    main()
