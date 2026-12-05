from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

import cv2
import pandas as pd
from PIL import Image

from model import (
    ModelBundle,
    predict_yolo,
    predict_mobilenet,
    predict_hog,
    predict_grounding_dino,
    predict_ensemble,
)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
CSV_COLUMNS = [
    "frame_index",
    "timestamp_s",
    "timestamp",
    "smoke_score",
    "fire_score",
    "smoke_detected",
    "fire_detected",
    "prediction",
    "model",
    "detection_boxes",
]


class VideoError(RuntimeError):
    pass


class VideoInfo:
    def __init__(self, fps, frame_count, width, height, duration_s):
        self.fps = fps
        self.frame_count = frame_count
        self.width = width
        self.height = height
        self.duration_s = duration_s


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:05.2f}"


def open_video(path: str):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise VideoError("Video file is missing or empty.")
    if Path(path).suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoError("Supported formats: MP4, AVI, MOV, MKV.")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise VideoError(
            "Could not open this video. It may be corrupted or use an unsupported codec."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 1000:
        fps = 25.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    return cap, VideoInfo(fps, count, width, height, count / fps if count else 0.0)


def _predict(bundle: ModelBundle, image: Image.Image, model_name: str, confidence: float):
    if model_name == "Grounding DINO":
        return predict_grounding_dino(bundle, image, confidence)
    if model_name == "YOLOv8":
        return predict_yolo(bundle, image, confidence)
    if model_name == "MobileNetV3":
        return predict_mobilenet(bundle, image)
    if model_name == "HOG + SVM":
        return predict_hog(bundle, image)
    if model_name == "Four-model Ensemble":
        prediction, _individual = predict_ensemble(bundle, image, confidence)
        return prediction
    raise ValueError(f"Unsupported model selection: {model_name}")


def _draw_overlay(frame, boxes, timestamp_s, prediction_text=None):
    h, w = frame.shape[:2]
    thickness = max(2, round(w / 700))
    font_scale = max(0.55, w / 1500)

    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box["xyxy"]]
        x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
        color = (40, 70, 245) if box["class"] == "fire" else (0, 175, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = f'{box.get("source", "") + " " if box.get("source") else ""}{box["class"].upper()} {box["confidence"]:.0%}'
        text_y = max(24, y1 - 8)
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        cv2.rectangle(
            frame, (x1, max(0, text_y - th - 8)),
            (x1 + tw + 8, text_y + 4), color, -1
        )
        cv2.putText(
            frame, label, (x1 + 4, text_y), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (255, 255, 255), thickness, cv2.LINE_AA
        )

    cv2.putText(
        frame, f"Time: {format_timestamp(timestamp_s)}", (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
        thickness, cv2.LINE_AA
    )
    if prediction_text:
        cv2.putText(
            frame, prediction_text[:100], (18, 65),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
            thickness, cv2.LINE_AA
        )
    return frame


def analyze_video(
    path: str,
    bundle: ModelBundle,
    model_name: str = "Grounding DINO",
    interval_seconds: float = 1.0,
    max_frames: Optional[int] = None,
    yolo_conf: float = 0.25,
    progress_callback: Optional[Callable] = None,
    output_path: Optional[str] = None,
):
    """Analyse sampled frames and optionally write a full-length annotated MP4.

    Inference runs only on sampled frames. The latest detections are held on
    intervening frames in the exported video; those frames are not re-analysed.
    """
    if interval_seconds <= 0:
        raise VideoError("Sampling interval must be greater than zero.")

    cap, info = open_video(path)
    step = max(1, round(info.fps * interval_seconds))
    writer = None

    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            output_path, fourcc, info.fps, (info.width, info.height)
        )
        if not writer.isOpened():
            cap.release()
            raise VideoError(
                "Could not create the annotated MP4. Try another input video format."
            )

    rows = []
    frame_idx = 0
    current_boxes = []
    current_label = ""

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_s = frame_idx / info.fps
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                prediction = _predict(bundle, image, model_name, yolo_conf)
                current_boxes = prediction.boxes or []
                current_label = prediction.label

                rows.append({
                    "frame_index": frame_idx,
                    "timestamp_s": round(timestamp_s, 3),
                    "timestamp": format_timestamp(timestamp_s),
                    "smoke_score": prediction.probabilities["smoke"],
                    "fire_score": prediction.probabilities["fire"],
                    "smoke_detected": prediction.detections["smoke"],
                    "fire_detected": prediction.detections["fire"],
                    "prediction": prediction.label,
                    "model": prediction.model_name,
                    "detection_boxes": len(current_boxes),
                })

                if progress_callback:
                    fraction = (
                        min(1.0, (frame_idx + 1) / info.frame_count)
                        if info.frame_count else 0.0
                    )
                    progress_callback(fraction, len(rows))

                stop_after_write = bool(max_frames and len(rows) >= max_frames)
            else:
                stop_after_write = False

            if writer is not None:
                writer.write(
                    _draw_overlay(frame, current_boxes, timestamp_s, current_label)
                )

            if stop_after_write:
                break
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not rows:
        raise VideoError("No readable frames were found in this video.")

    if not info.frame_count:
        info.frame_count = frame_idx + 1
        info.duration_s = info.frame_count / info.fps

    return pd.DataFrame(rows, columns=CSV_COLUMNS), info


def summarize(df: pd.DataFrame):
    count = len(df)
    smoke = int(df.smoke_detected.sum())
    fire = int(df.fire_detected.sum())
    any_count = int((df.smoke_detected | df.fire_detected).sum())
    return {
        "total_frames": count,
        "smoke_frames": smoke,
        "fire_frames": fire,
        "detection_frames": any_count,
        "detection_pct": 100 * any_count / count if count else 0,
        "smoke_pct": 100 * smoke / count if count else 0,
        "fire_pct": 100 * fire / count if count else 0,
        "first_detection_s": (
            float(df.loc[df.smoke_detected | df.fire_detected, "timestamp_s"].min())
            if any_count else None
        ),
    }


def detection_segments(df: pd.DataFrame, column: str, interval_seconds: float):
    segments = []
    start = None
    previous = None

    for timestamp_s, detected in zip(df.timestamp_s, df[column]):
        if detected:
            if start is None:
                start = previous = timestamp_s
            elif timestamp_s - previous <= interval_seconds * 1.5:
                previous = timestamp_s
            else:
                segments.append((start, previous))
                start = previous = timestamp_s
        elif start is not None:
            segments.append((start, previous))
            start = previous = None

    if start is not None:
        segments.append((start, previous))
    return segments


def to_csv_bytes(df: pd.DataFrame):
    return df.to_csv(index=False).encode("utf-8")
