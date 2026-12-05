"""Evaluate the four-model majority-vote ensemble on a labelled D-Fire split.

Example:
python evaluate_ensemble.py --dataset "PATH_TO_DFIRE_DATA" --split test

Expected layout: DATA/{val,test}/images and DATA/{val,test}/labels.
YOLO label IDs: 0=smoke, 1=fire.

This is a deterministic hard-voting ensemble, not a trained stacking model.
The script does not fit on the test set or save a calibrator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score

from model import (
    ROOT, CLASSES, load_all_models, predict_yolo, predict_mobilenet,
    predict_hog, predict_grounding_dino,
)

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAMES = ["YOLOv8", "MobileNetV3", "HOG + SVM", "Grounding DINO"]


def image_targets(label_path: Path) -> dict[str, int]:
    target = {"smoke": 0, "fire": 0}
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            if class_id == 0:
                target["smoke"] = 1
            elif class_id == 1:
                target["fire"] = 1
    return target


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    report = {}
    for index, class_name in enumerate(CLASSES):
        report[class_name] = {
            "precision": float(precision_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "recall": float(recall_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "f1": float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0)),
        }
    report["macro_f1"] = float(np.mean([report[c]["f1"] for c in CLASSES]))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="D-Fire directory containing val/test folders")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="Optional image limit for a quick test")
    parser.add_argument("--det-threshold", type=float, default=0.25,
                        help="Confidence threshold for YOLOv8 and Grounding DINO")
    args = parser.parse_args()

    data_dir = Path(args.dataset)
    images_dir = data_dir / args.split / "images"
    labels_dir = data_dir / args.split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise SystemExit(f"Expected folders: {images_dir} and {labels_dir}")

    bundle = load_all_models()
    missing = [
        name for name, loaded in [
            ("YOLOv8", bundle.yolo),
            ("MobileNetV3", bundle.mobilenet),
            ("HOG + SVM", bundle.hog),
            ("Grounding DINO", bundle.grounding_dino),
        ] if loaded is None
    ]
    if missing:
        raise SystemExit(
            "All four models are required. Unavailable: " + ", ".join(missing)
            + "\\nLoad errors: " + json.dumps(bundle.errors or {}, indent=2)
        )

    image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in EXTS)
    if args.limit:
        image_files = image_files[:args.limit]
    if not image_files:
        raise SystemExit("No images found.")

    targets = []
    model_predictions = {name: [] for name in MODEL_NAMES}
    ensemble_predictions = []

    for index, image_path in enumerate(image_files, 1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        predictions = {
            "YOLOv8": predict_yolo(bundle, image, args.det_threshold),
            "MobileNetV3": predict_mobilenet(bundle, image),
            "HOG + SVM": predict_hog(bundle, image),
            "Grounding DINO": predict_grounding_dino(bundle, image, args.det_threshold),
        }
        for name in MODEL_NAMES:
            model_predictions[name].append(
                [int(predictions[name].detections[c]) for c in CLASSES]
            )

        # Strict majority: at least 3 of the 4 models vote positive.
        ensemble_predictions.append([
            int(sum(predictions[name].detections[c] for name in MODEL_NAMES) >= 3)
            for c in CLASSES
        ])
        targets.append([
            image_targets(labels_dir / f"{image_path.stem}.txt")[c]
            for c in CLASSES
        ])

        if index % 50 == 0 or index == len(image_files):
            print(f"Processed {index}/{len(image_files)}")

    y_true = np.asarray(targets, dtype=int)
    results = {
        "split": args.split,
        "images": len(image_files),
        "method": "four-model hard majority vote (>=3 of 4)",
        "detector_confidence_threshold": args.det_threshold,
        "ensemble": score_predictions(y_true, np.asarray(ensemble_predictions, dtype=int)),
        "individual_models": {
            name: score_predictions(y_true, np.asarray(preds, dtype=int))
            for name, preds in model_predictions.items()
        },
    }

    output_path = ROOT / f"ensemble_{args.split}_metrics.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    main()
