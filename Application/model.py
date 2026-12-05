from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.feature import hog as skimage_hog
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
YOLO_PATH = MODEL_DIR / "best.pt"
MOBILENET_PATH = MODEL_DIR / "mobilenetv3_smoke_fire.pth"
HOG_PATH = MODEL_DIR / "hog_svm_multilabel.joblib"
GROUNDING_DINO_DIR = MODEL_DIR / "GroundingDINO_DFire"
CLASSES = ("smoke", "fire")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ModelLoadError(RuntimeError):
    pass


class ImageLoadError(RuntimeError):
    pass


@dataclass
class Prediction:
    model_name: str
    probabilities: dict[str, float]
    detections: dict[str, bool]
    threshold: float
    label: str
    status: str
    boxes: list[dict]


@dataclass
class ModelBundle:
    yolo: Any = None
    mobilenet: Any = None
    mobilenet_device: Any = None
    mobilenet_transform: Any = None
    mobilenet_threshold: float = 0.5
    hog: Any = None
    grounding_dino: Any = None
    grounding_dino_processor: Any = None
    grounding_dino_device: Any = None
    errors: dict | None = None


def load_image(file_or_path) -> Image.Image:
    name = getattr(file_or_path, "name", str(file_or_path))
    suffix = Path(name).suffix.lower()
    if suffix and suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        raise ImageLoadError("Please upload a JPG, JPEG, PNG, BMP or WEBP image.")
    try:
        im = Image.open(file_or_path)
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")
    except Exception as exc:
        raise ImageLoadError(f"Could not read image: {exc}") from exc


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_all_models() -> ModelBundle:
    """Load available checkpoints independently; one missing model does not block others."""
    bundle = ModelBundle(errors={})

    # YOLOv8 detector
    try:
        if not YOLO_PATH.is_file():
            raise FileNotFoundError(f"Missing {YOLO_PATH.name}")
        from ultralytics import YOLO
        bundle.yolo = YOLO(str(YOLO_PATH))
    except Exception as exc:
        bundle.errors["YOLOv8"] = str(exc)

    # MobileNetV3 multi-label classifier
    try:
        if not MOBILENET_PATH.is_file():
            raise FileNotFoundError(f"Missing {MOBILENET_PATH.name}")
        device = _device()
        checkpoint = torch.load(str(MOBILENET_PATH), map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Expected checkpoint containing model_state_dict.")
        class_names = [str(x).lower() for x in checkpoint.get("class_names", ["smoke", "fire"])]
        if set(class_names) != {"smoke", "fire"}:
            raise ValueError(f"Unexpected MobileNet classes: {class_names}")
        net = models.mobilenet_v3_small(weights=None, num_classes=len(class_names))
        net.load_state_dict(checkpoint["model_state_dict"], strict=True)
        net.to(device).eval()
        image_size = int(checkpoint.get("image_size", 224))
        bundle.mobilenet = (net, class_names)
        bundle.mobilenet_device = device
        bundle.mobilenet_threshold = float(checkpoint.get("threshold", 0.5))
        bundle.mobilenet_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    except Exception as exc:
        bundle.errors["MobileNetV3"] = str(exc)

    # Grounding DINO fine-tuned on D-Fire. Load from the complete local
    # Hugging Face directory (config, weights, and processor/tokenizer files).
    try:
        required_files = ["config.json", "model.safetensors"]
        missing = [name for name in required_files if not (GROUNDING_DINO_DIR / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {', '.join(missing)} in {GROUNDING_DINO_DIR}. "
                "Copy the complete GroundingDINO_DFire checkpoint folder here."
            )
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        device = _device()
        processor = AutoProcessor.from_pretrained(
            str(GROUNDING_DINO_DIR), local_files_only=True
        )
        # Match the input resizing used by the fine-tuning notebook.
        processor.image_processor.size = {
            "shortest_edge": 480,
            "longest_edge": 800,
        }
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(GROUNDING_DINO_DIR), local_files_only=True
        ).to(device).eval()
        bundle.grounding_dino = detector
        bundle.grounding_dino_processor = processor
        bundle.grounding_dino_device = device
    except Exception as exc:
        bundle.errors["Grounding DINO"] = str(exc)

    # HOG + OneVsRest LinearSVC
    try:
        if not HOG_PATH.is_file():
            raise FileNotFoundError(f"Missing {HOG_PATH.name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle.hog = joblib.load(HOG_PATH)
        if not hasattr(bundle.hog, "decision_function"):
            raise ValueError("The HOG checkpoint has no decision_function.")
    except Exception as exc:
        bundle.errors["HOG + SVM"] = str(exc)

    return bundle


def _finalize(name: str, probs: dict[str, float], threshold: float, boxes=None) -> Prediction:
    probs = {k: float(np.clip(v, 0.0, 1.0)) for k, v in probs.items()}
    detections = {c: probs.get(c, 0.0) >= threshold for c in CLASSES}
    smoke, fire = detections["smoke"], detections["fire"]
    if smoke and fire:
        label, status = "Smoke and fire detected", "both"
    elif fire:
        label, status = "Fire detected", "fire"
    elif smoke:
        label, status = "Smoke detected", "smoke"
    else:
        label, status = "No smoke or fire detected", "none"
    return Prediction(name, probs, detections, threshold, label, status, boxes or [])


def predict_yolo(bundle: ModelBundle, image: Image.Image, threshold: float = 0.25) -> Prediction:
    if bundle.yolo is None:
        raise RuntimeError(bundle.errors.get("YOLOv8", "YOLOv8 is unavailable"))
    result = bundle.yolo.predict(source=np.asarray(image.convert("RGB")), conf=threshold, verbose=False)[0]
    probs = {"smoke": 0.0, "fire": 0.0}
    boxes = []
    names = result.names
    if result.boxes is not None:
        for b in result.boxes:
            cls_id = int(b.cls.item())
            cls_name = str(names.get(cls_id, cls_id)).lower()
            if cls_name not in probs:
                continue
            conf = float(b.conf.item())
            probs[cls_name] = max(probs[cls_name], conf)
            xyxy = [float(v) for v in b.xyxy[0].tolist()]
            boxes.append({"class": cls_name, "confidence": conf, "xyxy": xyxy})
    return _finalize("YOLOv8", probs, threshold, boxes)


def predict_mobilenet(bundle: ModelBundle, image: Image.Image) -> Prediction:
    if bundle.mobilenet is None:
        raise RuntimeError(bundle.errors.get("MobileNetV3", "MobileNetV3 is unavailable"))
    net, class_names = bundle.mobilenet
    tensor = bundle.mobilenet_transform(image.convert("RGB")).unsqueeze(0).to(bundle.mobilenet_device)
    with torch.inference_mode():
        logits = net(tensor)
        values = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy()
    probs = {name: float(values[i]) for i, name in enumerate(class_names)}
    return _finalize("MobileNetV3", probs, bundle.mobilenet_threshold)


def _hog_features(image: Image.Image) -> np.ndarray:
    # Match the original training notebook exactly: RGB image -> OpenCV grayscale,
    # resize to 96x96 with INTER_AREA, then HOG.
    import cv2
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    features = skimage_hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32).reshape(1, -1)


def predict_hog(bundle: ModelBundle, image: Image.Image, threshold: float = 0.5) -> Prediction:
    if bundle.hog is None:
        raise RuntimeError(bundle.errors.get("HOG + SVM", "HOG + SVM is unavailable"))
    features = _hog_features(image)
    margins = np.asarray(bundle.hog.decision_function(features))
    if margins.ndim == 1:
        margins = margins.reshape(1, -1)
    # A sigmoid maps SVM margins to a bounded display score; it is NOT a calibrated probability.
    margins = np.clip(margins[0], -30, 30)
    scores = 1.0 / (1.0 + np.exp(-margins))
    probs = {"smoke": float(scores[0]), "fire": float(scores[1])}
    return _finalize("HOG + SVM (margin score)", probs, threshold)


def predict_grounding_dino(
    bundle: ModelBundle, image: Image.Image, threshold: float = 0.25
) -> Prediction:
    """Run the fine-tuned D-Fire Grounding DINO checkpoint on one RGB image."""
    if bundle.grounding_dino is None or bundle.grounding_dino_processor is None:
        raise RuntimeError(bundle.errors.get("Grounding DINO", "Grounding DINO is unavailable"))

    rgb_image = image.convert("RGB")
    # Match the notebook's held-out evaluation prompt and class names.
    encoded = bundle.grounding_dino_processor(
        images=rgb_image,
        text=[["smoke", "fire"]],
        return_tensors="pt",
    ).to(bundle.grounding_dino_device)

    with torch.inference_mode():
        outputs = bundle.grounding_dino(**encoded)

    detections = bundle.grounding_dino_processor.post_process_grounded_object_detection(
        outputs,
        encoded.input_ids,
        threshold=float(threshold),
        text_threshold=float(threshold),
        target_sizes=[(rgb_image.height, rgb_image.width)],
    )[0]

    probabilities = {"smoke": 0.0, "fire": 0.0}
    boxes = []
    for box, score, text_label in zip(
        detections["boxes"].detach().cpu().tolist(),
        detections["scores"].detach().cpu().tolist(),
        detections.get("text_labels", []),
    ):
        label_text = str(text_label).lower()
        if "smoke" in label_text:
            class_name = "smoke"
        elif "fire" in label_text:
            class_name = "fire"
        else:
            continue
        confidence = float(score)
        probabilities[class_name] = max(probabilities[class_name], confidence)
        boxes.append({
            "class": class_name,
            "confidence": confidence,
            "xyxy": [float(value) for value in box],
        })

    return _finalize("Grounding DINO", probabilities, threshold, boxes)


def predict_ensemble(
    bundle: ModelBundle,
    image: Image.Image,
    detection_threshold: float = 0.25,
) -> tuple[Prediction, dict[str, Prediction]]:
    """Four-model majority vote: YOLOv8, MobileNetV3, HOG-SVM, and Grounding DINO.

    Each model contributes one binary vote per class. The displayed ensemble
    score is the fraction of models voting positive (not a calibrated probability).
    Bounding boxes are retained from both object detectors.
    """
    required = {
        "YOLOv8": bundle.yolo,
        "MobileNetV3": bundle.mobilenet,
        "HOG + SVM": bundle.hog,
        "Grounding DINO": bundle.grounding_dino,
    }
    unavailable = [name for name, model in required.items() if model is None]
    if unavailable:
        details = "; ".join(
            f"{name}: {(bundle.errors or {}).get(name, 'not loaded')}"
            for name in unavailable
        )
        raise RuntimeError(
            "The four-model ensemble requires all four models. Unavailable: "
            + details
        )

    individual = {
        "YOLOv8": predict_yolo(bundle, image, detection_threshold),
        "MobileNetV3": predict_mobilenet(bundle, image),
        "HOG + SVM": predict_hog(bundle, image),
        "Grounding DINO": predict_grounding_dino(bundle, image, detection_threshold),
    }

    n_models = len(individual)
    vote_counts = {
        cls: sum(int(pred.detections[cls]) for pred in individual.values())
        for cls in CLASSES
    }
    combined = {cls: vote_counts[cls] / n_models for cls in CLASSES}
    # Strict majority: 3 or 4 positive votes out of 4.
    ensemble = _finalize("Four-model Ensemble (majority vote)", combined, 0.500001)

    # Keep all detector boxes and annotate their source for traceability.
    ensemble.boxes = []
    for model_name in ("Grounding DINO", "YOLOv8"):
        for box in individual[model_name].boxes:
            ensemble.boxes.append({**box, "source": model_name})
    return ensemble, individual
