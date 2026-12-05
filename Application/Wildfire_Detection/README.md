# Wildfire Smoke & Fire Detection

## Folder layout

```text
Wildfire_Detection/
├── app.py
├── model.py
├── video_processor.py
├── requirements.txt
├── README.md
└── models/
    ├── best.pt
    ├── mobilenetv3_smoke_fire.pth
    └── hog_svm_multilabel.joblib
```

Copy your three checkpoint files into `models/` using exactly those filenames.

## Install and run

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Model outputs and interpretation

- **YOLOv8n** is the only model that localises objects. It draws rectangular bounding boxes around detected smoke/fire and reports each box confidence. Start with a confidence threshold of 0.25; lower it (for example 0.10–0.20) if it misses visible objects. A lower threshold can also increase false positives.
- **MobileNetV3-Small** classifies the whole image and reports class scores; it does not locate the fire.
- **HOG + OneVsRest LinearSVC** classifies the whole image. Its displayed sigmoid-transformed margin is a score, not a calibrated probability. HOG preprocessing matches the training notebook (OpenCV grayscale and INTER_AREA resize to 96x96).
- **Ensemble** uses a validation-fitted fusion model only if `models/ensemble_calibrator.joblib` exists. Otherwise it uses a transparent majority vote and displays vote counts, not misleading averaged percentages. The fallback is experimental and is not evidence of improved performance.

Video analysis samples frames at the selected interval and processes each sampled frame independently. The app also exports a full-length annotated MP4 at the source video's frame rate. YOLO bounding boxes from each sampled frame remain visible until the next sampled frame is analysed; therefore, boxes are refreshed at the selected sampling interval, not on every video frame. Select **YOLOv8** or **Ensemble** to include localisation boxes. MobileNetV3 and HOG + SVM are image-level classifiers and cannot draw object locations. This is not temporal modelling and is not a certified wildfire warning system.

## Validation-fitted ensemble (recommended before reporting results)

Without a calibrator, the app uses majority voting. To fit a fusion
model using your validation split, run from this folder:

```bash
python evaluate_ensemble.py --dataset "PATH_TO_DFire/data" --split val
```

Then restart Streamlit. The app detects `models/ensemble_calibrator.joblib` and
uses the validation-fitted logistic fusion model.

After finalizing the approach, evaluate once on the held-out test split:

```bash
python evaluate_ensemble.py --dataset "PATH_TO_DFire/data" --split test --evaluate-only
```

Do not fit/tune using the test split. Annotation-derived targets are image-level:
a class is positive if at least one corresponding YOLO annotation exists. Empty
label files are treated as absence, matching the dataset's current label convention.
