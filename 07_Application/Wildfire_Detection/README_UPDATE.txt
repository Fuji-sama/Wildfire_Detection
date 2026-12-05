Wildfire application update
============================

Files in this package:
- app.py
- video_processor.py

Grounding DINO is first in the model selector and is the default.
YOLOv8, MobileNetV3, and HOG + SVM remain separate selectable models.
The application does not expose or call an Ensemble.
Existing model.py and every checkpoint under models/ are left unchanged.

Install:
1. Close the running Streamlit app.
2. Make a backup copy of your current app.py and video_processor.py.
3. Copy these two replacement files into the project root, replacing those two files only.
4. Do not replace model.py, requirements.txt, or anything in models/.
5. From the activated project venv, run:
   streamlit run app.py

Video note:
Video analysis still samples frames at the selected interval (default 1 second).
The annotated MP4 is written at the video's original frame rate, holding the most
recent sampled-frame detections between inference frames. It does not run DINO
on every single video frame.

CSV note:
The bounding-box count column is now named detection_boxes instead of yolo_boxes,
because both Grounding DINO and YOLOv8 can produce boxes.
