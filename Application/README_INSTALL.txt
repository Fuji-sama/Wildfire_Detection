GROUNDING DINO APP INTEGRATION

This update adds the locally fine-tuned Grounding DINO model to the existing Streamlit app.

FILES IN THIS PACKAGE
- app.py
- model.py
- video_processor.py
- requirements.txt

INSTALL
1. Close the running Streamlit app.
2. Make a backup copy of your current app.py, model.py, video_processor.py, and requirements.txt.
3. Copy the four replacement files from this package into the same application folder that contains your current app.py.
4. Do not replace or move the models folder.
5. Confirm this checkpoint folder exists:
   models/GroundingDINO_DFire/
   It should contain the fine-tuned Hugging Face model files, including config.json and model.safetensors, plus the processor/tokenizer files.
6. Keep evaluate_ensemble.py unchanged. The existing ensemble remains based on YOLOv8, MobileNetV3, and HOG + SVM; Grounding DINO is available as a separate detector.
7. Install the updated requirements in the same Python environment used to run Streamlit:
   pip install -r requirements.txt
8. Start the app using your usual CMD command.

IMPLEMENTATION NOTES
- The inference prompt, class order, processor resizing (short edge 480, long edge 800), and post-processing call follow the supplied Grounding_DINO_DFire_AUTO_DEVICE_FIXED.ipynb held-out evaluation cell.
- Grounding DINO uses the confidence slider for both box threshold and text threshold, as in the notebook's evaluation call.
- The model loads from the local models/GroundingDINO_DFire folder; no Hugging Face download is needed at runtime.
- Grounding DINO is not silently added to the existing ensemble.
