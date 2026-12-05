from __future__ import annotations
import os
import tempfile
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from model import (
    ROOT, YOLO_PATH, MOBILENET_PATH, HOG_PATH, GROUNDING_DINO_DIR, load_all_models, load_image,
    predict_yolo, predict_mobilenet, predict_hog, predict_grounding_dino, predict_ensemble,
    ImageLoadError
)
from video_processor import analyze_video, summarize, to_csv_bytes, format_timestamp, VideoError, SUPPORTED_VIDEO_EXTENSIONS

st.set_page_config(page_title="Wildfire Smoke & Fire Detection", page_icon="🔥", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1250px;padding-top:1.5rem}
.hero{background:linear-gradient(135deg,#1b2336,#11151f);border:1px solid #30394c;border-radius:16px;padding:1.4rem 1.8rem;margin-bottom:1rem}
.hero h1{font-size:1.65rem;margin:0}.hero p{color:#aab4c7;margin:.35rem 0 0}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading available models...")
def get_bundle():
    return load_all_models()

bundle = get_bundle()

def show_header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def show_prediction(pred):
    if pred.status == "none":
        st.success(pred.label)
    elif pred.status == "fire":
        st.error(pred.label)
    else:
        st.warning(pred.label)
    c1, c2 = st.columns(2)
    c1.metric("Smoke score", f'{pred.probabilities["smoke"]:.1%}', "Detected" if pred.detections["smoke"] else "Not detected")
    c2.metric("Fire score", f'{pred.probabilities["fire"]:.1%}', "Detected" if pred.detections["fire"] else "Not detected")
    st.caption(f"Model: {pred.model_name} | Decision threshold: {pred.threshold:.2f}")

#def model_status():
   # st.sidebar.subheader("Model availability")
    #tatuses = [
    #    ("YOLOv8", bundle.yolo, YOLO_PATH),
   #     ("MobileNetV3", bundle.mobilenet, MOBILENET_PATH),
    #    ("HOG + SVM", bundle.hog, HOG_PATH),
   #     ("Grounding DINO", bundle.grounding_dino, GROUNDING_DINO_DIR),
   # ]
   #    st.sidebar.success(f"{name}: loaded") if loaded is not None else st.sidebar.error(f"{name}: unavailable")
   #     if loaded is None and name in (bundle.errors or {}):
    #        st.sidebar.caption((bundle.errors[name])[:220])
    #st.sidebar.caption("Place checkpoints in the models/ folder.")

def choose_model():
    # Grounding DINO is the primary/default detector; the other checkpoints
    # remain available as independent models for comparison.
    options = []
    if bundle.grounding_dino is not None: options.append("Grounding DINO")
    if bundle.yolo is not None: options.append("YOLOv8")
    if bundle.mobilenet is not None: options.append("MobileNetV3")
    if bundle.hog is not None: options.append("HOG + SVM")
    if all((bundle.yolo, bundle.mobilenet, bundle.hog, bundle.grounding_dino)):
        options.append("Four-model Ensemble")
    else:
        missing = [
            name for name, loaded in [
                ("YOLOv8", bundle.yolo),
                ("MobileNetV3", bundle.mobilenet),
                ("HOG + SVM", bundle.hog),
                ("Grounding DINO", bundle.grounding_dino),
            ] if loaded is None
        ]
        st.caption("Four-model Ensemble unavailable until all checkpoints load. Missing: " + ", ".join(missing))
    return st.selectbox("Analysis model", options, index=0) if options else None

def draw_yolo_boxes(image, boxes):
    import cv2
    import numpy as np
    canvas = np.asarray(image.convert("RGB")).copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box["xyxy"]]
        color = (235, 75, 65) if box["class"] == "fire" else (245, 170, 45)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, image.width // 500))
        text = f'{box["class"].upper()} {box["confidence"]:.2f}'
        cv2.putText(canvas, text, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.55, image.width / 1800), color, 2, cv2.LINE_AA)
    return canvas

def page_image():
    show_header("Image Detection", "YOLOv8 and Grounding DINO localise smoke/fire with boxes; MobileNetV3 and HOG classify the whole image.")
    selected = choose_model()
    if selected is None:
        st.error("No model loaded. Check the Models folder and installation requirements.")
        return
    conf = st.slider("Detection confidence (lower = more detections)", 0.05, 0.90, 0.25, 0.05) if selected in ("YOLOv8", "Grounding DINO", "Four-model Ensemble") else 0.25
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        return
    try:
        image = load_image(uploaded)
        with st.spinner("Analysing image..."):
            if selected == "Grounding DINO":
                pred = predict_grounding_dino(bundle, image, conf)
            elif selected == "YOLOv8":
                pred = predict_yolo(bundle, image, conf)
            elif selected == "MobileNetV3":
                pred = predict_mobilenet(bundle, image)
            elif selected == "HOG + SVM":
                pred = predict_hog(bundle, image)
            elif selected == "Four-model Ensemble":
                pred, individual = predict_ensemble(bundle, image, conf)
            else:
                raise ValueError(f"Unsupported model selection: {selected}")
    except ImageLoadError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
        return

    left, right = st.columns([1.1, 1])
    with left:
        if pred.boxes:
            st.image(draw_yolo_boxes(image, pred.boxes),
                     caption=f"{pred.model_name} detections · {len(pred.boxes)} box(es) · {image.width} × {image.height}",
                     use_container_width=True)
            with st.expander("View original image"):
                st.image(image, use_container_width=True)
        else:
            st.image(image, caption=f"{uploaded.name} · {image.width} × {image.height}",
                     use_container_width=True)
            if selected in ("YOLOv8", "Grounding DINO"):
                st.warning(f"{selected} returned no boxes at confidence {conf:.2f}. Try a lower threshold such as 0.10–0.20.")
    with right:

        show_prediction(pred)
        if selected == "Four-model Ensemble":
            st.caption("Ensemble score = share of models voting positive (0%, 25%, 50%, 75%, 100%); it is not a calibrated probability.")
            with st.expander("Individual model votes"):
                vote_rows = []
                for model_name, model_pred in individual.items():
                    vote_rows.append({
                        "Model": model_name,
                        "Smoke score": f'{model_pred.probabilities["smoke"]:.1%}',
                        "Smoke vote": "Yes" if model_pred.detections["smoke"] else "No",
                        "Fire score": f'{model_pred.probabilities["fire"]:.1%}',
                        "Fire vote": "Yes" if model_pred.detections["fire"] else "No",
                    })
                st.dataframe(pd.DataFrame(vote_rows), hide_index=True, use_container_width=True)
            st.caption("Bounding boxes come from YOLOv8 and Grounding DINO; the two classifiers do not localise objects.")

        if pred.boxes:
            st.markdown(f"#### {pred.model_name} detections")
            st.dataframe(pd.DataFrame([
                {"Source": b.get("source", pred.model_name), "Class": b["class"],
                 "Confidence": f'{b["confidence"]:.1%}',
                 "Bounding box (x1, y1, x2, y2)": ", ".join(str(round(x, 1)) for x in b["xyxy"])}
                for b in pred.boxes
            ]), hide_index=True, use_container_width=True)
def page_video():
    show_header("Video Detection", "Analyse sampled frames and export an annotated video with detector smoke/fire boxes.")
    selected = choose_model()
    if selected is None:
        st.error("No models are loaded."); return
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded is None:
        return
    st.video(uploaded.getvalue())
    c1,c2,c3 = st.columns(3)
    interval = c1.slider("Sampling interval (seconds)",.25,10.0,1.0,.25)
    max_frames = c2.number_input("Maximum analysed frames (0 = unlimited)",0,100000,0,50)
    conf = c3.slider("Detection confidence",.05,.90,.25,.05) if selected in ("YOLOv8","Grounding DINO","Four-model Ensemble") else .25
    if selected in ("MobileNetV3", "HOG + SVM"):
        st.info("This standalone classifier analyses sampled frames but does not produce bounding boxes.")
    elif selected == "Four-model Ensemble":
        st.info("The ensemble combines all four model decisions. Boxes in the exported video come from YOLOv8 and Grounding DINO.")
    if st.button("Analyse video", type="primary"):
        input_tmp = output_tmp = None
        try:
            suffix = Path(uploaded.name).suffix.lower()
            with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as f:
                f.write(uploaded.getbuffer()); input_tmp=f.name
            with tempfile.NamedTemporaryFile(delete=False,suffix=".mp4") as f:
                output_tmp=f.name
            bar=st.progress(0.0)
            def progress(frac,n):
                bar.progress(min(1.0,frac),text=f"Analysed {n} sampled frames")
            with st.spinner("Analysing video and rendering annotated output..."):
                df,info=analyze_video(input_tmp,bundle,selected,float(interval),int(max_frames) or None,conf,progress,output_tmp)
            with open(output_tmp,"rb") as f:
                annotated_bytes=f.read()
            st.session_state["video_df"]=df
            st.session_state["video_annotated_bytes"]=annotated_bytes
            st.session_state["video_meta"]={"name":uploaded.name,"fps":info.fps,"width":info.width,"height":info.height,"duration":info.duration_s,"interval":interval,"model":selected,"conf":conf}
            st.success("Video analysis completed. The annotated video is ready.")
        except Exception as exc:
            st.error(f"Video analysis failed: {exc}")
        finally:
            for temp_path in (input_tmp, output_tmp):
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    df=st.session_state.get("video_df")
    meta=st.session_state.get("video_meta")
    if df is not None and meta and meta["name"]==uploaded.name and meta["model"]==selected:
        annotated_bytes=st.session_state.get("video_annotated_bytes")
        if annotated_bytes:
            st.markdown("### Annotated video")
            st.video(annotated_bytes)
            st.download_button(
                "Download annotated video (MP4)", annotated_bytes,
                file_name=f"{Path(uploaded.name).stem}_annotated.mp4", mime="video/mp4",
                type="primary"
            )
        stats=summarize(df)
        st.markdown("### Summary")
        a,b,c,d=st.columns(4)
        a.metric("Frames analysed",stats["total_frames"])
        b.metric("Frames with smoke",stats["smoke_frames"],f'{stats["smoke_pct"]:.1f}%')
        c.metric("Frames with fire",stats["fire_frames"],f'{stats["fire_pct"]:.1f}%')
        d.metric("Any detection",f'{stats["detection_pct"]:.1f}%')
        fig=go.Figure()
        fig.add_scatter(x=df.timestamp_s,y=df.smoke_score,mode="lines+markers",name="Smoke")
        fig.add_scatter(x=df.timestamp_s,y=df.fire_score,mode="lines+markers",name="Fire")
        fig.update_layout(title="Frame-level model scores",xaxis_title="Time (s)",yaxis_title="Model score (not area percentage)",yaxis_range=[0,1],height=350)
        st.plotly_chart(fig,use_container_width=True)
        first=stats["first_detection_s"]
        st.write("First detection:",format_timestamp(first) if first is not None else "No detections")
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button("Download CSV report",to_csv_bytes(df),file_name=f"{Path(uploaded.name).stem}_report.csv",mime="text/csv")

def page_info():
    show_header("Project Information","Early Wildfire Smoke and Fire Detection Using Deep Learning on Surveillance Images and Videos")
    st.markdown("""
### Models
- **YOLOv8n:** object detection; returns class confidence and bounding boxes.
- **Grounding DINO Tiny (fine-tuned on D-Fire):** text-conditioned object detection for smoke and fire; returns class confidence and bounding boxes.
- **MobileNetV3-Small:** image-level multi-label classifier; returns sigmoid scores for smoke and fire.
- **HOG + OneVsRest LinearSVC:** classical image-level multi-label baseline; returns SVM margins.

### Independent model selection and ensemble
Each model remains available independently. When all four checkpoints load, the Four-model Ensemble option combines YOLOv8, MobileNetV3, HOG + SVM, and Grounding DINO using strict majority voting (at least 3 of 4 votes per class). Its displayed score is the fraction of models voting positive, not a calibrated probability. YOLOv8 and Grounding DINO supply localisation boxes; the two classifiers supply image-level decisions.

### Video procedure
Frames are sampled at the selected interval (default 1 second) and processed independently. This is not temporal modelling and does not infer motion between frames.

### Ensemble evaluation
The evaluation script reports the ensemble and individual-model precision, recall, and F1 on a selected labelled split. The current fusion rule is hard majority voting; it is not stacking and does not train a meta-classifier.

### Research caution
This prototype is an experimental decision-support tool, not a certified wildfire warning system. False positives and missed detections are possible.
""")

with st.sidebar:
    st.title("🔥 Wildfire Detection")
    page=st.radio("Navigation",["Image Detection","Video Detection","Project Information"])
    #model_status()
if page=="Image Detection": page_image()
elif page=="Video Detection": page_video()
else: page_info()
