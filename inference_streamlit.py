#!/usr/bin/env python3
"""
Streamlit App for YOLO Inference Testing
Upload images/videos, select a model, and get performance insights.
"""

import streamlit as st
from pathlib import Path
import tempfile
import shutil
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Page config
st.set_page_config(
    page_title="YOLO Inference Testing",
    page_icon="🔍",
    layout="wide",
)

# Default paths
SCRIPT_DIR = Path(__file__).parent

# Sidebar for inputs
st.sidebar.header("⚙️ Inference Settings")

# Model selection
model_source = st.sidebar.radio("Model Source", options=["Path", "Upload"], index=0)

if model_source == "Path":
    model_path = st.sidebar.text_input(
        "Model Path",
        value=str(SCRIPT_DIR / "v8" / "runs" / "detect" / "person_detection" / "weights" / "best.pt"),
        help="Path to .pt model file"
    )
else:
    uploaded_model = st.sidebar.file_uploader("Upload Model (.pt)", type=["pt"])
    if uploaded_model:
        temp_model = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
        temp_model.write(uploaded_model.read())
        temp_model.close()
        model_path = temp_model.name
    else:
        model_path = None

# Inference parameters
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
iou_threshold = st.sidebar.slider("IoU Threshold", 0.0, 1.0, 0.45, 0.05)
video_fps_override = st.sidebar.number_input("Video FPS (0 = auto from metadata)", min_value=0.0, value=0.0, step=1.0,
    help="Set to 0 to use metadata FPS, or specify manual FPS if detection timing is inaccurate")

# Device selection
try:
    import torch
    if torch.cuda.is_available():
        device_options = ["0", "cpu"]
        default_device = "0"
        gpu_name = torch.cuda.get_device_name(0)
        st.sidebar.success(f"🎮 GPU: {gpu_name}")
    else:
        device_options = ["cpu"]
        default_device = "cpu"
        st.sidebar.warning("⚠️ GPU not available, using CPU")
except ImportError:
    device_options = ["cpu"]
    default_device = "cpu"

device = st.sidebar.selectbox("Device", options=device_options, index=0 if default_device == "0" else 0)

# Mode selection
mode = st.sidebar.radio("Inference Mode", options=["Image Upload", "Video Upload"], index=0)

# Main content
st.title("🔍 YOLO Inference Testing")
st.markdown("---")

# Load model
@st.cache_resource
def load_model(model_path, device):
    from ultralytics import YOLO
    return YOLO(model_path)

if model_path and Path(model_path).exists():
    with st.spinner("Loading model..."):
        model = load_model(model_path, device)
    st.sidebar.success(f"✅ Model loaded: {Path(model_path).name}")
else:
    st.warning("⚠️ Please provide a valid model path or upload a model.")
    st.stop()

# Image Inference
if mode == "Image Upload":
    st.subheader("📷 Image Upload")
    uploaded_images = st.file_uploader(
        "Upload Images",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        help="Upload one or more images for inference"
    )

    if uploaded_images:
        temp_dir = tempfile.mkdtemp()
        image_paths = []

        for uploaded_image in uploaded_images:
            temp_path = Path(temp_dir) / uploaded_image.name
            with open(temp_path, "wb") as f:
                f.write(uploaded_image.read())
            image_paths.append(str(temp_path))

        if st.button("🚀 Run Inference", type="primary"):
            with st.spinner("Running inference..."):
                start_time = time.time()
                results = model.predict(
                    source=image_paths,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    device=device,
                    save=False,
                    verbose=False
                )
                total_time = time.time() - start_time

            st.success(f"✅ Inference completed in {total_time:.2f}s ({total_time/len(image_paths):.3f}s per image)")

            st.subheader("📊 Performance Insights")

            all_detections = []
            total_detections = 0
            confidences = []

            for result in results:
                num_detections = len(result.boxes) if result.boxes is not None else 0
                total_detections += num_detections
                if result.boxes is not None and len(result.boxes) > 0:
                    confs = result.boxes.conf.cpu().numpy()
                    confidences.extend(confs)
                all_detections.append({
                    "image": Path(result.path).name,
                    "detections": num_detections,
                    "avg_confidence": float(np.mean(confs)) if len(confs) > 0 else 0.0
                })

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Images", len(image_paths))
            col2.metric("Total Detections", total_detections)
            col3.metric("Avg Time/Image", f"{total_time/len(image_paths):.3f}s")
            col4.metric("Avg Confidence", f"{np.mean(confidences):.3f}" if confidences else "N/A")

            if all_detections:
                df_detections = pd.DataFrame(all_detections)
                st.subheader("Detection per Image")
                st.bar_chart(df_detections.set_index("image")["detections"])

            if confidences:
                st.subheader("Confidence Distribution")
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.hist(confidences, bins=20, alpha=0.7, color='blue', edgecolor='black')
                ax.set_xlabel("Confidence")
                ax.set_ylabel("Frequency")
                ax.set_title("Confidence Score Distribution")
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
                plt.close()

            st.subheader("🖼️ Annotated Images")
            cols = st.columns(3)
            for idx, result in enumerate(results):
                with cols[idx % 3]:
                    annotated_img = result.plot()
                    annotated_img_rgb = annotated_img[..., ::-1]
                    st.image(annotated_img_rgb, caption=Path(result.path).name, use_container_width=True)

            shutil.rmtree(temp_dir)

# Video Inference
else:
    st.subheader("🎥 Video Upload")
    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov"],
        help="Upload a video for inference"
    )

    if uploaded_video:
        temp_dir = tempfile.mkdtemp()
        temp_video_path = Path(temp_dir) / uploaded_video.name
        with open(temp_video_path, "wb") as f:
            f.write(uploaded_video.read())

        if st.button("🚀 Run Inference", type="primary"):
            import cv2

            with st.spinner("Processing video... This may take a while."):
                start_time = time.time()

                cap = cv2.VideoCapture(str(temp_video_path))
                if not cap.isOpened():
                    st.error("❌ Failed to open input video")
                    st.stop()

                # Read metadata
                fps_metadata = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()

                # Get video duration using ffprobe (more reliable than metadata)
                video_duration = 0
                try:
                    import subprocess
                    result = subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1", str(temp_video_path)],
                        capture_output=True, text=True, check=True
                    )
                    video_duration = float(result.stdout.strip())
                except:
                    video_duration = 0

                output_video_path = Path(temp_dir) / "annotated_raw.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(str(output_video_path), fourcc, fps_metadata, (width, height))

                frame_detections = []
                frame_count = 0

                results = model.predict(
                    source=str(temp_video_path),
                    conf=conf_threshold,
                    iou=iou_threshold,
                    device=device,
                    stream=True,
                    verbose=False
                )

                for result in results:
                    annotated_frame = result.plot()
                    out.write(annotated_frame)
                    num_detections = len(result.boxes) if result.boxes is not None else 0
                    frame_detections.append(num_detections)
                    frame_count += 1

                out.release()

                # Calculate actual FPS based on processed frames and video duration
                if video_duration > 0:
                    actual_fps = frame_count / video_duration
                elif video_fps_override > 0:
                    actual_fps = video_fps_override
                elif fps_metadata > 0:
                    actual_fps = fps_metadata
                else:
                    actual_fps = 30.0
                actual_fps = max(actual_fps, 0.1)

                total_time = time.time() - start_time
                processing_fps = frame_count / total_time if total_time > 0 else 0

                # Convert to web-compatible format using ffmpeg
                web_video_path = Path(temp_dir) / "annotated_web.mp4"
                try:
                    import subprocess
                    subprocess.run([
                        "ffmpeg", "-y", "-i", str(output_video_path),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-an",
                        str(web_video_path)
                    ], check=True, capture_output=True)
                except Exception as e:
                    st.warning(f"Video conversion failed: {str(e)}")
                    web_video_path = output_video_path

            st.success(f"✅ Video processed in {total_time:.2f}s ({processing_fps:.1f} FPS)")

            st.subheader("📊 Performance Insights")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Frames", frame_count)
            col2.metric("Processing Time", f"{total_time:.2f}s")
            col3.metric("FPS", f"{processing_fps:.1f}")

            st.subheader("🎬 Results")
            col1, col2 = st.columns(2)

            with col1:
                st.write("**Original Video**")
                with open(temp_video_path, "rb") as f:
                    st.video(f.read())

            with col2:
                st.write("**Annotated Video**")
                if web_video_path.exists():
                    with open(web_video_path, "rb") as f:
                        st.video(f.read())
                else:
                    st.warning("Output video not found")

            if frame_detections:
                st.subheader("Detection Analysis")
                df_frames = pd.DataFrame({
                    "frame": range(len(frame_detections)),
                    "detections": frame_detections
                })
                st.write("**Detections per Frame**")
                st.line_chart(df_frames.set_index("frame"))
                st.metric("Avg Detections/Frame", f"{np.mean(frame_detections):.2f}")

                # Detections over Time (no accumulation - time-based x-axis)
                if actual_fps > 0 and frame_detections:
                    # Create time points for each frame (can have decimal seconds)
                    time_points = [frame_idx / actual_fps for frame_idx in range(len(frame_detections))]

                    df_time = pd.DataFrame({
                        "time_seconds": time_points,
                        "detections": frame_detections
                    })
                    st.write("**Detections over Time**")
                    st.line_chart(df_time.set_index("time_seconds"))

                    # Calculate average detections per second for the metric
                    if time_points:
                        duration_seconds = max(time_points)
                        total_detections = sum(frame_detections)
                        avg_per_second = total_detections / duration_seconds if duration_seconds > 0 else 0
                        st.metric("Avg Detections/Second", f"{avg_per_second:.2f}")

            shutil.rmtree(temp_dir)

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** Upload images or videos and adjust settings in the sidebar for optimal results!")
