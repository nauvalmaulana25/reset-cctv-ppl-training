#!/usr/bin/env python3
"""
Streamlit App for YOLO Training
Universal trainer for any YOLO model (v8, v9, v10, v11, etc.)
"""

import streamlit as st
from pathlib import Path
import sys
import os
import shutil

# Page config
st.set_page_config(
    page_title="YOLO Training",
    page_icon="🎯",
    layout="wide",
)

# Default paths
SCRIPT_DIR = Path(__file__).parent
DEFAULT_DATA_YAML = SCRIPT_DIR / "Dataset" / "data.yaml"
DEFAULT_PROJECT = SCRIPT_DIR / "Dataset"

# Sidebar for inputs
st.sidebar.header("⚙️ Training Settings")

# Dataset YAML path
data_yaml = st.sidebar.text_input(
    "Data YAML Path",
    value=str(DEFAULT_DATA_YAML),
    help="Path to data.yaml file"
)

# Hyperparameters
model_path = st.sidebar.text_input(
    "Model Path",
    value="yolov8s.pt",
    help="Model name (e.g., yolov8s.pt, yolo11n.pt) or path to local .pt file"
)
epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=500, value=50)
batch = st.sidebar.number_input("Batch Size", min_value=1, max_value=64, value=8)
imgsz = st.sidebar.number_input("Image Size", min_value=320, max_value=1280, step=32, value=640)
name = st.sidebar.text_input("Run Name", value="person_detection")
project = st.sidebar.text_input("Project Directory", value=str(DEFAULT_PROJECT))
patience = st.sidebar.number_input("Patience (early stopping)", min_value=0, value=20)
workers = st.sidebar.number_input("Workers", min_value=0, max_value=16, value=4)
amp = st.sidebar.checkbox("AMP (Mixed Precision)", value=True)

cache_option = st.sidebar.selectbox("Cache", options=["disk", "ram", "none"], index=0)
if cache_option == "none":
    cache_param = False
else:
    cache_param = cache_option

close_mosaic = st.sidebar.number_input("Close Mosaic (last N epochs)", min_value=0, value=10)

# Save runs directory
save_runs = st.sidebar.checkbox("Save Runs Directory After Training", value=False)
runs_save_path = st.sidebar.text_input(
    "Runs Save Path (optional)",
    value=str(SCRIPT_DIR / "saved_runs"),
    help="Directory where the runs folder will be saved after training"
)

# Device selection
try:
    import torch
    if torch.cuda.is_available():
        device_options = ["0", "cpu"]
        default_device = "0"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory
        st.sidebar.success(f"🎮 GPU: {gpu_name} ({gpu_mem / 1e9:.1f} GB)")
    else:
        device_options = ["cpu"]
        default_device = "cpu"
        st.sidebar.warning("⚠️ GPU not available, using CPU")
except ImportError:
    device_options = ["cpu"]
    default_device = "cpu"

device = st.sidebar.selectbox("Device", options=device_options, index=0 if default_device == "0" else 0)

# Main content
st.title("🎯 YOLO Training - Universal Trainer")
st.markdown("---")

# Show current settings
with st.expander("Current Settings"):
    st.write(f"**Model:** {model_path}")
    st.write(f"**Data YAML:** {data_yaml}")
    st.write(f"**Epochs:** {epochs}")
    st.write(f"**Batch Size:** {batch}")
    st.write(f"**Image Size:** {imgsz}")
    st.write(f"**Device:** {device}")
    st.write(f"**AMP:** {amp}")
    st.write(f"**Cache:** {cache_option}")
    st.write(f"**Save Runs:** {save_runs}")

# Training function
def train_model():
    from ultralytics import YOLO

    # Validate paths
    if not Path(data_yaml).exists():
        st.error(f"❌ Data YAML not found: {data_yaml}")
        return None

    # Load model
    with st.spinner(f"Loading model: {model_path}..."):
        model = YOLO(model_path)

    # Train
    st.info("🚀 Starting training...")

    # Setup progress bar? Not directly supported. We'll just show spinner.
    with st.spinner("Training in progress... (this may take a while)"):
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            name=name,
            project=project,
            patience=patience,
            save=True,
            plots=False,  # Disable ultralytics plots to avoid matplotlib font error
            device=device,
            workers=workers,
            amp=amp,
            cache=cache_param,
            close_mosaic=close_mosaic,
            overlap_mask=True,
            val=True,
            exist_ok=True,
        )

    st.success("✅ Training completed!")

    # Find where results were saved
    possible_paths = [
        Path(project) / "runs" / "detect" / name,
        Path(project) / name,
        SCRIPT_DIR / "runs" / "detect" / name,
        Path.cwd() / "runs" / "detect" / name,
    ]

    results_path = None
    for path in possible_paths:
        if path.exists():
            results_path = path
            break

    if results_path:
        st.write(f"Results saved to: {results_path}")
    else:
        st.warning("Could not find results directory")

    return results_path

# Plot training curves (replicated from app.py to avoid ultralytics font error)
def plot_training_curves(results_path):
    import matplotlib.pyplot as plt
    import pandas as pd

    if not results_path or not Path(results_path).exists():
        st.warning("⚠️ Results directory not found, cannot plot training curves")
        return

    results_file = Path(results_path) / "results.csv"
    if not results_file.exists():
        st.warning(f"⚠️ Results file not found: {results_file}")
        return

    st.subheader("📈 Training Curves")

    with st.spinner("Generating training curves..."):
        df = pd.read_csv(results_file)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('YOLO Training Curves', fontsize=14)

        # Plot loss curves
        if 'train/box_loss' in df.columns:
            axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Box Loss')
            axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].set_title('Box Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        if 'train/cls_loss' in df.columns:
            axes[0, 1].plot(df['epoch'], df['train/cls_loss'], label='Cls Loss')
            axes[0, 1].plot(df['epoch'], df['val/cls_loss'], label='Val Cls Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].set_title('Classification Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)

        if 'train/dfl_loss' in df.columns:
            axes[0, 2].plot(df['epoch'], df['train/dfl_loss'], label='DFL Loss')
            axes[0, 2].plot(df['epoch'], df['val/dfl_loss'], label='Val DFL Loss')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].set_ylabel('Loss')
            axes[0, 2].set_title('DFL Loss')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)

        # Plot mAP curves
        if 'metrics/mAP50(B)' in df.columns:
            axes[1, 0].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', color='green')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('mAP')
            axes[1, 0].set_title('mAP50')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        if 'metrics/mAP50-95(B)' in df.columns:
            axes[1, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', color='orange')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('mAP')
            axes[1, 1].set_title('mAP50-95')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        # Plot precision and recall
        if 'metrics/precision(B)' in df.columns and 'metrics/recall(B)' in df.columns:
            axes[1, 2].plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='blue')
            axes[1, 2].plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='red')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].set_ylabel('Score')
            axes[1, 2].set_title('Precision & Recall')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


def save_runs_directory(source_dir, destination_dir):
    """Save/copy the runs directory to a custom location."""
    src = Path(source_dir)
    dst = Path(destination_dir)

    if not src.exists():
        st.error(f"❌ Source directory not found: {src}")
        return False

    try:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        st.success(f"✅ Runs directory saved to: {dst}")
        return True
    except Exception as e:
        st.error(f"❌ Error saving runs directory: {str(e)}")
        return False

# Start training button
if st.button("🚀 Start Training", type="primary"):
    results_path = train_model()
    
    # Plot training curves using our own function (avoids ultralytics font error)
    if results_path:
        plot_training_curves(results_path)
    
    # Save runs directory if requested
    if results_path and save_runs:
        # YOLO saves to project/runs/detect/name
        possible_paths = [
            Path(project) / "runs" / "detect" / name,
            Path(project) / name,
            SCRIPT_DIR / "runs" / "detect" / name,
            Path.cwd() / "runs" / "detect" / name,
        ]

        runs_source = None
        for path in possible_paths:
            if path.exists():
                runs_source = path
                break

        if runs_source:
            save_runs_directory(runs_source, runs_save_path)
        else:
            st.error(f"❌ Could not find runs directory. Searched in:")
            for path in possible_paths:
                st.write(f"  - {path}")

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** Supports any YOLO model (yolov8s.pt, yolo11n.pt, etc.) and any dataset!")
