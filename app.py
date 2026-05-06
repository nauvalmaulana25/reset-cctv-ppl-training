#!/usr/bin/env python3
"""
Streamlit App for YOLOv8 Person Detection Evaluation
Provides a user-friendly web interface for evaluating YOLOv8 models.
"""

import streamlit as st
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd
import numpy as np

# Page config
st.set_page_config(
    page_title="YOLOv8 Evaluation",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF6B6B;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎯 YOLOv8 Person Detection - Evaluation</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar for inputs
st.sidebar.header("⚙️ Settings")

# Default paths based on current project
default_model = "/home/nauval/Documents/reset cctv ppl training/v8/runs/detectv8/person_detection/weights/best.pt"
default_data = "Dataset/data.yaml"
default_dataset = "Dataset"
default_results = "/home/nauval/Documents/reset cctv ppl training/v8/runs/detectv8/person_detection"

# Path inputs
model_path = st.sidebar.text_input(
    "Model Weights Path",
    value=default_model,
    help="Path to the .pt model weights file"
)

data_yaml = st.sidebar.text_input(
    "Data YAML Path",
    value=default_data,
    help="Path to data.yaml file"
)

dataset_dir = st.sidebar.text_input(
    "Dataset Directory",
    value=default_dataset,
    help="Directory containing val/images and val/labels"
)

results_dir = st.sidebar.text_input(
    "Results Directory",
    value=default_results,
    help="Directory containing results.csv from training"
)

results_csv = st.sidebar.text_input(
    "Results CSV Path (optional)",
    value=str(Path(default_results) / "results.csv"),
    help="Direct path to results.csv (overrides Results Directory if provided)"
)

plot_save_dir = st.sidebar.text_input(
    "Plot Save Directory (optional)",
    value="plots",
    help="Directory where generated plots will be saved"
)

# GPU detection
try:
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        st.sidebar.success(f"🎮 GPU Detected: {gpu_name}")
    else:
        st.sidebar.warning("⚠️ GPU not available, using CPU")
except:
    st.sidebar.info("ℹ️ PyTorch not loaded yet")

# Main content area
col1, col2 = st.columns([2, 1])

with col2:
    evaluate_btn = st.button("🚀 Run Evaluation", type="primary", use_container_width=True)

with col1:
    st.info("Enter paths in the sidebar and click 'Run Evaluation' to start")

# Initialize session state for storing results
if 'pred_results' not in st.session_state:
    st.session_state.pred_results = None
if 'model' not in st.session_state:
    st.session_state.model = None

# Evaluation function
def run_evaluation():
    # Validate paths
    if not Path(model_path).exists():
        st.error(f"❌ Model file not found: {model_path}")
        return False

    if not Path(data_yaml).exists():
        st.error(f"❌ Data YAML not found: {data_yaml}")
        return False

    if not Path(dataset_dir).exists():
        st.error(f"❌ Dataset directory not found: {dataset_dir}")
        return False

    try:
        from ultralytics import YOLO

        # Load model
        with st.spinner("Loading model..."):
            model = YOLO(model_path)
            st.session_state.model = model

        # Run prediction on validation set (lighter than validation)
        # Use very low confidence to capture all detections for curve generation
        with st.spinner("Running prediction on validation set..."):
            results = model.predict(
                source=str(Path(dataset_dir) / "val" / "images"),
                conf=0.01,
                device='0',
                batch=16,
                save=False,
                verbose=False
            )
            st.session_state.pred_results = results

        return True

    except Exception as e:
        st.error(f"❌ Error during evaluation: {str(e)}")
        return False

def load_performance_metrics():
    """Load best-epoch performance metrics from training results.csv."""
    if results_csv and Path(results_csv).exists():
        results_file = Path(results_csv)
    else:
        results_file = Path(results_dir) / "results.csv"

    if not results_file.exists():
        return None

    try:
        df = pd.read_csv(results_file)
        df.columns = [c.strip() for c in df.columns]

        # Pick the best epoch by mAP50-95 when possible, otherwise mAP50, otherwise last.
        if "metrics/mAP50-95(B)" in df.columns:
            best_idx = df["metrics/mAP50-95(B)"].idxmax()
        elif "metrics/mAP50(B)" in df.columns:
            best_idx = df["metrics/mAP50(B)"].idxmax()
        else:
            best_idx = df.index[-1]

        row = df.loc[best_idx]

        mAP50 = float(row.get("metrics/mAP50(B)", np.nan))
        mAP50_95 = float(row.get("metrics/mAP50-95(B)", np.nan))
        precision = float(row.get("metrics/precision(B)", np.nan))
        recall = float(row.get("metrics/recall(B)", np.nan))

        if np.isnan(precision) or np.isnan(recall) or (precision + recall) <= 0:
            f1 = np.nan
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return {
            "mAP50": mAP50,
            "mAP50-95": mAP50_95,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
        }
    except Exception:
        return None

# Display results if available
def display_metrics():
    if st.session_state.pred_results is None:
        return

    results = st.session_state.pred_results

    # Prediction Summary
    st.subheader("📊 Prediction Summary")

    total_images = len(results)
    total_detections = sum(len(r.boxes) for r in results if r.boxes is not None)
    images_with_detections = sum(1 for r in results if r.boxes is not None and len(r.boxes) > 0)
    avg_detections = total_detections / total_images if total_images > 0 else 0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Images", total_images)
    with col2:
        st.metric("Total Detections", total_detections)
    with col3:
        st.metric("Images w/ Detections", images_with_detections)
    with col4:
        st.metric("Avg Detections/Image", f"{avg_detections:.2f}")

    # Core model metrics (from training results.csv)
    perf = load_performance_metrics()
    if perf is not None:
        st.subheader("🎯 Model Performance Metrics")

        def fmt_metric(v):
            if np.isnan(v):
                return "N/A"
            return f"{v:.4f} ({v * 100:.2f}%)"

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("mAP50", fmt_metric(perf["mAP50"]))
        c2.metric("mAP50-95", fmt_metric(perf["mAP50-95"]))
        c3.metric("Precision", fmt_metric(perf["Precision"]))
        c4.metric("Recall", fmt_metric(perf["Recall"]))
        c5.metric("F1 Score", fmt_metric(perf["F1 Score"]))
    else:
        st.info("Model performance metrics are shown when `results.csv` is available.")

# Plot confusion matrix
def plot_confusion_matrix():
    if st.session_state.model is None or st.session_state.pred_results is None:
        return

    st.subheader("🔄 Confusion Matrix")

    model = st.session_state.model
    dataset_path = Path(dataset_dir)
    pred_results = st.session_state.pred_results

    # Confidence threshold slider
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Adjust confidence threshold for predictions"
    )

    with st.spinner("Generating confusion matrix..."):
        try:
            # Use stored predictions and filter by confidence threshold
            import glob
            val_labels_dir = dataset_path / "val" / "labels"

            all_true = []
            all_pred = []

            for i, result in enumerate(pred_results):
                # Get image stem from the result
                img_path = Path(result.path) if hasattr(result, 'path') else None
                if img_path is None:
                    continue
                img_stem = img_path.stem
                label_path = val_labels_dir / f"{img_stem}.txt"

                # Ground truth: count valid bounding boxes
                gt_count = 0
                if label_path.exists():
                    try:
                        with open(label_path, 'r') as f:
                            lines = f.readlines()
                            gt_count = sum(1 for line in lines if len(line.strip().split()) >= 5)
                    except:
                        gt_count = 0

                # Count predictions above confidence threshold
                pred_count = 0
                if result.boxes is not None:
                    pred_count = sum(1 for box in result.boxes if float(box.conf) >= conf_threshold)

                all_true.append(gt_count)
                all_pred.append(pred_count)

        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            return

        # Create confusion matrix for presence detection
        true_presence = [1 if x > 0 else 0 for x in all_true]
        pred_presence = [1 if x > 0 else 0 for x in all_pred]

        if len(true_presence) == 0:
            st.warning("No data to process!")
            return

        cm = confusion_matrix(true_presence, pred_presence, labels=[0, 1])

        # Plot
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Person', 'Person'],
                    yticklabels=['No Person', 'Person'], ax=ax)
        ax.set_title(f'Confusion Matrix (conf={conf_threshold})')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

        # Save plot
        save_dir = Path(plot_save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"confusion_matrix_conf_{conf_threshold:.2f}.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        st.success(f"Saved: {save_path}")

        st.pyplot(fig)
        plt.close()

        # Print metrics
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            st.write("**Per-Image Presence Detection:**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Precision", f"{precision:.4f}")
            col2.metric("Recall", f"{recall:.4f}")
            col3.metric("F1 Score", f"{f1:.4f}")

# Plot class-wise Precision-Recall and F1-Confidence curves
def plot_confidence_curves():
    if st.session_state.model is None or st.session_state.pred_results is None:
        return

    st.subheader("📈 Detection Curves (PR & F1-Confidence)")

    model = st.session_state.model
    dataset_path = Path(dataset_dir)
    pred_results = st.session_state.pred_results

    with st.spinner("Generating confidence curves..."):
        val_labels_dir = dataset_path / "val" / "labels"
        if not val_labels_dir.exists():
            st.warning(f"Validation labels directory not found: {val_labels_dir}")
            return

        def xywhn_to_xyxy(xc, yc, w, h, img_h, img_w):
            x1 = (xc - w / 2) * img_w
            y1 = (yc - h / 2) * img_h
            x2 = (xc + w / 2) * img_w
            y2 = (yc + h / 2) * img_h
            return [x1, y1, x2, y2]

        def box_iou_xyxy(a, b):
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)
            inter_w = max(0.0, inter_x2 - inter_x1)
            inter_h = max(0.0, inter_y2 - inter_y1)
            inter = inter_w * inter_h
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0.0

        model_names = model.names if hasattr(model, "names") else {}
        if isinstance(model_names, list):
            class_map = {i: name for i, name in enumerate(model_names)}
        else:
            class_map = dict(model_names)

        # Keep only classes that are present in validation labels for cleaner legends.
        gt_count_by_class = {}
        pred_rows_by_class = {}

        for result in pred_results:
            img_path = Path(result.path) if hasattr(result, "path") else None
            if img_path is None:
                continue

            img_h, img_w = result.orig_shape
            label_path = val_labels_dir / f"{img_path.stem}.txt"
            gt_boxes_by_class = {}

            if label_path.exists():
                try:
                    with open(label_path, "r") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            cls_id = int(float(parts[0]))
                            xc, yc, w, h = map(float, parts[1:5])
                            gt_box = xywhn_to_xyxy(xc, yc, w, h, img_h, img_w)
                            gt_boxes_by_class.setdefault(cls_id, []).append(gt_box)
                except Exception:
                    pass

            for cls_id, boxes in gt_boxes_by_class.items():
                gt_count_by_class[cls_id] = gt_count_by_class.get(cls_id, 0) + len(boxes)

            if result.boxes is None or len(result.boxes) == 0:
                continue

            pred_xyxy = result.boxes.xyxy.cpu().numpy()
            pred_conf = result.boxes.conf.cpu().numpy()
            pred_cls = result.boxes.cls.cpu().numpy().astype(int)

            # Match predictions to GT at IoU 0.5, one GT per matched prediction.
            for cls_id in np.unique(pred_cls):
                cls_mask = pred_cls == cls_id
                cls_preds = np.where(cls_mask)[0]
                cls_preds = sorted(cls_preds, key=lambda i: pred_conf[i], reverse=True)
                gt_boxes = gt_boxes_by_class.get(int(cls_id), [])
                matched_gt = set()

                for pred_idx in cls_preds:
                    best_iou = 0.0
                    best_gt_idx = -1
                    for gt_idx, gt_box in enumerate(gt_boxes):
                        if gt_idx in matched_gt:
                            continue
                        iou = box_iou_xyxy(pred_xyxy[pred_idx], gt_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx

                    is_tp = best_gt_idx >= 0 and best_iou >= 0.5
                    if is_tp:
                        matched_gt.add(best_gt_idx)

                    pred_rows_by_class.setdefault(int(cls_id), []).append(
                        {
                            "conf": float(pred_conf[pred_idx]),
                            "tp": 1 if is_tp else 0,
                        }
                    )

        valid_classes = sorted([cid for cid, n in gt_count_by_class.items() if n > 0])
        if not valid_classes:
            st.warning("No valid ground-truth labels found to build PR/F1 curves.")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        pr_ax, f1_ax = axes
        conf_thresholds = np.linspace(0.0, 1.0, 200)

        all_confs = []
        all_tps = []
        total_gt_all = sum(gt_count_by_class.values())

        for cls_id in valid_classes:
            rows = pred_rows_by_class.get(cls_id, [])
            if not rows:
                continue

            confs = np.array([r["conf"] for r in rows], dtype=float)
            tps = np.array([r["tp"] for r in rows], dtype=int)
            fps = 1 - tps
            total_gt = gt_count_by_class.get(cls_id, 0)
            if total_gt == 0:
                continue

            # PR curve using ranked detections
            order = np.argsort(-confs)
            tps_sorted = tps[order]
            fps_sorted = fps[order]
            tp_cum = np.cumsum(tps_sorted)
            fp_cum = np.cumsum(fps_sorted)
            precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            recall_curve = tp_cum / total_gt

            # AP (simple integral approximation)
            recall_ext = np.concatenate(([0.0], recall_curve, [1.0]))
            precision_ext = np.concatenate(([1.0], precision_curve, [0.0]))
            for i in range(len(precision_ext) - 2, -1, -1):
                precision_ext[i] = max(precision_ext[i], precision_ext[i + 1])
            ap = np.trapezoid(precision_ext, recall_ext)

            class_name = class_map.get(cls_id, str(cls_id))
            pr_ax.plot(recall_curve, precision_curve, linewidth=1.6, label=f"{class_name} {ap:.3f}")

            # F1 vs confidence
            f1_values = []
            for thr in conf_thresholds:
                mask = confs >= thr
                if np.sum(mask) == 0:
                    f1_values.append(0.0)
                    continue
                tp_thr = np.sum(tps[mask])
                fp_thr = np.sum(fps[mask])
                p = tp_thr / (tp_thr + fp_thr) if (tp_thr + fp_thr) > 0 else 0.0
                r = tp_thr / total_gt if total_gt > 0 else 0.0
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                f1_values.append(f1)
            f1_ax.plot(conf_thresholds, f1_values, linewidth=1.2, label=class_name)

            all_confs.extend(confs.tolist())
            all_tps.extend(tps.tolist())

        # Plot all-classes average curve
        if all_confs and total_gt_all > 0:
            all_confs_np = np.array(all_confs, dtype=float)
            all_tps_np = np.array(all_tps, dtype=int)
            all_fps_np = 1 - all_tps_np

            order_all = np.argsort(-all_confs_np)
            tp_all_cum = np.cumsum(all_tps_np[order_all])
            fp_all_cum = np.cumsum(all_fps_np[order_all])
            precision_all = tp_all_cum / np.maximum(tp_all_cum + fp_all_cum, 1e-9)
            recall_all = tp_all_cum / total_gt_all

            recall_all_ext = np.concatenate(([0.0], recall_all, [1.0]))
            precision_all_ext = np.concatenate(([1.0], precision_all, [0.0]))
            for i in range(len(precision_all_ext) - 2, -1, -1):
                precision_all_ext[i] = max(precision_all_ext[i], precision_all_ext[i + 1])
            map50 = np.trapezoid(precision_all_ext, recall_all_ext)

            pr_ax.plot(
                recall_all, precision_all, color="blue", linewidth=2.8,
                label=f"all classes {map50:.3f} mAP@0.5"
            )

            f1_all = []
            for thr in conf_thresholds:
                mask = all_confs_np >= thr
                if np.sum(mask) == 0:
                    f1_all.append(0.0)
                    continue
                tp_thr = np.sum(all_tps_np[mask])
                fp_thr = np.sum(all_fps_np[mask])
                p = tp_thr / (tp_thr + fp_thr) if (tp_thr + fp_thr) > 0 else 0.0
                r = tp_thr / total_gt_all if total_gt_all > 0 else 0.0
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                f1_all.append(f1)

            best_idx = int(np.argmax(f1_all))
            best_f1 = float(f1_all[best_idx])
            best_conf = float(conf_thresholds[best_idx])
            f1_ax.plot(
                conf_thresholds, f1_all, color="blue", linewidth=2.8,
                label=f"all classes {best_f1:.2f} at {best_conf:.3f}"
            )

        pr_ax.set_title("Precision-Recall Curve")
        pr_ax.set_xlabel("Recall")
        pr_ax.set_ylabel("Precision")
        pr_ax.set_xlim(0, 1)
        pr_ax.set_ylim(0, 1)
        pr_ax.grid(True, alpha=0.3)
        pr_ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

        f1_ax.set_title("F1-Confidence Curve")
        f1_ax.set_xlabel("Confidence")
        f1_ax.set_ylabel("F1")
        f1_ax.set_xlim(0, 1)
        f1_ax.set_ylim(0, 1)
        f1_ax.grid(True, alpha=0.3)
        f1_ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

        plt.tight_layout()

        # Save plot
        save_dir = Path(plot_save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / "pr_f1_curves.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        st.success(f"Saved: {save_path}")

        st.pyplot(fig)
        plt.close()


# Plot training curves
def plot_training_curves():
    st.subheader("📈 Training Curves")

    # Use custom results.csv path if provided, otherwise derive from results_dir
    if results_csv and Path(results_csv).exists():
        results_file = Path(results_csv)
        st.info(f"Using custom results.csv: {results_csv}")
    else:
        results_path = Path(results_dir)
        results_file = results_path / "results.csv"

    if not results_file.exists():
        st.warning(f"⚠️ Results file not found: {results_file}")
        st.info("Training curves require results.csv from the training run.")
        return

    with st.spinner("Generating training curves..."):
        df = pd.read_csv(results_file)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('YOLOv8 Training Curves - Person Detection', fontsize=14)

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

        # Save plot
        save_dir = Path(plot_save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / "training_curves.png"
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        st.success(f"Saved: {save_path}")

        st.pyplot(fig)
        plt.close()


# Run evaluation when button is clicked
if evaluate_btn:
    with st.spinner("Running prediction on validation set..."):
        success = run_evaluation()
        if success:
            st.success("✅ Prediction completed successfully!")
            display_metrics()
            plot_confusion_matrix()
            plot_confidence_curves()
            plot_training_curves()

# Display previous results if available
elif st.session_state.pred_results is not None:
    display_metrics()
    plot_confusion_matrix()
    plot_confidence_curves()
    plot_training_curves()

# Footer
st.markdown("---")
st.markdown(
    "💡 **Tip:** You can modify paths in the sidebar and re-run evaluation with different models or datasets.",
    help="All paths are saved in the session and can be changed anytime."
)
