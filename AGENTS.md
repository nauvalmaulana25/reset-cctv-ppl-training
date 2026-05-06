# AGENTS.md

YOLOv8 person detection project with Streamlit evaluation dashboard.

## Commands

```bash
# Activate virtual environment first
source .venv/bin/activate

# Train model (from v8 directory)
cd v8 && python train_yolov8s.py

# Evaluate model
cd v8 && python evaluate_yolov8s.py

# Run Streamlit dashboard
streamlit run app.py
```

## Structure

- `app.py` - Streamlit web UI for evaluation results
- `v8/` - Active YOLOv8 training/evaluation (train_yolov8s.py, evaluate_yolov8s.py)
- `v8/Dataset/` - Data with `data.yaml`, train/val splits
- `v8/Dataset/runs/detect/person_detection/` - Training outputs and results
- `v11/` - YOLOv11 dataset zip (not yet integrated)

## Hardware Context

Optimized for RTX 3060 (6GB VRAM) + Ryzen 9 5900HX:
- Training batch=8, inference batch=4
- AMP enabled, disk cache, 4 workers

## Notes

- Pre-trained weights in `v8/` (yolov8s.pt, yolo26n.pt)
- `app.py` has hardcoded paths to `/home/nauval/Documents/reset cctv ppl training/v8/runs/detectv8/person_detection`
- No tests, linting, or typechecking configured
- Dataset from Roboflow: persons-rie3b (CC BY 4.0)
