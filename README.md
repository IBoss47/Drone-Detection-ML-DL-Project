# Drone-Detection-ML-DL-Project

YOLO-based drone detector with a Random Forest regressor for estimating position (lat/long/alt). This repo is trimmed for portfolio use: code is tracked; large artifacts (weights, datasets, videos) stay local per `.gitignore`.

## Repository Structure
```
Drone-Detection-ML-DL-Project/
├── inference/           # Detection scripts
│   ├── detect_image.py
│   ├── detect_video.py
│   ├── export_result_of_video.py
│   └── README.md
├── training/            # Training notebooks
│   ├── train_model.ipynb
│   └── README.md
├── utils/               # Utility scripts
│   ├── create_feature_for_ML.py
│   └── README.md
├── model/               # Model weights (local, ignored)
├── datasets/            # Training data (local, ignored)
├── runs/                # YOLO runs output (ignored)
├── video_result/        # Video outputs (ignored)
├── output_frames/       # Frame exports (ignored)
├── requirements.txt     # Python dependencies
├── .gitignore
└── README.md
```

### Key Folders
- **inference/** – scripts for detecting drones in images/videos
- **training/** – Jupyter notebooks for training YOLO and RF models
- **utils/** – helper scripts for creating ML features
- **model/** – store model weights here (not tracked by Git)
- **datasets/**, **runs/**, **output_frames/** – generated/local data (ignored)

## Setup
1) Python 3.10+ recommended.
2) PowerShell (Windows):
```ps1
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Inference Quickstart
1) Place your YOLO weight file in `model/`, e.g. `model/best_model.pt`.
2) Place your Random Forest model in `model/rf_model.joblib`.

### Detect Single Image
Edit `inference/detect_image.py` to point to the weight file and input image path:
```python
model = YOLO('model/best_model.pt')
results = model('path/to/image.jpg', conf=0.58)
```
Run:
```ps1
python inference/detect_image.py
```

### Detect & Track in Video
Edit `inference/detect_video.py` paths for video and models, then run:
```ps1
python inference/detect_video.py
```
Outputs: frame images in `output_frames/`, CSV data in `frame_data.csv`

### Export Annotated Video
```ps1
python inference/export_result_of_video.py
```
Outputs: annotated video file

## Training
- Use `training/train_model.ipynb` for training workflows. Keep datasets locally under the ignored dataset folders. Save trained weights to `model/`.
- Random Forest feature creation lives in `utils/create_feature_for_ML.py` (adapt paths to your dataset).
- See [training/README.md](training/README.md) and [utils/README.md](utils/README.md) for details.

## What to Commit vs Keep Local
- Commit: code, notebooks, docs, small sample images/GIFs (for the README), config files.
- Keep local: datasets, videos, large model weights, long-run outputs (already in `.gitignore`). Provide download links in the README if you want others to reproduce.

## Notes for Portfolio
- Add a few low-res sample images or a GIF of detections under `docs/` (optional) and reference them here.
- Briefly describe model/version and metrics if available (mAP, RMSE for RF).
