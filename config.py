"""
Central configuration for the SeizeIT2 Epilepsy Clinical Decision Support System.

All paths are resolved relative to this file so the project runs from any
working directory. Hyperparameters, signal constants, frequency bands and
severity thresholds live here so they can be tuned in one place.
"""
from __future__ import annotations

import os

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
SEIZEIT2_DIR = os.path.join(DATA_DIR, "seizeit2")
MODELS_DIR = os.path.join(ROOT_DIR, "models_store")
WEBAPP_DIR = os.path.join(ROOT_DIR, "webapp")
DB_PATH = os.path.join(WEBAPP_DIR, "cdss.db")
UPLOADS_DIR = os.path.join(WEBAPP_DIR, "uploads")
MAX_UPLOAD_BYTES = int(os.environ.get("CDSS_MAX_UPLOAD_BYTES", 100 * 1024 * 1024))
ENVIRONMENT = os.environ.get("CDSS_ENV", "development").lower()
RESEARCH_SANDBOX_ENABLED = (
    os.environ.get("CDSS_RESEARCH_SANDBOX", "0") == "1"
    or ENVIRONMENT != "production"
)

for _d in (DATA_DIR, SEIZEIT2_DIR, MODELS_DIR, UPLOADS_DIR):
    os.makedirs(_d, exist_ok=True)

# Persisted training artefacts
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
EXPLAINER_MODEL_PATH = os.path.join(MODELS_DIR, "explainer_model.joblib")
BACKGROUND_PATH = os.path.join(MODELS_DIR, "background.npy")  # XAI background sample
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")       # full run metadata

# --------------------------------------------------------------------------- #
# EEG / Multimodal signal constants (SeizeIT2 dataset - OpenNeuro ds005873)
# --------------------------------------------------------------------------- #
# SeizeIT2 wearable behind-the-ear EEG, ECG and EMG are sampled at 256 Hz.
# Accelerometer movement data is sampled at 25 Hz.
SAMPLING_RATE = 256.0           # Hz for EEG, ECG, EMG
MOV_SAMPLING_RATE = 25.0        # Hz for Accelerometer / Movement
SEGMENT_LENGTH = 512            # 2-second analysis window (512 samples @ 256 Hz)
WINDOW_SECONDS = 2.0
WINDOW_OVERLAP = 0.5            # 50% overlap

# Preprocessing filter bounds
BANDPASS_LOW = 0.5              # Hz
BANDPASS_HIGH = 45.0            # Hz
FILTER_ORDER = 4

# Deep-learning / neural network fixed window
DL_WINDOW = 512

# Frequency bands (Hz) used for band-power features (Nyquist = 128 Hz)
FREQ_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

# --------------------------------------------------------------------------- #
# EEG evidence thresholds (Level 1 Very low -> Level 5 Very high)
# --------------------------------------------------------------------------- #
# Calibrated seizure probability bands directly map to 5 evidence levels:
SEVERITY_LEVELS = {
    1: "Very low",
    2: "Low",
    3: "Intermediate",
    4: "High",
    5: "Very high",
}
# Upper bounds (inclusive) on seizure probability for levels 1..4;
# anything above the last bound is Level 5.
SEVERITY_THRESHOLDS = [0.20, 0.40, 0.60, 0.80]

# --------------------------------------------------------------------------- #
# Multimodal Corroboration Summary Weights (Real SeizeIT2 modalities)
# --------------------------------------------------------------------------- #
MULTIMODAL_SEVERITY_WEIGHTS = {
    "eeg_evidence": 2.0,        # Model EEG evidence tier: (level - 1) * 0.5
    "ictal_heart_rate": 1.0,    # Participant's real ECG R-peak heart-rate elevation
    "seizure_burden": 1.0,      # Participant's real monitoring seizure rate
    "impaired_awareness": 0.5,  # Real annotated semiology: impaired awareness (_ia_)
    "motor_semiology": 0.5,     # Real annotated semiology: motor/hyperkinetic (_m_)
}
MULTIMODAL_SEVERITY_THRESHOLDS = [0.75, 1.75, 2.75, 3.75]

# Max seconds of real signal to analyze in detail for high-resolution windowing
ANALYSIS_SECONDS_LIMIT = 60.0

# --------------------------------------------------------------------------- #
# Model hyperparameters & Evaluation
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
_env_max_subs = os.environ.get("CDSS_MAX_SUBJECTS", "8").strip().lower()
MAX_DATASET_SUBJECTS = None if _env_max_subs in ("all", "none", "0") else int(_env_max_subs)
TEST_SIZE = 0.2
CV_FOLDS = 5
SENSITIVITY_TARGET = 0.90
DEFAULT_THRESHOLD = 0.50
OPERATING_POINT = "balanced"
CALIBRATION_METHOD = "sigmoid"
CLASS_WEIGHT = "balanced"

CLASSICAL_PARAMS = {
    "RandomForest": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1,
                     "max_features": "sqrt", "random_state": 42},
    "ExtraTrees": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1,
                   "max_features": "sqrt", "random_state": 42},
    "SVM": {"C": 4.0, "kernel": "rbf", "gamma": "scale", "probability": True, "random_state": 42},
    "KNN": {"n_neighbors": 7},
    "GradientBoosting": {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "random_state": 42},
    "XGBoost": {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.05,
                "subsample": 0.9, "colsample_bytree": 0.8, "min_child_weight": 2,
                "reg_lambda": 1.0, "tree_method": "hist", "eval_metric": "logloss", "random_state": 42},
}

DL_PARAMS = {
    "epochs": 15,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "hidden_size": 64,
    "patience": 4,
    "val_fraction": 0.2,
}

XAI_TOP_K = 6
