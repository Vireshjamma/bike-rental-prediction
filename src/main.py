# ============================================================
# MAIN MODULE — Preprocessing + Prediction for 12 Features
# Used by Streamlit for prediction with scratch ML models.
# ============================================================

import os
import pandas as pd
import numpy as np
import joblib

# ============================================================
# 📌 PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "hour.csv"))
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

# ============================================================
# 📌 LOAD RAW DATA (FOR MIN/MAX NORMALIZATION)
# ============================================================

df = pd.read_csv(DATA_PATH)

# 12 features used in training:
FEATURES = [
    "season", "yr", "mnth", "hr", "weekday", "workingday",
    "weathersit",
    "temp", "atemp", "hum", "windspeed",
    "registered"
]

NUMERIC_FEATURES = [
    "temp", "atemp", "hum", "windspeed", "registered"
]

CATEGORICAL_FEATURES = [
    "season", "yr", "mnth", "hr", "weekday", "workingday", "weathersit"
]

# Precompute min/max for normalization
MIN_VALUES = df[NUMERIC_FEATURES].min()
MAX_VALUES = df[NUMERIC_FEATURES].max()


# ============================================================
# 📌 NORMALIZATION FUNCTION (MIN–MAX)
# ============================================================

def normalize_numeric_features(input_dict):
    """Normalize temp, atemp, hum, windspeed, registered based on training min/max."""
    normalized = {}
    for col in NUMERIC_FEATURES:
        raw = float(input_dict[col])
        mn = MIN_VALUES[col]
        mx = MAX_VALUES[col]

        if mx == mn:
            normalized[col] = 0.0
        else:
            normalized[col] = (raw - mn) / (mx - mn)

    return normalized


# ============================================================
# 📌 INPUT PREPARATION FUNCTION
# ============================================================

def prepare_input(input_dict):
    """
    Converts raw input values into the exact 12-feature row expected by the model.
    Order must match FEATURES list.
    """
    # Normalize numeric features
    numeric_norm = normalize_numeric_features(input_dict)

    # Build final feature vector
    final_vector = []

    for col in FEATURES:
        if col in NUMERIC_FEATURES:
            final_vector.append(numeric_norm[col])
        else:
            final_vector.append(float(input_dict[col]))  # categorical numeric

    return np.array(final_vector, dtype=float).reshape(1, -1)


# ============================================================
# 📌 LOAD MODEL
# ============================================================

def load_model(model_filename):
    path = os.path.join(MODEL_DIR, model_filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Model not found: {path}")
    return joblib.load(path)


# ============================================================
# 📌 PREDICT FUNCTION (USED BY STREAMLIT)
# ============================================================

def predict(model, input_dict):
    """
    Predict cnt using scratch ML model + normalized 12-feature input.
    """
    X = prepare_input(input_dict)
    y_pred = model.predict(X)
    return float(y_pred[0])


# ============================================================
# 📌 MAIN GUARD
# ============================================================

if __name__ == "__main__":
    print("⚠️ This module is for Streamlit prediction only. Run streamlit_app.py instead.")
