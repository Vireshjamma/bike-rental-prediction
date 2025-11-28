# ============================================================
# TRAINING PIPELINE — Using 12 Selected Important Features
# Scratch ML Models (No sklearn)
# ============================================================

import os
import numpy as np
import pandas as pd
from joblib import dump

from models_scratch import (
    LinearRegressionL2,
    DecisionTreeL2,
    RandomForestL2,
    GradientBoostingL2
)

print("\n==============================")
print("🚀 TRAINING PIPELINE STARTED")
print("==============================\n")

# ============================================================
# 📌 PATH SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "hour.csv"))
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

os.makedirs(MODEL_DIR, exist_ok=True)

print(f"📂 Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

# ============================================================
# 📌 12 FEATURES FOR TRAINING
# ============================================================

FEATURES = [
    "season", "yr", "mnth", "hr", "weekday", "workingday",
    "weathersit",
    "temp", "atemp", "hum", "windspeed",
    "registered"
]

TARGET = "cnt"

X = df[FEATURES].values.astype(float)
y = df[TARGET].values.astype(float)

print(f"✔ Dataset loaded → X: {X.shape}, y: {y.shape}")

# ============================================================
# 📌 TRAIN/TEST SPLIT
# ============================================================

def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(len(X))

    test_n = int(len(X) * test_size)
    test_idx = idx[:test_n]
    train_idx = idx[test_n:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

X_train, X_test, y_train, y_test = train_test_split_scratch(X, y)

print(f"📊 Train size: {X_train.shape}, Test size: {X_test.shape}\n")

# ============================================================
# 📌 METRICS (PURE NUMPY)
# ============================================================

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))

def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))

def r2(y_true, y_pred):
    ssr = np.sum((y_true - y_pred)**2)
    sst = np.sum((y_true - np.mean(y_true))**2)
    return float(1 - ssr / sst)

# ============================================================
# 📌 DEFINE MODELS
# ============================================================

models = [
    (LinearRegressionL2(l2=1.0, fit_intercept=True, solver="closed_form"), "LinearRegressionL2"),

    (DecisionTreeL2(
        max_depth=8,
        min_samples_split=10,
        l2=0.01
    ), "DecisionTreeL2"),

    (RandomForestL2(
        n_estimators=15,
        max_depth=8,
        min_samples_split=10,
        max_features="sqrt",
        l2=0.01,
        random_state=42
    ), "RandomForestL2"),

    (GradientBoostingL2(
        n_estimators=120,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=8,
        l2=0.01,
        random_state=42
    ), "GradientBoostingL2")
]

# ============================================================
# 📌 TRAIN ALL MODELS + CALCULATE METRICS
# ============================================================

results = []

for model, name in models:
    print("\n------------------------------------------")
    print(f"🔥 Training: {name}")
    print("------------------------------------------")

    model.fit(X_train, y_train)

    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Metrics
    metrics = {
        "Model": name,
        "Train_MSE": mse(y_train, y_pred_train),
        "Train_RMSE": rmse(y_train, y_pred_train),
        "Train_R2": r2(y_train, y_pred_train),

        "Test_MSE": mse(y_test, y_pred_test),
        "Test_RMSE": rmse(y_test, y_pred_test),
        "Test_R2": r2(y_test, y_pred_test),
    }

    results.append(metrics)

    # Print metrics nicely
    print(f"📘 TRAIN METRICS:")
    print(f"   • MSE  : {metrics['Train_MSE']:.4f}")
    print(f"   • RMSE : {metrics['Train_RMSE']:.4f}")
    print(f"   • R²   : {metrics['Train_R2']:.4f}")

    print(f"\n📗 TEST METRICS:")
    print(f"   • MSE  : {metrics['Test_MSE']:.4f}")
    print(f"   • RMSE : {metrics['Test_RMSE']:.4f}")
    print(f"   • R²   : {metrics['Test_R2']:.4f}")

    # Save model
    save_path = os.path.join(MODEL_DIR, f"{name}.joblib")
    dump(model, save_path)
    print(f"💾 Model saved → {save_path}")

# ============================================================
# 📌 SAVE TRAINING SUMMARY CSV
# ============================================================

results_df = pd.DataFrame(results)
summary_path = os.path.join(MODEL_DIR, "training_results.csv")
results_df.to_csv(summary_path, index=False)

print("\n📄 Training summary saved →", summary_path)
print("\n🎉 TRAINING PIPELINE COMPLETED SUCCESSFULLY!\n")
