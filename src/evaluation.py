# ============================================================
# MODEL EVALUATION — For 12-Feature Scratch Models
# ============================================================

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

print("\n==============================")
print("📊 MODEL EVALUATION STARTED")
print("==============================\n")

# ============================================================
# PATH SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "hour.csv"))
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
EVAL_DIR = os.path.join(BASE_DIR, "evaluation_results")

os.makedirs(EVAL_DIR, exist_ok=True)

# ============================================================
# LOAD DATASET
# ============================================================

print(f"📂 Loading dataset from: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "season", "yr", "mnth", "hr", "weekday", "workingday",
    "weathersit",
    "temp", "atemp", "hum", "windspeed",
    "registered"
]

TARGET = "cnt"

X = df[FEATURES].astype(float).values
y = df[TARGET].astype(float).values

# ============================================================
# TRAIN/TEST SPLIT
# ============================================================

def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.permutation(len(X))
    test_n = int(len(X) * test_size)
    test_idx = idx[:test_n]
    train_idx = idx[test_n:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

_, X_test, _, y_test = train_test_split_scratch(X, y)

# ============================================================
# METRICS
# ============================================================

def mse(y_true, y_pred): return float(np.mean((y_true - y_pred) ** 2))
def rmse(y_true, y_pred): return float(np.sqrt(mse(y_true, y_pred)))
def r2(y_true, y_pred):
    ssr = np.sum((y_true - y_pred)**2)
    sst = np.sum((y_true - np.mean(y_true))**2)
    return float(1 - ssr / sst)

# ============================================================
# LOAD & EVALUATE MODELS
# ============================================================

model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith(".joblib")]

if not model_files:
    print("❌ No saved models found. Run train.py first.")
    exit()

print("📦 Models found:")
for m in model_files:
    print(" •", m)

results = []

for model_file in model_files:
    print("\n-------------------------------------------")
    print(f"🔍 Evaluating model: {model_file}")
    print("-------------------------------------------")

    model_path = os.path.join(MODEL_DIR, model_file)
    model = joblib.load(model_path)

    y_pred = model.predict(X_test)

    metrics = {
        "Model": model_file.replace(".joblib", ""),
        "MSE": mse(y_test, y_pred),
        "RMSE": rmse(y_test, y_pred),
        "R²": r2(y_test, y_pred)
    }

    results.append(metrics)

    print(f"✔ MSE  : {metrics['MSE']:.4f}")
    print(f"✔ RMSE : {metrics['RMSE']:.4f}")
    print(f"✔ R²   : {metrics['R²']:.4f}")

# ============================================================
# SAVE RESULTS CSV
# ============================================================

results_df = pd.DataFrame(results)
csv_file = os.path.join(EVAL_DIR, "evaluation_results.csv")
results_df.to_csv(csv_file, index=False)

print(f"\n📄 Evaluation results saved → {csv_file}")

# ============================================================
# R² BAR PLOT
# ============================================================

plt.figure(figsize=(10, 5))
plt.bar(results_df["Model"], results_df["R²"], color="#4A90E2", edgecolor="black")
plt.title("Model Comparison — R² Score (12 Feature Models)", fontsize=14)
plt.ylabel("R² Score")
plt.xticks(rotation=15)
plt.grid(axis="y", linestyle="--", alpha=0.4)
plot_file = os.path.join(EVAL_DIR, "model_r2_comparison.png")
plt.tight_layout()
plt.savefig(plot_file, dpi=250)
plt.close()

print(f"📊 R² comparison plot saved → {plot_file}")

# ============================================================
# 🎯 IDENTIFY BEST MODEL
# ============================================================

best_row = results_df.loc[results_df["R²"].idxmax()]
best_model = best_row["Model"]

print("\n==============================")
print("🏆 BEST MODEL IDENTIFIED")
print("==============================")
print(f"Model Name : {best_model}")
print(f"R² Score   : {best_row['R²']:.4f}")
print(f"RMSE       : {best_row['RMSE']:.4f}")
print(f"MSE        : {best_row['MSE']:.4f}")
print("==============================")

print("\n🎉 MODEL EVALUATION COMPLETE!\n")
