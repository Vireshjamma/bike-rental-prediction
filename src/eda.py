# ============================================================
# 📌 Exploratory Data Analysis (EDA) — Bike Rental Dataset
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set(style="whitegrid")

# ============================================================
# 📌 0. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "hour.csv"))
PLOT_DIR = os.path.join(BASE_DIR, "plots")
PROCESSED_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data", "Processed"))

os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

print(f"\n📥 Loading dataset from: {DATA_PATH}")

# ============================================================
# 📌 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

# ============================================================
# 📌 2. BASIC DATA CHECKS
# ============================================================

print("\n----- HEAD -----")
print(df.head())

print("\n----- INFO -----")
df.info()

print("\n----- DESCRIBE -----")
print(df.describe())

print("\n----- UNIQUE VALUES -----")
print(df.nunique())

print("\n----- DUPLICATES -----")
print(df.duplicated().sum())

# ============================================================
# 📌 3. DATE PROCESSING
# ============================================================

df["dteday"] = pd.to_datetime(df["dteday"])
df["year"] = df["dteday"].dt.year
df["month"] = df["dteday"].dt.month
df["weekday_name"] = df["dteday"].dt.day_name()

print("\n📅 Date features extracted successfully.")

# ============================================================
# 📌 4. MISSING VALUES HANDLING
# ============================================================

print("\nMissing values before cleaning:\n", df.isnull().sum())

num_cols = df.select_dtypes(include=["float64", "int64"]).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing values after cleaning:\n", df.isnull().sum())

# ============================================================
# 📌 5. DISTRIBUTION & BOX PLOTS (Before Outlier Handling)
# ============================================================

numeric_cols = ["cnt", "weathersit", "hum", "windspeed", "registered","casual"]

print("\n📊 Saving distribution & boxplots BEFORE outlier handling...\n")

for col in numeric_cols:
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col} (Before)")

    plt.subplot(1, 2, 2)
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col} (Before)")

    plt.tight_layout()
    file_path = os.path.join(PLOT_DIR, f"{col}_Before.png")
    plt.savefig(file_path)
    plt.close()

# ============================================================
# 📌 6. OUTLIER ANALYSIS — Count Before & After Handling
# ============================================================

print("\n================ OUTLIER ANALYSIS ================\n")

def count_outliers(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    return ((series < lower) | (series > upper)).sum()

print("📌 Outliers BEFORE handling:")
for col in numeric_cols:
    before = count_outliers(df[col])
    print(f" • {col}: {before} outliers")

print("\nApplying Outlier Capping...\n")

# ---- Outlier Capping ----
def cap_outliers(column):
    Q1, Q3 = df[column].quantile(0.25), df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df[column] = np.clip(df[column], lower, upper)

for col in numeric_cols:
    cap_outliers(col)

print("📌 Outliers AFTER handling:")
for col in numeric_cols:
    after = count_outliers(df[col])
    print(f" • {col}: {after} outliers")

print("\n✔ Outlier capping completed.\n")

# ============================================================
# 📌 7. DISTRIBUTION & BOXPLOTS (After Handling)
# ============================================================

print("📊 Saving distribution & boxplots AFTER outlier handling...\n")

for col in numeric_cols:
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col} (After)")

    plt.subplot(1, 2, 2)
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col} (After)")

    plt.tight_layout()
    file_path = os.path.join(PLOT_DIR, f"{col}_After.png")
    plt.savefig(file_path)
    plt.close()

# ============================================================
# 📌 8. PCA for Multicollinearity (NO sklearn)
# ============================================================

print("\n================ PCA Multicollinearity Check ================\n")

df_encoded = pd.get_dummies(df, drop_first=True, dtype=float)

X = df_encoded.drop(columns=["cnt"], errors="ignore")
X = X.select_dtypes(include=["float64", "int64"])

X_std = (X - X.mean()) / X.std(ddof=0)
X_std = X_std.fillna(0)

cov_matrix = np.cov(X_std.T)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

cond_index = np.sqrt(eigenvalues.max() / np.maximum(eigenvalues, 1e-12))

pca_results = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(len(eigenvalues))],
    "Eigenvalue": eigenvalues,
    "Explained Variance (%)": (eigenvalues / eigenvalues.sum()) * 100,
    "Condition Index": cond_index
})

pca_file = os.path.join(PLOT_DIR, "pca_results.csv")
pca_results.to_csv(pca_file, index=False)

print(f"📁 PCA results saved: {pca_file}")

# Loadings
sqrt_eig = np.sqrt(eigenvalues)
loadings = eigenvectors * sqrt_eig
loadings_df = pd.DataFrame(loadings, index=X.columns, columns=[f"PC{i+1}" for i in range(len(eigenvalues))])

loadings_file = os.path.join(PLOT_DIR, "pca_loadings.csv")
loadings_df.to_csv(loadings_file)

print(f"📁 PCA loadings saved: {loadings_file}")

# ============================================================
# 📌 9. CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(16, 12))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap (Numeric Features)")
heat_file = os.path.join(PLOT_DIR, "correlation_heatmap.png")
plt.savefig(heat_file, dpi=300)
plt.close()

print(f"📁 Heatmap saved: {heat_file}")

# ============================================================
# 📌 10. MIN–MAX NORMALIZATION
# ============================================================

df_norm = df.copy()
norm_cols = ["temp", "hum", "windspeed", "registered"]

for col in norm_cols:
    min_val, max_val = df_norm[col].min(), df_norm[col].max()
    df_norm[col] = 0 if max_val == min_val else (df_norm[col] - min_val) / (max_val - min_val)

norm_file = os.path.join(PROCESSED_DIR, "hour_normalized.csv")
df_norm.to_csv(norm_file, index=False)

print(f"\n📁 Normalized dataset saved: {norm_file}")
print("\n🎉 EDA Completed Successfully!")
