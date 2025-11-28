# ============================================================
# 📌 Exploratory Data Analysis (EDA) for Bike Rental Dataset
# File: hour.csv
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set(style="whitegrid")

# ==============================
# 📌 LOAD DATA
# ==============================
df = pd.read_csv("../data/hour.csv")

# ==============================
# 📌 1. BASIC DATA CHECKS
# ==============================
print("\n----- HEAD -----")
print(df.head())

print("\n----- INFO -----")
df.info()

print("\n----- DESCRIBE -----")
print(df.describe())

print("\n----- NUMBER OF UNIQUE VALUES -----")
print(df.nunique())

print("\n----- DUPLICATES -----")
print(df.duplicated().sum())
print("------------------------\n")

# ==============================
# 📌 2. DATE PROCESSING
# ==============================
df["dteday"] = pd.to_datetime(df["dteday"])
df["year"] = df["dteday"].dt.year
df["month"] = df["dteday"].dt.month
df["weekday_name"] = df["dteday"].dt.day_name()

print("Date Features Extracted Successfully!")

# ==============================
# 📌 3. HANDLE MISSING VALUES
# ==============================
print("\nMissing values before cleaning:\n", df.isnull().sum())

# Fill numeric missing values (if any)
for col in df.select_dtypes(include=["float64", "int64"]).columns:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing values after cleaning:\n", df.isnull().sum())

# ==============================
# 📌 4. Distribution Plots + Boxplots
# ==============================
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

numeric_cols = ["cnt", "temp", "hum", "windspeed", "weathersit", "registered"]

for col in numeric_cols:
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")

    plt.subplot(1, 2, 2)
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")

    plt.tight_layout()
    filename = os.path.join(PLOT_DIR, f"{col}_Before_distribution_and_boxplot.png")
    plt.savefig(filename)
    plt.close()
    print(f"Saved: {filename}")

# ==============================
# 📌 5. Outlier Detection (Capping Method)
# ==============================
def cap_outliers(column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[column] = np.where(df[column] < lower, lower,
                          np.where(df[column] > upper, upper, df[column]))

for col in numeric_cols:
    cap_outliers(col)

print("\nOutlier capping completed.")

# ==============================
# 📌 6. After Outlier Capping Plots
# ==============================
for col in numeric_cols:
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution AFTER Capping — {col}")

    plt.subplot(1, 2, 2)
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot AFTER Capping — {col}")

    plt.tight_layout()
    filename = os.path.join(PLOT_DIR, f"{col}_After_distribution_and_boxplot.png")
    plt.savefig(filename)
    plt.close()
    print(f"Saved: {filename}")

# =========================================
# 📌 7. MULTICOLLINEARITY USING PCA (NO SKLEARN)
# =========================================
print("\n================ MULTICOLLINEARITY USING PCA ================\n")

df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop(columns=["cnt"], errors="ignore").select_dtypes(
    include=["float64", "int64"]
)

# Standardize
X_std = (X - X.mean()) / X.std(ddof=0)
X_std = X_std.fillna(0)

# Covariance matrix
cov_matrix = np.cov(X_std.T)

# Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort descending
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Condition Index
max_eig = np.max(eigenvalues)
condition_index = np.sqrt(max_eig / np.where(eigenvalues == 0, 1e-12, eigenvalues))

# PCA Summary table
pca_results = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(len(eigenvalues))],
    "Eigenvalue": eigenvalues,
    "Explained_Variance(%)": eigenvalues / np.sum(eigenvalues) * 100,
    "Condition_Index": condition_index
})

print(pca_results)

pca_file = os.path.join(PLOT_DIR, "pca_multicollinearity_results.csv")
pca_results.to_csv(pca_file, index=False)
print("\nSaved PCA results to:", pca_file)

# =========================================
# 📌 Accurate PCA Loadings
# =========================================
print("\n================ ACCURATE PCA LOADINGS ================\n")

sqrt_eigen = np.sqrt(eigenvalues)
loadings_matrix = eigenvectors * sqrt_eigen

loadings_df = pd.DataFrame(
    loadings_matrix,
    index=X.columns,
    columns=[f"PC{i+1}" for i in range(len(eigenvalues))]
)

print(loadings_df.round(4))

loadings_file = os.path.join(PLOT_DIR, "pca_loadings.csv")
loadings_df.to_csv(loadings_file)
print("\nSaved PCA loadings to:", loadings_file)

# =========================================
# 📌 8. CORRELATION HEATMAP
# =========================================
print("\n================ CORRELATION HEATMAP ================\n")

numeric_df = df.select_dtypes(include=["float64", "int64"]).copy()
corr_matrix = numeric_df.corr()

plt.figure(figsize=(16, 12))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)
plt.title("Correlation Heatmap — Bike Rental Dataset")
plt.tight_layout()

heatmap_file = os.path.join(PLOT_DIR, "correlation_heatmap.png")
plt.savefig(heatmap_file, dpi=300)
plt.close()

print("Saved Heatmap to:", heatmap_file)

# ==============================
# 📌 10. Min-Max Normalization (NO sklearn)
# ==============================
processed_dir = "../data/Processed"
os.makedirs(processed_dir, exist_ok=True)

feature_cols = ["temp", "hum", "windspeed", "registered"]

df_minmax = df.copy()

for col in feature_cols:
    min_val = df_minmax[col].min()
    max_val = df_minmax[col].max()

    if max_val - min_val == 0:
        df_minmax[col] = 0
    else:
        df_minmax[col] = (df_minmax[col] - min_val) / (max_val - min_val)

normalized_file = os.path.join(processed_dir, "hour_normalized.csv")
df_minmax.to_csv(normalized_file, index=False)

print("\nSaved normalized features (temp, hum, windspeed, registered).")
print(f"File saved at: {normalized_file}")
