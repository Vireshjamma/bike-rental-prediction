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

    # Histogram
    plt.subplot(1, 2, 1)
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)

    # Boxplot
    plt.subplot(1, 2, 2)
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)

    plt.tight_layout()
    filename = f"{PLOT_DIR}/{col}_Before_distribution_and_boxplot.png"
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
    
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df[column] = np.where(
        df[column] < lower_limit, lower_limit,
        np.where(df[column] > upper_limit, upper_limit, df[column])
    )

for col in numeric_cols:
    cap_outliers(col)

print("\nOutlier capping completed.")

# ==============================
# 📌 6. After Outlier Capping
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
    filename = f"{PLOT_DIR}/{col}_After_distribution_and_boxplot.png"
    plt.savefig(filename)
    plt.close()

    print(f"Saved: {filename}")

# =========================================
# 📌 7. MULTICOLLINEARITY USING PCA (NO SKLEARN)
# =========================================

print("\n================ MULTICOLLINEARITY USING PCA ================\n")

df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop(columns=["cnt"], errors="ignore")
X = X.select_dtypes(include=["float64", "int64"]).copy()

# Standardization
X_std = (X - X.mean()) / X.std(ddof=0)
X_std = X_std.fillna(0)

# PCA using covariance matrix
cov_matrix = np.cov(X_std.T)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort eigenvalues
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

# Condition Index
max_eig = np.max(eigenvalues)
condition_index = np.sqrt(max_eig / np.where(eigenvalues == 0, 1e-12, eigenvalues))

# PCA Table
pca_results = pd.DataFrame({
    "PC": [f"PC{i+1}" for i in range(len(eigenvalues))],
    "Eigenvalue": eigenvalues,
    "Explained_Variance(%)": (eigenvalues / np.sum(eigenvalues)) * 100,
    "Condition_Index": condition_index
})

print(pca_results)

pca_results.to_csv(f"{PLOT_DIR}/pca_multicollinearity_results.csv", index=False)
print("\nSaved PCA results to:", f"{PLOT_DIR}/pca_multicollinearity_results.csv")

# =========================================
# 📌 PCA LOADINGS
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

loadings_df.to_csv(f"{PLOT_DIR}/pca_loadings.csv")
print("\nSaved PCA loadings to:", f"{PLOT_DIR}/pca_loadings.csv")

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
    linewidths=0.5,
    linecolor="grey",
    cbar_kws={"shrink": 0.7}
)
plt.title("Correlation Heatmap — Bike Rental Dataset (hour.csv)", fontsize=18)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png", dpi=300)
plt.close()

print("Saved Heatmap to:", f"{PLOT_DIR}/correlation_heatmap.png")

# ==============================
# 📌 10. MIN-MAX NORMALIZATION (NO sklearn)
# ==============================

processed_dir = "../data/Processed"
os.makedirs(processed_dir, exist_ok=True)

feature_cols = ["temp", "hum", "windspeed", "registered"]

df_minmax = df.copy()

for col in feature_cols:
    min_val = df_minmax[col].min()
    max_val = df_minmax[col].max()
    range_val = max_val - min_val

    df_minmax[col] = 0 if range_val == 0 else (df_minmax[col] - min_val) / range_val

output_path = f"{processed_dir}/hour_normalized.csv"
df_minmax.to_csv(output_path, index=False)

print("\nSaved normalized features (temp, hum, windspeed, registered).")
print(f"File saved as: {output_path}")
