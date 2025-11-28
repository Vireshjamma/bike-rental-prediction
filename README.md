# 🚴‍♂️ Bike Rental Prediction System  
### *End-to-End Machine Learning Project (Scratch Models + Streamlit Dashboard)*

---

## 📘 Project Overview

This project predicts the **hourly bike rental demand (`cnt`)** using a carefully selected set of **12 important features** from the **Bike Sharing Dataset (hour.csv)**.

Unlike traditional ML pipelines, all machine learning models in this project are built **completely from scratch using NumPy** — **no sklearn was used** during model development.

The project includes:

- ✔ Full Exploratory Data Analysis (EDA)  
- ✔ Outlier handling, normalization, and feature engineering  
- ✔ Custom ML models (Linear Regression, Decision Tree, Random Forest, Gradient Boosting)  
- ✔ Model training + evaluation pipeline  
- ✔ Best model selection based on R² score  
- ✔ Professional **Streamlit dashboard**  
- ✔ Predictive tool for real-time rental forecasting  

This project demonstrates mastery of **ML fundamentals**, **data preprocessing**, **Python**, **NumPy**, and **interactive dashboards**.

---

## 📂 Project Structure

bike_rental_prediction/
│
├── data/
│ ├── hour.csv
│ └── Processed/
│ └── hour_normalized.csv
│
├── src/
│ ├── eda.py
│ ├── train.py
│ ├── evaluation.py
│ ├── models_scratch.py
│ ├── streamlit_app.py
│ ├── main.py
│ └── plots/
│ ├── correlation_heatmap.png
│ ├── temp_Before.png
│ ├── temp_After.png
│ └── ... (all saved EDA plots)
│
├── README.md
└── requirements.txt


---

## 🧩 Features Used (12 Important Predictors)

These features strongly influence bike rental demand:

| Feature | Description |
|--------|-------------|
| **season** | Season (1=Spring, 4=Winter) |
| **yr** | Year (0=2011, 1=2012) |
| **mnth** | Month of the year |
| **hr** | Hour of the day |
| **weekday** | Day of the week |
| **workingday** | Whether day is a working day |
| **holiday** | Holiday indicator |
| **weathersit** | Weather condition (1=Clear, 4=Severe) |
| **temp** | Normalized temperature (0–1) |
| **atemp** | Feels-like temperature |
| **hum** | Normalized humidity |
| **windspeed** | Normalized wind speed |
| **registered** | Registered bike users |

---

## 🔍 Exploratory Data Analysis (EDA)

Performed using `eda.py`, which includes:

### ✔ Basic dataset inspection  
### ✔ Date feature extraction  
### ✔ Missing value handling  
### ✔ Outlier detection (with BEFORE & AFTER counts)  
### ✔ Distribution plots + boxplots  
### ✔ Multicollinearity detection using PCA (NumPy-only)  
### ✔ Correlation heatmap  
### ✔ Min-Max normalization  
### ✔ All plots saved to `/src/plots/`  

This ensures the dataset is **clean, normalized, and optimal for model training**.

---

## 🤖 Machine Learning Models (Scratch Implementations)

All models are built **from scratch using only NumPy**:

### 1️⃣ **Linear Regression (L2 Regularization)**  
- Gradient Descent  
- L2 Penalization  
- Closed-form prediction  

### 2️⃣ **Decision Tree Regressor (L2)**  
- Custom splitting  
- Information gain  
- Regularized depth  

### 3️⃣ **Random Forest (Bagging + Trees)**  
- NumPy-only tree ensemble  
- Random feature subsets  
- Aggregated predictions  

### 4️⃣ **Gradient Boosting Regressor (L2)**  
- Weak learner boosting  
- Learning rate shrinkage  
- Loss optimization  
- No sklearn usage  

Models are evaluated using **MSE, RMSE, and R²**.

---

## 🏆 Model Evaluation

`evaluation.py` loads all trained models and evaluates them on a consistent **test split**.

Metrics calculated:

- **MSE** — Mean Squared Error  
- **RMSE** — Root Mean Squared Error  
- **R² Score** — Higher = better  

A separate bar chart (**model_r2_comparison.png**) is generated for R² comparison.

The **best model** is automatically selected based on **highest R² score** and is used in the Streamlit dashboard.

---

## 🎨 Streamlit Dashboard

Located in `streamlit_app.py`, the dashboard includes:

### ✔ Sidebar navigation  
- Home  
- Model Summary  
- Best Model  
- Comparison Charts  
- Prediction Tool  

### ✔ Professional UI design  
### ✔ R², RMSE, MSE charts  
### ✔ Dynamic loading of best model  
### ✔ 12-feature prediction form  
### ✔ Clean, premium, minimal appearance  

Users can easily input conditions and receive real-time predicted rental counts.

---

## 🚀 How to Run the Project

pip install -r requirements.txt


### 2️⃣ Run EDA (optional)



python src/eda.py


### 3️⃣ Train all models



python src/train.py


### 4️⃣ Evaluate models



python src/evaluation.py


### 5️⃣ Launch Streamlit Dashboard

streamlit run src/streamlit_app.py

## 📈 Sample Results

- The dashboard identifies and displays the **best-performing model**  
- Outliers are **removed and reported**  
- Normalized dataset is created for training  
- Analytical plots available inside `/src/plots/`

---

## 📎 Requirements

- Python 3.8+  
- NumPy  
- Pandas  
- Matplotlib  
- Seaborn  
- Joblib  
- Streamlit  

---

## 👨‍💻 Author

**Viresh Jamma**  
Bike Rental ML System — Built from Scratch  
Custom ML Models • Full EDA • Interactive Dashboard

---

## 📜 License

This project is free to use for learning, academic projects, and portfolio work.



<<<<<<< HEAD
=======

>>>>>>> 7c1d6233dff295bc51a05abadf8c04e3d49b3c12
